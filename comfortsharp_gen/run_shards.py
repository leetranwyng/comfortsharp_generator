"""Multi-GPU shard orchestrator for Kaggle (2x T4), Colab, and local pilot rendering.

Features:
- Generates deterministic split manifests (pilot / medium / full) with zero scene leakage.
- Splits scenes into manageable shards (e.g., 200-500 scenes/shard).
- Runs parallel Blender 4.0 Cycles CUDA workers across multiple GPUs (e.g., --gpus 0,1 on Kaggle T4 x2).
- Renders into fast local /tmp buffer, generates RL marker & flip images, packs each shard into a
  single `.tar` archive (avoiding Kaggle file-count limits and Google Drive FUSE slowdowns),
  then cleans up /tmp buffer immediately.
- Full checkpoint resume (--resume) skips already-completed shards.
- Builds final unified annotations (Design A SFT, Design B SFT, RL GRPO, COMFORT# Eval JSONL/TSV).
"""

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

_ANN_SYNC_LOCK = threading.Lock()

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from comfortsharp_gen.constants import DEFAULT_BASE_SCENE, DEFAULT_REGISTRY_PATH, IM_SIZE
from comfortsharp_gen.sampler import build_preset_manifests
from comfortsharp_gen.spatialasm_builder import (
    build_datasets_from_metadata,
    draw_numbered_markers_on_anchor,
    ensure_flipped_image,
)
from comfortsharp_gen.sympl_layout import render_sympl_layout_image


def parse_args():
    parser = argparse.ArgumentParser(description="Orchestrate sharded COMFORT# + SpatialASM generation.")
    parser.add_argument("--blender_bin", type=str, default="blender", help="Path to blender 4.0 executable.")
    parser.add_argument("--assets_dir", type=str, default=str(REPO_ROOT / "assets" / "normalized"))
    parser.add_argument("--base_scene", type=str, default=str(DEFAULT_BASE_SCENE))
    parser.add_argument("--registry", type=str, default=str(DEFAULT_REGISTRY_PATH))
    parser.add_argument("--out_dir", type=str, required=True, help="Persistent output dir (e.g. /kaggle/working/comfortsharp).")
    parser.add_argument("--tmp_dir", type=str, default="/tmp/comfortsharp_buf", help="Fast local temp render buffer.")
    parser.add_argument("--preset", type=str, default="pilot", choices=["pilot", "medium", "full"])
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["train", "val", "test_comfort", "test_counterfactual", "test_multi"],
    )
    parser.add_argument("--shard_size", type=int, default=200, help="Scenes per tar shard (used when --max_images_per_shard=0).")
    parser.add_argument(
        "--max_images_per_shard",
        type=int,
        default=0,
        help="If > 0 (e.g. 100 for Google Colab + Drive), flush a tar shard to --out_dir every ~N rendered images.",
    )
    parser.add_argument("--annotations_only", action="store_true", help="Skip rendering and rebuild annotations from completed shards.")
    parser.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs (e.g. '0,1' on Kaggle 2x T4) or 'cpu'.")
    parser.add_argument("--samples", type=int, default=48, help="Cycles samples per pixel.")
    parser.add_argument("--resolution", type=int, default=IM_SIZE)
    parser.add_argument("--render_sympl_pngs", action="store_true", help="Include SymPL Setting-5 layout PNGs in shards.")
    parser.add_argument("--debug_arrows", action="store_true", help="Render debug viewer-arrow images (pilot check).")
    parser.add_argument("--keep_unpacked", action="store_true", help="Keep unpacked images/ folder (useful for pilot inspection).")
    parser.add_argument("--resume", action="store_true", default=True, help="Skip shards that already finished.")
    parser.add_argument("--no_resume", action="store_false", dest="resume")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def estimate_scene_render_count(scene: Dict, debug_arrows: bool = False) -> int:
    """Count exact Blender-rendered images for a single scene spec."""
    n = 1  # main rgb
    if debug_arrows:
        n += 1
    flags = scene.get("render_flags", {})
    if flags.get("allo_view") and "allo_camera" in scene:
        n += 1
    if flags.get("bev_view") and "bev_camera" in scene:
        n += 1
    if flags.get("rl_views") and scene.get("rl_candidates"):
        n += len(scene["rl_candidates"])
    return n


def chunk_scenes_for_shards(
    scenes: List[Dict],
    shard_size: int = 200,
    max_images_per_shard: int = 0,
    debug_arrows: bool = False,
) -> List[Tuple[List[Dict], int]]:
    """Deterministically group scenes into shards by either fixed scene count or target rendered image count."""
    chunks: List[Tuple[List[Dict], int]] = []
    if max_images_per_shard and max_images_per_shard > 0:
        cur: List[Dict] = []
        cur_imgs = 0
        for s in scenes:
            n_img = estimate_scene_render_count(s, debug_arrows=debug_arrows)
            if cur and (cur_imgs + n_img > max_images_per_shard):
                chunks.append((cur, cur_imgs))
                cur = []
                cur_imgs = 0
            cur.append(s)
            cur_imgs += n_img
        if cur:
            chunks.append((cur, cur_imgs))
        return chunks

    for k in range(0, len(scenes), max(1, shard_size)):
        chunk = scenes[k : k + shard_size]
        n_imgs = sum(estimate_scene_render_count(s, debug_arrows=debug_arrows) for s in chunk)
        chunks.append((chunk, n_imgs))
    return chunks


def _pack_directory_to_tar(src_dir: Path, tar_path: Path, local_stage_dir: Path = None):
    """Build tar on fast local SSD first, then atomically copy to persistent storage (Drive FUSE-safe)."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    if local_stage_dir is not None:
        local_stage_dir.mkdir(parents=True, exist_ok=True)
        local_tar = local_stage_dir / f"{tar_path.name}.local"
    else:
        local_tar = tar_path.with_suffix(".tar.tmp")

    with tarfile.open(local_tar, "w") as tf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                arcname = str(p.relative_to(src_dir)).replace("\\", "/")
                tf.add(p, arcname=arcname)

    if local_stage_dir is not None:
        dst_tmp = tar_path.with_suffix(".tar.tmp")
        shutil.copy2(local_tar, dst_tmp)
        os.replace(dst_tmp, tar_path)
        local_tar.unlink(missing_ok=True)
    else:
        os.replace(local_tar, tar_path)
    if hasattr(os, "sync"):
        try:
            os.sync()
        except OSError:
            pass


def _postprocess_shard_images(meta_path: Path, shard_buf_dir: Path, split: str, render_sympl_pngs: bool, shard_tar_rel: str) -> Path:
    """Create anchor_marked.jpg, rgb_flip.jpg (for train/test_comfort), optional sympl_layout.png,
    and annotate each metadata record with its `tar_shard` path."""
    updated_records = []
    with open(meta_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    for rec in records:
        scene_id = rec["scene_id"]
        rgb_rel = rec["renders"]["rgb"]
        rgb_path = shard_buf_dir / rgb_rel

        # Horizontal flip image needed for train (3x) and test_comfort (exact 4x Table 1 eval)
        if split in ("train", "test_comfort") and rgb_path.exists():
            flip_p = ensure_flipped_image(rgb_path)
            rec["renders"]["rgb_flip"] = str(flip_p.relative_to(shard_buf_dir)).replace("\\", "/")

        # RL anchor image with numbered markers 1..4
        if rec.get("rl_candidates") and len(rec["rl_candidates"]) >= 4 and rgb_path.exists():
            marked_rel = f"images/{scene_id}/anchor_marked.jpg"
            draw_numbered_markers_on_anchor(rgb_path, rec["rl_candidates"], shard_buf_dir / marked_rel)
            rec["renders"]["anchor_marked"] = marked_rel

        # Optional SymPL Setting-5 layout PNG
        if render_sympl_pngs:
            sympl_rel = f"images/{scene_id}/sympl_layout.png"
            render_sympl_layout_image(rec["sympl_gt"], shard_buf_dir / sympl_rel)
            rec["renders"]["sympl_layout"] = sympl_rel

        rec["tar_shard"] = shard_tar_rel
        updated_records.append(rec)

    with open(meta_path, "w", encoding="utf-8") as f:
        for rec in updated_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return meta_path


def _read_metadata_scene_ids(meta_path: Path) -> List[str]:
    ids: List[str] = []
    if not meta_path.exists():
        return ids
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ids.append(json.loads(line)["scene_id"])
    return ids


def run_single_shard(job: Dict) -> Tuple[str, float]:
    shard_name = job["shard_name"]
    split = job["split"]
    out_dir = Path(job["out_dir"])
    tmp_dir = Path(job["tmp_dir"])
    shard_tar = out_dir / "shards" / f"{shard_name}.tar"
    shard_meta_dst = out_dir / "metadata" / f"{shard_name}.jsonl"
    done_flag = out_dir / "metadata" / f"{shard_name}.done"
    tag = f"{job.get('job_idx', 1)}/{job.get('total_jobs', 1)}"
    n_imgs = job.get("n_images", len(job["scenes"]))
    expected_ids = [s["scene_id"] for s in job["scenes"]]

    if job["resume"] and done_flag.exists() and shard_tar.exists() and shard_meta_dst.exists():
        existing_ids = _read_metadata_scene_ids(shard_meta_dst)
        if existing_ids == expected_ids:
            print(f"[SKIP {tag}] {shard_name} ({len(expected_ids)} scenes, ~{n_imgs} imgs) verified on storage.", flush=True)
            return shard_name, 0.0
        print(
            f"[RE-RUN {tag}] {shard_name} mismatch on disk "
            f"(found {len(existing_ids)} scenes vs expected {len(expected_ids)}) -> regenerating.",
            flush=True,
        )

    t0 = time.time()
    buf_dir = tmp_dir / shard_name
    if buf_dir.exists():
        shutil.rmtree(buf_dir)
    buf_dir.mkdir(parents=True, exist_ok=True)

    spec_path = buf_dir / "spec.jsonl"
    with open(spec_path, "w", encoding="utf-8") as f:
        for s in job["scenes"]:
            f.write(json.dumps(s) + "\n")

    device = "cpu" if job["gpu_id"] == "cpu" else "cuda"
    cmd = [
        job["blender_bin"],
        "-b",
        "-t", "4",
        "--python-exit-code", "1",
        "-P",
        str(REPO_ROOT / "comfortsharp_gen" / "blender_renderer.py"),
        "--",
        "--manifest", str(spec_path),
        "--assets_dir", str(job["assets_dir"]),
        "--base_scene", str(job["base_scene"]),
        "--out_dir", str(buf_dir),
        "--device", device,
        "--samples", str(job["samples"]),
        "--resolution", str(job["resolution"]),
    ]
    if job["debug_arrows"]:
        cmd.append("--debug_arrows")

    env = os.environ.copy()
    # CRITICAL on Kaggle/Colab: unset LD_PRELOAD (e.g. tcmalloc) which conflicts with Blender's jemalloc -> Segfault!
    env.pop("LD_PRELOAD", None)
    if device == "cuda":
        env["CUDA_VISIBLE_DEVICES"] = str(job["gpu_id"])

    print(
        f"[START {tag}] {shard_name} ({len(job['scenes'])} scenes, ~{n_imgs} imgs) on GPU={job['gpu_id']}",
        flush=True,
    )
    blender_log = buf_dir / "blender.log"
    with open(blender_log, "w", encoding="utf-8") as log_f:
        proc = subprocess.run(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = blender_log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        print("\n".join(tail), flush=True)
        raise RuntimeError(f"Blender failed on {shard_name} (exit code {proc.returncode})")

    meta_src = buf_dir / "metadata.jsonl"
    rendered_ids = _read_metadata_scene_ids(meta_src)
    if rendered_ids != expected_ids:
        tail = blender_log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        print("\n".join(tail), flush=True)
        raise RuntimeError(
            f"Incomplete shard {shard_name}: rendered {len(rendered_ids)}/{len(expected_ids)} scenes!"
        )

    shard_tar_rel = f"shards/{shard_name}.tar"
    _postprocess_shard_images(meta_src, buf_dir, split, job["render_sympl_pngs"], shard_tar_rel)

    # Pack images/ into single tar archive on fast /tmp first, then atomically flush to Drive/out_dir
    _pack_directory_to_tar(buf_dir / "images", shard_tar, local_stage_dir=buf_dir)

    if job["keep_unpacked"]:
        unpacked_dst = out_dir / "images"
        unpacked_dst.mkdir(parents=True, exist_ok=True)
        for item in (buf_dir / "images").iterdir():
            dst = unpacked_dst / item.name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)

    shard_meta_dst.parent.mkdir(parents=True, exist_ok=True)
    meta_tmp = shard_meta_dst.with_suffix(".jsonl.tmp")
    shutil.copy2(meta_src, meta_tmp)
    os.replace(meta_tmp, shard_meta_dst)

    done_tmp = done_flag.with_suffix(".done.tmp")
    done_tmp.write_text(f"ok scenes={len(job['scenes'])} imgs={n_imgs}\n", encoding="utf-8")
    os.replace(done_tmp, done_flag)

    # Free fast /tmp buffer immediately
    shutil.rmtree(buf_dir, ignore_errors=True)

    # Immediately refresh unified annotations/ on persistent storage (Drive) after every shard checkpoint
    ann_stats = sync_annotations_atomic(out_dir, tmp_dir, seed=job.get("seed", 2026))
    elapsed = time.time() - t0
    size_mb = shard_tar.stat().st_size / (1024 * 1024) if shard_tar.exists() else 0.0
    total_ann_rows = sum(ann_stats.values())
    print(
        f"[SAVED {tag}] {shard_name} (~{n_imgs} imgs, {size_mb:.1f} MB) + annotations ({total_ann_rows} rows) -> {out_dir} ({elapsed:.1f}s)",
        flush=True,
    )
    return shard_name, elapsed


def sync_annotations_atomic(out_dir: Path, tmp_dir: Path, seed: int = 2026) -> Dict[str, int]:
    """Rebuild unified annotations/ from all completed shard metadata and atomically sync to out_dir (Drive-safe)."""
    with _ANN_SYNC_LOCK:
        meta_files = sorted((out_dir / "metadata").glob("*_shard_*.jsonl"))
        if not meta_files:
            return {}
        stage_dir = tmp_dir / "_annotations_stage"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)

        stats = build_datasets_from_metadata(
            metadata_paths=meta_files,
            data_root=out_dir,
            out_dir=stage_dir,
            render_sympl_pngs=False,
            export_tsv=True,
            encode_tsv_b64=False,
            seed=seed,
        )

        ann_dst = out_dir / "annotations"
        ann_dst.mkdir(parents=True, exist_ok=True)
        for p in stage_dir.iterdir():
            if p.is_file():
                dst = ann_dst / p.name
                dst_tmp = ann_dst / f"{p.name}.tmp"
                shutil.copy2(p, dst_tmp)
                os.replace(dst_tmp, dst)
        shutil.rmtree(stage_dir, ignore_errors=True)
        if hasattr(os, "sync"):
            try:
                os.sync()
            except OSError:
                pass
        return stats


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "shards").mkdir(exist_ok=True)
    (out_dir / "metadata").mkdir(exist_ok=True)

    t_all = time.time()
    if not args.annotations_only:
        gpu_list = ["cpu"] if args.gpus.strip().lower() == "cpu" else [g.strip() for g in args.gpus.split(",") if g.strip()]
        mode_desc = (
            f"~{args.max_images_per_shard} imgs/shard"
            if args.max_images_per_shard > 0
            else f"{args.shard_size} scenes/shard"
        )
        print(
            f"[INFO] Preset={args.preset} | Checkpoint={mode_desc} | Workers={len(gpu_list)} ({gpu_list}) | Out={out_dir}",
            flush=True,
        )

        # 1. Generate deterministic scene manifests
        manifests = build_preset_manifests(args.preset, Path(args.registry), seed=args.seed)

        # 2. Build deterministic shard job list
        jobs: List[Dict] = []
        total_imgs_planned = 0
        for split in args.splits:
            scenes = manifests.get(split, [])
            if not scenes:
                continue
            chunks = chunk_scenes_for_shards(
                scenes,
                shard_size=args.shard_size,
                max_images_per_shard=args.max_images_per_shard,
                debug_arrows=args.debug_arrows,
            )
            for shard_idx, (chunk, n_imgs) in enumerate(chunks):
                shard_name = f"{split}_shard_{shard_idx:03d}"
                total_imgs_planned += n_imgs
                jobs.append({
                    "shard_name": shard_name,
                    "split": split,
                    "scenes": chunk,
                    "n_images": n_imgs,
                    "gpu_id": gpu_list[len(jobs) % len(gpu_list)],
                    "blender_bin": args.blender_bin,
                    "assets_dir": args.assets_dir,
                    "base_scene": args.base_scene,
                    "out_dir": str(out_dir),
                    "tmp_dir": args.tmp_dir,
                    "samples": args.samples,
                    "resolution": args.resolution,
                    "render_sympl_pngs": args.render_sympl_pngs,
                    "debug_arrows": args.debug_arrows,
                    "keep_unpacked": args.keep_unpacked,
                    "resume": args.resume,
                    "seed": args.seed,
                })

        for idx, j in enumerate(jobs, start=1):
            j["job_idx"] = idx
            j["total_jobs"] = len(jobs)

        # Clean up any stale orphan shard files from a previous different --max_images_per_shard / --shard_size setting
        planned_names = {j["shard_name"] for j in jobs}
        active_prefixes = tuple(f"{sp}_shard_" for sp in args.splits)
        for folder_name, suffix in (("metadata", ".jsonl"), ("metadata", ".done"), ("shards", ".tar")):
            folder = out_dir / folder_name
            for p in folder.glob(f"*_shard_*{suffix}"):
                if p.stem.startswith(active_prefixes) and p.stem not in planned_names:
                    print(f"[CLEANUP] Removing stale shard file from different checkpoint size: {p.name}", flush=True)
                    p.unlink(missing_ok=True)

        print(
            f"[INFO] Scheduled {len(jobs)} shard(s) (~{total_imgs_planned} rendered images) across splits {args.splits}.",
            flush=True,
        )

        # 3. Execute shards in parallel (1 process per GPU)
        if len(gpu_list) == 1:
            for job in jobs:
                run_single_shard(job)
        else:
            # Dispatch strictly 1 worker per GPU so each GPU runs dedicated shards without contention
            per_gpu_queues: Dict[str, List[Dict]] = {g: [] for g in gpu_list}
            for job in jobs:
                per_gpu_queues[job["gpu_id"]].append(job)

            def _worker(queue: List[Dict]):
                for j in queue:
                    run_single_shard(j)

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpu_list)) as ex:
                futs = [ex.submit(_worker, q) for q in per_gpu_queues.values() if q]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()

    # 4. Final annotation sync (also handles --annotations_only or runs where all shards were skipped via --resume)
    meta_files = sorted((out_dir / "metadata").glob("*_shard_*.jsonl"))
    print(f"[INFO] Finalizing unified SpatialASM & COMFORT# annotations from {len(meta_files)} shard(s)...", flush=True)
    stats = sync_annotations_atomic(out_dir, Path(args.tmp_dir), seed=args.seed)
    print(f"[ALL DONE] Total wall time: {(time.time() - t_all) / 60:.1f} min", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
