"""COMFORT# Grouped3 -> S-Mind Dataset, Geometry Maps, and Manifest Exporter.

Converts a rendered COMFORT# Grouped3 dataset (from Kaggle `ltrnnguyn/comfort-sharp`
or local `output_grouped3`) into native `KANABOON1/S-Mind` training and evaluation
artifacts for all 3 allocentric subtasks shared with 3DSRBench:
  - Left/Right (`left_right`)
  - Front/Behind (`visibility`)
  - Object Facing (`facing`)

Outputs under `--out`:
  1. `images/<scene_id>/*.jpg` (extracted from `shards/*.tar` if not already present)
  2. `geometry/token/points_comfort_{train,val,test}.npz` (mesh-derived 3D token points via `smind_raycast.py`)
  3. `fusion/maps_comfort_{train,val,val_gray}.{jsonl,parquet}` (Phase 0 probe & dev eval)
  4. `perspective/{bev_cot,ego_cot,text_only}/{train,heldout}_{z.parquet,maps.jsonl,targets.json}`
  5. `eval/comfort_test_{exact_prior,coarse8_prior,3dsr_prior,noprior}.jsonl` (4x FlipEval, 3,680 rows each)
  6. `manifest.json` (summary stats, split counts, conflict subset counts, paths)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from comfortsharp_gen.constants import TASK_FACING, TASK_LEFT_RIGHT, TASK_VISIBILITY
from comfortsharp_gen.geometry import default_pinhole_K, look_at_c2w_opencv, wrap_deg
from comfortsharp_gen.smind_raycast import (
    RaycastMesh,
    flip_token_points,
    load_asset_meshes,
    raycast_scene_record,
    save_smind_token_points_npz,
    smind_gravity_frame,
)
from comfortsharp_gen.spatialasm_builder import ensure_flipped_image, flip_answer_key_horizontal

SMIND_SUFFIX = (
    "Please reason step by step first, then give your final answer as a single option letter "
    "in the format <answer>X</answer>."
)

TARGET_TASKS = (TASK_LEFT_RIGHT, TASK_VISIBILITY, TASK_FACING)

SCALE_TRAIN_TARGETS = {
    "smoke": 24,        # 12 scenes, 2 variants each
    "pilot": 2000,      # 1,000 orig + 1,000 flip
    "medium": 6000,     # 3,000 orig + 3,000 flip
    "full24k": 24000,   # 12,000 orig + 12,000 flip
    "full36k": 36000,   # 12,000 orig + 12,000 flip + 12,000 option-swapped
}


def layout_run_string(per_image: int = 2, camera: int = 4, n_images: int = 1) -> str:
    scene = "".join(f"<|scene_{i}|>" for i in range(per_image))
    cams = "".join(f"<|cam_{i}|>" for i in range(camera))
    return scene * n_images + cams


def parse_layout(layout_str: str) -> Tuple[int, int]:
    parts = [p.strip() for p in layout_str.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected layout 'm,c' (e.g. '2,4'), got {layout_str!r}")
    return int(parts[0]), int(parts[1])


def phi_to_compass8(phi_deg: float) -> Tuple[str, str]:
    """Map S-Mind heading `phi_deg` (0=away/forward, +90=right, -90=left, +-180=toward) to 8-way compass."""
    a = wrap_deg(phi_deg)
    if -22.5 <= a <= 22.5:
        return "away from the camera", "forward into the scene"
    if 22.5 < a <= 67.5:
        return "forward-right", "diagonally away and to the right"
    if 67.5 < a <= 112.5:
        return "to the right", "horizontally toward the right side of the image"
    if 112.5 < a <= 157.5:
        return "toward the camera-right", "diagonally toward the camera and right"
    if a > 157.5 or a <= -157.5:
        return "toward the camera", "facing back toward the camera"
    if -157.5 < a <= -112.5:
        return "toward the camera-left", "diagonally toward the camera and left"
    if -112.5 < a <= -67.5:
        return "to the left", "horizontally toward the left side of the image"
    return "forward-left", "diagonally away and to the left"


def format_spatial_prior(
    ref_name: str,
    px_100: int,
    py_100: int,
    phi_deg: float,
    prior_mode: str = "exact",
    rng: Optional[random.Random] = None,
    angle_jitter_deg: float = 0.0,
    px_jitter: int = 0,
) -> str:
    """Format the explicit [Spatial Prior] block for reference object location + semantic facing."""
    if prior_mode == "none":
        return ""
    u = int(np.clip(px_100 + (rng.randint(-px_jitter, px_jitter) if (rng and px_jitter > 0) else 0), 0, 100))
    v = int(np.clip(py_100 + (rng.randint(-px_jitter, px_jitter) if (rng and px_jitter > 0) else 0), 0, 100))
    phi = wrap_deg(phi_deg + (rng.uniform(-angle_jitter_deg, angle_jitter_deg) if (rng and angle_jitter_deg > 0) else 0.0))

    mode = prior_mode
    if mode == "mixed":
        mode = "exact" if (rng is None or rng.random() < 0.5) else "coarse8"

    dir_label, dir_desc = phi_to_compass8(phi)
    if mode == "exact":
        return (
            f"[Spatial Prior]\n"
            f"- Reference object ({ref_name}): image position=({u}, {v}) on a 0..100 grid; "
            f"semantic facing={dir_label} (heading {phi:+.0f} deg relative to camera forward; "
            f"0=away, +90=right, -90=left, +/-180=toward camera).\n"
        )
    if mode == "coarse8":
        return (
            f"[Spatial Prior]\n"
            f"- Reference object ({ref_name}): image position=({u}, {v}) on a 0..100 grid; "
            f"semantic facing={dir_label} ({dir_desc}).\n"
        )
    raise ValueError(f"Unknown prior_mode: {prior_mode!r}")


def extract_scene_geometry(record: Dict, flip_h: bool = False) -> Dict:
    """Extract exact Camera-0 gravity-frame coordinates, heading, and viewer-frame coordinates."""
    T0 = np.asarray(record["camera_exact"]["T_cv_c2w"], dtype=np.float64)
    c, r, f = smind_gravity_frame(T0)
    sign_x = -1.0 if flip_h else 1.0

    objs_cam0 = []
    for o in record["objects"]:
        p_w = np.asarray(o.get("actual_pos_world", o["pos"]), dtype=np.float64)
        d = p_w - c
        x_cam0 = float(d @ r) * sign_x
        y_cam0 = float(d @ f)
        z_cam0 = float(d[2])
        px_100, py_100 = int(o["center_px_100"][0]), int(o["center_px_100"][1])
        if flip_h:
            px_100 = int(np.clip(100 - px_100, 0, 100))
        objs_cam0.append(
            {
                "role": o["role"],
                "asset_id": o["asset_id"],
                "name": o["prompt_name"],
                "xy": [round(x_cam0, 4), round(y_cam0, 4)],
                "xyz": [round(x_cam0, 4), round(y_cam0, 4), round(z_cam0, 4)],
                "px_100": px_100,
                "py_100": py_100,
            }
        )

    ref = record["objects"][0]
    if "actual_forward_world" in ref:
        fwd_w = np.asarray(ref["actual_forward_world"], dtype=np.float64)
    else:
        yr = math.radians(float(ref["yaw_deg"]))
        fwd_w = np.array([math.cos(yr), math.sin(yr), 0.0], dtype=np.float64)
    vx = float(fwd_w[:2] @ r[:2]) * sign_x
    vy = float(fwd_w[:2] @ f[:2])
    phi_rad = math.atan2(vx, vy)
    phi_deg = wrap_deg(math.degrees(phi_rad))

    # Viewer-centric 2D coordinates (x_right, y_front) matching smind.model.views.viewer_frame
    c_p, s_p = math.cos(phi_rad), math.sin(phi_rad)
    rx, ry = objs_cam0[0]["xy"]
    viewer_xy = {}
    for o in objs_cam0[1:]:
        dx = o["xy"][0] - rx
        dy = o["xy"][1] - ry
        vx_local = dx * c_p - dy * s_p
        vy_local = dx * s_p + dy * c_p
        viewer_xy[o["role"]] = (round(vx_local, 4), round(vy_local, 4))

    return {
        "objects": objs_cam0,
        "ref_phi_deg": round(phi_deg, 2),
        "ref_phi_rad": phi_rad,
        "is_conflict": bool(abs(phi_deg) > 120.0),
        "viewer_xy": viewer_xy,
    }


def build_qa_fields(
    record: Dict,
    geom: Dict,
    flip_h: bool = False,
    swap_options: bool = False,
    style: str = "comfort",
    prior_mode: str = "exact",
    rng: Optional[random.Random] = None,
    angle_jitter_deg: float = 0.0,
    px_jitter: int = 0,
) -> Dict:
    """Build question text (with Spatial Prior), options list, and verified answer letter."""
    task = record["task"]
    ref = geom["objects"][0]
    ref_name = ref["name"]
    gt_key = flip_answer_key_horizontal(task, record["gt_answer_key"]) if flip_h else record["gt_answer_key"]

    prior_block = format_spatial_prior(
        ref_name=ref_name,
        px_100=ref["px_100"],
        py_100=ref["py_100"],
        phi_deg=geom["ref_phi_deg"],
        prior_mode=prior_mode,
        rng=rng,
        angle_jitter_deg=angle_jitter_deg,
        px_jitter=px_jitter,
    )

    if style == "mixed":
        use_3dsr = rng is not None and rng.random() < 0.40
    else:
        use_3dsr = style == "3dsrbench"

    if task == TASK_VISIBILITY:
        tgt_name = geom["objects"][1]["name"]
        if use_3dsr:
            q_templates = [
                f"From the {ref_name}'s perspective, is the {tgt_name} in front of or behind the {ref_name}?",
                f"Considering the direction the {ref_name} is facing, is the {tgt_name} located in front of the {ref_name} or behind the {ref_name}?",
            ]
            q_core = rng.choice(q_templates) if rng else q_templates[0]
            pos_txt, neg_txt = "in front of", "behind"
            gt_txt = pos_txt if gt_key == "visible" else neg_txt
            opt_a, opt_b = (neg_txt, pos_txt) if swap_options else (pos_txt, neg_txt)
            ans_letter = "A" if gt_txt == opt_a else "B"
        else:
            q_templates = [
                f"Is the {tgt_name} visible to the {ref_name} (in front of the {ref_name}) or not?",
                f"From the {ref_name}'s perspective, is the {tgt_name} visible ahead or not?",
            ]
            q_core = rng.choice(q_templates) if rng else q_templates[0]
            opt_a, opt_b = ("not", "visible") if swap_options else ("visible", "not")
            ans_letter = "A" if gt_key == opt_a else "B"
        task_label = "front_behind"
    else:
        t1, t2 = geom["objects"][1], geom["objects"][2]
        first, second = (t2, t1) if swap_options else (t1, t2)
        if task == TASK_LEFT_RIGHT:
            if use_3dsr:
                q_templates = [
                    f"Standing at the {ref_name}'s position and facing the same direction as the {ref_name}, which object is further to the left: the {first['name']} or the {second['name']}?",
                    f"From the {ref_name}'s viewpoint, between the {first['name']} and the {second['name']}, which one is more to the left?",
                ]
            else:
                q_templates = [
                    f"From the {ref_name}'s perspective, which object is more to the left?",
                    f"Looking from the {ref_name}'s viewpoint, is the {first['name']} or the {second['name']} further to the left?",
                ]
            task_label = "left_right"
        elif task == TASK_FACING:
            if use_3dsr:
                q_templates = [
                    f"Based on the orientation of the {ref_name}, which object is the {ref_name} facing more directly: the {first['name']} or the {second['name']}?",
                    f"Which object lies more directly in front of the {ref_name}'s facing direction, the {first['name']} or the {second['name']}?",
                ]
            else:
                q_templates = [
                    f"Which object is the {ref_name} facing?",
                    f"From the {ref_name}'s orientation, which object is it facing more directly?",
                ]
            task_label = "facing"
        else:
            raise ValueError(f"Unsupported task for S-Mind 3DSRBench mapping: {task}")
        q_core = rng.choice(q_templates) if rng else q_templates[0]
        opt_a, opt_b = first["name"], second["name"]
        ans_letter = "A" if gt_key == first["role"] else "B"

    options = [f"A. {opt_a}", f"B. {opt_b}"]
    return {
        "question": f"{prior_block}{q_core}",
        "question_core": q_core,
        "options": options,
        "answer": ans_letter,
        "gt_key": gt_key,
        "opt_a": opt_a,
        "opt_b": opt_b,
        "task_3dsr": task_label,
        "wording": "3dsrbench" if use_3dsr else "comfort",
    }


def _describe_side(x_right: float) -> str:
    if x_right < -0.25:
        return "to the left"
    if x_right > 0.25:
        return "to the right"
    return "near the center line"


def _describe_depth(y_front: float) -> str:
    if y_front > 0.25:
        return "in front"
    if y_front < -0.25:
        return "behind"
    return "nearly abreast"


def build_cot_response(
    record: Dict,
    geom: Dict,
    qa: Dict,
    mode: str,
    run_token_str: str,
    rng: random.Random,
) -> Tuple[str, List[Dict]]:
    """Generate geometrically verified CoT response for `bev_cot`, `ego_cot`, or `text_only`.

    Returns `(assistant_text, view_specs)`.
    For `bev_cot` and `ego_cot`, `assistant_text` contains EXACTLY ONE `run_token_str`
    matching `len(view_specs) == 1`. For `text_only`, no spatial tokens are inserted
    and `view_specs == []`.
    """
    task = record["task"]
    ref = geom["objects"][0]
    ref_name = ref["name"]
    phi_deg = geom["ref_phi_deg"]
    dir_label, _ = phi_to_compass8(phi_deg)
    viewer_xy = geom["viewer_xy"]
    tok = run_token_str if mode in ("bev_cot", "ego_cot") else ""

    if mode == "bev_cot":
        step1 = (
            f"Step 1: Locate the {ref_name} on the ground plane around image coordinates "
            f"({ref['px_100']}, {ref['py_100']}), facing {dir_label} ({phi_deg:+.0f} deg from camera forward)."
        )
        step2 = (
            f"Step 2: Transform the 3D scene into a top-down bird's-eye view (BEV) centered at the {ref_name} "
            f"with the {ref_name}'s facing direction aligned upward (+Y) and its right side along +X. {tok}"
        )
        frame_phrase = f"In this {ref_name}-centered BEV"
    elif mode == "ego_cot":
        step1 = (
            f"Step 1: Locate the {ref_name} at image coordinates ({ref['px_100']}, {ref['py_100']}), "
            f"facing {dir_label} ({phi_deg:+.0f} deg from camera forward)."
        )
        step2 = (
            f"Step 2: Imagine standing at the {ref_name}'s position and looking along its semantic forward "
            f"direction to transform into its first-person viewpoint. {tok}"
        )
        frame_phrase = f"From the {ref_name}'s first-person viewpoint"
    elif mode == "text_only":
        step1 = (
            f"Step 1: Locate the {ref_name} at image coordinates ({ref['px_100']}, {ref['py_100']}), "
            f"facing {dir_label} ({phi_deg:+.0f} deg from camera forward)."
        )
        step2 = (
            f"Step 2: Mentally rotate the scene into the {ref_name}'s coordinate frame with its facing "
            f"direction as forward (+Y) and its right side as +X."
        )
        frame_phrase = f"In the {ref_name}'s oriented frame"
    else:
        raise ValueError(f"Unknown CoT mode: {mode!r}")

    if task == TASK_VISIBILITY:
        if ("visible" if viewer_xy["target_1"][1] > 0 else "not") != qa["gt_key"]:
            raise ValueError(f"Inconsistent visibility: {record['scene_id']}")
        tgt = geom["objects"][1]
        tx, ty = viewer_xy[tgt["role"]]
        if ty > 0.0:
            step3 = (
                f"Step 3: {frame_phrase}, the {tgt['name']} lies at (right={tx:+.2f}m, front={ty:+.2f}m), "
                f"which is clearly in front of the {ref_name} ({_describe_side(tx)}) and visible along its forward direction."
            )
        else:
            step3 = (
                f"Step 3: {frame_phrase}, the {tgt['name']} lies at (right={tx:+.2f}m, front={ty:+.2f}m), "
                f"which is behind the {ref_name} (negative forward coordinate) and therefore not visible ahead."
            )
    elif task == TASK_LEFT_RIGHT:
        t1, t2 = geom["objects"][1], geom["objects"][2]
        x1, y1 = viewer_xy[t1["role"]]
        x2, y2 = viewer_xy[t2["role"]]
        left_obj = t1 if x1 < x2 else t2
        if left_obj["role"] != qa["gt_key"]:
            raise ValueError(f"Inconsistent left/right: {record['scene_id']}")
        right_obj = t2 if x1 < x2 else t1
        lx, ly = viewer_xy[left_obj["role"]]
        rx_v, ry_v = viewer_xy[right_obj["role"]]
        step3 = (
            f"Step 3: {frame_phrase}, the {left_obj['name']} is at (right={lx:+.2f}m, front={ly:+.2f}m) "
            f"while the {right_obj['name']} is at (right={rx_v:+.2f}m, front={ry_v:+.2f}m). "
            f"Since {lx:+.2f}m < {rx_v:+.2f}m along the right axis, the {left_obj['name']} is further to the left."
        )
    elif task == TASK_FACING:
        t1, t2 = geom["objects"][1], geom["objects"][2]
        x1, y1 = viewer_xy[t1["role"]]
        x2, y2 = viewer_xy[t2["role"]]
        ang1 = abs(math.degrees(math.atan2(x1, y1)))
        ang2 = abs(math.degrees(math.atan2(x2, y2)))
        front_obj, back_obj = (t1, t2) if ang1 < ang2 else (t2, t1)
        if front_obj["role"] != qa["gt_key"]:
            raise ValueError(f"Inconsistent facing: {record['scene_id']}")
        f_ang, b_ang = (ang1, ang2) if ang1 < ang2 else (ang2, ang1)
        fx, fy = viewer_xy[front_obj["role"]]
        bx, by = viewer_xy[back_obj["role"]]
        step3 = (
            f"Step 3: {frame_phrase}, the {front_obj['name']} is at (right={fx:+.2f}m, front={fy:+.2f}m, "
            f"{f_ang:.0f} deg off the forward axis, {_describe_depth(fy)}), whereas the {back_obj['name']} is at "
            f"(right={bx:+.2f}m, front={by:+.2f}m, {b_ang:.0f} deg off-axis, {_describe_depth(by)}). "
            f"Thus the {ref_name} is facing the {front_obj['name']}."
        )
    else:
        raise ValueError(task)

    # Minor deterministic phrasing variation to avoid overfitting to a single token sequence
    concl_templates = [
        f"Therefore, the correct option is {qa['answer']}.\n<answer>{qa['answer']}</answer>",
        f"Hence, option {qa['answer']} is correct.\n<answer>{qa['answer']}</answer>",
    ]
    concl = rng.choice(concl_templates)
    text = f"{step1}\n{step2}\n{step3}\n{concl}"

    if mode in ("bev_cot", "ego_cot"):
        # Native smind.model.views.resolve() spec: stand at objects[0] facing cams[0] + phi_deg!
        specs = [{"kind": "object", "at_object": 0, "facing_image": 0, "facing_turn_deg": phi_deg}]
    else:
        specs = []
    return text, specs


def load_comfort_metadata(comfort_dir: Path, split: str) -> List[Dict]:
    """Load COMFORT# Grouped3 metadata JSONL for a split (`train`, `val`, `test_comfort`).

    Supports both sharded Grouped3 releases (`metadata/<split>_shard_*.jsonl`) and
    merged single-file releases (`metadata/<split>.jsonl`).
    """
    meta_dir = comfort_dir / "metadata"
    if meta_dir.is_dir():
        shard_files = sorted(meta_dir.glob(f"{split}_shard_*.jsonl"))
        if shard_files:
            rows = []
            for path in shard_files:
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            r = json.loads(line)
                            if r.get("task") in TARGET_TASKS:
                                rows.append(r)
            return rows

    candidates = [
        comfort_dir / "metadata" / f"{split}.jsonl",
        comfort_dir / f"{split}" / "metadata.jsonl",
        comfort_dir / f"metadata_{split}.jsonl",
    ]
    for path in candidates:
        if path.exists():
            rows = [json.loads(line) for line in open(path, "r", encoding="utf-8") if line.strip()]
            return [r for r in rows if r.get("task") in TARGET_TASKS]

    # Generic fallback: scan metadata/*.jsonl and filter by `split` field
    if meta_dir.is_dir():
        all_jsonl = sorted(meta_dir.glob("*.jsonl"))
        if all_jsonl:
            rows = []
            for path in all_jsonl:
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            r = json.loads(line)
                            if r.get("split") == split and r.get("task") in TARGET_TASKS:
                                rows.append(r)
            if rows:
                return rows

    raise FileNotFoundError(
        f"Metadata JSONL for split {split!r} not found under {comfort_dir} "
        f"(checked metadata/{split}_shard_*.jsonl and {candidates})"
    )


def extract_shards_if_needed(
    comfort_dir: Path,
    image_root: Path,
    splits: Sequence[str],
    needed_scene_ids: Optional[set] = None,
    include_allo: bool = False,
) -> int:
    """Extract required `.jpg` images from Grouped3 `shards/<split>_shard_*.tar` into `image_root`.

    Skips files already present on disk so repeated runs are instant.
    """
    shards_dir = comfort_dir / "shards"
    if not shards_dir.is_dir():
        return 0
    extracted = 0
    allowed_names = {"rgb.jpg", "rgb_flip.jpg"}
    if include_allo:
        allowed_names.add("allo_view.jpg")

    for split in splits:
        tars = sorted(shards_dir.glob(f"{split}_shard_*.tar"))
        for tar_path in tars:
            with tarfile.open(tar_path, "r") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    rel = Path(member.name)
                    if rel.name not in allowed_names:
                        continue
                    # Grouped3 tar paths are `images/<scene_id>/<file>.jpg`
                    scene_id = rel.parent.name
                    if needed_scene_ids is not None and scene_id not in needed_scene_ids:
                        continue
                    if scene_id in (".", "..") or len(rel.parts) not in (2, 3) or rel.is_absolute() or ".." in rel.parts:
                        raise ValueError(f"Unexpected TAR member: {member.name}")
                    dst = image_root / "images" / scene_id / rel.name
                    if dst.exists():
                        continue
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    f_in = tf.extractfile(member)
                    if f_in is not None:
                        dst.write_bytes(f_in.read())
                        extracted += 1
    return extracted


def resolve_scene_image(comfort_dir: Path, image_root: Path, scene_id: str, filename: str) -> Path:
    """Resolve an image path (`rgb.jpg`, `rgb_flip.jpg`, `allo_view.jpg`), creating `rgb_flip.jpg` if needed."""
    for base in (image_root, comfort_dir):
        p = base / "images" / scene_id / filename
        if p.exists():
            return p.resolve()
        p2 = base / scene_id / filename
        if p2.exists():
            return p2.resolve()

    if filename == "rgb_flip.jpg":
        rgb_path = resolve_scene_image(comfort_dir, image_root, scene_id, "rgb.jpg")
        dst = image_root / "images" / scene_id / "rgb_flip.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            img = Image.open(rgb_path)
            img.transpose(Image.FLIP_LEFT_RIGHT).save(dst, quality=95)
        return dst.resolve()

    raise FileNotFoundError(f"Image not found for scene={scene_id}, file={filename} under {image_root} or {comfort_dir}")


def make_gray_image(src_path: Path, gray_dir: Path) -> Path:
    h = hashlib.sha1(str(src_path).encode("utf-8")).hexdigest()[:20]
    out = gray_dir / f"{h}.png"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src_path) as im:
            size = im.size
        Image.new("RGB", size, (128, 128, 128)).save(out)
    return out.resolve()


def write_parquet_or_fallback(df: pd.DataFrame, path: Path) -> Path:
    """Write DataFrame to Parquet (requires pyarrow/fastparquet); falls back to `.parquet.jsonl` if unavailable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
        return path
    except ImportError:
        fb = path.with_suffix(".parquet.jsonl")
        with open(fb, "w", encoding="utf-8") as f:
            for rec in df.to_dict(orient="records"):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[WARN] pyarrow not installed; wrote fallback JSONL {fb} instead of {path}", flush=True)
        return fb


def build_map_entry(
    record: Dict,
    geom: Dict,
    image_paths: List[str],
    set_id: str,
    question_id: str,
    include_allo: bool = False,
) -> Dict:
    """Build native S-Mind map dictionary (`maps.jsonl` row) for `GroupedGeometry` & `Terms`."""
    views = [{"xy": [0.0, 0.0], "facing": [0.0, 1.0]}]
    if include_allo and "allo_camera" in record and len(image_paths) >= 2:
        T0 = np.asarray(record["camera_exact"]["T_cv_c2w"], dtype=np.float64)
        c0, r0, f0 = smind_gravity_frame(T0)
        ac = record["allo_camera"]
        T1 = look_at_c2w_opencv(ac["cam_pos"], ac["look_at"])
        c1, _r1, f1 = smind_gravity_frame(T1)
        d1 = c1 - c0
        views.append(
            {
                "xy": [round(float(d1 @ r0), 4), round(float(d1 @ f0), 4)],
                "facing": [round(float(f1[:2] @ r0[:2]), 4), round(float(f1[:2] @ f0[:2]), 4)],
            }
        )
    return {
        "set_id": set_id,
        "question_id": question_id,
        "source": "comfort_sharp",
        "task": record["task"],
        "images": image_paths,
        "n_views": len(image_paths),
        "metric": True,
        "objects": [{"name": o["name"], "xy": o["xy"]} for o in geom["objects"]],
        "views": views,
    }


def _select_stratified_scenes(records: List[Dict], n_scenes: int, seed: int) -> List[Dict]:
    if n_scenes <= 0 or n_scenes >= len(records):
        return list(records)
    rng = random.Random(seed)
    by_task: Dict[str, List[Dict]] = {t: [] for t in TARGET_TASKS}
    for r in records:
        by_task[r["task"]].append(r)
    per_task = n_scenes // len(TARGET_TASKS)
    rem = n_scenes - per_task * len(TARGET_TASKS)
    picked: List[Dict] = []
    for idx, t in enumerate(TARGET_TASKS):
        pool = list(by_task[t])
        rng.shuffle(pool)
        take = min(len(pool), per_task + (1 if idx < rem else 0))
        picked.extend(pool[:take])
    rng.shuffle(picked)
    return picked


def _build_sft_rows_for_split(
    records: List[Dict],
    comfort_dir: Path,
    image_root: Path,
    mode: str,
    run_str: str,
    prior_mode: str,
    style: str,
    seed: int,
    include_flip: bool,
    extra_swap_rows: int = 0,
    angle_jitter_deg: float = 0.0,
    px_jitter: int = 0,
) -> Tuple[pd.DataFrame, List[Dict], List[List[Dict]]]:
    rng = random.Random(seed)
    parquet_rows: List[Dict] = []
    map_rows: List[Dict] = []
    target_specs: List[List[Dict]] = []

    def add_one(rec: Dict, flip_h: bool, swap_options: bool, suffix_tag: str) -> None:
        sid = rec["scene_id"]
        set_id = f"{sid}_flip" if flip_h else sid
        img_name = "rgb_flip.jpg" if flip_h else "rgb.jpg"
        img_path = str(resolve_scene_image(comfort_dir, image_root, sid, img_name))
        geom = extract_scene_geometry(rec, flip_h=flip_h)
        qa = build_qa_fields(
            record=rec,
            geom=geom,
            flip_h=flip_h,
            swap_options=swap_options,
            style=style,
            prior_mode=prior_mode,
            rng=rng,
            angle_jitter_deg=angle_jitter_deg,
            px_jitter=px_jitter,
        )
        ans_text, specs = build_cot_response(rec, geom, qa, mode=mode, run_token_str=run_str, rng=rng)
        options_str = "\n".join(qa["options"])
        prefix_tok = run_str if mode in ("bev_cot", "ego_cot") else ""
        user_content = f"<image>{prefix_tok}{qa['question']}\n{options_str}\n{SMIND_SUFFIX}"
        qid = f"{sid}_{suffix_tag}"

        parquet_rows.append(
            {
                "messages": [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": ans_text},
                ],
                "images": [{"image": img_path}],
                "enable_thinking": False,
                "question_id": qid,
                "source": "comfort_sharp",
                "task": rec["task"],
            }
        )
        map_rows.append(build_map_entry(rec, geom, [img_path], set_id=set_id, question_id=qid))
        target_specs.append(specs)

    for idx, rec in enumerate(records):
        # Deterministic 50/50 option swap so A and B answers remain balanced
        swap_orig = bool((idx % 2) == 1)
        add_one(rec, flip_h=False, swap_options=swap_orig, suffix_tag="orig")
        if include_flip:
            add_one(rec, flip_h=True, swap_options=not swap_orig, suffix_tag="flip")

    if extra_swap_rows > 0:
        pool = list(records)
        rng.shuffle(pool)
        for idx, rec in enumerate(pool[:extra_swap_rows]):
            add_one(rec, flip_h=(idx % 2 == 1), swap_options=True, suffix_tag="swap")

    return pd.DataFrame(parquet_rows), map_rows, target_specs


def _build_fusion_map_files(
    records: List[Dict],
    comfort_dir: Path,
    image_root: Path,
    fusion_dir: Path,
    split_name: str,
    run_str: str,
    include_gray: bool = False,
    include_allo: bool = False,
) -> Dict[str, int]:
    fusion_dir.mkdir(parents=True, exist_ok=True)
    gray_dir = fusion_dir / "gray"
    maps_out: List[Dict] = []
    pq_out: List[Dict] = []

    for rec in records:
        sid = rec["scene_id"]
        rgb_path = resolve_scene_image(comfort_dir, image_root, sid, "rgb.jpg")
        img_paths = [str(rgb_path)]
        if include_allo and "allo_camera" in rec:
            try:
                allo_path = resolve_scene_image(comfort_dir, image_root, sid, "allo_view.jpg")
                img_paths.append(str(allo_path))
            except FileNotFoundError:
                pass
        geom = extract_scene_geometry(rec, flip_h=False)
        n_views = len(img_paths)
        set_id = f"{sid}_2v" if n_views == 2 else sid
        m_row = build_map_entry(rec, geom, img_paths, set_id=set_id, question_id=set_id, include_allo=(n_views == 2))
        maps_out.append(m_row)
        per_img = len(run_str.split("<|cam_0|>")[0].split("<|scene_")) - 1
        cams_part = "<|cam_0|>" + run_str.split("<|cam_0|>")[1]
        scene_part = "".join(f"<|scene_{i}|>" for i in range(per_img))
        run_nv = scene_part * n_views + cams_part
        pq_out.append(
            {
                "messages": [
                    {"role": "user", "content": "<image>" * n_views + run_nv},
                    {"role": "assistant", "content": "OK"},
                ],
                "images": [{"image": p} for p in img_paths],
                "enable_thinking": False,
                "question_id": set_id,
                "source": "comfort_sharp_map",
                "task": rec["task"],
            }
        )

    def _dump(name: str, m_rows: List[Dict], p_rows: List[Dict]) -> None:
        with open(fusion_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in m_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        write_parquet_or_fallback(pd.DataFrame(p_rows), fusion_dir / f"{name}.parquet")

    base_name = f"maps_comfort_{split_name}"
    _dump(base_name, maps_out, pq_out)
    counts = {base_name: len(maps_out)}

    if include_gray:
        gray_maps, gray_pq = [], []
        for m_row, p_row in zip(maps_out, pq_out):
            g_imgs = [str(make_gray_image(Path(p), gray_dir)) for p in m_row["images"]]
            gray_maps.append(dict(m_row, images=g_imgs))
            gray_pq.append(dict(p_row, images=[{"image": p} for p in g_imgs]))
        _dump(f"{base_name}_gray", gray_maps, gray_pq)
        counts[f"{base_name}_gray"] = len(gray_maps)

    return counts


def _build_eval_jsonl(
    records: List[Dict],
    comfort_dir: Path,
    image_root: Path,
    out_path: Path,
    prior_mode: str,
    style: str,
) -> Dict:
    """Build 4x FlipEval JSONL compatible with both `smind.eval.generate_ours` and `smind_eval_comfort.py`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    variants = [
        ("orig", False, False),
        ("swap", False, True),
        ("flip", True, False),
        ("flip_swap", True, True),
    ]
    rows: List[Dict] = []
    conflict_count = 0
    task_counts: Counter = Counter()
    original = {}
    qa_path = comfort_dir / "annotations" / "qa_test_comfort.jsonl"
    if style == "comfort" and qa_path.is_file():
        for q in map(json.loads, qa_path.read_text(encoding="utf8").splitlines()):
            key = (q["scene_id"], bool(q["flip_h"]), bool(q["swap_options"]))
            if key in original:
                raise ValueError(f"Duplicate test QA: {key}")
            original[key] = q

    for rec in records:
        sid = rec["scene_id"]
        for v_name, flip_h, swap_opt in variants:
            img_name = "rgb_flip.jpg" if flip_h else "rgb.jpg"
            img_path = str(resolve_scene_image(comfort_dir, image_root, sid, img_name))
            geom = extract_scene_geometry(rec, flip_h=flip_h)
            qa = build_qa_fields(
                record=rec,
                geom=geom,
                flip_h=flip_h,
                swap_options=swap_opt,
                style=style,
                prior_mode=prior_mode,
                rng=None,
            )
            if original:
                q = original[(sid, flip_h, swap_opt)]
                if qa["answer"] != q["answer_letter"] or qa["gt_key"] != q["gt_key"]:
                    raise ValueError(f"Original QA mismatch: {q['qid']}")
                prior = format_spatial_prior(geom["objects"][0]["name"],
                    geom["objects"][0]["px_100"], geom["objects"][0]["py_100"],
                    geom["ref_phi_deg"], prior_mode=prior_mode)
                qa["question"] = prior + q["question"]
                qa["options"] = [f"A. {q['A']}", f"B. {q['B']}"]
            set_id = f"{sid}_flip" if flip_h else sid
            if geom["is_conflict"]:
                conflict_count += 1
            task_counts[rec["task"]] += 1
            rows.append(
                {
                    "question_id": f"{sid}__{v_name}",
                    "scene_id": sid,
                    "set_id": set_id,
                    "eval_variant": v_name,
                    "flip_h": flip_h,
                    "swap_options": swap_opt,
                    "source": "comfort_sharp",
                    "task": rec["task"],
                    "task_3dsr": qa["task_3dsr"],
                    "images": [img_path],
                    "question": qa["question"],
                    "options": qa["options"],
                    "answer": qa["answer"],
                    "gt_key": qa["gt_key"],
                    "ref_name": geom["objects"][0]["name"],
                    "ref_phi_deg": geom["ref_phi_deg"],
                    "is_conflict": geom["is_conflict"],
                    "objects_cam0": [{"name": o["name"], "xy": o["xy"]} for o in geom["objects"]],
                    "viewer_xy": {k: list(v) for k, v in geom["viewer_xy"].items()},
                    "specs": [{"kind": "object", "at_object": 0, "facing_image": 0, "facing_turn_deg": geom["ref_phi_deg"]}],
                }
            )

    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"n_rows": len(rows), "n_scenes": len(records), "conflict_rows": conflict_count, "tasks": dict(task_counts)}


def export_comfort_to_smind(
    comfort_dir: Path,
    assets_dir: Path,
    out_dir: Path,
    scale: str = "full24k",
    prior_mode: str = "mixed",
    style: str = "mixed",
    layout: str = "2,4",
    modes: Sequence[str] = ("bev_cot", "ego_cot", "text_only"),
    sub_res: int = 3,
    device: str = "auto",
    seed: int = 17,
    angle_jitter_deg: float = 4.0,
    px_jitter: int = 2,
    include_multiview_allo: bool = False,
    limit_val: int = 0,
    limit_test: int = 0,
    image_dir: Optional[Path] = None,
) -> Dict:
    """Full end-to-end export from COMFORT# Grouped3 to S-Mind artifacts."""
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    image_root = (image_dir or (out_dir / "images")).resolve()
    image_root.mkdir(parents=True, exist_ok=True)
    m_tok, c_tok = parse_layout(layout)
    run_str = layout_run_string(m_tok, c_tok, n_images=1)

    train_all = load_comfort_metadata(comfort_dir, "train")
    val_all = load_comfort_metadata(comfort_dir, "val")
    test_all = load_comfort_metadata(comfort_dir, "test_comfort")

    target_train_rows = SCALE_TRAIN_TARGETS[scale]
    if scale in ("smoke", "pilot", "medium", "full24k"):
        n_train_scenes = min(len(train_all), target_train_rows // 2)
        extra_swap = 0
    else:  # full36k
        n_train_scenes = len(train_all)
        extra_swap = max(0, target_train_rows - 2 * len(train_all))

    train_recs = _select_stratified_scenes(train_all, n_train_scenes, seed=seed)
    val_recs = _select_stratified_scenes(val_all, limit_val or (12 if scale == "smoke" else 0), seed + 1)
    test_recs = _select_stratified_scenes(test_all, limit_test or (12 if scale == "smoke" else 0), seed + 2)
    # IDs and object combinations must remain disjoint in the actual input release.
    owner, groups = {}, {}
    for split, recs in (("train", train_all), ("val", val_all), ("test_comfort", test_all)):
        for r in recs:
            sid = r["scene_id"]
            if sid in owner:
                raise ValueError(f"Duplicate scene ID: {sid}")
            owner[sid] = split
            if "asset_group" in r:
                group = tuple(sorted(o["asset_id"] for o in r["objects"]))
                if groups.setdefault(group, split) != split:
                    raise ValueError(f"Asset group leakage: {group}")
                if r.get("blender_verified_gt") != r["gt_answer_key"]:
                    raise ValueError(f"Unverified scene label: {sid}")
    source_hash = hashlib.sha256()
    for rec in train_recs + val_recs + test_recs:
        source_hash.update(json.dumps(rec, sort_keys=True).encode())
    for aid in sorted({o["asset_id"] for r in train_recs + val_recs + test_recs for o in r["objects"]}):
        source_hash.update((assets_dir / (aid+".glb")).read_bytes())


    needed_ids = {r["scene_id"] for r in (train_recs + val_recs + test_recs)}
    print(
        f"[EXPORT] Selected scenes: train={len(train_recs)} (scale={scale}), "
        f"val={len(val_recs)}, test={len(test_recs)}",
        flush=True,
    )

    n_ext = extract_shards_if_needed(
        comfort_dir=comfort_dir,
        image_root=image_root,
        splits=("train", "val", "test_comfort"),
        needed_scene_ids=needed_ids,
        include_allo=include_multiview_allo,
    )
    if n_ext > 0:
        print(f"[EXPORT] Extracted {n_ext} images from Grouped3 shards into {image_root}", flush=True)

    # 1. Mesh-derived 3D token points via smind_raycast.py
    needed_assets = [o["asset_id"] for r in (train_recs + val_recs + test_recs) for o in r["objects"]]
    meshes: Dict[str, RaycastMesh] = load_asset_meshes(assets_dir, needed_assets)
    token_dir = out_dir / "geometry" / "token"
    token_dir.mkdir(parents=True, exist_ok=True)

    raycast_stats: Dict[str, Dict] = {}
    for split_name, recs, do_flip, do_allo in (
        ("train", train_recs, True, include_multiview_allo),
        ("val", val_recs, False, False),
        ("test", test_recs, True, False),
    ):
        t0 = time.time()
        entries = []
        for idx, rec in enumerate(recs):
            grids, views = raycast_scene_record(
                rec, meshes, include_allo=False, sub_res=sub_res, device=device
            )
            sid = rec["scene_id"]
            entries.append((sid, grids, views))
            if do_flip:
                f_pts = flip_token_points(views[0], grids[0][0], grids[0][1])
                entries.append((f"{sid}_flip", [grids[0]], [f_pts]))
            if do_allo and "allo_camera" in rec:
                g2, v2 = raycast_scene_record(
                    rec, meshes, include_allo=True, sub_res=sub_res, device=device
                )
                entries.append((f"{sid}_2v", g2, v2))
            if (idx + 1) % 500 == 0 or (idx + 1) == len(recs):
                dt = time.time() - t0
                print(
                    f"[RAYCAST:{split_name}] {idx + 1}/{len(recs)} ({(idx + 1) / max(dt, 1e-6):.1f} sc/s)",
                    flush=True,
                )
        npz_path = token_dir / f"points_comfort_{split_name}.npz"
        raycast_stats[split_name] = save_smind_token_points_npz(npz_path, entries)
        print(f"[OK] {npz_path.name}: {json.dumps(raycast_stats[split_name])}", flush=True)

    # 2. Fusion / Probe maps (maps_comfort_{train,val,val_gray})
    fusion_dir = out_dir / "fusion"
    fusion_counts: Dict[str, int] = {}
    fusion_counts.update(
        _build_fusion_map_files(train_recs, comfort_dir, image_root, fusion_dir, "train", run_str, include_gray=False)
    )
    fusion_counts.update(
        _build_fusion_map_files(val_recs, comfort_dir, image_root, fusion_dir, "val", run_str, include_gray=True)
    )
    if include_multiview_allo:
        fusion_counts.update(
            _build_fusion_map_files(
                train_recs, comfort_dir, image_root, fusion_dir, "train_2view", run_str, include_allo=True
            )
        )

    # 3. Perspective SFT datasets (bev_cot, ego_cot, text_only)
    persp_root = out_dir / "perspective"
    persp_stats: Dict[str, Dict] = {}
    for mode in modes:
        mode_dir = persp_root / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        tr_df, tr_maps, tr_specs = _build_sft_rows_for_split(
            records=train_recs,
            comfort_dir=comfort_dir,
            image_root=image_root,
            mode=mode,
            run_str=run_str,
            prior_mode=prior_mode,
            style=style,
            seed=seed,
            include_flip=True,
            extra_swap_rows=extra_swap,
            angle_jitter_deg=angle_jitter_deg if prior_mode == "mixed" else 0.0,
            px_jitter=px_jitter if prior_mode == "mixed" else 0,
        )
        va_df, va_maps, va_specs = _build_sft_rows_for_split(
            records=val_recs,
            comfort_dir=comfort_dir,
            image_root=image_root,
            mode=mode,
            run_str=run_str,
            prior_mode="exact" if prior_mode == "mixed" else prior_mode,
            style="comfort",
            seed=seed + 101,
            include_flip=False,
            extra_swap_rows=0,
            angle_jitter_deg=0.0,
            px_jitter=0,
        )
        for s_name, df, m_rows, s_rows in (
            ("train", tr_df, tr_maps, tr_specs),
            ("heldout", va_df, va_maps, va_specs),
        ):
            write_parquet_or_fallback(df, mode_dir / f"{s_name}_z.parquet")
            with open(mode_dir / f"{s_name}_maps.jsonl", "w", encoding="utf-8") as f:
                for m in m_rows:
                    f.write(json.dumps(m, ensure_ascii=False) + "\n")
            (mode_dir / f"{s_name}_targets.json").write_text(json.dumps(s_rows), encoding="utf-8")

        persp_stats[mode] = {
            "train_rows": len(tr_df),
            "heldout_rows": len(va_df),
            "train_spatial_runs": sum(len(s) for s in tr_specs),
            "heldout_spatial_runs": sum(len(s) for s in va_specs),
        }
        print(f"[OK] perspective/{mode}: {json.dumps(persp_stats[mode])}", flush=True)

    # 4. 4x FlipEval JSONL test sets
    eval_dir = out_dir / "eval"
    eval_stats = {
        "exact_prior": _build_eval_jsonl(
            test_recs, comfort_dir, image_root, eval_dir / "comfort_test_exact_prior.jsonl", "exact", "comfort"
        ),
        "coarse8_prior": _build_eval_jsonl(
            test_recs, comfort_dir, image_root, eval_dir / "comfort_test_coarse8_prior.jsonl", "coarse8", "comfort"
        ),
        "3dsr_prior": _build_eval_jsonl(
            test_recs, comfort_dir, image_root, eval_dir / "comfort_test_3dsr_prior.jsonl", "exact", "3dsrbench"
        ),
        "noprior": _build_eval_jsonl(
            test_recs, comfort_dir, image_root, eval_dir / "comfort_test_noprior.jsonl", "none", "comfort"
        ),
    }

    manifest = {
        "source_fingerprint": source_hash.hexdigest(),
        "comfort_dir": str(comfort_dir.resolve()),
        "out_dir": str(out_dir.resolve()),
        "image_root": str(image_root),
        "token_dir": str(token_dir.resolve()),
        "layout": layout,
        "scale": scale,
        "prior_mode": prior_mode,
        "style": style,
        "raycast": raycast_stats,
        "fusion": fusion_counts,
        "perspective": persp_stats,
        "eval": eval_stats,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Exported COMFORT# -> S-Mind manifest in {manifest['elapsed_sec']}s -> {out_dir / 'manifest.json'}")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Export COMFORT# Grouped3 dataset into S-Mind training/eval format.")
    ap.add_argument("--comfort_dir", type=str, required=True, help="Root dir of COMFORT# Grouped3 dataset.")
    ap.add_argument("--assets_dir", type=str, default="assets/normalized", help="Normalized *.glb assets directory.")
    ap.add_argument("--out", type=str, required=True, help="Output S-Mind data directory.")
    ap.add_argument("--image_dir", type=str, default=None, help="Optional extracted images root (default: <out>/images).")
    ap.add_argument("--scale", type=str, default="full24k", choices=sorted(SCALE_TRAIN_TARGETS))
    ap.add_argument("--prior_mode", type=str, default="mixed", choices=["exact", "coarse8", "mixed", "none"])
    ap.add_argument("--style", type=str, default="mixed", choices=["mixed", "comfort", "3dsrbench"])
    ap.add_argument("--layout", type=str, default="2,4")
    ap.add_argument("--modes", nargs="+", default=["bev_cot", "ego_cot", "text_only"])
    ap.add_argument("--sub_res", type=int, default=3)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--angle_jitter_deg", type=float, default=4.0)
    ap.add_argument("--px_jitter", type=int, default=2)
    ap.add_argument("--include_multiview_allo", action="store_true")
    ap.add_argument("--limit_val", type=int, default=0)
    ap.add_argument("--limit_test", type=int, default=0)
    args = ap.parse_args(argv)

    export_comfort_to_smind(
        comfort_dir=Path(args.comfort_dir),
        assets_dir=Path(args.assets_dir),
        out_dir=Path(args.out),
        scale=args.scale,
        prior_mode=args.prior_mode,
        style=args.style,
        layout=args.layout,
        modes=args.modes,
        sub_res=args.sub_res,
        device=args.device,
        seed=args.seed,
        angle_jitter_deg=args.angle_jitter_deg,
        px_jitter=args.px_jitter,
        include_multiview_allo=args.include_multiview_allo,
        limit_val=args.limit_val,
        limit_test=args.limit_test,
        image_dir=Path(args.image_dir) if args.image_dir else None,
    )


if __name__ == "__main__":
    main()
