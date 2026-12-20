"""Offline unit & integration tests for the COMFORT# -> S-Mind (4B & 9B) A100 pipeline."""

from __future__ import annotations

import ast
import os
import csv
import base64
import io
import json
import math
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from comfortsharp_gen.constants import TASK_FACING, TASK_LEFT_RIGHT, TASK_VISIBILITY
from comfortsharp_gen.geometry import (
    compute_ground_truth_label,
    default_pinhole_K,
    look_at_c2w_opencv,
    project_world_point_to_image,
    world_to_viewer_2d,
    yaw_to_forward,
)
from comfortsharp_gen.smind_3dsrbench_adapter import adapt_3dsrbench_rows, classify_3dsr_subtask, read_circular_tsv
from comfortsharp_gen.smind_eval_comfort import (
    extract_answer_letter,
    patch_grouped_geometry_n1,
    score_predictions,
)
from comfortsharp_gen.smind_export import (
    export_comfort_to_smind,
    extract_scene_geometry,
    layout_run_string,
    load_comfort_metadata,
)
from comfortsharp_gen.smind_raycast import (
    SMIND_MAX_CELLS,
    SMIND_MAX_VIEWS,
    flip_token_points,
    load_asset_meshes,
    raycast_scene_record,
    save_smind_token_points_npz,
    world_to_smind_floor,
)
from comfortsharp_gen.smind_train_runner import parse_args as parse_runner_args, PerspectiveTerms, check_token_maps, _sync_backup, _complete_step_checkpoints

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets" / "normalized"
SMIND_CONFIG_DIR = REPO_ROOT / "configs" / "smind"
COLAB_NB = REPO_ROOT / "notebooks" / "COMFORTSharp_SMind_A100_Colab.ipynb"


def _make_synthetic_record(scene_id: str, split: str, task: str, ref_yaw: float, targets_spec):
    K = default_pinhole_K(512, 512, focal_mm=50.0)
    T0 = look_at_c2w_opencv((12.0, 0.0, 3.0), (0.0, 0.0, 0.5))
    objs = []
    ref_pos = (0.0, 0.0, 0.0)
    ref_fwd = yaw_to_forward(ref_yaw)
    ref_proj = project_world_point_to_image((0.0, 0.0, 0.6), T0, K, 512, 512)
    objs.append(
        {
            "role": "viewer",
            "asset_id": "Refrigerator",
            "prompt_name": "refrigerator",
            "pos": list(ref_pos),
            "yaw_deg": ref_yaw,
            "actual_pos_world": list(ref_pos),
            "actual_forward_world": [round(float(x), 5) for x in ref_fwd],
            "center_px_100": [ref_proj["px_100"], ref_proj["py_100"]],
            "depth_m": ref_proj["depth"],
        }
    )
    gt_targets = []
    for role, aid, pname, pos, yaw in targets_spec:
        tfwd = yaw_to_forward(yaw)
        tproj = project_world_point_to_image((pos[0], pos[1], 0.5), T0, K, 512, 512)
        objs.append(
            {
                "role": role,
                "asset_id": aid,
                "prompt_name": pname,
                "pos": list(pos),
                "yaw_deg": yaw,
                "actual_pos_world": list(pos),
                "actual_forward_world": [round(float(x), 5) for x in tfwd],
                "center_px_100": [tproj["px_100"], tproj["py_100"]],
                "depth_m": tproj["depth"],
            }
        )
        gt_targets.append({"role": role, "prompt_name": pname, "pos": pos})

    gt_key, _diag = compute_ground_truth_label(task, ref_pos, ref_yaw, gt_targets)
    return {
        "scene_id": scene_id,
        "split": split,
        "task": task,
        "gt_answer_key": gt_key,
        "blender_verified_gt": gt_key,
        "camera_exact": {
            "K": K.tolist(),
            "T_cv_c2w": T0.tolist(),
            "resolution": [512, 512],
        },
        "objects": objs,
        "renders": {
            "rgb": f"images/{scene_id}/rgb.jpg",
            "rgb_flip": f"images/{scene_id}/rgb_flip.jpg",
        },
    }


def _write_tar_with_dummy_jpegs(tar_path: Path, scene_ids, include_flip: bool = True):
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    Image.new("RGB", (512, 512), (120, 130, 140)).save(buf, format="JPEG", quality=85)
    jpg_bytes = buf.getvalue()
    with tarfile.open(tar_path, "w") as tf:
        for sid in scene_ids:
            names = [f"images/{sid}/rgb.jpg"] + ([f"images/{sid}/rgb_flip.jpg"] if include_flip else [])
            for name in names:
                info = tarfile.TarInfo(name=name)
                info.size = len(jpg_bytes)
                tf.addfile(info, io.BytesIO(jpg_bytes))


class TestSMindPipeline(unittest.TestCase):
    def test_glb_loader_and_raycaster_accuracy(self):
        meshes = load_asset_meshes(ASSETS_DIR, ["Refrigerator", "Penguin", "Snowman"])
        for aid, mesh in meshes.items():
            self.assertAlmostEqual(float(mesh.aabb_min[2]), 0.0, places=3, msg=f"{aid} z_min != 0")
            ctr = 0.5 * (mesh.aabb_min + mesh.aabb_max)
            self.assertAlmostEqual(float(ctr[0]), 0.0, places=2)
            self.assertAlmostEqual(float(ctr[1]), 0.0, places=2)

        rec = _make_synthetic_record(
            "sc_ray_01",
            "val",
            TASK_LEFT_RIGHT,
            ref_yaw=0.0,
            targets_spec=[
                ("target_1", "Penguin", "penguin", (-2.0, 2.2, 0.0), 45.0),
                ("target_2", "Snowman", "snowman", (-2.0, -2.2, 0.0), -45.0),
            ],
        )
        grids, views = raycast_scene_record(rec, meshes, sub_res=3, device="cpu")
        self.assertEqual(grids, [(16, 16)])
        pts = views[0]
        self.assertEqual(pts.shape, (256, 3))
        seen = np.isfinite(pts[:, 0])
        # Bottom ~75-85% of image sees floor/objects; top rows above horizon are NaN
        self.assertGreater(int(seen.sum()), 150)
        self.assertLess(int(seen.sum()), 256)

        # Floor points should sit at z_cam0 = 0.0 - 3.0 = -3.0m
        bottom_row = pts.reshape(16, 16, 3)[-1]
        self.assertTrue(np.isfinite(bottom_row).all())
        self.assertTrue(np.allclose(bottom_row[:, 2], -3.0, atol=1e-2))

        # Refrigerator stands at (0,0,0) with height 1.75m -> center cells must be raised above floor (-3.0)
        self.assertGreater(float(np.nanmax(pts[:, 2])), -2.0)

        # Exact horizontal flip law
        flipped = flip_token_points(pts, 16, 16).reshape(16, 16, 3)
        orig = pts.reshape(16, 16, 3)
        for r in range(16):
            for c in range(16):
                p_o = orig[r, c]
                p_f = flipped[r, 15 - c]
                if np.isfinite(p_o[0]):
                    self.assertAlmostEqual(float(p_f[0]), float(-p_o[0]), places=4)
                    self.assertAlmostEqual(float(p_f[1]), float(p_o[1]), places=4)
                    self.assertAlmostEqual(float(p_f[2]), float(p_o[2]), places=4)
                else:
                    self.assertTrue(np.isnan(p_f[0]))

        # NPZ format check
        with tempfile.TemporaryDirectory() as td:
            npz_path = Path(td) / "points_comfort_test.npz"
            save_smind_token_points_npz(npz_path, [("sc_ray_01", grids, views)])
            with np.load(npz_path) as z:
                self.assertEqual(z["grid"].shape, (1, SMIND_MAX_VIEWS, 2))
                self.assertEqual(z["points"].shape, (1, SMIND_MAX_VIEWS, SMIND_MAX_CELLS, 3))
                self.assertEqual(z["set_ids"].tolist(), ["sc_ray_01"])

    def test_viewer_frame_and_flip_parity(self):
        # Test exact parity between S-Mind viewer_frame() and COMFORT# world_to_viewer_2d() across angles
        for ref_yaw in (-150.0, -90.0, -35.0, 0.0, 45.0, 120.0, 175.0):
            rec = _make_synthetic_record(
                f"sc_ang_{int(ref_yaw)}",
                "train",
                TASK_LEFT_RIGHT,
                ref_yaw=ref_yaw,
                targets_spec=[
                    ("target_1", "Penguin", "penguin", (-1.5, 2.5, 0.0), 0.0),
                    ("target_2", "Snowman", "snowman", (1.2, -2.1, 0.0), 90.0),
                ],
            )
            g_orig = extract_scene_geometry(rec, flip_h=False)
            g_flip = extract_scene_geometry(rec, flip_h=True)

            # Check viewer_xy matches geometry.world_to_viewer_2d to < 1e-3
            for obj in rec["objects"][1:]:
                u_gt, v_gt = world_to_viewer_2d(np.array(obj["pos"]), np.array(rec["objects"][0]["pos"]), ref_yaw)
                u_s, v_s = g_orig["viewer_xy"][obj["role"]]
                self.assertAlmostEqual(u_s, u_gt, places=3)
                self.assertAlmostEqual(v_s, v_gt, places=3)

                # Under horizontal flip: x_right flips sign, y_front stays identical!
                u_f, v_f = g_flip["viewer_xy"][obj["role"]]
                self.assertAlmostEqual(u_f, -u_gt, places=3)
                self.assertAlmostEqual(v_f, v_gt, places=3)

            # Also verify exact S-Mind viewer_frame formula directly in PyTorch
            phi = torch.tensor(g_orig["ref_phi_rad"], dtype=torch.float32)
            ref_xy = torch.tensor(g_orig["objects"][0]["xy"], dtype=torch.float32)
            t1_xy = torch.tensor(g_orig["objects"][1]["xy"] + [0.0], dtype=torch.float32)[None]
            c, s = torch.cos(phi), torch.sin(phi)
            d = t1_xy[:, :2] - ref_xy
            vf = torch.stack([d[:, 0] * c - d[:, 1] * s, d[:, 0] * s + d[:, 1] * c], -1)[0]
            self.assertAlmostEqual(float(vf[0]), g_orig["viewer_xy"]["target_1"][0], places=3)
            self.assertAlmostEqual(float(vf[1]), g_orig["viewer_xy"]["target_1"][1], places=3)

    def test_end_to_end_export_sharded_grouped3(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "grouped3"
            out = Path(td) / "smind_out"
            meta_dir = root / "metadata"
            shards_dir = root / "shards"
            meta_dir.mkdir(parents=True)

            specs_by_split = {
                "train": [
                    _make_synthetic_record(
                        "train_001", "train", TASK_LEFT_RIGHT, 15.0,
                        [("target_1", "Penguin", "penguin", (-2.0, 2.0, 0.0), 0.0),
                         ("target_2", "Snowman", "snowman", (-2.0, -2.0, 0.0), 0.0)],
                    ),
                    _make_synthetic_record(
                        "train_002", "train", TASK_VISIBILITY, 170.0,
                        [("target_1", "Penguin", "penguin", (-2.0, 0.5, 0.0), 0.0)],
                    ),
                    _make_synthetic_record(
                        "train_003", "train", TASK_FACING, -90.0,
                        [("target_1", "Penguin", "penguin", (0.2, -2.5, 0.0), 0.0),
                         ("target_2", "Snowman", "snowman", (0.2, 2.5, 0.0), 0.0)],
                    ),
                ],
                "val": [
                    _make_synthetic_record(
                        "val_001", "val", TASK_LEFT_RIGHT, 140.0,
                        [("target_1", "Penguin", "penguin", (-2.0, 1.8, 0.0), 0.0),
                         ("target_2", "Snowman", "snowman", (-2.0, -1.8, 0.0), 0.0)],
                    ),
                ],
                "test_comfort": [
                    _make_synthetic_record(
                        "test_001", "test_comfort", TASK_LEFT_RIGHT, 160.0,
                        [("target_1", "Penguin", "penguin", (-2.0, 2.0, 0.0), 0.0),
                         ("target_2", "Snowman", "snowman", (-2.0, -2.0, 0.0), 0.0)],
                    ),
                    _make_synthetic_record(
                        "test_002", "test_comfort", TASK_VISIBILITY, 10.0,
                        [("target_1", "Snowman", "snowman", (2.0, 0.2, 0.0), 0.0)],
                    ),
                ],
            }

            # Write Grouped3 SHARDED layout (`metadata/<split>_shard_000.jsonl` + `shards/<split>_shard_000.tar`)
            for split, recs in specs_by_split.items():
                with open(meta_dir / f"{split}_shard_000.jsonl", "w", encoding="utf-8") as f:
                    for r in recs:
                        f.write(json.dumps(r) + "\n")
                _write_tar_with_dummy_jpegs(shards_dir / f"{split}_shard_000.tar", [r["scene_id"] for r in recs], include_flip=(split != "val"))

            # Verify sharded loader finds all splits
            self.assertEqual(len(load_comfort_metadata(root, "train")), 3)
            self.assertEqual(len(load_comfort_metadata(root, "val")), 1)
            self.assertEqual(len(load_comfort_metadata(root, "test_comfort")), 2)

            manifest = export_comfort_to_smind(
                comfort_dir=root,
                assets_dir=ASSETS_DIR,
                out_dir=out,
                scale="pilot",
                prior_mode="mixed",
                style="mixed",
                layout="2,4",
                sub_res=2,
                device="cpu",
            )
            self.assertEqual(manifest["perspective"]["bev_cot"]["train_rows"], 6)   # 3 orig + 3 flip
            self.assertEqual(manifest["perspective"]["ego_cot"]["train_rows"], 6)
            self.assertEqual(manifest["perspective"]["text_only"]["train_rows"], 6)
            self.assertEqual(manifest["perspective"]["bev_cot"]["train_spatial_runs"], 6)
            self.assertEqual(manifest["perspective"]["text_only"]["train_spatial_runs"], 0)
            self.assertEqual(manifest["eval"]["exact_prior"]["n_rows"], 8)  # 2 scenes x 4 FlipEval

            # Verify token-run counts inside exported messages
            run_str = layout_run_string(2, 4, 1)
            for mode, expect_runs in (("bev_cot", 1), ("ego_cot", 1), ("text_only", 0)):
                p_dir = out / "perspective" / mode
                targets = json.loads((p_dir / "train_targets.json").read_text(encoding="utf-8"))
                pq = p_dir / "train_z.parquet"
                if pq.exists():
                    import pandas as pd
                    rows = pd.read_parquet(pq).to_dict(orient="records")
                else:
                    with open(pq.with_suffix(".parquet.jsonl"), encoding="utf-8") as fh:
                        rows = [json.loads(l) for l in fh]
                self.assertEqual(len(rows), len(targets))
                for row, specs in zip(rows, targets):
                    u_txt = row["messages"][0]["content"]
                    a_txt = row["messages"][1]["content"]
                    self.assertEqual(u_txt.count(run_str), expect_runs)
                    self.assertEqual(a_txt.count(run_str), expect_runs)
                    self.assertEqual(len(specs), expect_runs)

    def test_3dsrbench_adapter_and_scoring(self):
        self.assertEqual(classify_3dsr_subtask("location_left_right", "Left or right?"), "left_right")
        self.assertEqual(classify_3dsr_subtask("orientation_in_front_of", "In front or behind?"), "front_behind")
        self.assertEqual(classify_3dsr_subtask("orientation_on_object", "Which object is it facing?"), "facing")
        self.assertIsNone(classify_3dsr_subtask("height_higher", "Which object is taller?"))

        with tempfile.TemporaryDirectory() as td:
            img_p = Path(td) / "sample.jpg"
            Image.new("RGB", (64, 64), (50, 60, 70)).save(img_p)
            raw = [
                {
                    "index": "q1",
                    "category": "orientation_on_object",
                    "question": "Which object is the dog facing?",
                    "A": "chair",
                    "B": "sofa",
                    "answer": "A",
                    "image_path": str(img_p),
                },
                {
                    "index": "q2",
                    "category": "height_higher",
                    "question": "Which object is taller?",
                    "A": "chair",
                    "B": "sofa",
                    "answer": "B",
                    "image_path": str(img_p),
                },
            ]
            priors = {"q1": {"question_id": "q1", "ref_object": "dog", "ref_pos_100": [40, 60], "ref_dir_8": "to the right"}}
            out_j = Path(td) / "3dsr.jsonl"
            summary = adapt_3dsrbench_rows(raw, out_j, Path(td) / "imgs", priors=priors, prior_mode="exact")
            self.assertEqual(summary["n_rows"], 1)
            self.assertEqual(summary["with_prior"], 1)
            rec = json.loads(out_j.read_text(encoding="utf-8").strip())
            self.assertIn("[Spatial Prior]", rec["question"])
            self.assertIn("+90 deg", rec["question"])

        # Answer extraction + 4x FlipEval + Conflict subset metrics
        self.assertEqual(extract_answer_letter("Step 3... <answer>B</answer>", 2), "B")
        self.assertEqual(extract_answer_letter("Therefore option A is right.", 2), "A")
        self.assertIsNone(extract_answer_letter("<answer>C</answer>", 2))

        eval_recs = [
            {"question_id": "s1__orig", "scene_id": "s1", "eval_variant": "orig", "task": "left_right", "answer": "A", "ref_phi_deg": 150.0},
            {"question_id": "s1__swap", "scene_id": "s1", "eval_variant": "swap", "task": "left_right", "answer": "B", "ref_phi_deg": 150.0},
            {"question_id": "s1__flip", "scene_id": "s1", "eval_variant": "flip", "task": "left_right", "answer": "B", "ref_phi_deg": -150.0},
            {"question_id": "s1__flip_swap", "scene_id": "s1", "eval_variant": "flip_swap", "task": "left_right", "answer": "A", "ref_phi_deg": -150.0},
            {"question_id": "s2__orig", "scene_id": "s2", "eval_variant": "orig", "task": "facing", "answer": "A", "ref_phi_deg": 10.0},
            {"question_id": "s2__swap", "scene_id": "s2", "eval_variant": "swap", "task": "facing", "answer": "B", "ref_phi_deg": 10.0},
            {"question_id": "s2__flip", "scene_id": "s2", "eval_variant": "flip", "task": "facing", "answer": "A", "ref_phi_deg": -10.0},
            {"question_id": "s2__flip_swap", "scene_id": "s2", "eval_variant": "flip_swap", "task": "facing", "answer": "B", "ref_phi_deg": -10.0},
        ]
        preds = [
            {"question_id": r["question_id"], "extracted": r["answer"], "triggers": 1, "finish_reason": "stop"}
            for r in eval_recs
        ]
        # Corrupt one variant on s2 so s1 passes 4x (conflict) and s2 fails 4x (aligned)
        preds[-1]["extracted"] = "A"
        rep = score_predictions(preds, eval_recs)
        self.assertAlmostEqual(rep["acc"], 7 / 8, places=4)
        self.assertAlmostEqual(rep["flip4_consistency"], 0.5, places=4)
        self.assertAlmostEqual(rep["conflict_subset"]["flip4_consistency"], 1.0, places=4)
        self.assertAlmostEqual(rep["aligned_subset"]["flip4_consistency"], 0.0, places=4)

    def test_a100_configs_and_notebook_valid(self):
        yamls = sorted(SMIND_CONFIG_DIR.glob("a100_*.yaml"))
        self.assertEqual(len(yamls), 10)
        for yp in yamls:
            args = parse_runner_args(["--config", str(yp)])
            self.assertEqual(args.batch, 64)
            self.assertEqual(args.lora_rank, 64)
            if "_4b_" in yp.name:
                self.assertEqual(args.micro_tokens, 8192)
            elif "_9b_" in yp.name:
                self.assertEqual(args.micro_tokens, 2048)
            else:
                self.fail(f"Unexpected config name: {yp.name}")

        nb = json.loads(COLAB_NB.read_text(encoding="utf-8"))
        self.assertEqual(len(nb["cells"]), 8)
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                ast.parse(src, filename=f"colab_cell_{idx}")

    def test_n1_grouped_geometry_patch_with_real_smind_if_available(self):
        # Verify against real S-Mind GroupedGeometry when scratch clone is present
        scratch_smind = Path(os.environ.get("SMIND_REPO", str(REPO_ROOT / "third_party" / "S-Mind"))) / "src"
        if not scratch_smind.is_dir():
            self.skipTest("S-Mind reference repo not present locally")
        if str(scratch_smind) not in sys.path:
            sys.path.insert(0, str(scratch_smind))
        from smind.model.readout import GroupedGeometry
        from smind.model.views import camera_poses, resolve, viewer_frame

        head = GroupedGeometry(layers=2, hidden=32, dc=32, d=32, m=2, c=4, conf_alpha=0.2)
        patch_grouped_geometry_n1(head)
        states = torch.randn(2, 6, 32)  # [layers=2, R=2*1+4=6, hidden=32]
        view = {"n_views": 1, "grid": [(16, 16)], "view_index": torch.arange(1, 1, dtype=torch.long)}
        z0 = head.belief(states)
        out = head.read(z0, view)
        self.assertEqual(tuple(out["points"].shape), (256, 3))
        self.assertEqual(tuple(out["camera"].shape), (0, 4))
        cams = camera_poses(out["camera"])
        self.assertEqual(tuple(cams.shape), (1, 3))

        # Test resolve() with our exact object spec
        objs = torch.tensor([[0.2, 1.5], [-0.5, 2.5]], dtype=torch.float32)
        poses = resolve([{"kind": "object", "at_object": 0, "facing_image": 0, "facing_turn_deg": 90.0}], cams.detach(), objs)
        self.assertEqual(len(poses), 1)
        self.assertAlmostEqual(float(poses[0][0].detach()), 0.2, places=4)
        self.assertAlmostEqual(float(poses[0][1].detach()), 1.5, places=4)
        self.assertAlmostEqual(float(poses[0][2].detach()), math.pi / 2, places=4)
        vf = viewer_frame(out["points"], poses[0])
        self.assertEqual(tuple(vf.shape), (256, 3))


    def test_circular_tsv_references_and_exact_categories(self):
        self.assertEqual(classify_3dsr_subtask("orientation_on_the_left", ""), "left_right")
        self.assertEqual(classify_3dsr_subtask("multi_object_facing", ""), "facing")
        self.assertIsNone(classify_3dsr_subtask("orientation_toward_camera", "which object is facing?"))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            buf=io.BytesIO()
            Image.new("RGB",(16,16)).save(buf,format="JPEG")
            image=base64.b64encode(buf.getvalue()).decode()
            tsv=root/"test.tsv"
            common={"category":"orientation_on_the_left","question":"Which is to my left?"}
            with tsv.open("w",encoding="utf8",newline="") as f:
                wr=csv.DictWriter(f,fieldnames=["index","qid","category","question","image","A","B","answer"],delimiter="\t")
                wr.writeheader()
                wr.writerow(dict(common,index="1",qid="abc-flip-0",image=image,A="chair",B="dog",answer="A"))
                wr.writerow(dict(common,index="2",qid="abc-flip-1",image="1",A="dog",B="chair",answer="B"))
            rows=read_circular_tsv(tsv)
            self.assertEqual(rows[0]["image_path"],rows[1]["image_path"])
            out=root/"eval.jsonl"
            adapt_3dsrbench_rows(rows,out,root/"images",prior_mode="none")
            recs=[json.loads(x) for x in out.read_text().splitlines()]
            self.assertEqual(recs[0]["circular_group"],"abc-flip")
            self.assertEqual(recs[1]["answer"],"B")
            report=score_predictions([{"question_id":r["question_id"],"extracted":r["answer"]} for r in recs],recs)
            self.assertEqual(report["circular_accuracy"],1)
            self.assertEqual(report["circular_groups"],1)

    def test_checkpoint_discovery_and_drive_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local, drive = root / "local", root / "drive"
            for step in (2, 10, 99):
                p = local / "checkpoints" / f"step_{step}"
                (p / "lora").mkdir(parents=True)
                (p / "lora" / "adapter_config.json").write_text("{}")
                (p / "trainer_state.pt").write_bytes(b"state")
                if step != 99:
                    (p / "COMPLETE").write_text(str(step))
                _sync_backup(p, drive / "checkpoints")
            self.assertEqual([d.name for d in _complete_step_checkpoints(local)], ["step_2", "step_10"])
            self.assertEqual([d.name for d in _complete_step_checkpoints(drive)], ["step_2", "step_10"])
            self.assertEqual((drive / "checkpoints/step_10/trainer_state.pt").read_bytes(), b"state")
            self.assertFalse((drive / "checkpoints/step_99/COMPLETE").exists())

    def test_view_loss_matches_upstream_with_gradients(self):
        repo=Path(os.environ.get("SMIND_REPO",str(REPO_ROOT/"third_party"/"S-Mind")))
        if not (repo/"src/smind/train/perspective.py").is_file():
            self.skipTest("Set SMIND_REPO to compare pinned upstream loss")
        sys.path.insert(0,str(repo/"src"))
        from smind.model.readout import GroupedGeometry
        from smind.model.layout import Layout
        from smind.model.views import camera_poses, resolve, viewer_frame
        # Compare the actual upstream mathematical class without importing its optional verl trainer.
        module=ast.parse((repo/"src/smind/train/perspective.py").read_text())
        node=next(x for x in module.body if isinstance(x,ast.ClassDef) and x.name=="Terms")
        namespace=dict(torch=torch,F=torch.nn.functional,camera_poses=camera_poses,resolve=resolve,viewer_frame=viewer_frame)
        exec(compile(ast.Module(body=[node],type_ignores=[]),"upstream_terms","exec"),namespace)
        head=GroupedGeometry(2,32,dc=32,d=32,m=2,c=4,conf_alpha=.2).requires_grad_(False)
        patch_grouped_geometry_n1(head)
        grid=[(2,2)]
        view=dict(n_views=1,grid=grid,view_index=torch.empty(0,dtype=torch.long))
        target=head.targets(dict(views=[{"xy":[0,0],"facing":[0,1]}],
                                 points=np.array([[0.,1.,-1.],[1.,2.,-1.],[-1.,2.,-1.],[0.,3.,-1.]],np.float32),
                                 grid=grid),"cpu")
        states=torch.randn(2,12,32,requires_grad=True)
        spec=[dict(kind="object",at_object=0,facing_image=0,facing_turn_deg=90)]
        objects=[dict(xy=[.5,2.])]
        ours=PerspectiveTerms(head,Layout(2,4))(states,target,spec,objects,view)
        theirs=namespace["Terms"](head,Layout(2,4))(states,target,spec,objects,view)
        for key in ("geo","view"):
            torch.testing.assert_close(ours[key],theirs[key])
        a,=torch.autograd.grad(ours["geo"]+.1*ours["view"],states)
        b,=torch.autograd.grad(theirs["geo"]+.1*theirs["view"],states)
        torch.testing.assert_close(a,b)
        self.assertGreater(float(a[:,6:].abs().sum()),0)
        with self.assertRaises(ValueError):
            check_token_maps([{"set_id":"missing"}])


if __name__ == "__main__":
    unittest.main()
