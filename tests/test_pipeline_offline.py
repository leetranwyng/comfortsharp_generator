"""Offline unit tests verifying COMFORT# geometry, CSE405 parity, SymPL layouts, and SpatialASM builders."""

import json
import py_compile
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from comfortsharp_gen.constants import (
    ALL_TASKS,
    ASSET_IDS,
    IM_SIZE,
    OFFICIAL_TEST_BASE_COUNTS,
    REPO_ROOT,
    TASK_CLOSER,
    TASK_FACING,
    TASK_LEFT_RIGHT,
    TASK_VISIBILITY,
    load_asset_registry,
)
from comfortsharp_gen.geometry import (
    build_sympl_gt,
    compute_ground_truth_label,
    default_pinhole_K,
    direction_to_world_forward,
    look_at_c2w_opencv,
    project_world_point_to_image,
    relative_allocentric_direction,
    yaw_to_forward,
    yaw_to_left,
)
from comfortsharp_gen.sampler import build_preset_manifests
from comfortsharp_gen.spatialasm_builder import (
    build_datasets_from_metadata,
    check_vlm_caption_geometry_consistent,
    flip_answer_key_horizontal,
)
from comfortsharp_gen.sympl_layout import (
    build_structured_layout_dict,
    derive_answer_from_sympl_layout,
    render_sympl_layout_image,
)


class TestComfortSharpOffline(unittest.TestCase):
    def test_all_python_files_compile_and_json_valid(self):
        py_files = list((REPO_ROOT / "comfortsharp_gen").glob("*.py"))
        self.assertGreaterEqual(len(py_files), 7)
        for p in py_files:
            py_compile.compile(str(p), doraise=True)

        # Validate registry JSON & exact 12-asset order matching CSE405 DEFAULT_DICT
        reg = load_asset_registry()
        self.assertEqual([a["asset_id"] for a in reg], ASSET_IDS)
        self.assertEqual(len(reg), 12)

        # Validate Kaggle & Colab notebook JSONs
        for nb_name, min_cells in [
            ("kaggle_comfortsharp_generator.ipynb", 5),
            ("kaggle_sanity_check_12_objects.ipynb", 4),
            ("colab_comfortsharp_generator.ipynb", 6),
            ("colab_sanity_check_12_objects.ipynb", 4),
        ]:
            nb_path = REPO_ROOT / "notebooks" / nb_name
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertIn("cells", nb)
            self.assertGreaterEqual(len(nb["cells"]), min_cells)

        # Verify 100-image checkpoint sharding preserves all scenes and respects cap
        from comfortsharp_gen.run_shards import chunk_scenes_for_shards

        manifests = build_preset_manifests("pilot", seed=2026)
        train_scenes = manifests["train"]
        chunks = chunk_scenes_for_shards(train_scenes, max_images_per_shard=100)
        self.assertEqual(sum(len(c) for c, _ in chunks), len(train_scenes))
        for chunk, n_imgs in chunks:
            self.assertGreaterEqual(len(chunk), 1)
            self.assertLessEqual(n_imgs, 100)

        # Validate recovered base scene exists
        self.assertTrue((REPO_ROOT / "assets" / "base_scene_centered.blend").exists())

    def test_cse405_visibility_axis_convention_parity(self):
        """Verify 100% agreement with CSE405/data_generation/comfort_visibility_config.py."""
        cases = [
            (90.0, (-2.0, 2.5, 0.0), "visible"),
            (-90.0, (-2.0, -2.5, 0.0), "visible"),
            (90.0, (-2.0, -2.5, 0.0), "not"),
            (-90.0, (-2.0, 2.5, 0.0), "not"),
        ]
        for ref_rot, var_pos, expected in cases:
            ans, _ = compute_ground_truth_label(
                TASK_VISIBILITY,
                (0.0, 0.0, 0.0),
                ref_rot,
                [{"role": "target_1", "prompt_name": "dog", "pos": var_pos}],
            )
            self.assertEqual(ans, expected)

    def test_egocentric_vs_allocentric_left_right_conflict(self):
        """Viewer facing +X (toward camera at +12): viewer's LEFT is +Y (which is RIGHT in camera image!)."""
        T_cam = look_at_c2w_opencv((12.0, 0.0, 3.0), (0.0, 0.0, 0.8))
        K = default_pinhole_K(IM_SIZE, IM_SIZE)

        # Target 1 at (2, +2, 0) -> on viewer's LEFT (+Y), on camera's RIGHT (u > 256)
        # Target 2 at (2, -2, 0) -> on viewer's RIGHT (-Y), on camera's LEFT (u < 256)
        t1 = {"role": "target_1", "prompt_name": "cat", "pos": (2.0, 2.0, 0.5)}
        t2 = {"role": "target_2", "prompt_name": "dog", "pos": (2.0, -2.0, 0.5)}

        p1 = project_world_point_to_image(t1["pos"], T_cam, K)
        p2 = project_world_point_to_image(t2["pos"], T_cam, K)
        self.assertGreater(p1["u"], p2["u"])  # In camera image, t1 is to the RIGHT of t2

        ans, _ = compute_ground_truth_label(TASK_LEFT_RIGHT, (0.0, 0.0, 0.0), 0.0, [t1, t2])
        self.assertEqual(ans, "target_1")     # From viewer's perspective, t1 is on the LEFT!

        # Verify SpatialASM relative direction mapping for camera at (+12,0,3) looking -X
        for yaw, expected_dir in [(0.0, "Backwards"), (180.0, "Forward"), (90.0, "Right"), (-90.0, "Left")]:
            d, _ = relative_allocentric_direction(yaw_to_forward(yaw), T_cam)
            self.assertEqual(d, expected_dir)
            # Round-trip inverse check
            vec_back = direction_to_world_forward(d, T_cam)
            self.assertAlmostEqual(float(np.dot(vec_back, yaw_to_forward(yaw))), 1.0, places=5)

    def test_pilot_sampler_counterfactuals_and_splits_no_leakage(self):
        manifests = build_preset_manifests("pilot", seed=2026)
        self.assertEqual(len(manifests["train"]), 20)
        self.assertEqual(len(manifests["val"]), 8)
        self.assertEqual(len(manifests["test_comfort"]), 16)
        self.assertEqual(len(manifests["test_counterfactual"]), 16)  # 2 pairs x 4 tasks x 2
        self.assertEqual(len(manifests["test_multi"]), 80)           # 1 base x 4 tasks x 20 views

        # Zero scene_id overlap across splits
        seen_ids = set()
        for split, scenes in manifests.items():
            for s in scenes:
                self.assertNotIn(s["scene_id"], seen_ids)
                seen_ids.add(s["scene_id"])
                # Verify SymPL layout reader agrees 100% with ground-truth label
                self.assertEqual(derive_answer_from_sympl_layout(s["sympl_gt"]), s["gt_answer_key"])
                # Verify RL candidates exist on train scenes
                if split == "train":
                    self.assertEqual(len(s["rl_candidates"]), 4)

        # Verify counterfactual pairs obey flip/invariance laws
        cf = manifests["test_counterfactual"]
        for i in range(0, len(cf), 2):
            a, b = cf[i], cf[i + 1]
            self.assertEqual(a["counterfactual_pair_id"], b["counterfactual_pair_id"])
            if a["task"] == TASK_CLOSER:
                self.assertEqual(a["gt_answer_key"], b["gt_answer_key"])
            else:
                self.assertNotEqual(a["gt_answer_key"], b["gt_answer_key"])

    def test_sympl_layout_and_spatialasm_end_to_end_builder(self):
        manifests = build_preset_manifests("pilot", seed=1234)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta_path = root / "metadata.jsonl"

            # Create lightweight dummy RGB + RL images so marker drawing, flipping, and TSV export run end-to-end
            all_recs = []
            for split in ("train", "test_comfort", "test_counterfactual"):
                for spec in manifests[split]:
                    sid = spec["scene_id"]
                    sdir = root / "images" / sid
                    sdir.mkdir(parents=True, exist_ok=True)
                    rgb_rel = f"images/{sid}/rgb.jpg"
                    Image.new("RGB", (IM_SIZE, IM_SIZE), (140, 140, 140)).save(root / rgb_rel)

                    rl_cands = []
                    for c in spec.get("rl_candidates", []):
                        rl_rel = f"images/{sid}/rl_view_{c['candidate_idx']}.jpg"
                        Image.new("RGB", (IM_SIZE, IM_SIZE), (120, 130, 140)).save(root / rl_rel)
                        rl_cands.append({**c, "image_rel": rl_rel})

                    rec = {
                        **spec,
                        "rl_candidates": rl_cands,
                        "renders": {"rgb": rgb_rel},
                        "tar_shard": f"shards/{split}_shard_000.tar",
                    }
                    all_recs.append(rec)

            with open(meta_path, "w", encoding="utf-8") as f:
                for r in all_recs:
                    f.write(json.dumps(r) + "\n")

            out_dir = root / "annotations"
            stats = build_datasets_from_metadata(
                metadata_paths=[meta_path],
                data_root=root,
                out_dir=out_dir,
                render_sympl_pngs=True,
                export_tsv=True,
                encode_tsv_b64=False,
            )

            # Verify sync_annotations_atomic works cleanly from shards metadata
            from comfortsharp_gen.run_shards import sync_annotations_atomic

            shard_root = root / "drive_out"
            (shard_root / "metadata").mkdir(parents=True)
            (shard_root / "metadata" / "train_shard_000.jsonl").write_text(
                meta_path.read_text(encoding="utf-8"), encoding="utf-8"
            )
            synced_stats = sync_annotations_atomic(shard_root, root / "tmp_stage", seed=1234)
            self.assertEqual(synced_stats["sft_design_a_train.jsonl"], 60)
            self.assertTrue((shard_root / "annotations" / "dataset_build_summary.json").exists())

            # Train has 20 scenes -> 60 SFT A, 60 SFT B, 60 RL (20 loc + 20 pose + 20 qa)
            self.assertEqual(stats["sft_design_a_train.jsonl"], 60)
            self.assertEqual(stats["sft_design_b_train.jsonl"], 60)
            self.assertEqual(stats["rl_spatialasm_train.jsonl"], 60)
            # test_comfort has 16 scenes x 4 (orig/swap x orig/flip) = 64 QA
            self.assertEqual(stats["qa_test_comfort.jsonl"], 64)
            self.assertTrue((out_dir / "comfortsharp_test_comfort.tsv").exists())

            # Spot-check Design A & B output formatting, tar_shard link, and faithfulness
            sft_a_line = json.loads((out_dir / "sft_design_a_train.jsonl").read_text().splitlines()[0])
            self.assertIn("Assume I add a marker '1' at the position", sft_a_line["response"])
            self.assertIn(f"<answer>{sft_a_line['answer_letter']}</answer>", sft_a_line["response"])
            self.assertEqual(sft_a_line["tar_shard"], "shards/train_shard_000.tar")

            sft_b_line = json.loads((out_dir / "sft_design_b_train.jsonl").read_text().splitlines()[0])
            self.assertIn("<layout>", sft_b_line["response"])
            self.assertIn(f"<answer>{sft_b_line['answer_letter']}</answer>", sft_b_line["response"])

            # Verify horizontal flip law
            self.assertEqual(flip_answer_key_horizontal(TASK_LEFT_RIGHT, "target_1"), "target_2")
            self.assertEqual(flip_answer_key_horizontal(TASK_CLOSER, "target_1"), "target_1")
            self.assertEqual(flip_answer_key_horizontal(TASK_VISIBILITY, "visible"), "visible")
            self.assertEqual(flip_answer_key_horizontal(TASK_FACING, "target_1"), "target_1")

            # Verify SymPL layout PNG was actually rendered
            sample_sid = manifests["train"][0]["scene_id"]
            self.assertTrue((root / "images" / sample_sid / "sympl_layout.png").exists())
            self.assertTrue((root / "images" / sample_sid / "anchor_marked.jpg").exists())


if __name__ == "__main__":
    unittest.main()
