"""Deterministic scene manifest sampler faithful to COMFORT# (SymPL CVPR 2026) & CSE405.

Generates non-overlapping scene specifications across:
- train: diverse viewer orientations & positions across all 4 tasks
- val: held-out validation scenes
- test_comfort: official-scale COMFORT#-style test set (300/300/320/300 = 1,220 scenes; x4 = 4,880 QA)
  * visibility strictly reproduces CSE405/data_generation/comfort_visibility_config.py (n=320, seed=42)
- test_counterfactual: 180-degree viewer-rotation pairs (200 pairs = 400 scenes)
- test_multi: COMFORT-Multi spherical viewpoint consistency benchmark (10 scenes/task x 20 views = 800 images)

All splits are separated strictly at the `scene_id` level BEFORE any flip/swap/paraphrase augmentation.
"""

import argparse
import itertools
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from comfortsharp_gen.constants import (
    ALL_TASKS,
    COMFORT_MULTI_AZIMUTH_DEGS,
    COMFORT_MULTI_POLAR_DEGS,
    DEFAULT_CAM_LOOK_AT,
    DEFAULT_CAM_POS,
    DEFAULT_REGISTRY_PATH,
    IM_SIZE,
    OFFICIAL_TEST_BASE_COUNTS,
    TASK_CLOSER,
    TASK_FACING,
    TASK_LEFT_RIGHT,
    TASK_VISIBILITY,
    load_asset_registry,
)
from comfortsharp_gen.geometry import (
    build_sympl_gt,
    check_scene_collisions,
    compute_allo_view_camera,
    compute_bev_camera,
    compute_ground_truth_label,
    default_pinhole_K,
    look_at_c2w_opencv,
    project_world_point_to_image,
    relative_allocentric_direction,
    sample_rl_candidate_cameras,
    wrap_deg,
    yaw_to_forward,
    yaw_to_left,
)


def sample_unique_triplets(assets: List[Dict], n: int, seed: int = 42) -> List[Tuple[Dict, Dict, Dict]]:
    """Exact permutation sampler matching CSE405/data_generation/comfort_visibility_config.py."""
    all_perms = list(itertools.permutations(assets, 3))
    rng = random.Random(seed)
    rng.shuffle(all_perms)
    if n <= len(all_perms):
        return all_perms[:n]
    # If n > 1320 (P(12,3)), repeat shuffled cycles deterministically
    out: List[Tuple[Dict, Dict, Dict]] = []
    while len(out) < n:
        batch = list(all_perms)
        rng.shuffle(batch)
        out.extend(batch)
    return out[:n]


def _make_obj(asset: Dict, role: str, pos: Tuple[float, float, float], yaw_deg: float) -> Dict:
    return {
        "role": role,
        "asset_id": asset["asset_id"],
        "prompt_name": asset["prompt_name"],
        "pos": [round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4)],
        "yaw_deg": round(wrap_deg(float(yaw_deg)), 2),
        "target_height": float(asset["target_height"]),
        "footprint_radius": float(asset["footprint_radius"]),
    }


def _check_all_in_frame(
    objects: List[Dict],
    cam_pos: Tuple[float, float, float],
    look_at: Tuple[float, float, float],
    K: np.ndarray,
    margin_pct: float = 10.0,
) -> bool:
    T = look_at_c2w_opencv(cam_pos, look_at)
    for o in objects:
        # Check bottom-center and top-center of object
        for z_check in (0.15, o["target_height"] * 0.9):
            proj = project_world_point_to_image((o["pos"][0], o["pos"][1], z_check), T, K, IM_SIZE, IM_SIZE)
            if not proj["visible"]:
                return False
            if not (margin_pct <= proj["px_100"] <= 100.0 - margin_pct):
                return False
            if not (margin_pct <= proj["py_100"] <= 100.0 - margin_pct):
                return False
    return True


def _sample_camera_with_noise(
    rng: np.random.Generator,
    base_pos: Tuple[float, float, float] = DEFAULT_CAM_POS,
    pos_noise: Tuple[float, float, float] = (0.6, 0.8, 0.5),
    base_look_at: Tuple[float, float, float] = DEFAULT_CAM_LOOK_AT,
) -> Tuple[List[float], List[float]]:
    cam_pos = [
        round(float(base_pos[0] + rng.uniform(-pos_noise[0], pos_noise[0])), 4),
        round(float(base_pos[1] + rng.uniform(-pos_noise[1], pos_noise[1])), 4),
        round(float(max(1.8, base_pos[2] + rng.uniform(-pos_noise[2], pos_noise[2]))), 4),
    ]
    look_at = [
        round(float(base_look_at[0] + rng.uniform(-0.2, 0.2)), 4),
        round(float(base_look_at[1] + rng.uniform(-0.2, 0.2)), 4),
        round(float(base_look_at[2]), 4),
    ]
    return cam_pos, look_at


def _sample_visibility_scene(
    idx: int,
    n_total: int,
    triplet: Tuple[Dict, Dict, Dict],
    rng: np.random.Generator,
    strict_cse405: bool,
    K: np.ndarray,
) -> Optional[Dict]:
    """Sample a 2-object visibility scene.

    When strict_cse405=True, mirrors CSE405/data_generation/comfort_visibility_config.py exactly:
      - ref at (0, 0, 0), ref_yaw in {+90, -90}
      - target at (-2 + U(-0.2, 0.2), ±2.5 + U(-0.2, 0.2), 0)
      - 50% visible / 50% not balanced across all 4 (ref_yaw x var_pose) combinations
      - camera around (12, 0, 3) (+ slight jitter per SymPL Appendix B.2)
    """
    ref_asset, var_asset, _ = triplet
    want_visible = (idx < n_total // 2) if strict_cse405 else (idx % 2 == 0)

    if strict_cse405:
        if want_visible and idx % 2 == 0:
            ref_yaw, var_pose = 90.0, 2.5
        elif want_visible and idx % 2 == 1:
            ref_yaw, var_pose = -90.0, -2.5
        elif (not want_visible) and idx % 2 == 0:
            ref_yaw, var_pose = 90.0, -2.5
        else:
            ref_yaw, var_pose = -90.0, 2.5

        x_noise = float(rng.uniform(-0.2, 0.2))
        y_noise = float(rng.uniform(-0.2, 0.2))
        var_yaw = float(rng.integers(0, 360))
        ref_pos = (0.0, 0.0, 0.0)
        var_pos = (-2.0 + x_noise, var_pose + y_noise, 0.0)
        cam_pos, look_at = _sample_camera_with_noise(rng, base_pos=(12.0, 0.0, 3.0), pos_noise=(0.4, 0.4, 0.35))
        objects = [
            _make_obj(ref_asset, "viewer", ref_pos, ref_yaw),
            _make_obj(var_asset, "target_1", var_pos, var_yaw),
        ]
        design_answer = "visible" if want_visible else "not"
        return {
            "objects": objects,
            "cam_pos": cam_pos,
            "look_at": look_at,
            "design_answer": design_answer,
        }

    # Diverse training mode: vary viewer yaw broadly + ensure strong front/behind signal
    for _ in range(80):
        # Include sideways (+/-90), toward camera (0), and oblique angles
        base_yaws = [90.0, -90.0, 0.0, 45.0, -45.0, 135.0, -135.0]
        ref_yaw = wrap_deg(float(rng.choice(base_yaws)) + float(rng.uniform(-20.0, 20.0)))
        ref_pos = (float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0)), 0.0)
        fwd = yaw_to_forward(ref_yaw)
        left = yaw_to_left(ref_yaw)

        sign = 1.0 if want_visible else -1.0
        dist_fwd = sign * float(rng.uniform(1.8, 3.4))
        lat_off = float(rng.uniform(-1.2, 1.2))
        var_pos = (
            ref_pos[0] + dist_fwd * float(fwd[0]) + lat_off * float(left[0]),
            ref_pos[1] + dist_fwd * float(fwd[1]) + lat_off * float(left[1]),
            0.0,
        )
        var_yaw = float(rng.uniform(0.0, 360.0))
        objects = [
            _make_obj(ref_asset, "viewer", ref_pos, ref_yaw),
            _make_obj(var_asset, "target_1", var_pos, var_yaw),
        ]
        if not check_scene_collisions(objects, min_clearance=0.55):
            continue
        cam_pos, look_at = _sample_camera_with_noise(rng, base_pos=(12.0, 0.0, 3.5), pos_noise=(1.0, 1.2, 0.9))
        if not _check_all_in_frame(objects, cam_pos, look_at, K, margin_pct=11.0):
            continue
        gt, diag = compute_ground_truth_label(TASK_VISIBILITY, ref_pos, ref_yaw, [objects[1]])
        if abs(diag["cos_theta"]) < 0.45:
            continue
        return {
            "objects": objects,
            "cam_pos": cam_pos,
            "look_at": look_at,
            "design_answer": gt,
        }
    return None


def _sample_left_right_scene(
    idx: int,
    triplet: Tuple[Dict, Dict, Dict],
    rng: np.random.Generator,
    strict_eval: bool,
    K: np.ndarray,
) -> Optional[Dict]:
    """Sample a 3-object left/right scene: two targets placed in front of reference viewer.

    Explicitly samples viewer orientations creating egocentric vs allocentric conflict
    (viewer facing toward camera or sideways, matching SymPL Fig. S2 & Fig. S16).
    """
    ref_asset, t1_asset, t2_asset = triplet
    t1_is_left = (idx % 2 == 0)

    # 40% facing toward camera (strong ego-allo flip), 40% sideways, 20% oblique/away
    yaw_buckets = [0.0, 0.0, 90.0, -90.0, 180.0]
    for _ in range(100):
        base_yaw = float(yaw_buckets[idx % len(yaw_buckets)]) if strict_eval else float(rng.choice(yaw_buckets))
        ref_yaw = wrap_deg(base_yaw + float(rng.uniform(-25.0, 25.0)))
        fwd = yaw_to_forward(ref_yaw)
        left = yaw_to_left(ref_yaw)

        # Anchor viewer slightly back along -fwd so viewer + 2 front targets stay centered around (0,0)
        ref_pos = (
            -1.4 * float(fwd[0]) + float(rng.uniform(-0.35, 0.35)),
            -1.4 * float(fwd[1]) + float(rng.uniform(-0.35, 0.35)),
            0.0,
        )

        f1 = float(rng.uniform(2.0, 3.3))
        f2 = float(rng.uniform(2.0, 3.3))
        lat_l = float(rng.uniform(1.25, 2.35))
        lat_r = -float(rng.uniform(1.25, 2.35))
        l1, l2 = (lat_l, lat_r) if t1_is_left else (lat_r, lat_l)

        p1 = (
            ref_pos[0] + f1 * float(fwd[0]) + l1 * float(left[0]),
            ref_pos[1] + f1 * float(fwd[1]) + l1 * float(left[1]),
            0.0,
        )
        p2 = (
            ref_pos[0] + f2 * float(fwd[0]) + l2 * float(left[0]),
            ref_pos[1] + f2 * float(fwd[1]) + l2 * float(left[1]),
            0.0,
        )

        objects = [
            _make_obj(ref_asset, "viewer", ref_pos, ref_yaw),
            _make_obj(t1_asset, "target_1", p1, float(rng.uniform(0.0, 360.0))),
            _make_obj(t2_asset, "target_2", p2, float(rng.uniform(0.0, 360.0))),
        ]
        if not check_scene_collisions(objects, min_clearance=0.50):
            continue

        cam_pos, look_at = _sample_camera_with_noise(rng, base_pos=(12.0, 0.0, 4.2), pos_noise=(1.0, 1.2, 0.8))
        if not _check_all_in_frame(objects, cam_pos, look_at, K, margin_pct=10.0):
            continue

        gt, diag = compute_ground_truth_label(TASK_LEFT_RIGHT, ref_pos, ref_yaw, objects[1:])
        if diag["left_margin"] < 1.5 or min(diag["fwd_proj_1"], diag["fwd_proj_2"]) < 1.2:
            continue
        return {
            "objects": objects,
            "cam_pos": cam_pos,
            "look_at": look_at,
            "design_answer": gt,
        }
    return None


def _sample_closer_scene(
    idx: int,
    triplet: Tuple[Dict, Dict, Dict],
    rng: np.random.Generator,
    strict_eval: bool,
    K: np.ndarray,
) -> Optional[Dict]:
    """Sample a 3-object closer scene: 3 objects roughly in a line, viewer at one end.

    Line directions cover full 360 deg (so closer-to-viewer != always closer-to-camera!).
    """
    ref_asset, t1_asset, t2_asset = triplet
    t1_is_closer = (idx % 2 == 0)

    for _ in range(100):
        line_yaw = float(rng.uniform(-180.0, 180.0))
        u_dir = yaw_to_forward(line_yaw)
        perp = yaw_to_left(line_yaw)

        # Viewer at one end (-2.4 along line), targets at near (~0.0) and far (+2.3)
        d_near = float(rng.uniform(2.0, 2.7))
        d_far = d_near + float(rng.uniform(1.9, 2.9))
        d1, d2 = (d_near, d_far) if t1_is_closer else (d_far, d_near)

        ref_pos = (
            -0.5 * d_far * float(u_dir[0]) + float(rng.uniform(-0.25, 0.25)),
            -0.5 * d_far * float(u_dir[1]) + float(rng.uniform(-0.25, 0.25)),
            0.0,
        )
        p1 = (
            ref_pos[0] + d1 * float(u_dir[0]) + float(rng.uniform(-0.35, 0.35)) * float(perp[0]),
            ref_pos[1] + d1 * float(u_dir[1]) + float(rng.uniform(-0.35, 0.35)) * float(perp[1]),
            0.0,
        )
        p2 = (
            ref_pos[0] + d2 * float(u_dir[0]) + float(rng.uniform(-0.35, 0.35)) * float(perp[0]),
            ref_pos[1] + d2 * float(u_dir[1]) + float(rng.uniform(-0.35, 0.35)) * float(perp[1]),
            0.0,
        )

        # In COMFORT# Fig. S2/S15 viewer usually faces along line; in train also vary viewer yaw
        # so the student learns distance is invariant to viewer orientation!
        if strict_eval or (idx % 3 != 0):
            ref_yaw = wrap_deg(line_yaw + float(rng.uniform(-15.0, 15.0)))
        else:
            ref_yaw = float(rng.uniform(-180.0, 180.0))

        objects = [
            _make_obj(ref_asset, "viewer", ref_pos, ref_yaw),
            _make_obj(t1_asset, "target_1", p1, float(rng.uniform(0.0, 360.0))),
            _make_obj(t2_asset, "target_2", p2, float(rng.uniform(0.0, 360.0))),
        ]
        if not check_scene_collisions(objects, min_clearance=0.45):
            continue

        cam_pos, look_at = _sample_camera_with_noise(rng, base_pos=(12.5, 0.0, 4.2), pos_noise=(1.0, 1.2, 0.8))
        if not _check_all_in_frame(objects, cam_pos, look_at, K, margin_pct=9.5):
            continue

        gt, diag = compute_ground_truth_label(TASK_CLOSER, ref_pos, ref_yaw, objects[1:])
        if diag["dist_margin"] < 1.5:
            continue
        return {
            "objects": objects,
            "cam_pos": cam_pos,
            "look_at": look_at,
            "design_answer": gt,
        }
    return None


def _sample_facing_scene(
    idx: int,
    triplet: Tuple[Dict, Dict, Dict],
    rng: np.random.Generator,
    strict_eval: bool,
    K: np.ndarray,
) -> Optional[Dict]:
    """Sample a 3-object facing scene: 3 objects linearly arranged, reference viewer at center."""
    ref_asset, t1_asset, t2_asset = triplet
    face_t1 = (idx % 2 == 0)

    for _ in range(100):
        # Mostly sideways/diagonal lines so all 3 objects are clearly separated horizontally (Fig. S2/S18)
        line_yaw = wrap_deg(90.0 + float(rng.uniform(-45.0, 45.0))) if strict_eval else float(rng.uniform(-180.0, 180.0))
        u_dir = yaw_to_forward(line_yaw)
        perp = yaw_to_left(line_yaw)

        ref_pos = (float(rng.uniform(-0.4, 0.4)), float(rng.uniform(-0.4, 0.4)), 0.0)
        d1 = float(rng.uniform(2.2, 3.2))
        d2 = float(rng.uniform(2.2, 3.2))

        p1 = (
            ref_pos[0] + d1 * float(u_dir[0]) + float(rng.uniform(-0.30, 0.30)) * float(perp[0]),
            ref_pos[1] + d1 * float(u_dir[1]) + float(rng.uniform(-0.30, 0.30)) * float(perp[1]),
            0.0,
        )
        p2 = (
            ref_pos[0] - d2 * float(u_dir[0]) + float(rng.uniform(-0.30, 0.30)) * float(perp[0]),
            ref_pos[1] - d2 * float(u_dir[1]) + float(rng.uniform(-0.30, 0.30)) * float(perp[1]),
            0.0,
        )

        # Viewer faces target_1 (+u_dir) or target_2 (-u_dir)
        ref_yaw = wrap_deg((line_yaw if face_t1 else line_yaw + 180.0) + float(rng.uniform(-10.0, 10.0)))

        objects = [
            _make_obj(ref_asset, "viewer", ref_pos, ref_yaw),
            _make_obj(t1_asset, "target_1", p1, float(rng.uniform(0.0, 360.0))),
            _make_obj(t2_asset, "target_2", p2, float(rng.uniform(0.0, 360.0))),
        ]
        if not check_scene_collisions(objects, min_clearance=0.50):
            continue

        cam_pos, look_at = _sample_camera_with_noise(rng, base_pos=(12.0, 0.0, 3.5), pos_noise=(0.8, 1.0, 0.6))
        if not _check_all_in_frame(objects, cam_pos, look_at, K, margin_pct=9.5):
            continue

        gt, diag = compute_ground_truth_label(TASK_FACING, ref_pos, ref_yaw, objects[1:])
        if diag["cos_margin"] < 1.4:
            continue
        return {
            "objects": objects,
            "cam_pos": cam_pos,
            "look_at": look_at,
            "design_answer": gt,
        }
    return None


def _finalize_scene_spec(
    scene_id: str,
    split: str,
    task: str,
    seed: int,
    raw_scene: Dict,
    K: np.ndarray,
    include_allo: bool,
    include_bev: bool,
    include_rl: bool,
    counterfactual_pair_id: Optional[str] = None,
    counterfactual_variant: Optional[str] = None,
    multi_view_meta: Optional[Dict] = None,
) -> Dict:
    objects = raw_scene["objects"]
    viewer = objects[0]
    targets = objects[1:]
    cam_pos = raw_scene["cam_pos"]
    look_at = raw_scene["look_at"]

    # Independent 2-way label verification BEFORE rendering
    gt_verified, diag = compute_ground_truth_label(task, viewer["pos"], viewer["yaw_deg"], targets)
    assert gt_verified == raw_scene["design_answer"], (
        f"Label mismatch on {scene_id}: design={raw_scene['design_answer']} vs geom={gt_verified}"
    )

    T_cv_c2w = look_at_c2w_opencv(cam_pos, look_at)
    viewer_fwd = yaw_to_forward(viewer["yaw_deg"])
    viewer_dir_spatialasm, viewer_rel_yaw_deg = relative_allocentric_direction(viewer_fwd, T_cv_c2w)

    # Pre-project 3D centers onto 100x100 SpatialASM grid (will be refined with exact Blender K/T after render)
    for o in objects:
        center_z = o["target_height"] * 0.5
        proj = project_world_point_to_image((o["pos"][0], o["pos"][1], center_z), T_cv_c2w, K, IM_SIZE, IM_SIZE)
        o["est_center_px_100"] = [proj["px_100"], proj["py_100"]]

    sympl_gt = build_sympl_gt(task, viewer["pos"], viewer["yaw_deg"], targets)

    spec = {
        "scene_id": scene_id,
        "split": split,
        "task": task,
        "seed": seed,
        "counterfactual_pair_id": counterfactual_pair_id,
        "counterfactual_variant": counterfactual_variant,
        "multi_view": multi_view_meta,
        "camera": {
            "cam_pos": cam_pos,
            "look_at": look_at,
            "focal_mm": 50.0,
        },
        "objects": objects,
        "viewer_spatialasm_direction": viewer_dir_spatialasm,
        "viewer_rel_yaw_to_cam_deg": viewer_rel_yaw_deg,
        "gt_answer_key": gt_verified,
        "gt_answer_text": (
            gt_verified
            if task == TASK_VISIBILITY
            else next(t["prompt_name"] for t in targets if t["role"] == gt_verified)
        ),
        "gt_diagnostics": diag,
        "sympl_gt": sympl_gt,
        "render_flags": {
            "allo_view": include_allo,
            "bev_view": include_bev,
            "rl_views": include_rl,
        },
    }

    if include_allo:
        spec["allo_camera"] = compute_allo_view_camera(
            viewer["pos"], viewer["yaw_deg"], viewer["target_height"]
        )
    if include_bev:
        spec["bev_camera"] = compute_bev_camera(viewer["pos"], viewer["yaw_deg"], targets)
    if include_rl:
        rl_rng = np.random.default_rng(seed + 99991)
        rl_cands = sample_rl_candidate_cameras(rl_rng, objects, T_cv_c2w, K, IM_SIZE, IM_SIZE, num_candidates=4)
        spec["rl_candidates"] = rl_cands
    else:
        spec["rl_candidates"] = []

    return spec


def generate_split_scenes(
    split: str,
    counts_per_task: Dict[str, int],
    assets: List[Dict],
    base_seed: int,
    strict_eval: bool = False,
    include_allo: bool = False,
    include_bev: bool = False,
    include_rl: bool = False,
    rl_fraction: float = 1.0,
) -> List[Dict]:
    K = default_pinhole_K(IM_SIZE, IM_SIZE)
    scenes: List[Dict] = []

    for task_i, task in enumerate(ALL_TASKS):
        n = counts_per_task.get(task, 0)
        if n <= 0:
            continue

        # CSE405 visibility uses seed=42 for test_comfort parity
        triplet_seed = 42 if (strict_eval and task == TASK_VISIBILITY) else (base_seed + task_i * 10007)
        triplets = sample_unique_triplets(assets, n=n, seed=triplet_seed)

        for idx in range(n):
            scene_seed = base_seed + task_i * 100000 + idx * 17 + 3
            rng = np.random.default_rng(scene_seed)
            triplet = triplets[idx]

            if task == TASK_VISIBILITY:
                raw = _sample_visibility_scene(idx, n, triplet, rng, strict_cse405=strict_eval, K=K)
            elif task == TASK_LEFT_RIGHT:
                raw = _sample_left_right_scene(idx, triplet, rng, strict_eval=strict_eval, K=K)
            elif task == TASK_CLOSER:
                raw = _sample_closer_scene(idx, triplet, rng, strict_eval=strict_eval, K=K)
            elif task == TASK_FACING:
                raw = _sample_facing_scene(idx, triplet, rng, strict_eval=strict_eval, K=K)
            else:
                raise ValueError(task)

            if raw is None:
                raise RuntimeError(f"Failed to sample valid scene for {split}/{task}/{idx}")

            do_rl = include_rl and ((idx / max(n, 1)) < rl_fraction)
            scene_id = f"{split}_{task}_{idx:05d}"
            scenes.append(
                _finalize_scene_spec(
                    scene_id=scene_id,
                    split=split,
                    task=task,
                    seed=scene_seed,
                    raw_scene=raw,
                    K=K,
                    include_allo=include_allo,
                    include_bev=include_bev,
                    include_rl=do_rl,
                )
            )
    return scenes


def generate_counterfactual_pairs(
    pairs_per_task: int,
    assets: List[Dict],
    base_seed: int,
) -> List[Dict]:
    """Generate pairs (orig, rot180) with identical 3D positions & camera, only viewer yaw +180 deg.

    - visibility, facing: answer MUST flip.
    - left_right: targets placed symmetrically around viewer's horizontal axis so answer flips (for
      general left/right, rotating 180 deg moves targets behind viewer, so we place targets slightly
      lateral on viewer's left/right axis and verify left/right flips cleanly!).
    - closer: answer MUST stay invariant.
    """
    K = default_pinhole_K(IM_SIZE, IM_SIZE)
    out: List[Dict] = []

    for task_i, task in enumerate(ALL_TASKS):
        triplets = sample_unique_triplets(assets, n=pairs_per_task, seed=base_seed + 50000 + task_i * 31)
        for idx in range(pairs_per_task):
            pair_seed = base_seed + 700000 + task_i * 10000 + idx * 19
            rng = np.random.default_rng(pair_seed)
            triplet = triplets[idx]

            if task == TASK_VISIBILITY:
                raw = _sample_visibility_scene(idx, pairs_per_task, triplet, rng, strict_cse405=True, K=K)
            elif task == TASK_FACING:
                raw = _sample_facing_scene(idx, triplet, rng, strict_eval=True, K=K)
            elif task == TASK_CLOSER:
                raw = _sample_closer_scene(idx, triplet, rng, strict_eval=True, K=K)
            elif task == TASK_LEFT_RIGHT:
                raw = _sample_left_right_scene(idx, triplet, rng, strict_eval=True, K=K)
            else:
                raise ValueError(task)

            if raw is None:
                raise RuntimeError(f"Failed to sample counterfactual pair {task}/{idx}")

            pair_id = f"cf_{task}_{idx:04d}"
            # Variant A: original viewer yaw
            spec_a = _finalize_scene_spec(
                scene_id=f"{pair_id}_a",
                split="test_counterfactual",
                task=task,
                seed=pair_seed,
                raw_scene=raw,
                K=K,
                include_allo=False,
                include_bev=False,
                include_rl=False,
                counterfactual_pair_id=pair_id,
                counterfactual_variant="orig",
            )

            # Variant B: exact same positions & camera, viewer yaw rotated by +180 deg
            raw_b = {
                "cam_pos": list(raw["cam_pos"]),
                "look_at": list(raw["look_at"]),
                "objects": [dict(o) for o in raw["objects"]],
            }
            raw_b["objects"][0] = dict(raw_b["objects"][0])
            raw_b["objects"][0]["yaw_deg"] = round(wrap_deg(raw_b["objects"][0]["yaw_deg"] + 180.0), 2)
            gt_b, _ = compute_ground_truth_label(
                task, raw_b["objects"][0]["pos"], raw_b["objects"][0]["yaw_deg"], raw_b["objects"][1:]
            )
            raw_b["design_answer"] = gt_b

            # Verify expected counterfactual invariant!
            if task == TASK_CLOSER:
                assert gt_b == spec_a["gt_answer_key"], "Closer answer must be invariant to viewer 180 flip!"
            else:
                assert gt_b != spec_a["gt_answer_key"], f"{task} answer must flip on viewer 180 flip!"

            spec_b = _finalize_scene_spec(
                scene_id=f"{pair_id}_b",
                split="test_counterfactual",
                task=task,
                seed=pair_seed + 1,
                raw_scene=raw_b,
                K=K,
                include_allo=False,
                include_bev=False,
                include_rl=False,
                counterfactual_pair_id=pair_id,
                counterfactual_variant="rot180",
            )
            out.extend([spec_a, spec_b])

    return out


def generate_comfort_multi(
    scenes_per_task: int,
    assets: List[Dict],
    base_seed: int,
    radius: float = 12.0,
) -> List[Dict]:
    """Generate COMFORT-Multi (SymPL Appendix B.2 Fig. S7): 20 spherical views per base scene."""
    K = default_pinhole_K(IM_SIZE, IM_SIZE)
    base_scenes = generate_split_scenes(
        split="test_multi_base",
        counts_per_task={t: scenes_per_task for t in ALL_TASKS},
        assets=assets,
        base_seed=base_seed + 900000,
        strict_eval=True,
        include_allo=False,
        include_bev=False,
        include_rl=False,
    )

    multi_specs: List[Dict] = []
    for base in base_scenes:
        look_at = [0.0, 0.0, 0.85]
        view_idx = 0
        for polar_deg in COMFORT_MULTI_POLAR_DEGS:
            polar_rad = math.radians(polar_deg)
            for az_deg in COMFORT_MULTI_AZIMUTH_DEGS:
                az_rad = math.radians(az_deg)
                # Polar angle measured from horizontal plane (15=low, 60=high, matching Fig. S7)
                r_xy = radius * math.cos(polar_rad)
                cx = r_xy * math.cos(az_rad)
                cy = r_xy * math.sin(az_rad)
                cz = radius * math.sin(polar_rad) + 0.5
                raw = {
                    "objects": [dict(o) for o in base["objects"]],
                    "cam_pos": [round(cx, 4), round(cy, 4), round(cz, 4)],
                    "look_at": look_at,
                    "design_answer": base["gt_answer_key"],
                }
                multi_specs.append(
                    _finalize_scene_spec(
                        scene_id=f"{base['scene_id']}_v{view_idx:02d}",
                        split="test_multi",
                        task=base["task"],
                        seed=base["seed"] + view_idx,
                        raw_scene=raw,
                        K=K,
                        include_allo=False,
                        include_bev=False,
                        include_rl=False,
                        multi_view_meta={
                            "base_scene_id": base["scene_id"],
                            "view_idx": view_idx,
                            "azimuth_deg": az_deg,
                            "polar_deg": polar_deg,
                        },
                    )
                )
                view_idx += 1
    return multi_specs


def build_preset_manifests(
    preset: str,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    seed: int = 2026,
) -> Dict[str, List[Dict]]:
    """Build complete non-leaking split manifests for 'pilot', 'medium', or 'full' presets."""
    assets = load_asset_registry(registry_path)

    if preset == "pilot":
        return {
            "train": generate_split_scenes(
                "train", {t: 5 for t in ALL_TASKS}, assets, seed,
                strict_eval=False, include_allo=True, include_bev=True, include_rl=True, rl_fraction=1.0,
            ),
            "val": generate_split_scenes(
                "val", {t: 2 for t in ALL_TASKS}, assets, seed + 10000,
                strict_eval=True, include_allo=False, include_bev=True, include_rl=False,
            ),
            "test_comfort": generate_split_scenes(
                "test_comfort", {t: 4 for t in ALL_TASKS}, assets, seed + 20000,
                strict_eval=True, include_allo=False, include_bev=False, include_rl=False,
            ),
            "test_counterfactual": generate_counterfactual_pairs(2, assets, seed + 30000),
            "test_multi": generate_comfort_multi(1, assets, seed + 40000),
        }

    if preset == "medium":
        return {
            "train": generate_split_scenes(
                "train", {t: 400 for t in ALL_TASKS}, assets, seed,
                strict_eval=False, include_allo=True, include_bev=True, include_rl=True, rl_fraction=0.6,
            ),
            "val": generate_split_scenes(
                "val", {t: 50 for t in ALL_TASKS}, assets, seed + 10000,
                strict_eval=True, include_allo=False, include_bev=True, include_rl=False,
            ),
            "test_comfort": generate_split_scenes(
                "test_comfort", OFFICIAL_TEST_BASE_COUNTS, assets, seed + 20000,
                strict_eval=True, include_allo=False, include_bev=False, include_rl=False,
            ),
            "test_counterfactual": generate_counterfactual_pairs(50, assets, seed + 30000),
            "test_multi": generate_comfort_multi(10, assets, seed + 40000),
        }

    if preset == "full":
        return {
            "train": generate_split_scenes(
                "train", {t: 800 for t in ALL_TASKS}, assets, seed,
                strict_eval=False, include_allo=True, include_bev=True, include_rl=True, rl_fraction=0.625,
            ),
            "val": generate_split_scenes(
                "val", {t: 50 for t in ALL_TASKS}, assets, seed + 10000,
                strict_eval=True, include_allo=False, include_bev=True, include_rl=False,
            ),
            "test_comfort": generate_split_scenes(
                "test_comfort", OFFICIAL_TEST_BASE_COUNTS, assets, seed + 20000,
                strict_eval=True, include_allo=False, include_bev=False, include_rl=False,
            ),
            "test_counterfactual": generate_counterfactual_pairs(50, assets, seed + 30000),
            "test_multi": generate_comfort_multi(10, assets, seed + 40000),
        }

    raise ValueError(f"Unknown preset: {preset}. Choose from pilot, medium, full.")


def main():
    parser = argparse.ArgumentParser(description="Generate COMFORT#-style scene manifests.")
    parser.add_argument("--preset", type=str, default="pilot", choices=["pilot", "medium", "full"])
    parser.add_argument("--registry", type=str, default=str(DEFAULT_REGISTRY_PATH))
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifests = build_preset_manifests(args.preset, Path(args.registry), seed=args.seed)

    summary = {}
    for split_name, scenes in manifests.items():
        path = out_dir / f"manifest_{split_name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for s in scenes:
                f.write(json.dumps(s) + "\n")
        summary[split_name] = len(scenes)
        print(f"[OK] {split_name}: {len(scenes)} scenes -> {path}")

    with open(out_dir / "manifest_summary.json", "w", encoding="utf-8") as f:
        json.dump({"preset": args.preset, "seed": args.seed, "counts": summary}, f, indent=2)


if __name__ == "__main__":
    main()
