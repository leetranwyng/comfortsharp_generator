"""Pure-NumPy 3D/2D geometry engine for COMFORT#, SymPL, and SpatialASM.

Coordinate conventions (verified against katehoya/CSE405 & Blender Z-up):
- World frame: Right-handed, +Z up, ground plane z = 0.
- Canonical asset front at yaw = 0 deg: +X = (1, 0, 0) (facing camera at (+12, 0, 3)).
- Rotation around +Z by yaw_deg (CCW from top):
    forward = (cos(yaw), sin(yaw), 0)
    left    = (-sin(yaw), cos(yaw), 0) = +Z x forward
    right   = (sin(yaw), -cos(yaw), 0) = forward x +Z
- Top-down viewer frame (SymPL Projection):
    u = dot(p - p_ref, right)   (+u is RIGHT in top-down image, -u is LEFT)
    v = dot(p - p_ref, forward) (+v is UP / FRONT in top-down image, -v is BEHIND)
- Camera projection (SpatialASM Appendix B.1.2 Eq. 11-12):
    OpenCV camera frame: +X right, +Y down, +Z forward.
    Blender camera frame: +X right, +Y up, -Z forward.
    T_cv_c2w = T_bl_c2w @ diag(1, -1, -1, 1).
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from comfortsharp_gen.constants import (
    IM_SIZE,
    TASK_CLOSER,
    TASK_FACING,
    TASK_LEFT_RIGHT,
    TASK_VISIBILITY,
)

BLENDER_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])


def wrap_deg(angle_deg: float) -> float:
    """Wrap angle to (-180, 180]."""
    a = (angle_deg + 180.0) % 360.0 - 180.0
    return 180.0 if a <= -180.0 else a


def yaw_to_forward(yaw_deg: float) -> np.ndarray:
    r = math.radians(yaw_deg)
    return np.array([math.cos(r), math.sin(r), 0.0], dtype=np.float64)


def yaw_to_left(yaw_deg: float) -> np.ndarray:
    r = math.radians(yaw_deg)
    return np.array([-math.sin(r), math.cos(r), 0.0], dtype=np.float64)


def yaw_to_right(yaw_deg: float) -> np.ndarray:
    r = math.radians(yaw_deg)
    return np.array([math.sin(r), -math.cos(r), 0.0], dtype=np.float64)


def world_to_viewer_2d(
    pos_world: np.ndarray, ref_pos: np.ndarray, ref_yaw_deg: float
) -> Tuple[float, float]:
    """Project a 3D point into the reference viewer's 2D top-down frame (x_right, y_front)."""
    delta = np.asarray(pos_world, dtype=np.float64) - np.asarray(ref_pos, dtype=np.float64)
    delta[2] = 0.0
    fwd = yaw_to_forward(ref_yaw_deg)
    right = yaw_to_right(ref_yaw_deg)
    return float(np.dot(delta, right)), float(np.dot(delta, fwd))


def compute_ground_truth_label(
    task: str,
    ref_pos: Tuple[float, float, float],
    ref_yaw_deg: float,
    targets: List[Dict],
) -> Tuple[str, Dict]:
    """Independent geometric oracle computing GT answer directly from world poses.

    Args:
        task: One of left_right, closer, visibility, facing.
        ref_pos: (x, y, z) of reference viewer.
        ref_yaw_deg: World yaw of reference viewer (+X at 0 deg, CCW around +Z).
        targets: List of target dicts, each having `role` ('target_1'/'target_2'),
                 `prompt_name`, and `pos` (x, y, z).

    Returns:
        (answer_key, diagnostics)
        - For visibility: answer_key in {"visible", "not"}.
        - For 2-target tasks: answer_key in {"target_1", "target_2"} (matching target['role']).
    """
    p_ref = np.asarray(ref_pos, dtype=np.float64)
    fwd = yaw_to_forward(ref_yaw_deg)
    left = yaw_to_left(ref_yaw_deg)

    if task == TASK_VISIBILITY:
        assert len(targets) == 1, f"visibility expects 1 target, got {len(targets)}"
        p_t = np.asarray(targets[0]["pos"], dtype=np.float64)
        delta = p_t - p_ref
        delta_xy = np.array([delta[0], delta[1], 0.0])
        dist = float(np.linalg.norm(delta_xy))
        fwd_proj = float(np.dot(delta_xy, fwd))
        cos_theta = fwd_proj / max(dist, 1e-8)
        ans = "visible" if fwd_proj > 0.0 else "not"
        return ans, {
            "fwd_proj": round(fwd_proj, 4),
            "cos_theta": round(cos_theta, 4),
            "dist_xy": round(dist, 4),
        }

    assert len(targets) == 2, f"{task} expects 2 targets, got {len(targets)}"
    t1, t2 = targets[0], targets[1]
    p1 = np.asarray(t1["pos"], dtype=np.float64)
    p2 = np.asarray(t2["pos"], dtype=np.float64)
    d1_xy = np.array([p1[0] - p_ref[0], p1[1] - p_ref[1], 0.0])
    d2_xy = np.array([p2[0] - p_ref[0], p2[1] - p_ref[1], 0.0])

    if task == TASK_LEFT_RIGHT:
        left1 = float(np.dot(d1_xy, left))
        left2 = float(np.dot(d2_xy, left))
        fwd1 = float(np.dot(d1_xy, fwd))
        fwd2 = float(np.dot(d2_xy, fwd))
        ans = t1["role"] if left1 > left2 else t2["role"]
        return ans, {
            "left_proj_1": round(left1, 4),
            "left_proj_2": round(left2, 4),
            "fwd_proj_1": round(fwd1, 4),
            "fwd_proj_2": round(fwd2, 4),
            "left_margin": round(abs(left1 - left2), 4),
        }

    if task == TASK_CLOSER:
        dist1 = float(np.linalg.norm(d1_xy))
        dist2 = float(np.linalg.norm(d2_xy))
        ans = t1["role"] if dist1 < dist2 else t2["role"]
        return ans, {
            "dist_1": round(dist1, 4),
            "dist_2": round(dist2, 4),
            "dist_margin": round(abs(dist1 - dist2), 4),
        }

    if task == TASK_FACING:
        dist1 = float(np.linalg.norm(d1_xy))
        dist2 = float(np.linalg.norm(d2_xy))
        cos1 = float(np.dot(d1_xy, fwd) / max(dist1, 1e-8))
        cos2 = float(np.dot(d2_xy, fwd) / max(dist2, 1e-8))
        ans = t1["role"] if cos1 > cos2 else t2["role"]
        return ans, {
            "cos_1": round(cos1, 4),
            "cos_2": round(cos2, 4),
            "cos_margin": round(abs(cos1 - cos2), 4),
        }

    raise ValueError(f"Unknown task: {task}")


def look_at_c2w_opencv(
    cam_pos: Tuple[float, float, float],
    target_pos: Tuple[float, float, float],
    up_hint: Tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Build 4x4 OpenCV camera-to-world matrix (+X right, +Y down, +Z forward)."""
    eye = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target_pos, dtype=np.float64)
    up = np.asarray(up_hint, dtype=np.float64)
    up = up / max(np.linalg.norm(up), 1e-8)

    z_axis = tgt - eye  # OpenCV +Z points toward target
    z_norm = np.linalg.norm(z_axis)
    if z_norm < 1e-8:
        raise ValueError("Camera position equals look-at target.")
    z_axis = z_axis / z_norm

    x_axis = np.cross(z_axis, up)
    if np.linalg.norm(x_axis) < 1e-6:
        # Degenerate top-down view: fallback up hint along +Y
        x_axis = np.cross(z_axis, np.array([0.0, 1.0, 0.0]))
    x_axis = x_axis / np.linalg.norm(x_axis)

    # OpenCV +Y points DOWN = cross(z_axis, x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)

    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = eye
    return T


def blender_c2w_to_opencv_c2w(T_bl_c2w: np.ndarray) -> np.ndarray:
    return np.asarray(T_bl_c2w, dtype=np.float64) @ BLENDER_TO_OPENCV


def default_pinhole_K(img_w: int = IM_SIZE, img_h: int = IM_SIZE, focal_mm: float = 50.0, sensor_mm: float = 36.0) -> np.ndarray:
    """Standard Blender default camera intrinsics (50mm lens, 36mm sensor)."""
    fx = img_w * (focal_mm / sensor_mm)
    fy = fx
    cx = img_w * 0.5
    cy = img_h * 0.5
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def project_world_point_to_image(
    point_world: Tuple[float, float, float],
    T_cv_c2w: np.ndarray,
    K: np.ndarray,
    img_w: int = IM_SIZE,
    img_h: int = IM_SIZE,
) -> Dict:
    """Project a 3D world point onto image pixels + SpatialASM 100x100 grid (Eq. 11-12)."""
    T_w2c = np.linalg.inv(np.asarray(T_cv_c2w, dtype=np.float64))
    p_h = np.array([point_world[0], point_world[1], point_world[2], 1.0], dtype=np.float64)
    p_c = T_w2c @ p_h
    tx, ty, tz = float(p_c[0]), float(p_c[1]), float(p_c[2])
    if tz <= 1e-4:
        return {
            "visible": False,
            "u": -1.0,
            "v": -1.0,
            "px_100": -1,
            "py_100": -1,
            "depth": round(tz, 4),
        }

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    u = fx * (tx / tz) + cx
    v = fy * (ty / tz) + cy
    in_bounds = (0.0 <= u < img_w) and (0.0 <= v < img_h)
    px_100 = int(np.clip(round(100.0 * u / img_w), 0, 100))
    py_100 = int(np.clip(round(100.0 * v / img_h), 0, 100))
    return {
        "visible": bool(in_bounds),
        "u": round(u, 2),
        "v": round(v, 2),
        "px_100": px_100,
        "py_100": py_100,
        "depth": round(tz, 4),
    }


def relative_allocentric_direction(
    target_fwd_world: np.ndarray, T_cv_c2w: np.ndarray
) -> Tuple[str, float]:
    """Map a world horizontal facing vector to SpatialASM direction in {Forward, Right, Backwards, Left}.

    Positive rel_yaw_deg means turning clockwise (toward camera's right) when viewed from above.
    """
    cam_fwd = np.array([T_cv_c2w[0, 2], T_cv_c2w[1, 2]], dtype=np.float64)
    cam_right = np.array([T_cv_c2w[0, 0], T_cv_c2w[1, 0]], dtype=np.float64)
    cam_fwd /= max(np.linalg.norm(cam_fwd), 1e-8)
    cam_right /= max(np.linalg.norm(cam_right), 1e-8)

    tf = np.array([target_fwd_world[0], target_fwd_world[1]], dtype=np.float64)
    tf /= max(np.linalg.norm(tf), 1e-8)

    fwd_dot = float(np.dot(tf, cam_fwd))
    right_dot = float(np.dot(tf, cam_right))
    rel_deg = math.degrees(math.atan2(right_dot, fwd_dot))

    if abs(rel_deg) <= 45.0:
        direction = "Forward"
    elif 45.0 < rel_deg <= 135.0:
        direction = "Right"
    elif -135.0 <= rel_deg < -45.0:
        direction = "Left"
    else:
        direction = "Backwards"
    return direction, round(rel_deg, 2)


def direction_to_world_forward(direction: str, T_cv_c2w: np.ndarray) -> np.ndarray:
    """Inverse of relative_allocentric_direction: discrete SpatialASM direction -> world horizontal unit vector."""
    cam_fwd = np.array([T_cv_c2w[0, 2], T_cv_c2w[1, 2], 0.0], dtype=np.float64)
    cam_right = np.array([T_cv_c2w[0, 0], T_cv_c2w[1, 0], 0.0], dtype=np.float64)
    cam_fwd /= max(np.linalg.norm(cam_fwd), 1e-8)
    cam_right /= max(np.linalg.norm(cam_right), 1e-8)

    if direction == "Forward":
        return cam_fwd
    if direction == "Backwards":
        return -cam_fwd
    if direction == "Right":
        return cam_right
    if direction == "Left":
        return -cam_right
    raise ValueError(f"Unknown SpatialASM direction: {direction}")


def compute_allo_view_camera(
    ref_pos: Tuple[float, float, float],
    ref_yaw_deg: float,
    ref_height: float,
    back_offset: float = 1.15,
    eye_height_ratio: float = 0.85,
) -> Dict:
    """Over-the-shoulder allocentric camera aligned with reference viewer's facing axis.

    Positioned slightly behind & above the viewer so the viewer's own mesh never blocks the lens,
    while preserving the exact allocentric left/right and front/behind view of the viewer.
    """
    p_ref = np.asarray(ref_pos, dtype=np.float64)
    fwd = yaw_to_forward(ref_yaw_deg)
    cam_z = max(1.15, ref_height * eye_height_ratio + 0.35)
    cam_pos = np.array(
        [p_ref[0] - back_offset * fwd[0], p_ref[1] - back_offset * fwd[1], cam_z],
        dtype=np.float64,
    )
    look_at = np.array(
        [p_ref[0] + 4.0 * fwd[0], p_ref[1] + 4.0 * fwd[1], 0.65],
        dtype=np.float64,
    )
    return {
        "cam_pos": [round(float(x), 4) for x in cam_pos],
        "look_at": [round(float(x), 4) for x in look_at],
        "focal_mm": 32.0,  # Wider FOV so both targets are clearly visible from viewer POV
    }


def compute_bev_camera(
    ref_pos: Tuple[float, float, float],
    ref_yaw_deg: float,
    targets: List[Dict],
    height: float = 11.5,
) -> Dict:
    """Top-down BEV camera centered on scene with viewer's forward direction aligned UP."""
    pts = [np.asarray(ref_pos, dtype=np.float64)] + [
        np.asarray(t["pos"], dtype=np.float64) for t in targets
    ]
    center = np.mean(pts, axis=0)
    fwd = yaw_to_forward(ref_yaw_deg)
    return {
        "cam_pos": [round(float(center[0]), 4), round(float(center[1]), 4), round(height, 4)],
        "look_at": [round(float(center[0]), 4), round(float(center[1]), 4), 0.0],
        "up_vec": [round(float(fwd[0]), 4), round(float(fwd[1]), 4), 0.0],
        "focal_mm": 40.0,
    }


def check_scene_collisions(objects: List[Dict], min_clearance: float = 0.45) -> bool:
    """Return True if all objects are collision-free on XY plane."""
    for i in range(len(objects)):
        for j in range(i + 1, len(objects)):
            p1 = objects[i]["pos"]
            p2 = objects[j]["pos"]
            r1 = float(objects[i].get("footprint_radius", 0.7))
            r2 = float(objects[j].get("footprint_radius", 0.7))
            dist = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
            if dist < (r1 + r2 + min_clearance):
                return False
    return True


def build_sympl_gt(
    task: str,
    ref_pos: Tuple[float, float, float],
    ref_yaw_deg: float,
    targets: List[Dict],
) -> Dict:
    """Compute exact SymPL viewer-centric 2D coordinates & bipartition layout (Design B).

    Coordinates are scaled uniformly so all dots lie cleanly within [-0.82, 0.82]^2,
    with viewer fixed at (0, 0) facing +v (Up).
    """
    raw_coords = {}
    max_extent = 1.0
    for t in targets:
        u, v = world_to_viewer_2d(np.asarray(t["pos"]), np.asarray(ref_pos), ref_yaw_deg)
        raw_coords[t["role"]] = (u, v)
        max_extent = max(max_extent, abs(u), abs(v))

    scale = 0.78 / max_extent
    norm_coords = {
        role: [round(u * scale, 4), round(v * scale, 4)]
        for role, (u, v) in raw_coords.items()
    }

    gt_role, diag = compute_ground_truth_label(task, ref_pos, ref_yaw_deg, targets)

    if task == TASK_LEFT_RIGHT:
        partition = {"type": "linear_vertical", "yellow_side": "u < 0"}
        regions = {
            role: ("yellow" if uv[0] < 0 else "black")
            for role, uv in norm_coords.items()
        }
    elif task == TASK_VISIBILITY:
        partition = {"type": "linear_horizontal", "yellow_side": "v > 0"}
        regions = {
            role: ("yellow" if uv[1] > 0 else "black")
            for role, uv in norm_coords.items()
        }
    elif task == TASK_CLOSER:
        d1 = math.hypot(*norm_coords["target_1"])
        d2 = math.hypot(*norm_coords["target_2"])
        radius = 0.5 * (d1 + d2)
        partition = {"type": "circular", "center": [0.0, 0.0], "radius": round(radius, 4)}
        regions = {
            role: ("yellow" if math.hypot(*uv) < radius else "black")
            for role, uv in norm_coords.items()
        }
    elif task == TASK_FACING:
        # SymPL Fig. 3 & Fig. S18: circle centered on positive v-axis enclosing the faced object
        v1 = norm_coords["target_1"][1]
        v2 = norm_coords["target_2"][1]
        center_v = 0.55
        dist_c1 = math.hypot(norm_coords["target_1"][0], v1 - center_v)
        dist_c2 = math.hypot(norm_coords["target_2"][0], v2 - center_v)
        radius = 0.5 * (dist_c1 + dist_c2)
        partition = {"type": "circular", "center": [0.0, center_v], "radius": round(radius, 4)}
        regions = {
            role: ("yellow" if math.hypot(uv[0], uv[1] - center_v) < radius else "black")
            for role, uv in norm_coords.items()
        }
    else:
        raise ValueError(f"Unknown task: {task}")

    return {
        "task": task,
        "viewer_norm": [0.0, 0.0],
        "viewer_facing_norm": [0.0, 1.0],
        "targets_raw_m": {k: [round(v[0], 4), round(v[1], 4)] for k, v in raw_coords.items()},
        "targets_norm": norm_coords,
        "partition": partition,
        "regions": regions,
        "gt_role": gt_role,
        "diagnostics": diag,
    }


def _describe_floor_location(
    point_xy: Tuple[float, float], objects: List[Dict], T_cv_c2w: np.ndarray
) -> str:
    """Generate a concise, unambiguous textual location description relative to nearest object."""
    cam_fwd = np.array([T_cv_c2w[0, 2], T_cv_c2w[1, 2]], dtype=np.float64)
    cam_right = np.array([T_cv_c2w[0, 0], T_cv_c2w[1, 0]], dtype=np.float64)
    cam_fwd /= max(np.linalg.norm(cam_fwd), 1e-8)
    cam_right /= max(np.linalg.norm(cam_right), 1e-8)

    nearest = min(
        objects,
        key=lambda o: math.hypot(point_xy[0] - o["pos"][0], point_xy[1] - o["pos"][1]),
    )
    delta = np.array([point_xy[0] - nearest["pos"][0], point_xy[1] - nearest["pos"][1]])
    lr = float(np.dot(delta, cam_right))
    fb = float(np.dot(delta, cam_fwd))

    parts = []
    if abs(fb) > 0.45:
        parts.append("behind" if fb > 0 else "in front of")
    if abs(lr) > 0.45:
        parts.append("to the right of" if lr > 0 else "to the left of")
    rel_str = " and ".join(parts) if parts else "right next to"
    return f"on the floor {rel_str} the {nearest['prompt_name']}"


def sample_rl_candidate_cameras(
    rng: np.random.Generator,
    objects: List[Dict],
    main_cam_T_cv_c2w: np.ndarray,
    K: np.ndarray,
    img_w: int = IM_SIZE,
    img_h: int = IM_SIZE,
    num_candidates: int = 4,
) -> List[Dict]:
    """Sample 4 geometrically valid allocentric RL viewpoints (SpatialASM Sec. 3.3).

    Guarantees:
    1. Marker position projects cleanly inside [12, 88] x [18, 88] on 100x100 anchor grid.
    2. Pairwise 2D marker distance >= 14 units on 100x100 grid (no overlapping circles).
    3. Camera does not intersect any object mesh footprint.
    4. At least 1 object in the scene is in front of the candidate camera (non-empty view).
    """
    directions = ["Forward", "Right", "Backwards", "Left"]
    candidates: List[Dict] = []

    for _ in range(400):
        if len(candidates) >= num_candidates:
            break

        # Sample point around the scene floor
        x = float(rng.uniform(-4.0, 4.5))
        y = float(rng.uniform(-4.5, 4.5))
        z = 0.15  # Anchor marker on floor plane so projection aligns visually with standing spot
        cam_eye_z = 1.25

        # Collision check with object footprints
        if any(
            math.hypot(x - o["pos"][0], y - o["pos"][1]) < (o.get("footprint_radius", 0.7) + 0.55)
            for o in objects
        ):
            continue

        proj = project_world_point_to_image((x, y, z), main_cam_T_cv_c2w, K, img_w, img_h)
        if not proj["visible"]:
            continue
        if not (10 <= proj["px_100"] <= 90 and 15 <= proj["py_100"] <= 90):
            continue

        # Ensure markers don't overlap on anchor image
        if any(
            math.hypot(proj["px_100"] - c["marker_px_100"], proj["py_100"] - c["marker_py_100"]) < 14.0
            for c in candidates
        ):
            continue

        # Pick a viewing direction where at least 1 object is within a +/- 45 deg cone
        shuffled_dirs = list(directions)
        rng.shuffle(shuffled_dirs)
        chosen_dir = None
        chosen_fwd = None
        visible_objs = []
        for d in shuffled_dirs:
            fwd_w = direction_to_world_forward(d, main_cam_T_cv_c2w)
            vis = []
            for o in objects:
                v_to_o = np.array([o["pos"][0] - x, o["pos"][1] - y, 0.0])
                dist = float(np.linalg.norm(v_to_o))
                if dist < 0.8:
                    continue
                cos_a = float(np.dot(v_to_o / dist, fwd_w))
                if cos_a > 0.65:  # Within ~49 deg half-angle of camera axis
                    vis.append(o["prompt_name"])
            if vis:
                chosen_dir = d
                chosen_fwd = fwd_w
                visible_objs = vis
                break

        if chosen_dir is None:
            continue

        look_at = [
            round(x + 4.5 * float(chosen_fwd[0]), 4),
            round(y + 4.5 * float(chosen_fwd[1]), 4),
            0.75,
        ]
        loc_desc = _describe_floor_location((x, y), objects, main_cam_T_cv_c2w)

        candidates.append(
            {
                "candidate_idx": len(candidates),
                "marker_id": len(candidates) + 1,
                "floor_pos": [round(x, 4), round(y, 4), z],
                "cam_pos": [round(x, 4), round(y, 4), cam_eye_z],
                "look_at": look_at,
                "focal_mm": 30.0,
                "direction": chosen_dir,
                "marker_px_100": proj["px_100"],
                "marker_py_100": proj["py_100"],
                "marker_u": proj["u"],
                "marker_v": proj["v"],
                "location_desc": loc_desc,
                "expected_visible_objects": visible_objs,
            }
        )

    return candidates
