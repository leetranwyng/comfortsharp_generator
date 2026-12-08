"""Clean Blender 4.0 headless Cycles CUDA/CPU Oracle Renderer for COMFORT# + SpatialASM.

Fixes all bugs discovered in CSE405/data_generation/utils.py:
- No UnboundLocalError when render_shadow=False.
- No TypeError on cam_pitch_deg=None.
- Never calls transform_apply(rotation=True) on placed scene objects, preserving exact world yaw.
- Preloads normalized asset meshes once per shard for fast Kaggle/Colab batch rendering.
- Extracts exact Blender camera intrinsics K, OpenCV extrinsics T_cv_c2w, 2D bboxes,
  and 100x100 SpatialASM coordinates, plus runs post-placement 2-way GT label assertion!

Usage (invoked automatically by run_shards.py):
    blender -b -P comfortsharp_gen/blender_renderer.py -- \
        --manifest /tmp/shard_000_spec.jsonl \
        --assets_dir assets/normalized \
        --base_scene assets/base_scene_centered.blend \
        --out_dir /tmp/shard_000_out \
        --device cuda --samples 32
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bpy
import numpy as np
from mathutils import Matrix, Vector

from comfortsharp_gen.constants import IM_SIZE
from comfortsharp_gen.geometry import (
    blender_c2w_to_opencv_c2w,
    compute_ground_truth_label,
    project_world_point_to_image,
    relative_allocentric_direction,
    wrap_deg,
)


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser(description="Render a shard of COMFORT# scenes in Blender 4.0.")
    parser.add_argument("--manifest", type=str, required=True, help="Input JSONL of scene specs.")
    parser.add_argument("--assets_dir", type=str, required=True, help="Directory of normalized *.blend assets.")
    parser.add_argument("--base_scene", type=str, required=True, help="Path to base_scene_centered.blend.")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for rendered images + meta.")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--samples", type=int, default=48, help="Cycles samples per pixel.")
    parser.add_argument("--denoise", action="store_true", help="Enable CPU OIDN denoiser (off by default for Kaggle stability & speed).")
    parser.add_argument("--resolution", type=int, default=IM_SIZE)
    parser.add_argument("--jpeg_quality", type=int, default=95)
    parser.add_argument("--render_shadow", action="store_true", default=True)
    parser.add_argument("--debug_arrows", action="store_true", help="Also render debug_rgb with viewer +front arrow.")
    return parser.parse_args(argv)


def setup_render_engine(device: str, samples: int, res: int, jpeg_quality: int, denoise: bool = False):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = bool(denoise)
    if denoise:
        if hasattr(scene.cycles, "denoiser"):
            try:
                scene.cycles.denoiser = "OPENIMAGEDENOISE"
            except Exception:
                pass
        if hasattr(scene.cycles, "denoising_use_gpu"):
            scene.cycles.denoising_use_gpu = False
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 4

    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = jpeg_quality
    scene.render.use_persistent_data = True

    if device == "cuda":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        cuda_devs = [d for d in prefs.devices if d.type == "CUDA"]
        for d in prefs.devices:
            d.use = False
        if cuda_devs:
            cuda_devs[0].use = True
            scene.cycles.device = "GPU"
            print(f"[INFO] Cycles CUDA enabled: {cuda_devs[0].name}", flush=True)
        else:
            scene.cycles.device = "CPU"
            print("[WARN] No CUDA device found; falling back to Cycles CPU.", flush=True)
    else:
        scene.cycles.device = "CPU"
        print("[INFO] Cycles CPU enabled.", flush=True)


def preload_normalized_assets(assets_dir: Path, needed_asset_ids: List[str]) -> Dict[str, bpy.types.Object]:
    """Load each normalized asset (.glb preferred, or .blend) once into an unlinked template dict."""
    templates: Dict[str, bpy.types.Object] = {}
    for asset_id in sorted(set(needed_asset_ids)):
        glb_path = assets_dir / f"{asset_id}.glb"
        blend_path = assets_dir / f"{asset_id}.blend"

        if glb_path.exists():
            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=str(glb_path))
            added = [o for o in bpy.data.objects if o not in before]
            meshes = [o for o in added if o.type == "MESH"]
            if not meshes:
                raise RuntimeError(f"No mesh objects imported from {glb_path}")

            # Apply any glTF root Empty transform into meshes and join into 1 clean template
            bpy.ops.object.select_all(action="DESELECT")
            for m in meshes:
                mat_w = m.matrix_world.copy()
                m.parent = None
                m.matrix_world = mat_w
                m.select_set(True)
            bpy.context.view_layer.objects.active = meshes[0]
            if len(meshes) > 1:
                bpy.ops.object.join()
            tmpl = bpy.context.active_object
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

            # Remove leftover empties from glTF import & unlink template from scene
            for o in added:
                if o != tmpl and o.name in bpy.data.objects:
                    bpy.data.objects.remove(o, do_unlink=True)
            for col in list(tmpl.users_collection):
                col.objects.unlink(tmpl)
        elif blend_path.exists():
            with bpy.data.libraries.load(str(blend_path), link=False) as (data_from, data_to):
                if asset_id in data_from.objects:
                    data_to.objects = [asset_id]
                else:
                    data_to.objects = [data_from.objects[0]]
            tmpl = data_to.objects[0]
            if tmpl is None:
                raise RuntimeError(f"Failed to load object from {blend_path}")
        else:
            raise FileNotFoundError(
                f"Normalized asset not found: expected {glb_path} or {blend_path}. Run normalize_assets.py first."
            )

        tmpl.rotation_mode = "XYZ"
        tmpl.rotation_euler = (0.0, 0.0, 0.0)
        tmpl.name = f"TMPL_{asset_id}"
        templates[asset_id] = tmpl
    print(f"[INFO] Preloaded {len(templates)} normalized assets into memory.", flush=True)
    return templates


def get_camera_intrinsics_K(cam_obj: bpy.types.Object, res_x: int, res_y: int) -> np.ndarray:
    """Compute exact 3x3 pinhole intrinsics matrix K from Blender camera data."""
    cam_data = cam_obj.data
    sensor_w = cam_data.sensor_width
    focal_mm = cam_data.lens
    if cam_data.sensor_fit == "VERTICAL":
        sensor_h = cam_data.sensor_height
        fy = res_y * (focal_mm / sensor_h)
        fx = fy
    else:
        fx = res_x * (focal_mm / sensor_w)
        fy = fx
    cx = res_x * 0.5 - cam_data.shift_x * res_x
    cy = res_y * 0.5 + cam_data.shift_y * res_y
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def aim_camera(cam_obj: bpy.types.Object, cam_pos: List[float], look_at: List[float], focal_mm: float = 50.0):
    cam_obj.data.lens = focal_mm
    cam_obj.location = Vector(cam_pos)
    direction = Vector(look_at) - Vector(cam_pos)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()


def aim_bev_camera(cam_obj: bpy.types.Object, cam_pos: List[float], up_vec_xy: List[float], focal_mm: float = 40.0):
    """Exact straight-down camera whose image UP (+Y_cam) aligns with viewer's forward vector."""
    cam_obj.data.lens = focal_mm
    cam_z = Vector((0.0, 0.0, 1.0))  # Camera looks along -cam_z = (0, 0, -1)
    cam_y = Vector((up_vec_xy[0], up_vec_xy[1], 0.0)).normalized()
    cam_x = cam_y.cross(cam_z).normalized()
    rot = Matrix((
        (cam_x.x, cam_y.x, cam_z.x, 0.0),
        (cam_x.y, cam_y.y, cam_z.y, 0.0),
        (cam_x.z, cam_y.z, cam_z.z, 0.0),
        (0.0,     0.0,     0.0,     1.0),
    ))
    cam_obj.matrix_world = Matrix.Translation(Vector(cam_pos)) @ rot
    bpy.context.view_layer.update()


def compute_object_2d_bbox_and_center(
    obj: bpy.types.Object, T_cv_c2w: np.ndarray, K: np.ndarray, res: int
) -> Dict:
    """Project all 8 world-space bounding-box corners of obj into image pixels."""
    corners_w = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    us, vs = [], []
    any_visible = False
    for c in corners_w:
        proj = project_world_point_to_image((c.x, c.y, c.z), T_cv_c2w, K, res, res)
        if proj["depth"] > 1e-4:
            us.append(proj["u"])
            vs.append(proj["v"])
            if proj["visible"]:
                any_visible = True

    center_w = sum(corners_w, Vector((0.0, 0.0, 0.0))) / 8.0
    center_proj = project_world_point_to_image(
        (center_w.x, center_w.y, center_w.z), T_cv_c2w, K, res, res
    )
    if us:
        x1 = max(0.0, min(us))
        y1 = max(0.0, min(vs))
        x2 = min(float(res - 1), max(us))
        y2 = min(float(res - 1), max(vs))
        bbox_px = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
    else:
        bbox_px = [0.0, 0.0, 0.0, 0.0]

    return {
        "visible_in_frame": any_visible,
        "bbox_2d_px": bbox_px,
        "center_3d_world": [round(center_w.x, 4), round(center_w.y, 4), round(center_w.z, 4)],
        "center_px_100": [center_proj["px_100"], center_proj["py_100"]],
        "center_uv_px": [center_proj["u"], center_proj["v"]],
        "depth_m": center_proj["depth"],
    }


def add_temp_viewer_arrow(pos: List[float], yaw_deg: float) -> bpy.types.Object:
    """Temporary bright RED arrow pointing along viewer's front for pilot diagnostic renders."""
    r = math.radians(yaw_deg)
    fwd = Vector((math.cos(r), math.sin(r), 0.0))
    length = 1.6
    shaft_len = length * 0.78
    head_len = length * 0.22
    base = Vector((pos[0], pos[1], 0.12))

    # Build oriented along +X then rotate around Z by yaw_deg
    bpy.ops.mesh.primitive_cylinder_add(radius=0.05, depth=shaft_len, location=(shaft_len * 0.5, 0.0, 0.0), rotation=(0, math.radians(90), 0))
    shaft = bpy.context.active_object
    bpy.ops.mesh.primitive_cone_add(radius1=0.13, depth=head_len, location=(shaft_len + head_len * 0.5, 0.0, 0.0), rotation=(0, math.radians(90), 0))
    head = bpy.context.active_object

    mat = bpy.data.materials.get("DebugRedArrowMat")
    if mat is None:
        mat = bpy.data.materials.new("DebugRedArrowMat")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (1.0, 0.02, 0.02, 1.0)
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = (1.0, 0.02, 0.02, 1.0)
                bsdf.inputs["Emission Strength"].default_value = 0.8

    shaft.data.materials.append(mat)
    head.data.materials.append(mat)
    bpy.ops.object.select_all(action="DESELECT")
    shaft.select_set(True)
    head.select_set(True)
    bpy.context.view_layer.objects.active = shaft
    bpy.ops.object.join()
    arrow = bpy.context.active_object
    arrow.name = "TEMP_VIEWER_ARROW"
    arrow.location = base
    arrow.rotation_euler = (0.0, 0.0, r)
    return arrow


def render_single_scene(
    spec: Dict,
    templates: Dict[str, bpy.types.Object],
    cam_obj: bpy.types.Object,
    out_dir: Path,
    res: int,
    debug_arrows: bool,
) -> Dict:
    scene_id = spec["scene_id"]
    img_dir = out_dir / "images" / scene_id
    img_dir.mkdir(parents=True, exist_ok=True)

    # 1. Instantiate scene objects cleanly from preloaded templates (no rotation baking!)
    placed_objs: List[Tuple[Dict, bpy.types.Object]] = []
    for o_spec in spec["objects"]:
        tmpl = templates[o_spec["asset_id"]]
        inst = tmpl.copy()
        inst.name = f"INST_{o_spec['role']}_{o_spec['asset_id']}"
        # CRITICAL: glTF importer defaults objects to 'QUATERNION', which ignores rotation_euler!
        inst.rotation_mode = "XYZ"
        inst.location = Vector(o_spec["pos"])
        inst.rotation_euler = (0.0, 0.0, math.radians(o_spec["yaw_deg"]))
        bpy.context.collection.objects.link(inst)
        placed_objs.append((o_spec, inst))

    bpy.context.view_layer.update()

    # 2. INDEPENDENT POST-PLACEMENT 2-WAY VERIFICATION directly from Blender's world matrix!
    viewer_spec, viewer_obj = placed_objs[0]
    actual_ref_pos = tuple(float(v) for v in viewer_obj.matrix_world.translation)
    actual_ref_fwd = viewer_obj.matrix_world.to_quaternion() @ Vector((1.0, 0.0, 0.0))
    actual_ref_yaw = wrap_deg(math.degrees(math.atan2(actual_ref_fwd.y, actual_ref_fwd.x)))

    # Strict yaw check on EVERY placed object (catches any rotation_mode or transform bug immediately!)
    for o_spec, o_obj in placed_objs:
        o_fwd = o_obj.matrix_world.to_quaternion() @ Vector((1.0, 0.0, 0.0))
        o_yaw = wrap_deg(math.degrees(math.atan2(o_fwd.y, o_fwd.x)))
        yaw_err = abs(wrap_deg(o_yaw - o_spec["yaw_deg"]))
        if yaw_err > 0.2:
            raise AssertionError(
                f"[FATAL] Placement yaw mismatch on {scene_id} ({o_spec['role']} {o_spec['asset_id']}): "
                f"expected={o_spec['yaw_deg']:.2f} deg vs blender={o_yaw:.2f} deg (rotation_mode={o_obj.rotation_mode})"
            )

    actual_targets = []
    for t_spec, t_obj in placed_objs[1:]:
        actual_targets.append({
            "role": t_spec["role"],
            "prompt_name": t_spec["prompt_name"],
            "pos": tuple(float(v) for v in t_obj.matrix_world.translation),
        })

    verified_gt, verified_diag = compute_ground_truth_label(
        spec["task"], actual_ref_pos, actual_ref_yaw, actual_targets
    )
    if verified_gt != spec["gt_answer_key"]:
        raise AssertionError(
            f"[FATAL] Post-placement Blender label mismatch on {scene_id}: "
            f"spec={spec['gt_answer_key']} vs blender={verified_gt} | diag={verified_diag}"
        )

    # 3. Render Main RGB Camera
    cam_cfg = spec["camera"]
    aim_camera(cam_obj, cam_cfg["cam_pos"], cam_cfg["look_at"], focal_mm=cam_cfg.get("focal_mm", 50.0))
    bpy.context.scene.camera = cam_obj

    T_bl_c2w = np.array(cam_obj.matrix_world, dtype=np.float64)
    T_cv_c2w = blender_c2w_to_opencv_c2w(T_bl_c2w)
    K = get_camera_intrinsics_K(cam_obj, res, res)

    rgb_rel = f"images/{scene_id}/rgb.jpg"
    bpy.context.scene.render.filepath = str(out_dir / rgb_rel)
    bpy.ops.render.render(write_still=True)

    # Extract exact 2D bboxes & 100x100 pixel coordinates from rendered main camera
    enriched_objects = []
    for o_spec, o_obj in placed_objs:
        proj_info = compute_object_2d_bbox_and_center(o_obj, T_cv_c2w, K, res)
        o_fwd = o_obj.matrix_world.to_quaternion() @ Vector((1.0, 0.0, 0.0))
        enriched_objects.append({
            **o_spec,
            "actual_pos_world": [round(float(v), 4) for v in o_obj.matrix_world.translation],
            "actual_forward_world": [round(float(o_fwd.x), 4), round(float(o_fwd.y), 4), round(float(o_fwd.z), 4)],
            **proj_info,
        })

    viewer_dir_sp, viewer_rel_yaw = relative_allocentric_direction(
        np.array([actual_ref_fwd.x, actual_ref_fwd.y, 0.0]), T_cv_c2w
    )

    renders = {"rgb": rgb_rel}

    # Optional debug arrow image (for pilot human visual check only; NEVER used for model input!)
    if debug_arrows:
        arrow = add_temp_viewer_arrow(list(actual_ref_pos), actual_ref_yaw)
        dbg_rel = f"images/{scene_id}/debug_rgb.jpg"
        bpy.context.scene.render.filepath = str(out_dir / dbg_rel)
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(arrow, do_unlink=True)
        renders["debug_rgb"] = dbg_rel

    # 4. Render Design A Allocentric First-Person / Over-the-Shoulder View
    if spec["render_flags"].get("allo_view") and "allo_camera" in spec:
        ac = spec["allo_camera"]
        aim_camera(cam_obj, ac["cam_pos"], ac["look_at"], focal_mm=ac.get("focal_mm", 32.0))
        allo_rel = f"images/{scene_id}/allo_view.jpg"
        bpy.context.scene.render.filepath = str(out_dir / allo_rel)
        bpy.ops.render.render(write_still=True)
        renders["allo_view"] = allo_rel

    # 5. Render Design B Orthogonal-like Top-Down BEV (viewer forward = UP)
    if spec["render_flags"].get("bev_view") and "bev_camera" in spec:
        bc = spec["bev_camera"]
        aim_bev_camera(cam_obj, bc["cam_pos"], bc["up_vec"], focal_mm=bc.get("focal_mm", 40.0))
        bev_rel = f"images/{scene_id}/bev_view.jpg"
        bpy.context.scene.render.filepath = str(out_dir / bev_rel)
        bpy.ops.render.render(write_still=True)
        renders["bev_view"] = bev_rel

    # 6. Render SpatialASM Stage 2 RL Candidate Views (exact Blender camera projection!)
    rl_records = []
    if spec["render_flags"].get("rl_views") and spec.get("rl_candidates"):
        for cand in spec["rl_candidates"]:
            c_idx = cand["candidate_idx"]
            aim_camera(cam_obj, cand["cam_pos"], cand["look_at"], focal_mm=cand.get("focal_mm", 30.0))
            rl_rel = f"images/{scene_id}/rl_view_{c_idx}.jpg"
            bpy.context.scene.render.filepath = str(out_dir / rl_rel)
            bpy.ops.render.render(write_still=True)

            # Recompute exact marker pixel on main camera using exact Blender K & T_cv_c2w
            exact_proj = project_world_point_to_image(cand["floor_pos"], T_cv_c2w, K, res, res)
            rl_records.append({
                **cand,
                "image_rel": rl_rel,
                "marker_px_100": exact_proj["px_100"],
                "marker_py_100": exact_proj["py_100"],
                "marker_u": exact_proj["u"],
                "marker_v": exact_proj["v"],
                "marker_visible": exact_proj["visible"],
            })
        renders["rl_views"] = [r["image_rel"] for r in rl_records]

    # 7. Cleanup temporary scene instances so memory stays flat across shard
    for _, inst in placed_objs:
        bpy.data.objects.remove(inst, do_unlink=True)

    return {
        **spec,
        "camera_exact": {
            "K": [[round(float(x), 4) for x in row] for row in K.tolist()],
            "T_cv_c2w": [[round(float(x), 5) for x in row] for row in T_cv_c2w.tolist()],
            "resolution": [res, res],
        },
        "objects": enriched_objects,
        "viewer_spatialasm_direction": viewer_dir_sp,
        "viewer_rel_yaw_to_cam_deg": viewer_rel_yaw,
        "blender_verified_gt": verified_gt,
        "blender_verified_diagnostics": verified_diag,
        "rl_candidates": rl_records,
        "renders": renders,
    }


def main():
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    assets_dir = Path(args.assets_dir).resolve()
    base_scene_path = Path(args.base_scene).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(manifest_path, "r", encoding="utf-8") as f:
        specs = [json.loads(line) for line in f if line.strip()]

    if not specs:
        print("[WARN] Empty manifest; nothing to render.")
        return

    needed_assets = [o["asset_id"] for s in specs for o in s["objects"]]

    # Open base_scene_centered.blend ONCE per shard
    bpy.ops.wm.open_mainfile(filepath=str(base_scene_path))
    setup_render_engine(args.device, args.samples, args.resolution, args.jpeg_quality, denoise=args.denoise)
    templates = preload_normalized_assets(assets_dir, needed_assets)

    cam_obj = bpy.data.objects.get("Camera") or bpy.context.scene.camera
    if cam_obj is None:
        bpy.ops.object.camera_add(location=(12.0, 0.0, 3.0))
        cam_obj = bpy.context.active_object
        bpy.context.scene.camera = cam_obj
    # CRITICAL: base_scene_centered.blend has a 'Track To' constraint targeting Empty at (0,0,0),
    # which would otherwise silently override allo_view, bev_view, and rl_view camera rotations!
    cam_obj.constraints.clear()
    cam_obj.rotation_mode = "XYZ"

    meta_path = out_dir / "metadata.jsonl"
    t0 = time.time()
    with open(meta_path, "w", encoding="utf-8") as mf:
        for i, spec in enumerate(specs):
            rec = render_single_scene(
                spec=spec,
                templates=templates,
                cam_obj=cam_obj,
                out_dir=out_dir,
                res=args.resolution,
                debug_arrows=args.debug_arrows,
            )
            mf.write(json.dumps(rec) + "\n")
            mf.flush()
            if (i + 1) % 10 == 0 or (i + 1) == len(specs):
                elapsed = time.time() - t0
                rate = elapsed / (i + 1)
                print(
                    f"[RENDER] {i + 1}/{len(specs)} scenes done | {rate:.2f}s/scene | elapsed {elapsed:.1f}s",
                    flush=True,
                )

    print(f"[OK] Shard render complete -> {meta_path}", flush=True)


if __name__ == "__main__":
    main()
