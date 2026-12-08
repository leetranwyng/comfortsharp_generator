"""Blender headless sanity-check script for the 12 normalized COMFORT# assets.

In a single fast Blender run (loading each .glb once), renders:
  1. `individual/00_Sofa.png` .. `11_Snowman.png` — 12 individual 512x512 solo renders
     (each object at origin facing +X with RED +X front & GREEN +Y left arrows).
  2. `lineup_side_by_side.png` & `lineup_side_by_side_arrows.png` — 1 wide 1920x640 image
     with ALL 12 models standing side-by-side in ONE single row at x=0 (identical distance
     to camera for exact relative height/size comparison!).
  3. `lineup_2row_front.png`, `lineup_2row_arrows.png`, `lineup_topdown.png` — compact 2x6 studio
     overview and top-down alignment check.
  4. `lineup_stats.json` — exact measured bounding boxes & heights for all 12 assets.

Usage:
    blender -b -P comfortsharp_gen/sanity_check_lineup.py -- \
        --assets_dir assets/normalized \
        --base_scene assets/base_scene_centered.blend \
        --out_dir /kaggle/working/sanity_check \
        --device cuda --samples 24
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bpy
from mathutils import Vector

from comfortsharp_gen.constants import ASSET_IDS, DEFAULT_BASE_SCENE


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser(description="Render 12 individual assets + 12-model side-by-side lineup.")
    parser.add_argument("--assets_dir", type=str, required=True, help="Directory with 12 normalized .glb/.blend files.")
    parser.add_argument("--base_scene", type=str, default=str(DEFAULT_BASE_SCENE))
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--denoise", action="store_true", help="Enable CPU OpenImageDenoise (off by default to avoid Kaggle GPU OIDN crash).")
    parser.add_argument("--solo_size", type=int, default=512, help="Resolution for each of the 12 individual renders.")
    parser.add_argument("--skip_2row", action="store_true", help="Skip extra 2-row/topdown renders.")
    return parser.parse_args(argv)


def configure_cycles(device: str, samples: int, width: int, height: int, denoise: bool = False):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    # CRITICAL on Kaggle T4 (sm_75): Blender 4.5 GPU OIDN can spike VRAM/threads and kill the kernel.
    # Studio scenes are clean at 48 samples without denoising (and 5x faster!); if --denoise is enabled, force CPU OIDN.
    scene.cycles.use_denoising = bool(denoise)
    if denoise:
        if hasattr(scene.cycles, "denoiser"):
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
        if hasattr(scene.cycles, "denoising_use_gpu"):
            scene.cycles.denoising_use_gpu = False
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    if device == "cuda":
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = "CUDA"
            prefs.get_devices()
            cuda_devs = [d for d in prefs.devices if d.type == "CUDA"]
            for d in prefs.devices:
                d.use = False
            if cuda_devs:
                # Use strictly 1 GPU per Blender process to avoid multi-GPU CUDA conflicts on Kaggle T4 x2
                cuda_devs[0].use = True
                scene.cycles.device = "GPU"
                print(f"[INFO] Cycles CUDA GPU enabled: {cuda_devs[0].name}", flush=True)
            else:
                scene.cycles.device = "CPU"
        except Exception:
            scene.cycles.device = "CPU"
    else:
        scene.cycles.device = "CPU"


def load_asset_object(assets_dir: Path, asset_id: str) -> bpy.types.Object:
    glb_path = assets_dir / f"{asset_id}.glb"
    blend_path = assets_dir / f"{asset_id}.blend"

    if glb_path.exists():
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(glb_path))
        added = [o for o in bpy.data.objects if o not in before]
        meshes = [o for o in added if o.type == "MESH"]
        if not meshes:
            raise RuntimeError(f"No mesh imported from {glb_path}")
        bpy.ops.object.select_all(action="DESELECT")
        for m in meshes:
            mw = m.matrix_world.copy()
            m.parent = None
            m.matrix_world = mw
            m.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        if len(meshes) > 1:
            bpy.ops.object.join()
        obj = bpy.context.active_object
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        for o in added:
            if o != obj and o.name in bpy.data.objects:
                bpy.data.objects.remove(o, do_unlink=True)
        obj.name = f"ASSET_{asset_id}"
        return obj

    if blend_path.exists():
        with bpy.data.libraries.load(str(blend_path), link=False) as (data_from, data_to):
            data_to.objects = [asset_id] if asset_id in data_from.objects else [data_from.objects[0]]
        obj = data_to.objects[0]
        bpy.context.collection.objects.link(obj)
        obj.name = f"ASSET_{asset_id}"
        return obj

    raise FileNotFoundError(f"Missing {asset_id}.glb (or .blend) in {assets_dir}")


def get_bbox_dims(obj: bpy.types.Object) -> Dict:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    obj_eval = obj.evaluated_get(depsgraph)
    corners = [obj_eval.matrix_world @ Vector(c) for c in obj_eval.bound_box]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    return {
        "x_min": round(min(xs), 3), "x_max": round(max(xs), 3),
        "y_min": round(min(ys), 3), "y_max": round(max(ys), 3),
        "z_min": round(min(zs), 3), "z_max": round(max(zs), 3),
        "size_xyz": [round(max(xs) - min(xs), 3), round(max(ys) - min(ys), 3), round(max(zs) - min(zs), 3)],
    }


def make_arrow(name: str, direction: str, length: float, color_rgba) -> bpy.types.Object:
    shaft_len = length * 0.76
    head_len = length * 0.24
    if direction == "+X":
        shaft_loc = (shaft_len * 0.5, 0.0, 0.0)
        head_loc = (shaft_len + head_len * 0.5, 0.0, 0.0)
        rot = (0.0, math.radians(90.0), 0.0)
    else:
        shaft_loc = (0.0, shaft_len * 0.5, 0.0)
        head_loc = (0.0, shaft_len + head_len * 0.5, 0.0)
        rot = (math.radians(-90.0), 0.0, 0.0)

    bpy.ops.mesh.primitive_cylinder_add(radius=0.035, depth=shaft_len, location=shaft_loc, rotation=rot)
    shaft = bpy.context.active_object
    bpy.ops.mesh.primitive_cone_add(radius1=0.095, depth=head_len, location=head_loc, rotation=rot)
    head = bpy.context.active_object

    mat_name = f"SanityArrowMat_{direction}"
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(mat_name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = color_rgba
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = color_rgba
                bsdf.inputs["Emission Strength"].default_value = 0.7

    shaft.data.materials.append(mat)
    head.data.materials.append(mat)
    bpy.ops.object.select_all(action="DESELECT")
    shaft.select_set(True)
    head.select_set(True)
    bpy.context.view_layer.objects.active = shaft
    bpy.ops.object.join()
    arrow = bpy.context.active_object
    arrow.name = name
    return arrow


def aim_camera(cam_obj, pos, look_at, focal_mm=38.0):
    cam_obj.data.lens = focal_mm
    cam_obj.location = Vector(pos)
    direction = Vector(look_at) - Vector(pos)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()


def aim_topdown_camera(cam_obj, pos, focal_mm=30.0):
    cam_obj.data.lens = focal_mm
    cam_obj.location = Vector(pos)
    cam_obj.rotation_euler = (0.0, 0.0, math.radians(90.0))
    bpy.context.view_layer.update()


def main():
    args = parse_args()
    assets_dir = Path(args.assets_dir).resolve()
    base_scene = Path(args.base_scene).resolve()
    out_dir = Path(args.out_dir).resolve()
    solo_dir = out_dir / "individual"
    solo_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=str(base_scene))
    configure_cycles(args.device, args.samples, args.solo_size, args.solo_size, denoise=args.denoise)

    # Expand studio floor so wide 12-object side-by-side lineup stays fully on gray ground
    for o in bpy.data.objects:
        if o.type == "MESH" and ("ground" in o.name.lower() or "plane" in o.name.lower()):
            o.scale = (max(o.scale.x, 3.5), max(o.scale.y, 3.5), o.scale.z)

    cam_obj = bpy.data.objects.get("Camera") or bpy.context.scene.camera
    cam_obj.constraints.clear()
    bpy.context.scene.camera = cam_obj

    # 1. Load all 12 normalized assets once into memory
    objs: Dict[str, bpy.types.Object] = {}
    base_bboxes: Dict[str, Dict] = {}
    for aid in ASSET_IDS:
        obj = load_asset_object(assets_dir, aid)
        obj.location = (0.0, 0.0, 0.0)
        obj.rotation_euler = (0.0, 0.0, 0.0)
        obj.hide_render = True
        bpy.context.view_layer.update()
        objs[aid] = obj
        base_bboxes[aid] = get_bbox_dims(obj)

    # 2. Render 12 INDIVIDUAL solo images (3/4 view + RED +X front arrow + GREEN +Y left arrow)
    solo_arrow_x = make_arrow("SOLO_ARROW_X", "+X", 1.75, (1.0, 0.04, 0.04, 1.0))
    solo_arrow_y = make_arrow("SOLO_ARROW_Y", "+Y", 1.25, (0.05, 0.90, 0.15, 1.0))
    solo_arrow_x.location = (0.0, 0.0, 0.06)
    solo_arrow_y.location = (0.0, 0.0, 0.06)

    bpy.context.scene.render.resolution_x = args.solo_size
    bpy.context.scene.render.resolution_y = args.solo_size
    aim_camera(cam_obj, pos=(3.8, -2.9, 2.2), look_at=(0.0, 0.0, 0.72), focal_mm=45.0)

    solo_records = []
    for idx, aid in enumerate(ASSET_IDS):
        objs[aid].hide_render = False
        out_png = solo_dir / f"{idx:02d}_{aid}.png"
        bpy.context.scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        objs[aid].hide_render = True
        solo_records.append({
            "idx": idx,
            "asset_id": aid,
            "image_rel": f"individual/{out_png.name}",
            **base_bboxes[aid],
        })
        print(
            f"[SOLO {idx + 1:2d}/12] {aid:14s} | size_xyz={base_bboxes[aid]['size_xyz']} | z_min={base_bboxes[aid]['z_min']}",
            flush=True,
        )

    solo_arrow_x.hide_render = True
    solo_arrow_y.hide_render = True

    # 3. Render 1 WIDE IMAGE WITH ALL 12 MODELS STANDING SIDE-BY-SIDE IN ONE ROW (x = 0, z = 0)
    # Adaptive gap spacing so every object sits at exact same distance x=0 for direct size comparison!
    gap = 0.55
    widths_y = [max(0.45, base_bboxes[aid]["size_xyz"][1]) for aid in ASSET_IDS]
    total_w = sum(widths_y) + gap * (len(ASSET_IDS) - 1)
    cur_y = -0.5 * total_w

    row_arrows: List[bpy.types.Object] = []
    row_placements = []
    for aid, wy in zip(ASSET_IDS, widths_y):
        center_y = cur_y + 0.5 * wy
        cur_y += wy + gap
        obj = objs[aid]
        obj.location = (0.0, center_y, 0.0)
        obj.rotation_euler = (0.0, 0.0, 0.0)
        obj.hide_render = False
        bpy.context.view_layer.update()
        bb = get_bbox_dims(obj)
        row_placements.append({"asset_id": aid, "pos": [0.0, round(center_y, 3), 0.0], **bb})

        arr = make_arrow(f"ROW_ARROW_{aid}", "+X", 1.15, (1.0, 0.04, 0.04, 1.0))
        arr.location = (bb["x_max"] + 0.1, center_y, 0.08)
        row_arrows.append(arr)

    bpy.context.scene.render.resolution_x = 1920
    bpy.context.scene.render.resolution_y = 640
    # Slight elevated straight-front studio camera at +X looking straight toward -X
    aim_camera(cam_obj, pos=(17.5, 0.0, 2.3), look_at=(0.0, 0.0, 0.85), focal_mm=34.0)

    # 3a) Clean 12-model side-by-side image (no arrows)
    for a in row_arrows:
        a.hide_render = True
    bpy.context.scene.render.filepath = str(out_dir / "lineup_side_by_side.png")
    bpy.ops.render.render(write_still=True)

    # 3b) Same 12-model side-by-side image WITH RED +X front arrows
    for a in row_arrows:
        a.hide_render = False
    bpy.context.scene.render.filepath = str(out_dir / "lineup_side_by_side_arrows.png")
    bpy.ops.render.render(write_still=True)

    # Hide single-row arrows before optional 2-row + topdown view
    for a in row_arrows:
        a.hide_render = True

    # 4. Optional compact 2-row x 6 overview + top-down alignment view
    if not args.skip_2row:
        back_row = ["Sofa", "Refrigerator", "Horse", "Camel", "Sophia", "Snowman"]
        front_row = ["Chair", "Dog", "Duck", "Penguin", "Laptop", "Cat"]
        ys = [-5.5, -3.3, -1.1, 1.1, 3.3, 5.5]
        grid_arrows = []
        for aid, px, py in (
            [(a, -2.0, ys[i]) for i, a in enumerate(back_row)]
            + [(a, 1.8, ys[i]) for i, a in enumerate(front_row)]
        ):
            obj = objs[aid]
            obj.location = (px, py, 0.0)
            obj.rotation_euler = (0.0, 0.0, 0.0)
            bpy.context.view_layer.update()
            bb = get_bbox_dims(obj)
            arr = make_arrow(f"GRID_ARROW_{aid}", "+X", 1.0, (1.0, 0.04, 0.04, 1.0))
            arr.location = (bb["x_max"] + 0.08, py, 0.08)
            grid_arrows.append(arr)

        bpy.context.scene.render.resolution_x = 1280
        bpy.context.scene.render.resolution_y = 720
        aim_camera(cam_obj, pos=(16.8, 0.0, 4.6), look_at=(-0.1, 0.0, 0.85), focal_mm=30.0)
        bpy.context.scene.render.filepath = str(out_dir / "lineup_2row_arrows.png")
        bpy.ops.render.render(write_still=True)

        aim_topdown_camera(cam_obj, pos=(0.0, 0.0, 15.5), focal_mm=30.0)
        bpy.context.scene.render.filepath = str(out_dir / "lineup_topdown.png")
        bpy.ops.render.render(write_still=True)

    (out_dir / "lineup_stats.json").write_text(
        json.dumps({"individual": solo_records, "side_by_side": row_placements}, indent=2),
        encoding="utf-8",
    )
    print(f"[OK] Saved 12 individual renders + side-by-side lineup to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
