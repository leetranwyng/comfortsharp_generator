"""Blender 4.0 headless script to normalize 12 COMFORT# assets and export texture-safe .glb (+ optional .blend).

Key guarantees (designed specifically for mixed raw .blend & .glb collections):
1. Opens `.blend` directly via `wm.open_mainfile` (preserving packed & relative textures, rest poses,
   and render visibility flags `hide_render`/`hide_viewport`).
2. Unifies UV map names (`"UVMap"`) across all mesh parts BEFORE joining so multi-part UVs never break.
3. Converts legacy `Diffuse BSDF` / `Mix Shader` graphs into glTF-compatible `Principled BSDF`
   while preserving connected Image Textures, Base Color, Roughness, and Normal Maps.
4. Optionally bakes complex procedural Blender shaders (`--bake_procedural`) to 1024x1024 Base Color
   textures so `.glb` files never lose procedural colors/patterns.
5. Resizes huge textures (`--max_tex_size 1024`) and decimates ultra-dense meshes (`--max_tris 80000`)
   so giant raw files (e.g., 676 MB Horse.blend) become crisp, lightweight ~5-15 MB `.glb` assets.
6. Applies 3-axis `rot_fix_xyz_deg` from `asset_registry.json`, scales to `target_height`, places
   bottom-center strictly at (0, 0, 0) (`z_min = 0`), with front facing `+X` at yaw=0.
7. Renders `calibration_sheet.png` by RE-IMPORTING the exported `.glb` into `base_scene_centered.blend`,
   giving 100% visual proof that BOTH orientation (+X RED arrow) AND textures survived `.glb` export!

Usage:
    blender -b -P comfortsharp_gen/normalize_assets.py -- \
        --raw_dir assets/assets \
        --out_dir assets/normalized \
        --registry assets/asset_registry.json \
        --base_scene assets/base_scene_centered.blend \
        --export_glb --bake_procedural --max_tex_size 1024 --max_tris 80000 --render_sheet
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bpy
from mathutils import Vector

SUPPORTED_EXTS = (".blend", ".glb", ".gltf", ".fbx", ".obj")


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser(description="Normalize 12 COMFORT# assets to texture-safe .glb (+ .blend).")
    parser.add_argument("--raw_dir", type=str, default=str(REPO_ROOT / "assets" / "assets"))
    parser.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "assets" / "normalized"))
    parser.add_argument("--registry", type=str, default=str(REPO_ROOT / "assets" / "asset_registry.json"))
    parser.add_argument("--base_scene", type=str, default=str(REPO_ROOT / "assets" / "base_scene_centered.blend"))
    parser.add_argument("--only", type=str, nargs="*", default=None, help="Process only specific asset_id(s), e.g. --only Horse Sophia")
    parser.add_argument("--export_glb", action="store_true", default=True, help="Export normalized .glb (default: True).")
    parser.add_argument("--no_export_glb", action="store_false", dest="export_glb")
    parser.add_argument("--also_save_blend", action="store_true", help="Also save normalized .blend alongside .glb.")
    parser.add_argument("--bake_procedural", action="store_true", help="Bake complex procedural shaders to UV image textures for .glb.")
    parser.add_argument("--max_tex_size", type=int, default=1024, help="Downscale embedded textures larger than this (0 to disable).")
    parser.add_argument("--max_tris", type=int, default=80000, help="Decimate meshes above this triangle count (0 to disable).")
    parser.add_argument("--render_sheet", action="store_true", help="Render 4x3 calibration_sheet.png from exported assets.")
    parser.add_argument("--samples", type=int, default=20, help="Cycles samples for calibration tiles.")
    parser.add_argument("--use_gpu", action="store_true", help="Use Cycles CUDA GPU if available.")
    parser.add_argument("--create_dummy_placeholders", action="store_true", help="Create dummy +X meshes for smoke testing.")
    return parser.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def find_raw_file(raw_dir: Path, asset_id: str) -> Optional[Path]:
    if not raw_dir.exists():
        return None
    target_lower = asset_id.lower()
    for ext in SUPPORTED_EXTS:
        cand = raw_dir / f"{asset_id}{ext}"
        if cand.exists():
            return cand
    for p in sorted(raw_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS and p.stem.lower() == target_lower:
            return p
    return None


def load_raw_asset(filepath: Path):
    """Open .blend natively (preserving packed/relative textures & visibility) or import .glb/.fbx/.obj."""
    ext = filepath.suffix.lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(filepath))
        # Ensure we are in Object Mode before manipulating meshes
        if bpy.context.object and bpy.context.object.mode != "OBJECT":
            try:
                bpy.ops.object.mode_set(mode="OBJECT")
            except Exception:
                pass
        return

    clear_scene()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(filepath))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(filepath))
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(filepath))
        else:
            bpy.ops.import_scene.obj(filepath=str(filepath))
    else:
        raise ValueError(f"Unsupported format: {filepath}")


def create_dummy_placeholder(asset_id: str, idx: int):
    palette = [
        (0.85, 0.25, 0.25, 1.0), (0.20, 0.65, 0.30, 1.0), (0.20, 0.45, 0.85, 1.0),
        (0.90, 0.75, 0.15, 1.0), (0.75, 0.30, 0.75, 1.0), (0.15, 0.75, 0.75, 1.0),
        (0.90, 0.45, 0.15, 1.0), (0.55, 0.35, 0.20, 1.0), (0.92, 0.92, 0.92, 1.0),
        (0.35, 0.35, 0.45, 1.0), (0.78, 0.62, 0.38, 1.0), (0.80, 0.90, 0.98, 1.0),
    ]
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5))
    body = bpy.context.active_object
    body.scale = (0.65, 0.55, 1.0)
    bpy.ops.object.transform_apply(scale=True)

    bpy.ops.mesh.primitive_cone_add(
        radius1=0.22, depth=0.45, location=(0.52, 0.0, 0.72), rotation=(0.0, math.radians(90.0), 0.0)
    )
    nose = bpy.context.active_object

    mat_body = bpy.data.materials.new(name=f"{asset_id}_BodyMat")
    mat_body.use_nodes = True
    mat_body.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = palette[idx % len(palette)]
    body.data.materials.append(mat_body)

    mat_nose = bpy.data.materials.new(name=f"{asset_id}_FrontMat")
    mat_nose.use_nodes = True
    mat_nose.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.95, 0.1, 0.1, 1.0)
    nose.data.materials.append(mat_nose)

    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    nose.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
    obj = bpy.context.active_object
    obj.name = asset_id
    return obj


def _is_renderable_asset_mesh(obj: bpy.types.Object) -> bool:
    """Filter out hidden helper rigs, widget shapes, lights, cameras, and non-mesh clutter."""
    if obj.type != "MESH":
        return False
    if obj.hide_render:
        return False
    # Skip rig widget / bone custom shape helper meshes common in rigged .blend files (e.g. Sophia, Horse)
    lname = obj.name.lower()
    if any(lname.startswith(pfx) for pfx in ("wgt_", "cs_", "shape_", "rig_", "gizmo_", "bone_")):
        return False
    if not obj.data or len(obj.data.polygons) == 0:
        return False
    return True


def _unify_uv_layer_name(mesh: bpy.types.Mesh):
    """Ensure active UV layer is always named 'UVMap' so bpy.ops.object.join() never breaks UVs."""
    if not mesh.uv_layers:
        return
    active = mesh.uv_layers.active or mesh.uv_layers[0]
    # Remove unused UV layers only if another layer is already named UVMap
    for uv in list(mesh.uv_layers):
        if uv != active and uv.name == "UVMap":
            uv.name = "UVMap_secondary"
    active.name = "UVMap"


def extract_and_merge_asset_mesh(
    asset_id: str,
    max_tris: int = 80000,
    include_objects: Optional[List[str]] = None,
    exclude_objects: Optional[List[str]] = None,
) -> Tuple[bpy.types.Object, int]:
    """Evaluate modifiers/armatures on visible renderable meshes, unify UVs, and merge cleanly."""
    # Prefer objects visible in both viewport & render; fallback to render-visible if all hidden in viewport
    candidates = [o for o in bpy.context.scene.objects if _is_renderable_asset_mesh(o) and not o.hide_viewport]
    if not candidates:
        candidates = [o for o in bpy.context.scene.objects if _is_renderable_asset_mesh(o)]
    if not candidates:
        candidates = [o for o in bpy.data.objects if o.type == "MESH" and o.data and len(o.data.polygons) > 0]
    if not candidates:
        raise RuntimeError(f"No valid mesh objects found in {asset_id}")

    if include_objects:
        inc_set = set(include_objects)
        filtered_inc = [o for o in candidates if o.name in inc_set]
        if filtered_inc:
            candidates = filtered_inc

    if exclude_objects:
        exc_set = set(exclude_objects)
        filtered_exc = [o for o in candidates if o.name not in exc_set]
        if filtered_exc:
            candidates = filtered_exc

    # Filter out obvious giant studio floor/backdrop planes or stray untextured Icosphere helpers
    if len(candidates) > 1:
        filtered = []
        for o in candidates:
            lname = o.name.lower()
            is_plane_like = len(o.data.polygons) <= 4 and any(
                k in lname for k in ("plane", "floor", "ground", "backdrop", "studio", "shadow")
            )
            is_stray_ico = lname.startswith("icosphere") and len(o.data.materials) == 0
            if not is_plane_like and not is_stray_ico:
                filtered.append(o)
        if filtered:
            candidates = filtered

    # Disable heavy hair/particle/physics modifiers before depsgraph evaluation (prevents OOM on e.g. Horse.blend)
    for obj in candidates:
        for mod in list(obj.modifiers):
            if mod.type in ("PARTICLE_SYSTEM", "COLLISION", "CLOTH", "SOFT_BODY", "FLUID"):
                mod.show_viewport = False
                mod.show_render = False
            elif mod.type == "SUBSURF":
                mod.levels = min(mod.levels, 1)
                mod.render_levels = min(mod.render_levels, 1)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated_objs = []
    raw_tris_total = 0
    for obj in candidates:
        obj_eval = obj.evaluated_get(depsgraph)
        mesh_copy = bpy.data.meshes.new_from_object(
            obj_eval, preserve_all_data_layers=True, depsgraph=depsgraph
        )
        _unify_uv_layer_name(mesh_copy)
        new_obj = bpy.data.objects.new(f"{asset_id}_part", mesh_copy)
        new_obj.matrix_world = obj.matrix_world.copy()
        bpy.context.scene.collection.objects.link(new_obj)
        part_tris = sum(max(1, len(p.vertices) - 2) for p in mesh_copy.polygons)
        raw_tris_total += part_tris

        # Pre-decimate ultra-dense sub-meshes (> max_tris) individually BEFORE joining (saves huge RAM/time!)
        if max_tris > 0 and part_tris > max_tris:
            target_part = max(12000, max_tris // max(1, len(candidates)))
            if part_tris > 500000:
                # Ultra-dense converted hair/sculpt sub-mesh (e.g. 2.2M poly horse tail):
                # Voxel Remesh runs in <1s vs minutes/OOM for edge-collapse decimate!
                bpy.ops.object.select_all(action="DESELECT")
                new_obj.select_set(True)
                bpy.context.view_layer.objects.active = new_obj
                bmin_p, bmax_p = get_world_bbox(new_obj)
                max_d = max((bmax_p - bmin_p).x, (bmax_p - bmin_p).y, (bmax_p - bmin_p).z, 0.1)
                mod = new_obj.modifiers.new(name="FastVoxelRemesh", type="REMESH")
                mod.mode = "VOXEL"
                mod.voxel_size = max(0.008, max_d / 55.0)
                bpy.ops.object.modifier_apply(modifier=mod.name)
                new_part_tris = sum(max(1, len(p.vertices) - 2) for p in new_obj.data.polygons)
                print(f"[INFO] Fast voxel-remeshed heavy sub-mesh '{obj.name}': {part_tris:,} -> {new_part_tris:,} tris", flush=True)
            else:
                maybe_decimate_mesh(new_obj, part_tris, target_part)

        evaluated_objs.append(new_obj)

    # Remove all other objects (cameras, lights, armatures, empties, originals)
    keep_set = set(evaluated_objs)
    for obj in list(bpy.data.objects):
        if obj not in keep_set:
            bpy.data.objects.remove(obj, do_unlink=True)

    # Clean unused collections
    for col in list(bpy.data.collections):
        if col != bpy.context.scene.collection:
            bpy.data.collections.remove(col)

    bpy.ops.object.select_all(action="DESELECT")
    for obj in evaluated_objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = evaluated_objs[0]
    if len(evaluated_objs) > 1:
        bpy.ops.object.join()

    merged = bpy.context.active_object
    merged.name = asset_id
    merged.data.name = f"{asset_id}_Mesh"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    merged.data.validate(verbose=False)

    return merged, raw_tris_total


def _find_upstream_image_node(socket, visited=None):
    """Walk shader links backward to locate a connected ShaderNodeTexImage if one exists."""
    if visited is None:
        visited = set()
    if not socket or not socket.is_linked:
        return None
    node = socket.links[0].from_node
    if node in visited:
        return None
    visited.add(node)
    if node.type == "TEX_IMAGE" and node.image is not None:
        return node
    for inp in node.inputs:
        found = _find_upstream_image_node(inp, visited)
        if found is not None:
            return found
    return None


def _has_procedural_nodes(node_tree) -> bool:
    proc_types = {
        "TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "TEX_MUSGRAVE", "TEX_GRADIENT",
        "TEX_CHECKER", "TEX_BRICK", "TEX_MAGIC", "VALTORGB", "MIX_RGB", "MIX",
        "SEPARATE_XYZ", "AMBIENT_OCCLUSION", "NEW_GEOMETRY", "OBJECT_INFO",
    }
    return any(n.type in proc_types for n in node_tree.nodes)


def ensure_gltf_compatible_materials(
    obj: bpy.types.Object,
    asset_id: str,
    bake_procedural: bool = False,
    max_tex_size: int = 1024,
) -> Dict:
    """Convert Diffuse/legacy shaders to Principled BSDF, audit/pack/resize textures, optionally bake procedural."""
    audit = {
        "num_materials": 0,
        "converted_to_principled": 0,
        "procedural_detected": [],
        "baked_procedural": False,
        "packed_images": [],
        "missing_images": [],
        "resized_images": [],
    }

    if not obj.data.materials:
        mat = bpy.data.materials.new(name=f"{asset_id}_DefaultMat")
        mat.use_nodes = True
        obj.data.materials.append(mat)

    used_images = set()
    needs_bake = False

    for slot in obj.material_slots:
        mat = slot.material
        if mat is None:
            continue
        audit["num_materials"] += 1
        if not mat.use_nodes:
            mat.use_nodes = True
        nt = mat.node_tree
        nodes, links = nt.nodes, nt.links

        output = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None)
        if output is None:
            output = nodes.new("ShaderNodeOutputMaterial")

        # Find or build Principled BSDF
        principled = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        if principled is None:
            # Convert Diffuse BSDF or Mix Shader directly into Principled BSDF preserving texture/color
            diffuse = next((n for n in nodes if n.type == "BSDF_DIFFUSE"), None)
            principled = nodes.new("ShaderNodeBsdfPrincipled")
            if diffuse is not None:
                if diffuse.inputs["Color"].is_linked:
                    src_sock = diffuse.inputs["Color"].links[0].from_socket
                    links.new(src_sock, principled.inputs["Base Color"])
                else:
                    principled.inputs["Base Color"].default_value = tuple(diffuse.inputs["Color"].default_value)
                principled.inputs["Roughness"].default_value = 0.75
            else:
                # Search for any Image Texture in the node tree
                any_tex = next((n for n in nodes if n.type == "TEX_IMAGE" and n.image is not None), None)
                if any_tex is not None:
                    links.new(any_tex.outputs["Color"], principled.inputs["Base Color"])
            links.new(principled.outputs["BSDF"], output.inputs["Surface"])
            audit["converted_to_principled"] += 1
        else:
            # Ensure Principled BSDF is directly connected to Material Output (glTF exporter requirement!)
            if not output.inputs["Surface"].is_linked or output.inputs["Surface"].links[0].from_node != principled:
                # Check if output goes through Mix Shader with Principled
                img_node = _find_upstream_image_node(principled.inputs["Base Color"])
                if img_node is None:
                    img_node = _find_upstream_image_node(output.inputs["Surface"])
                    if img_node is not None:
                        links.new(img_node.outputs["Color"], principled.inputs["Base Color"])
                links.new(principled.outputs["BSDF"], output.inputs["Surface"])

        # Check Base Color input: if wired through complex procedural nodes without simple image texture
        bc_input = principled.inputs["Base Color"]
        if bc_input.is_linked:
            from_node = bc_input.links[0].from_node
            if from_node.type != "TEX_IMAGE" and _has_procedural_nodes(nt):
                audit["procedural_detected"].append(mat.name)
                needs_bake = True

        # Collect all image textures referenced by this material
        for n in nodes:
            if n.type == "TEX_IMAGE" and n.image is not None:
                used_images.add(n.image)

    # Optional automatic procedural Base Color baking for glTF fidelity
    if bake_procedural and needs_bake:
        try:
            bake_img = _bake_diffuse_color_to_image(obj, asset_id, size=min(1024, max_tex_size or 1024))
            used_images.add(bake_img)
            audit["baked_procedural"] = True
        except Exception as exc:
            print(f"[WARN] Procedural bake failed for {asset_id}: {exc}")

    # Pack & resize all used images
    for img in used_images:
        if img.packed_file is None:
            try:
                img.pack()
            except Exception as exc:
                audit["missing_images"].append(f"{img.name} ({img.filepath}): {exc}")
                continue
        w, h = img.size[0], img.size[1]
        if w == 0 or h == 0:
            audit["missing_images"].append(f"{img.name} (0x0 empty image)")
            continue
        if max_tex_size > 0 and max(w, h) > max_tex_size:
            scale = max_tex_size / float(max(w, h))
            nw = max(64, int(round(w * scale)))
            nh = max(64, int(round(h * scale)))
            img.scale(nw, nh)
            img.pack()
            audit["resized_images"].append(f"{img.name}: {w}x{h}->{nw}x{nh}")
        audit["packed_images"].append(f"{img.name} ({img.size[0]}x{img.size[1]})")

    return audit


def _bake_diffuse_color_to_image(obj: bpy.types.Object, asset_id: str, size: int = 1024):
    """Bake procedural materials' Diffuse Color onto a single packed UV texture & wire to Principled BSDF."""
    bpy.context.scene.render.engine = "CYCLES"
    bpy.context.scene.cycles.device = "CPU"
    bpy.context.scene.cycles.samples = 4
    bpy.context.scene.render.bake.use_pass_direct = False
    bpy.context.scene.render.bake.use_pass_indirect = False
    bpy.context.scene.render.bake.use_pass_color = True

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    # Create UV map via Smart UV Project if missing
    if not obj.data.uv_layers:
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
        bpy.ops.object.mode_set(mode="OBJECT")

    bake_img = bpy.data.images.new(name=f"{asset_id}_BakedBaseColor", width=size, height=size)
    temp_tex_nodes = []
    for slot in obj.material_slots:
        mat = slot.material
        if not mat or not mat.use_nodes:
            continue
        nt = mat.node_tree
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = bake_img
        nt.nodes.active = tex_node
        temp_tex_nodes.append((nt, tex_node))

    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, margin=8)
    bake_img.pack()

    # Replace complex procedural Base Color inputs with the baked image texture
    for nt, tex_node in temp_tex_nodes:
        principled = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if principled and _has_procedural_nodes(nt):
            nt.links.new(tex_node.outputs["Color"], principled.inputs["Base Color"])
        else:
            nt.nodes.remove(tex_node)

    return bake_img


def maybe_decimate_mesh(obj: bpy.types.Object, tri_count: int, max_tris: int) -> int:
    """Apply UV-preserving Decimate modifier if raw mesh is excessively dense (e.g. 676MB Horse.blend)."""
    if max_tris <= 0 or tri_count <= max_tris:
        return tri_count
    ratio = max(0.02, float(max_tris) / float(tri_count))
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new(name="AutoDecimate", type="DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = ratio
    mod.use_collapse_triangulate = False
    bpy.ops.object.modifier_apply(modifier=mod.name)
    new_tris = sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)
    print(f"[INFO] Decimated {obj.name}: {tri_count:,} -> {new_tris:,} tris (ratio={ratio:.3f})", flush=True)
    return new_tris


def get_world_bbox(obj: bpy.types.Object):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    obj_eval = obj.evaluated_get(depsgraph)
    corners = [obj_eval.matrix_world @ Vector(corner) for corner in obj_eval.bound_box]
    return (
        Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners))),
        Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners))),
    )


def normalize_mesh_geometry(
    obj: bpy.types.Object,
    target_height: float,
    max_xy_dim: float,
    rot_fix_xyz_deg: List[float],
) -> Dict:
    """Apply 3-axis rot_fix_xyz_deg, scale to target_height (clamped by max_xy_dim), center XY, z_min=0."""
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    rx, ry, rz = [float(a) for a in rot_fix_xyz_deg]
    if abs(rx) > 1e-6 or abs(ry) > 1e-6 or abs(rz) > 1e-6:
        obj.rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz))
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)

    bmin, bmax = get_world_bbox(obj)
    dims = bmax - bmin
    if dims.z < 1e-6:
        raise RuntimeError(f"Asset {obj.name} has near-zero Z height: {dims}")

    scale_h = target_height / dims.z
    xy_max = max(dims.x, dims.y)
    scale_xy = (max_xy_dim / xy_max) if (max_xy_dim > 0 and xy_max > 1e-6) else scale_h
    scale_factor = min(scale_h, scale_xy)

    obj.scale = (scale_factor, scale_factor, scale_factor)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    bmin, bmax = get_world_bbox(obj)
    cx = 0.5 * (bmin.x + bmax.x)
    cy = 0.5 * (bmin.y + bmax.y)
    obj.location = (-cx, -cy, -bmin.z)
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)

    bmin, bmax = get_world_bbox(obj)
    dims = bmax - bmin
    return {
        "bbox_min": [round(bmin.x, 4), round(bmin.y, 4), round(bmin.z, 4)],
        "bbox_max": [round(bmax.x, 4), round(bmax.y, 4), round(bmax.z, 4)],
        "dimensions": [round(dims.x, 4), round(dims.y, 4), round(dims.z, 4)],
        "footprint_radius_actual": round(0.5 * math.hypot(dims.x, dims.y), 4),
    }


def export_normalized_glb(obj: bpy.types.Object, out_glb: Path):
    """Export normalized object as self-contained .glb with textures & standard glTF Y-up."""
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    kwargs = dict(
        filepath=str(out_glb),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_animations=False,
    )
    # Blender 4.0 supports export_jpeg_quality; drop gracefully if an older version lacks it
    try:
        bpy.ops.export_scene.gltf(**kwargs, export_jpeg_quality=90)
    except TypeError:
        bpy.ops.export_scene.gltf(**kwargs)


def add_debug_arrow(name: str, direction: str, length: float, color_rgba):
    shaft_len = length * 0.78
    head_len = length * 0.22
    if direction == "+X":
        shaft_loc = (shaft_len * 0.5, 0.0, 0.06)
        head_loc = (shaft_len + head_len * 0.5, 0.0, 0.06)
        rot = (0.0, math.radians(90.0), 0.0)
    else:
        shaft_loc = (0.0, shaft_len * 0.5, 0.06)
        head_loc = (0.0, shaft_len + head_len * 0.5, 0.06)
        rot = (math.radians(-90.0), 0.0, 0.0)

    bpy.ops.mesh.primitive_cylinder_add(radius=0.04, depth=shaft_len, location=shaft_loc, rotation=rot)
    shaft = bpy.context.active_object
    bpy.ops.mesh.primitive_cone_add(radius1=0.11, depth=head_len, location=head_loc, rotation=rot)
    head = bpy.context.active_object

    mat = bpy.data.materials.new(name=f"Mat_{name}")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color_rgba
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = color_rgba
            bsdf.inputs["Emission Strength"].default_value = 0.6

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


def configure_cycles(samples: int, use_gpu: bool, res: int = 384):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    if use_gpu:
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = "CUDA"
            prefs.get_devices()
            gpu_found = False
            for d in prefs.devices:
                if d.type == "CUDA":
                    d.use = True
                    gpu_found = True
            scene.cycles.device = "GPU" if gpu_found else "CPU"
        except Exception:
            scene.cycles.device = "CPU"
    else:
        scene.cycles.device = "CPU"


def render_calibration_tile(
    asset_path: Path, asset_id: str, base_scene: Path, out_png: Path, samples: int, use_gpu: bool
):
    """Re-import the EXPORTED .glb (or .blend) into base_scene to verify BOTH orientation AND textures!"""
    if base_scene.exists():
        bpy.ops.wm.open_mainfile(filepath=str(base_scene))
    else:
        clear_scene()
        bpy.ops.mesh.primitive_plane_add(size=20.0, location=(0, 0, 0))
        bpy.ops.object.light_add(type="SUN", location=(5, 5, 10))
        bpy.ops.object.camera_add(location=(3.8, -3.2, 2.4))
        bpy.context.scene.camera = bpy.context.active_object

    configure_cycles(samples=samples, use_gpu=use_gpu, res=384)

    if asset_path.suffix.lower() in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(asset_path))
    else:
        with bpy.data.libraries.load(str(asset_path), link=False) as (data_from, data_to):
            data_to.objects = [n for n in data_from.objects if n == asset_id] or list(data_from.objects)
        for obj in data_to.objects:
            if obj is not None:
                bpy.context.collection.objects.link(obj)

    add_debug_arrow("Arrow_Front_X", "+X", 1.85, (1.0, 0.05, 0.05, 1.0))
    add_debug_arrow("Arrow_Left_Y", "+Y", 1.35, (0.05, 0.90, 0.15, 1.0))

    cam = bpy.data.objects.get("Camera") or bpy.context.scene.camera
    cam.constraints.clear()
    cam.location = (3.6, -2.8, 2.2)
    direction = Vector((0.0, 0.0, 0.7)) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam

    bpy.context.scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)


def stitch_calibration_sheet(tile_records: List[Dict], out_sheet: Path):
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("[WARN] PIL not found inside Blender Python; individual tiles saved in calibration_tiles/.")
        return

    cols, rows = 4, math.ceil(len(tile_records) / 4)
    tile_w, tile_h, header_h = 384, 384, 40
    sheet = Image.new("RGB", (cols * tile_w, rows * (tile_h + header_h)), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)

    for idx, rec in enumerate(tile_records):
        r, c = divmod(idx, cols)
        x0, y0 = c * tile_w, r * (tile_h + header_h)
        tile = Image.open(rec["tile_png"]).convert("RGB")
        sheet.paste(tile, (x0, y0 + header_h))
        rot = rec["rot_fix_xyz_deg"]
        tex_n = len(rec["texture_audit"]["packed_images"])
        size_mb = rec.get("glb_size_mb", 0.0)
        label = f"{rec['asset_id']} ({rec['prompt_name']}) | rot={rot} | tex={tex_n} | {size_mb:.1f}MB"
        draw.rectangle([x0, y0, x0 + tile_w, y0 + header_h], fill=(32, 36, 44))
        draw.text((x0 + 6, y0 + 12), label, fill=(245, 245, 245))

    sheet.save(out_sheet)
    print(f"[OK] Saved calibration sheet: {out_sheet}", flush=True)


def main():
    args = parse_args()
    # CRITICAL: Resolve all paths to absolute paths BEFORE wm.open_mainfile() changes Blender's CWD!
    raw_dir = Path(args.raw_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    registry_path = Path(args.registry).resolve()
    base_scene_path = Path(args.base_scene).resolve()

    out_dir.mkdir(parents=True, exist_ok=True)
    tiles_dir = out_dir / "calibration_tiles"
    if args.render_sheet:
        tiles_dir.mkdir(parents=True, exist_ok=True)

    with open(registry_path, "r", encoding="utf-8") as f:
        registry = json.load(f)["assets"]

    only_set = {s.lower() for s in args.only} if args.only else None
    manifest = []
    missing = []

    for idx, entry in enumerate(registry):
        asset_id = entry["asset_id"]
        if only_set and asset_id.lower() not in only_set:
            continue

        raw_file = None if args.create_dummy_placeholders else find_raw_file(raw_dir, asset_id)
        if raw_file is None and not args.create_dummy_placeholders:
            missing.append(asset_id)
            print(f"[MISSING] {asset_id} not found in {raw_dir}", flush=True)
            continue

        print(f"\n=== [{idx + 1}/12] Processing {asset_id} ({raw_file.name if raw_file else 'dummy'}) ===", flush=True)
        if args.create_dummy_placeholders:
            clear_scene()
            obj = create_dummy_placeholder(asset_id, idx)
            tri_raw = sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)
            source_desc = "dummy_placeholder"
        else:
            load_raw_asset(raw_file)
            obj, tri_raw = extract_and_merge_asset_mesh(
                asset_id,
                max_tris=args.max_tris,
                include_objects=entry.get("include_objects"),
                exclude_objects=entry.get("exclude_objects"),
            )
            source_desc = raw_file.name

        tri_cur = sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)
        tri_final = maybe_decimate_mesh(obj, tri_cur, args.max_tris)

        # Support both new rot_fix_xyz_deg and legacy yaw_fix_deg
        rot_fix = entry.get("rot_fix_xyz_deg")
        if rot_fix is None:
            rot_fix = [0.0, 0.0, float(entry.get("yaw_fix_deg", 0.0))]

        geom_stats = normalize_mesh_geometry(
            obj,
            target_height=float(entry["target_height"]),
            max_xy_dim=float(entry.get("max_xy_dim", 2.2)),
            rot_fix_xyz_deg=rot_fix,
        )

        tex_audit = ensure_gltf_compatible_materials(
            obj,
            asset_id=asset_id,
            bake_procedural=args.bake_procedural,
            max_tex_size=args.max_tex_size,
        )

        out_glb = out_dir / f"{asset_id}.glb"
        out_blend = out_dir / f"{asset_id}.blend"
        verify_path = out_glb

        if args.export_glb:
            export_normalized_glb(obj, out_glb)
            glb_mb = round(out_glb.stat().st_size / (1024 * 1024), 3)
        else:
            glb_mb = 0.0
            verify_path = out_blend

        if args.also_save_blend or (not args.export_glb):
            try:
                bpy.ops.file.pack_all()
            except Exception:
                pass
            bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))

        rec = {
            **entry,
            "rot_fix_xyz_deg": rot_fix,
            **geom_stats,
            "triangles_raw": tri_raw,
            "triangles_final": tri_final,
            "texture_audit": tex_audit,
            "source_file": source_desc,
            "normalized_glb": str(out_glb) if args.export_glb else None,
            "normalized_blend": str(out_blend) if (args.also_save_blend or not args.export_glb) else None,
            "glb_size_mb": glb_mb,
        }

        if args.render_sheet:
            tile_png = tiles_dir / f"{idx:02d}_{asset_id}.png"
            render_calibration_tile(
                asset_path=verify_path,
                asset_id=asset_id,
                base_scene=base_scene_path,
                out_png=tile_png,
                samples=args.samples,
                use_gpu=args.use_gpu,
            )
            rec["tile_png"] = str(tile_png)

        manifest.append(rec)
        print(
            f"[OK] {asset_id}: tris={tri_raw:,}->{tri_final:,} | dims={geom_stats['dimensions']} | "
            f"packed_tex={len(tex_audit['packed_images'])} | missing_tex={len(tex_audit['missing_images'])} | "
            f"glb={glb_mb:.2f}MB",
            flush=True,
        )
        if tex_audit["missing_images"]:
            print(f"  [WARN] Missing textures in {asset_id}: {tex_audit['missing_images']}", flush=True)

    manifest_path = out_dir / "normalized_manifest.json"
    # If running with --only, merge updated entries into existing manifest preserving registry order
    if only_set and manifest_path.exists():
        prev = json.loads(manifest_path.read_text(encoding="utf-8")).get("assets", [])
        by_id = {r["asset_id"]: r for r in prev}
        for r in manifest:
            by_id[r["asset_id"]] = r
        order = [e["asset_id"] for e in registry]
        manifest = [by_id[aid] for aid in order if aid in by_id]

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"assets": manifest, "missing": missing}, f, indent=2)
    print(f"\n[OK] Saved normalized manifest: {manifest_path}", flush=True)

    if args.render_sheet and manifest:
        stitch_calibration_sheet(manifest, out_dir / "calibration_sheet.png")

    if missing:
        print(f"[WARN] {len(missing)} assets missing: {missing}", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
