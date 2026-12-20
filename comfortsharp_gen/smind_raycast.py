"""Mesh-derived Oracle 3D Token-Point Raycaster for COMFORT# -> S-Mind.

Generates S-Mind `points_*.npz` (`set_ids`, `grid`, `points`) directly from:
  - The 12 normalized `.glb` assets (`assets/normalized/*.glb`)
  - Exact pinhole intrinsics `K` and OpenCV extrinsics `T_cv_c2w` stored in
    COMFORT# `metadata/*.jsonl` (`camera_exact`)
  - Idealized analytic ground floor plane `z = 0.0`

Zero external C++ dependencies (pure-Python binary glTF 2.0 `.glb` loader +
Morton-sorted chunked AABB + vectorized Moller-Trumbore raycaster in PyTorch
CUDA/CPU or NumPy). Coordinate conventions match `smind/data/geometry/scannet_map.py`
(`gravity_frame`, `token_points`, `TOKEN=32`, `MAX_VIEWS=8`, `MAX_CELLS=300`).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None
    HAS_TORCH = False

from comfortsharp_gen.geometry import default_pinhole_K, look_at_c2w_opencv

# S-Mind constants (must match smind/data/geometry/scannet_map.py)
SMIND_MAX_VIEWS = 8
SMIND_TOKEN = 32
SMIND_MAX_CELLS = 300

# glTF 2.0 binary constants
_GLTF_MAGIC = b"glTF"
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942
_COMP_DTYPES = {
    5120: "<i1",
    5121: "<u1",
    5122: "<i2",
    5123: "<u2",
    5125: "<u4",
    5126: "<f4",
}
_TYPE_COUNTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

# Blender glTF export maps (x, y, z)_bl -> (x, z, -y)_gltf.
# Inverse glTF Y-up -> Blender Z-up: (x_bl, y_bl, z_bl) = (x_g, -z_g, y_g).
_GLTF_TO_BLENDER = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def _quat_xyzw_to_mat4(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w), 0.0],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w), 0.0],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _node_local_matrix(node: Dict) -> np.ndarray:
    if "matrix" in node:
        # glTF matrices are column-major
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    mat = np.eye(4, dtype=np.float64)
    if "translation" in node:
        t = np.eye(4, dtype=np.float64)
        t[:3, 3] = node["translation"]
        mat = mat @ t
    if "rotation" in node:
        mat = mat @ _quat_xyzw_to_mat4(node["rotation"])
    if "scale" in node:
        s = np.eye(4, dtype=np.float64)
        s[0, 0], s[1, 1], s[2, 2] = node["scale"]
        mat = mat @ s
    return mat


def _read_accessor(gltf: Dict, bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    dtype = np.dtype(_COMP_DTYPES[acc["componentType"]])
    cnt = _TYPE_COUNTS[acc["type"]]
    n = int(acc["count"])
    if "bufferView" not in acc:
        arr = np.zeros((n, cnt), dtype=dtype)
        return arr if cnt > 1 else arr.reshape(n)
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    elem_bytes = dtype.itemsize * cnt
    stride = int(bv.get("byteStride", elem_bytes))
    if stride == elem_bytes:
        arr = np.frombuffer(bin_data, dtype=dtype, count=n * cnt, offset=offset)
        arr = arr.reshape(n, cnt) if cnt > 1 else arr
    else:
        raw = np.frombuffer(bin_data, dtype=np.uint8, count=n * stride, offset=offset).reshape(n, stride)
        arr = np.frombuffer(np.ascontiguousarray(raw[:, :elem_bytes]).tobytes(), dtype=dtype)
        arr = arr.reshape(n, cnt) if cnt > 1 else arr.reshape(n)
    return arr.copy()


def _indices_to_triangles(indices: np.ndarray, mode: int) -> np.ndarray:
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    if mode == 4:  # TRIANGLES
        m = (len(idx) // 3) * 3
        return idx[:m].reshape(-1, 3)
    if mode == 5:  # TRIANGLE_STRIP
        if len(idx) < 3:
            return np.zeros((0, 3), dtype=np.int64)
        tris = []
        for i in range(len(idx) - 2):
            if i % 2 == 0:
                tris.append((idx[i], idx[i + 1], idx[i + 2]))
            else:
                tris.append((idx[i], idx[i + 2], idx[i + 1]))
        return np.asarray(tris, dtype=np.int64)
    if mode == 6:  # TRIANGLE_FAN
        if len(idx) < 3:
            return np.zeros((0, 3), dtype=np.int64)
        tris = [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]
        return np.asarray(tris, dtype=np.int64)
    return np.zeros((0, 3), dtype=np.int64)


def load_glb_mesh_blender_zup(path: Path | str) -> Tuple[np.ndarray, np.ndarray]:
    """Load a binary `.glb` file into Blender Z-up `(vertices [V,3] float32, faces [F,3] int32)`."""
    raw = Path(path).read_bytes()
    if len(raw) < 12:
        raise ValueError(f"Invalid GLB (too short): {path}")
    magic, _version, total_len = struct.unpack_from("<4sII", raw, 0)
    if magic != _GLTF_MAGIC:
        raise ValueError(f"Invalid GLB magic {magic!r} in {path}")
    pos = 12
    gltf = None
    bin_data = b""
    while pos < total_len:
        chunk_len, chunk_type = struct.unpack_from("<II", raw, pos)
        chunk = raw[pos + 8 : pos + 8 + chunk_len]
        if chunk_type == _CHUNK_JSON:
            gltf = json.loads(chunk.decode("utf-8"))
        elif chunk_type == _CHUNK_BIN:
            bin_data = chunk
        pos += 8 + chunk_len
    if gltf is None:
        raise ValueError(f"Missing JSON chunk in GLB: {path}")

    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes", [])
    if scenes:
        roots = scenes[gltf.get("scene", 0)].get("nodes", [])
    else:
        children = {c for n in nodes for c in n.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in children]

    all_verts: List[np.ndarray] = []
    all_faces: List[np.ndarray] = []
    v_offset = 0

    def visit(node_idx: int, parent_mat: np.ndarray) -> None:
        nonlocal v_offset
        node = nodes[node_idx]
        mat = parent_mat @ _node_local_matrix(node)
        if "mesh" in node:
            mesh = gltf["meshes"][node["mesh"]]
            bl_mat = _GLTF_TO_BLENDER @ mat
            for prim in mesh.get("primitives", []):
                mode = int(prim.get("mode", 4))
                if mode not in (4, 5, 6):
                    continue
                attrs = prim.get("attributes", {})
                if "POSITION" not in attrs:
                    continue
                pos_arr = _read_accessor(gltf, bin_data, attrs["POSITION"]).astype(np.float64)
                if "indices" in prim:
                    raw_idx = _read_accessor(gltf, bin_data, prim["indices"])
                else:
                    raw_idx = np.arange(len(pos_arr), dtype=np.int64)
                tris = _indices_to_triangles(raw_idx, mode)
                if len(tris) == 0:
                    continue
                hom = np.concatenate([pos_arr, np.ones((len(pos_arr), 1), dtype=np.float64)], axis=1)
                v_bl = (hom @ bl_mat.T)[:, :3]
                all_verts.append(v_bl.astype(np.float32))
                all_faces.append((tris + v_offset).astype(np.int32))
                v_offset += len(v_bl)
        for child_idx in node.get("children", []):
            visit(child_idx, mat)

    eye = np.eye(4, dtype=np.float64)
    for root_idx in roots:
        visit(root_idx, eye)

    if not all_verts:
        raise ValueError(f"No triangle primitives found in {path}")
    return np.vstack(all_verts), np.vstack(all_faces)


def _morton3d(coords_01: np.ndarray) -> np.ndarray:
    """30-bit 3D Morton code for spatially coherent triangle chunking."""
    q = np.clip((coords_01 * 1023.0).astype(np.uint32), 0, 1023)

    def _split_by_3(a: np.ndarray) -> np.ndarray:
        x = a & np.uint32(0x3FF)
        x = (x | (x << np.uint32(16))) & np.uint32(0x30000FF)
        x = (x | (x << np.uint32(8))) & np.uint32(0x300F00F)
        x = (x | (x << np.uint32(4))) & np.uint32(0x30C30C3)
        x = (x | (x << np.uint32(2))) & np.uint32(0x9249249)
        return x

    return _split_by_3(q[:, 0]) | (_split_by_3(q[:, 1]) << np.uint32(1)) | (_split_by_3(q[:, 2]) << np.uint32(2))


def _ray_aabb_mask_np(
    ray_o: np.ndarray,
    ray_d: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    t_max: np.ndarray,
) -> np.ndarray:
    """Vectorized slab intersection test.

    Args:
        ray_o: [R, 3]
        ray_d: [R, 3]
        bmin: [C, 3]
        bmax: [C, 3]
        t_max: [R]
    Returns:
        bool mask [R, C]
    """
    inv_d = np.where(np.abs(ray_d) > 1e-9, 1.0 / np.where(np.abs(ray_d) > 1e-9, ray_d, 1.0), np.copysign(1e9, ray_d))
    t0 = (bmin[None, :, :] - ray_o[:, None, :]) * inv_d[:, None, :]
    t1 = (bmax[None, :, :] - ray_o[:, None, :]) * inv_d[:, None, :]
    tmin = np.minimum(t0, t1).max(axis=-1)
    tmax = np.maximum(t0, t1).min(axis=-1)
    return (tmax >= np.maximum(tmin, 1e-4)) & (tmin <= t_max[:, None])


@dataclass
class RaycastMesh:
    """Spatially Morton-sorted canonical triangle mesh ready for fast ray-mesh queries."""

    asset_id: str
    v0: np.ndarray          # [F, 3] float32
    e1: np.ndarray          # [F, 3] float32
    e2: np.ndarray          # [F, 3] float32
    aabb_min: np.ndarray    # [3] float32
    aabb_max: np.ndarray    # [3] float32
    chunk_size: int
    chunk_min: np.ndarray   # [C, 3] float32
    chunk_max: np.ndarray   # [C, 3] float32
    chunk_starts: np.ndarray  # [C] int32
    chunk_ends: np.ndarray    # [C] int32
    # Optional cached CUDA tensors
    _t_v0: Optional["torch.Tensor"] = None
    _t_e1: Optional["torch.Tensor"] = None
    _t_e2: Optional["torch.Tensor"] = None
    _t_cmin: Optional["torch.Tensor"] = None
    _t_cmax: Optional["torch.Tensor"] = None
    _t_device: Optional[str] = None

    @classmethod
    def from_vertices_faces(
        cls,
        asset_id: str,
        verts: np.ndarray,
        faces: np.ndarray,
        chunk_size: int = 256,
        max_triangles: int = 0,
    ) -> "RaycastMesh":
        verts = np.asarray(verts, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int32)
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        # Drop degenerate zero-area triangles
        e1 = v1 - v0
        e2 = v2 - v0
        area2 = np.linalg.norm(np.cross(e1, e2), axis=1)
        valid = area2 > 1e-10
        v0, v1, v2, e1, e2 = v0[valid], v1[valid], v2[valid], e1[valid], e2[valid]

        # Optional deterministic stride thinning only if user explicitly sets max_triangles > 0
        if max_triangles > 0 and len(v0) > max_triangles:
            # Sort spatially first so uniform stride preserves complete surface coverage
            aabb_min0 = np.minimum(np.minimum(v0, v1), v2).min(axis=0)
            aabb_max0 = np.maximum(np.maximum(v0, v1), v2).max(axis=0)
            span0 = np.maximum(aabb_max0 - aabb_min0, 1e-6)
            cent0 = (v0 + v1 + v2) / 3.0
            m_order = np.argsort(_morton3d((cent0 - aabb_min0) / span0))
            keep = m_order[np.linspace(0, len(m_order) - 1, max_triangles, dtype=np.int64)]
            v0, v1, v2, e1, e2 = v0[keep], v1[keep], v2[keep], e1[keep], e2[keep]

        tri_min = np.minimum(np.minimum(v0, v1), v2)
        tri_max = np.maximum(np.maximum(v0, v1), v2)
        aabb_min = tri_min.min(axis=0).astype(np.float32)
        aabb_max = tri_max.max(axis=0).astype(np.float32)

        # Morton sort triangles so each chunk has a tight 3D AABB
        span = np.maximum(aabb_max - aabb_min, 1e-6)
        centroids = (v0 + v1 + v2) / 3.0
        order = np.argsort(_morton3d((centroids - aabb_min) / span), kind="stable")
        v0 = np.ascontiguousarray(v0[order], dtype=np.float32)
        e1 = np.ascontiguousarray(e1[order], dtype=np.float32)
        e2 = np.ascontiguousarray(e2[order], dtype=np.float32)
        tri_min = tri_min[order]
        tri_max = tri_max[order]

        n_tris = len(v0)
        n_chunks = (n_tris + chunk_size - 1) // chunk_size
        chunk_min = np.empty((n_chunks, 3), dtype=np.float32)
        chunk_max = np.empty((n_chunks, 3), dtype=np.float32)
        chunk_starts = np.empty(n_chunks, dtype=np.int32)
        chunk_ends = np.empty(n_chunks, dtype=np.int32)
        for ci in range(n_chunks):
            a = ci * chunk_size
            b = min(n_tris, a + chunk_size)
            chunk_starts[ci] = a
            chunk_ends[ci] = b
            chunk_min[ci] = tri_min[a:b].min(axis=0)
            chunk_max[ci] = tri_max[a:b].max(axis=0)

        return cls(
            asset_id=asset_id,
            v0=v0,
            e1=e1,
            e2=e2,
            aabb_min=aabb_min,
            aabb_max=aabb_max,
            chunk_size=chunk_size,
            chunk_min=chunk_min,
            chunk_max=chunk_max,
            chunk_starts=chunk_starts,
            chunk_ends=chunk_ends,
        )

    @classmethod
    def from_glb(cls, asset_id: str, path: Path | str, chunk_size: int = 256, max_triangles: int = 0) -> "RaycastMesh":
        verts, faces = load_glb_mesh_blender_zup(path)
        return cls.from_vertices_faces(asset_id, verts, faces, chunk_size=chunk_size, max_triangles=max_triangles)

    def ensure_torch(self, device: str) -> None:
        if not HAS_TORCH:
            return
        if self._t_device == device and self._t_v0 is not None:
            return
        self._t_v0 = torch.from_numpy(self.v0).to(device=device, dtype=torch.float32)
        self._t_e1 = torch.from_numpy(self.e1).to(device=device, dtype=torch.float32)
        self._t_e2 = torch.from_numpy(self.e2).to(device=device, dtype=torch.float32)
        self._t_cmin = torch.from_numpy(self.chunk_min).to(device=device, dtype=torch.float32)
        self._t_cmax = torch.from_numpy(self.chunk_max).to(device=device, dtype=torch.float32)
        self._t_device = device

    def intersect_local_rays(
        self,
        ray_o: np.ndarray,
        ray_d: np.ndarray,
        t_best: np.ndarray,
        device: str = "auto",
    ) -> np.ndarray:
        """Intersect local-frame rays `[R, 3]` against this mesh, returning updated `t_best [R]`."""
        n_rays = len(ray_o)
        if n_rays == 0:
            return t_best

        # Coarse object AABB filter
        hit_obj = _ray_aabb_mask_np(
            ray_o,
            ray_d,
            self.aabb_min[None, :],
            self.aabb_max[None, :],
            t_best,
        )[:, 0]
        active_idx = np.nonzero(hit_obj)[0]
        if len(active_idx) == 0:
            return t_best

        use_cuda = (device == "cuda") or (device == "auto" and HAS_TORCH and torch.cuda.is_available())
        if use_cuda and HAS_TORCH:
            t_sub = self._intersect_torch(ray_o[active_idx], ray_d[active_idx], t_best[active_idx], "cuda")
        else:
            t_sub = self._intersect_numpy(ray_o[active_idx], ray_d[active_idx], t_best[active_idx])

        out = t_best.copy()
        out[active_idx] = np.minimum(out[active_idx], t_sub)
        return out

    def _intersect_numpy(self, ray_o: np.ndarray, ray_d: np.ndarray, t_best: np.ndarray) -> np.ndarray:
        out = t_best.astype(np.float32).copy()
        ro = ray_o.astype(np.float32)
        rd = ray_d.astype(np.float32)
        chunk_hits = _ray_aabb_mask_np(ro, rd, self.chunk_min, self.chunk_max, out)  # [R, C]
        active_chunks = np.nonzero(chunk_hits.any(axis=0))[0]
        eps = np.float32(1e-7)
        for ci in active_chunks:
            r_idx = np.nonzero(chunk_hits[:, ci])[0]
            a, b = int(self.chunk_starts[ci]), int(self.chunk_ends[ci])
            v0 = self.v0[a:b]  # [T, 3]
            e1 = self.e1[a:b]
            e2 = self.e2[a:b]
            ro_s = ro[r_idx][:, None, :]  # [r, 1, 3]
            rd_s = rd[r_idx][:, None, :]  # [r, 1, 3]

            # Moller-Trumbore (double-sided so inward-facing mesh normals still hit cleanly)
            pvec = np.cross(rd_s, e2[None, :, :])  # [r, T, 3]
            det = (e1[None, :, :] * pvec).sum(axis=-1)  # [r, T]
            valid = np.abs(det) > eps
            inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
            tvec = ro_s - v0[None, :, :]
            u = (tvec * pvec).sum(axis=-1) * inv_det
            valid &= (u >= 0.0) & (u <= 1.0)
            qvec = np.cross(tvec, e1[None, :, :])
            v = (rd_s * qvec).sum(axis=-1) * inv_det
            valid &= (v >= 0.0) & (u + v <= 1.0)
            t = (e2[None, :, :] * qvec).sum(axis=-1) * inv_det
            valid &= (t > 1e-4) & (t < out[r_idx][:, None])
            if valid.any():
                t_masked = np.where(valid, t, np.float32(np.inf))
                out[r_idx] = np.minimum(out[r_idx], t_masked.min(axis=-1))
        return out

    def _intersect_torch(self, ray_o: np.ndarray, ray_d: np.ndarray, t_best: np.ndarray, device: str) -> np.ndarray:
        self.ensure_torch(device)
        with torch.no_grad():
            ro = torch.from_numpy(ray_o.astype(np.float32)).to(device)  # [R, 3]
            rd = torch.from_numpy(ray_d.astype(np.float32)).to(device)  # [R, 3]
            out = torch.from_numpy(t_best.astype(np.float32)).to(device)  # [R]

            # Chunk AABB slab test on GPU
            safe_d = torch.where(rd.abs() > 1e-9, rd, torch.ones_like(rd))
            inv_d = torch.where(rd.abs() > 1e-9, 1.0 / safe_d, torch.copysign(torch.full_like(rd, 1e9), rd))
            t0 = (self._t_cmin[None, :, :] - ro[:, None, :]) * inv_d[:, None, :]
            t1 = (self._t_cmax[None, :, :] - ro[:, None, :]) * inv_d[:, None, :]
            tmin = torch.minimum(t0, t1).amax(dim=-1)
            tmax = torch.maximum(t0, t1).amin(dim=-1)
            chunk_hits = (tmax >= torch.clamp(tmin, min=1e-4)) & (tmin <= out[:, None])  # [R, C]
            active_chunks = chunk_hits.any(dim=0).nonzero(as_tuple=False).squeeze(-1).tolist()

            eps = 1e-7
            inf_val = float("inf")
            for ci in active_chunks:
                r_idx = chunk_hits[:, ci].nonzero(as_tuple=False).squeeze(-1)
                a, b = int(self.chunk_starts[ci]), int(self.chunk_ends[ci])
                v0 = self._t_v0[a:b]  # [T, 3]
                e1 = self._t_e1[a:b]
                e2 = self._t_e2[a:b]
                ro_s = ro[r_idx][:, None, :]  # [r, 1, 3]
                rd_s = rd[r_idx][:, None, :]  # [r, 1, 3]

                pvec = torch.linalg.cross(rd_s.expand(-1, e2.shape[0], -1), e2[None, :, :].expand(len(r_idx), -1, -1), dim=-1)
                det = (e1[None, :, :] * pvec).sum(dim=-1)
                valid = det.abs() > eps
                inv_det = torch.where(valid, 1.0 / torch.where(valid, det, torch.ones_like(det)), torch.zeros_like(det))
                tvec = ro_s - v0[None, :, :]
                u = (tvec * pvec).sum(dim=-1) * inv_det
                valid = valid & (u >= 0.0) & (u <= 1.0)
                qvec = torch.linalg.cross(tvec, e1[None, :, :].expand(len(r_idx), -1, -1), dim=-1)
                v = (rd_s * qvec).sum(dim=-1) * inv_det
                valid = valid & (v >= 0.0) & ((u + v) <= 1.0)
                t = (e2[None, :, :] * qvec).sum(dim=-1) * inv_det
                cur = out[r_idx]
                valid = valid & (t > 1e-4) & (t < cur[:, None])
                t_masked = torch.where(valid, t, torch.full_like(t, inf_val))
                out[r_idx] = torch.minimum(cur, t_masked.amin(dim=-1))

            return out.cpu().numpy()


def load_asset_meshes(
    assets_dir: Path | str,
    asset_ids: Optional[Sequence[str]] = None,
    chunk_size: int = 256,
    max_triangles: int = 0,
) -> Dict[str, RaycastMesh]:
    """Load normalized `.glb` assets from `assets_dir` into a `{asset_id: RaycastMesh}` cache."""
    assets_path = Path(assets_dir)
    if asset_ids is None:
        glbs = sorted(assets_path.glob("*.glb"))
        asset_ids = [p.stem for p in glbs]
    meshes: Dict[str, RaycastMesh] = {}
    for aid in sorted(set(asset_ids)):
        glb_path = assets_path / f"{aid}.glb"
        if not glb_path.exists():
            raise FileNotFoundError(f"Normalized GLB not found: {glb_path}")
        meshes[aid] = RaycastMesh.from_glb(aid, glb_path, chunk_size=chunk_size, max_triangles=max_triangles)
    return meshes


def smind_gravity_frame(T_cv_c2w: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact S-Mind gravity frame (`smind/data/geometry/scannet_map.py:gravity_frame`).

    Returns `(c, r, f)`:
      - `c`: Camera 0 optical center in world coordinates `[3]`
      - `r`: Horizontal right unit vector `[f_y, -f_x, 0]`
      - `f`: Horizontal forward unit vector `normalize([T[0,2], T[1,2], 0])`
    """
    pose = np.asarray(T_cv_c2w, dtype=np.float64)
    f = pose[:3, 2].copy()
    f[2] = 0.0
    norm_f = float(np.linalg.norm(f))
    if norm_f < 1e-6:
        raise ValueError("Degenerate vertical camera (cannot form horizontal gravity_frame; do not pass BEV camera).")
    f /= norm_f
    r = np.array([f[1], -f[0], 0.0], dtype=np.float64)
    return pose[:3, 3].copy(), r, f


def world_to_smind_floor(points_world: np.ndarray, T_cv_c2w_cam0: np.ndarray) -> np.ndarray:
    """Transform 3D world points `[..., 3]` into S-Mind Camera-0 gravity floor coordinates `[x_right, y_fwd, z_rel]`."""
    c, r, f = smind_gravity_frame(T_cv_c2w_cam0)
    d = np.asarray(points_world, dtype=np.float64) - c
    return np.stack([d @ r, d @ f, d[..., 2]], axis=-1)


def flip_token_points(points: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Exact horizontal mirror of token points `[rows*cols, 3]` for `rgb_flip.jpg`.

    Mirroring the image across the vertical center line (`col -> cols - 1 - col`)
    corresponds to mirroring the 3D scene and camera across the gravity-frame YZ plane:
    `(x_right, y_fwd, z_rel) -> (-x_right, y_fwd, z_rel)`.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(rows, cols, 3)
    flipped = pts[:, ::-1, :].copy()
    flipped[..., 0] = -flipped[..., 0]
    return flipped.reshape(rows * cols, 3)


def _object_world_pose(obj: Dict) -> Tuple[np.ndarray, float]:
    pos = np.asarray(obj.get("actual_pos_world", obj["pos"]), dtype=np.float64)
    if "actual_forward_world" in obj:
        fwd = obj["actual_forward_world"]
        yaw_rad = math.atan2(float(fwd[1]), float(fwd[0]))
    else:
        yaw_rad = math.radians(float(obj["yaw_deg"]))
    return pos, yaw_rad


def raycast_camera_token_points(
    objects: Sequence[Dict],
    meshes: Dict[str, RaycastMesh],
    K: np.ndarray,
    T_cv_c2w: np.ndarray,
    T_cv_c2w_cam0: np.ndarray,
    width: int = 512,
    height: int = 512,
    sub_res: int = 3,
    floor_z: float = 0.0,
    max_dist: float = 45.0,
    min_share: float = 0.25,
    device: str = "auto",
) -> Tuple[Tuple[int, int], np.ndarray]:
    """Raycast a single camera view into S-Mind Camera-0 gravity-aligned token points.

    Args:
        objects: Scene objects list from COMFORT# metadata.
        meshes: Preloaded `{asset_id: RaycastMesh}` dict.
        K: 3x3 OpenCV intrinsics of this camera.
        T_cv_c2w: 4x4 OpenCV camera-to-world pose of this camera.
        T_cv_c2w_cam0: 4x4 OpenCV camera-to-world pose of Camera 0 (defines S-Mind gravity frame).
        width, height: Image pixel resolution (512x512 -> 16x16 visual tokens at TOKEN=32).
        sub_res: Sub-samples per visual token cell axis (`sub_res=3` -> 9 rays/cell, 2304 rays/image).
        floor_z: Analytic studio floor height (0.0 in COMFORT#).
        max_dist: Maximum finite ray distance in meters; hits farther than this (or above horizon) are NaN.
        min_share: Minimum fraction of sub-rays per cell that must hit a finite surface (matches S-Mind 0.25).
        device: `"auto"`, `"cuda"`, or `"cpu"`.

    Returns:
        `((rows, cols), points)` where `points` has shape `(rows * cols, 3)` float32 in Camera-0 gravity frame.
    """
    rows = height // SMIND_TOKEN
    cols = width // SMIND_TOKEN
    if rows * cols > SMIND_MAX_CELLS:
        raise ValueError(f"Grid {rows}x{cols}={rows * cols} exceeds SMIND_MAX_CELLS={SMIND_MAX_CELLS}")

    K = np.asarray(K, dtype=np.float64)
    pose = np.asarray(T_cv_c2w, dtype=np.float64)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    # Build sub-pixel grid centered cleanly inside each 32x32 visual token cell
    n_u = cols * sub_res
    n_v = rows * sub_res
    cell_w = width / float(cols)
    cell_h = height / float(rows)
    u_coords = (np.arange(n_u, dtype=np.float64) + 0.5) * (cell_w / sub_res)
    v_coords = (np.arange(n_v, dtype=np.float64) + 0.5) * (cell_h / sub_res)
    uu, vv = np.meshgrid(u_coords, v_coords)  # [n_v, n_u]

    # OpenCV camera rays (+X right, +Y down, +Z forward) -> world unit rays
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ pose[:3, :3].T
    dirs_w /= np.linalg.norm(dirs_w, axis=-1, keepdims=True)
    orig_w = np.broadcast_to(pose[:3, 3][None, :], dirs_w.shape).copy()

    # 1. Exact analytic floor plane intersection (z = floor_z)
    t_best = np.full(len(dirs_w), np.float32(np.inf), dtype=np.float32)
    down = dirs_w[:, 2] < -1e-5
    if down.any():
        t_floor = (floor_z - orig_w[down, 2]) / dirs_w[down, 2]
        ok_floor = (t_floor > 0.05) & (t_floor <= max_dist)
        idx_down = np.nonzero(down)[0]
        t_best[idx_down[ok_floor]] = t_floor[ok_floor].astype(np.float32)

    # 2. Exact mesh intersection for each placed object (transform rays into local canonical mesh frame)
    for obj in objects:
        aid = obj["asset_id"]
        mesh = meshes[aid]
        obj_pos, yaw_rad = _object_world_pose(obj)
        c_y, s_y = math.cos(-yaw_rad), math.sin(-yaw_rad)
        # Rotate world-offset rays by -yaw around Z into canonical mesh space
        rel_o = orig_w - obj_pos[None, :]
        loc_o = np.empty_like(rel_o)
        loc_o[:, 0] = rel_o[:, 0] * c_y - rel_o[:, 1] * s_y
        loc_o[:, 1] = rel_o[:, 0] * s_y + rel_o[:, 1] * c_y
        loc_o[:, 2] = rel_o[:, 2]

        loc_d = np.empty_like(dirs_w)
        loc_d[:, 0] = dirs_w[:, 0] * c_y - dirs_w[:, 1] * s_y
        loc_d[:, 1] = dirs_w[:, 0] * s_y + dirs_w[:, 1] * c_y
        loc_d[:, 2] = dirs_w[:, 2]

        t_best = mesh.intersect_local_rays(loc_o, loc_d, t_best, device=device)

    # 3. Convert valid ray hits to S-Mind Camera-0 gravity floor frame and median-aggregate per token cell
    valid = np.isfinite(t_best) & (t_best <= max_dist)
    pts_floor = np.full((len(dirs_w), 3), np.nan, dtype=np.float32)
    if valid.any():
        hit_world = orig_w[valid] + dirs_w[valid] * t_best[valid, None]
        pts_floor[valid] = world_to_smind_floor(hit_world, T_cv_c2w_cam0).astype(np.float32)

    # Reshape [rows, sub_res, cols, sub_res, 3] -> [rows * cols, sub_res * sub_res, 3]
    per_cell = pts_floor.reshape(rows, sub_res, cols, sub_res, 3).transpose(0, 2, 1, 3, 4).reshape(
        rows * cols, sub_res * sub_res, 3
    )
    finite_mask = np.isfinite(per_cell[..., 0])
    counts = finite_mask.sum(axis=1)
    need = max(1, int(math.ceil(min_share * (sub_res * sub_res))))
    out = np.full((rows * cols, 3), np.nan, dtype=np.float32)
    for ci in np.nonzero(counts >= need)[0]:
        out[ci] = np.median(per_cell[ci, finite_mask[ci]], axis=0)
    return (rows, cols), out


def raycast_scene_record(
    record: Dict,
    meshes: Dict[str, RaycastMesh],
    include_allo: bool = False,
    sub_res: int = 3,
    max_dist: float = 45.0,
    device: str = "auto",
) -> Tuple[List[Tuple[int, int]], List[np.ndarray]]:
    """Raycast Camera 0 (`rgb`) and optionally Camera 1 (`allo_view`) for a COMFORT# metadata record."""
    cam_exact = record["camera_exact"]
    K0 = np.asarray(cam_exact["K"], dtype=np.float64)
    T0 = np.asarray(cam_exact["T_cv_c2w"], dtype=np.float64)
    res_w, res_h = int(cam_exact["resolution"][0]), int(cam_exact["resolution"][1])

    g0, p0 = raycast_camera_token_points(
        objects=record["objects"],
        meshes=meshes,
        K=K0,
        T_cv_c2w=T0,
        T_cv_c2w_cam0=T0,
        width=res_w,
        height=res_h,
        sub_res=sub_res,
        max_dist=max_dist,
        device=device,
    )
    grids = [g0]
    views = [p0]

    if include_allo and "allo_camera" in record:
        ac = record["allo_camera"]
        K1 = default_pinhole_K(res_w, res_h, focal_mm=float(ac.get("focal_mm", 32.0)))
        T1 = look_at_c2w_opencv(ac["cam_pos"], ac["look_at"])
        g1, p1 = raycast_camera_token_points(
            objects=record["objects"],
            meshes=meshes,
            K=K1,
            T_cv_c2w=T1,
            T_cv_c2w_cam0=T0,
            width=res_w,
            height=res_h,
            sub_res=sub_res,
            max_dist=max_dist,
            device=device,
        )
        grids.append(g1)
        views.append(p1)

    return grids, views


def save_smind_token_points_npz(
    out_path: Path | str,
    entries: Sequence[Tuple[str, Sequence[Tuple[int, int]], Sequence[np.ndarray]]],
) -> Dict[str, float]:
    """Write standard S-Mind `points_*.npz` (`set_ids`, `grid`, `points` float16)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(entries)
    grid = np.zeros((n, SMIND_MAX_VIEWS, 2), dtype=np.int16)
    points = np.full((n, SMIND_MAX_VIEWS, SMIND_MAX_CELLS, 3), np.nan, dtype=np.float16)
    set_ids = np.array([e[0] for e in entries])
    for i, (_sid, grids, views) in enumerate(entries):
        if len(grids) > SMIND_MAX_VIEWS:
            raise ValueError(f"Scene {_sid} has {len(grids)} views > SMIND_MAX_VIEWS={SMIND_MAX_VIEWS}")
        for k, (g, pts) in enumerate(zip(grids, views)):
            grid[i, k] = g
            points[i, k, : len(pts)] = pts.astype(np.float16)
    np.savez_compressed(out_path, set_ids=set_ids, grid=grid, points=points)
    cells = grid[..., 0].astype(int) * grid[..., 1]
    seen = np.isfinite(points[..., 0]).sum(-1)
    valid_views = cells > 0
    return {
        "n_sets": int(n),
        "mean_seen_cells": float(seen[valid_views].mean()) if valid_views.any() else 0.0,
        "mean_total_cells": float(cells[valid_views].mean()) if valid_views.any() else 0.0,
    }


def verify_assets_cli(assets_dir: Path, registry_path: Optional[Path] = None) -> None:
    """Verify pure-Python GLB loading and print exact Blender Z-up bounding boxes for all assets."""
    reg_assets = None
    if registry_path and registry_path.exists():
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
        reg_assets = [a["asset_id"] for a in reg["assets"]]
    meshes = load_asset_meshes(assets_dir, reg_assets)
    print(f"[OK] Loaded {len(meshes)} normalized GLB meshes from {assets_dir}")
    for aid, m in meshes.items():
        dims = m.aabb_max - m.aabb_min
        ctr = 0.5 * (m.aabb_min + m.aabb_max)
        print(
            f"  {aid:14s} tris={len(m.v0):7d} chunks={len(m.chunk_starts):4d} "
            f"dims=({dims[0]:.3f}, {dims[1]:.3f}, {dims[2]:.3f}) "
            f"z=[{m.aabb_min[2]:.4f}, {m.aabb_max[2]:.4f}] xy_ctr=({ctr[0]:.3f}, {ctr[1]:.3f})"
        )


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="COMFORT# Oracle 3D Token-Point Raycaster for S-Mind.")
    ap.add_argument("--assets_dir", type=str, default="assets/normalized")
    ap.add_argument("--registry", type=str, default="assets/asset_registry.json")
    ap.add_argument("--verify_assets", action="store_true", help="Only load & inspect normalized GLB meshes.")
    ap.add_argument("--metadata", type=str, help="Input COMFORT# metadata.jsonl to raycast.")
    ap.add_argument("--out", type=str, help="Output S-Mind points_*.npz path.")
    ap.add_argument("--include_flip", action="store_true", help="Also emit flipped `<scene_id>_flip` entries.")
    ap.add_argument("--include_allo", action="store_true", help="Also raycast `allo_view` as view index 1.")
    ap.add_argument("--sub_res", type=int, default=3, help="Sub-samples per 32x32 visual token cell axis.")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    if args.verify_assets:
        verify_assets_cli(Path(args.assets_dir), Path(args.registry))
        return

    if not args.metadata or not args.out:
        ap.error("Provide --metadata and --out, or use --verify_assets.")

    records = [json.loads(line) for line in open(args.metadata, "r", encoding="utf-8") if line.strip()]
    if args.limit > 0:
        records = records[: args.limit]
    needed = [o["asset_id"] for r in records for o in r["objects"]]
    t0 = time.time()
    meshes = load_asset_meshes(args.assets_dir, needed)
    print(f"[RAYCAST] Loaded {len(meshes)} meshes in {time.time() - t0:.2f}s (device={args.device})", flush=True)

    entries = []
    t1 = time.time()
    for i, rec in enumerate(records):
        grids, views = raycast_scene_record(
            rec, meshes, include_allo=args.include_allo, sub_res=args.sub_res, device=args.device
        )
        sid = rec["scene_id"]
        entries.append((sid, grids, views))
        if args.include_flip:
            f_views = [flip_token_points(views[0], grids[0][0], grids[0][1])]
            entries.append((f"{sid}_flip", [grids[0]], f_views))
        if (i + 1) % 250 == 0 or (i + 1) == len(records):
            dt = time.time() - t1
            print(f"[RAYCAST] {i + 1}/{len(records)} scenes ({(i + 1) / max(dt, 1e-6):.1f} sc/s)", flush=True)

    stats = save_smind_token_points_npz(args.out, entries)
    print(f"[OK] Saved {args.out}: {json.dumps(stats)}", flush=True)


if __name__ == "__main__":
    main()
