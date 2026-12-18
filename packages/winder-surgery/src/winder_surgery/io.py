"""Clean mesh I/O for `.glb`, `.gltf`, `.obj`, `.ply`, `.stl`, `.off`, and `.npz`."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh


@dataclasses.dataclass
class LoadedMesh:
    """Loaded triangle mesh with optional per-face corner UVs `(F, 3, 2)`."""

    vertices: np.ndarray  # (V, 3) float64
    faces: np.ndarray  # (F, 3) int32
    face_uvs: Optional[np.ndarray] = None  # (F, 3, 2) float32 or None
    name: str = "mesh"


def compact_vertices(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Drop unreferenced vertices while preserving exact float64 coordinates."""
    V = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    F = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    if len(F) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    used, inv = np.unique(F.reshape(-1), return_inverse=True)
    return V[used].copy(), inv.reshape(-1, 3).astype(np.int32)


def _extract_trimesh_face_uvs(mesh: trimesh.Trimesh) -> Optional[np.ndarray]:
    uv = getattr(mesh.visual, "uv", None)
    if uv is None:
        return None
    uv_arr = np.asarray(uv, dtype=np.float32)
    if uv_arr.ndim != 2 or uv_arr.shape[1] < 2 or len(uv_arr) != len(mesh.vertices):
        return None
    return uv_arr[np.asarray(mesh.faces, dtype=np.int32), :2].copy()


def load_mesh(path: str | Path, *, name: Optional[str] = None) -> LoadedMesh:
    """Load any triangle mesh (`.glb`, `.gltf`, `.obj`, `.ply`, `.stl`, `.off`, `.npz`)."""
    p = Path(path)
    mesh_name = name or p.stem
    if not p.exists():
        raise FileNotFoundError(f"Mesh not found: {p}")

    if p.suffix.lower() == ".npz":
        data = np.load(p, allow_pickle=False)
        if "vertices" in data and "faces" in data:
            V = np.asarray(data["vertices"], dtype=np.float64).reshape(-1, 3)
            F = np.asarray(data["faces"], dtype=np.int32).reshape(-1, 3)
            uv = (
                np.asarray(data["face_uvs"], dtype=np.float32).reshape(-1, 3, 2)
                if "face_uvs" in data
                else None
            )
            return LoadedMesh(vertices=V, faces=F, face_uvs=uv, name=mesh_name)
        if "triangles" in data:
            tris = np.asarray(data["triangles"], dtype=np.float64).reshape(-1, 3, 3)
            V = tris.reshape(-1, 3)
            F = np.arange(len(V), dtype=np.int32).reshape(-1, 3)
            return LoadedMesh(vertices=V, faces=F, face_uvs=None, name=mesh_name)
        raise ValueError(
            f"Unsupported .npz schema in {p}: keys={list(data.keys())}. "
            "Expected ('vertices', 'faces') or 'triangles'."
        )

    loaded = trimesh.load(str(p), force=None, process=False)
    if isinstance(loaded, trimesh.Scene):
        v_list: list[np.ndarray] = []
        f_list: list[np.ndarray] = []
        uv_list: list[Optional[np.ndarray]] = []
        v_offset = 0
        for node_name in loaded.graph.nodes_geometry:
            mat, geom_name = loaded.graph[node_name]
            geom = loaded.geometry.get(geom_name)
            if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
                continue
            v_g = trimesh.transform_points(
                np.asarray(geom.vertices, dtype=np.float64), mat
            )
            f_g = np.asarray(geom.faces, dtype=np.int32) + v_offset
            v_list.append(v_g)
            f_list.append(f_g)
            uv_list.append(_extract_trimesh_face_uvs(geom))
            v_offset += len(v_g)
        if not v_list:
            return LoadedMesh(
                vertices=np.zeros((0, 3), dtype=np.float64),
                faces=np.zeros((0, 3), dtype=np.int32),
                face_uvs=None,
                name=mesh_name,
            )
        V = np.vstack(v_list)
        F = np.vstack(f_list)
        if any(u is not None for u in uv_list):
            uv_filled = [
                u if u is not None else np.zeros((len(fg), 3, 2), dtype=np.float32)
                for u, fg in zip(uv_list, f_list)
            ]
            face_uvs = np.concatenate(uv_filled, axis=0)
        else:
            face_uvs = None
        return LoadedMesh(vertices=V, faces=F, face_uvs=face_uvs, name=mesh_name)

    if isinstance(loaded, trimesh.Trimesh):
        V = np.asarray(loaded.vertices, dtype=np.float64).reshape(-1, 3)
        F = np.asarray(loaded.faces, dtype=np.int32).reshape(-1, 3)
        return LoadedMesh(
            vertices=V,
            faces=F,
            face_uvs=_extract_trimesh_face_uvs(loaded),
            name=mesh_name,
        )

    raise ValueError(f"Unsupported geometry loaded from {p}: {type(loaded)}")


def save_mesh(
    path: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    face_uvs: Optional[np.ndarray] = None,
) -> Path:
    """Save triangle mesh to `.obj`, `.ply`, `.stl`, `.glb`, `.off`, or `.npz`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    V = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    F = np.asarray(faces, dtype=np.int32).reshape(-1, 3)

    if p.suffix.lower() == ".npz":
        payload: dict[str, np.ndarray] = {
            "vertices": V.astype(np.float32),
            "faces": F.astype(np.int32),
        }
        if face_uvs is not None and len(face_uvs) == len(F):
            payload["face_uvs"] = np.asarray(face_uvs, dtype=np.float32)
        np.savez_compressed(p, **payload)
        return p

    if p.suffix.lower() == ".obj" and face_uvs is not None and len(face_uvs) == len(F):
        uv = np.asarray(face_uvs, dtype=np.float32).reshape(-1, 3, 2)
        with p.open("w", encoding="utf-8") as fh:
            for vx, vy, vz in V:
                fh.write(f"v {vx:.9g} {vy:.9g} {vz:.9g}\n")
            for f_uv in uv:
                for u, v in f_uv:
                    fh.write(f"vt {u:.7g} {v:.7g}\n")
            for i, (a, b, c) in enumerate(F):
                t0 = 3 * i + 1
                fh.write(f"f {a + 1}/{t0} {b + 1}/{t0 + 1} {c + 1}/{t0 + 2}\n")
        return p

    mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)
    mesh.export(str(p))
    return p
