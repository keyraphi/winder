"""Exact in-memory CGAL 6.x mesh auditing & bit-for-bit preservation metrics."""

from __future__ import annotations

import dataclasses
import time
from typing import Any, Optional

import numpy as np

from ._native import native_audit_soup


@dataclasses.dataclass
class MeshAudit:
    """Exact CGAL 6.x topological & self-intersection audit of a triangle mesh."""

    n_v: int
    n_f: int
    si_pairs: int
    si_faces: int
    degenerate_faces: int
    boundary_edges: int
    manifold_edges: int
    nonmanifold_edges: int
    orientation_mismatch_edges: int
    nonmanifold_vertices: int
    num_components: int
    is_edge_manifold: bool
    is_vertex_manifold: bool
    is_watertight: bool
    time_ms: float
    si_mask: Optional[np.ndarray] = None

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d.pop("si_mask", None)
        return d


def audit_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    weld_identical_vertices: bool = True,
    return_si_mask: bool = False,
) -> MeshAudit:
    """Run exact in-memory CGAL 6.x self-intersection, manifold, and watertightness audit."""
    t0 = time.perf_counter()
    V = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    F = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    counts, mask = native_audit_soup(
        V, F, weld_verts=weld_identical_vertices, return_si_mask=return_si_mask
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    n_f = int(counts[1])
    bnd = int(counts[5])
    nme = int(counts[7])
    nmv = int(counts[9])
    is_em = nme == 0
    is_vm = nme == 0 and nmv == 0
    is_wt = is_vm and bnd == 0 and n_f > 0
    return MeshAudit(
        n_v=int(counts[0]),
        n_f=n_f,
        si_pairs=int(counts[2]),
        si_faces=int(counts[3]),
        degenerate_faces=int(counts[4]),
        boundary_edges=bnd,
        manifold_edges=int(counts[6]),
        nonmanifold_edges=nme,
        orientation_mismatch_edges=int(counts[8]),
        nonmanifold_vertices=nmv,
        num_components=int(counts[10]),
        is_edge_manifold=is_em,
        is_vertex_manifold=is_vm,
        is_watertight=is_wt,
        time_ms=dt_ms,
        si_mask=mask,
    )


def _canonical_face_keys(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    dtype: np.dtype = np.dtype(np.float32),
) -> tuple[list[bytes], list[bytes]]:
    if len(faces) == 0:
        return [], []
    V = np.asarray(vertices, dtype=dtype).reshape(-1, 3)
    V = np.where(V == 0.0, np.asarray(0.0, dtype=dtype), V)
    tris = V[faces]
    fwd_keys: list[bytes] = []
    rev_keys: list[bytes] = []
    for i in range(len(faces)):
        b0 = tris[i, 0].tobytes()
        b1 = tris[i, 1].tobytes()
        b2 = tris[i, 2].tobytes()
        if b0 <= b1 and b0 <= b2:
            fk = b0 + b1 + b2
        elif b1 <= b0 and b1 <= b2:
            fk = b1 + b2 + b0
        else:
            fk = b2 + b0 + b1
        if b0 <= b2 and b0 <= b1:
            rk = b0 + b2 + b1
        elif b2 <= b0 and b2 <= b1:
            rk = b2 + b1 + b0
        else:
            rk = b1 + b0 + b2
        fwd_keys.append(fk)
        rev_keys.append(rk)
    return fwd_keys, rev_keys


def compute_preservation(
    V_ref: np.ndarray,
    F_ref: np.ndarray,
    V_out: np.ndarray,
    F_out: np.ndarray,
    *,
    uvs_ref: Optional[np.ndarray] = None,
    uvs_out: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Compute exact bit-for-bit untouched face & optional UV preservation percentages."""
    if len(F_ref) == 0:
        return {
            "untouched_exact_pct": 100.0,
            "flipped_inplace_pct": 0.0,
            "preserved_total_pct": 100.0,
            "uv_preserved_pct": 100.0 if uvs_ref is not None else None,
        }
    ref_fwd, ref_rev = _canonical_face_keys(V_ref, F_ref)
    out_fwd, _ = _canonical_face_keys(V_out, F_out)
    out_set = set(out_fwd)

    exact = 0
    flipped = 0
    for fk, rk in zip(ref_fwd, ref_rev):
        if fk in out_set:
            exact += 1
        elif rk in out_set:
            flipped += 1
    n_ref = len(F_ref)

    uv_pct: Optional[float] = None
    if uvs_ref is not None and len(uvs_ref) == len(F_ref):
        if uvs_out is None or len(uvs_out) != len(F_out):
            uv_pct = 0.0
        else:
            out_uv_map: dict[bytes, np.ndarray] = {}
            for i, fk in enumerate(out_fwd):
                if fk not in out_uv_map:
                    out_uv_map[fk] = np.asarray(uvs_out[i], dtype=np.float32)
            uv_ok = 0
            for i, (fk, rk) in enumerate(zip(ref_fwd, ref_rev)):
                u_r = np.asarray(uvs_ref[i], dtype=np.float32)
                if fk in out_uv_map:
                    u_o = out_uv_map[fk]
                    if any(
                        np.allclose(u_r, np.roll(u_o, shift=s, axis=0), atol=1e-5)
                        for s in range(3)
                    ):
                        uv_ok += 1
                elif rk in out_uv_map:
                    u_o = out_uv_map[rk][[0, 2, 1]]
                    if any(
                        np.allclose(u_r, np.roll(u_o, shift=s, axis=0), atol=1e-5)
                        for s in range(3)
                    ):
                        uv_ok += 1
            uv_pct = 100.0 * uv_ok / max(n_ref, 1)

    return {
        "untouched_exact_pct": 100.0 * exact / max(n_ref, 1),
        "flipped_inplace_pct": 100.0 * flipped / max(n_ref, 1),
        "preserved_total_pct": 100.0 * (exact + flipped) / max(n_ref, 1),
        "uv_preserved_pct": uv_pct,
    }
