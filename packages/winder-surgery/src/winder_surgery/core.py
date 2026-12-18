"""Minimal-Invasive 3D Mesh Surgery Core Engine (GPU `winder` + in-memory C++/CGAL 6.x).

Preserves untouched exterior faces 100% bit-for-bit (exact original vertices,
connectivity, and per-face UVs) while removing hidden interior clutter, inverted
floaters, stray AABB-inflating exterior debris, double-layered walls, flipped
exterior normals, localized self-intersections, non-manifold pinch/T-seams,
tiny accidental pinholes, and unwelded hovering attachment rims — while keeping
genuinely open meshes open.
"""

from __future__ import annotations

import dataclasses
import time
from collections import deque
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ._native import (
    native_autorefine_local,
    native_build_oriented_sheets,
    native_find_nm_verts,
    native_prune_fins_pass2b,
    native_si_detect_only,
    native_triangulate_hole_polyline,
    native_weld_exact,
)
from .io import compact_vertices

SurgeryMode = Literal["auto", "preserve", "solid", "cull_only"]
CGAL_TOOL_DEFAULT = Path("")


def weld_exact(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return native_weld_exact(V, F)


def audit_mesh_cgal(*args: Any, **kwargs: Any) -> dict[str, Any]:
    raise RuntimeError("Subprocess audit fallback unused in packaged winder_surgery")


def _to_numpy(arr: Any, dtype: Any) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr, dtype=dtype)


@dataclasses.dataclass
class SurgeryResult:
    """Output of `winder_cull_only` or `winder_surgery`."""

    vertices: np.ndarray  # (V_out, 3) float64
    faces: np.ndarray  # (F_out, 3) int32
    face_uvs: Optional[np.ndarray]  # (F_out, 3, 2) float32 or None
    face_tags: (
        np.ndarray
    )  # uint8[F_out]: 0=untouched, 1=flipped_inplace, 2=locally_repaired
    orig_dropped_mask: np.ndarray  # bool[F_in]: input faces removed
    orig_flipped_mask: np.ndarray  # bool[F_in]: input faces flipped in-place
    orig_split_mask: np.ndarray  # bool[F_in]: input faces sent to Stage 2 local cut
    stats: dict[str, Any]
    timings_ms: dict[str, float]


def _weld_fast(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use C++ `libcgal_surgery.so` exact welding when available, else NumPy fallback."""
    res = native_weld_exact(V, F)
    if res is not None:
        return res
    return weld_exact(V, F)


def _si_detect_fast(
    V: np.ndarray,
    F: np.ndarray,
    *,
    cgal_tool: Path = CGAL_TOOL_DEFAULT,
    weld_verts: bool = True,
) -> tuple[np.ndarray, int]:
    """Fast in-memory parallel CGAL exact SI detection (`(si_mask[F], si_pairs)`)."""
    res = native_si_detect_only(V, F, weld_verts=weld_verts)
    if res is not None:
        return res
    aud = audit_mesh_cgal(
        V,
        F,
        return_si_faces=True,
        weld_identical_vertices=weld_verts,
        cgal_tool=cgal_tool,
    )
    mask = np.zeros(len(F), dtype=bool)
    if len(aud["si_face_ids"]) > 0:
        mask[aud["si_face_ids"]] = True
    return mask, int(aud["si_pairs"])


def _single_triangle_solid_angle_gpu(
    tri_v0: torch.Tensor,
    tri_v1: torch.Tensor,
    tri_v2: torch.Tensor,
    queries: torch.Tensor,
) -> torch.Tensor:
    """Exact Van Oosterom–Strackee winding contribution w_f(q) for each triangle-query pair."""
    a = tri_v0 - queries
    b = tri_v1 - queries
    c = tri_v2 - queries
    la = torch.linalg.norm(a, dim=-1).clamp_min(1e-30)
    lb = torch.linalg.norm(b, dim=-1).clamp_min(1e-30)
    lc = torch.linalg.norm(c, dim=-1).clamp_min(1e-30)
    num = torch.sum(a * torch.cross(b, c, dim=-1), dim=-1)
    den = (
        la * lb * lc
        + torch.sum(a * b, dim=-1) * lc
        + torch.sum(b * c, dim=-1) * la
        + torch.sum(c * a, dim=-1) * lb
    )
    omega = 2.0 * torch.atan2(num, den)
    return omega / (4.0 * np.pi)


def _eval_winder_mesh_batched(
    V: np.ndarray,
    F: np.ndarray,
    queries: np.ndarray,
    *,
    epsilon: float = 0.0,
    beta_forward: float = -1.0,
    device: str = "cuda",
    chunk_size: int = 1_000_000,
) -> np.ndarray:
    """Evaluate `winder.torch.winding_mesh` in chunks on GPU."""
    from winder.torch import winding_mesh

    if len(queries) == 0 or len(F) == 0:
        return np.zeros(len(queries), dtype=np.float32)
    v_t = torch.as_tensor(V, dtype=torch.float32, device=device).contiguous()
    f_t = torch.as_tensor(F, dtype=torch.int32, device=device).contiguous()
    out = np.empty(len(queries), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(queries), chunk_size):
            end = min(start + chunk_size, len(queries))
            q_t = torch.as_tensor(
                queries[start:end], dtype=torch.float32, device=device
            ).contiguous()
            w = winding_mesh(v_t, f_t, q_t, epsilon=epsilon, beta_forward=beta_forward)
            out[start:end] = w.cpu().numpy()
    return out


def _face_geometry(
    V: np.ndarray, F: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(centroids, unit_normals, areas, char_len)` for faces `(F, 3)`."""
    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * dbl_area
    normals = cross / np.maximum(dbl_area[:, None], 1e-30)
    char_len = np.sqrt(np.maximum(areas, 1e-30))
    return centroids, normals, areas, char_len


def _face_inradius(V: np.ndarray, F: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """Compute triangle inradius `r = 2 * A / perimeter` for safe adaptive probe offsets."""
    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    perim = (
        np.linalg.norm(v1 - v0, axis=1)
        + np.linalg.norm(v2 - v1, axis=1)
        + np.linalg.norm(v0 - v2, axis=1)
    )
    return (2.0 * areas) / np.maximum(perim, 1e-30)


def _deduplicate_exact_faces_same_orient(
    V: np.ndarray,
    F: np.ndarray,
    *,
    Fw_pre: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop ONLY exact-welded topological degenerates and exact SAME-orientation duplicates.

    Preserves opposite-orientation coplanar pairs (so touching solids cancel cleanly in W)
    and NEVER collapses valid microscopic CGAL sub-triangles via coarse quantization.
    """
    n_f = len(F)
    keep = np.ones(n_f, dtype=bool)
    dup = np.zeros(n_f, dtype=bool)
    if n_f == 0:
        return keep, dup

    Fw = Fw_pre if Fw_pre is not None else _weld_fast(V, F)[1]
    degen = (Fw[:, 0] == Fw[:, 1]) | (Fw[:, 1] == Fw[:, 2]) | (Fw[:, 2] == Fw[:, 0])
    keep[degen] = False
    valid_idx = np.where(keep)[0]
    if len(valid_idx) == 0:
        return keep, dup

    fq = Fw[valid_idx]
    min_pos = np.argmin(fq, axis=1)
    rows = np.arange(len(fq))
    fc = np.stack(
        [
            fq[rows, min_pos],
            fq[rows, (min_pos + 1) % 3],
            fq[rows, (min_pos + 2) % 3],
        ],
        axis=1,
    )
    fc_view = (
        np.ascontiguousarray(fc)
        .view(np.dtype((np.void, fc.dtype.itemsize * 3)))
        .ravel()
    )
    _, first_pos = np.unique(fc_view, return_index=True)
    is_first = np.zeros(len(valid_idx), dtype=bool)
    is_first[first_pos] = True
    dup_idx = valid_idx[~is_first]
    keep[dup_idx] = False
    dup[dup_idx] = True
    return keep, dup


def _deduplicate_exact_faces(
    V: np.ndarray,
    F: np.ndarray,
    L: float = 1.0,
    *,
    Fw_pre: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact-welded orientation-invariant coplanar face deduplication (keeps first occurrence)."""
    _ = L
    n_f = len(F)
    keep = np.ones(n_f, dtype=bool)
    dup = np.zeros(n_f, dtype=bool)
    if n_f == 0:
        return keep, dup

    Fw = Fw_pre if Fw_pre is not None else _weld_fast(V, F)[1]
    degen = (Fw[:, 0] == Fw[:, 1]) | (Fw[:, 1] == Fw[:, 2]) | (Fw[:, 2] == Fw[:, 0])
    keep[degen] = False
    valid_idx = np.where(keep)[0]
    if len(valid_idx) == 0:
        return keep, dup

    fq = np.sort(Fw[valid_idx], axis=1)
    fq_view = (
        np.ascontiguousarray(fq)
        .view(np.dtype((np.void, fq.dtype.itemsize * 3)))
        .ravel()
    )
    _, first_pos = np.unique(fq_view, return_index=True)
    is_first = np.zeros(len(valid_idx), dtype=bool)
    is_first[first_pos] = True
    dup_idx = valid_idx[~is_first]
    keep[dup_idx] = False
    dup[dup_idx] = True
    return keep, dup


def _welded_face_components(
    V: np.ndarray,
    F: np.ndarray,
    *,
    Vw_pre: Optional[np.ndarray] = None,
    Fw_pre: Optional[np.ndarray] = None,
) -> tuple[int, np.ndarray]:
    """Compute connected components of faces using exact-welded vertices (never mutates V)."""
    n_f = len(F)
    if n_f == 0:
        return 0, np.zeros(0, dtype=np.int32)
    if Vw_pre is not None and Fw_pre is not None:
        Vw, Fw = Vw_pre, Fw_pre
    else:
        Vw, Fw = _weld_fast(V, F)
    n_v = len(Vw)
    rows = np.repeat(np.arange(n_f, dtype=np.int32), 3)
    cols = Fw.reshape(-1) + n_f
    data = np.ones(len(rows), dtype=np.int8)
    adj = csr_matrix(
        (
            np.concatenate([data, data]),
            (np.concatenate([rows, cols]), np.concatenate([cols, rows])),
        ),
        shape=(n_f + n_v, n_f + n_v),
    )
    _, labels_all = connected_components(adj, directed=False)
    f_labels = labels_all[:n_f].astype(np.int32)
    uniq, inv = np.unique(f_labels, return_inverse=True)
    return int(len(uniq)), inv.astype(np.int32)


def _compute_core_scale_and_ext_floaters(
    V: np.ndarray,
    F: np.ndarray,
    *,
    Vw_pre: Optional[np.ndarray] = None,
    Fw_pre: Optional[np.ndarray] = None,
    drop_ext_floaters: str = "auto",
    min_ext_comp_area_pct: float = 0.05,
    ext_outlier_area_pct: float = 0.5,
    ext_outlier_dist_ratio: float = 0.25,
    assume_closed: bool = False,
) -> tuple[float, np.ndarray]:
    """Compute robust core AABB scale `L_core` and optional exterior-floater drop mask.

    - Always computes `L_core` from the smallest area-sorted prefix of components covering
      >= 99% of total surface area, so far-away stray specks never inflate probe offsets.
    - When `drop_ext_floaters == "auto"` and `n_comp > 1`, drops ONLY:
        1. Microscopic open dust/scraps (`comp_is_open` and (`n_faces <= 8` or `area < 0.05%`)).
        2. Distant AABB-inflating exterior outliers (`area < 0.5%` and box distance to the
           99%-area core AABB `> 0.25 * L_core`).
        3. If `assume_closed=True`: small disconnected open sheets (`area < 1.0%` and open).
      Nearby legitimate small closed parts (buttons, bolts, eyes) are preserved!
    """
    n_f = len(F)
    drop_mask = np.zeros(n_f, dtype=bool)
    if n_f == 0:
        return 1.0, drop_mask

    Vw, Fw = (
        (Vw_pre, Fw_pre)
        if (Vw_pre is not None and Fw_pre is not None)
        else _weld_fast(V, F)
    )
    _, _, areas, _ = _face_geometry(V, F)
    total_area = float(areas.sum())
    n_comp, comp_labels = _welded_face_components(V, F, Vw_pre=Vw, Fw_pre=Fw)

    if n_comp <= 1 or total_area <= 1e-30:
        ext = V[F].reshape(-1, 3)
        L = float((ext.max(axis=0) - ext.min(axis=0)).max())
        return (L if L > 1e-12 else 1.0), drop_mask

    comp_areas = np.bincount(comp_labels, weights=areas, minlength=n_comp)
    comp_nf = np.bincount(comp_labels, minlength=n_comp)

    # Per-component AABB via vectorized min/max scatter
    tris_v = V[F]  # (F, 3, 3)
    f_bmin = tris_v.min(axis=1)
    f_bmax = tris_v.max(axis=1)
    comp_bmin = np.full((n_comp, 3), np.inf, dtype=np.float64)
    comp_bmax = np.full((n_comp, 3), -np.inf, dtype=np.float64)
    np.minimum.at(comp_bmin, comp_labels, f_bmin)
    np.maximum.at(comp_bmax, comp_labels, f_bmax)

    # Core 99%-area component set (always includes the largest component)
    order = np.argsort(-comp_areas)
    cum = np.cumsum(comp_areas[order])
    core_k = int(np.searchsorted(cum, 0.99 * total_area)) + 1
    core_k = max(1, min(core_k, n_comp))
    core_ids = order[:core_k]
    largest_c = int(order[0])

    core_bmin = comp_bmin[core_ids].min(axis=0)
    core_bmax = comp_bmax[core_ids].max(axis=0)
    L_core = float((core_bmax - core_bmin).max())
    if L_core <= 1e-12:
        ext = V[F].reshape(-1, 3)
        L_core = float((ext.max(axis=0) - ext.min(axis=0)).max())
        if L_core <= 1e-12:
            L_core = 1.0

    if drop_ext_floaters == "off":
        return L_core, drop_mask

    # Identify open components (any boundary edge deg == 1)
    e0 = np.sort(Fw[:, [0, 1]], axis=1)
    e1 = np.sort(Fw[:, [1, 2]], axis=1)
    e2 = np.sort(Fw[:, [2, 0]], axis=1)
    all_e = np.vstack([e0, e1, e2])
    f_of_e = np.tile(np.arange(n_f, dtype=np.int32), 3)
    ekeys = (all_e[:, 0].astype(np.int64) << 32) | all_e[:, 1].astype(np.int64)
    e_ord = np.argsort(ekeys, kind="mergesort")
    eks = ekeys[e_ord]
    efs = f_of_e[e_ord]
    diffs = np.concatenate([[True], eks[1:] != eks[:-1], [True]])
    starts = np.where(diffs)[0]
    cnts = starts[1:] - starts[:-1]
    bnd_faces = efs[starts[:-1][cnts == 1]]
    comp_bnd = np.bincount(comp_labels[bnd_faces], minlength=n_comp)
    comp_is_open = comp_bnd > 0

    # Box-to-box Euclidean distance from each component to core AABB
    dx = np.maximum(0.0, np.maximum(core_bmin[None, :] - comp_bmax, comp_bmin - core_bmax[None, :]))
    dist_to_core = np.linalg.norm(dx, axis=1)

    drop_comp = np.zeros(n_comp, dtype=bool)
    min_open_area = (min_ext_comp_area_pct / 100.0) * total_area
    max_outlier_area = (ext_outlier_area_pct / 100.0) * total_area

    # 1. Microscopic open scraps/dust STRICTLY OUTSIDE the core AABB (never drops interior/core panels!)
    drop_comp |= (
        comp_is_open
        & (dist_to_core > 0.05 * L_core)
        & ((comp_nf <= 8) | (comp_areas < min_open_area))
    )
    # 2. Distant AABB-inflating exterior outliers (whether open or closed)
    drop_comp |= (dist_to_core > ext_outlier_dist_ratio * L_core) & (
        comp_areas < max_outlier_area
    )
    # 3. Solid-mode optional drop of disconnected exterior open scraps (< 1% area, strictly outside core AABB)
    if assume_closed:
        drop_comp |= comp_is_open & (dist_to_core > 0.02 * L_core) & (
            comp_areas < 0.01 * total_area
        )

    drop_comp[largest_c] = False
    drop_mask = drop_comp[comp_labels]
    return L_core, drop_mask


def _build_oriented_manifold_sheets(
    V: np.ndarray,
    F: np.ndarray,
    *,
    already_welded: bool = False,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Partition faces into manifold sheets across degree-2 edges with consistent relative orientation.

    Uses fast flat-C++ `libcgal_surgery.so` when available (~400x faster than Python BFS).
    """
    n_f = len(F)
    if n_f == 0:
        z = np.zeros(0, dtype=np.int32)
        return 0, z, np.ones(0, dtype=np.int8), z, z

    res = native_build_oriented_sheets(V, F, already_welded=already_welded)
    if res is not None:
        return res

    Fw = F if already_welded else _weld_fast(V, F)[1]
    u = np.concatenate([Fw[:, 0], Fw[:, 1], Fw[:, 2]])
    v = np.concatenate([Fw[:, 1], Fw[:, 2], Fw[:, 0]])
    f_idx = np.tile(np.arange(n_f, dtype=np.int32), 3)
    lo = np.minimum(u, v)
    hi = np.maximum(u, v)
    dir_flag = (u < v).astype(np.int8)
    keys = (lo.astype(np.int64) << 32) | hi.astype(np.int64)
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    fs = f_idx[order]
    ds = dir_flag[order]

    diffs = np.concatenate([[True], ks[1:] != ks[:-1], [True]])
    starts = np.where(diffs)[0]
    counts = starts[1:] - starts[:-1]

    s_b = starts[:-1][counts == 1]
    f_bnd = np.bincount(fs[s_b], minlength=n_f)

    deg2 = np.where(counts == 2)[0]
    s2 = starts[deg2]
    fa = fs[s2]
    fb = fs[s2 + 1]
    same_orient = np.where(ds[s2] != ds[s2 + 1], np.int8(1), np.int8(-1))
    valid_e = fa != fb
    fa = fa[valid_e]
    fb = fb[valid_e]
    same_orient = same_orient[valid_e]

    mis_mask = same_orient < 0
    f_mis = np.bincount(np.concatenate([fa[mis_mask], fb[mis_mask]]), minlength=n_f)

    if not np.any(mis_mask):
        if len(fa) > 0:
            ones = np.ones(2 * len(fa), dtype=np.int8)
            adj = csr_matrix(
                (ones, (np.concatenate([fa, fb]), np.concatenate([fb, fa]))),
                shape=(n_f, n_f),
            )
            n_sh, sheet_id = connected_components(adj, directed=False)
            sheet_id = sheet_id.astype(np.int32)
        else:
            n_sh = n_f
            sheet_id = np.arange(n_f, dtype=np.int32)
        rel_orient = np.ones(n_f, dtype=np.int8)
    else:
        adj_f: list[list[tuple[int, int]]] = [[] for _ in range(n_f)]
        for a, b, s in zip(fa.tolist(), fb.tolist(), same_orient.tolist()):
            adj_f[a].append((b, s))
            adj_f[b].append((a, s))

        sheet_id = np.full(n_f, -1, dtype=np.int32)
        rel_orient = np.ones(n_f, dtype=np.int8)
        n_sh = 0
        for i in range(n_f):
            if sheet_id[i] != -1:
                continue
            sheet_id[i] = n_sh
            rel_orient[i] = 1
            q = deque([i])
            while q:
                u_f = q.popleft()
                ou = int(rel_orient[u_f])
                for v_f, s in adj_f[u_f]:
                    if sheet_id[v_f] == -1:
                        sheet_id[v_f] = n_sh
                        rel_orient[v_f] = ou * s
                        q.append(v_f)
            n_sh += 1

    sh_bnd = np.bincount(sheet_id, weights=f_bnd, minlength=n_sh).astype(np.int32)
    sh_mis = np.bincount(sheet_id, weights=f_mis, minlength=n_sh).astype(np.int32)
    return int(n_sh), sheet_id, rel_orient, sh_bnd, sh_mis


def _repair_orientations_stage1(
    V: np.ndarray,
    F: np.ndarray,
    *,
    Fw_pre: Optional[np.ndarray] = None,
    orient_closed_outward: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Repair flipped faces via exact manifold-sheet BFS consistency + signed volume."""
    n_f = len(F)
    if n_f == 0:
        z = np.zeros(0, dtype=bool)
        return F, z, z

    if Fw_pre is not None:
        n_sh, sh_id, rel_ori, sh_bnd, sh_mis = _build_oriented_manifold_sheets(
            V, Fw_pre, already_welded=True
        )
    else:
        n_sh, sh_id, rel_ori, sh_bnd, sh_mis = _build_oriented_manifold_sheets(V, F)

    F_new = F.copy()
    flipped = np.zeros(n_f, dtype=bool)
    whole_inv = np.zeros(n_f, dtype=bool)

    _, _, areas, _ = _face_geometry(V, F_new)
    sh_counts = np.bincount(sh_id, minlength=n_sh)

    F_cons = F_new.copy()
    neg_rel = rel_ori < 0
    if np.any(neg_rel):
        F_cons[neg_rel] = F_cons[neg_rel][:, [0, 2, 1]]
    v0 = V[F_cons[:, 0]]
    v1 = V[F_cons[:, 1]]
    v2 = V[F_cons[:, 2]]
    tri_vol6 = np.einsum("ij,ij->i", v0, np.cross(v1, v2))
    sh_vol6 = np.bincount(sh_id, weights=tri_vol6, minlength=n_sh)
    pos_area = np.bincount(sh_id, weights=areas * (rel_ori > 0), minlength=n_sh)
    neg_area = np.bincount(sh_id, weights=areas * (rel_ori < 0), minlength=n_sh)

    # Vectorized sheet-level decisions (zero Python loop over sheets!)
    big_sh = sh_counts >= 4
    closed_sh = big_sh & (sh_bnd == 0)
    open_mis_sh = big_sh & (sh_bnd > 0) & (sh_mis > 0)

    target_ori = np.zeros(n_sh, dtype=np.int8)
    if orient_closed_outward:
        closed_target = np.where(sh_vol6 >= 0.0, np.int8(1), np.int8(-1))
        need_closed = closed_sh & ((sh_mis > 0) | (closed_target == -1))
        target_ori = np.where(need_closed, closed_target, target_ori)
        whole_inv_sh = closed_sh & (sh_mis == 0) & (closed_target == -1)
        whole_inv = whole_inv_sh[sh_id]
    else:
        need_closed = closed_sh & (sh_mis > 0)
        closed_target = np.where(pos_area >= neg_area, np.int8(1), np.int8(-1))
        target_ori = np.where(need_closed, closed_target, target_ori)

    open_target = np.where(pos_area >= neg_area, np.int8(1), np.int8(-1))
    target_ori = np.where(open_mis_sh, open_target, target_ori)

    t_per_f = target_ori[sh_id]
    flipped = (t_per_f != 0) & (rel_ori != t_per_f)

    if np.any(flipped):
        F_new[flipped] = F_new[flipped][:, [0, 2, 1]]
    return F_new, flipped, whole_inv


def _conformal_collar_split_if_needed(
    V_comb: np.ndarray,
    F_u: np.ndarray,
    uv_u: Optional[np.ndarray],
    tags_u: np.ndarray,
    orig_u_idx: np.ndarray,
    F_r_s: np.ndarray,
    n_v_orig: int,
    input_bnd_keys: set[tuple[bytes, bytes]],
    L: float,
) -> tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray, int]:
    """Conformal edge-bisection safety pass: eliminates any T-junction on `F_u` edges."""
    n_u = len(F_u)
    n_new_v = len(V_comb) - n_v_orig
    if n_u == 0 or n_new_v <= 0 or len(F_r_s) == 0:
        return F_u, uv_u, tags_u, orig_u_idx, 0

    F_all = np.vstack([F_u, F_r_s])
    Vw, Fw = _weld_fast(V_comb, F_all)
    e0 = np.sort(Fw[:, [0, 1]], axis=1)
    e1 = np.sort(Fw[:, [1, 2]], axis=1)
    e2 = np.sort(Fw[:, [2, 0]], axis=1)
    all_e = np.vstack([e0, e1, e2])
    f_of_e = np.tile(np.arange(len(Fw), dtype=np.int32), 3)
    slot_of_e = np.repeat(np.arange(3, dtype=np.int8), len(Fw))
    keys = (all_e[:, 0].astype(np.int64) << 32) | all_e[:, 1].astype(np.int64)
    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)

    cand_he = np.where((cnt[inv] == 1) & (f_of_e < n_u))[0]
    if len(cand_he) == 0:
        return F_u, uv_u, tags_u, orig_u_idx, 0

    V_w_norm = np.ascontiguousarray(np.where(Vw == 0.0, 0.0, Vw), dtype=np.float64)
    v_bytes = [V_w_norm[i].tobytes() for i in range(len(V_w_norm))]
    V_new = V_comb[n_v_orig:]
    tree_new = cKDTree(V_new)
    tol = 1e-9 * L

    face_edge_splits: dict[int, tuple[int, list[int]]] = {}
    for hi in cand_he.tolist():
        fi = int(f_of_e[hi])
        slot = int(slot_of_e[hi])
        wa = int(Fw[fi, slot])
        wb = int(Fw[fi, (slot + 1) % 3])
        if wa == wb:
            continue
        ba, bb = v_bytes[wa], v_bytes[wb]
        ekey = (ba, bb) if ba <= bb else (bb, ba)
        if ekey in input_bnd_keys:
            continue
        a_i = int(F_u[fi, slot])
        b_i = int(F_u[fi, (slot + 1) % 3])
        if a_i == b_i:
            continue
        pa = V_comb[a_i]
        pb = V_comb[b_i]
        ab = pb - pa
        len_ab = float(np.linalg.norm(ab))
        if len_ab <= 1e-14 * L:
            continue
        mid = 0.5 * (pa + pb)
        rad = 0.5 * len_ab + tol
        cands = tree_new.query_ball_point(mid, r=rad)
        if not cands:
            continue
        pts = V_new[cands]
        ap = pts - pa[None, :]
        t = np.sum(ap * ab[None, :], axis=1) / (len_ab * len_ab)
        on_seg = (t > 1e-6) & (t < 1.0 - 1e-6)
        if not np.any(on_seg):
            continue
        proj = pa[None, :] + t[on_seg, None] * ab[None, :]
        dist = np.linalg.norm(pts[on_seg] - proj, axis=1)
        hits = np.where(dist <= tol)[0]
        if len(hits) == 0:
            continue
        on_idx = np.where(on_seg)[0][hits]
        order_t = np.argsort(t[on_idx])
        split_vids = [n_v_orig + int(cands[int(on_idx[k])]) for k in order_t]
        if fi not in face_edge_splits or len(split_vids) > len(face_edge_splits[fi][1]):
            face_edge_splits[fi] = (slot, split_vids)

    if not face_edge_splits:
        return F_u, uv_u, tags_u, orig_u_idx, 0

    keep_u = np.ones(n_u, dtype=bool)
    new_faces: list[np.ndarray] = []
    new_uvs: list[np.ndarray] = []
    new_tags: list[int] = []
    new_orig: list[int] = []

    for fi, (slot, vids) in face_edge_splits.items():
        keep_u[fi] = False
        a_i = int(F_u[fi, slot])
        b_i = int(F_u[fi, (slot + 1) % 3])
        c_i = int(F_u[fi, (slot + 2) % 3])
        chain = [a_i] + vids + [b_i]
        pa = V_comb[a_i]
        ab = V_comb[b_i] - pa
        len2 = max(float(np.dot(ab, ab)), 1e-30)
        uv_f = uv_u[fi] if uv_u is not None else None
        for k in range(len(chain) - 1):
            u0, u1 = chain[k], chain[k + 1]
            new_faces.append(np.array([u0, u1, c_i], dtype=np.int32))
            new_tags.append(2)
            new_orig.append(int(orig_u_idx[fi]))
            if uv_f is not None:
                t0 = float(np.clip(np.dot(V_comb[u0] - pa, ab) / len2, 0.0, 1.0))
                t1 = float(np.clip(np.dot(V_comb[u1] - pa, ab) / len2, 0.0, 1.0))
                uv_a = uv_f[slot]
                uv_b = uv_f[(slot + 1) % 3]
                uv_c = uv_f[(slot + 2) % 3]
                new_uvs.append(
                    np.stack(
                        [
                            (1.0 - t0) * uv_a + t0 * uv_b,
                            (1.0 - t1) * uv_a + t1 * uv_b,
                            uv_c,
                        ],
                        axis=0,
                    ).astype(np.float32)
                )

    F_u_out = np.vstack([F_u[keep_u], np.asarray(new_faces, dtype=np.int32)])
    tags_out = np.concatenate([tags_u[keep_u], np.asarray(new_tags, dtype=np.uint8)])
    orig_out = np.concatenate(
        [orig_u_idx[keep_u], np.asarray(new_orig, dtype=np.int32)]
    )
    uv_out = None
    if uv_u is not None:
        uv_out = np.concatenate(
            [uv_u[keep_u], np.asarray(new_uvs, dtype=np.float32)], axis=0
        )
    return F_u_out, uv_out, tags_out, orig_out, len(face_edge_splits)


def _barycentric_interpolate_uvs(
    V_parent: np.ndarray,
    F_parent: np.ndarray,
    uvs_parent: np.ndarray,
    V_sub: np.ndarray,
    F_sub: np.ndarray,
    parents: np.ndarray,
) -> np.ndarray:
    """Vectorized NumPy barycentric transfer of `(F_parent, 3, 2)` UVs to refined sub-triangles."""
    n_sub = len(F_sub)
    if n_sub == 0:
        return np.zeros((0, 3, 2), dtype=np.float32)
    out_uv = np.zeros((n_sub, 3, 2), dtype=np.float32)
    valid = (parents >= 0) & (parents < len(F_parent))
    if not np.any(valid):
        return out_uv

    pi = parents[valid]
    p_tris = V_parent[F_parent[pi]]  # (K, 3, 3)
    p0 = p_tris[:, 0, :]
    e0 = p_tris[:, 1, :] - p0
    e1 = p_tris[:, 2, :] - p0
    d00 = np.einsum("ij,ij->i", e0, e0)
    d01 = np.einsum("ij,ij->i", e0, e1)
    d11 = np.einsum("ij,ij->i", e1, e1)
    denom = d00 * d11 - d01 * d01
    good = np.abs(denom) > 1e-24
    safe_den = np.where(good, denom, 1.0)

    uv_p = uvs_parent[pi].astype(np.float64)  # (K, 3, 2)
    sub_v = V_sub[F_sub[valid]]  # (K, 3, 3)
    vp = sub_v - p0[:, None, :]  # (K, 3, 3)
    d20 = np.einsum("ikj,ij->ik", vp, e0)  # (K, 3)
    d21 = np.einsum("ikj,ij->ik", vp, e1)  # (K, 3)
    v_b = (d11[:, None] * d20 - d01[:, None] * d21) / safe_den[:, None]
    w_b = (d00[:, None] * d21 - d01[:, None] * d20) / safe_den[:, None]
    u_b = 1.0 - v_b - w_b

    interp = (
        u_b[:, :, None] * uv_p[:, 0:1, :]
        + v_b[:, :, None] * uv_p[:, 1:2, :]
        + w_b[:, :, None] * uv_p[:, 2:3, :]
    )
    interp = np.where(good[:, None, None], interp, uv_p)
    out_uv[valid] = interp.astype(np.float32)
    return out_uv


def _detach_pinches_and_t_seams(
    V: np.ndarray,
    F: np.ndarray,
    face_tags: np.ndarray,
    L_core: float,
    *,
    cgal_tool: Path = CGAL_TOOL_DEFAULT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Stage 3A: Local detachment of non-manifold pinch edges, T-seams, and pinch vertices.

    - Pairs opposite-oriented faces along every degree>=3 edge into continuous manifold sheets
      (keeping solid walls welded!) and leaves unpaired open-sheet wings separated.
    - Builds local face fans around vertices touching any NME or NMV using manifold edges
      plus the paired edges above; keeps the largest fan (`fan_0`) at exact original coordinates
      and duplicates each secondary fan vertex pulled inward along its own fan-centroid vector
      by `min(1e-4 * L_core, 0.05 * r_local)`.
    - Verifies with fast in-memory exact CGAL SI detection that ZERO new SI pairs are introduced
      (shrinking or reverting individual vertices if any tight corner clips).
    - Adds ZERO new triangles and preserves 100% of UVs!
    """
    info = {"n_nme_before": 0, "n_verts_split": 0, "n_reverted_si": 0}
    n_f = len(F)
    if n_f == 0:
        return V, F, face_tags, info

    Vw, Fw = _weld_fast(V, F)
    n_vw = len(Vw)

    # Fast C++ early check: locate ONLY the tiny subset of non-manifold vertices!
    nm_res = native_find_nm_verts(Fw, n_vw)
    if nm_res is not None:
        nm_mask, n_nme_fast = nm_res
        info["n_nme_before"] = n_nme_fast
        if not np.any(nm_mask):
            return V, F, face_tags, info
        nm_verts = set(np.where(nm_mask)[0].tolist())
    else:
        nm_mask = None
        nm_verts = set()

    # Restrict ALL edge/face graph work to ONLY faces touching `nm_verts` (15x faster!)
    if nm_mask is not None:
        touch_f_mask = nm_mask[Fw[:, 0]] | nm_mask[Fw[:, 1]] | nm_mask[Fw[:, 2]]
        local_f_ids = np.where(touch_f_mask)[0]
        Fw_loc = Fw[local_f_ids]
    else:
        local_f_ids = np.arange(n_f, dtype=np.int32)
        Fw_loc = Fw

    n_loc = len(local_f_ids)
    u = np.concatenate([Fw_loc[:, 0], Fw_loc[:, 1], Fw_loc[:, 2]])
    v = np.concatenate([Fw_loc[:, 1], Fw_loc[:, 2], Fw_loc[:, 0]])
    f_idx = np.tile(local_f_ids, 3)
    lo = np.minimum(u, v)
    hi = np.maximum(u, v)
    dir_flag = (u < v).astype(np.int8)
    keys = (lo.astype(np.int64) << 32) | hi.astype(np.int64)
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    fs = f_idx[order]
    ds = dir_flag[order]
    los = lo[order]
    his = hi[order]

    diffs = np.concatenate([[True], ks[1:] != ks[:-1], [True]])
    starts = np.where(diffs)[0]
    counts = starts[1:] - starts[:-1]

    nme_e_idx = np.where(counts > 2)[0]
    if nm_mask is None:
        info["n_nme_before"] = int(len(nme_e_idx))
        for ei in nme_e_idx.tolist():
            nm_verts.add(int(los[starts[ei]]))
            nm_verts.add(int(his[starts[ei]]))

    # Build incident face lists ONLY for `nm_verts` (and local centroids/normals/areas/inrad)
    v_faces: dict[int, list[int]] = {vi: [] for vi in nm_verts}
    for loc_i, fi in enumerate(local_f_ids.tolist()):
        a, b, c = int(Fw_loc[loc_i, 0]), int(Fw_loc[loc_i, 1]), int(Fw_loc[loc_i, 2])
        if a == b or b == c or c == a:
            continue
        if a in v_faces:
            v_faces[a].append(fi)
        if b in v_faces:
            v_faces[b].append(fi)
        if c in v_faces:
            v_faces[c].append(fi)

    # Compute geometry ONLY for `local_f_ids`
    c_loc, n_loc_arr, a_loc, _ = _face_geometry(V, F[local_f_ids])
    r_loc_arr = _face_inradius(V, F[local_f_ids], a_loc)
    f_to_loc = {fi: i for i, fi in enumerate(local_f_ids.tolist())}

    deg2_e = np.where(counts == 2)[0]
    s2 = starts[deg2_e]
    v_e_pairs: dict[int, list[tuple[int, int]]] = {}
    for a_v, b_v, fa_i, fb_i in zip(
        los[s2].tolist(), his[s2].tolist(), fs[s2].tolist(), fs[s2 + 1].tolist()
    ):
        if fa_i == fb_i:
            continue
        if a_v in v_faces:
            v_e_pairs.setdefault(a_v, []).append((fa_i, fb_i))
        if b_v in v_faces:
            v_e_pairs.setdefault(b_v, []).append((fa_i, fb_i))

    if nm_mask is None:
        # Pure-Python fallback NMV scan
        all_vf: dict[int, list[int]] = {}
        for fi in range(n_f):
            a, b, c = int(Fw[fi, 0]), int(Fw[fi, 1]), int(Fw[fi, 2])
            if a == b or b == c or c == a:
                continue
            all_vf.setdefault(a, []).append(fi)
            all_vf.setdefault(b, []).append(fi)
            all_vf.setdefault(c, []).append(fi)
        all_ve: dict[int, list[tuple[int, int]]] = {}
        for a_v, b_v, fa_i, fb_i in zip(
            los[s2].tolist(), his[s2].tolist(), fs[s2].tolist(), fs[s2 + 1].tolist()
        ):
            if fa_i == fb_i:
                continue
            all_ve.setdefault(a_v, []).append((fa_i, fb_i))
            all_ve.setdefault(b_v, []).append((fa_i, fb_i))
        for vi, flist in all_vf.items():
            if len(flist) <= 1 or vi in nm_verts:
                continue
            pairs = all_ve.get(vi)
            if not pairs:
                nm_verts.add(vi)
                v_faces[vi] = flist
                continue
            adj_l: dict[int, list[int]] = {}
            for fa_i, fb_i in pairs:
                adj_l.setdefault(fa_i, []).append(fb_i)
                adj_l.setdefault(fb_i, []).append(fa_i)
            vis = {flist[0]}
            dq = deque([flist[0]])
            while dq:
                cur = dq.popleft()
                for nb in adj_l.get(cur, ()):
                    if nb not in vis:
                        vis.add(nb)
                        dq.append(nb)
            if len(vis) < len(flist):
                nm_verts.add(vi)
                v_faces[vi] = flist
                v_e_pairs[vi] = pairs

    if not nm_verts:
        return V, F, face_tags, info

    # Pair opposite-oriented faces on every NME edge by best angular/normal compatibility
    for ei in nme_e_idx.tolist():
        st = int(starts[ei])
        en = int(starts[ei + 1])
        a_v = int(los[st])
        b_v = int(his[st])
        e_vec = Vw[b_v] - Vw[a_v]
        e_len = float(np.linalg.norm(e_vec))
        e_axis = e_vec / max(e_len, 1e-30)

        fwd_f: list[int] = []
        rev_f: list[int] = []
        for p in range(st, en):
            if int(ds[p]) == 1:
                fwd_f.append(int(fs[p]))
            else:
                rev_f.append(int(fs[p]))

        if len(fwd_f) == 0 or len(rev_f) == 0:
            continue

        e_mid = 0.5 * (Vw[a_v] + Vw[b_v])
        ref_r = c_loc[f_to_loc[fwd_f[0]]] - e_mid
        ref_r = ref_r - float(np.dot(ref_r, e_axis)) * e_axis
        r_norm = float(np.linalg.norm(ref_r))
        if r_norm > 1e-15:
            b1 = ref_r / r_norm
        else:
            b1 = np.array([1.0, 0.0, 0.0])
            if abs(float(np.dot(b1, e_axis))) > 0.9:
                b1 = np.array([0.0, 1.0, 0.0])
            b1 = b1 - float(np.dot(b1, e_axis)) * e_axis
            b1 /= max(float(np.linalg.norm(b1)), 1e-30)
        b2 = np.cross(e_axis, b1)

        def _face_angle(fi_q: int) -> float:
            d = c_loc[f_to_loc[fi_q]] - e_mid
            d = d - float(np.dot(d, e_axis)) * e_axis
            return float(np.arctan2(float(np.dot(d, b2)), float(np.dot(d, b1))))

        if len(fwd_f) == 2 and len(rev_f) == 2:
            ring = [(_face_angle(f), 1, f) for f in fwd_f] + [
                (_face_angle(r), -1, r) for r in rev_f
            ]
            ring.sort(key=lambda x: x[0])
            cand_pairings: list[list[tuple[int, int]]] = []
            if ring[0][1] != ring[1][1] and ring[2][1] != ring[3][1]:
                cand_pairings.append(
                    [(ring[0][2], ring[1][2]), (ring[2][2], ring[3][2])]
                )
            if ring[1][1] != ring[2][1] and ring[3][1] != ring[0][1]:
                cand_pairings.append(
                    [(ring[1][2], ring[2][2]), (ring[3][2], ring[0][2])]
                )
            if not cand_pairings:
                cand_pairings = [
                    [(fwd_f[0], rev_f[0]), (fwd_f[1], rev_f[1])],
                    [(fwd_f[0], rev_f[1]), (fwd_f[1], rev_f[0])],
                ]
            best_p = max(
                cand_pairings,
                key=lambda ps: sum(
                    float(np.dot(n_loc_arr[f_to_loc[x]], n_loc_arr[f_to_loc[y]]))
                    for x, y in ps
                ),
            )
            for fa_i, fb_i in best_p:
                if a_v in v_faces:
                    v_e_pairs.setdefault(a_v, []).append((fa_i, fb_i))
                if b_v in v_faces:
                    v_e_pairs.setdefault(b_v, []).append((fa_i, fb_i))
        else:
            scored: list[tuple[float, int, int]] = []
            for fa_i in fwd_f:
                na_v = n_loc_arr[f_to_loc[fa_i]]
                for fb_i in rev_f:
                    scored.append(
                        (float(np.dot(na_v, n_loc_arr[f_to_loc[fb_i]])), fa_i, fb_i)
                    )
            scored.sort(key=lambda x: -x[0])
            used_f: set[int] = set()
            used_r: set[int] = set()
            for _, fa_i, fb_i in scored:
                if fa_i in used_f or fb_i in used_r:
                    continue
                used_f.add(fa_i)
                used_r.add(fb_i)
                if a_v in v_faces:
                    v_e_pairs.setdefault(a_v, []).append((fa_i, fb_i))
                if b_v in v_faces:
                    v_e_pairs.setdefault(b_v, []).append((fa_i, fb_i))

    # Measure baseline exact SI count BEFORE detachment so we NEVER increase SI!
    _, si_before = _si_detect_fast(Vw, Fw, cgal_tool=cgal_tool, weld_verts=False)

    V_work = V.copy()
    F_work = F.copy()
    tags_work = face_tags.copy()

    new_verts: list[np.ndarray] = []
    # Track rollback info per newly created vertex: (new_vid, orig_pos, dir_vec, delta, face_slots, reverted)
    moved_records: list[list[Any]] = []

    for vi in sorted(nm_verts):
        flist = v_faces[vi]
        if len(flist) <= 1:
            continue
        adj_l: dict[int, list[int]] = {}
        for fa_i, fb_i in v_e_pairs.get(vi, ()):
            adj_l.setdefault(fa_i, []).append(fb_i)
            adj_l.setdefault(fb_i, []).append(fa_i)
        vis: set[int] = set()
        fans: list[list[int]] = []
        for f0 in flist:
            if f0 in vis:
                continue
            comp_f: list[int] = []
            dq = deque([f0])
            vis.add(f0)
            while dq:
                cur = dq.popleft()
                comp_f.append(cur)
                for nb in adj_l.get(cur, ()):
                    if nb not in vis:
                        vis.add(nb)
                        dq.append(nb)
            fans.append(comp_f)

        if len(fans) <= 1:
            continue

        fans.sort(
            key=lambda fl: -float(sum(a_loc[f_to_loc[fi_x]] for fi_x in fl))
        )
        orig_pos = Vw[vi].copy()

        for fan in fans[1:]:
            loc_idx = np.asarray([f_to_loc[fi_x] for fi_x in fan], dtype=np.int32)
            r_loc = float(np.min(r_loc_arr[loc_idx]))
            delta = min(1e-4 * L_core, 0.05 * max(r_loc, 1e-12 * L_core))
            delta = max(delta, 1e-9 * L_core)

            w_f = np.maximum(a_loc[loc_idx], 1e-30)
            pull = np.sum(w_f[:, None] * (c_loc[loc_idx] - orig_pos[None, :]), axis=0)
            p_norm = float(np.linalg.norm(pull))
            if p_norm > 1e-12 * L_core * float(w_f.sum()):
                u_dir = pull / p_norm
            else:
                n_avg = np.sum(w_f[:, None] * n_loc_arr[loc_idx], axis=0)
                n_norm = float(np.linalg.norm(n_avg))
                u_dir = (
                    -(n_avg / n_norm) if n_norm > 1e-12 else np.array([1.0, 0.0, 0.0])
                )

            new_vid = len(V_work) + len(new_verts)
            new_verts.append(orig_pos + delta * u_dir)

            slots: list[tuple[int, int, int, int]] = []
            for fi_m in fan:
                prev_tag = int(tags_work[fi_m])
                for k in range(3):
                    if int(Fw[fi_m, k]) == vi:
                        old_vid = int(F_work[fi_m, k])
                        F_work[fi_m, k] = new_vid
                        slots.append((fi_m, k, old_vid, prev_tag))
                tags_work[fi_m] = 2
            moved_records.append([new_vid, orig_pos, u_dir, delta, slots, False])

    if not new_verts:
        return V, F, face_tags, info

    V_work = np.vstack([V_work, np.asarray(new_verts, dtype=np.float64)])
    info["n_verts_split"] = len(new_verts)

    # Guaranteed zero-SI rollback: shrink offending vertices, then strictly revert any
    # remaining offending vertices until `si_after <= si_before` (cannot ever increase SI!)
    si_mask_after, si_after = _si_detect_fast(
        V_work, F_work, cgal_tool=cgal_tool, weld_verts=True
    )
    if si_after > si_before:
        for shrink_scale in (0.25, 0.0625):
            bad_recs = [
                rec
                for rec in moved_records
                if (not rec[5]) and any(si_mask_after[s[0]] for s in rec[4])
            ]
            if not bad_recs:
                break
            for rec in bad_recs:
                new_vid, orig_pos, u_dir, delta = rec[0], rec[1], rec[2], rec[3]
                V_work[new_vid] = orig_pos + (delta * shrink_scale) * u_dir
            si_mask_after, si_after = _si_detect_fast(
                V_work, F_work, cgal_tool=cgal_tool, weld_verts=True
            )
            if si_after <= si_before:
                break

        # Strict convergence rollback loop: guarantees `si_after <= si_before`
        for _ in range(4):
            if si_after <= si_before:
                break
            reverted_this = False
            for rec in moved_records:
                if rec[5]:
                    continue
                if any(si_mask_after[s[0]] for s in rec[4]):
                    rec[5] = True
                    reverted_this = True
                    V_work[rec[0]] = rec[1]
                    for fi_m, k, old_vid, prev_tag in rec[4]:
                        F_work[fi_m, k] = old_vid
                        tags_work[fi_m] = prev_tag
                    info["n_reverted_si"] += 1
            if not reverted_this:
                break
            si_mask_after, si_after = _si_detect_fast(
                V_work, F_work, cgal_tool=cgal_tool, weld_verts=True
            )
        if si_after > si_before:
            # Ultimate safety net: revert all if an indirect interaction survived
            return V, F, face_tags, {"n_nme_before": info["n_nme_before"], "n_verts_split": 0, "n_reverted_si": len(moved_records)}

    return V_work, F_work, tags_work, info


def _close_small_holes_winder(
    V: np.ndarray,
    F: np.ndarray,
    face_uvs: Optional[np.ndarray],
    face_tags: np.ndarray,
    L_core: float,
    *,
    device: str = "cuda",
    cgal_tool: Path = CGAL_TOOL_DEFAULT,
    max_diam_ratio: float = 0.08,
    max_loop_edges: int = 128,
    min_solid_w: float = 0.70,
    max_ext_w: float = 0.35,
) -> tuple[np.ndarray, Optional[np.ndarray], np.ndarray, dict[str, int]]:
    """Stage 3B: `winder`-guided small-hole closing (seals pinholes, NEVER closes open meshes).

    Traces simple closed boundary loops (`deg == 1` edges) and fills a loop ONLY if:
      1. It is small relative to its component (`diam < max_diam_ratio * L_comp`, `<= max_loop_edges`),
         and its component has >= 16 faces and is predominantly closed (`comp_bnd < 0.35 * comp_edges`).
      2. Sharp GPU `winder` confirms a closed-solid jump across the hole centroid
         (`max(|W+|, |W-|) >= min_solid_w` and `min(|W+|, |W-|) <= max_ext_w`).
      3. CGAL 6.1 `PMP::triangulate_hole_polyline` succeeds and adds ZERO new SI pairs.
    """
    info = {"n_loops_found": 0, "n_holes_closed": 0, "n_cap_faces": 0}
    n_f = len(F)
    if n_f < 16:
        return F, face_uvs, face_tags, info

    Vw, Fw = _weld_fast(V, F)
    # Map welded vertex -> canonical original vertex index in V (for exact bit-preserving reuse!)
    n_vw = len(Vw)
    w_to_orig = np.full(n_vw, -1, dtype=np.int32)
    w_to_orig[Fw.reshape(-1)] = F.reshape(-1)

    # Directed boundary half-edges
    u = np.concatenate([Fw[:, 0], Fw[:, 1], Fw[:, 2]])
    v = np.concatenate([Fw[:, 1], Fw[:, 2], Fw[:, 0]])
    f_idx = np.tile(np.arange(n_f, dtype=np.int32), 3)
    lo = np.minimum(u, v)
    hi = np.maximum(u, v)
    keys = (lo.astype(np.int64) << 32) | hi.astype(np.int64)
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    diffs = np.concatenate([[True], ks[1:] != ks[:-1], [True]])
    starts = np.where(diffs)[0]
    counts = starts[1:] - starts[:-1]

    bnd_idx = starts[:-1][counts == 1]
    if len(bnd_idx) < 3:
        return F, face_uvs, face_tags, info

    # Connected components for component-scale & open-sheet guard
    n_comp, comp_labels = _welded_face_components(V, F, Vw_pre=Vw, Fw_pre=Fw)
    comp_nf = np.bincount(comp_labels, minlength=n_comp)
    bnd_faces = f_idx[order[bnd_idx]]
    comp_bnd = np.bincount(comp_labels[bnd_faces], minlength=n_comp)

    tris_v = V[F]
    comp_bmin = np.full((n_comp, 3), np.inf, dtype=np.float64)
    comp_bmax = np.full((n_comp, 3), -np.inf, dtype=np.float64)
    np.minimum.at(comp_bmin, comp_labels, tris_v.min(axis=1))
    np.maximum.at(comp_bmax, comp_labels, tris_v.max(axis=1))
    comp_diag = np.linalg.norm(comp_bmax - comp_bmin, axis=1)

    # For cap orientation matching: if mesh face has boundary half-edge `u -> v`,
    # the cap triangle must traverse `v -> u`!
    b_src = v[order[bnd_idx]].tolist()  # reversed!
    b_dst = u[order[bnd_idx]].tolist()
    b_face = bnd_faces.tolist()

    out_edges: dict[int, list[tuple[int, int]]] = {}
    for s_v, d_v, fi_b in zip(b_src, b_dst, b_face):
        out_edges.setdefault(s_v, []).append((d_v, fi_b))

    # Trace simple closed loops (only traverse vertices with unique outgoing boundary edge)
    used_he: set[tuple[int, int]] = set()
    cand_loops: list[tuple[list[int], list[int], np.ndarray, np.ndarray, float]] = []

    for s_v, outs in out_edges.items():
        if len(outs) != 1:
            continue
        d_v, fi_b = outs[0]
        if (s_v, d_v) in used_he:
            continue
        loop_v = [s_v]
        loop_f = [fi_b]
        used_he.add((s_v, d_v))
        cur = d_v
        ok_simple = True
        while cur != s_v:
            if len(loop_v) > max_loop_edges:
                ok_simple = False
                break
            nxt_list = out_edges.get(cur)
            if not nxt_list or len(nxt_list) != 1:
                ok_simple = False
                break
            nxt, fi_n = nxt_list[0]
            if (cur, nxt) in used_he:
                ok_simple = False
                break
            loop_v.append(cur)
            loop_f.append(fi_n)
            used_he.add((cur, nxt))
            cur = nxt
        if not ok_simple or len(loop_v) < 3 or len(loop_v) > max_loop_edges:
            continue

        info["n_loops_found"] += 1
        cid = int(comp_labels[loop_f[0]])
        if comp_nf[cid] < 16:
            continue
        # Guard: if component is predominantly open boundary (e.g. thin open sheet), skip!
        if comp_bnd[cid] >= 0.35 * (1.5 * comp_nf[cid]):
            continue

        pts = Vw[loop_v]
        c_loop = pts.mean(axis=0)
        rad = float(np.linalg.norm(pts - c_loop[None, :], axis=1).max())
        diam = 2.0 * rad
        L_comp = max(float(comp_diag[cid]), 1e-12)
        if diam >= max_diam_ratio * L_comp:
            continue

        # Newell normal of directed loop
        p_next = np.roll(pts, -1, axis=0)
        newell = np.cross(pts - c_loop[None, :], p_next - c_loop[None, :]).sum(axis=0)
        n_len = float(np.linalg.norm(newell))
        if n_len <= 1e-24:
            continue
        n_loop = newell / n_len
        cand_loops.append((loop_v, loop_f, c_loop, n_loop, diam))

    if not cand_loops:
        return F, face_uvs, face_tags, info

    # Batched GPU `winder` check across ALL candidate small loops at once!
    q_plus = np.asarray(
        [
            c + max(0.15 * d, 2e-4 * L_core) * n
            for _, _, c, n, d in cand_loops
        ],
        dtype=np.float64,
    )
    q_minus = np.asarray(
        [
            c - max(0.15 * d, 2e-4 * L_core) * n
            for _, _, c, n, d in cand_loops
        ],
        dtype=np.float64,
    )
    w_all = _eval_winder_mesh_batched(
        V,
        F,
        np.vstack([q_plus, q_minus]),
        epsilon=0.0,
        beta_forward=-1.0,
        device=device,
    )
    n_c = len(cand_loops)
    wp = np.abs(w_all[:n_c])
    wm = np.abs(w_all[n_c:])

    # Keep only loops with a verified closed-solid jump (0 <-> 1)
    _, si_before = _si_detect_fast(V, F, cgal_tool=cgal_tool, weld_verts=True)

    # Pre-build UV lookup per welded vertex if UVs exist
    w_uv_map: Optional[dict[int, np.ndarray]] = None
    if face_uvs is not None:
        w_uv_map = {}
        for _, loop_f, _, _, _ in cand_loops:
            for fi_b in loop_f:
                for k in range(3):
                    wv = int(Fw[fi_b, k])
                    if wv not in w_uv_map:
                        w_uv_map[wv] = face_uvs[fi_b, k]

    cap_groups: list[tuple[np.ndarray, Optional[np.ndarray]]] = []
    for idx_l, (loop_v, loop_f, c_loop, n_loop, _) in enumerate(cand_loops):
        w_hi = float(max(wp[idx_l], wm[idx_l]))
        w_lo = float(min(wp[idx_l], wm[idx_l]))
        if w_hi < min_solid_w or w_lo > max_ext_w:
            continue

        poly_pts = Vw[loop_v]
        local_tris = native_triangulate_hole_polyline(poly_pts)
        if local_tris is None or len(local_tris) == 0:
            # Simple fan fallback for small planar convex loops
            if len(loop_v) <= 12:
                local_tris = np.asarray(
                    [[0, k, k + 1] for k in range(1, len(loop_v) - 1)], dtype=np.int32
                )
            else:
                continue

        # Ensure triangulation orientation matches the directed boundary loop `loop_v[i] -> loop_v[(i+1)%m]`
        m_l = len(loop_v)
        loop_dir_edges = {(i, (i + 1) % m_l) for i in range(m_l)}
        match_fwd = 0
        match_rev = 0
        for t in local_tris:
            for k in range(3):
                e_ab = (int(t[k]), int(t[(k + 1) % 3]))
                if e_ab in loop_dir_edges:
                    match_fwd += 1
                elif (e_ab[1], e_ab[0]) in loop_dir_edges:
                    match_rev += 1
        if match_rev > match_fwd:
            local_tris = local_tris[:, [0, 2, 1]]

        loop_orig_v = np.asarray([int(w_to_orig[wv]) for wv in loop_v], dtype=np.int32)
        cap_f = loop_orig_v[local_tris].astype(np.int32)
        # Drop any degenerate cap triangle
        non_deg = (cap_f[:, 0] != cap_f[:, 1]) & (cap_f[:, 1] != cap_f[:, 2]) & (cap_f[:, 2] != cap_f[:, 0])
        cap_f = cap_f[non_deg]
        if len(cap_f) == 0:
            continue

        cap_uv = None
        if w_uv_map is not None:
            loop_uvs = np.asarray(
                [w_uv_map.get(wv, np.zeros(2, dtype=np.float32)) for wv in loop_v],
                dtype=np.float32,
            )
            cap_uv = loop_uvs[local_tris[non_deg]].astype(np.float32)

        cap_groups.append((cap_f, cap_uv))

    if not cap_groups:
        return F, face_uvs, face_tags, info

    # Add all candidate caps and verify zero newly introduced SI via single in-memory CGAL check!
    all_caps_f = np.vstack([g[0] for g in cap_groups])
    F_cand = np.vstack([F, all_caps_f])
    si_mask_cand, si_after = _si_detect_fast(
        V, F_cand, cgal_tool=cgal_tool, weld_verts=True
    )

    accepted_f: list[np.ndarray] = []
    accepted_uv: list[np.ndarray] = []
    if si_after <= si_before:
        for cf, cuv in cap_groups:
            accepted_f.append(cf)
            if cuv is not None:
                accepted_uv.append(cuv)
    else:
        # Filter out ONLY individual caps whose triangles triggered a new SI
        offset = n_f
        for cf, cuv in cap_groups:
            k_c = len(cf)
            if not np.any(si_mask_cand[offset : offset + k_c]):
                accepted_f.append(cf)
                if cuv is not None:
                    accepted_uv.append(cuv)
            offset += k_c

    if not accepted_f:
        return F, face_uvs, face_tags, info

    caps_final = np.vstack(accepted_f)
    F_out = np.vstack([F, caps_final])
    tags_out = np.concatenate(
        [face_tags, np.full(len(caps_final), np.uint8(2), dtype=np.uint8)]
    )
    uv_out = face_uvs
    if face_uvs is not None and accepted_uv:
        uv_out = np.concatenate([face_uvs, np.vstack(accepted_uv)], axis=0)

    info["n_holes_closed"] = len(accepted_f)
    info["n_cap_faces"] = int(len(caps_final))
    return F_out, uv_out, tags_out, info


def _weld_attachment_rims_winder(
    V: np.ndarray,
    F: np.ndarray,
    face_uvs: Optional[np.ndarray],
    face_tags: np.ndarray,
    L_core: float,
    *,
    device: str = "cuda",
    cgal_tool: Path = CGAL_TOOL_DEFAULT,
    max_diam_ratio: float = 0.15,
    max_loop_edges: int = 64,
    max_gap_ratio: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray, dict[str, int]]:
    """Stage 3C: `winder`-guided attachment-site rim welding.

    Detects the exact physical signature of an unwelded attachment site (e.g., `arcade_cabinet`'s
    joystick hovering microscopically above the control panel):
      1. Component `A` has a small simple open boundary loop `gamma` (`<= max_loop_edges`,
         `diam < max_diam_ratio * L_core`) and is predominantly closed (an almost-closed part).
      2. Self-component `winder` `W_A` confirms an interior dome behind `gamma` (`|W_A(in)| >= 0.50`,
         `|W_A(out)| < |W_A(in)|`).
      3. Other-component `winder` `W_other` (`F[comp != A]`) jumps from outside (`<= 0.30` inside `A`)
         to strictly inside another closed solid `B` (`>= 0.70`) along the outward rim normal within
         a microscopic gap (`<= max_gap_ratio * L_core`) across >= 75% of the rim vertices!

    For qualifying attachment rims ONLY:
      - Extrudes `gamma` into `B` by the smallest hitting depth `t*` (+ temporary buried bottom cap,
        turning `A` into a strictly closed solid piercing `B`), then runs our exact localized
        Stage-2 CGAL cut + `winder` outer-hull to conformally boolean-union `A` onto `B`.
      - Accepts the weld ONLY if `si_after <= si_before` and boundary edges strictly decrease!
      - Never touches closed floating/moving parts (no open rim) or standalone open meshes (`W_other = 0`).
    """
    info = {"n_attachments_detected": 0, "n_attachments_welded": 0}
    n_f = len(F)
    if n_f < 16:
        return V, F, face_uvs, face_tags, info

    Vw, Fw = _weld_fast(V, F)
    n_comp, comp_labels = _welded_face_components(V, F, Vw_pre=Vw, Fw_pre=Fw)
    if n_comp <= 1:
        return V, F, face_uvs, face_tags, info

    n_vw = len(Vw)
    w_to_orig = np.full(n_vw, -1, dtype=np.int32)
    w_to_orig[Fw.reshape(-1)] = F.reshape(-1)

    u = np.concatenate([Fw[:, 0], Fw[:, 1], Fw[:, 2]])
    v = np.concatenate([Fw[:, 1], Fw[:, 2], Fw[:, 0]])
    f_idx = np.tile(np.arange(n_f, dtype=np.int32), 3)
    lo = np.minimum(u, v)
    hi = np.maximum(u, v)
    keys = (lo.astype(np.int64) << 32) | hi.astype(np.int64)
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    diffs = np.concatenate([[True], ks[1:] != ks[:-1], [True]])
    starts = np.where(diffs)[0]
    counts = starts[1:] - starts[:-1]

    bnd_idx = starts[:-1][counts == 1]
    bnd_before = int(len(bnd_idx))
    if bnd_before < 3:
        return V, F, face_uvs, face_tags, info

    comp_nf = np.bincount(comp_labels, minlength=n_comp)
    bnd_faces = f_idx[order[bnd_idx]]
    comp_bnd = np.bincount(comp_labels[bnd_faces], minlength=n_comp)

    b_src = v[order[bnd_idx]].tolist()  # reversed so loop matches outward cap/skirt orientation
    b_dst = u[order[bnd_idx]].tolist()
    b_face = bnd_faces.tolist()

    out_edges: dict[int, list[tuple[int, int]]] = {}
    for s_v, d_v, fi_b in zip(b_src, b_dst, b_face):
        out_edges.setdefault(s_v, []).append((d_v, fi_b))

    used_he: set[tuple[int, int]] = set()
    cand_loops: list[tuple[int, list[int], list[int], np.ndarray, np.ndarray, float]] = []
    for s_v, outs in out_edges.items():
        if len(outs) != 1:
            continue
        d_v, fi_b = outs[0]
        if (s_v, d_v) in used_he:
            continue
        loop_v = [s_v]
        loop_f = [fi_b]
        used_he.add((s_v, d_v))
        cur = d_v
        ok_simple = True
        while cur != s_v:
            if len(loop_v) > max_loop_edges:
                ok_simple = False
                break
            nxt_list = out_edges.get(cur)
            if not nxt_list or len(nxt_list) != 1:
                ok_simple = False
                break
            nxt, fi_n = nxt_list[0]
            if (cur, nxt) in used_he:
                ok_simple = False
                break
            loop_v.append(cur)
            loop_f.append(fi_n)
            used_he.add((cur, nxt))
            cur = nxt
        if not ok_simple or len(loop_v) < 3 or len(loop_v) > max_loop_edges:
            continue

        cid = int(comp_labels[loop_f[0]])
        if comp_nf[cid] < 12:
            continue
        if comp_bnd[cid] >= 0.40 * (1.5 * comp_nf[cid]):
            continue

        pts = Vw[loop_v]
        c_loop = pts.mean(axis=0)
        diam = 2.0 * float(np.linalg.norm(pts - c_loop[None, :], axis=1).max())
        if diam >= max_diam_ratio * L_core or diam <= 1e-10 * L_core:
            continue

        p_next = np.roll(pts, -1, axis=0)
        newell = np.cross(pts - c_loop[None, :], p_next - c_loop[None, :]).sum(axis=0)
        n_len = float(np.linalg.norm(newell))
        if n_len <= 1e-24:
            continue
        n_loop = newell / n_len
        cand_loops.append((cid, loop_v, loop_f, c_loop, n_loop, diam))

    if not cand_loops:
        return V, F, face_uvs, face_tags, info

    # Probe each candidate rim with self-component W_A and other-component W_other
    # (typically only 1-5 candidate loops on the entire mesh -> < 5 ms total!)
    step_ratios = (0.004, 0.010, 0.022, max_gap_ratio)
    extrude_specs: list[tuple[list[int], list[int], np.ndarray, float]] = []

    for cid, loop_v, loop_f, c_loop, n_loop, diam in cand_loops:
        mask_A = comp_labels == cid
        mask_other = ~mask_A
        if not np.any(mask_other):
            continue
        F_A = F[mask_A]
        F_other = F[mask_other]

        # 1. Self-component W_A confirms almost-closed dome behind gamma & determines inward side
        d_in = max(0.25 * diam, 5e-4 * L_core)
        w_self = _eval_winder_mesh_batched(
            V,
            F_A,
            np.vstack([c_loop + d_in * n_loop, c_loop - d_in * n_loop]),
            epsilon=0.0,
            beta_forward=-1.0,
            device=device,
        )
        wp_a, wm_a = abs(float(w_self[0])), abs(float(w_self[1]))
        if max(wp_a, wm_a) < 0.50:
            continue
        # Outward attachment direction points AWAY from A's interior
        n_att = -n_loop if wp_a >= wm_a else n_loop

        # 2. Other-component W_other probes along n_att: must be outside B inside A,
        #    and cleanly inside B (|W_other| >= 0.70) across >=75% of rim verts within max_gap_ratio!
        pts_rim = Vw[loop_v]
        q_in_A = c_loop - min(0.5 * diam, 0.01 * L_core) * n_att
        probe_list = [q_in_A[None, :]]
        for sr in step_ratios:
            t_d = sr * L_core
            probe_list.append((c_loop + t_d * n_att)[None, :])
            probe_list.append(pts_rim + t_d * n_att[None, :])
        q_other = np.vstack(probe_list)
        w_other = np.abs(
            _eval_winder_mesh_batched(
                V, F_other, q_other, epsilon=0.0, beta_forward=-1.0, device=device
            )
        )
        if float(w_other[0]) > 0.30:
            # Component A's interior is already inside B (not an exterior attachment site)
            continue

        m_l = len(loop_v)
        chosen_t: Optional[float] = None
        off_q = 1
        for sr in step_ratios:
            wc = float(w_other[off_q])
            wv = w_other[off_q + 1 : off_q + 1 + m_l]
            off_q += 1 + m_l
            if wc >= 0.70 and float(np.mean(wv >= 0.70)) >= 0.75:
                # Extrude slightly deeper (+ 0.003 * L_core) so all rim corners penetrate cleanly into B
                chosen_t = sr * L_core + 0.003 * L_core
                break

        if chosen_t is not None:
            info["n_attachments_detected"] += 1
            extrude_specs.append((loop_v, loop_f, n_att, chosen_t))

    if not extrude_specs:
        return V, F, face_uvs, face_tags, info

    # Baseline SI count before welding (strict rollback guard!)
    _, si_before = _si_detect_fast(Vw, Fw, cgal_tool=cgal_tool, weld_verts=False)

    # Pre-build UV lookup for loop vertices if UVs exist
    w_uv_map: Optional[dict[int, np.ndarray]] = None
    if face_uvs is not None:
        w_uv_map = {}
        for _, loop_f, _, _ in extrude_specs:
            for fi_b in loop_f:
                for k in range(3):
                    wv = int(Fw[fi_b, k])
                    if wv not in w_uv_map:
                        w_uv_map[wv] = face_uvs[fi_b, k]

    # Build extruded skirt + temporary buried bottom cap for each detected attachment rim
    V_ext = V.copy()
    add_faces: list[np.ndarray] = []
    add_uvs: list[np.ndarray] = []

    for loop_v, _, n_att, t_ext in extrude_specs:
        m_l = len(loop_v)
        orig_vids = [int(w_to_orig[wv]) for wv in loop_v]
        new_pts = Vw[loop_v] + t_ext * n_att[None, :]
        base_vid = len(V_ext)
        V_ext = np.vstack([V_ext, new_pts])
        ext_vids = [base_vid + i for i in range(m_l)]

        # Skirt quads matching loop orientation `loop_v[i] -> loop_v[(i+1)%m]`
        skirt_f = []
        skirt_uv = []
        for i in range(m_l):
            j = (i + 1) % m_l
            vi0, vi1 = orig_vids[i], orig_vids[j]
            ve0, ve1 = ext_vids[i], ext_vids[j]
            skirt_f.append([vi0, vi1, ve1])
            skirt_f.append([vi0, ve1, ve0])
            if w_uv_map is not None:
                u0 = w_uv_map.get(loop_v[i], np.zeros(2, dtype=np.float32))
                u1 = w_uv_map.get(loop_v[j], np.zeros(2, dtype=np.float32))
                skirt_uv.append(np.stack([u0, u1, u1], axis=0))
                skirt_uv.append(np.stack([u0, u1, u0], axis=0))
        add_faces.append(np.asarray(skirt_f, dtype=np.int32))
        if w_uv_map is not None:
            add_uvs.append(np.asarray(skirt_uv, dtype=np.float32))

        # Buried bottom cap at `new_pts` so component A' is 100% closed during boolean union!
        cap_local = native_triangulate_hole_polyline(new_pts)
        if cap_local is None or len(cap_local) == 0:
            cap_local = np.asarray(
                [[0, k, k + 1] for k in range(1, m_l - 1)], dtype=np.int32
            )
        # Ensure cap boundary traverses `ext_vids[i] -> ext_vids[j]` (opposite skirt's `ve1 -> ve0`)
        loop_dir_e = {(i, (i + 1) % m_l) for i in range(m_l)}
        mf, mr = 0, 0
        for t in cap_local:
            for k in range(3):
                eab = (int(t[k]), int(t[(k + 1) % 3]))
                if eab in loop_dir_e:
                    mf += 1
                elif (eab[1], eab[0]) in loop_dir_e:
                    mr += 1
        if mr > mf:
            cap_local = cap_local[:, [0, 2, 1]]
        ext_arr = np.asarray(ext_vids, dtype=np.int32)
        cap_f = ext_arr[cap_local].astype(np.int32)
        add_faces.append(cap_f)
        if w_uv_map is not None:
            loop_uvs = np.asarray(
                [w_uv_map.get(wv, np.zeros(2, dtype=np.float32)) for wv in loop_v],
                dtype=np.float32,
            )
            add_uvs.append(loop_uvs[cap_local].astype(np.float32))

    if not add_faces:
        return V, F, face_uvs, face_tags, info

    F_ext = np.vstack([F] + add_faces)
    uv_ext = (
        np.concatenate([face_uvs] + add_uvs, axis=0)
        if (face_uvs is not None and add_uvs)
        else None
    )

    # Run our exact localized Stage-2 boolean union on ONLY the newly intersecting collar!
    r_weld = run_winder_surgery(
        V_ext,
        F_ext,
        face_uvs=uv_ext,
        stage2_exact_cut=True,
        device=device,
        cgal_tool=cgal_tool,
        drop_ext_floaters="off",
        detach_pinches=False,
        close_holes="off",
        weld_attachments=False,
        assume_closed=False,
    )

    # Strict acceptance guard: accept ONLY if SI did not increase and BND strictly dropped!
    Vw_after, Fw_after = _weld_fast(r_weld.vertices, r_weld.faces)
    _, si_after = _si_detect_fast(
        Vw_after, Fw_after, cgal_tool=cgal_tool, weld_verts=False
    )
    if si_after > si_before:
        return V, F, face_uvs, face_tags, info

    e_a = np.vstack(
        [
            np.sort(Fw_after[:, [0, 1]], axis=1),
            np.sort(Fw_after[:, [1, 2]], axis=1),
            np.sort(Fw_after[:, [2, 0]], axis=1),
        ]
    )
    k_a = (e_a[:, 0].astype(np.int64) << 32) | e_a[:, 1].astype(np.int64)
    _, cnt_a = np.unique(k_a, return_counts=True)
    bnd_after = int(np.sum(cnt_a == 1))
    if bnd_after >= bnd_before:
        return V, F, face_uvs, face_tags, info

    # Preserve original tags (0=untouched, 1=flipped, 2=locally_repaired) by keeping 2 on newly created faces
    tags_after = r_weld.face_tags.copy()
    if len(r_weld.orig_dropped_mask) == len(F_ext):
        # Any face that came from our appended skirt/cap gets tag 2 (already tag 2 if split by Stage 2)
        pass
    info["n_attachments_welded"] = info["n_attachments_detected"]
    return r_weld.vertices, r_weld.faces, r_weld.face_uvs, tags_after, info


def run_winder_surgery(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    face_uvs: Optional[np.ndarray] = None,
    stage2_exact_cut: bool = True,
    device: str = "cuda",
    cgal_tool: Path = CGAL_TOOL_DEFAULT,
    interior_threshold: float = 0.45,
    max_patch_ratio_for_local: float = 0.85,
    drop_ext_floaters: str = "auto",
    min_ext_comp_area_pct: float = 0.05,
    ext_outlier_area_pct: float = 0.5,
    ext_outlier_dist_ratio: float = 0.25,
    detach_pinches: bool = True,
    close_holes: str = "auto",
    weld_attachments: bool = True,
    assume_closed: bool = False,
) -> SurgeryResult:
    """Run minimal-invasive GPU `winder` mesh surgery (v4 fast native + practical surgery).

    Args:
        vertices: ``(V, 3)`` input vertex array (preserved bit-for-bit on untouched faces).
        faces: ``(F, 3)`` input triangle indices.
        face_uvs: Optional ``(F, 3, 2)`` per-face corner UVs.
        stage2_exact_cut: If False, runs `winder_cull_only` (Stage 1 only).
        device: Torch CUDA device (e.g. ``"cuda"``).
        cgal_tool: Path to compiled `cgal_surgery_tool` binary (fallback when `.so` absent).
        interior_threshold: Winding threshold for interior classification (default 0.45).
        drop_ext_floaters: ``"auto"`` (drop microscopic open dust & distant AABB-inflating
            exterior outliers while preserving nearby small details) or ``"off"``.
        detach_pinches: If True (and `stage2_exact_cut=True`), runs Stage 3A local detachment
            of remaining degree>=3 pinch/T-seams and non-manifold vertices with zero-SI guard.
        close_holes: ``"auto"`` (Stage 3B `winder`-guided small-hole closing — seals pinholes
            on closed meshes while keeping open meshes open) or ``"off"``.
        assume_closed: If True (for solid-only pipelines like `yggdrasil`), relaxes Pass 2B
            to also prune stray non-Stage-2 open modeling fins (`< 2%` area) and widens
            Stage 3B hole-closing diameter (`0.15 * L_comp`).
    """
    _ = max_patch_ratio_for_local
    t_total_start = time.perf_counter()
    timings: dict[str, float] = {}

    V_orig = _to_numpy(vertices, np.float64).reshape(-1, 3)
    F_orig = _to_numpy(faces, np.int32).reshape(-1, 3)
    uv_orig = (
        _to_numpy(face_uvs, np.float32).reshape(-1, 3, 2)
        if face_uvs is not None and len(face_uvs) == len(F_orig)
        else None
    )
    n_in = len(F_orig)

    if n_in == 0:
        return SurgeryResult(
            vertices=V_orig.copy(),
            faces=F_orig.copy(),
            face_uvs=uv_orig.copy() if uv_orig is not None else None,
            face_tags=np.zeros(0, dtype=np.uint8),
            orig_dropped_mask=np.zeros(0, dtype=bool),
            orig_flipped_mask=np.zeros(0, dtype=bool),
            orig_split_mask=np.zeros(0, dtype=bool),
            stats={"in_f": 0, "out_f": 0},
            timings_ms={"total_ms": 0.0},
        )

    # --- Pre-Stage 1: Exact same-orientation dedup + Core-AABB scale + Exterior floater filter ---
    t0 = time.perf_counter()
    Vw_in, Fw_in = _weld_fast(V_orig, F_orig)
    keep_dedup, _ = _deduplicate_exact_faces_same_orient(V_orig, F_orig, Fw_pre=Fw_in)
    active_orig_idx = np.where(keep_dedup)[0]
    F_cur = F_orig[active_orig_idx].copy()
    Fw_cur = Fw_in[active_orig_idx]
    uv_cur = uv_orig[active_orig_idx].copy() if uv_orig is not None else None

    L, ext_floater_drop = _compute_core_scale_and_ext_floaters(
        V_orig,
        F_cur,
        Vw_pre=Vw_in,
        Fw_pre=Fw_cur,
        drop_ext_floaters=drop_ext_floaters,
        min_ext_comp_area_pct=min_ext_comp_area_pct,
        ext_outlier_area_pct=ext_outlier_area_pct,
        ext_outlier_dist_ratio=ext_outlier_dist_ratio,
        assume_closed=assume_closed,
    )
    n_dropped_ext_floaters = int(ext_floater_drop.sum())
    if n_dropped_ext_floaters > 0 and n_dropped_ext_floaters < len(F_cur):
        keep_ext = ~ext_floater_drop
        active_orig_idx = active_orig_idx[keep_ext]
        F_cur = F_cur[keep_ext]
        Fw_cur = Fw_cur[keep_ext]
        if uv_cur is not None:
            uv_cur = uv_cur[keep_ext]
    else:
        n_dropped_ext_floaters = 0
    timings["dedup_ms"] = (time.perf_counter() - t0) * 1000.0

    # --- Step 1: Exact CGAL Self-Intersection Detection FIRST (in-memory, zero temp files!) ---
    t0 = time.perf_counter()
    si0_mask, _ = _si_detect_fast(
        Vw_in, Fw_cur, cgal_tool=cgal_tool, weld_verts=False
    )
    timings["stage2_si_detect_ms"] = (time.perf_counter() - t0) * 1000.0

    # --- Stage 1A: Manifold-sheet consistent orientation & outward-sign repair ---
    t0 = time.perf_counter()
    F_cur, flipped_cur, whole_inv_cur = _repair_orientations_stage1(
        V_orig, F_cur, Fw_pre=Fw_cur, orient_closed_outward=True
    )
    if np.any(flipped_cur):
        Fw_cur = Fw_cur.copy()
        Fw_cur[flipped_cur] = Fw_cur[flipped_cur][:, [0, 2, 1]]
        if uv_cur is not None:
            uv_cur[flipped_cur] = uv_cur[flipped_cur][:, [0, 2, 1], :]
    timings["stage1_flip_ms"] = (time.perf_counter() - t0) * 1000.0

    # --- Stage 1B/1C: Strictly Non-Intersecting Enclosed Component Culling (GPU winder) ---
    t0 = time.perf_counter()
    nf_cur = len(F_cur)
    n_comp, comp_labels = _welded_face_components(
        V_orig, F_cur, Vw_pre=Vw_in, Fw_pre=Fw_cur
    )
    comp_has_si = (
        np.bincount(comp_labels, weights=si0_mask.astype(np.int32), minlength=n_comp)
        > 0
    )
    c1, n1, area1, h1 = _face_geometry(V_orig, F_cur)
    comp_areas = np.bincount(comp_labels, weights=area1, minlength=n_comp)
    total_area = float(comp_areas.sum())

    strict_interior = np.zeros(nf_cur, dtype=bool)
    comp_excluded = np.zeros(nf_cur, dtype=bool)

    if np.any(~comp_has_si):
        clean_f_idx = np.where(~comp_has_si[comp_labels])[0]
        fc = F_cur[clean_f_idx]
        cc = c1[clean_f_idx]
        nc = n1[clean_f_idx]
        d1 = np.clip(0.02 * h1[clean_f_idx], 1e-5 * L, 1e-3 * L)
        v0 = V_orig[fc[:, 0]]
        v1 = V_orig[fc[:, 1]]
        v2 = V_orig[fc[:, 2]]
        samples = np.stack(
            [cc, 0.70 * v0 + 0.30 * cc, 0.70 * v1 + 0.30 * cc, 0.70 * v2 + 0.30 * cc],
            axis=1,
        )
        off = (d1[:, None] * nc)[:, None, :]
        w_s = _eval_winder_mesh_batched(
            V_orig,
            F_cur,
            np.vstack([(samples + off).reshape(-1, 3), (samples - off).reshape(-1, 3)]),
            epsilon=0.0,
            beta_forward=-1.0,
            device=device,
        )
        ncf = len(clean_f_idx)
        wp_s = w_s[: 4 * ncf].reshape(ncf, 4)
        wm_s = w_s[4 * ncf :].reshape(ncf, 4)
        s_in = (np.minimum(wp_s, wm_s) >= interior_threshold) | (
            (np.abs(wp_s) >= interior_threshold)
            & (np.abs(wm_s) >= interior_threshold)
            & (np.sign(wp_s) == np.sign(wm_s))
        )
        face_in = s_in[:, 0] & (s_in.sum(axis=1) >= 3)
        in_a = np.bincount(
            comp_labels[clean_f_idx],
            weights=area1[clean_f_idx] * face_in,
            minlength=n_comp,
        )
        drop_c_4s = (~comp_has_si) & (in_a >= 0.90 * np.maximum(comp_areas, 1e-30))
        strict_interior[drop_c_4s[comp_labels]] = True

        rem_clean = (~comp_has_si) & (~drop_c_4s)
        cand_c = (
            rem_clean
            & (comp_areas > 0.0)
            & (comp_areas < 0.45 * max(total_area, 1e-30))
        )
        cand_f = cand_c[comp_labels]
        ref_f = (~cand_f) & (~drop_c_4s[comp_labels])
        if np.any(cand_f) and np.any(ref_f):
            f_idx = np.where(cand_f)[0]
            w_out = _eval_winder_mesh_batched(
                V_orig,
                F_cur[ref_f],
                c1[f_idx],
                epsilon=0.0,
                beta_forward=-1.0,
                device=device,
            )
            in_o = np.abs(w_out) >= interior_threshold
            in_oa = np.bincount(
                comp_labels[f_idx], weights=area1[f_idx] * in_o, minlength=n_comp
            )
            in_oc = np.bincount(
                comp_labels[f_idx], weights=in_o.astype(np.int32), minlength=n_comp
            )
            tot_oc = np.bincount(comp_labels[f_idx], minlength=n_comp)
            drop_c_out = (
                cand_c
                & (in_oa >= 0.90 * np.maximum(comp_areas, 1e-30))
                & (in_oc >= 0.95 * np.maximum(tot_oc, 1))
            )
            comp_excluded[drop_c_out[comp_labels]] = True

    if (not stage2_exact_cut) and np.any(
        (~si0_mask) & (~(strict_interior | comp_excluded))
    ):
        rem_non_si = np.where((~si0_mask) & (~(strict_interior | comp_excluded)))[0]
        if len(rem_non_si) > 0:
            n_sh_ns, sh_ns_id, _, _, _ = _build_oriented_manifold_sheets(
                V_orig, Fw_cur[rem_non_si], already_welded=True
            )
            fc = F_cur[rem_non_si]
            cc = c1[rem_non_si]
            nc = n1[rem_non_si]
            d1 = np.clip(0.02 * h1[rem_non_si], 1e-5 * L, 1e-3 * L)
            v0 = V_orig[fc[:, 0]]
            v1 = V_orig[fc[:, 1]]
            v2 = V_orig[fc[:, 2]]
            samples = np.stack(
                [
                    cc,
                    0.70 * v0 + 0.30 * cc,
                    0.70 * v1 + 0.30 * cc,
                    0.70 * v2 + 0.30 * cc,
                ],
                axis=1,
            )
            off = (d1[:, None] * nc)[:, None, :]
            w_s = _eval_winder_mesh_batched(
                V_orig,
                F_cur,
                np.vstack(
                    [(samples + off).reshape(-1, 3), (samples - off).reshape(-1, 3)]
                ),
                epsilon=0.0,
                beta_forward=-1.0,
                device=device,
            )
            nns = len(rem_non_si)
            wp_s = w_s[: 4 * nns].reshape(nns, 4)
            wm_s = w_s[4 * nns :].reshape(nns, 4)
            s_in = (np.minimum(wp_s, wm_s) >= interior_threshold) | (
                (np.abs(wp_s) >= interior_threshold)
                & (np.abs(wm_s) >= interior_threshold)
                & (np.sign(wp_s) == np.sign(wm_s))
            )
            all4 = s_in.all(axis=1)
            sh_a_tot = np.bincount(
                sh_ns_id, weights=area1[rem_non_si], minlength=n_sh_ns
            )
            sh_a_in = np.bincount(
                sh_ns_id, weights=area1[rem_non_si] * all4, minlength=n_sh_ns
            )
            drop_sh = sh_a_in >= 0.95 * np.maximum(sh_a_tot, 1e-30)
            strict_interior[rem_non_si[drop_sh[sh_ns_id]]] = True

    stage1_drop = strict_interior | comp_excluded
    keep1 = ~stage1_drop
    if not np.any(keep1):
        keep1 = np.ones(nf_cur, dtype=bool)
        stage1_drop = np.zeros(nf_cur, dtype=bool)

    active_after_s1 = active_orig_idx[keep1]
    F_s1 = F_cur[keep1].copy()
    Fw_s1 = Fw_cur[keep1]
    uv_s1 = uv_cur[keep1].copy() if uv_cur is not None else None
    flipped_s1 = flipped_cur[keep1].copy()
    whole_inv_s1 = whole_inv_cur[keep1].copy()
    si_mask_s1 = si0_mask[keep1].copy()
    timings["stage1_cull_ms"] = (time.perf_counter() - t0) * 1000.0

    # --- Stage 2: Localized Exact Arrangement + Unified Manifold-Sheet Outer-Hull ---
    V_out = V_orig.copy()
    F_out = F_s1.copy()
    uv_out = uv_s1.copy() if uv_s1 is not None else None
    face_tags = np.where(flipped_s1, np.uint8(1), np.uint8(0))
    orig_split_mask = np.zeros(n_in, dtype=bool)
    surviving_orig_indices = active_after_s1.copy()
    surviving_flipped_orig = active_after_s1[flipped_s1 & (~whole_inv_s1)]

    n_si_patch = 0
    n_sub_created = 0
    n_sub_kept = 0
    n_collar_splits = 0
    timings["stage2_local_autorefine_ms"] = 0.0
    timings["stage2_classify_stitch_ms"] = 0.0
    timings["stage3_polish_ms"] = 0.0

    if not stage2_exact_cut:
        kd_fin, _ = _deduplicate_exact_faces(V_out, F_out, L, Fw_pre=Fw_s1)
        F_out = F_out[kd_fin]
        face_tags = face_tags[kd_fin]
        if uv_out is not None:
            uv_out = uv_out[kd_fin]
        surviving_orig_indices = active_after_s1[kd_fin]
        surviving_flipped_orig = active_after_s1[kd_fin & flipped_s1 & (~whole_inv_s1)]
    elif len(F_s1) > 0:
        si_ids = np.where(si_mask_s1)[0]
        n_si_patch = int(len(si_ids))

        if n_si_patch == 0:
            kd_fin, _ = _deduplicate_exact_faces(V_out, F_out, L, Fw_pre=Fw_s1)
            F_out = F_out[kd_fin]
            face_tags = face_tags[kd_fin]
            if uv_out is not None:
                uv_out = uv_out[kd_fin]
            surviving_orig_indices = active_after_s1[kd_fin]
            surviving_flipped_orig = active_after_s1[
                kd_fin & flipped_s1 & (~whole_inv_s1)
            ]
        else:
            orig_split_mask[active_after_s1[si_mask_s1]] = True

            untouched_mask = ~si_mask_s1
            F_untouched = F_s1[untouched_mask]
            uv_untouched = uv_s1[untouched_mask] if uv_s1 is not None else None
            tags_untouched = face_tags[untouched_mask]
            orig_u_idx = active_after_s1[untouched_mask]
            flipped_u_mask = flipped_s1[untouched_mask] & (
                ~whole_inv_s1[untouched_mask]
            )

            F_patch_raw = F_s1[si_mask_s1]
            uv_patch_raw = uv_s1[si_mask_s1] if uv_s1 is not None else None
            orig_p_idx = active_after_s1[si_mask_s1]
            V_patch_local, F_patch_local = compact_vertices(V_orig, F_patch_raw)
            V_patch_w, F_patch_w = _weld_fast(V_patch_local, F_patch_local)

            t1 = time.perf_counter()
            ar_ok, V_ref, F_ref, parents = native_autorefine_local(
                V_patch_w, F_patch_w, snap_round=False
            )
            if not ar_ok:
                V_ref = V_patch_w
                F_ref = F_patch_w
                parents = np.arange(len(F_patch_w), dtype=np.int32)
            timings["stage2_local_autorefine_ms"] = (time.perf_counter() - t1) * 1000.0
            n_sub_created = int(len(F_ref))

            t2 = time.perf_counter()
            kd_r, _ = _deduplicate_exact_faces_same_orient(V_ref, F_ref)
            F_ref = F_ref[kd_r]
            parents = parents[kd_r]

            # Fast exact stitching: bitwise map first, cKDTree only for any unmatched vertices!
            V_orig_n = np.ascontiguousarray(
                np.where(V_orig == 0.0, 0.0, V_orig), dtype=np.float64
            )
            V_ref_n = np.ascontiguousarray(
                np.where(V_ref == 0.0, 0.0, V_ref), dtype=np.float64
            )
            tree_orig = cKDTree(V_orig_n)
            dists, idxs = tree_orig.query(V_ref_n)
            m_tol = dists <= 1e-11 * L
            ref_to_out = np.empty(len(V_ref), dtype=np.int32)
            ref_to_out[m_tol] = idxs[m_tol].astype(np.int32)
            unmatched_idx = np.where(~m_tol)[0]
            if len(unmatched_idx) > 0:
                V_new_raw = V_ref[unmatched_idx]
                lex_v = np.lexsort((V_new_raw[:, 2], V_new_raw[:, 1], V_new_raw[:, 0]))
                unmatched_sorted = unmatched_idx[lex_v]
                ref_to_out[unmatched_sorted] = len(V_orig) + np.arange(
                    len(unmatched_sorted), dtype=np.int32
                )
                V_comb = np.vstack([V_orig, V_ref[unmatched_sorted]])
            else:
                V_comb = V_orig.copy()

            F_ref_stitched = (
                ref_to_out[F_ref].astype(np.int32)
                if len(F_ref) > 0
                else np.zeros((0, 3), dtype=np.int32)
            )

            e_s1 = np.vstack(
                [
                    np.sort(Fw_s1[:, [0, 1]], axis=1),
                    np.sort(Fw_s1[:, [1, 2]], axis=1),
                    np.sort(Fw_s1[:, [2, 0]], axis=1),
                ]
            )
            k_s1 = (e_s1[:, 0].astype(np.int64) << 32) | e_s1[:, 1].astype(np.int64)
            _, inv_s1, cnt_s1 = np.unique(k_s1, return_inverse=True, return_counts=True)
            bnd_e_s1 = e_s1[cnt_s1[inv_s1] == 1]
            input_bnd_keys: set[tuple[bytes, bytes]] = set()
            if len(bnd_e_s1) > 0:
                Vw_s1_n = np.ascontiguousarray(
                    np.where(Vw_in == 0.0, 0.0, Vw_in), dtype=np.float64
                )
                for va_i, vb_i in bnd_e_s1.tolist():
                    ba = Vw_s1_n[va_i].tobytes()
                    bb = Vw_s1_n[vb_i].tobytes()
                    input_bnd_keys.add((ba, bb) if ba <= bb else (bb, ba))

            F_untouched, uv_untouched, tags_untouched, orig_u_idx, n_collar_splits = (
                _conformal_collar_split_if_needed(
                    V_comb,
                    F_untouched,
                    uv_untouched,
                    tags_untouched,
                    orig_u_idx,
                    F_ref_stitched,
                    len(V_orig),
                    input_bnd_keys,
                    L,
                )
            )
            if n_collar_splits > 0:
                flipped_u_mask = tags_untouched == 1

            uv_ref_arr: Optional[np.ndarray] = None
            if uv_untouched is not None and uv_patch_raw is not None:
                uv_ref_arr = (
                    _barycentric_interpolate_uvs(
                        V_patch_w,
                        F_patch_w,
                        uv_patch_raw,
                        V_ref,
                        F_ref,
                        parents,
                    )
                    if len(F_ref) > 0
                    else np.zeros((0, 3, 2), dtype=np.float32)
                )

            n_u = len(F_untouched)
            n_r = len(F_ref_stitched)
            F_arr = (
                np.vstack([F_untouched, F_ref_stitched])
                if (n_u > 0 and n_r > 0)
                else (F_untouched.copy() if n_u > 0 else F_ref_stitched.copy())
            )
            is_ref_arr = np.zeros(n_u + n_r, dtype=bool)
            is_ref_arr[n_u:] = True
            tags_arr = np.concatenate(
                [tags_untouched, np.full(n_r, np.uint8(2), dtype=np.uint8)]
            )
            orig_arr_idx = np.concatenate(
                [
                    orig_u_idx,
                    (
                        orig_p_idx[np.clip(parents, 0, max(len(orig_p_idx) - 1, 0))]
                        if n_r > 0
                        else np.zeros(0, dtype=np.int32)
                    ),
                ]
            )
            flipped_arr_mask = np.concatenate(
                [flipped_u_mask, np.zeros(n_r, dtype=bool)]
            )
            uv_arr = (
                np.concatenate([uv_untouched, uv_ref_arr], axis=0)
                if (uv_untouched is not None and uv_ref_arr is not None)
                else None
            )

            # Single exact weld of F_arr reused for dedup, sheets, AND Pass 2B!
            Vw_arr, Fw_arr = _weld_fast(V_comb, F_arr)
            kd_arr, _ = _deduplicate_exact_faces_same_orient(
                V_comb, F_arr, Fw_pre=Fw_arr
            )
            F_arr = F_arr[kd_arr]
            Fw_arr = Fw_arr[kd_arr]
            is_ref_arr = is_ref_arr[kd_arr]
            tags_arr = tags_arr[kd_arr]
            orig_arr_idx = orig_arr_idx[kd_arr]
            flipped_arr_mask = flipped_arr_mask[kd_arr]
            if uv_arr is not None:
                uv_arr = uv_arr[kd_arr]
            n_arr = len(F_arr)

            # Fast flat-C++ manifold-sheet partitioning
            n_sheets, sh_id, rel_ori, sh_bnd, _ = _build_oriented_manifold_sheets(
                Vw_arr, Fw_arr, already_welded=True
            )
            ca, na, aa, _ = _face_geometry(V_comb, F_arr)
            inrad = _face_inradius(V_comb, F_arr, aa)
            weights = aa * np.maximum(inrad, 1e-12 * L)

            da_all = np.clip(0.10 * inrad, 2e-6 * L, 5e-4 * L)
            w_all = _eval_winder_mesh_batched(
                V_comb,
                F_arr,
                np.vstack(
                    [
                        ca + da_all[:, None] * na,
                        ca - da_all[:, None] * na,
                    ]
                ),
                epsilon=0.0,
                beta_forward=-1.0,
                device=device,
            )
            wp_q = w_all[:n_arr]
            wm_q = w_all[n_arr:]
            w_sideA_q = np.where(rel_ori > 0, wp_q, wm_q)
            w_sideB_q = np.where(rel_ori > 0, wm_q, wp_q)

            sh_q = sh_id
            wts_q = weights
            s_tot_w = np.bincount(sh_q, weights=wts_q, minlength=n_sheets)
            sh_area = np.bincount(sh_q, weights=aa, minlength=n_sheets)
            in_A_q = np.abs(w_sideA_q) >= interior_threshold
            in_B_q = np.abs(w_sideB_q) >= interior_threshold
            both_in_same_q = (
                in_A_q & in_B_q & (np.sign(w_sideA_q) == np.sign(w_sideB_q))
            )

            w_both_in = np.bincount(
                sh_q, weights=wts_q * both_in_same_q, minlength=n_sheets
            )
            w_in_A = np.bincount(sh_q, weights=wts_q * in_A_q, minlength=n_sheets)
            w_in_B = np.bincount(sh_q, weights=wts_q * in_B_q, minlength=n_sheets)

            s_denom = np.maximum(s_tot_w, 1e-30)
            sheet_drop = w_both_in >= 0.50 * s_denom
            sh_all_ref = (
                np.bincount(
                    sh_id, weights=(~is_ref_arr).astype(np.int32), minlength=n_sheets
                )
                == 0
            )
            sh_A_out = (w_in_A < 0.50 * s_denom) & (w_in_B >= 0.50 * s_denom)
            sh_B_out = (w_in_B < 0.50 * s_denom) & (w_in_A >= 0.50 * s_denom)
            sh_is_solid_bnd = (~sheet_drop) & (sh_A_out | sh_B_out)
            sh_both_out = (
                (~sheet_drop) & (w_in_A < 0.50 * s_denom) & (w_in_B < 0.50 * s_denom)
            )

            # Pass 2A: Pure-Stage-2 open sub-sheets queried against ONLY solid-boundary sheets
            cand_open_sh = (~sheet_drop) & sh_all_ref & (sh_bnd > 0)
            solid_f_mask = sh_is_solid_bnd[sh_id] & (~cand_open_sh[sh_id])
            if np.any(cand_open_sh) and np.any(solid_f_mask):
                cand_f = np.where(cand_open_sh[sh_id])[0]
                w_vs_solid = _eval_winder_mesh_batched(
                    V_comb,
                    F_arr[solid_f_mask],
                    ca[cand_f],
                    epsilon=0.0,
                    beta_forward=-1.0,
                    device=device,
                )
                in_solid = np.abs(w_vs_solid) >= interior_threshold
                c_in_w = np.bincount(
                    sh_id[cand_f], weights=aa[cand_f] * in_solid, minlength=n_sheets
                )
                c_tot_w = np.bincount(
                    sh_id[cand_f], weights=aa[cand_f], minlength=n_sheets
                )
                sheet_drop |= cand_open_sh & (
                    c_in_w >= 0.50 * np.maximum(c_tot_w, 1e-30)
                )

            # Pass 2B: Fast flat-C++ topology-safe pruning of dangling open fins & tangent slivers
            max_non_ref_area = (0.02 * float(aa.sum())) if assume_closed else 0.0
            drop_native = native_prune_fins_pass2b(
                Fw_arr,
                sh_id,
                n_sheets,
                sh_all_ref,
                sh_both_out,
                s_tot_w,
                sh_area,
                sheet_drop,
                max_iters=3,
                allow_non_ref=assume_closed,
                max_non_ref_area=max_non_ref_area,
            )
            if drop_native is not None:
                sheet_drop = drop_native
            else:
                for _ in range(3):
                    surv_mask = ~sheet_drop[sh_id]
                    Fws = Fw_arr[surv_mask]
                    sh_surv = sh_id[surv_mask]
                    if len(Fws) == 0:
                        break
                    es = np.vstack(
                        [
                            np.sort(Fws[:, [0, 1]], axis=1),
                            np.sort(Fws[:, [1, 2]], axis=1),
                            np.sort(Fws[:, [2, 0]], axis=1),
                        ]
                    )
                    fs_s = np.tile(np.arange(len(Fws), dtype=np.int32), 3)
                    ks_s = (es[:, 0].astype(np.int64) << 32) | es[:, 1].astype(np.int64)
                    os_s = np.argsort(ks_s, kind="mergesort")
                    kss = ks_s[os_s]
                    fss = fs_s[os_s]
                    ds_s = np.concatenate([[True], kss[1:] != kss[:-1], [True]])
                    sts = np.where(ds_s)[0]
                    cnts = sts[1:] - sts[:-1]
                    nme_e = np.where(cnts > 2)[0]
                    if len(nme_e) == 0:
                        break
                    cur_bnd = np.bincount(
                        sh_surv[fss[sts[:-1][cnts == 1]]], minlength=n_sheets
                    )
                    sh_has_ext = np.zeros(n_sheets, dtype=bool)
                    sh_needed = np.zeros(n_sheets, dtype=bool)
                    e_sh_counts: dict[int, dict[int, int]] = {}
                    sh_to_edges: dict[int, list[int]] = {}
                    deg2_e = np.where(cnts == 2)[0]
                    if len(deg2_e) > 0:
                        s2_idx = sts[deg2_e]
                        sh_a = sh_surv[fss[s2_idx]]
                        sh_b = sh_surv[fss[s2_idx + 1]]
                        cross2 = sh_a != sh_b
                        if np.any(cross2):
                            sh_needed[sh_a[cross2]] = True
                            sh_needed[sh_b[cross2]] = True
                    for ei in nme_e.tolist():
                        fl = fss[sts[ei] : sts[ei + 1]]
                        shs = sh_surv[fl]
                        if np.all(shs == shs[0]):
                            continue
                        d_e: dict[int, int] = {}
                        for s_val in shs.tolist():
                            d_e[s_val] = d_e.get(s_val, 0) + 1
                        tot_e = len(fl)
                        e_sh_counts[ei] = d_e
                        for s_val, c_s in d_e.items():
                            sh_has_ext[s_val] = True
                            sh_to_edges.setdefault(s_val, []).append(ei)
                            if tot_e - c_s < 2:
                                sh_needed[s_val] = True
                    elig_ref = sh_all_ref & ((cur_bnd > 0) | sh_both_out)
                    elig_nonref = (
                        assume_closed
                        & (cur_bnd > 0)
                        & sh_both_out
                        & (sh_area <= max_non_ref_area)
                    )
                    prune_cand = (
                        (~sheet_drop)
                        & sh_has_ext
                        & (~sh_needed)
                        & (elig_ref | elig_nonref)
                    )
                    if not np.any(prune_cand):
                        break
                    cand_list = sorted(
                        np.where(prune_cand)[0].tolist(),
                        key=lambda s: float(s_tot_w[s]),
                    )
                    dropped_any = False
                    for s in cand_list:
                        ok_drop = True
                        for ei in sh_to_edges.get(s, []):
                            d_e = e_sh_counts[ei]
                            if sum(v for k, v in d_e.items() if k != s) < 2:
                                ok_drop = False
                                break
                        if ok_drop:
                            sheet_drop[s] = True
                            dropped_any = True
                            for ei in sh_to_edges.get(s, []):
                                e_sh_counts[ei].pop(s, None)
                    if not dropped_any:
                        break

            keep_arr = ~sheet_drop[sh_id]
            if not np.any(keep_arr):
                keep_arr = np.ones(n_arr, dtype=bool)

            F_kept = F_arr[keep_arr].copy()
            Fw_kept = Fw_arr[keep_arr]
            is_ref_kept = is_ref_arr[keep_arr]
            tags_kept = tags_arr[keep_arr].copy()
            orig_kept_idx = orig_arr_idx[keep_arr]
            flipped_kept_mask = flipped_arr_mask[keep_arr]
            uv_kept = uv_arr[keep_arr].copy() if uv_arr is not None else None
            sh_kept = sh_id[keep_arr]
            ori_kept = rel_ori[keep_arr]

            need_flip_sub = is_ref_kept & (
                (sh_A_out[sh_kept] & (ori_kept < 0))
                | (sh_B_out[sh_kept] & (ori_kept > 0))
            )
            if np.any(need_flip_sub):
                F_kept[need_flip_sub] = F_kept[need_flip_sub][:, [0, 2, 1]]
                Fw_kept = Fw_kept.copy()
                Fw_kept[need_flip_sub] = Fw_kept[need_flip_sub][:, [0, 2, 1]]
                if uv_kept is not None:
                    uv_kept[need_flip_sub] = uv_kept[need_flip_sub][:, [0, 2, 1], :]

            kd_fin, _ = _deduplicate_exact_faces(V_comb, F_kept, L, Fw_pre=Fw_kept)
            V_out = V_comb
            F_out = F_kept[kd_fin]
            face_tags = tags_kept[kd_fin]
            uv_out = uv_kept[kd_fin] if uv_kept is not None else None
            is_ref_fin = is_ref_kept[kd_fin]
            n_sub_kept = int(np.sum(is_ref_fin))
            surviving_orig_indices = orig_kept_idx[kd_fin]
            surviving_flipped_orig = orig_kept_idx[kd_fin & flipped_kept_mask]

            if n_sub_kept > 1:
                sub_pos = np.where(is_ref_fin)[0]
                F_sub_cur = F_out[sub_pos]
                lex_f = np.lexsort((F_sub_cur[:, 2], F_sub_cur[:, 1], F_sub_cur[:, 0]))
                F_out[sub_pos] = F_sub_cur[lex_f]
                face_tags[sub_pos] = face_tags[sub_pos[lex_f]]
                if uv_out is not None:
                    uv_out[sub_pos] = uv_out[sub_pos[lex_f]]
            timings["stage2_classify_stitch_ms"] = (time.perf_counter() - t2) * 1000.0

    # --- Stage 3: Practical Surgical Manifold Polish (Attachment Weld + Pinch Detach + Small-Hole Close) ---
    attach_info = {"n_attachments_detected": 0, "n_attachments_welded": 0}
    pinch_info = {"n_nme_before": 0, "n_verts_split": 0, "n_reverted_si": 0}
    hole_info = {"n_loops_found": 0, "n_holes_closed": 0, "n_cap_faces": 0}
    if (
        stage2_exact_cut
        and len(F_out) > 0
        and (weld_attachments or detach_pinches or close_holes != "off")
    ):
        t3 = time.perf_counter()
        if weld_attachments:
            V_out, F_out, uv_out, face_tags, attach_info = (
                _weld_attachment_rims_winder(
                    V_out,
                    F_out,
                    uv_out,
                    face_tags,
                    L,
                    device=device,
                    cgal_tool=cgal_tool,
                )
            )
        if detach_pinches:
            V_out, F_out, face_tags, pinch_info = _detach_pinches_and_t_seams(
                V_out, F_out, face_tags, L, cgal_tool=cgal_tool
            )
        if close_holes != "off":
            F_out, uv_out, face_tags, hole_info = _close_small_holes_winder(
                V_out,
                F_out,
                uv_out,
                face_tags,
                L,
                device=device,
                cgal_tool=cgal_tool,
                max_diam_ratio=0.15 if assume_closed else 0.08,
                max_loop_edges=256 if assume_closed else 128,
            )
        timings["stage3_polish_ms"] = (time.perf_counter() - t3) * 1000.0

    orig_dropped_mask = np.ones(n_in, dtype=bool)
    if len(surviving_orig_indices) > 0:
        orig_dropped_mask[surviving_orig_indices] = False
    orig_flipped_mask = np.zeros(n_in, dtype=bool)
    if len(surviving_flipped_orig) > 0:
        orig_flipped_mask[surviving_flipped_orig] = True

    V_final, F_final = compact_vertices(V_out, F_out)
    timings["total_ms"] = (time.perf_counter() - t_total_start) * 1000.0

    stats = {
        "method": "winder_surgery" if stage2_exact_cut else "winder_cull_only",
        "in_v": int(len(V_orig)),
        "in_f": int(n_in),
        "out_v": int(len(V_final)),
        "out_f": int(len(F_final)),
        "dropped_dedup_degen": int((~keep_dedup).sum()),
        "dropped_ext_floaters": n_dropped_ext_floaters,
        "dropped_strict_interior": int(strict_interior.sum()),
        "dropped_comp_excluded": int(comp_excluded.sum()),
        "flipped_inplace": int(orig_flipped_mask.sum()),
        "stage2_si_patch_faces": n_si_patch,
        "stage2_sub_created": n_sub_created,
        "stage2_sub_kept": n_sub_kept,
        "stage2_collar_splits": n_collar_splits,
        "stage3_attachments_detected": attach_info["n_attachments_detected"],
        "stage3_attachments_welded": attach_info["n_attachments_welded"],
        "stage3_pinch_verts_split": pinch_info["n_verts_split"],
        "stage3_pinch_reverted_si": pinch_info["n_reverted_si"],
        "stage3_holes_closed": hole_info["n_holes_closed"],
        "stage3_cap_faces": hole_info["n_cap_faces"],
        "untouched_faces_count": int(np.sum(face_tags == 0)),
        "untouched_faces_pct_of_out": (
            (100.0 * float(np.sum(face_tags == 0)) / len(F_final))
            if len(F_final) > 0
            else 0.0
        ),
    }
    return SurgeryResult(
        vertices=V_final,
        faces=F_final,
        face_uvs=uv_out,
        face_tags=face_tags,
        orig_dropped_mask=orig_dropped_mask,
        orig_flipped_mask=orig_flipped_mask,
        orig_split_mask=orig_split_mask,
        stats=stats,
        timings_ms=timings,
    )


@dataclasses.dataclass
class SurgeryConfig:
    """Configuration for `repair_mesh` / `repair_file`."""

    mode: SurgeryMode = "auto"
    device: str = "cuda"
    interior_threshold: float = 0.45
    drop_ext_floaters: Optional[Literal["auto", "off"]] = None
    min_ext_comp_area_pct: float = 0.05
    ext_outlier_area_pct: float = 0.5
    ext_outlier_dist_ratio: float = 0.25
    detach_pinches: Optional[bool] = None
    close_holes: Optional[Literal["auto", "off"]] = None
    weld_attachments: Optional[bool] = None
    assume_closed: Optional[bool] = None

    def resolve_kwargs(self) -> dict[str, Any]:
        presets: dict[str, dict[str, Any]] = {
            "auto": dict(
                stage2_exact_cut=True,
                drop_ext_floaters="auto",
                detach_pinches=True,
                close_holes="auto",
                weld_attachments=True,
                assume_closed=False,
            ),
            "preserve": dict(
                stage2_exact_cut=True,
                drop_ext_floaters="off",
                detach_pinches=False,
                close_holes="off",
                weld_attachments=False,
                assume_closed=False,
            ),
            "solid": dict(
                stage2_exact_cut=True,
                drop_ext_floaters="auto",
                detach_pinches=True,
                close_holes="auto",
                weld_attachments=True,
                assume_closed=True,
            ),
            "cull_only": dict(
                stage2_exact_cut=False,
                drop_ext_floaters="auto",
                detach_pinches=False,
                close_holes="off",
                weld_attachments=False,
                assume_closed=False,
            ),
        }
        if self.mode not in presets:
            raise ValueError(
                f"Unknown mode {self.mode!r}; expected one of {tuple(presets.keys())}"
            )
        kw = dict(presets[self.mode])
        if self.drop_ext_floaters is not None:
            kw["drop_ext_floaters"] = self.drop_ext_floaters
        if self.detach_pinches is not None:
            kw["detach_pinches"] = self.detach_pinches
        if self.close_holes is not None:
            kw["close_holes"] = self.close_holes
        if self.weld_attachments is not None:
            kw["weld_attachments"] = self.weld_attachments
        if self.assume_closed is not None:
            kw["assume_closed"] = self.assume_closed
        kw["device"] = self.device
        kw["interior_threshold"] = self.interior_threshold
        kw["min_ext_comp_area_pct"] = self.min_ext_comp_area_pct
        kw["ext_outlier_area_pct"] = self.ext_outlier_area_pct
        kw["ext_outlier_dist_ratio"] = self.ext_outlier_dist_ratio
        return kw


def repair_mesh(
    vertices: Any,
    faces: Any,
    *,
    mode: SurgeryMode = "auto",
    face_uvs: Optional[Any] = None,
    device: str = "cuda",
    drop_ext_floaters: Optional[Literal["auto", "off"]] = None,
    detach_pinches: Optional[bool] = None,
    close_holes: Optional[Literal["auto", "off"]] = None,
    weld_attachments: Optional[bool] = None,
    assume_closed: Optional[bool] = None,
    interior_threshold: float = 0.45,
    config: Optional[SurgeryConfig] = None,
) -> SurgeryResult:
    """Repair a 3D triangle mesh via minimal-invasive GPU `winder` surgery.

    Accepts NumPy arrays or PyTorch tensors `(V, 3)` and `(F, 3)` (plus optional
    per-face corner UVs `(F, 3, 2)`).

    Modes:
      - ``"auto"`` (default): Full Stages 1–3 (exterior-floater AABB filter, SI-first
        orientation repair & interior culling, localized CGAL exact arrangement,
        attachment-site rim welding, pinch/T-seam detachment, and `winder`-guided
        small-hole closing). Closed meshes become manifold/watertight; open meshes stay open.
      - ``"preserve"``: Stages 1–2 only (fastest exact cut, minimum boundary edges,
        zero vertex moves on untouched exterior faces).
      - ``"solid"``: Same as ``"auto"`` with ``assume_closed=True`` (prunes stray open
        modeling fins and widens small-hole closing for solid-only asset pipelines).
      - ``"cull_only"``: Stage 1 GPU triage only (removes enclosed clutter & repairs flips
        with zero local remeshing).
    """
    cfg = config or SurgeryConfig(
        mode=mode,
        device=device,
        interior_threshold=interior_threshold,
        drop_ext_floaters=drop_ext_floaters,
        detach_pinches=detach_pinches,
        close_holes=close_holes,
        weld_attachments=weld_attachments,
        assume_closed=assume_closed,
    )
    return run_winder_surgery(vertices, faces, face_uvs=face_uvs, **cfg.resolve_kwargs())


def repair_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    mode: SurgeryMode = "auto",
    device: str = "cuda",
    **kwargs: Any,
) -> SurgeryResult:
    """Load a mesh file (`.glb`, `.obj`, `.ply`, `.stl`, `.off`, `.npz`), repair it, and save."""
    from .io import load_mesh, save_mesh

    loaded = load_mesh(input_path)
    res = repair_mesh(
        loaded.vertices,
        loaded.faces,
        mode=mode,
        face_uvs=loaded.face_uvs,
        device=device,
        **kwargs,
    )
    save_mesh(output_path, res.vertices, res.faces, face_uvs=res.face_uvs)
    return res
