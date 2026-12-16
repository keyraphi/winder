"""Comprehensive validation of brute-force payload field forward kernels against
float64 PyTorch references.

Covers:
  - PointNormal (sharp eps=0, Gaussian 5th-order Taylor + t<4.0, C^2 compact dipole)
  - Triangle soup (sharp eps=0 & RegCompactConv 3D radial compact convolution)
  - Shared-vertex Mesh (bit-identical to triangle soup, D=1 ones == winding)
  - Full D-dispatch coverage (D in {1..100})
  - Linearity, far-field limit, Kahan on/off, edge cases
  - Per-primitive (N,) epsilon and area-scaled epsilon_i = c*sqrt(A_i)

Runnable both via pytest (`pytest scripts/tests/test_brute_force_payload_forward.py`)
and as a standalone CLI script (`python scripts/tests/test_brute_force_payload_forward.py`).
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from time import time

import numpy as np
import pytest
import torch

import winder

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _ref_kernels import (  # noqa: E402
    make_synthetic_sphere,
    mesh_to_point_surfels,
    pn_areas_f64,
    ref_pn_winding_matrix_f64,
    ref_tri_winding_matrix_f64,
    triangle_areas_f64,
)

# =============================================================================
# Constants and utilities
# =============================================================================
DEFAULT_EPSILON = 0.02
DEFAULT_D_VALUES = [1, 2, 3, 4, 5, 7, 8, 12, 16, 17, 31, 32, 33, 48, 64, 100]
DEFAULT_EPSILON_SWEEP = [0.0, 0.004, 0.02, 0.1]
DIPOLE_KERNELS = ("gaussian", "compact")


def set_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_cuda(x, dtype=torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device="cuda", dtype=dtype).contiguous()
    return torch.from_numpy(np.ascontiguousarray(x)).to(dtype).cuda().contiguous()


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def _t(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().double()
    return torch.from_numpy(np.asarray(x, dtype=np.float64)).contiguous()


def _bbox_diagonal(positions: np.ndarray) -> float:
    p = np.asarray(positions, dtype=np.float32)
    return float(np.linalg.norm(p.max(axis=0) - p.min(axis=0)))


def _compare_arrays(a: np.ndarray, b: np.ndarray, rtol: float, atol: float) -> dict:
    diff = np.abs(a - b)
    denom = np.maximum(np.abs(b), 1e-30)
    rel = diff / denom
    return {
        "rms_abs": float(np.sqrt(np.mean(diff**2))) if diff.size else 0.0,
        "max_abs": float(diff.max()) if diff.size else 0.0,
        "max_rel": float(rel.max()) if rel.size else 0.0,
        "passed": bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True)),
    }


# =============================================================================
# Reference wrappers (float64 CPU PyTorch via _ref_kernels)
# =============================================================================
def ref_pn_winding_matrix(
    points: np.ndarray,
    normals: np.ndarray,
    queries: np.ndarray,
    epsilon,
    dipole_kernel: str = "gaussian",
) -> torch.Tensor:
    eps_arg = _t(epsilon) if isinstance(epsilon, (np.ndarray, torch.Tensor)) else float(epsilon)
    return ref_pn_winding_matrix_f64(
        _t(points), _t(normals), _t(queries), eps_arg, dipole_kernel=dipole_kernel
    )


def ref_tri_winding_matrix(
    triangles: np.ndarray,
    queries: np.ndarray,
    epsilon,
) -> torch.Tensor:
    eps_arg = _t(epsilon) if isinstance(epsilon, (np.ndarray, torch.Tensor)) else float(epsilon)
    return ref_tri_winding_matrix_f64(_t(triangles), _t(queries), eps_arg)


# =============================================================================
# Library call wrappers
# =============================================================================
def _prepare_eps_arg(epsilon):
    if isinstance(epsilon, (np.ndarray, torch.Tensor)):
        return _to_cuda(epsilon, torch.float32)
    return float(epsilon)


def _run_pn_payload(
    points,
    normals,
    payload,
    queries,
    epsilon,
    use_kahan: bool = False,
    epsilon_area_scale: float = 0.0,
    dipole_kernel: str = "gaussian",
) -> torch.Tensor:
    p = _to_cuda(points)
    n = _to_cuda(normals)
    pl = _to_cuda(payload)
    q = _to_cuda(queries)
    out = torch.empty((q.shape[0], pl.shape[1]), device="cuda", dtype=torch.float32)
    winder.brute_force_payload_field_point_normal(
        p,
        n,
        pl,
        q,
        out,
        _prepare_eps_arg(epsilon),
        torch.cuda.current_stream().cuda_stream,
        bool(use_kahan),
        epsilon_area_scale=float(epsilon_area_scale),
        dipole_kernel=dipole_kernel,
    )
    torch.cuda.synchronize()
    return out


def _run_tri_payload(
    triangles,
    payload,
    queries,
    epsilon,
    use_kahan: bool = False,
    epsilon_area_scale: float = 0.0,
) -> torch.Tensor:
    t = _to_cuda(triangles)
    pl = _to_cuda(payload)
    q = _to_cuda(queries)
    out = torch.empty((q.shape[0], pl.shape[1]), device="cuda", dtype=torch.float32)
    winder.brute_force_payload_field_triangle_soup(
        t,
        pl,
        q,
        out,
        _prepare_eps_arg(epsilon),
        torch.cuda.current_stream().cuda_stream,
        bool(use_kahan),
        epsilon_area_scale=float(epsilon_area_scale),
    )
    torch.cuda.synchronize()
    return out


def _run_mesh_payload(
    vertices,
    indices,
    payload,
    queries,
    epsilon,
    use_kahan: bool = False,
    epsilon_area_scale: float = 0.0,
) -> torch.Tensor:
    v = _to_cuda(vertices)
    idx = _to_cuda(indices, torch.uint32)
    pl = _to_cuda(payload)
    q = _to_cuda(queries)
    out = torch.empty((q.shape[0], pl.shape[1]), device="cuda", dtype=torch.float32)
    winder.brute_force_payload_field_mesh(
        v,
        idx,
        pl,
        q,
        out,
        _prepare_eps_arg(epsilon),
        torch.cuda.current_stream().cuda_stream,
        bool(use_kahan),
        epsilon_area_scale=float(epsilon_area_scale),
    )
    torch.cuda.synchronize()
    return out


def _run_pn_winding(
    points,
    normals,
    queries,
    epsilon,
    use_kahan: bool = True,
    dipole_kernel: str = "gaussian",
) -> np.ndarray:
    p = _to_cuda(points)
    n = _to_cuda(normals)
    q = _to_cuda(queries)
    out = torch.empty((q.shape[0],), device="cuda", dtype=torch.float32)
    winder.brute_force_winding_numbers_point_normal(
        p,
        n,
        q,
        out,
        _prepare_eps_arg(epsilon),
        torch.cuda.current_stream().cuda_stream,
        bool(use_kahan),
        dipole_kernel=dipole_kernel,
    )
    torch.cuda.synchronize()
    return _to_numpy(out)


def _run_tri_winding(triangles, queries, epsilon, use_kahan: bool = True) -> np.ndarray:
    t = _to_cuda(triangles)
    q = _to_cuda(queries)
    out = torch.empty((q.shape[0],), device="cuda", dtype=torch.float32)
    winder.brute_force_winding_numbers_triangle_soup(
        t,
        q,
        out,
        _prepare_eps_arg(epsilon),
        torch.cuda.current_stream().cuda_stream,
        bool(use_kahan),
    )
    torch.cuda.synchronize()
    return _to_numpy(out)


def _run_mesh_winding(
    vertices, indices, queries, epsilon, use_kahan: bool = True
) -> np.ndarray:
    v = _to_cuda(vertices)
    idx = _to_cuda(indices, torch.uint32)
    q = _to_cuda(queries)
    out = torch.empty((q.shape[0],), device="cuda", dtype=torch.float32)
    winder.brute_force_winding_numbers_mesh(
        v,
        idx,
        q,
        out,
        _prepare_eps_arg(epsilon),
        torch.cuda.current_stream().cuda_stream,
        bool(use_kahan),
    )
    torch.cuda.synchronize()
    return _to_numpy(out)


# =============================================================================
# Test result bookkeeping
# =============================================================================
@dataclass
class CheckResult:
    name: str
    passed: bool
    details: dict = field(default_factory=dict)


def _record(results: list, name: str, outcome: bool, **details) -> None:
    details.pop("passed", None)
    results.append(CheckResult(name=name, passed=outcome, details=details))


# =============================================================================
# Core verification runners (shared by CLI and pytest)
# =============================================================================
def check_pn_reference(
    points,
    normals,
    queries,
    epsilon_values,
    D_values,
    dipole_kernel: str,
    results: list,
) -> None:
    N = len(points)
    for eps in epsilon_values:
        w_ref = ref_pn_winding_matrix(
            points, normals, queries, eps, dipole_kernel=dipole_kernel
        )
        for D in D_values:
            rng = np.random.default_rng(300 + D + int(eps * 10000))
            payload = rng.standard_normal((N, D)).astype(np.float32)
            out = _run_pn_payload(
                points, normals, payload, queries, eps, dipole_kernel=dipole_kernel
            )
            ref = (w_ref @ _t(payload)).numpy()
            cmp = _compare_arrays(_to_numpy(out), ref, rtol=1e-3, atol=1e-4)
            ok = cmp["passed"] and out.shape == (len(queries), D)
            _record(results, f"pn_{dipole_kernel}_eps{eps:g}_D{D}", ok, **cmp)


def check_pn_ones_equals_winding(
    points, normals, queries, epsilon_values, D_values, dipole_kernel: str, results: list
) -> None:
    N = len(points)
    for eps in epsilon_values:
        wn = _run_pn_winding(points, normals, queries, eps, dipole_kernel=dipole_kernel)
        for D in D_values:
            payload_ones = np.ones((N, D), np.float32)
            out = _run_pn_payload(
                points,
                normals,
                payload_ones,
                queries,
                eps,
                use_kahan=True,
                dipole_kernel=dipole_kernel,
            )
            arr = _to_numpy(out)
            cmp = _compare_arrays(arr[:, 0], wn, rtol=1e-3, atol=1e-4)
            all_cols_ok = (
                True
                if D == 1
                else bool(np.allclose(arr, arr[:, [0]] * np.ones((1, D), np.float32), rtol=1e-6, atol=1e-7))
            )
            _record(
                results,
                f"pn_ones_{dipole_kernel}_eps{eps:g}_D{D}",
                cmp["passed"] and all_cols_ok,
                **cmp,
            )


def check_pn_linearity(
    points, normals, queries, epsilon_values, dipole_kernel: str, results: list
) -> None:
    N = len(points)
    D = 8
    rng = np.random.default_rng(999)
    v1 = rng.standard_normal((N, D)).astype(np.float32)
    v2 = rng.standard_normal((N, D)).astype(np.float32)
    a, b = 1.7, -0.83
    vc = (a * v1 + b * v2).astype(np.float32)
    for eps in epsilon_values:
        f1 = _to_numpy(_run_pn_payload(points, normals, v1, queries, eps, dipole_kernel=dipole_kernel))
        f2 = _to_numpy(_run_pn_payload(points, normals, v2, queries, eps, dipole_kernel=dipole_kernel))
        fc = _to_numpy(_run_pn_payload(points, normals, vc, queries, eps, dipole_kernel=dipole_kernel))
        cmp = _compare_arrays(fc, a * f1 + b * f2, rtol=1e-4, atol=1e-4)
        _record(results, f"pn_linearity_{dipole_kernel}_eps{eps:g}", cmp["passed"], **cmp)


def check_pn_far_field_is_sharp(
    points, normals, queries, epsilon_values, dipole_kernel: str, results: list
) -> None:
    diag = _bbox_diagonal(points)
    center = (points.max(0) + points.min(0)) * 0.5
    rng = np.random.default_rng(101)
    # Place queries well outside 4 * max(eps)
    queries_far = (center + diag * 20.0 * rng.uniform(-1, 1, (len(queries), 3))).astype(
        np.float32
    )
    N = len(points)
    D = 4
    payload = np.random.default_rng(102).standard_normal((N, D)).astype(np.float32)
    w_sharp = _to_numpy(
        _run_pn_payload(points, normals, payload, queries_far, 0.0, dipole_kernel=dipole_kernel)
    )
    for eps in epsilon_values:
        if eps <= 1e-12:
            continue
        w_reg = _to_numpy(
            _run_pn_payload(points, normals, payload, queries_far, eps, dipole_kernel=dipole_kernel)
        )
        cmp = _compare_arrays(w_reg, w_sharp, rtol=1e-3, atol=1e-6)
        _record(results, f"pn_farfield_{dipole_kernel}_eps{eps:g}", cmp["passed"], **cmp)


def check_pn_d_paths(points, normals, queries, results: list) -> None:
    N = len(points)
    M = len(queries)
    path_ds = [1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 17, 20, 31, 32, 33, 40, 48, 64, 100]
    all_ok = True
    for D in path_ds:
        payload = np.random.default_rng(200 + D).standard_normal((N, D)).astype(np.float32)
        out = _run_pn_payload(points, normals, payload, queries, 0.0)
        all_ok = all_ok and out.shape == (M, D) and bool(torch.isfinite(out).all())
    _record(results, "pn_d_paths", all_ok)


def check_pn_edge_cases(
    points, normals, queries, epsilon: float, dipole_kernel: str, results: list
) -> None:
    N = len(points)
    D = 4
    # 1. Zero payload -> zero
    out = _run_pn_payload(
        points, normals, np.zeros((N, D), np.float32), queries, epsilon, dipole_kernel=dipole_kernel
    )
    _record(results, f"pn_edge_zero_{dipole_kernel}", bool(np.allclose(_to_numpy(out), 0.0, atol=1e-8)))

    # 2. NaN propagation
    pl = np.ones((N, D), np.float32)
    pl[0, 0] = np.nan
    out = _run_pn_payload(points, normals, pl, queries, epsilon, dipole_kernel=dipole_kernel)
    _record(results, f"pn_edge_nan_{dipole_kernel}", bool(np.isnan(_to_numpy(out)[:, 0]).all()))

    # 3. Single primitive, single query (world-space epsilon)
    rng = np.random.default_rng(501)
    p1 = rng.standard_normal((1, 3)).astype(np.float32)
    n1 = rng.standard_normal((1, 3)).astype(np.float32)
    q1 = rng.standard_normal((1, 3)).astype(np.float32) * 0.5
    pl1 = rng.standard_normal((1, D)).astype(np.float32)
    out = _run_pn_payload(p1, n1, pl1, q1, epsilon, dipole_kernel=dipole_kernel)
    ref = (
        ref_pn_winding_matrix(p1, n1, q1, epsilon, dipole_kernel=dipole_kernel) @ _t(pl1)
    ).numpy()
    cmp = _compare_arrays(_to_numpy(out), ref, rtol=1e-3, atol=1e-4)
    _record(results, f"pn_edge_single_{dipole_kernel}", cmp["passed"], **cmp)

    # 4. Query exactly at primitive position (eps > 0 -> finite, 0)
    out = _run_pn_payload(
        points[:1],
        normals[:1],
        np.ones((1, D), np.float32),
        points[:1],
        max(epsilon, 0.02),
        dipole_kernel=dipole_kernel,
    )
    arr = _to_numpy(out)
    ok = bool(np.isfinite(arr).all()) and bool(np.allclose(arr, 0.0, atol=1e-6))
    _record(results, f"pn_edge_at_prim_{dipole_kernel}", ok)


def check_single_prim_sweep(dipole_kernel: str, results: list) -> None:
    """Sweep a single PN primitive across all t = dist / eps transitions."""
    eps = 0.05
    p = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    n = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    payload = np.array([[1.0]], dtype=np.float32)

    t_values = [
        1e-4, 0.01, 0.05, 0.099, 0.101, 0.25, 0.5, 0.99, 1.0, 1.01,
        1.5, 2.0, 3.0, 3.99, 4.01, 6.0, 20.0,
    ]
    worst_rel = 0.0
    for t in t_values:
        q = np.array([[t * eps, 0.0, 0.0]], dtype=np.float32)
        ref_val = float(ref_pn_winding_matrix(p, n, q, eps, dipole_kernel=dipole_kernel)[0, 0])
        cuda_val = float(
            _to_numpy(_run_pn_payload(p, n, payload, q, eps, dipole_kernel=dipole_kernel))[0, 0]
        )
        rel = abs(cuda_val - ref_val) / max(abs(ref_val), 1e-30)
        worst_rel = max(worst_rel, rel)
    _record(results, f"single_prim_sweep_{dipole_kernel}", worst_rel < 5e-4, worst_rel=worst_rel)


def check_tri_reference(triangles, queries, epsilon_values, D_values, results: list) -> None:
    N = len(triangles)
    for eps in epsilon_values:
        w_ref = ref_tri_winding_matrix(triangles, queries, eps)
        for D in D_values:
            rng = np.random.default_rng(700 + D + int(eps * 10000))
            payload = rng.standard_normal((N, D)).astype(np.float32)
            out = _run_tri_payload(triangles, payload, queries, eps)
            ref = (w_ref @ _t(payload)).numpy()
            cmp = _compare_arrays(_to_numpy(out), ref, rtol=2e-3, atol=2e-4)
            _record(results, f"tri_eps{eps:g}_D{D}", cmp["passed"], **cmp)


def check_tri_ones_equals_winding(
    triangles, queries, epsilon_values, D_values, results: list
) -> None:
    N = len(triangles)
    for eps in epsilon_values:
        wn = _run_tri_winding(triangles, queries, eps)
        for D in D_values:
            payload_ones = np.ones((N, D), np.float32)
            out = _run_tri_payload(triangles, payload_ones, queries, eps, use_kahan=True)
            arr = _to_numpy(out)
            cmp = _compare_arrays(arr[:, 0], wn, rtol=3e-3, atol=3e-4)
            all_cols_ok = (
                True
                if D == 1
                else bool(np.allclose(arr, arr[:, [0]] * np.ones((1, D), np.float32), rtol=1e-6, atol=1e-7))
            )
            _record(results, f"tri_ones_eps{eps:g}_D{D}", cmp["passed"] and all_cols_ok, **cmp)


def check_tri_linearity(triangles, queries, epsilon_values, results: list) -> None:
    N = len(triangles)
    D = 8
    rng = np.random.default_rng(801)
    v1 = rng.standard_normal((N, D)).astype(np.float32)
    v2 = rng.standard_normal((N, D)).astype(np.float32)
    a, b = 1.7, -0.83
    vc = (a * v1 + b * v2).astype(np.float32)
    for eps in epsilon_values:
        f1 = _to_numpy(_run_tri_payload(triangles, v1, queries, eps))
        f2 = _to_numpy(_run_tri_payload(triangles, v2, queries, eps))
        fc = _to_numpy(_run_tri_payload(triangles, vc, queries, eps))
        cmp = _compare_arrays(fc, a * f1 + b * f2, rtol=1e-4, atol=1e-4)
        _record(results, f"tri_linearity_eps{eps:g}", cmp["passed"], **cmp)


def check_tri_edge_cases(triangles, queries, epsilon: float, results: list) -> None:
    N = len(triangles)
    D = 4
    out = _run_tri_payload(triangles, np.zeros((N, D), np.float32), queries, epsilon)
    _record(results, "tri_edge_zero", bool(np.allclose(_to_numpy(out), 0.0, atol=1e-8)))

    pl = np.ones((N, D), np.float32)
    pl[0, 0] = np.nan
    out = _run_tri_payload(triangles, pl, queries, epsilon)
    _record(results, "tri_edge_nan", bool(np.isnan(_to_numpy(out)[:, 0]).all()))

    # Single triangle, single query (world-space epsilon)
    tri1 = triangles[:1].copy()
    rng = np.random.default_rng(901)
    q1 = (tri1[0].mean(0) + rng.standard_normal(3) * 0.05).astype(np.float32)
    pl1 = rng.standard_normal((1, D)).astype(np.float32)
    out = _run_tri_payload(tri1, pl1, q1[None, :], epsilon)
    ref = (ref_tri_winding_matrix(tri1, q1[None, :], epsilon) @ _t(pl1)).numpy()
    cmp = _compare_arrays(_to_numpy(out), ref, rtol=2e-3, atol=2e-4)
    _record(results, "tri_edge_single", cmp["passed"], **cmp)

    # Query at triangle centroid (RegCompactConv eps>0 -> finite, exact 0)
    centroid = triangles[0].mean(0).reshape(1, 3).astype(np.float32)
    out = _run_tri_payload(triangles[:1], np.ones((1, D), np.float32), centroid, max(epsilon, 0.02))
    arr = _to_numpy(out)
    _record(results, "tri_edge_at_centroid", bool(np.isfinite(arr).all()) and bool(np.allclose(arr, 0.0, atol=1e-5)))


def check_mesh_vs_triangle_soup(
    vertices, indices, queries, epsilon_values, D_values, results: list
) -> None:
    triangles = vertices[indices]
    N = len(triangles)
    for eps in epsilon_values:
        for D in D_values:
            rng = np.random.default_rng(1000 + D + int(eps * 10000))
            payload = rng.standard_normal((N, D)).astype(np.float32)
            out_mesh = _to_numpy(_run_mesh_payload(vertices, indices, payload, queries, eps))
            out_soup = _to_numpy(_run_tri_payload(triangles, payload, queries, eps))
            cmp = _compare_arrays(out_mesh, out_soup, rtol=1e-6, atol=1e-6)
            _record(results, f"mesh_soup_eps{eps:g}_D{D}", cmp["passed"], **cmp)


def check_mesh_ones_equals_winding(
    vertices, indices, queries, epsilon: float, results: list
) -> None:
    N = len(indices)
    wn = _run_mesh_winding(vertices, indices, queries, epsilon)
    out = _run_mesh_payload(vertices, indices, np.ones((N, 1), np.float32), queries, epsilon, use_kahan=True)
    cmp = _compare_arrays(_to_numpy(out)[:, 0], wn, rtol=3e-3, atol=3e-4)
    _record(results, "mesh_ones", cmp["passed"], **cmp)


def check_kahan_consistency(points, normals, queries, epsilon: float, results: list) -> None:
    N = len(points)
    D = 8
    payload = np.random.default_rng(1100).standard_normal((N, D)).astype(np.float32)
    out_off = _to_numpy(_run_pn_payload(points, normals, payload, queries, epsilon, use_kahan=False))
    out_on = _to_numpy(_run_pn_payload(points, normals, payload, queries, epsilon, use_kahan=True))
    cmp = _compare_arrays(out_on, out_off, rtol=1e-4, atol=1e-5)
    _record(results, "pn_kahan_consistency", cmp["passed"], **cmp)


def generate_queries(vertices: np.ndarray, num_queries: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lo = vertices.min(axis=0)
    hi = vertices.max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    return rng.uniform(lo - 0.5 * diag, hi + 0.5 * diag, size=(num_queries, 3)).astype(np.float32)


# =============================================================================
# Pytest test suite (requires CUDA)
# =============================================================================
def _sphere_scene(n_queries: int = 80, seed: int = 42):
    vertices, indices = make_synthetic_sphere(n_theta=14, n_phi=9, radius=1.0)
    triangles = vertices[indices]
    pts, unit_n, areas = mesh_to_point_surfels(vertices, indices)
    scaled_normals = (unit_n * areas[:, None]).astype(np.float32)
    queries = generate_queries(vertices, n_queries, seed)
    return vertices, indices, triangles, pts, scaled_normals, queries


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dipole_kernel", DIPOLE_KERNELS)
def test_pn_payload_forward_reference_and_invariants(dipole_kernel: str) -> None:
    _, _, _, pts, sn, queries = _sphere_scene(n_queries=80, seed=42)
    results: list[CheckResult] = []
    eps_vals = [0.0, 0.02, 0.15]
    d_vals = [1, 3, 4, 8, 16, 33, 64]
    check_pn_reference(pts, sn, queries, eps_vals, d_vals, dipole_kernel, results)
    check_pn_ones_equals_winding(pts, sn, queries, [0.0, 0.05], [1, 4, 16], dipole_kernel, results)
    check_pn_linearity(pts, sn, queries, [0.0, 0.05], dipole_kernel, results)
    check_pn_far_field_is_sharp(pts, sn, queries, [0.02, 0.1], dipole_kernel, results)
    check_pn_edge_cases(pts, sn, queries, 0.05, dipole_kernel, results)
    check_single_prim_sweep(dipole_kernel, results)
    if dipole_kernel == "gaussian":
        check_pn_d_paths(pts, sn, queries, results)
        check_kahan_consistency(pts, sn, queries, 0.05, results)
    failed = [r for r in results if not r.passed]
    assert not failed, f"Failed PN({dipole_kernel}) payload forward tests: {failed}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tri_and_mesh_payload_forward_reference_and_invariants() -> None:
    verts, idx, tris, _, _, queries = _sphere_scene(n_queries=80, seed=43)
    results: list[CheckResult] = []
    eps_vals = [0.0, 0.02, 0.15]
    d_vals = [1, 3, 4, 8, 16, 33, 64]
    check_tri_reference(tris, queries, eps_vals, d_vals, results)
    check_tri_ones_equals_winding(tris, queries, [0.0, 0.05], [1, 4, 16], results)
    check_tri_linearity(tris, queries, [0.0, 0.05], results)
    check_tri_edge_cases(tris, queries, 0.05, results)
    check_mesh_vs_triangle_soup(verts, idx, queries, [0.0, 0.05], [1, 4, 33], results)
    check_mesh_ones_equals_winding(verts, idx, queries, 0.05, results)
    failed = [r for r in results if not r.passed]
    assert not failed, f"Failed Tri/Mesh payload forward tests: {failed}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dipole_kernel", DIPOLE_KERNELS)
def test_payload_forward_per_primitive_and_area_scale(dipole_kernel: str) -> None:
    """Verify per-primitive (N,) epsilon and area-scaled epsilon_i = c*sqrt(A_i)
    for PointNormal, Triangle soup, and Mesh brute-force payload forward."""
    verts, idx, tris, pts, sn, queries = _sphere_scene(n_queries=64, seed=44)
    rng = np.random.default_rng(77)
    N = len(pts)
    D = 5
    payload = rng.standard_normal((N, D)).astype(np.float32)
    eps_vec = rng.uniform(0.02, 0.25, size=(N,)).astype(np.float32)
    c_scale = 0.75

    # PN per-primitive
    out_pn_pp = _to_numpy(
        _run_pn_payload(pts, sn, payload, queries, eps_vec, dipole_kernel=dipole_kernel)
    )
    ref_pn_pp = (
        ref_pn_winding_matrix(pts, sn, queries, eps_vec, dipole_kernel=dipole_kernel) @ _t(payload)
    ).numpy()
    assert _compare_arrays(out_pn_pp, ref_pn_pp, rtol=1e-3, atol=1e-4)["passed"]

    # PN area-scale
    out_pn_as = _to_numpy(
        _run_pn_payload(
            pts, sn, payload, queries, 0.0, epsilon_area_scale=c_scale, dipole_kernel=dipole_kernel
        )
    )
    eps_pn_as = c_scale * torch.sqrt(pn_areas_f64(_t(sn)))
    ref_pn_as = (
        ref_pn_winding_matrix_f64(_t(pts), _t(sn), _t(queries), eps_pn_as, dipole_kernel=dipole_kernel)
        @ _t(payload)
    ).numpy()
    assert _compare_arrays(out_pn_as, ref_pn_as, rtol=1e-3, atol=1e-4)["passed"]

    if dipole_kernel == "gaussian":
        # Triangle soup & Mesh per-primitive
        out_tri_pp = _to_numpy(_run_tri_payload(tris, payload, queries, eps_vec))
        out_mesh_pp = _to_numpy(_run_mesh_payload(verts, idx, payload, queries, eps_vec))
        ref_tri_pp = (ref_tri_winding_matrix(tris, queries, eps_vec) @ _t(payload)).numpy()
        assert _compare_arrays(out_tri_pp, ref_tri_pp, rtol=2e-3, atol=2e-4)["passed"]
        assert _compare_arrays(out_mesh_pp, out_tri_pp, rtol=1e-6, atol=1e-6)["passed"]

        # Triangle soup & Mesh area-scale
        out_tri_as = _to_numpy(_run_tri_payload(tris, payload, queries, 0.0, epsilon_area_scale=c_scale))
        out_mesh_as = _to_numpy(_run_mesh_payload(verts, idx, payload, queries, 0.0, epsilon_area_scale=c_scale))
        eps_tri_as = c_scale * torch.sqrt(triangle_areas_f64(_t(tris)))
        ref_tri_as = (ref_tri_winding_matrix_f64(_t(tris), _t(queries), eps_tri_as) @ _t(payload)).numpy()
        assert _compare_arrays(out_tri_as, ref_tri_as, rtol=2e-3, atol=2e-4)["passed"]
        assert _compare_arrays(out_mesh_as, out_tri_as, rtol=1e-6, atol=1e-6)["passed"]


# =============================================================================
# CLI entry point
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate brute-force payload forward kernels against float64 PyTorch reference."
    )
    parser.add_argument("--obj_file", type=str, default=None)
    parser.add_argument("--n_queries", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epsilon", type=float, default=DEFAULT_EPSILON)
    parser.add_argument(
        "--epsilon_values",
        type=str,
        default=",".join(str(e) for e in DEFAULT_EPSILON_SWEEP),
    )
    parser.add_argument(
        "--d_values", type=str, default=",".join(str(d) for d in DEFAULT_D_VALUES)
    )
    parser.add_argument(
        "--dipole_kernel",
        type=str,
        choices=["gaussian", "compact", "all"],
        default="all",
    )
    args = parser.parse_args()

    set_seeds(args.seed)
    if args.obj_file:
        import igl

        v, _, _, f, _, _ = igl.readOBJ(args.obj_file)
        vertices = np.ascontiguousarray(v, dtype=np.float32)
        indices = np.ascontiguousarray(f, dtype=np.uint32)
    else:
        vertices, indices = make_synthetic_sphere()

    triangles = vertices[indices]
    pts, unit_n, areas = mesh_to_point_surfels(vertices, indices)
    scaled_normals = (unit_n * areas[:, None]).astype(np.float32)
    queries = generate_queries(vertices, args.n_queries, args.seed)
    eps_values = [float(x) for x in args.epsilon_values.split(",") if x.strip()]
    D_values = [int(x) for x in args.d_values.split(",") if x.strip()]
    dk_list = list(DIPOLE_KERNELS) if args.dipole_kernel == "all" else [args.dipole_kernel]

    results: list[CheckResult] = []
    t0 = time()
    for dk in dk_list:
        check_pn_reference(pts, scaled_normals, queries, eps_values, D_values, dk, results)
        check_pn_ones_equals_winding(pts, scaled_normals, queries, eps_values, [1, 4, 16], dk, results)
        check_pn_linearity(pts, scaled_normals, queries, eps_values, dk, results)
        check_pn_far_field_is_sharp(pts, scaled_normals, queries, eps_values, dk, results)
        check_pn_edge_cases(pts, scaled_normals, queries, args.epsilon, dk, results)
        check_single_prim_sweep(dk, results)
    check_pn_d_paths(pts, scaled_normals, queries, results)
    check_kahan_consistency(pts, scaled_normals, queries, args.epsilon, results)

    check_tri_reference(triangles, queries, eps_values, D_values, results)
    check_tri_ones_equals_winding(triangles, queries, eps_values, [1, 4, 16], results)
    check_tri_linearity(triangles, queries, eps_values, results)
    check_tri_edge_cases(triangles, queries, args.epsilon, results)
    check_mesh_vs_triangle_soup(vertices, indices, queries, eps_values, [1, 4, 33], results)
    check_mesh_ones_equals_winding(vertices, indices, queries, args.epsilon, results)

    elapsed = time() - t0
    n_pass = sum(1 for r in results if r.passed)
    print(f"SUMMARY: {n_pass}/{len(results)} passed in {elapsed:.2f}s")
    for r in results:
        if not r.passed:
            print(f"  FAIL: {r.name} {r.details}")
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()
