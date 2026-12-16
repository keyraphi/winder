"""Verify analytical CUDA brute-force winding numbers and gradients
(geometry, query, scalar/per-primitive/area-scaled epsilon) against
PyTorch float64 autograd.

Covers:
  - Triangle soup (exact sharp & RegCompactConv 3D radial compact convolution)
  - Shared-vertex Mesh (exact sharp & RegCompactConv)
  - PointNormal surfels (Gaussian 5th-order Taylor + t < 4.0 cutoff,
    and opt-in C^2 compact dipole kernel)

Runnable both via pytest (`pytest scripts/tests/test_brute_force_winding.py`)
and as a standalone CLI script (`python scripts/tests/test_brute_force_winding.py`).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Callable, Optional

import numpy as np
import pytest
import torch
import torch.nn.functional as F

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
# Constants
# =============================================================================
DEFAULT_EPSILON: float = 0.02
DIPOLE_KERNELS: tuple[str, ...] = ("gaussian", "compact")


# =============================================================================
# Geometry & query helpers
# =============================================================================
def generate_queries(
    vertices: np.ndarray,
    indices: np.ndarray,
    mode: str,
    num_queries: int = 100,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Sample query points with the given strategy (random/grid/near_surface/adversarial)."""
    if rng is None:
        rng = np.random.default_rng(0)

    min_box = vertices.min(axis=0)
    max_box = vertices.max(axis=0)
    diag = float(np.linalg.norm(max_box - min_box))
    pad_min = min_box - 0.5 * diag
    pad_max = max_box + 0.5 * diag

    if mode == "random":
        return rng.uniform(pad_min, pad_max, (num_queries, 3)).astype(np.float32)

    if mode == "grid":
        side = int(np.ceil(num_queries ** (1 / 3)))
        x = np.linspace(pad_min[0], pad_max[0], side)
        y = np.linspace(pad_min[1], pad_max[1], side)
        z = np.linspace(pad_min[2], pad_max[2], side)
        gx, gy, gz = np.meshgrid(x, y, z)
        return np.stack([gx.ravel(), gy.ravel(), gz.ravel()], -1)[:num_queries].astype(
            np.float32
        )

    def _sample_barycentric(
        tri_v: np.ndarray, k: int, rng: np.random.Generator
    ) -> np.ndarray:
        u = rng.random((k, 1))
        v = rng.random((k, 1))
        flip = (u + v) > 1
        u = np.where(flip, 1 - u, u)
        v = np.where(flip, 1 - v, v)
        w = 1 - u - v
        return u * tri_v[:, 0, :] + v * tri_v[:, 1, :] + w * tri_v[:, 2, :]

    def _tri_normals(tri_v: np.ndarray) -> np.ndarray:
        e1 = tri_v[:, 1, :] - tri_v[:, 0, :]
        e2 = tri_v[:, 2, :] - tri_v[:, 0, :]
        n = np.cross(e1, e2)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-30
        return n

    if mode == "near_surface":
        tri = rng.integers(0, len(indices), size=num_queries)
        tri_v = vertices[indices[tri]]
        pts = _sample_barycentric(tri_v, num_queries, rng)
        n = _tri_normals(tri_v)
        mag = diag * (10.0 ** rng.uniform(-3.0, -1.0, size=(num_queries, 1)))
        sign = (2 * rng.integers(0, 2, size=(num_queries, 1)) - 1).astype(np.float64)
        return (pts + n * (sign * mag)).astype(np.float32)

    if mode == "adversarial":
        k = max(1, num_queries // 7)
        k_v = k_e = k_f = k_n = k_m = k_r = k
        k_i = max(1, num_queries - 6 * k)

        vi = rng.integers(0, len(vertices), size=k_v)
        on_v = vertices[vi]

        ei = rng.integers(0, len(indices) * 3, size=k_e)
        tid, eid = ei // 3, ei % 3
        a = indices[tid, eid]
        b = indices[tid, (eid + 1) % 3]
        t = rng.random((k_e, 1))
        on_e = (1 - t) * vertices[a] + t * vertices[b]

        fi = rng.integers(0, len(indices), size=k_f)
        on_f = _sample_barycentric(vertices[indices[fi]], k_f, rng)

        ni = rng.integers(0, len(indices), size=k_n)
        tri_v = vertices[indices[ni]]
        pts = _sample_barycentric(tri_v, k_n, rng)
        n = _tri_normals(tri_v)
        mag = diag * (10.0 ** rng.uniform(-4.0, -1.0, size=(k_n, 1)))
        sign = (2 * rng.integers(0, 2, size=(k_n, 1)) - 1).astype(np.float64)
        near_perp = pts + n * (sign * mag)
        near_tang = pts + 0.1 * diag * rng.standard_normal((k_n, 3))
        near = np.where(rng.random((k_n, 1)) < 0.5, near_perp, near_tang)

        ext_min = pad_max + 0.1 * diag
        ext_max = pad_max + 1.0 * diag
        mid_ext = rng.uniform(ext_min, ext_max, (k_m, 3))
        mid_int = rng.uniform(pad_min, pad_max, (k_m, 3))
        far = rng.uniform(3 * pad_min, 3 * pad_max, (k_r, 3))
        deep_int = rng.uniform(pad_min, pad_max, (k_i, 3))

        out = np.concatenate(
            [on_v, on_e, on_f, near, mid_ext, mid_int, far, deep_int], axis=0
        )
        rng.shuffle(out, axis=0)
        return out[:num_queries].astype(np.float32)

    raise ValueError(f"Unknown mode: {mode}")


# =============================================================================
# Reference implementations (float64 PyTorch autograd via _ref_kernels)
# =============================================================================
def pytorch_triangle_winding_grads_chunked_64(
    triangles: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    eps_tensor: torch.Tensor,
    chunk_size: int = 50,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact float64 autograd gradients w.r.t. triangle-soup vertices and eps."""
    v = triangles.clone().detach().requires_grad_(True)
    num_queries = queries.shape[0]
    use_eps = bool((eps_tensor.detach() > 0.0).any())

    for i in range(0, num_queries, chunk_size):
        q_chunk = queries[i : i + chunk_size]
        g_chunk = grad_output[i : i + chunk_size]
        w = ref_tri_winding_matrix_f64(v, q_chunk, eps_tensor if use_eps else 0.0)
        loss_chunk = torch.sum(w * g_chunk[:, None])
        loss_chunk.backward()

    return v.grad, (eps_tensor.grad if use_eps else None)


def pytorch_mesh_winding_grads_chunked_64(
    vertices: torch.Tensor,
    indices: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    eps_tensor: torch.Tensor,
    chunk_size: int = 50,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Float64 autograd gradients for a shared-vertex indexed mesh."""
    v = vertices.clone().detach().requires_grad_(True)
    num_queries = queries.shape[0]
    use_eps = bool((eps_tensor.detach() > 0.0).any())

    for i in range(0, num_queries, chunk_size):
        q_chunk = queries[i : i + chunk_size]
        g_chunk = grad_output[i : i + chunk_size]
        tri_v = v[indices]
        w = ref_tri_winding_matrix_f64(tri_v, q_chunk, eps_tensor if use_eps else 0.0)
        loss_chunk = torch.sum(w * g_chunk[:, None])
        loss_chunk.backward()

    return v.grad, (eps_tensor.grad if use_eps else None)


def pytorch_point_normal_grads_chunked_64(
    points: torch.Tensor,
    normals: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    eps_tensor: torch.Tensor,
    dipole_kernel: str = "gaussian",
    chunk_size: int = 50,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Float64 autograd gradients for point-normal surfels."""
    p = points.clone().detach().requires_grad_(True)
    n = normals.clone().detach().requires_grad_(True)
    num_queries = queries.shape[0]
    use_eps = bool((eps_tensor.detach() > 0.0).any())

    for i in range(0, num_queries, chunk_size):
        q_chunk = queries[i : i + chunk_size]
        g_chunk = grad_output[i : i + chunk_size]
        w = ref_pn_winding_matrix_f64(
            p,
            n,
            q_chunk,
            eps_tensor if use_eps else 0.0,
            dipole_kernel=dipole_kernel,
        )
        loss_chunk = torch.sum(w * g_chunk[:, None])
        loss_chunk.backward()

    return p.grad, n.grad, (eps_tensor.grad if use_eps else None)


def pytorch_triangle_query_grads_chunked_64(
    triangles: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    eps_tensor: torch.Tensor,
    chunk_size: int = 50,
) -> torch.Tensor:
    """Float64 autograd gradient w.r.t. triangle-soup query positions."""
    q = queries.clone().detach().requires_grad_(True)
    num_queries = queries.shape[0]
    eps_val = eps_tensor.detach()

    for i in range(0, num_queries, chunk_size):
        q_chunk = q[i : i + chunk_size]
        g_chunk = grad_output[i : i + chunk_size]
        w = ref_tri_winding_matrix_f64(triangles, q_chunk, eps_val)
        loss_chunk = torch.sum(w * g_chunk[:, None])
        loss_chunk.backward()

    return q.grad


def pytorch_mesh_query_grads_chunked_64(
    vertices: torch.Tensor,
    indices: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    eps_tensor: torch.Tensor,
    chunk_size: int = 50,
) -> torch.Tensor:
    """Float64 autograd gradient w.r.t. mesh query positions."""
    return pytorch_triangle_query_grads_chunked_64(
        vertices[indices], queries, grad_output, eps_tensor, chunk_size=chunk_size
    )


def pytorch_point_normal_query_grads_chunked_64(
    points: torch.Tensor,
    normals: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    eps_tensor: torch.Tensor,
    dipole_kernel: str = "gaussian",
    chunk_size: int = 50,
) -> torch.Tensor:
    """Float64 autograd gradient w.r.t. point-normal query positions."""
    q = queries.clone().detach().requires_grad_(True)
    num_queries = queries.shape[0]
    eps_val = eps_tensor.detach()

    for i in range(0, num_queries, chunk_size):
        q_chunk = q[i : i + chunk_size]
        g_chunk = grad_output[i : i + chunk_size]
        w = ref_pn_winding_matrix_f64(
            points, normals, q_chunk, eps_val, dipole_kernel=dipole_kernel
        )
        loss_chunk = torch.sum(w * g_chunk[:, None])
        loss_chunk.backward()

    return q.grad


def pytorch_triangle_winding_forward_chunked_64(
    triangles: torch.Tensor,
    queries: torch.Tensor,
    eps_tensor: torch.Tensor,
    chunk_size: int = 50,
) -> torch.Tensor:
    """Exact float64 forward winding numbers for a triangle soup."""
    num_queries = queries.shape[0]
    out = torch.zeros(num_queries, dtype=torch.float64, device=queries.device)
    eps_val = eps_tensor.detach()
    with torch.no_grad():
        for i in range(0, num_queries, chunk_size):
            w = ref_tri_winding_matrix_f64(triangles, queries[i : i + chunk_size], eps_val)
            out[i : i + chunk_size] = w.sum(dim=-1)
    return out


def pytorch_mesh_winding_forward_chunked_64(
    vertices: torch.Tensor,
    indices: torch.Tensor,
    queries: torch.Tensor,
    eps_tensor: torch.Tensor,
    chunk_size: int = 50,
) -> torch.Tensor:
    """Exact float64 forward winding numbers for a shared-vertex mesh."""
    return pytorch_triangle_winding_forward_chunked_64(
        vertices[indices], queries, eps_tensor, chunk_size=chunk_size
    )


def pytorch_point_normal_winding_forward_chunked_64(
    points: torch.Tensor,
    normals: torch.Tensor,
    queries: torch.Tensor,
    eps_tensor: torch.Tensor,
    dipole_kernel: str = "gaussian",
    chunk_size: int = 50,
) -> torch.Tensor:
    """Exact float64 forward winding numbers for point-normal surfels."""
    num_queries = queries.shape[0]
    out = torch.zeros(num_queries, dtype=torch.float64, device=queries.device)
    eps_val = eps_tensor.detach()
    with torch.no_grad():
        for i in range(0, num_queries, chunk_size):
            w = ref_pn_winding_matrix_f64(
                points,
                normals,
                queries[i : i + chunk_size],
                eps_val,
                dipole_kernel=dipole_kernel,
            )
            out[i : i + chunk_size] = w.sum(dim=-1)
    return out


# =============================================================================
# Validation helpers
# =============================================================================
def validate_gradients(
    cuda_grads: torch.Tensor,
    ref_grads: torch.Tensor,
    label: str,
    signal_threshold: float = 1e-5,
    abs_tol: float = 1e-5,
    rel_norm_tol: float = 5e-4,
    cosine_tol: float = 0.9999,
    masked_mean_rel_tol: float = 5e-4,
    masked_p99_rel_tol: float = 2e-2,
    per_vec_cos_p01_tol: float = 0.99,
    hist_bins: int = 0,
) -> bool:
    """Compare two vector fields of gradients and print a detailed report."""
    cuda_grads = cuda_grads.detach().reshape([-1, 3]).float()
    ref_grads = ref_grads.detach().reshape([-1, 3]).float()
    cuda_flat = cuda_grads.reshape(-1)
    ref_flat = ref_grads.reshape(-1)

    abs_diff = (cuda_flat - ref_flat).abs()
    max_ref_signal = ref_flat.abs().max().item()
    max_cuda_signal = cuda_flat.abs().max().item()
    max_abs_err = abs_diff.max().item()
    mean_abs_err = abs_diff.mean().item()

    norm_diff = torch.linalg.norm(cuda_flat - ref_flat).item()
    norm_ref = torch.linalg.norm(ref_flat).item()
    norm_cuda = torch.linalg.norm(cuda_flat).item()

    has_active_signal = max_ref_signal > signal_threshold

    print(f"\n=== Gradient Validation Results: {label} ===")
    print(f"  Shape:                       {tuple(ref_grads.shape)} ({ref_flat.numel()} scalars)")
    print(f"  Reference Signal Max |g|:    {max_ref_signal:.6e}")
    print(f"  CUDA Signal Max |g|:         {max_cuda_signal:.6e}")
    print(f"  Max Absolute Error:          {max_abs_err:.6e}")
    print(f"  Mean Absolute Error:         {mean_abs_err:.6e}")

    if not has_active_signal:
        passed = max_abs_err < abs_tol
        return passed

    if norm_ref > 0.0 and norm_cuda > 0.0:
        global_cosine = torch.dot(cuda_flat, ref_flat).item() / (norm_ref * norm_cuda)
    else:
        global_cosine = float("nan")
    global_rel_norm_err = norm_diff / (norm_ref + 1e-30)

    print(f"  Global Relative Norm Error:  {global_rel_norm_err:.6e}   (tol {rel_norm_tol:.1e})")
    print(f"  Global Cosine Similarity:    {global_cosine:.8f}   (tol {cosine_tol})")

    mask = ref_flat.abs() > signal_threshold
    if mask.any():
        rel_err_m = abs_diff[mask] / ref_flat[mask].abs()
        mean_masked_rel = rel_err_m.mean().item()
        p99 = torch.quantile(rel_err_m, 0.99).item()
    else:
        rel_err_m = None
        mean_masked_rel = p99 = float("nan")

    ref_vec_norm = torch.linalg.norm(ref_grads, dim=1)
    cuda_vec_norm = torch.linalg.norm(cuda_grads, dim=1)
    vec_mask = (ref_vec_norm > signal_threshold) & (cuda_vec_norm > signal_threshold)
    if vec_mask.any():
        cos_vec = F.cosine_similarity(cuda_grads[vec_mask], ref_grads[vec_mask], dim=1)
        cos_vec_p01 = torch.quantile(cos_vec, 0.01).item()
    else:
        cos_vec_p01 = float("nan")

    if rel_err_m is not None and rel_err_m.numel() > 0 and hist_bins > 0:
        log_rel = torch.log10(rel_err_m + 1e-30)
        lo, hi = -9.0, 1.0
        hist = torch.histc(log_rel, bins=hist_bins, min=lo, max=hi)
        hist = hist / max(1, rel_err_m.numel())
        edges = torch.linspace(lo, hi, hist_bins + 1)
        for i in range(hist_bins):
            bar = "█" * int(round(hist[i].item() * 60))
            print(
                f"    10^[{edges[i].item():+5.2f}, {edges[i + 1].item():+5.2f}) : "
                f"{hist[i].item():7.4f}  {bar}"
            )

    def _ok(v: float, cmp: Callable[[float, float], bool], thr: float) -> bool:
        return True if math.isnan(v) else cmp(v, thr)

    checks = {
        "global_cosine": _ok(global_cosine, lambda a, b: a > b, cosine_tol),
        "rel_norm": _ok(global_rel_norm_err, lambda a, b: a < b, rel_norm_tol),
        "masked_mean_rel": _ok(mean_masked_rel, lambda a, b: a < b, masked_mean_rel_tol),
        "masked_p99_rel": _ok(p99, lambda a, b: a < b, masked_p99_rel_tol),
        "per_vec_cos_p01": _ok(cos_vec_p01, lambda a, b: a > b, per_vec_cos_p01_tol),
    }
    passed = all(checks.values())
    if not passed:
        failed = [k for k, v in checks.items() if not v]
        print(f"  FAILURE: {label} — failed checks: {', '.join(failed)}")
    return passed


def validate_scalar_gradient(
    cuda_grad: torch.Tensor,
    ref_grad: torch.Tensor,
    label: str,
    abs_tol: float = 1e-5,
    rel_tol: float = 2e-3,
) -> bool:
    """Compare two scalar (shape (1,)) gradients."""
    cuda_val = cuda_grad.detach().float().reshape(-1)[0].item()
    ref_val = ref_grad.detach().float().reshape(-1)[0].item()
    abs_err = abs(cuda_val - ref_val)
    denom = abs(ref_val) if abs(ref_val) > 1e-6 else 1e-6
    rel_err = abs_err / denom
    print(f"  [{label}] dL/d(eps): ref={ref_val:+.6e} cuda={cuda_val:+.6e} rel={rel_err:.3e}")
    return (abs_err < abs_tol) or (rel_err < rel_tol)


def _as_eps_tensor(eps_grad_64: Optional[torch.Tensor]) -> torch.Tensor:
    if eps_grad_64 is None:
        return torch.zeros(1, dtype=torch.float32)
    return eps_grad_64.detach().to(torch.float32).reshape(1)


def validate_forward_winding(
    cuda_wn: torch.Tensor,
    ref_wn: torch.Tensor,
    label: str,
    abs_tol: float = 5e-4,
    rel_norm_tol: float = 2e-4,
    rel_max_tol: float = 5e-3,
    signal_threshold: float = 1e-4,
) -> bool:
    """Compare forward winding numbers between CUDA and float64 reference."""
    cuda_flat = cuda_wn.detach().float().cpu().reshape(-1)
    ref_flat = ref_wn.detach().float().cpu().reshape(-1)

    abs_diff = (cuda_flat - ref_flat).abs()
    max_abs_err = abs_diff.max().item()
    norm_ref = torch.linalg.norm(ref_flat).item()
    norm_diff = torch.linalg.norm(cuda_flat - ref_flat).item()
    rel_norm_err = norm_diff / (norm_ref + 1e-30)

    signal_mask = ref_flat.abs() > signal_threshold
    if signal_mask.any():
        rel_err = abs_diff[signal_mask] / ref_flat[signal_mask].abs()
        max_rel_err = rel_err.max().item()
    else:
        max_rel_err = float("nan")

    print(
        f"  [{label}] fwd: max_abs={max_abs_err:.3e} rel_norm={rel_norm_err:.3e} "
        f"max_rel={max_rel_err:.3e}"
    )
    return (
        max_abs_err < abs_tol
        and rel_norm_err < rel_norm_tol
        and (math.isnan(max_rel_err) or max_rel_err < rel_max_tol)
    )


# =============================================================================
# Core verification runners (shared by CLI and pytest)
# =============================================================================
def check_triangle_gradients(
    vertices: np.ndarray,
    indices: np.ndarray,
    query_mode: str,
    query_count: int,
    epsilon: float,
    seed: int = 0,
) -> dict[str, bool]:
    """Verify triangle-soup forward, geometry, epsilon, and query gradients."""
    rng = np.random.default_rng(seed)
    triangles = vertices[indices]
    queries = generate_queries(vertices, indices, query_mode, query_count, rng=rng)
    grad_output = rng.standard_normal(size=(query_count,)).astype(np.float32)

    t_tensor = torch.from_numpy(triangles).to(torch.float32).cuda()
    q_tensor = torch.from_numpy(queries).to(torch.float32).cuda()
    g_out_tensor = torch.from_numpy(grad_output).to(torch.float32).cuda()
    cuda_grads = torch.empty_like(t_tensor)
    cuda_eps_grad = torch.zeros(1, dtype=torch.float32, device="cuda")
    cuda_q_grads = torch.empty_like(q_tensor)
    cuda_wn = torch.empty(query_count, dtype=torch.float32, device="cuda")

    stream = torch.cuda.current_stream().cuda_stream

    winder.brute_force_winding_number_grad_wrt_geometry_triangle_soup(
        g_out_tensor, t_tensor, q_tensor, cuda_grads, cuda_eps_grad, epsilon, stream
    )
    winder.brute_force_winding_numbers_grad_wrt_queries_triangle_soup(
        g_out_tensor, t_tensor, q_tensor, cuda_q_grads, epsilon, stream
    )
    winder.brute_force_winding_numbers_triangle_soup(
        t_tensor, q_tensor, cuda_wn, epsilon, stream
    )

    t_64 = t_tensor.to(torch.float64)
    q_64 = q_tensor.to(torch.float64)
    g_out_64 = g_out_tensor.to(torch.float64)

    eps_t = torch.tensor(epsilon, dtype=torch.float64, device="cuda", requires_grad=True)
    ref_grads_64, ref_eps_64 = pytorch_triangle_winding_grads_chunked_64(
        t_64, q_64, g_out_64, eps_tensor=eps_t
    )
    ref_q_64 = pytorch_triangle_query_grads_chunked_64(
        t_64, q_64, g_out_64, eps_tensor=torch.tensor(epsilon, dtype=torch.float64, device="cuda")
    )
    ref_wn_64 = pytorch_triangle_winding_forward_chunked_64(
        t_64, q_64, torch.tensor(epsilon, dtype=torch.float64, device="cuda")
    )

    ok_geom = validate_gradients(cuda_grads, ref_grads_64, f"Triangles eps={epsilon:g}")
    ok_eps = validate_scalar_gradient(
        cuda_eps_grad, _as_eps_tensor(ref_eps_64), f"Triangles eps={epsilon:g}"
    )
    ok_q = validate_gradients(cuda_q_grads, ref_q_64, f"Triangle query eps={epsilon:g}")
    ok_fwd = validate_forward_winding(cuda_wn, ref_wn_64, f"Triangle forward eps={epsilon:g}")
    return {"forward": ok_fwd, "primitive": ok_geom and ok_eps, "query": ok_q}


def check_mesh_gradients(
    vertices: np.ndarray,
    indices: np.ndarray,
    query_mode: str,
    query_count: int,
    epsilon: float,
    seed: int = 0,
) -> dict[str, bool]:
    """Verify shared-vertex mesh forward, geometry, epsilon, and query gradients."""
    rng = np.random.default_rng(seed)
    queries = generate_queries(vertices, indices, query_mode, query_count, rng=rng)
    grad_output = rng.standard_normal(size=(query_count,)).astype(np.float32)

    v_tensor = torch.from_numpy(vertices).to(torch.float32).cuda()
    idx_u32 = torch.from_numpy(indices.astype(np.uint32)).cuda()
    idx_i64 = torch.from_numpy(indices.astype(np.int64)).cuda()
    q_tensor = torch.from_numpy(queries).to(torch.float32).cuda()
    g_out_tensor = torch.from_numpy(grad_output).to(torch.float32).cuda()
    cuda_grads = torch.empty_like(v_tensor)
    cuda_eps_grad = torch.zeros(1, dtype=torch.float32, device="cuda")
    cuda_q_grads = torch.empty_like(q_tensor)
    cuda_wn = torch.empty(query_count, dtype=torch.float32, device="cuda")

    stream = torch.cuda.current_stream().cuda_stream

    winder.brute_force_winding_number_grad_wrt_geometry_mesh(
        g_out_tensor, v_tensor, idx_u32, q_tensor, cuda_grads, cuda_eps_grad, epsilon, stream
    )
    winder.brute_force_winding_numbers_grad_wrt_queries_mesh(
        g_out_tensor, v_tensor, idx_u32, q_tensor, cuda_q_grads, epsilon, stream
    )
    winder.brute_force_winding_numbers_mesh(
        v_tensor, idx_u32, q_tensor, cuda_wn, epsilon, stream
    )

    v_64 = v_tensor.to(torch.float64)
    q_64 = q_tensor.to(torch.float64)
    g_out_64 = g_out_tensor.to(torch.float64)

    eps_t = torch.tensor(epsilon, dtype=torch.float64, device="cuda", requires_grad=True)
    ref_grads_64, ref_eps_64 = pytorch_mesh_winding_grads_chunked_64(
        v_64, idx_i64, q_64, g_out_64, eps_tensor=eps_t
    )
    ref_q_64 = pytorch_mesh_query_grads_chunked_64(
        v_64, idx_i64, q_64, g_out_64, eps_tensor=torch.tensor(epsilon, dtype=torch.float64, device="cuda")
    )
    ref_wn_64 = pytorch_mesh_winding_forward_chunked_64(
        v_64, idx_i64, q_64, torch.tensor(epsilon, dtype=torch.float64, device="cuda")
    )

    ok_geom = validate_gradients(cuda_grads, ref_grads_64, f"Mesh eps={epsilon:g}")
    ok_eps = validate_scalar_gradient(
        cuda_eps_grad, _as_eps_tensor(ref_eps_64), f"Mesh eps={epsilon:g}"
    )
    ok_q = validate_gradients(cuda_q_grads, ref_q_64, f"Mesh query eps={epsilon:g}")
    ok_fwd = validate_forward_winding(cuda_wn, ref_wn_64, f"Mesh forward eps={epsilon:g}")
    return {"forward": ok_fwd, "primitive": ok_geom and ok_eps, "query": ok_q}


def check_point_normal_gradients(
    vertices: np.ndarray,
    indices: np.ndarray,
    query_mode: str,
    query_count: int,
    epsilon: float,
    dipole_kernel: str = "gaussian",
    seed: int = 0,
) -> dict[str, bool]:
    """Verify point-normal forward, geometry, epsilon, and query gradients."""
    rng = np.random.default_rng(seed)
    pts, normals, areas = mesh_to_point_surfels(vertices, indices)
    scaled_normals = normals * areas[..., None]
    queries = generate_queries(vertices, indices, query_mode, query_count, rng=rng)
    grad_output = rng.standard_normal(size=(query_count,)).astype(np.float32)

    p_tensor = torch.from_numpy(pts).to(torch.float32).cuda()
    n_tensor = torch.from_numpy(scaled_normals).to(torch.float32).cuda()
    q_tensor = torch.from_numpy(queries).to(torch.float32).cuda()
    g_out_tensor = torch.from_numpy(grad_output).to(torch.float32).cuda()
    cuda_grads = torch.empty([p_tensor.shape[0], 2, 3], dtype=torch.float32, device="cuda")
    cuda_eps_grad = torch.zeros(1, dtype=torch.float32, device="cuda")
    cuda_q_grads = torch.empty_like(q_tensor)
    cuda_wn = torch.empty(query_count, dtype=torch.float32, device="cuda")

    stream = torch.cuda.current_stream().cuda_stream

    winder.brute_force_winding_number_grad_wrt_geometry_point_normal(
        g_out_tensor,
        p_tensor,
        n_tensor,
        q_tensor,
        cuda_grads,
        cuda_eps_grad,
        epsilon,
        stream,
        dipole_kernel=dipole_kernel,
    )
    winder.brute_force_winding_numbers_grad_wrt_queries_point_normal(
        g_out_tensor,
        p_tensor,
        n_tensor,
        q_tensor,
        cuda_q_grads,
        epsilon,
        stream,
        dipole_kernel=dipole_kernel,
    )
    winder.brute_force_winding_numbers_point_normal(
        p_tensor,
        n_tensor,
        q_tensor,
        cuda_wn,
        epsilon,
        stream,
        dipole_kernel=dipole_kernel,
    )

    cuda_n_grads = cuda_grads[:, 0, :]
    cuda_p_grads = cuda_grads[:, 1, :]

    p_64 = p_tensor.to(torch.float64)
    n_64 = n_tensor.to(torch.float64)
    q_64 = q_tensor.to(torch.float64)
    g_out_64 = g_out_tensor.to(torch.float64)

    eps_t = torch.tensor(epsilon, dtype=torch.float64, device="cuda", requires_grad=True)
    ref_p_64, ref_n_64, ref_eps_64 = pytorch_point_normal_grads_chunked_64(
        p_64, n_64, q_64, g_out_64, eps_tensor=eps_t, dipole_kernel=dipole_kernel
    )
    ref_q_64 = pytorch_point_normal_query_grads_chunked_64(
        p_64,
        n_64,
        q_64,
        g_out_64,
        eps_tensor=torch.tensor(epsilon, dtype=torch.float64, device="cuda"),
        dipole_kernel=dipole_kernel,
    )
    ref_wn_64 = pytorch_point_normal_winding_forward_chunked_64(
        p_64,
        n_64,
        q_64,
        torch.tensor(epsilon, dtype=torch.float64, device="cuda"),
        dipole_kernel=dipole_kernel,
    )

    tag = f"PN({dipole_kernel}) eps={epsilon:g}"
    ok_n = validate_gradients(cuda_n_grads, ref_n_64, f"{tag} n")
    ok_p = validate_gradients(cuda_p_grads, ref_p_64, f"{tag} p")
    ok_eps = validate_scalar_gradient(cuda_eps_grad, _as_eps_tensor(ref_eps_64), f"{tag} eps")
    ok_q = validate_gradients(cuda_q_grads, ref_q_64, f"{tag} query")
    ok_fwd = validate_forward_winding(cuda_wn, ref_wn_64, f"{tag} forward")
    return {"forward": ok_fwd, "primitive": ok_n and ok_p and ok_eps, "query": ok_q}


# =============================================================================
# Mesh slicing helpers
# =============================================================================
def slice_mesh_in_half(
    vertices: np.ndarray, indices: np.ndarray, dim: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Keep triangles whose centroid is above the median along `dim`."""
    face_verts = vertices[indices]
    centroids = face_verts.mean(axis=1)
    split_plane = np.median(centroids[:, dim])
    mask = centroids[:, dim] > split_plane
    return vertices, indices[mask]


def drop_half_of_the_triangles(
    vertices: np.ndarray, indices: np.ndarray, rng: Optional[np.random.Generator] = None
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly drop half of the triangles (indices only)."""
    if rng is None:
        rng = np.random.default_rng(0)
    choice = rng.choice(np.arange(len(indices)), len(indices) // 2, replace=False)
    return vertices, indices[choice]


# =============================================================================
# Pytest test suite (requires CUDA)
# =============================================================================
def _open_sphere_fixture() -> tuple[np.ndarray, np.ndarray]:
    verts, idx = make_synthetic_sphere(n_theta=14, n_phi=9, radius=1.0)
    verts, idx = slice_mesh_in_half(verts, idx, dim=2)
    return verts, idx


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "epsilon,query_mode",
    [
        (0.0, "near_surface"),
        (0.02, "near_surface"),
        (0.15, "adversarial"),
    ],
)
def test_brute_force_triangle_soup_autograd(epsilon: float, query_mode: str) -> None:
    verts, idx = _open_sphere_fixture()
    res = check_triangle_gradients(verts, idx, query_mode, query_count=64, epsilon=epsilon, seed=11)
    assert res["forward"], f"Triangle forward failed (eps={epsilon}, mode={query_mode})"
    assert res["primitive"], f"Triangle primitive/eps grad failed (eps={epsilon}, mode={query_mode})"
    assert res["query"], f"Triangle query grad failed (eps={epsilon}, mode={query_mode})"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "epsilon,query_mode",
    [
        (0.0, "near_surface"),
        (0.02, "near_surface"),
        (0.15, "adversarial"),
    ],
)
def test_brute_force_mesh_autograd(epsilon: float, query_mode: str) -> None:
    verts, idx = _open_sphere_fixture()
    res = check_mesh_gradients(verts, idx, query_mode, query_count=64, epsilon=epsilon, seed=17)
    assert res["forward"], f"Mesh forward failed (eps={epsilon}, mode={query_mode})"
    assert res["primitive"], f"Mesh primitive/eps grad failed (eps={epsilon}, mode={query_mode})"
    assert res["query"], f"Mesh query grad failed (eps={epsilon}, mode={query_mode})"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dipole_kernel", DIPOLE_KERNELS)
@pytest.mark.parametrize(
    "epsilon,query_mode",
    [
        (0.0, "near_surface"),
        (0.05, "near_surface"),
        (0.20, "adversarial"),
    ],
)
def test_brute_force_point_normal_autograd(
    dipole_kernel: str, epsilon: float, query_mode: str
) -> None:
    verts, idx = _open_sphere_fixture()
    res = check_point_normal_gradients(
        verts,
        idx,
        query_mode,
        query_count=64,
        epsilon=epsilon,
        dipole_kernel=dipole_kernel,
        seed=23,
    )
    assert res["forward"], f"PN({dipole_kernel}) forward failed (eps={epsilon})"
    assert res["primitive"], f"PN({dipole_kernel}) primitive/eps grad failed (eps={epsilon})"
    assert res["query"], f"PN({dipole_kernel}) query grad failed (eps={epsilon})"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dipole_kernel", DIPOLE_KERNELS)
def test_brute_force_pn_per_primitive_and_area_scale_autograd(dipole_kernel: str) -> None:
    """Verify per-primitive (N,) epsilon and area-scaled epsilon_i = c*sqrt(||m_i||)
    against float64 torch.autograd for PointNormal brute force."""
    from winder.torch import winding_point_normals

    verts, idx = _open_sphere_fixture()
    pts_np, nrm_np, area_np = mesh_to_point_surfels(verts, idx)
    sn_np = nrm_np * area_np[:, None]
    rng = np.random.default_rng(31)
    q_np = generate_queries(verts, idx, "near_surface", 48, rng=rng)
    g_np = rng.standard_normal(48).astype(np.float32)

    # 1. Per-primitive (N,) epsilon
    eps_vec_np = rng.uniform(0.03, 0.25, size=(len(pts_np),)).astype(np.float32)
    p = torch.tensor(pts_np, device="cuda", requires_grad=True)
    n = torch.tensor(sn_np, device="cuda", requires_grad=True)
    q = torch.tensor(q_np, device="cuda", requires_grad=True)
    ev = torch.tensor(eps_vec_np, device="cuda", requires_grad=True)
    g = torch.tensor(g_np, device="cuda")

    wn = winding_point_normals(
        p, n, q, epsilon=ev, mode="brute_force", dipole_kernel=dipole_kernel
    )
    (wn * g).sum().backward()

    p64 = p.detach().double().requires_grad_(True)
    n64 = n.detach().double().requires_grad_(True)
    q64 = q.detach().double().requires_grad_(True)
    ev64 = ev.detach().double().requires_grad_(True)
    wn_ref = ref_pn_winding_matrix_f64(p64, n64, q64, ev64, dipole_kernel=dipole_kernel).sum(-1)
    (wn_ref * g.double()).sum().backward()

    assert validate_forward_winding(wn, wn_ref, f"PN({dipole_kernel}) per-prim fwd")
    assert validate_gradients(p.grad, p64.grad, f"PN({dipole_kernel}) per-prim dp")
    assert validate_gradients(n.grad, n64.grad, f"PN({dipole_kernel}) per-prim dn")
    assert validate_gradients(q.grad, q64.grad, f"PN({dipole_kernel}) per-prim dq")
    rel_ge = (ev.grad.double() - ev64.grad).norm().item() / (ev64.grad.norm().item() + 1e-30)
    assert rel_ge < 1e-3, f"PN({dipole_kernel}) per-prim grad_eps rel={rel_ge}"

    # 2. Area-derived epsilon_i = c * sqrt(||m_i||)
    p2 = torch.tensor(pts_np, device="cuda", requires_grad=True)
    n2 = torch.tensor(sn_np, device="cuda", requires_grad=True)
    q2 = torch.tensor(q_np, device="cuda", requires_grad=True)
    c_scale = torch.tensor(0.8, dtype=torch.float32, device="cuda", requires_grad=True)
    wn2 = winding_point_normals(
        p2, n2, q2, epsilon_area_scale=c_scale, mode="brute_force", dipole_kernel=dipole_kernel
    )
    (wn2 * g).sum().backward()

    p2_64 = p2.detach().double().requires_grad_(True)
    n2_64 = n2.detach().double().requires_grad_(True)
    q2_64 = q2.detach().double().requires_grad_(True)
    c64 = torch.tensor(0.8, dtype=torch.float64, device="cuda", requires_grad=True)
    eps_area = c64 * torch.sqrt(pn_areas_f64(n2_64))
    wn2_ref = ref_pn_winding_matrix_f64(
        p2_64, n2_64, q2_64, eps_area, dipole_kernel=dipole_kernel
    ).sum(-1)
    (wn2_ref * g.double()).sum().backward()

    assert validate_forward_winding(wn2, wn2_ref, f"PN({dipole_kernel}) area-scale fwd")
    assert validate_gradients(p2.grad, p2_64.grad, f"PN({dipole_kernel}) area-scale dp")
    assert validate_gradients(n2.grad, n2_64.grad, f"PN({dipole_kernel}) area-scale dn")
    assert validate_gradients(q2.grad, q2_64.grad, f"PN({dipole_kernel}) area-scale dq")
    assert validate_scalar_gradient(c_scale.grad, c64.grad, f"PN({dipole_kernel}) area-scale dc")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_brute_force_mesh_per_primitive_and_area_scale_autograd() -> None:
    """Verify per-primitive (N,) epsilon and area-scaled epsilon_i = c*sqrt(A_i)
    against float64 torch.autograd for Triangle soup and Mesh brute force."""
    from winder.torch import winding_mesh, winding_triangles

    verts, idx = _open_sphere_fixture()
    tris_np = verts[idx]
    rng = np.random.default_rng(37)
    q_np = generate_queries(verts, idx, "near_surface", 48, rng=rng)
    g_np = rng.standard_normal(48).astype(np.float32)
    g = torch.tensor(g_np, device="cuda")

    # 1. Triangle soup per-primitive (N,) epsilon
    eps_vec_np = rng.uniform(0.03, 0.25, size=(len(tris_np),)).astype(np.float32)
    t = torch.tensor(tris_np, device="cuda", requires_grad=True)
    q = torch.tensor(q_np, device="cuda", requires_grad=True)
    ev = torch.tensor(eps_vec_np, device="cuda", requires_grad=True)
    wn = winding_triangles(t, q, epsilon=ev, mode="brute_force")
    (wn * g).sum().backward()

    t64 = t.detach().double().requires_grad_(True)
    q64 = q.detach().double().requires_grad_(True)
    ev64 = ev.detach().double().requires_grad_(True)
    wn_ref = ref_tri_winding_matrix_f64(t64, q64, ev64).sum(-1)
    (wn_ref * g.double()).sum().backward()

    assert validate_forward_winding(wn, wn_ref, "Tri per-prim fwd")
    assert validate_gradients(t.grad, t64.grad, "Tri per-prim dv")
    assert validate_gradients(q.grad, q64.grad, "Tri per-prim dq")
    rel_ge = (ev.grad.double() - ev64.grad).norm().item() / (ev64.grad.norm().item() + 1e-30)
    assert rel_ge < 2e-3, f"Tri per-prim grad_eps rel={rel_ge}"

    # 2. Shared-vertex Mesh area-derived epsilon_i = c * sqrt(A_i)
    v = torch.tensor(verts, device="cuda", requires_grad=True)
    idx_t = torch.tensor(idx.astype(np.int32), device="cuda")
    idx_i64 = torch.tensor(idx.astype(np.int64), device="cuda")
    q2 = torch.tensor(q_np, device="cuda", requires_grad=True)
    c_scale = torch.tensor(0.8, dtype=torch.float32, device="cuda", requires_grad=True)
    wn2 = winding_mesh(
        v, idx_t, q2, epsilon_area_scale=c_scale, mode="brute_force"
    )
    (wn2 * g).sum().backward()

    v64 = v.detach().double().requires_grad_(True)
    q2_64 = q2.detach().double().requires_grad_(True)
    c64 = torch.tensor(0.8, dtype=torch.float64, device="cuda", requires_grad=True)
    tris64 = v64[idx_i64]
    eps_area = c64 * torch.sqrt(triangle_areas_f64(tris64))
    wn2_ref = ref_tri_winding_matrix_f64(tris64, q2_64, eps_area).sum(-1)
    (wn2_ref * g.double()).sum().backward()

    assert validate_forward_winding(wn2, wn2_ref, "Mesh area-scale fwd")
    assert validate_gradients(v.grad, v64.grad, "Mesh area-scale dv")
    assert validate_gradients(q2.grad, q2_64.grad, "Mesh area-scale dq")
    assert validate_scalar_gradient(c_scale.grad, c64.grad, "Mesh area-scale dc")


# =============================================================================
# CLI Entry Point
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify generalized winding number analytical gradients "
        "against PyTorch float64 autograd."
    )
    parser.add_argument(
        "--obj_file",
        type=str,
        default=None,
        help="Optional OBJ mesh file (requires igl). Defaults to synthetic open sphere.",
    )
    parser.add_argument(
        "--geometry_type",
        type=str,
        choices=["PointNormal", "Triangle", "Mesh", "all"],
        default="all",
    )
    parser.add_argument(
        "--query_mode",
        type=str,
        choices=["random", "grid", "adversarial", "near_surface"],
        default="near_surface",
    )
    parser.add_argument("--query_count", type=int, default=100)
    parser.add_argument(
        "--epsilon",
        type=float,
        default=DEFAULT_EPSILON,
        help=f"World-space regularization radius. Default {DEFAULT_EPSILON}. Use 0 for sharp.",
    )
    parser.add_argument(
        "--epsilon_sweep",
        type=str,
        default="",
        help="Comma-separated list of world-space epsilon values to sweep.",
    )
    parser.add_argument(
        "--dipole_kernel",
        type=str,
        choices=["gaussian", "compact", "all"],
        default="all",
        help="PointNormal dipole kernel(s) to verify.",
    )
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    if args.obj_file:
        import igl  # lazy import so pytest does not require libigl

        print(f"Loading mesh: {args.obj_file}")
        vertices, _, _, indices, _, _ = igl.readOBJ(args.obj_file)
        vertices, indices = drop_half_of_the_triangles(
            *slice_mesh_in_half(vertices, indices), rng=rng
        )
    else:
        vertices, indices = _open_sphere_fixture()
        print("Using synthetic open UV sphere")

    print(f"Mesh: {len(indices)} triangles, {len(vertices)} vertices")

    if args.epsilon_sweep:
        eps_values = [
            float(x)
            for x in args.epsilon_sweep.replace(";", ",").split(",")
            if x.strip()
        ]
    else:
        eps_values = [args.epsilon]

    dk_list = list(DIPOLE_KERNELS) if args.dipole_kernel == "all" else [args.dipole_kernel]

    all_passed = True
    for eps in eps_values:
        print(f"\n{'=' * 72}\n  eps = {eps:g}\n{'=' * 72}")
        if args.geometry_type in ("Triangle", "all"):
            r = check_triangle_gradients(
                vertices, indices, args.query_mode, args.query_count, eps, seed=args.seed
            )
            all_passed &= all(r.values())
        if args.geometry_type in ("Mesh", "all"):
            r = check_mesh_gradients(
                vertices, indices, args.query_mode, args.query_count, eps, seed=args.seed
            )
            all_passed &= all(r.values())
        if args.geometry_type in ("PointNormal", "all"):
            for dk in dk_list:
                r = check_point_normal_gradients(
                    vertices,
                    indices,
                    args.query_mode,
                    args.query_count,
                    eps,
                    dipole_kernel=dk,
                    seed=args.seed,
                )
                all_passed &= all(r.values())

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
