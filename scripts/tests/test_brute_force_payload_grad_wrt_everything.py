"""Comprehensive validation of brute-force payload-gradient kernels against
float64 PyTorch autograd.

Covers all three gradient families for the payload field:
  - dL/dv_i         (payload gradient)
  - dL/dgeometry    (source geometry gradient, including dL/deps & area-scale chain rule)
  - dL/dx_j         (query gradient)

Across all three geometry types:
  - PointNormal (Gaussian 5th-order Taylor + t < 4.0 cutoff, and C^2 compact dipole)
  - Triangle soup (exact sharp & RegCompactConv 3D radial compact convolution)
  - Shared-vertex Mesh (exact sharp & RegCompactConv)

Runnable both via pytest (`pytest scripts/tests/test_brute_force_payload_grad_wrt_everything.py`)
and as a standalone CLI script (`python scripts/tests/test_brute_force_payload_grad_wrt_everything.py`).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from time import time
from typing import Optional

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
# Constants & helpers
# =============================================================================
DEFAULT_EPSILON = 0.05
DEFAULT_D_VALUES = [1, 4, 16, 33]
DEFAULT_EPSILON_SWEEP = [0.0, 0.05, 0.15]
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


def _t(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().double().cuda()
    return torch.from_numpy(np.asarray(x, dtype=np.float64)).contiguous().cuda()


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def _as_eps_tensor(eps_grad: Optional[torch.Tensor]) -> torch.Tensor:
    if eps_grad is None:
        return torch.zeros(1, dtype=torch.float32, device="cuda")
    return eps_grad.detach().to(torch.float32).reshape(1)


# =============================================================================
# PyTorch float64 autograd references (via _ref_kernels)
# =============================================================================
def pytorch_triangle_payload_grads_chunked_64(
    triangles: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    payload: torch.Tensor,
    eps_tensor: torch.Tensor,
    chunk_size: int = 50,
) -> torch.Tensor:
    payload_var = payload.clone().detach().requires_grad_(True)
    eps_val = eps_tensor.detach()
    for i in range(0, queries.shape[0], chunk_size):
        q_chunk = queries[i : i + chunk_size]
        g_chunk = grad_output[i : i + chunk_size]
        w = ref_tri_winding_matrix_f64(triangles, q_chunk, eps_val)
        ((w @ payload_var) * g_chunk).sum().backward()
    return payload_var.grad


def pytorch_mesh_payload_grads_chunked_64(
    vertices: torch.Tensor,
    indices: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    payload: torch.Tensor,
    eps_tensor: torch.Tensor,
    chunk_size: int = 50,
) -> torch.Tensor:
    return pytorch_triangle_payload_grads_chunked_64(
        vertices[indices], queries, grad_output, payload, eps_tensor, chunk_size=chunk_size
    )


def pytorch_pn_payload_grads_chunked_64(
    points: torch.Tensor,
    normals: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    payload: torch.Tensor,
    eps_tensor: torch.Tensor,
    dipole_kernel: str = "gaussian",
    chunk_size: int = 50,
) -> torch.Tensor:
    payload_var = payload.clone().detach().requires_grad_(True)
    eps_val = eps_tensor.detach()
    for i in range(0, queries.shape[0], chunk_size):
        q_chunk = queries[i : i + chunk_size]
        g_chunk = grad_output[i : i + chunk_size]
        w = ref_pn_winding_matrix_f64(
            points, normals, q_chunk, eps_val, dipole_kernel=dipole_kernel
        )
        ((w @ payload_var) * g_chunk).sum().backward()
    return payload_var.grad


def pytorch_triangle_geometry_grads_with_payload_chunked_64(
    triangles: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    payload: torch.Tensor,
    eps_tensor: torch.Tensor,
    chunk_size: int = 50,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    t_var = triangles.clone().detach().requires_grad_(True)
    use_eps = bool((eps_tensor.detach() > 0.0).any())
    for i in range(0, queries.shape[0], chunk_size):
        q_chunk = queries[i : i + chunk_size]
        g_chunk = grad_output[i : i + chunk_size]
        w = ref_tri_winding_matrix_f64(t_var, q_chunk, eps_tensor if use_eps else 0.0)
        ((w @ payload) * g_chunk).sum().backward()
    return t_var.grad, (eps_tensor.grad if use_eps else None)


def pytorch_mesh_geometry_grads_with_payload_chunked_64(
    vertices: torch.Tensor,
    indices: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    payload: torch.Tensor,
    eps_tensor: torch.Tensor,
    chunk_size: int = 50,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    v_var = vertices.clone().detach().requires_grad_(True)
    use_eps = bool((eps_tensor.detach() > 0.0).any())
    for i in range(0, queries.shape[0], chunk_size):
        q_chunk = queries[i : i + chunk_size]
        g_chunk = grad_output[i : i + chunk_size]
        w = ref_tri_winding_matrix_f64(v_var[indices], q_chunk, eps_tensor if use_eps else 0.0)
        ((w @ payload) * g_chunk).sum().backward()
    return v_var.grad, (eps_tensor.grad if use_eps else None)


def pytorch_pn_geometry_grads_with_payload_chunked_64(
    points: torch.Tensor,
    normals: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    payload: torch.Tensor,
    eps_tensor: torch.Tensor,
    dipole_kernel: str = "gaussian",
    chunk_size: int = 50,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    p_var = points.clone().detach().requires_grad_(True)
    n_var = normals.clone().detach().requires_grad_(True)
    use_eps = bool((eps_tensor.detach() > 0.0).any())
    for i in range(0, queries.shape[0], chunk_size):
        q_chunk = queries[i : i + chunk_size]
        g_chunk = grad_output[i : i + chunk_size]
        w = ref_pn_winding_matrix_f64(
            p_var,
            n_var,
            q_chunk,
            eps_tensor if use_eps else 0.0,
            dipole_kernel=dipole_kernel,
        )
        ((w @ payload) * g_chunk).sum().backward()
    return p_var.grad, n_var.grad, (eps_tensor.grad if use_eps else None)


def pytorch_triangle_query_grads_with_payload_chunked_64(
    triangles: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    payload: torch.Tensor,
    eps_tensor: torch.Tensor,
    chunk_size: int = 50,
) -> torch.Tensor:
    q_var = queries.clone().detach().requires_grad_(True)
    eps_val = eps_tensor.detach()
    for i in range(0, queries.shape[0], chunk_size):
        q_chunk = q_var[i : i + chunk_size]
        g_chunk = grad_output[i : i + chunk_size]
        w = ref_tri_winding_matrix_f64(triangles, q_chunk, eps_val)
        ((w @ payload) * g_chunk).sum().backward()
    return q_var.grad


def pytorch_mesh_query_grads_with_payload_chunked_64(
    vertices: torch.Tensor,
    indices: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    payload: torch.Tensor,
    eps_tensor: torch.Tensor,
    chunk_size: int = 50,
) -> torch.Tensor:
    return pytorch_triangle_query_grads_with_payload_chunked_64(
        vertices[indices], queries, grad_output, payload, eps_tensor, chunk_size=chunk_size
    )


def pytorch_pn_query_grads_with_payload_chunked_64(
    points: torch.Tensor,
    normals: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    payload: torch.Tensor,
    eps_tensor: torch.Tensor,
    dipole_kernel: str = "gaussian",
    chunk_size: int = 50,
) -> torch.Tensor:
    q_var = queries.clone().detach().requires_grad_(True)
    eps_val = eps_tensor.detach()
    for i in range(0, queries.shape[0], chunk_size):
        q_chunk = q_var[i : i + chunk_size]
        g_chunk = grad_output[i : i + chunk_size]
        w = ref_pn_winding_matrix_f64(
            points, normals, q_chunk, eps_val, dipole_kernel=dipole_kernel
        )
        ((w @ payload) * g_chunk).sum().backward()
    return q_var.grad


# =============================================================================
# CUDA call wrappers
# =============================================================================
def _run_pn_payload_grad(
    points, normals, grad_output, queries, epsilon, use_kahan, dipole_kernel="gaussian"
):
    p, n, q, g = _to_cuda(points), _to_cuda(normals), _to_cuda(queries), _to_cuda(grad_output)
    out = torch.empty((p.shape[0], g.shape[1]), device="cuda", dtype=torch.float32)
    winder.brute_force_payload_field_grad_wrt_payload_point_normal(
        g, p, n, q, out, float(epsilon), torch.cuda.current_stream().cuda_stream, use_kahan,
        dipole_kernel=dipole_kernel,
    )
    torch.cuda.synchronize()
    return out


def _run_tri_payload_grad(triangles, grad_output, queries, epsilon, use_kahan):
    t, q, g = _to_cuda(triangles), _to_cuda(queries), _to_cuda(grad_output)
    out = torch.empty((t.shape[0], g.shape[1]), device="cuda", dtype=torch.float32)
    winder.brute_force_payload_field_grad_wrt_payload_triangle_soup(
        g, t, q, out, float(epsilon), torch.cuda.current_stream().cuda_stream, use_kahan
    )
    torch.cuda.synchronize()
    return out


def _run_mesh_payload_grad(vertices, indices, grad_output, queries, epsilon, use_kahan):
    v, idx = _to_cuda(vertices), _to_cuda(indices, torch.uint32)
    q, g = _to_cuda(queries), _to_cuda(grad_output)
    out = torch.empty((idx.shape[0], g.shape[1]), device="cuda", dtype=torch.float32)
    winder.brute_force_payload_field_grad_wrt_payload_mesh(
        g, v, idx, q, out, float(epsilon), torch.cuda.current_stream().cuda_stream, use_kahan
    )
    torch.cuda.synchronize()
    return out


def _run_pn_geometry_grad_with_payload(
    points, normals, payload, grad_output, queries, epsilon, use_kahan, dipole_kernel="gaussian"
):
    p, n, pl = _to_cuda(points), _to_cuda(normals), _to_cuda(payload)
    q, g = _to_cuda(queries), _to_cuda(grad_output)
    out = torch.empty((p.shape[0], 2, 3), device="cuda", dtype=torch.float32)
    eps_grad = torch.zeros(1, device="cuda", dtype=torch.float32)
    winder.brute_force_payload_field_grad_wrt_geometry_point_normal(
        g, p, n, pl, q, out, eps_grad, float(epsilon),
        torch.cuda.current_stream().cuda_stream, use_kahan,
        dipole_kernel=dipole_kernel,
    )
    torch.cuda.synchronize()
    return out, eps_grad


def _run_tri_geometry_grad_with_payload(
    triangles, payload, grad_output, queries, epsilon, use_kahan
):
    t, pl, q, g = _to_cuda(triangles), _to_cuda(payload), _to_cuda(queries), _to_cuda(grad_output)
    out = torch.empty((t.shape[0], 3, 3), device="cuda", dtype=torch.float32)
    eps_grad = torch.zeros(1, device="cuda", dtype=torch.float32)
    winder.brute_force_payload_field_grad_wrt_geometry_triangle_soup(
        g, t, pl, q, out, eps_grad, float(epsilon),
        torch.cuda.current_stream().cuda_stream, use_kahan,
    )
    torch.cuda.synchronize()
    return out, eps_grad


def _run_mesh_geometry_grad_with_payload(
    vertices, indices, payload, grad_output, queries, epsilon, use_kahan
):
    v, idx = _to_cuda(vertices), _to_cuda(indices, torch.uint32)
    pl, q, g = _to_cuda(payload), _to_cuda(queries), _to_cuda(grad_output)
    out = torch.empty((v.shape[0], 3), device="cuda", dtype=torch.float32)
    eps_grad = torch.zeros(1, device="cuda", dtype=torch.float32)
    winder.brute_force_payload_field_grad_wrt_geometry_mesh(
        g, v, idx, pl, q, out, eps_grad, float(epsilon),
        torch.cuda.current_stream().cuda_stream, use_kahan,
    )
    torch.cuda.synchronize()
    return out, eps_grad


def _run_pn_query_grad_with_payload(
    points, normals, payload, grad_output, queries, epsilon, use_kahan, dipole_kernel="gaussian"
):
    p, n, pl = _to_cuda(points), _to_cuda(normals), _to_cuda(payload)
    q, g = _to_cuda(queries), _to_cuda(grad_output)
    out = torch.empty((q.shape[0], 3), device="cuda", dtype=torch.float32)
    winder.brute_force_payload_field_grad_wrt_queries_point_normal(
        g, p, n, pl, q, out, float(epsilon),
        torch.cuda.current_stream().cuda_stream, use_kahan,
        dipole_kernel=dipole_kernel,
    )
    torch.cuda.synchronize()
    return out


def _run_tri_query_grad_with_payload(
    triangles, payload, grad_output, queries, epsilon, use_kahan
):
    t, pl, q, g = _to_cuda(triangles), _to_cuda(payload), _to_cuda(queries), _to_cuda(grad_output)
    out = torch.empty((q.shape[0], 3), device="cuda", dtype=torch.float32)
    winder.brute_force_payload_field_grad_wrt_queries_triangle_soup(
        g, t, pl, q, out, float(epsilon),
        torch.cuda.current_stream().cuda_stream, use_kahan,
    )
    torch.cuda.synchronize()
    return out


def _run_mesh_query_grad_with_payload(
    vertices, indices, payload, grad_output, queries, epsilon, use_kahan
):
    v, idx = _to_cuda(vertices), _to_cuda(indices, torch.uint32)
    pl, q, g = _to_cuda(payload), _to_cuda(queries), _to_cuda(grad_output)
    out = torch.empty((q.shape[0], 3), device="cuda", dtype=torch.float32)
    winder.brute_force_payload_field_grad_wrt_queries_mesh(
        g, v, idx, pl, q, out, float(epsilon),
        torch.cuda.current_stream().cuda_stream, use_kahan,
    )
    torch.cuda.synchronize()
    return out


def _run_pn_geometry_grad_scalar(
    points, normals, grad_output, queries, epsilon, dipole_kernel="gaussian"
):
    p, n, q, g = _to_cuda(points), _to_cuda(normals), _to_cuda(queries), _to_cuda(grad_output)
    out = torch.empty((p.shape[0], 2, 3), device="cuda", dtype=torch.float32)
    eps_grad = torch.zeros(1, device="cuda", dtype=torch.float32)
    winder.brute_force_winding_number_grad_wrt_geometry_point_normal(
        g, p, n, q, out, eps_grad, float(epsilon),
        torch.cuda.current_stream().cuda_stream, False,
        dipole_kernel=dipole_kernel,
    )
    torch.cuda.synchronize()
    return out, eps_grad


def _run_tri_geometry_grad_scalar(triangles, grad_output, queries, epsilon):
    t, q, g = _to_cuda(triangles), _to_cuda(queries), _to_cuda(grad_output)
    out = torch.empty((t.shape[0], 3, 3), device="cuda", dtype=torch.float32)
    eps_grad = torch.zeros(1, device="cuda", dtype=torch.float32)
    winder.brute_force_winding_number_grad_wrt_geometry_triangle_soup(
        g, t, q, out, eps_grad, float(epsilon), torch.cuda.current_stream().cuda_stream, False
    )
    torch.cuda.synchronize()
    return out, eps_grad


def _run_mesh_geometry_grad_scalar(vertices, indices, grad_output, queries, epsilon):
    v, idx, q, g = _to_cuda(vertices), _to_cuda(indices, torch.uint32), _to_cuda(queries), _to_cuda(grad_output)
    out = torch.empty((v.shape[0], 3), device="cuda", dtype=torch.float32)
    eps_grad = torch.zeros(1, device="cuda", dtype=torch.float32)
    winder.brute_force_winding_number_grad_wrt_geometry_mesh(
        g, v, idx, q, out, eps_grad, float(epsilon), torch.cuda.current_stream().cuda_stream, False
    )
    torch.cuda.synchronize()
    return out, eps_grad


def _run_pn_query_grad_scalar(
    points, normals, grad_output, queries, epsilon, dipole_kernel="gaussian"
):
    p, n, q, g = _to_cuda(points), _to_cuda(normals), _to_cuda(queries), _to_cuda(grad_output)
    out = torch.empty((q.shape[0], 3), device="cuda", dtype=torch.float32)
    winder.brute_force_winding_numbers_grad_wrt_queries_point_normal(
        g, p, n, q, out, float(epsilon), torch.cuda.current_stream().cuda_stream, True,
        dipole_kernel=dipole_kernel,
    )
    torch.cuda.synchronize()
    return out


def _run_tri_query_grad_scalar(triangles, grad_output, queries, epsilon):
    t, q, g = _to_cuda(triangles), _to_cuda(queries), _to_cuda(grad_output)
    out = torch.empty((q.shape[0], 3), device="cuda", dtype=torch.float32)
    winder.brute_force_winding_numbers_grad_wrt_queries_triangle_soup(
        g, t, q, out, float(epsilon), torch.cuda.current_stream().cuda_stream, True
    )
    torch.cuda.synchronize()
    return out


def _run_mesh_query_grad_scalar(vertices, indices, grad_output, queries, epsilon):
    v, idx, q, g = _to_cuda(vertices), _to_cuda(indices, torch.uint32), _to_cuda(queries), _to_cuda(grad_output)
    out = torch.empty((q.shape[0], 3), device="cuda", dtype=torch.float32)
    winder.brute_force_winding_numbers_grad_wrt_queries_mesh(
        g, v, idx, q, out, float(epsilon), torch.cuda.current_stream().cuda_stream, True
    )
    torch.cuda.synchronize()
    return out


# =============================================================================
# Validators
# =============================================================================
def validate_payload_field(
    cuda: torch.Tensor,
    ref: torch.Tensor,
    label: str,
    rms_tol: float = 1e-3,
    cos_tol: float = 0.995,
) -> bool:
    cuda_flat = cuda.detach().reshape(-1).float().cpu()
    ref_flat = ref.detach().reshape(-1).float().cpu()
    diff = (cuda_flat - ref_flat).abs()
    rms = float(torch.sqrt((diff**2).mean()))
    ref_norm = float(torch.linalg.norm(ref_flat))
    cuda_norm = float(torch.linalg.norm(cuda_flat))
    cos = float(torch.dot(cuda_flat, ref_flat)) / (ref_norm * cuda_norm) if (ref_norm > 1e-30 and cuda_norm > 1e-30) else 1.0
    rel_rms = rms / (ref_norm / math.sqrt(ref_flat.numel()) + 1e-30)
    return rel_rms < rms_tol and cos > cos_tol


def validate_vector_field(
    cuda: torch.Tensor,
    ref: torch.Tensor,
    label: str,
    rel_norm_tol: float = 2e-3,
    cos_tol: float = 0.995,
) -> bool:
    cuda_flat = cuda.detach().reshape(-1).float().cpu()
    ref_flat = ref.detach().reshape(-1).float().cpu()
    ref_norm = float(torch.linalg.norm(ref_flat))
    cuda_norm = float(torch.linalg.norm(cuda_flat))
    if ref_norm <= 1e-20:
        return float((cuda_flat - ref_flat).abs().max()) < 1e-5
    cos = float(torch.dot(cuda_flat, ref_flat)) / (ref_norm * cuda_norm) if cuda_norm > 1e-30 else 0.0
    rel_norm = float(torch.linalg.norm(cuda_flat - ref_flat)) / (ref_norm + 1e-30)
    return rel_norm < rel_norm_tol and cos > cos_tol


def validate_scalar_gradient(
    cuda: torch.Tensor,
    ref: torch.Tensor,
    label: str,
    abs_tol: float = 1e-5,
    rel_tol: float = 1e-2,
) -> bool:
    c = float(cuda.detach().cpu().reshape(-1)[0])
    r = float(ref.detach().cpu().reshape(-1)[0])
    abs_err = abs(c - r)
    rel_err = abs_err / max(abs(r), 1e-6)
    return abs_err < abs_tol or rel_err < rel_tol


@dataclass
class CheckResult:
    name: str
    passed: bool


def _record(results: list, name: str, passed: bool) -> None:
    results.append(CheckResult(name=name, passed=passed))


# =============================================================================
# Core verification runners (shared by CLI and pytest)
# =============================================================================
def check_payload_gradients_pn(
    points, normals, queries, epsilon, D, seed, results,
    dipole_kernel: str = "gaussian", use_kahan: bool = False,
) -> bool:
    rng = np.random.default_rng(seed + D * 31 + int(epsilon * 1000))
    N = len(points)
    payload = rng.standard_normal((N, D)).astype(np.float32)
    grad_output = rng.standard_normal((queries.shape[0], D)).astype(np.float32)

    p64, n64, q64 = _t(points), _t(normals), _t(queries)
    pl64, g64 = _t(payload), _t(grad_output)

    cuda_payload_grad = _run_pn_payload_grad(
        points, normals, grad_output, queries, epsilon, use_kahan, dipole_kernel=dipole_kernel
    )
    cuda_geom_grad, cuda_eps_grad = _run_pn_geometry_grad_with_payload(
        points, normals, payload, grad_output, queries, epsilon, use_kahan, dipole_kernel=dipole_kernel
    )
    cuda_query_grad = _run_pn_query_grad_with_payload(
        points, normals, payload, grad_output, queries, epsilon, use_kahan, dipole_kernel=dipole_kernel
    )

    eps_t = torch.tensor(epsilon, dtype=torch.float64, requires_grad=True, device="cuda")
    ref_payload = pytorch_pn_payload_grads_chunked_64(
        p64, n64, q64, g64, pl64, eps_t, dipole_kernel=dipole_kernel
    )
    eps_t2 = torch.tensor(epsilon, dtype=torch.float64, requires_grad=True, device="cuda")
    ref_p, ref_n, ref_eps = pytorch_pn_geometry_grads_with_payload_chunked_64(
        p64, n64, q64, g64, pl64, eps_t2, dipole_kernel=dipole_kernel
    )
    ref_query = pytorch_pn_query_grads_with_payload_chunked_64(
        p64, n64, q64, g64, pl64, torch.tensor(epsilon, dtype=torch.float64, device="cuda"),
        dipole_kernel=dipole_kernel,
    )

    lbl = f"PN({dipole_kernel}) eps={epsilon:g} D={D}"
    passed = all([
        validate_payload_field(cuda_payload_grad, ref_payload, f"payload_grad[{lbl}]"),
        validate_vector_field(cuda_geom_grad[:, 0, :], ref_n, f"grad_n[{lbl}]"),
        validate_vector_field(cuda_geom_grad[:, 1, :], ref_p, f"grad_p[{lbl}]"),
        validate_scalar_gradient(cuda_eps_grad, _as_eps_tensor(ref_eps), f"grad_eps[{lbl}]"),
        validate_vector_field(cuda_query_grad, ref_query, f"query_grad[{lbl}]"),
    ])
    _record(results, lbl, passed)
    return passed


def check_payload_gradients_triangle(
    triangles, queries, epsilon, D, seed, results, use_kahan: bool = False
) -> bool:
    rng = np.random.default_rng(seed + D * 31 + int(epsilon * 1000) + 1)
    N = len(triangles)
    payload = rng.standard_normal((N, D)).astype(np.float32)
    grad_output = rng.standard_normal((queries.shape[0], D)).astype(np.float32)

    t64, q64, pl64, g64 = _t(triangles), _t(queries), _t(payload), _t(grad_output)

    cuda_payload_grad = _run_tri_payload_grad(triangles, grad_output, queries, epsilon, use_kahan)
    cuda_geom_grad, cuda_eps_grad = _run_tri_geometry_grad_with_payload(
        triangles, payload, grad_output, queries, epsilon, use_kahan
    )
    cuda_query_grad = _run_tri_query_grad_with_payload(
        triangles, payload, grad_output, queries, epsilon, use_kahan
    )

    ref_payload = pytorch_triangle_payload_grads_chunked_64(
        t64, q64, g64, pl64, torch.tensor(epsilon, dtype=torch.float64, device="cuda")
    )
    eps_t = torch.tensor(epsilon, dtype=torch.float64, requires_grad=True, device="cuda")
    ref_vert, ref_eps = pytorch_triangle_geometry_grads_with_payload_chunked_64(
        t64, q64, g64, pl64, eps_t
    )
    ref_query = pytorch_triangle_query_grads_with_payload_chunked_64(
        t64, q64, g64, pl64, torch.tensor(epsilon, dtype=torch.float64, device="cuda")
    )

    lbl = f"Tri eps={epsilon:g} D={D}"
    passed = all([
        validate_payload_field(cuda_payload_grad, ref_payload, f"payload_grad[{lbl}]"),
        validate_vector_field(cuda_geom_grad.reshape(-1, 3), ref_vert.reshape(-1, 3), f"grad_vert[{lbl}]"),
        validate_scalar_gradient(cuda_eps_grad, _as_eps_tensor(ref_eps), f"grad_eps[{lbl}]"),
        validate_vector_field(cuda_query_grad, ref_query, f"query_grad[{lbl}]"),
    ])
    _record(results, lbl, passed)
    return passed


def check_payload_gradients_mesh(
    vertices, indices, queries, epsilon, D, seed, results, use_kahan: bool = False
) -> bool:
    rng = np.random.default_rng(seed + D * 31 + int(epsilon * 1000) + 2)
    N = len(indices)
    payload = rng.standard_normal((N, D)).astype(np.float32)
    grad_output = rng.standard_normal((queries.shape[0], D)).astype(np.float32)

    v64 = _t(vertices)
    i64 = torch.from_numpy(indices.astype(np.int64)).cuda()
    q64, pl64, g64 = _t(queries), _t(payload), _t(grad_output)

    cuda_payload_grad = _run_mesh_payload_grad(vertices, indices, grad_output, queries, epsilon, use_kahan)
    cuda_geom_grad, cuda_eps_grad = _run_mesh_geometry_grad_with_payload(
        vertices, indices, payload, grad_output, queries, epsilon, use_kahan
    )
    cuda_query_grad = _run_mesh_query_grad_with_payload(
        vertices, indices, payload, grad_output, queries, epsilon, use_kahan
    )

    ref_payload = pytorch_mesh_payload_grads_chunked_64(
        v64, i64, q64, g64, pl64, torch.tensor(epsilon, dtype=torch.float64, device="cuda")
    )
    eps_t = torch.tensor(epsilon, dtype=torch.float64, requires_grad=True, device="cuda")
    ref_vert, ref_eps = pytorch_mesh_geometry_grads_with_payload_chunked_64(
        v64, i64, q64, g64, pl64, eps_t
    )
    ref_query = pytorch_mesh_query_grads_with_payload_chunked_64(
        v64, i64, q64, g64, pl64, torch.tensor(epsilon, dtype=torch.float64, device="cuda")
    )

    lbl = f"Mesh eps={epsilon:g} D={D}"
    passed = all([
        validate_payload_field(cuda_payload_grad, ref_payload, f"payload_grad[{lbl}]"),
        validate_vector_field(cuda_geom_grad, ref_vert, f"grad_vert[{lbl}]"),
        validate_scalar_gradient(cuda_eps_grad, _as_eps_tensor(ref_eps), f"grad_eps[{lbl}]"),
        validate_vector_field(cuda_query_grad, ref_query, f"query_grad[{lbl}]"),
    ])
    _record(results, lbl, passed)
    return passed


def check_d1_ones_scalar_reduction(
    vertices, indices, queries, epsilon_values, results: list
) -> None:
    pts, unit_n, areas = mesh_to_point_surfels(vertices, indices)
    sn = (unit_n * areas[:, None]).astype(np.float32)
    triangles = vertices[indices]
    rng = np.random.default_rng(11)
    M = len(queries)
    g_scalar = rng.standard_normal(M).astype(np.float32)
    g_payload = g_scalar[:, None].copy()
    ones_pn = np.ones((len(pts), 1), np.float32)
    ones_tri = np.ones((len(triangles), 1), np.float32)

    for eps in epsilon_values:
        for dk in DIPOLE_KERNELS:
            gp, ep = _run_pn_geometry_grad_with_payload(pts, sn, ones_pn, g_payload, queries, eps, False, dk)
            gs, es = _run_pn_geometry_grad_scalar(pts, sn, g_scalar, queries, eps, dk)
            qp = _run_pn_query_grad_with_payload(pts, sn, ones_pn, g_payload, queries, eps, False, dk)
            qs = _run_pn_query_grad_scalar(pts, sn, g_scalar, queries, eps, dk)
            ok = (
                validate_vector_field(gp.reshape(-1, 3), gs.reshape(-1, 3), f"d1 PN({dk}) geom eps={eps}")
                and validate_scalar_gradient(ep, es, f"d1 PN({dk}) eps={eps}")
                and validate_vector_field(qp, qs, f"d1 PN({dk}) q eps={eps}")
            )
            _record(results, f"d1_ones_pn_{dk}_eps{eps:g}", ok)

        gt, et = _run_tri_geometry_grad_with_payload(triangles, ones_tri, g_payload, queries, eps, False)
        gts, ets = _run_tri_geometry_grad_scalar(triangles, g_scalar, queries, eps)
        qt = _run_tri_query_grad_with_payload(triangles, ones_tri, g_payload, queries, eps, False)
        qts = _run_tri_query_grad_scalar(triangles, g_scalar, queries, eps)
        _record(
            results,
            f"d1_ones_tri_eps{eps:g}",
            validate_vector_field(gt.reshape(-1, 3), gts.reshape(-1, 3), f"d1 Tri geom eps={eps}")
            and validate_scalar_gradient(et, ets, f"d1 Tri eps={eps}")
            and validate_vector_field(qt, qts, f"d1 Tri q eps={eps}"),
        )

        gm, em = _run_mesh_geometry_grad_with_payload(vertices, indices, ones_tri, g_payload, queries, eps, False)
        gms, ems = _run_mesh_geometry_grad_scalar(vertices, indices, g_scalar, queries, eps)
        qm = _run_mesh_query_grad_with_payload(vertices, indices, ones_tri, g_payload, queries, eps, False)
        qms = _run_mesh_query_grad_scalar(vertices, indices, g_scalar, queries, eps)
        _record(
            results,
            f"d1_ones_mesh_eps{eps:g}",
            validate_vector_field(gm, gms, f"d1 Mesh geom eps={eps}")
            and validate_scalar_gradient(em, ems, f"d1 Mesh eps={eps}")
            and validate_vector_field(qm, qms, f"d1 Mesh q eps={eps}"),
        )


def check_kahan_and_edge_cases(vertices, indices, queries, epsilon: float, results: list) -> None:
    triangles = vertices[indices]
    N, M, D = len(triangles), len(queries), 8
    rng = np.random.default_rng(77)
    v = rng.standard_normal((N, D)).astype(np.float32)
    g = rng.standard_normal((M, D)).astype(np.float32)

    # Kahan on vs off consistency
    for lbl, fn in [
        ("payload", lambda k: _run_tri_payload_grad(triangles, g, queries, epsilon, k)),
        ("geom", lambda k: _run_tri_geometry_grad_with_payload(triangles, v, g, queries, epsilon, k)[0]),
        ("query", lambda k: _run_tri_query_grad_with_payload(triangles, v, g, queries, epsilon, k)),
    ]:
        off = fn(False)
        on = fn(True)
        _record(results, f"kahan_{lbl}", validate_payload_field(on, off, f"kahan {lbl}", rms_tol=1e-4, cos_tol=0.9999))

    # Zero grad_output -> zero grads
    g_zero = np.zeros((M, 4), np.float32)
    v4 = rng.standard_normal((N, 4)).astype(np.float32)
    p_grad = _to_numpy(_run_tri_payload_grad(triangles, g_zero, queries, epsilon, False))
    c_grad, c_eps = _run_tri_geometry_grad_with_payload(triangles, v4, g_zero, queries, epsilon, False)
    _record(
        results,
        "edge_zero_g",
        bool(np.allclose(p_grad, 0.0, atol=1e-7))
        and bool(np.allclose(_to_numpy(c_grad), 0.0, atol=1e-7))
        and abs(float(c_eps[0])) < 1e-7,
    )

    # Zero payload -> zero geom grad
    g_nz = rng.standard_normal((M, 4)).astype(np.float32)
    c_grad2, _ = _run_tri_geometry_grad_with_payload(
        triangles, np.zeros((N, 4), np.float32), g_nz, queries, epsilon, False
    )
    _record(results, "edge_zero_v", bool(np.allclose(_to_numpy(c_grad2), 0.0, atol=1e-7)))


def generate_queries(vertices: np.ndarray, num_queries: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lo = vertices.min(axis=0)
    hi = vertices.max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    return rng.uniform(lo - 0.5 * diag, hi + 0.5 * diag, size=(num_queries, 3)).astype(np.float32)


def slice_and_drop(
    vertices: np.ndarray, indices: np.ndarray, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    centroids = vertices[indices].mean(axis=1)
    idx = indices[centroids[:, 2] > np.median(centroids[:, 2])]
    rng = np.random.default_rng(seed)
    choice = rng.choice(len(idx), len(idx) // 2, replace=False)
    return vertices, idx[choice]


# =============================================================================
# Pytest test suite (requires CUDA)
# =============================================================================
def _open_scene(n_queries: int = 40, seed: int = 0):
    verts, idx = make_synthetic_sphere(n_theta=14, n_phi=9, radius=1.0)
    verts, idx = slice_and_drop(verts, idx, seed=seed)
    tris = verts[idx]
    pts, unit_n, areas = mesh_to_point_surfels(verts, idx)
    sn = (unit_n * areas[:, None]).astype(np.float32)
    queries = generate_queries(verts, n_queries, seed)
    return verts, idx, tris, pts, sn, queries


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dipole_kernel", DIPOLE_KERNELS)
@pytest.mark.parametrize("epsilon", [0.0, 0.05, 0.15])
def test_payload_grads_pn_autograd(dipole_kernel: str, epsilon: float) -> None:
    _, _, _, pts, sn, queries = _open_scene(n_queries=40, seed=10)
    results: list[CheckResult] = []
    for D in (1, 4, 16, 33):
        check_payload_gradients_pn(
            pts, sn, queries, epsilon, D, seed=100, results=results, dipole_kernel=dipole_kernel
        )
    failed = [r for r in results if not r.passed]
    assert not failed, f"Failed PN({dipole_kernel}) payload grads: {failed}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("epsilon", [0.0, 0.05, 0.15])
def test_payload_grads_triangle_and_mesh_autograd(epsilon: float) -> None:
    verts, idx, tris, _, _, queries = _open_scene(n_queries=40, seed=20)
    results: list[CheckResult] = []
    for D in (1, 4, 16, 33):
        check_payload_gradients_triangle(tris, queries, epsilon, D, seed=200, results=results)
        check_payload_gradients_mesh(verts, idx, queries, epsilon, D, seed=300, results=results)
    failed = [r for r in results if not r.passed]
    assert not failed, f"Failed Tri/Mesh payload grads: {failed}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_payload_grads_invariants_and_edge_cases() -> None:
    verts, idx, _, _, _, queries = _open_scene(n_queries=40, seed=30)
    results: list[CheckResult] = []
    check_d1_ones_scalar_reduction(verts, idx, queries, [0.0, 0.05], results)
    check_kahan_and_edge_cases(verts, idx, queries, 0.05, results)
    failed = [r for r in results if not r.passed]
    assert not failed, f"Failed payload grad invariants: {failed}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dipole_kernel", DIPOLE_KERNELS)
def test_payload_grads_per_primitive_and_area_scale_autograd(dipole_kernel: str) -> None:
    """Verify full autograd (payload, geometry, queries, per-prim eps & area_scale)
    through winder.torch.payload_field_* (mode='brute_force') vs float64 autograd."""
    from winder.torch import (
        payload_mesh,
        payload_point_normals,
        payload_triangles,
    )

    verts, idx, tris, pts, sn, queries = _open_scene(n_queries=36, seed=40)
    rng = np.random.default_rng(91)
    N = len(pts)
    D = 4
    pl_np = rng.standard_normal((N, D)).astype(np.float32)
    g_np = rng.standard_normal((len(queries), D)).astype(np.float32)
    eps_vec_np = rng.uniform(0.03, 0.25, size=(N,)).astype(np.float32)
    g = torch.tensor(g_np, device="cuda")

    # 1. PN per-primitive (N,) epsilon
    p = torch.tensor(pts, device="cuda", requires_grad=True)
    n = torch.tensor(sn, device="cuda", requires_grad=True)
    pl = torch.tensor(pl_np, device="cuda", requires_grad=True)
    q = torch.tensor(queries, device="cuda", requires_grad=True)
    ev = torch.tensor(eps_vec_np, device="cuda", requires_grad=True)
    out = payload_point_normals(
        p, n, pl, q, epsilon=ev, mode="brute_force", dipole_kernel=dipole_kernel
    )
    (out * g).sum().backward()

    p64 = p.detach().double().requires_grad_(True)
    n64 = n.detach().double().requires_grad_(True)
    pl64 = pl.detach().double().requires_grad_(True)
    q64 = q.detach().double().requires_grad_(True)
    ev64 = ev.detach().double().requires_grad_(True)
    out_ref = ref_pn_winding_matrix_f64(p64, n64, q64, ev64, dipole_kernel=dipole_kernel) @ pl64
    (out_ref * g.double()).sum().backward()

    assert validate_payload_field(pl.grad, pl64.grad, f"PN({dipole_kernel}) pp dpl")
    assert validate_vector_field(p.grad, p64.grad, f"PN({dipole_kernel}) pp dp")
    assert validate_vector_field(n.grad, n64.grad, f"PN({dipole_kernel}) pp dn")
    assert validate_vector_field(q.grad, q64.grad, f"PN({dipole_kernel}) pp dq")
    assert validate_payload_field(ev.grad, ev64.grad, f"PN({dipole_kernel}) pp de", rms_tol=2e-3)

    # 2. PN area-scale epsilon_i = c * sqrt(||m_i||)
    p2 = torch.tensor(pts, device="cuda", requires_grad=True)
    n2 = torch.tensor(sn, device="cuda", requires_grad=True)
    pl2 = torch.tensor(pl_np, device="cuda", requires_grad=True)
    q2 = torch.tensor(queries, device="cuda", requires_grad=True)
    c = torch.tensor(0.8, dtype=torch.float32, device="cuda", requires_grad=True)
    out2 = payload_point_normals(
        p2, n2, pl2, q2, epsilon_area_scale=c, mode="brute_force", dipole_kernel=dipole_kernel
    )
    (out2 * g).sum().backward()

    p2_64 = p2.detach().double().requires_grad_(True)
    n2_64 = n2.detach().double().requires_grad_(True)
    pl2_64 = pl2.detach().double().requires_grad_(True)
    q2_64 = q2.detach().double().requires_grad_(True)
    c64 = torch.tensor(0.8, dtype=torch.float64, device="cuda", requires_grad=True)
    eps_as = c64 * torch.sqrt(pn_areas_f64(n2_64))
    out2_ref = ref_pn_winding_matrix_f64(p2_64, n2_64, q2_64, eps_as, dipole_kernel=dipole_kernel) @ pl2_64
    (out2_ref * g.double()).sum().backward()

    assert validate_payload_field(pl2.grad, pl2_64.grad, f"PN({dipole_kernel}) as dpl")
    assert validate_vector_field(p2.grad, p2_64.grad, f"PN({dipole_kernel}) as dp")
    assert validate_vector_field(n2.grad, n2_64.grad, f"PN({dipole_kernel}) as dn")
    assert validate_vector_field(q2.grad, q2_64.grad, f"PN({dipole_kernel}) as dq")
    assert validate_scalar_gradient(c.grad, c64.grad, f"PN({dipole_kernel}) as dc")

    if dipole_kernel == "gaussian":
        # 3. Triangle soup per-primitive (N,) epsilon
        t = torch.tensor(tris, device="cuda", requires_grad=True)
        plt = torch.tensor(pl_np, device="cuda", requires_grad=True)
        qt = torch.tensor(queries, device="cuda", requires_grad=True)
        evt = torch.tensor(eps_vec_np, device="cuda", requires_grad=True)
        out_t = payload_triangles(t, plt, qt, epsilon=evt, mode="brute_force")
        (out_t * g).sum().backward()

        t64 = t.detach().double().requires_grad_(True)
        plt64 = plt.detach().double().requires_grad_(True)
        qt64 = qt.detach().double().requires_grad_(True)
        evt64 = evt.detach().double().requires_grad_(True)
        out_t_ref = ref_tri_winding_matrix_f64(t64, qt64, evt64) @ plt64
        (out_t_ref * g.double()).sum().backward()

        assert validate_payload_field(plt.grad, plt64.grad, "Tri pp dpl")
        assert validate_vector_field(t.grad.reshape(-1, 3), t64.grad.reshape(-1, 3), "Tri pp dv")
        assert validate_vector_field(qt.grad, qt64.grad, "Tri pp dq")
        assert validate_payload_field(evt.grad, evt64.grad, "Tri pp de", rms_tol=3e-3)

        # 4. Shared-vertex Mesh area-scale epsilon_i = c * sqrt(A_i)
        v = torch.tensor(verts, device="cuda", requires_grad=True)
        idx_t = torch.tensor(idx.astype(np.int32), device="cuda")
        idx_i64 = torch.tensor(idx.astype(np.int64), device="cuda")
        plm = torch.tensor(pl_np, device="cuda", requires_grad=True)
        qm = torch.tensor(queries, device="cuda", requires_grad=True)
        cm = torch.tensor(0.8, dtype=torch.float32, device="cuda", requires_grad=True)
        out_m = payload_mesh(v, idx_t, plm, qm, epsilon_area_scale=cm, mode="brute_force")
        (out_m * g).sum().backward()

        v64 = v.detach().double().requires_grad_(True)
        plm64 = plm.detach().double().requires_grad_(True)
        qm64 = qm.detach().double().requires_grad_(True)
        cm64 = torch.tensor(0.8, dtype=torch.float64, device="cuda", requires_grad=True)
        tris64 = v64[idx_i64]
        eps_m = cm64 * torch.sqrt(triangle_areas_f64(tris64))
        out_m_ref = ref_tri_winding_matrix_f64(tris64, qm64, eps_m) @ plm64
        (out_m_ref * g.double()).sum().backward()

        assert validate_payload_field(plm.grad, plm64.grad, "Mesh as dpl")
        assert validate_vector_field(v.grad, v64.grad, "Mesh as dv")
        assert validate_vector_field(qm.grad, qm64.grad, "Mesh as dq")
        assert validate_scalar_gradient(cm.grad, cm64.grad, "Mesh as dc")


# =============================================================================
# CLI entry point
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate payload-field brute-force gradients against PyTorch float64 autograd."
    )
    parser.add_argument("--obj_file", type=str, default=None)
    parser.add_argument("--n_queries", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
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

    vertices, indices = slice_and_drop(vertices, indices, seed=args.seed)
    triangles = vertices[indices]
    pts, unit_n, areas = mesh_to_point_surfels(vertices, indices)
    sn = (unit_n * areas[:, None]).astype(np.float32)
    queries = generate_queries(vertices, args.n_queries, args.seed)
    eps_values = [float(x) for x in args.epsilon_values.split(",") if x.strip()]
    D_values = [int(x) for x in args.d_values.split(",") if x.strip()]
    dk_list = list(DIPOLE_KERNELS) if args.dipole_kernel == "all" else [args.dipole_kernel]

    results: list[CheckResult] = []
    t0 = time()
    for eps in eps_values:
        for D in D_values:
            for dk in dk_list:
                check_payload_gradients_pn(pts, sn, queries, eps, D, 100, results, dipole_kernel=dk)
            check_payload_gradients_triangle(triangles, queries, eps, D, 200, results)
            check_payload_gradients_mesh(vertices, indices, queries, eps, D, 300, results)

    check_d1_ones_scalar_reduction(vertices, indices, queries, eps_values, results)
    check_kahan_and_edge_cases(vertices, indices, queries, DEFAULT_EPSILON, results)

    elapsed = time() - t0
    n_pass = sum(1 for r in results if r.passed)
    print(f"SUMMARY: {n_pass}/{len(results)} passed in {elapsed:.2f}s")
    for r in results:
        if not r.passed:
            print(f"  FAIL: {r.name}")
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()
