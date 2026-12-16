"""Comprehensive verification suite for Branch 5: Per-Primitive Epsilon & Area-Derived Epsilon (Option 5C).

Tests:
1. Scalar equivalence: per-primitive full((N,), c) == scalar c across all APIs
   (winding, payload, *_epsilon, fast/brute_force, reversed/twostage, mesh/triangles/pn).
2. Mixed-scale (N,) per-primitive epsilon (100x variation + zeros) vs exact float64
   PyTorch autograd for forward, grad_geom, grad_q, grad_payload, and (N,) grad_eps.
3. Area-derived epsilon_area_scale (eps_i = c * sqrt(A_i)) vs exact float64 PyTorch
   autograd, explicitly verifying the exact chain-rule gradients into vertices /
   triangles / scaled_normals and scalar grad_epsilon_area_scale across brute_force,
   fast reversed, and fast twostage.
4. Multi-leaf BVH8 (N=2048) max-reg-band M2M opening stress test with 400x scale
   outliers + single-leaf / N=1 edge cases.
5. Error/validation checks (mutual exclusivity, wrong length, negative scale) and
   nn.Module wrappers (MeshWindingField, TriangleWindingField, PointNormalWindingField).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

import winder.torch as wt

# Reuse exact float64 RegCompactConv forward verified in Branch 4
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_mesh_reg_v2 import reg_compact_conv_forward_f64  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for winder tests"
)

INV_FOUR_PI = 1.0 / (4.0 * math.pi)
TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)


# =============================================================================
# Exact float64 PyTorch autograd reference implementations
# =============================================================================


def _pn_winding_f64(
    points: torch.Tensor,
    scaled_normals: torch.Tensor,
    queries: torch.Tensor,
    eps_per_prim: torch.Tensor,
    payload: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact float64 Gaussian-regularized dipole winding/payload field.

    Matches PointNormal::winding_number_regularized in src/cpp/geometry.h:
        r_vec = p_i - q_j
        u = ||r_vec|| / (sqrt(2) * eps_i)   (for eps_i > 0)
        f(u) = erf(u) - (2/sqrt(pi)) * u * exp(-u^2)
        w_ij = f(u) * (r_vec . n_i) / (4*pi * ||r_vec||^3)
    """
    # points: (N, 3), scaled_normals: (N, 3), queries: (M, 3), eps_per_prim: (N,)
    diff = points.unsqueeze(0) - queries.unsqueeze(1)  # (M, N, 3)
    r2 = (diff * diff).sum(dim=-1)  # (M, N)
    r = torch.sqrt(r2.clamp_min(1e-30))
    dot_rn = (diff * scaled_normals.unsqueeze(0)).sum(dim=-1)  # (M, N)

    eps = eps_per_prim.unsqueeze(0)  # (1, N)
    pos_eps = eps > 0.0
    safe_eps = torch.where(pos_eps, eps, torch.ones_like(eps))
    inv_eps = 1.0 / safe_eps
    u = r * inv_eps
    # Smooth series for tiny u to avoid 0/0 in autograd at r -> 0
    small_u = u < 1e-4
    u_safe = torch.where(small_u, torch.ones_like(u), u)
    r3_safe = (r2 * r).clamp_min(1e-30)
    reg_general = (
        torch.erf(u_safe) - TWO_OVER_SQRT_PI * u_safe * torch.exp(-u_safe * u_safe)
    ) / r3_safe
    # Taylor: (erf(u) - 2/sqrt(pi) u exp(-u^2)) / r^3
    #       = (4 / (3 sqrt(pi))) * (1 / eps)^3 * (1 - 3/5 u^2 + 3/14 u^4)
    reg_small = (
        (4.0 / (3.0 * math.sqrt(math.pi)))
        * (inv_eps**3)
        * (1.0 - 0.6 * u * u + (3.0 / 14.0) * (u**4))
    )
    kernel_reg = torch.where(small_u, reg_small, reg_general)
    kernel_sharp = 1.0 / r3_safe
    kernel = torch.where(pos_eps, kernel_reg, kernel_sharp)
    w_mn = INV_FOUR_PI * dot_rn * kernel  # (M, N)
    if payload is None:
        return w_mn.sum(dim=-1)  # (M,)
    return w_mn @ payload  # (M, D)


def _triangles_winding_f64(
    triangles: torch.Tensor,
    queries: torch.Tensor,
    eps_per_prim: torch.Tensor,
    payload: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact float64 RegCompactConv triangle soup winding/payload field (autograd-safe)."""
    n_prims = triangles.shape[0]
    n_queries = queries.shape[0]
    rows = []
    for j in range(n_queries):
        q = queries[j]
        cols = []
        for i in range(n_prims):
            w_ij = reg_compact_conv_forward_f64(
                triangles[i, 0], triangles[i, 1], triangles[i, 2], q, eps_per_prim[i]
            )
            cols.append(w_ij)
        rows.append(torch.stack(cols))
    w_mn = torch.stack(rows)  # (M, N)
    if payload is None:
        return w_mn.sum(dim=-1)
    return w_mn @ payload


# =============================================================================
# Synthetic test geometry helpers
# =============================================================================


def _make_mesh(device="cuda", seed=42):
    """Create a small watertight icosahedron-like mesh with varied triangle areas."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts_list = [
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ]
    verts = torch.tensor(verts_list, dtype=torch.float32)
    verts = verts / verts.norm(dim=-1, keepdim=True)
    # Anisotropically deform so triangles have genuinely different areas
    scale = torch.tensor([1.35, 0.75, 1.15], dtype=torch.float32)
    verts = verts * scale + 0.12 * torch.randn(verts.shape, generator=g)
    faces = torch.tensor(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=torch.uint32,
    )
    return verts.to(device), faces.to(device)


def _make_point_normals(n: int = 32, device="cuda", seed=123):
    g = torch.Generator(device="cpu").manual_seed(seed)
    pts = torch.randn((n, 3), generator=g, dtype=torch.float32)
    pts = pts / pts.norm(dim=-1, keepdim=True)
    # Non-uniform area weights spanning ~50x
    areas = torch.logspace(-2.5, -0.8, n, dtype=torch.float32)
    perm = torch.randperm(n, generator=g)
    areas = areas[perm]
    normals = pts * areas.unsqueeze(-1)
    return pts.to(device), normals.to(device)


def _make_queries(m: int = 24, device="cuda", seed=99):
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Mix of near-surface (inside regularization band) and far queries
    q_near = torch.randn((m // 2, 3), generator=g, dtype=torch.float32)
    q_near = q_near / q_near.norm(dim=-1, keepdim=True) * (
        0.92 + 0.16 * torch.rand((m // 2, 1), generator=g)
    )
    q_far = (torch.rand((m - m // 2, 3), generator=g, dtype=torch.float32) - 0.5) * 3.0
    return torch.cat([q_near, q_far], dim=0).to(device)


# =============================================================================
# 1. Scalar equivalence: full((N,), c) == scalar c
# =============================================================================


@pytest.mark.parametrize("mode", ["brute_force", "fast"])
def test_scalar_equivalence_mesh_and_triangles(mode):
    verts, faces = _make_mesh()
    tris = verts[faces.long()].contiguous()
    queries = _make_queries(32)
    n_prims = faces.shape[0]
    eps_c = 0.08
    grad_out = torch.randn(queries.shape[0], device="cuda", dtype=torch.float32)

    # --- Mesh winding ---
    v_s = verts.clone().requires_grad_(True)
    q_s = queries.clone().requires_grad_(True)
    e_s = torch.tensor(eps_c, device="cuda", requires_grad=True)
    w_s = wt.winding_mesh(v_s, faces, q_s, epsilon=e_s, mode=mode)
    (w_s * grad_out).sum().backward()

    v_p = verts.clone().requires_grad_(True)
    q_p = queries.clone().requires_grad_(True)
    e_p = torch.full((n_prims,), eps_c, device="cuda", requires_grad=True)
    w_p = wt.winding_mesh(v_p, faces, q_p, epsilon=e_p, mode=mode)
    (w_p * grad_out).sum().backward()

    torch.testing.assert_close(w_p, w_s, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v_p.grad, v_s.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(q_p.grad, q_s.grad, rtol=1e-4, atol=1e-4)
    assert e_p.grad.shape == (n_prims,)
    torch.testing.assert_close(e_p.grad.sum(), e_s.grad, rtol=1e-4, atol=1e-4)

    # --- winding_mesh_epsilon ---
    ge_s = wt.winding_mesh_epsilon(verts, faces, queries, grad_out, epsilon=eps_c, mode=mode)
    ge_p = wt.winding_mesh_epsilon(
        verts, faces, queries, grad_out, epsilon=torch.full((n_prims,), eps_c, device="cuda"), mode=mode
    )
    assert ge_p.shape == (n_prims,)
    torch.testing.assert_close(ge_p.sum(), ge_s.squeeze(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ge_p, e_p.grad, rtol=1e-4, atol=1e-4)

    # --- Triangles winding ---
    t_s = tris.clone().requires_grad_(True)
    q_s = queries.clone().requires_grad_(True)
    e_s = torch.tensor(eps_c, device="cuda", requires_grad=True)
    w_s = wt.winding_triangles(t_s, q_s, epsilon=e_s, mode=mode)
    (w_s * grad_out).sum().backward()

    t_p = tris.clone().requires_grad_(True)
    q_p = queries.clone().requires_grad_(True)
    e_p = torch.full((n_prims,), eps_c, device="cuda", requires_grad=True)
    w_p = wt.winding_triangles(t_p, q_p, epsilon=e_p, mode=mode)
    (w_p * grad_out).sum().backward()

    torch.testing.assert_close(w_p, w_s, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(t_p.grad, t_s.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(q_p.grad, q_s.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(e_p.grad.sum(), e_s.grad, rtol=1e-4, atol=1e-4)

    # --- Mesh & Triangles payload ---
    payload = torch.randn((n_prims, 3), device="cuda", dtype=torch.float32)
    grad_pl_out = torch.randn((queries.shape[0], 3), device="cuda", dtype=torch.float32)

    v_s = verts.clone().requires_grad_(True)
    pl_s = payload.clone().requires_grad_(True)
    q_s = queries.clone().requires_grad_(True)
    e_s = torch.tensor(eps_c, device="cuda", requires_grad=True)
    out_s = wt.payload_mesh(v_s, faces, pl_s, q_s, epsilon=e_s, mode=mode)
    (out_s * grad_pl_out).sum().backward()

    v_p = verts.clone().requires_grad_(True)
    pl_p = payload.clone().requires_grad_(True)
    q_p = queries.clone().requires_grad_(True)
    e_p = torch.full((n_prims,), eps_c, device="cuda", requires_grad=True)
    out_p = wt.payload_mesh(v_p, faces, pl_p, q_p, epsilon=e_p, mode=mode)
    (out_p * grad_pl_out).sum().backward()

    torch.testing.assert_close(out_p, out_s, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v_p.grad, v_s.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(pl_p.grad, pl_s.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(q_p.grad, q_s.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(e_p.grad.sum(), e_s.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "mode,adjoint_method,exact_transpose",
    [
        ("brute_force", "auto", False),
        ("fast", "reversed", False),
        ("fast", "twostage", False),
        ("fast", "twostage", True),
    ],
)
def test_scalar_equivalence_point_normals(mode, adjoint_method, exact_transpose):
    pts, norms = _make_point_normals(48)
    queries = _make_queries(40)
    n_prims = pts.shape[0]
    eps_c = 0.06
    grad_out = torch.randn(queries.shape[0], device="cuda", dtype=torch.float32)

    p_s = pts.clone().requires_grad_(True)
    n_s = norms.clone().requires_grad_(True)
    q_s = queries.clone().requires_grad_(True)
    e_s = torch.tensor(eps_c, device="cuda", requires_grad=True)
    w_s = wt.winding_point_normals(
        p_s, n_s, q_s, epsilon=e_s, mode=mode,
        adjoint_method=adjoint_method, exact_transpose=exact_transpose,
    )
    (w_s * grad_out).sum().backward()

    p_p = pts.clone().requires_grad_(True)
    n_p = norms.clone().requires_grad_(True)
    q_p = queries.clone().requires_grad_(True)
    e_p = torch.full((n_prims,), eps_c, device="cuda", requires_grad=True)
    w_p = wt.winding_point_normals(
        p_p, n_p, q_p, epsilon=e_p, mode=mode,
        adjoint_method=adjoint_method, exact_transpose=exact_transpose,
    )
    (w_p * grad_out).sum().backward()

    torch.testing.assert_close(w_p, w_s, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(p_p.grad, p_s.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(n_p.grad, n_s.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(q_p.grad, q_s.grad, rtol=1e-4, atol=1e-4)
    assert e_p.grad.shape == (n_prims,)
    torch.testing.assert_close(e_p.grad.sum(), e_s.grad, rtol=1e-4, atol=1e-4)

    # Payload point normals (reversed & twostage)
    if not exact_transpose:
        payload = torch.randn((n_prims, 4), device="cuda", dtype=torch.float32)
        g_pl = torch.randn((queries.shape[0], 4), device="cuda", dtype=torch.float32)

        p_s = pts.clone().requires_grad_(True)
        n_s = norms.clone().requires_grad_(True)
        pl_s = payload.clone().requires_grad_(True)
        q_s = queries.clone().requires_grad_(True)
        e_s = torch.tensor(eps_c, device="cuda", requires_grad=True)
        o_s = wt.payload_point_normals(
            p_s, n_s, pl_s, q_s, epsilon=e_s, mode=mode, adjoint_method=adjoint_method
        )
        (o_s * g_pl).sum().backward()

        p_p = pts.clone().requires_grad_(True)
        n_p = norms.clone().requires_grad_(True)
        pl_p = payload.clone().requires_grad_(True)
        q_p = queries.clone().requires_grad_(True)
        e_p = torch.full((n_prims,), eps_c, device="cuda", requires_grad=True)
        o_p = wt.payload_point_normals(
            p_p, n_p, pl_p, q_p, epsilon=e_p, mode=mode, adjoint_method=adjoint_method
        )
        (o_p * g_pl).sum().backward()

        torch.testing.assert_close(o_p, o_s, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(p_p.grad, p_s.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(n_p.grad, n_s.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(pl_p.grad, pl_s.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(q_p.grad, q_s.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(e_p.grad.sum(), e_s.grad, rtol=1e-4, atol=1e-4)


# =============================================================================
# 2. Mixed-scale (N,) per-primitive epsilon vs exact float64 PyTorch autograd
# =============================================================================


@pytest.mark.parametrize(
    "mode,adjoint_method,exact_transpose",
    [
        ("brute_force", "auto", False),
        ("fast", "reversed", False),
        ("fast", "twostage", False),
        ("fast", "twostage", True),
    ],
)
def test_per_prim_eps_point_normals_vs_f64_autograd(mode, adjoint_method, exact_transpose):
    pts, norms = _make_point_normals(40, seed=7)
    queries = _make_queries(24, seed=11)
    n_prims = pts.shape[0]
    # 100x variation across primitives plus exact zero entries
    eps_vec = torch.logspace(-2.3, -0.3, n_prims, device="cuda", dtype=torch.float32)
    eps_vec[::10] = 0.0
    grad_out = torch.randn(queries.shape[0], device="cuda", dtype=torch.float32)

    # Exact float64 autograd reference
    p64 = pts.double().detach().requires_grad_(True)
    n64 = norms.double().detach().requires_grad_(True)
    q64 = queries.double().detach().requires_grad_(True)
    e64 = eps_vec.double().detach().requires_grad_(True)
    w64 = _pn_winding_f64(p64, n64, q64, e64)
    (w64 * grad_out.double()).sum().backward()
    # Zero entries have zero derivative in winder (regularization disabled)
    ref_ge = torch.where(eps_vec > 0.0, e64.grad.float(), torch.zeros_like(eps_vec))

    # Winder CUDA
    p = pts.clone().requires_grad_(True)
    n = norms.clone().requires_grad_(True)
    q = queries.clone().requires_grad_(True)
    e = eps_vec.clone().requires_grad_(True)
    w = wt.winding_point_normals(
        p, n, q, epsilon=e, beta_forward=4.0, beta_backward=4.0,
        mode=mode, adjoint_method=adjoint_method, exact_transpose=exact_transpose,
    )
    (w * grad_out).sum().backward()

    tol = 2e-4 if mode == "brute_force" else 2e-3
    torch.testing.assert_close(w, w64.detach().float(), rtol=tol, atol=tol)
    torch.testing.assert_close(p.grad, p64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(n.grad, n64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(q.grad, q64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(e.grad, ref_ge, rtol=tol, atol=tol)

    # Standalone epsilon-only helper
    if adjoint_method != "twostage":
        ge_only = wt.winding_point_normals_epsilon(
            pts, norms, queries, grad_out, beta=4.0, epsilon=eps_vec, mode=mode
        )
        torch.testing.assert_close(ge_only, ref_ge, rtol=tol, atol=tol)


@pytest.mark.parametrize("mode", ["brute_force", "fast"])
def test_per_prim_eps_mesh_and_triangles_vs_f64_autograd(mode):
    verts, faces = _make_mesh(seed=17)
    tris = verts[faces.long()].contiguous()
    queries = _make_queries(20, seed=19)
    n_prims = faces.shape[0]
    eps_vec = torch.logspace(-2.0, -0.35, n_prims, device="cuda", dtype=torch.float32)
    eps_vec[0] = 0.0
    eps_vec[7] = 0.0
    grad_out = torch.randn(queries.shape[0], device="cuda", dtype=torch.float32)

    # Exact float64 autograd reference on mesh
    v64 = verts.double().detach().requires_grad_(True)
    q64 = queries.double().detach().requires_grad_(True)
    e64 = eps_vec.double().detach().requires_grad_(True)
    t64 = v64[faces.long()]
    w64 = _triangles_winding_f64(t64, q64, e64)
    (w64 * grad_out.double()).sum().backward()
    ref_ge = torch.where(eps_vec > 0.0, e64.grad.float(), torch.zeros_like(eps_vec))

    # Mesh
    v = verts.clone().requires_grad_(True)
    q = queries.clone().requires_grad_(True)
    e = eps_vec.clone().requires_grad_(True)
    w = wt.winding_mesh(v, faces, q, epsilon=e, beta_forward=4.0, beta_backward=4.0, mode=mode)
    (w * grad_out).sum().backward()

    tol = 5e-4 if mode == "brute_force" else 2e-3
    torch.testing.assert_close(w, w64.detach().float(), rtol=tol, atol=tol)
    torch.testing.assert_close(v.grad, v64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(q.grad, q64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(e.grad, ref_ge, rtol=tol, atol=tol)

    # Standalone epsilon-only helper
    ge_only = wt.winding_mesh_epsilon(verts, faces, queries, grad_out, beta=4.0, epsilon=eps_vec, mode=mode)
    torch.testing.assert_close(ge_only, ref_ge, rtol=tol, atol=tol)

    # Triangle soup + payload
    payload = torch.randn((n_prims, 3), device="cuda", dtype=torch.float32)
    g_pl = torch.randn((queries.shape[0], 3), device="cuda", dtype=torch.float32)

    ts64 = tris.double().detach().requires_grad_(True)
    pl64 = payload.double().detach().requires_grad_(True)
    q64 = queries.double().detach().requires_grad_(True)
    e64 = eps_vec.double().detach().requires_grad_(True)
    o64 = _triangles_winding_f64(ts64, q64, e64, payload=pl64)
    (o64 * g_pl.double()).sum().backward()
    ref_ge_pl = torch.where(eps_vec > 0.0, e64.grad.float(), torch.zeros_like(eps_vec))

    ts = tris.clone().requires_grad_(True)
    pl = payload.clone().requires_grad_(True)
    q = queries.clone().requires_grad_(True)
    e = eps_vec.clone().requires_grad_(True)
    o = wt.payload_triangles(ts, pl, q, epsilon=e, beta_forward=4.0, beta_backward=4.0, mode=mode)
    (o * g_pl).sum().backward()

    torch.testing.assert_close(o, o64.detach().float(), rtol=tol, atol=tol)
    torch.testing.assert_close(ts.grad, ts64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(pl.grad, pl64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(q.grad, q64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(e.grad, ref_ge_pl, rtol=tol, atol=tol)


# =============================================================================
# 3. Area-derived epsilon_area_scale vs exact float64 PyTorch autograd
#    (explicitly verifies exact chain rule into scaled_normals / vertices / triangles)
# =============================================================================


@pytest.mark.parametrize(
    "mode,adjoint_method,exact_transpose",
    [
        ("brute_force", "auto", False),
        ("fast", "reversed", False),
        ("fast", "twostage", False),
        ("fast", "twostage", True),
    ],
)
def test_area_scale_point_normals_vs_f64_autograd(mode, adjoint_method, exact_transpose):
    pts, norms = _make_point_normals(40, seed=31)
    queries = _make_queries(24, seed=37)
    area_scale_val = 0.85
    grad_out = torch.randn(queries.shape[0], device="cuda", dtype=torch.float32)

    # Exact float64 autograd reference with eps_i = c * sqrt(||n_i||)
    p64 = pts.double().detach().requires_grad_(True)
    n64 = norms.double().detach().requires_grad_(True)
    q64 = queries.double().detach().requires_grad_(True)
    c64 = torch.tensor(area_scale_val, device="cuda", dtype=torch.float64, requires_grad=True)
    eps64 = c64 * torch.sqrt(n64.norm(dim=-1))
    w64 = _pn_winding_f64(p64, n64, q64, eps64)
    (w64 * grad_out.double()).sum().backward()

    # Also verify that the chain-rule term into n64 is genuinely non-trivial!
    eps64_det = eps64.detach()
    n64_no_cr = norms.double().detach().requires_grad_(True)
    w64_no_cr = _pn_winding_f64(pts.double(), n64_no_cr, queries.double(), eps64_det)
    (w64_no_cr * grad_out.double()).sum().backward()
    chain_rule_diff = (n64.grad - n64_no_cr.grad).abs().max().item()
    assert chain_rule_diff > 1e-2, f"Expected significant chain-rule term, got {chain_rule_diff}"

    # Winder CUDA with epsilon_area_scale
    p = pts.clone().requires_grad_(True)
    n = norms.clone().requires_grad_(True)
    q = queries.clone().requires_grad_(True)
    c = torch.tensor(area_scale_val, device="cuda", dtype=torch.float32, requires_grad=True)
    w = wt.winding_point_normals(
        p, n, q, epsilon_area_scale=c, beta_forward=4.0, beta_backward=4.0,
        mode=mode, adjoint_method=adjoint_method, exact_transpose=exact_transpose,
    )
    (w * grad_out).sum().backward()

    tol = 3e-4 if mode == "brute_force" else 2e-3
    torch.testing.assert_close(w, w64.detach().float(), rtol=tol, atol=tol)
    torch.testing.assert_close(p.grad, p64.grad.float(), rtol=tol, atol=tol)
    # This directly checks the exact chain rule d(eps_i)/d(n_i) * grad_eps_i!
    torch.testing.assert_close(n.grad, n64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(q.grad, q64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(c.grad, c64.grad.float(), rtol=tol, atol=tol)

    # Standalone epsilon helper with epsilon_area_scale
    if adjoint_method != "twostage":
        gc_only = wt.winding_point_normals_epsilon(
            pts, norms, queries, grad_out, beta=4.0, epsilon_area_scale=area_scale_val, mode=mode
        )
        torch.testing.assert_close(gc_only.squeeze(), c64.grad.float(), rtol=tol, atol=tol)

    # Payload point_normals with epsilon_area_scale
    if not exact_transpose:
        payload = torch.randn((pts.shape[0], 4), device="cuda", dtype=torch.float32)
        g_pl = torch.randn((queries.shape[0], 4), device="cuda", dtype=torch.float32)

        p64 = pts.double().detach().requires_grad_(True)
        n64 = norms.double().detach().requires_grad_(True)
        pl64 = payload.double().detach().requires_grad_(True)
        q64 = queries.double().detach().requires_grad_(True)
        c64 = torch.tensor(area_scale_val, device="cuda", dtype=torch.float64, requires_grad=True)
        eps64 = c64 * torch.sqrt(n64.norm(dim=-1))
        o64 = _pn_winding_f64(p64, n64, q64, eps64, payload=pl64)
        (o64 * g_pl.double()).sum().backward()

        p = pts.clone().requires_grad_(True)
        n = norms.clone().requires_grad_(True)
        pl = payload.clone().requires_grad_(True)
        q = queries.clone().requires_grad_(True)
        c = torch.tensor(area_scale_val, device="cuda", dtype=torch.float32, requires_grad=True)
        o = wt.payload_point_normals(
            p, n, pl, q, epsilon_area_scale=c, beta_forward=4.0, beta_backward=4.0,
            mode=mode, adjoint_method=adjoint_method,
        )
        (o * g_pl).sum().backward()

        torch.testing.assert_close(o, o64.detach().float(), rtol=tol, atol=tol)
        torch.testing.assert_close(p.grad, p64.grad.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(n.grad, n64.grad.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(pl.grad, pl64.grad.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(q.grad, q64.grad.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(c.grad, c64.grad.float(), rtol=tol, atol=tol)


@pytest.mark.parametrize("mode", ["brute_force", "fast"])
def test_area_scale_mesh_and_triangles_vs_f64_autograd(mode):
    verts, faces = _make_mesh(seed=41)
    tris = verts[faces.long()].contiguous()
    queries = _make_queries(20, seed=43)
    area_scale_val = 0.45
    grad_out = torch.randn(queries.shape[0], device="cuda", dtype=torch.float32)

    # Exact float64 autograd reference with eps_i = c * sqrt(area(T_i))
    v64 = verts.double().detach().requires_grad_(True)
    q64 = queries.double().detach().requires_grad_(True)
    c64 = torch.tensor(area_scale_val, device="cuda", dtype=torch.float64, requires_grad=True)
    t64 = v64[faces.long()]
    areas64 = 0.5 * torch.linalg.cross(t64[:, 1] - t64[:, 0], t64[:, 2] - t64[:, 0]).norm(dim=-1)
    eps64 = c64 * torch.sqrt(areas64)
    w64 = _triangles_winding_f64(t64, q64, eps64)
    (w64 * grad_out.double()).sum().backward()

    # Verify chain-rule term into vertices is non-trivial
    v64_no_cr = verts.double().detach().requires_grad_(True)
    w64_no_cr = _triangles_winding_f64(v64_no_cr[faces.long()], queries.double(), eps64.detach())
    (w64_no_cr * grad_out.double()).sum().backward()
    cr_diff = (v64.grad - v64_no_cr.grad).abs().max().item()
    assert cr_diff > 1e-2, f"Expected significant vertex chain-rule term, got {cr_diff}"

    # Mesh winding
    v = verts.clone().requires_grad_(True)
    q = queries.clone().requires_grad_(True)
    c = torch.tensor(area_scale_val, device="cuda", dtype=torch.float32, requires_grad=True)
    w = wt.winding_mesh(
        v, faces, q, epsilon_area_scale=c, beta_forward=4.0, beta_backward=4.0, mode=mode
    )
    (w * grad_out).sum().backward()

    tol = 5e-4 if mode == "brute_force" else 2e-3
    torch.testing.assert_close(w, w64.detach().float(), rtol=tol, atol=tol)
    torch.testing.assert_close(v.grad, v64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(q.grad, q64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(c.grad, c64.grad.float(), rtol=tol, atol=tol)

    # Standalone epsilon helper
    gc_only = wt.winding_mesh_epsilon(
        verts, faces, queries, grad_out, beta=4.0, epsilon_area_scale=area_scale_val, mode=mode
    )
    torch.testing.assert_close(gc_only.squeeze(), c64.grad.float(), rtol=tol, atol=tol)

    # Triangle soup winding + payload
    payload = torch.randn((faces.shape[0], 3), device="cuda", dtype=torch.float32)
    g_pl = torch.randn((queries.shape[0], 3), device="cuda", dtype=torch.float32)

    ts64 = tris.double().detach().requires_grad_(True)
    pl64 = payload.double().detach().requires_grad_(True)
    q64 = queries.double().detach().requires_grad_(True)
    c64 = torch.tensor(area_scale_val, device="cuda", dtype=torch.float64, requires_grad=True)
    areas64_s = 0.5 * torch.linalg.cross(ts64[:, 1] - ts64[:, 0], ts64[:, 2] - ts64[:, 0]).norm(dim=-1)
    eps64_s = c64 * torch.sqrt(areas64_s)
    o64 = _triangles_winding_f64(ts64, q64, eps64_s, payload=pl64)
    (o64 * g_pl.double()).sum().backward()

    ts = tris.clone().requires_grad_(True)
    pl = payload.clone().requires_grad_(True)
    q = queries.clone().requires_grad_(True)
    c = torch.tensor(area_scale_val, device="cuda", dtype=torch.float32, requires_grad=True)
    o = wt.payload_triangles(
        ts, pl, q, epsilon_area_scale=c, beta_forward=4.0, beta_backward=4.0, mode=mode
    )
    (o * g_pl).sum().backward()

    torch.testing.assert_close(o, o64.detach().float(), rtol=tol, atol=tol)
    torch.testing.assert_close(ts.grad, ts64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(pl.grad, pl64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(q.grad, q64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(c.grad, c64.grad.float(), rtol=tol, atol=tol)


# =============================================================================
# 4. Multi-leaf BVH8 max-band opening stress test + N=1 / single-leaf edge cases
# =============================================================================


def test_multileaf_bvh_max_band_opening():
    """Verify M2M max-reg-band prevents premature far-field opening for outlier eps_i."""
    n = 2048
    pts, norms = _make_point_normals(n, seed=101)
    queries = _make_queries(256, seed=103)

    # 99% tiny eps = 0.001, 1% huge outlier eps = 0.40 (400x scale!)
    eps_vec = torch.full((n,), 0.001, device="cuda", dtype=torch.float32)
    eps_vec[::100] = 0.40

    grad_out = torch.randn(queries.shape[0], device="cuda", dtype=torch.float32)

    p_bf = pts.clone().requires_grad_(True)
    n_bf = norms.clone().requires_grad_(True)
    q_bf = queries.clone().requires_grad_(True)
    e_bf = eps_vec.clone().requires_grad_(True)
    w_bf = wt.winding_point_normals(p_bf, n_bf, q_bf, epsilon=e_bf, mode="brute_force")
    (w_bf * grad_out).sum().backward()

    for am in ("reversed", "twostage"):
        p_f = pts.clone().requires_grad_(True)
        n_f = norms.clone().requires_grad_(True)
        q_f = queries.clone().requires_grad_(True)
        e_f = eps_vec.clone().requires_grad_(True)
        w_f = wt.winding_point_normals(
            p_f, n_f, q_f, epsilon=e_f, beta_forward=2.5, beta_backward=2.5,
            mode="fast", adjoint_method=am,
        )
        (w_f * grad_out).sum().backward()

        rmse_w = torch.sqrt(torch.mean((w_f - w_bf) ** 2)).item()
        rel_ge = (e_f.grad - e_bf.grad).norm().item() / e_bf.grad.norm().item()
        outliers = eps_vec > 0.1
        rel_ge_out = (
            (e_f.grad[outliers] - e_bf.grad[outliers]).norm().item()
            / e_bf.grad[outliers].norm().clamp_min(1e-12).item()
        )
        rel_gn = (n_f.grad - n_bf.grad).norm().item() / n_bf.grad.norm().item()
        assert rmse_w < 2e-3, f"Multi-leaf forward RMSE too high ({am}): {rmse_w}"
        assert rel_ge < 5e-3, f"Multi-leaf grad_eps rel err too high ({am}): {rel_ge}"
        assert rel_ge_out < 2e-3, f"Outlier eps=0.40 grad_eps rel err too high ({am}): {rel_ge_out}"
        assert rel_gn < 5e-3, f"Multi-leaf grad_n rel err too high ({am}): {rel_gn}"


@pytest.mark.parametrize("n_prims", [1, 16])
def test_small_and_single_primitive_edge_cases(n_prims):
    pts, norms = _make_point_normals(n_prims, seed=200 + n_prims)
    queries = _make_queries(8, seed=210 + n_prims)
    eps_vec = torch.linspace(0.05, 0.25, n_prims, device="cuda", dtype=torch.float32)
    grad_out = torch.randn(queries.shape[0], device="cuda", dtype=torch.float32)

    # Per-prim epsilon
    p1 = pts.clone().requires_grad_(True)
    n1 = norms.clone().requires_grad_(True)
    e1 = eps_vec.clone().requires_grad_(True)
    w1 = wt.winding_point_normals(p1, n1, queries, epsilon=e1, mode="fast")
    (w1 * grad_out).sum().backward()

    p2 = pts.clone().requires_grad_(True)
    n2 = norms.clone().requires_grad_(True)
    e2 = eps_vec.clone().requires_grad_(True)
    w2 = wt.winding_point_normals(p2, n2, queries, epsilon=e2, mode="brute_force")
    (w2 * grad_out).sum().backward()

    torch.testing.assert_close(w1, w2, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(e1.grad, e2.grad, rtol=1e-4, atol=1e-4)

    # Area-scale with N=1 / N=16
    c1 = torch.tensor(0.5, device="cuda", requires_grad=True)
    w_as1 = wt.winding_point_normals(pts, norms, queries, epsilon_area_scale=c1, mode="fast")
    (w_as1 * grad_out).sum().backward()

    c2 = torch.tensor(0.5, device="cuda", requires_grad=True)
    w_as2 = wt.winding_point_normals(pts, norms, queries, epsilon_area_scale=c2, mode="brute_force")
    (w_as2 * grad_out).sum().backward()

    torch.testing.assert_close(w_as1, w_as2, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(c1.grad, c2.grad, rtol=1e-4, atol=1e-4)


# =============================================================================
# 5. Validation, error handling & nn.Module wrappers
# =============================================================================


def test_validation_errors():
    pts, norms = _make_point_normals(16)
    verts, faces = _make_mesh()
    queries = _make_queries(8)

    # Mutual exclusivity: scalar epsilon > 0 AND epsilon_area_scale > 0
    with pytest.raises((ValueError, RuntimeError)):
        wt.winding_point_normals(pts, norms, queries, epsilon=0.05, epsilon_area_scale=0.5)

    # Mutual exclusivity: per-prim epsilon AND epsilon_area_scale > 0
    with pytest.raises((ValueError, RuntimeError)):
        wt.winding_mesh(
            verts, faces, queries,
            epsilon=torch.full((faces.shape[0],), 0.05, device="cuda"),
            epsilon_area_scale=0.5,
        )

    # Negative epsilon_area_scale
    with pytest.raises((ValueError, RuntimeError)):
        wt.winding_point_normals(pts, norms, queries, epsilon_area_scale=-0.1)

    # Wrong per-prim epsilon length
    with pytest.raises((ValueError, RuntimeError)):
        wt.winding_point_normals(
            pts, norms, queries, epsilon=torch.full((15,), 0.05, device="cuda")
        )

    # Wrong rank (2D)
    with pytest.raises((ValueError, RuntimeError)):
        wt.winding_point_normals(
            pts, norms, queries, epsilon=torch.full((16, 1), 0.05, device="cuda")
        )


def test_nn_modules_per_prim_and_area_scale():
    verts, faces = _make_mesh()
    tris = verts[faces.long()].contiguous()
    pts, norms = _make_point_normals(20)
    queries = _make_queries(12)

    # MeshWindingField with (N,) nn.Parameter epsilon
    eps_param = torch.nn.Parameter(torch.full((faces.shape[0],), 0.08, device="cuda"))
    m_mesh = wt.MeshWindingField(verts, faces, epsilon=eps_param)
    loss = m_mesh(queries).square().mean()
    loss.backward()
    assert eps_param.grad is not None and eps_param.grad.shape == (faces.shape[0],)
    assert eps_param.grad.abs().sum().item() > 0.0

    # TriangleWindingField with learnable epsilon_area_scale
    as_param = torch.nn.Parameter(torch.tensor(0.5, device="cuda"))
    m_tri = wt.TriangleWindingField(tris, epsilon_area_scale=as_param)
    loss = m_tri(queries).square().mean()
    loss.backward()
    assert as_param.grad is not None and as_param.grad.abs().item() > 0.0

    # PointNormalWindingField with learnable epsilon_area_scale
    as_pn = torch.nn.Parameter(torch.tensor(0.8, device="cuda"))
    m_pn = wt.PointNormalWindingField(pts, norms, epsilon_area_scale=as_pn)
    loss = m_pn(queries).square().mean()
    loss.backward()
    assert as_pn.grad is not None and as_pn.grad.abs().item() > 0.0
