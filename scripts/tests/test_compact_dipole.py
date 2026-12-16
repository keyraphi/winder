"""Comprehensive verification suite for Branch 6: Opt-in Compact C^2 Dipole Kernel (Option 6B).

Verifies:
1. Exact float64 PyTorch autograd agreement for forward, grad_p, grad_n, grad_q,
   grad_eps, and grad_payload across brute_force, fast reversed, and fast twostage
   (exact_transpose=False/True) for queries at r = 0, r < eps, r = eps boundary,
   and r > eps.
2. C^2 continuity across r = eps (and exact equality with sharp dipole for r >= eps).
3. Full compatibility with Branch 5 per-primitive (N,) epsilon and area-derived
   epsilon_area_scale (including exact chain-rule gradients into scaled_normals)
   and multi-leaf BVH8 (N=2048) R + eps max-band opening.
4. Validation errors, epsilon=0 equivalence with gaussian, and PointNormalWindingField.
"""

from __future__ import annotations

import math

import pytest
import torch

import winder.torch as wt

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for winder tests"
)

INV_FOUR_PI = 1.0 / (4.0 * math.pi)


# =============================================================================
# Exact float64 PyTorch autograd reference for Compact C^2 dipole kernel
# =============================================================================


def _compact_dipole_f64(
    points: torch.Tensor,
    scaled_normals: torch.Tensor,
    queries: torch.Tensor,
    eps_per_prim: torch.Tensor,
    payload: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact float64 compact C^2 dipole winding/payload field.

    K_eps(r) = (105 / (32 pi eps^3)) (1 - r^2 / eps^2)_+^2
    S_K(t)   = 35/8 t^3 - 21/4 t^5 + 15/8 t^7  (t < 1),  1 (t >= 1)
    psi(r)   = S_K(r/eps) / r^3
             = eps^-3 * (35/8 - 21/4 u + 15/8 u^2)   for u = r^2/eps^2 < 1
             = r^-3                                  for u >= 1
    w_ij     = (1 / 4pi) * (n_i . (p_i - q_j)) * psi(||p_i - q_j||)
    """
    diff = points.unsqueeze(0) - queries.unsqueeze(1)  # (M, N, 3)
    r2 = (diff * diff).sum(dim=-1)  # (M, N)
    dot_rn = (diff * scaled_normals.unsqueeze(0)).sum(dim=-1)  # (M, N)

    eps = eps_per_prim.unsqueeze(0)  # (1, N)
    pos_eps = eps > 0.0
    safe_eps = torch.where(pos_eps, eps, torch.ones_like(eps))
    inv_eps = 1.0 / safe_eps
    inv_eps2 = inv_eps * inv_eps
    inv_eps3 = inv_eps2 * inv_eps
    u = r2 * inv_eps2

    inside = pos_eps & (u < 1.0)
    psi_in = inv_eps3 * (4.375 + u * (-5.25 + 1.875 * u))
    # Clamp r2 only on the outside branch to avoid 0^(-3/2) NaN in autograd when r=0
    r2_safe = torch.where(inside, torch.ones_like(r2), r2.clamp_min(1e-30))
    psi_out = r2_safe.pow(-1.5)
    psi = torch.where(inside, psi_in, psi_out)

    w_mn = INV_FOUR_PI * dot_rn * psi  # (M, N)
    if payload is None:
        return w_mn.sum(dim=-1)
    return w_mn @ payload


def _make_point_normals(n: int = 40, device="cuda", seed=77):
    g = torch.Generator(device="cpu").manual_seed(seed)
    pts = torch.randn((n, 3), generator=g, dtype=torch.float32)
    pts = pts / pts.norm(dim=-1, keepdim=True)
    areas = torch.logspace(-2.4, -0.8, n, dtype=torch.float32)
    areas = areas[torch.randperm(n, generator=g)]
    norms = pts * areas.unsqueeze(-1)
    return pts.to(device), norms.to(device)


def _make_queries_with_edge_cases(pts: torch.Tensor, eps: float, m: int = 28, seed=88):
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Include: exact r=0 query (on point 0), boundary queries at 0.999*eps and 1.001*eps,
    # interior queries inside eps, and far queries.
    p0 = pts[0].cpu()
    p1 = pts[1].cpu()
    dir_u = torch.tensor([0.3, -0.7, 0.64807407], dtype=torch.float32)
    dir_u = dir_u / dir_u.norm()
    special = torch.stack(
        [
            p0,                           # exact r = 0
            p0 + 0.05 * eps * dir_u,      # very near r = 0
            p1 + 0.995 * eps * dir_u,     # just inside r = eps
            p1 + 1.005 * eps * dir_u,     # just outside r = eps
        ],
        dim=0,
    )
    q_near = torch.randn((m // 2, 3), generator=g, dtype=torch.float32)
    q_near = q_near / q_near.norm(dim=-1, keepdim=True) * (
        0.92 + 0.16 * torch.rand((m // 2, 1), generator=g)
    )
    q_far = (torch.rand((m - m // 2 - 4, 3), generator=g, dtype=torch.float32) - 0.5) * 3.0
    return torch.cat([special, q_near, q_far], dim=0).to(pts.device)


# =============================================================================
# 1. Exact float64 autograd verification (winding & payload, scalar epsilon)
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
def test_compact_dipole_vs_f64_autograd(mode, adjoint_method, exact_transpose):
    pts, norms = _make_point_normals(44, seed=11)
    eps_val = 0.25
    queries = _make_queries_with_edge_cases(pts, eps_val, m=28, seed=13)
    grad_out = torch.randn(queries.shape[0], device="cuda", dtype=torch.float32)

    # Exact float64 autograd reference
    p64 = pts.double().detach().requires_grad_(True)
    n64 = norms.double().detach().requires_grad_(True)
    q64 = queries.double().detach().requires_grad_(True)
    e64 = torch.tensor(eps_val, device="cuda", dtype=torch.float64, requires_grad=True)
    w64 = _compact_dipole_f64(p64, n64, q64, e64.expand(pts.shape[0]))
    (w64 * grad_out.double()).sum().backward()

    # Winder CUDA with dipole_kernel="compact"
    p = pts.clone().requires_grad_(True)
    n = norms.clone().requires_grad_(True)
    q = queries.clone().requires_grad_(True)
    e = torch.tensor(eps_val, device="cuda", dtype=torch.float32, requires_grad=True)
    w = wt.winding_point_normals(
        p, n, q, epsilon=e, beta_forward=4.0, beta_backward=4.0,
        mode=mode, adjoint_method=adjoint_method, exact_transpose=exact_transpose,
        dipole_kernel="compact",
    )
    (w * grad_out).sum().backward()

    assert torch.isfinite(w).all()
    assert torch.isfinite(p.grad).all()
    assert torch.isfinite(n.grad).all()
    assert torch.isfinite(q.grad).all()
    assert torch.isfinite(e.grad).all()

    tol = 2e-4 if mode == "brute_force" else 2e-3
    torch.testing.assert_close(w, w64.detach().float(), rtol=tol, atol=tol)
    torch.testing.assert_close(p.grad, p64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(n.grad, n64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(q.grad, q64.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(e.grad, e64.grad.float(), rtol=tol, atol=tol)

    # Standalone epsilon-only helper
    if adjoint_method != "twostage":
        ge_only = wt.winding_point_normals_epsilon(
            pts, norms, queries, grad_out, beta=4.0, epsilon=eps_val,
            mode=mode, dipole_kernel="compact",
        )
        torch.testing.assert_close(ge_only.squeeze(), e64.grad.float(), rtol=tol, atol=tol)

    # Payload point_normals
    if not exact_transpose:
        payload = torch.randn((pts.shape[0], 4), device="cuda", dtype=torch.float32)
        g_pl = torch.randn((queries.shape[0], 4), device="cuda", dtype=torch.float32)

        p64 = pts.double().detach().requires_grad_(True)
        n64 = norms.double().detach().requires_grad_(True)
        pl64 = payload.double().detach().requires_grad_(True)
        q64 = queries.double().detach().requires_grad_(True)
        e64 = torch.tensor(eps_val, device="cuda", dtype=torch.float64, requires_grad=True)
        o64 = _compact_dipole_f64(p64, n64, q64, e64.expand(pts.shape[0]), payload=pl64)
        (o64 * g_pl.double()).sum().backward()

        p = pts.clone().requires_grad_(True)
        n = norms.clone().requires_grad_(True)
        pl = payload.clone().requires_grad_(True)
        q = queries.clone().requires_grad_(True)
        e = torch.tensor(eps_val, device="cuda", dtype=torch.float32, requires_grad=True)
        o = wt.payload_point_normals(
            p, n, pl, q, epsilon=e, beta_forward=4.0, beta_backward=4.0,
            mode=mode, adjoint_method=adjoint_method, dipole_kernel="compact",
        )
        (o * g_pl).sum().backward()

        torch.testing.assert_close(o, o64.detach().float(), rtol=tol, atol=tol)
        torch.testing.assert_close(p.grad, p64.grad.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(n.grad, n64.grad.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(pl.grad, pl64.grad.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(q.grad, q64.grad.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(e.grad, e64.grad.float(), rtol=tol, atol=tol)


# =============================================================================
# 2. C^2 continuity across r = eps and exact match to sharp for r >= eps
# =============================================================================


def test_compact_dipole_c2_continuity_and_exact_support():
    p = torch.tensor([[0.0, 0.0, 0.0]], device="cuda", dtype=torch.float32)
    n = torch.tensor([[0.2, 0.3, 0.5]], device="cuda", dtype=torch.float32)
    eps = 0.4
    dir_u = torch.tensor([0.6, -0.5, 0.6244998], device="cuda", dtype=torch.float32)
    dir_u = dir_u / dir_u.norm()

    # For r >= eps, compact dipole MUST equal sharp (eps = 0) to FP32 precision
    r_out = torch.tensor([1.0, 1.001, 1.5, 3.0], device="cuda", dtype=torch.float32) * eps
    q_out = r_out.unsqueeze(-1) * dir_u.unsqueeze(0)
    w_compact = wt.winding_point_normals(p, n, q_out, epsilon=eps, mode="brute_force", dipole_kernel="compact")
    w_sharp = wt.winding_point_normals(p, n, q_out, epsilon=0.0, mode="brute_force", dipole_kernel="compact")
    torch.testing.assert_close(w_compact, w_sharp, rtol=1e-6, atol=1e-6)

    # Check C^1 continuity of FP32 grad_q across r = eps, and exact C^2 continuity
    # (Hessian) in float64 (note: S_K is C^2, not C^3, so its 3rd derivative jumps
    # by 105/(4*pi*eps^6) at r = eps; 1-sided FD of grad_q differs by O(delta * f''')).
    delta = 1e-3 * eps
    radii = torch.tensor([eps - delta, eps, eps + delta], device="cuda")
    qs = (radii.unsqueeze(-1) * dir_u.unsqueeze(0)).clone().requires_grad_(True)
    ws = wt.winding_point_normals(p, n, qs, epsilon=eps, mode="brute_force", dipole_kernel="compact")
    gqs = torch.autograd.grad(ws.sum(), qs)[0]
    torch.testing.assert_close(gqs[0], gqs[1], rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(gqs[2], gqs[1], rtol=5e-3, atol=5e-3)
    # 2nd-order jump matches O(delta * f''') cleanly
    d2_left = (gqs[1] - gqs[0]) / delta
    d2_right = (gqs[2] - gqs[1]) / delta
    torch.testing.assert_close(d2_left, d2_right, rtol=0.15, atol=0.05)

    # Also verify exact C^2 match in float64 at r = eps (analytically 0 jump in Hessian)
    q_in = ((eps - 1e-6) * dir_u).double().unsqueeze(0).requires_grad_(True)
    q_ex = ((eps + 1e-6) * dir_u).double().unsqueeze(0).requires_grad_(True)
    e64 = torch.tensor([eps], device="cuda", dtype=torch.float64)
    H_in = torch.autograd.functional.hessian(
        lambda x: _compact_dipole_f64(p.double(), n.double(), x.unsqueeze(0), e64).squeeze(),
        q_in.squeeze(0),
    )
    H_ex = torch.autograd.functional.hessian(
        lambda x: _compact_dipole_f64(p.double(), n.double(), x.unsqueeze(0), e64).squeeze(),
        q_ex.squeeze(0),
    )
    torch.testing.assert_close(H_in, H_ex, rtol=1e-4, atol=1e-4)


# =============================================================================
# 3. Interoperability with Branch 5 (per-primitive epsilon & area_scale)
# =============================================================================


@pytest.mark.parametrize("adjoint_method", ["reversed", "twostage"])
def test_compact_dipole_per_prim_and_area_scale(adjoint_method):
    pts, norms = _make_point_normals(40, seed=55)
    queries = _make_queries_with_edge_cases(pts, 0.2, m=24, seed=59)
    n_prims = pts.shape[0]
    grad_out = torch.randn(queries.shape[0], device="cuda", dtype=torch.float32)

    # (a) Per-primitive (N,) epsilon (keep point 0 regularized since queries[0] == pts[0];
    #     eps >= 0.03 avoids 1-ULP FP32 coord rounding * eps^-4 amplification at exact r=0)
    eps_vec = torch.logspace(-1.4, -0.3, n_prims, device="cuda", dtype=torch.float32)
    eps_vec[2::10] = 0.0

    p64 = pts.double().detach().requires_grad_(True)
    n64 = norms.double().detach().requires_grad_(True)
    q64 = queries.double().detach().requires_grad_(True)
    e64 = eps_vec.double().detach().requires_grad_(True)
    w64 = _compact_dipole_f64(p64, n64, q64, e64)
    (w64 * grad_out.double()).sum().backward()
    ref_ge = torch.where(eps_vec > 0.0, e64.grad.float(), torch.zeros_like(eps_vec))

    p = pts.clone().requires_grad_(True)
    n = norms.clone().requires_grad_(True)
    q = queries.clone().requires_grad_(True)
    e = eps_vec.clone().requires_grad_(True)
    w = wt.winding_point_normals(
        p, n, q, epsilon=e, beta_forward=4.0, beta_backward=4.0,
        mode="fast", adjoint_method=adjoint_method, dipole_kernel="compact",
    )
    (w * grad_out).sum().backward()

    torch.testing.assert_close(w, w64.detach().float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(p.grad, p64.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(n.grad, n64.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(q.grad, q64.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(e.grad, ref_ge, rtol=2e-3, atol=2e-3)

    # (b) Area-derived epsilon_area_scale with exact chain rule
    c_val = 1.2
    p64 = pts.double().detach().requires_grad_(True)
    n64 = norms.double().detach().requires_grad_(True)
    q64 = queries.double().detach().requires_grad_(True)
    c64 = torch.tensor(c_val, device="cuda", dtype=torch.float64, requires_grad=True)
    eps64 = c64 * torch.sqrt(n64.norm(dim=-1))
    w64 = _compact_dipole_f64(p64, n64, q64, eps64)
    (w64 * grad_out.double()).sum().backward()

    p = pts.clone().requires_grad_(True)
    n = norms.clone().requires_grad_(True)
    q = queries.clone().requires_grad_(True)
    c = torch.tensor(c_val, device="cuda", dtype=torch.float32, requires_grad=True)
    w = wt.winding_point_normals(
        p, n, q, epsilon_area_scale=c, beta_forward=4.0, beta_backward=4.0,
        mode="fast", adjoint_method=adjoint_method, dipole_kernel="compact",
    )
    (w * grad_out).sum().backward()

    torch.testing.assert_close(w, w64.detach().float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(p.grad, p64.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(n.grad, n64.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(q.grad, q64.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(c.grad, c64.grad.float(), rtol=2e-3, atol=2e-3)


def test_compact_dipole_multileaf_bvh_and_large_eps():
    """Verify multi-leaf BVH8 R+eps opening with large eps and 400x scale outliers."""
    n = 2048
    pts, norms = _make_point_normals(n, seed=303)
    queries = _make_queries_with_edge_cases(pts, 0.3, m=256, seed=307)
    grad_out = torch.randn(queries.shape[0], device="cuda", dtype=torch.float32)

    # Large uniform eps = 0.35 (WNNC-like regime)
    w_bf = wt.winding_point_normals(
        pts, norms, queries, epsilon=0.35, mode="brute_force", dipole_kernel="compact"
    )
    w_fast = wt.winding_point_normals(
        pts, norms, queries, epsilon=0.35, beta_forward=2.5, mode="fast", dipole_kernel="compact"
    )
    rel_w = (w_fast - w_bf).norm().item() / w_bf.norm().item()
    assert rel_w < 2e-3, f"Large-eps compact dipole rel err too high: {rel_w}"

    # Per-primitive 400x scale outliers
    eps_vec = torch.full((n,), 0.002, device="cuda", dtype=torch.float32)
    eps_vec[::100] = 0.50
    e_bf = eps_vec.clone().requires_grad_(True)
    (wt.winding_point_normals(pts, norms, queries, epsilon=e_bf, mode="brute_force", dipole_kernel="compact") * grad_out).sum().backward()

    for am in ("reversed", "twostage"):
        e_f = eps_vec.clone().requires_grad_(True)
        (wt.winding_point_normals(pts, norms, queries, epsilon=e_f, beta_forward=2.5, beta_backward=2.5, mode="fast", adjoint_method=am, dipole_kernel="compact") * grad_out).sum().backward()
        outliers = eps_vec > 0.1
        rel_out = (e_f.grad[outliers] - e_bf.grad[outliers]).norm().item() / e_bf.grad[outliers].norm().clamp_min(1e-12).item()
        assert rel_out < 2e-3, f"Compact outlier grad_eps rel err too high ({am}): {rel_out}"


# =============================================================================
# 4. Validation, eps=0 equivalence, and PointNormalWindingField module
# =============================================================================


def test_compact_dipole_validation_and_module():
    pts, norms = _make_point_normals(24)
    queries = _make_queries_with_edge_cases(pts, 0.1, m=16)

    with pytest.raises(ValueError):
        wt.winding_point_normals(pts, norms, queries, epsilon=0.1, dipole_kernel="invalid")

    with pytest.raises(ValueError):
        wt.payload_point_normals(
            pts, norms, torch.ones((24, 3), device="cuda"), queries,
            epsilon=0.1, dipole_kernel="wendland",
        )

    with pytest.raises(ValueError):
        wt.winding_point_normals_epsilon(
            pts, norms, queries, torch.ones(16, device="cuda"),
            epsilon=0.1, dipole_kernel="bad",
        )

    # eps = 0 -> exact match with gaussian
    w_g = wt.winding_point_normals(pts, norms, queries, epsilon=0.0, dipole_kernel="gaussian")
    w_c = wt.winding_point_normals(pts, norms, queries, epsilon=0.0, dipole_kernel="compact")
    torch.testing.assert_close(w_c, w_g, rtol=0.0, atol=0.0)

    # nn.Module wrapper
    mod = wt.PointNormalWindingField(pts, norms, epsilon=0.15, dipole_kernel="compact")
    out = mod(queries)
    out.square().mean().backward()
    assert mod.points.grad is not None and torch.isfinite(mod.points.grad).all()
    assert mod.scaled_normals.grad is not None and torch.isfinite(mod.scaled_normals.grad).all()
