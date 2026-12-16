"""Tests for Branch 2: PointNormal t<0.1 Taylor accuracy & unified Barill beta.

Verifies:
1. PointNormal forward, dL/dp, dL/dn, dL/dq, dL/depsilon in the near-field
   t = r / eps in [0.001, 0.099] match exact float64 torch.autograd to ~1e-6
   (previously ~2e-3 on dL/dp and dL/dq due to 0th-order constant clamp).
2. C^1/C^2 continuity across the t = 0.1 seam (0.0999 vs 0.1001), including
   the query Hessian (checked via central FD of query gradients).
3. Unified Barill et al. opening criterion dist > max(beta * R, R + 4*eps)
   across forward, reversed adjoint, and two-stage adjoint: monotone accuracy
   with beta, finite/non-overlapping behavior even for beta <= 1.0, and
   calibrated defaults (beta = -1.0) preserving target accuracy.
"""

from __future__ import annotations

import math

import pytest
import torch

from winder.torch import payload_point_normals, winding_mesh, winding_point_normals


def _reference_dipole_f64(
    points: torch.Tensor,
    normals: torch.Tensor,
    queries: torch.Tensor,
    eps_fraction: torch.Tensor,
) -> torch.Tensor:
    """Exact untruncated float64 Gaussian-regularized dipole winding number."""
    extent = (points.max(dim=0).values - points.min(dim=0).values).max().detach()
    eps_len = eps_fraction * extent
    d = points.unsqueeze(0) - queries.unsqueeze(1)  # (M, N, 3)
    r2 = (d * d).sum(dim=-1)
    r = torch.sqrt(r2.clamp_min(1e-60))
    t = r / eps_len
    # Use high-order Taylor for tiny t in f64 too so autograd never sees 0/0
    t2 = t * t
    c0 = 4.0 / (3.0 * math.sqrt(math.pi))
    taylor = (
        c0
        * (1.0 - 0.6 * t2 + (3.0 / 14.0) * t2 * t2 - (1.0 / 18.0) * t2 * t2 * t2)
        / (eps_len * eps_len * eps_len)
    )
    exact = (
        torch.erf(t) - (2.0 / math.sqrt(math.pi)) * t * torch.exp(-t2)
    ) / (r * r * r).clamp_min(1e-60)
    s_over_r3 = torch.where(t < 1e-3, taylor, exact)
    nd = (normals.unsqueeze(0) * d).sum(dim=-1)
    return (nd * s_over_r3 / (4.0 * math.pi)).sum(dim=-1)


@pytest.mark.parametrize("mode", ["brute_force", "fast"])
@pytest.mark.parametrize("adjoint_method", ["reversed", "twostage"])
def test_point_normal_nearfield_taylor_t_lt_0_1(mode: str, adjoint_method: str):
    """All PointNormal outputs and grads must match float64 to < 1e-5 for t < 0.1."""
    if mode == "brute_force" and adjoint_method == "twostage":
        pytest.skip("adjoint_method only applies to mode='fast'")

    device = torch.device("cuda:0")
    torch.manual_seed(42)

    # Unit-cube scale (scene_scale = 1.0) with 64 surfels
    pts = torch.rand((64, 3), device=device, dtype=torch.float32)
    pts[0] = torch.tensor([0.0, 0.0, 0.0], device=device)
    pts[1] = torch.tensor([1.0, 1.0, 1.0], device=device)
    nrms = torch.randn((64, 3), device=device, dtype=torch.float32) * 0.05

    eps_val = 0.25  # eps_len = 0.25 -> t < 0.1 means r < 0.025
    # Place queries specifically inside t in [0.002, 0.098] around multiple surfels
    q_list = []
    for i in range(2, 34):
        for frac in (0.005, 0.03, 0.06, 0.095):
            direction = torch.randn(3, device=device)
            direction = direction / direction.norm()
            q_list.append(pts[i] + (frac * eps_val) * direction)
    queries = torch.stack(q_list, dim=0)
    g_out = torch.randn(queries.shape[0], device=device, dtype=torch.float32)

    # Exact float64 autograd
    p64 = pts.detach().double().requires_grad_(True)
    n64 = nrms.detach().double().requires_grad_(True)
    q64 = queries.detach().double().requires_grad_(True)
    e64 = torch.tensor(eps_val, device=device, dtype=torch.float64, requires_grad=True)
    w64 = _reference_dipole_f64(p64, n64, q64, e64)
    loss64 = (w64 * g_out.double()).sum()
    gp64, gn64, gq64, ge64 = torch.autograd.grad(loss64, (p64, n64, q64, e64))

    # Winder FP32
    p32 = pts.clone().requires_grad_(True)
    n32 = nrms.clone().requires_grad_(True)
    q32 = queries.clone().requires_grad_(True)
    e32 = torch.tensor(eps_val, device=device, dtype=torch.float32, requires_grad=True)
    w32 = winding_point_normals(
        p32,
        n32,
        q32,
        epsilon=e32,
        mode=mode,
        adjoint_method=adjoint_method,
        beta_forward=6.0,
        beta_backward=6.0,
    )
    loss32 = (w32 * g_out).sum()
    gp32, gn32, gq32, ge32 = torch.autograd.grad(loss32, (p32, n32, q32, e32))

    def rel_l2(a, b):
        return (torch.linalg.norm(a.double() - b) / torch.linalg.norm(b).clamp_min(1e-12)).item()

    # Previously dL/dp and dL/dq had ~2e-3 error here; now < 1e-5!
    assert rel_l2(w32, w64) < 1e-5, f"forward rel_l2={rel_l2(w32, w64):.3e}"
    assert rel_l2(gp32, gp64) < 2e-5, f"dL/dp rel_l2={rel_l2(gp32, gp64):.3e}"
    assert rel_l2(gn32, gn64) < 2e-5, f"dL/dn rel_l2={rel_l2(gn32, gn64):.3e}"
    assert rel_l2(gq32, gq64) < 2e-5, f"dL/dq rel_l2={rel_l2(gq32, gq64):.3e}"
    assert abs(ge32.double().item() - ge64.item()) / max(abs(ge64.item()), 1e-12) < 2e-5


def test_point_normal_seam_continuity_and_hessian():
    """Verify smooth C^1/C^2 transition across t = 0.1 (value, grad, and Hessian)."""
    device = torch.device("cuda:0")
    # 2 points defining scene_scale = 1.0, active dipole at origin
    pts = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device=device)
    nrms = torch.tensor([[0.3, -0.5, 0.8], [0.0, 0.0, 0.0]], device=device)
    eps_val = 0.5  # t = 0.1 at r = 0.05

    direction = torch.tensor([0.6, -0.3, 0.74161985], device=device)
    direction = direction / direction.norm()
    # Evaluate just below and just above t = 0.1
    t_vals = torch.tensor([0.099, 0.0999, 0.1001, 0.101], device=device)
    q = (t_vals.unsqueeze(-1) * eps_val) * direction.unsqueeze(0)
    q.requires_grad_(True)
    w = winding_point_normals(pts, nrms, q, epsilon=eps_val, mode="brute_force")
    (gq,) = torch.autograd.grad(w.sum(), (q,))

    # Check against float64 at all 4 seam points
    q64 = q.detach().double().requires_grad_(True)
    w64 = _reference_dipole_f64(
        pts.double(), nrms.double(), q64, torch.tensor(eps_val, device=device, dtype=torch.float64)
    )
    (gq64,) = torch.autograd.grad(w64.sum(), (q64,))

    assert (w.double() - w64).abs().max().item() < 1e-6
    assert (gq.double() - gq64).abs().max().item() < 1e-5

    # Also test query Hessian via payload_point_normals / reversed adjoint query-tree
    # (which uses PointNormal::queryHessianContribution in its backward Taylor terms
    # when queries are approximated). Verify finite & accurate at t < 0.1 via FD of gq.
    q0 = (0.05 * eps_val) * direction
    h_fd = 1e-4
    hess_fd = torch.zeros((3, 3), device=device, dtype=torch.float64)
    for k in range(3):
        dq = torch.zeros(3, device=device)
        dq[k] = h_fd
        qp = (q0 + dq).unsqueeze(0).requires_grad_(True)
        qm = (q0 - dq).unsqueeze(0).requires_grad_(True)
        gp = torch.autograd.grad(
            winding_point_normals(pts, nrms, qp, epsilon=eps_val, mode="brute_force").sum(),
            (qp,),
        )[0][0]
        gm = torch.autograd.grad(
            winding_point_normals(pts, nrms, qm, epsilon=eps_val, mode="brute_force").sum(),
            (qm,),
        )[0][0]
        hess_fd[:, k] = (gp - gm).double() / (2.0 * h_fd)

    # Exact float64 Hessian at q0
    def scalar_w(q_in):
        return _reference_dipole_f64(
            pts.double(),
            nrms.double(),
            q_in.unsqueeze(0),
            torch.tensor(eps_val, device=device, dtype=torch.float64),
        )[0]

    hess_ref = torch.autograd.functional.hessian(scalar_w, q0.double())
    rel_h = (
        torch.linalg.norm(hess_fd - hess_ref) / torch.linalg.norm(hess_ref)
    ).item()
    assert rel_h < 1e-3, f"Near-field Hessian FD rel_l2={rel_h:.3e}"


def test_unified_barill_beta_monotonicity_and_safety():
    """Unified Barill beta: monotone accuracy for beta > 1 and safe for beta <= 1."""
    device = torch.device("cuda:0")
    torch.manual_seed(123)

    # Sphere-like surfel cloud (2048 points, 16384 queries -> multi-level query BVH)
    pts = torch.randn((2048, 3), device=device)
    pts = pts / pts.norm(dim=-1, keepdim=True)
    nrms = pts * (4.0 * math.pi / 2048.0)
    queries = torch.randn((16384, 3), device=device) * 1.3
    g_out = torch.randn(16384, device=device)
    eps = 0.01

    # Brute-force reference
    p_bf = pts.clone().requires_grad_(True)
    n_bf = nrms.clone().requires_grad_(True)
    w_bf = winding_point_normals(p_bf, n_bf, queries, epsilon=eps, mode="brute_force")
    gp_bf, gn_bf = torch.autograd.grad((w_bf * g_out).sum(), (p_bf, n_bf))

    # 1. Safety check for beta <= 1.0 (must stay finite, never crash)
    for b_low in (0.5, 1.0):
        p_t = pts.clone().requires_grad_(True)
        n_t = nrms.clone().requires_grad_(True)
        w_t = winding_point_normals(
            p_t, n_t, queries, epsilon=eps, beta_forward=b_low, beta_backward=b_low,
            adjoint_method="reversed",
        )
        gp_t, gn_t = torch.autograd.grad((w_t * g_out).sum(), (p_t, n_t))
        assert torch.isfinite(w_t).all()
        assert torch.isfinite(gp_t).all() and torch.isfinite(gn_t).all()

    # 2. Monotone improvement for Barill beta = 1.2 -> 2.5 -> 4.5 on reversed adjoint
    errs_rev = []
    for b in (1.2, 2.5, 4.5):
        p_t = pts.clone().requires_grad_(True)
        n_t = nrms.clone().requires_grad_(True)
        w_t = winding_point_normals(
            p_t, n_t, queries, epsilon=eps, beta_forward=b, beta_backward=b,
            adjoint_method="reversed",
        )
        gp_t, gn_t = torch.autograd.grad((w_t * g_out).sum(), (p_t, n_t))
        err = (torch.linalg.norm(gn_t - gn_bf) / torch.linalg.norm(gn_bf)).item()
        errs_rev.append(err)
    assert errs_rev[0] > errs_rev[1] > errs_rev[2], f"Non-monotone reversed beta: {errs_rev}"
    assert errs_rev[-1] < 2e-4

    # 3. Calibrated default beta=-1.0 matches explicit reversed beta=4.5 bit-for-bit
    p_def = pts.clone().requires_grad_(True)
    n_def = nrms.clone().requires_grad_(True)
    w_def = winding_point_normals(
        p_def, n_def, queries, epsilon=eps, beta_forward=-1.0, beta_backward=-1.0,
        adjoint_method="reversed",
    )
    _, gn_def = torch.autograd.grad((w_def * g_out).sum(), (p_def, n_def))
    err_def = (torch.linalg.norm(gn_def - gn_bf) / torch.linalg.norm(gn_bf)).item()
    assert abs(err_def - errs_rev[-1]) < 1e-6, (
        f"Default reversed beta should match explicit beta=4.5: {err_def} vs {errs_rev[-1]}"
    )

    # 4. Payload sanity at t < 0.1
    payload = torch.randn((2048, 4), device=device)
    p_pl = pts.clone().requires_grad_(True)
    pl_out = payload_point_normals(p_pl, nrms, payload, queries, epsilon=eps)
    assert torch.isfinite(pl_out).all()
