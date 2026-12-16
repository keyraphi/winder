"""Unit tests for the point-normal adjoint API across low-level and PyTorch bindings."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import winder
import winder.torch as wt

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device required")


def _sphere_point_cloud(
    n_points: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate an oriented unit-sphere point cloud with area-scaled normals."""
    rng = np.random.default_rng(seed)
    pts = rng.standard_normal((n_points, 3)).astype(np.float32)
    norms = np.linalg.norm(pts, axis=1, keepdims=True)
    pts = pts / np.maximum(norms, 1e-8)
    # Approximate surfel area = 4*pi / n_points
    area = float(4.0 * math.pi / max(n_points, 1))
    scaled_normals = (pts * area).astype(np.float32)
    return (
        torch.from_numpy(np.ascontiguousarray(pts)).cuda(),
        torch.from_numpy(np.ascontiguousarray(scaled_normals)).cuda(),
    )


def _queries(m_queries: int, seed: int = 1) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    q = rng.uniform(-1.5, 1.5, size=(m_queries, 3)).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(q)).cuda()


def _rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    diff = a.float() - b.float()
    num = float(torch.sqrt(torch.mean(diff * diff)).item())
    den = float(torch.sqrt(torch.mean(b.float() ** 2)).item())
    return num / (den + 1e-12)


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def test_auto_crossover_heuristics():
    # Small point clouds always stay on reversed
    assert not winder._should_use_twostage_winding(16, 100, True)
    assert not winder._should_use_twostage_winding(50_000, 10_000, True)
    # Large N with small/medium M selects two-stage
    assert winder._should_use_twostage_winding(400_000, 400_000, True)
    assert winder._should_use_twostage_winding(1_000_000, 500_000, False)
    # Small N relative to huge M stays on reversed
    assert not winder._should_use_twostage_winding(350_000, 2_000_000, True)

    # Payload two-stage requires D <= 8 and larger N/M ratio
    assert not winder._should_use_twostage_payload(100_000, 10_000, 4, True)
    assert not winder._should_use_twostage_payload(20_000_000, 100_000, 16, True)
    assert winder._should_use_twostage_payload(5_000_000, 500_000, 4, True)
    assert not winder._should_use_twostage_payload(1_000_000, 2_000_000, 4, True)


@requires_cuda
@pytest.mark.parametrize("n_points", [12, 128, 2500])
def test_winding_field_geometry_gradients_matches_brute(n_points: int):
    pts, nrms = _sphere_point_cloud(n_points, seed=10 + n_points)
    q = _queries(512, seed=20 + n_points)
    g_out = torch.randn(
        q.shape[0],
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(3),
    )
    stream = _stream()

    eps = winder.relative_epsilon(pts, 0.004)
    brute_grad = torch.empty((n_points, 2, 3), device="cuda")
    brute_eps = torch.empty(1, device="cuda")
    winder.brute_force_winding_number_grad_wrt_geometry_point_normal(
        g_out, pts, nrms, q, brute_grad, brute_eps, epsilon=eps, stream=stream
    )

    wf = winder.WindingField(pts, nrms, stream)
    fast_grad = torch.empty_like(brute_grad)
    fast_eps = torch.empty_like(brute_eps)
    wf.geometry_gradients(g_out, q, fast_grad, fast_eps, epsilon=eps, stream=stream)
    torch.cuda.synchronize()

    dn_err = _rel_rms(fast_grad[:, 0, :], brute_grad[:, 0, :])
    dp_err = _rel_rms(fast_grad[:, 1, :], brute_grad[:, 1, :])
    eps_err = abs(fast_eps.item() - brute_eps.item()) / (abs(brute_eps.item()) + 1e-12)

    tol = 1e-4 if n_points <= 32 else 2e-3
    assert dn_err < tol, f"dL/dn rel RMS {dn_err:.3e} >= {tol}"
    assert dp_err < tol, f"dL/dp rel RMS {dp_err:.3e} >= {tol}"
    assert eps_err < 5e-3, f"dL/deps rel err {eps_err:.3e}"


@requires_cuda
@pytest.mark.parametrize("method", ["auto", "reversed", "twostage"])
@pytest.mark.parametrize("pass_field", [False, True])
def test_winding_adjoint_methods_and_field_reuse(method: str, pass_field: bool):
    n_points, m_queries = 2000, 512
    pts, nrms = _sphere_point_cloud(n_points, seed=100)
    q = _queries(m_queries, seed=101)
    g_out = torch.randn(
        m_queries,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(102),
    )
    stream = _stream()

    eps = winder.relative_epsilon(pts, 0.004)
    brute_grad = torch.empty((n_points, 2, 3), device="cuda")
    brute_eps = torch.empty(1, device="cuda")
    winder.brute_force_winding_number_grad_wrt_geometry_point_normal(
        g_out, pts, nrms, q, brute_grad, brute_eps, epsilon=eps, stream=stream
    )

    wf = winder.WindingField(pts, nrms, stream) if pass_field else None
    adj = winder.WindingFieldAdjoint(q, g_out, stream)
    fast_grad = torch.empty_like(brute_grad)
    fast_eps = torch.empty_like(brute_eps)
    adj.point_normal_gradients(
        pts, nrms, fast_grad, fast_eps, epsilon=eps, stream=stream, method=method, field=wf
    )
    torch.cuda.synchronize()

    assert _rel_rms(fast_grad[:, 0, :], brute_grad[:, 0, :]) < 2e-3
    assert _rel_rms(fast_grad[:, 1, :], brute_grad[:, 1, :]) < 2e-3


@requires_cuda
def test_exact_transpose_option_improves_dn_at_default_mode():
    n_points, m_queries = 4096, 1024
    pts, nrms = _sphere_point_cloud(n_points, seed=200)
    q = _queries(m_queries, seed=201)
    g_out = torch.randn(
        m_queries,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(202),
    )
    stream = _stream()

    eps = winder.relative_epsilon(pts, 0.004)
    brute_grad = torch.empty((n_points, 2, 3), device="cuda")
    brute_eps = torch.empty(1, device="cuda")
    winder.brute_force_winding_number_grad_wrt_geometry_point_normal(
        g_out, pts, nrms, q, brute_grad, brute_eps, epsilon=eps, stream=stream
    )

    wf = winder.WindingField(pts, nrms, stream)
    grad_r5 = torch.empty_like(brute_grad)
    grad_et = torch.empty_like(brute_grad)
    eps_r5 = torch.empty_like(brute_eps)
    eps_et = torch.empty_like(brute_eps)

    # At moderate beta=2.5, rank-5 dL/dn should be substantially more accurate than exact_transpose (rank-3)
    wf.geometry_gradients(
        g_out, q, grad_r5, eps_r5, beta=2.5, epsilon=eps, stream=stream, exact_transpose=False
    )
    wf.geometry_gradients(
        g_out, q, grad_et, eps_et, beta=2.5, epsilon=eps, stream=stream, exact_transpose=True
    )
    torch.cuda.synchronize()

    err_r5 = _rel_rms(grad_r5[:, 0, :], brute_grad[:, 0, :])
    err_et = _rel_rms(grad_et[:, 0, :], brute_grad[:, 0, :])
    assert (
        err_r5 < err_et
    ), f"Expected rank-5 ({err_r5:.3e}) < exact_transpose ({err_et:.3e})"


@requires_cuda
@pytest.mark.parametrize("n_points", [12, 2000])
@pytest.mark.parametrize("dim", [1, 3, 4, 8])
def test_payload_gradients_twostage_and_field_reuse(n_points: int, dim: int):
    pts, nrms = _sphere_point_cloud(n_points, seed=300 + dim)
    q = _queries(512, seed=301 + dim)
    gen = torch.Generator(device="cuda").manual_seed(302 + dim)
    payload = torch.randn(n_points, dim, device="cuda", generator=gen)
    g_out = torch.randn(q.shape[0], dim, device="cuda", generator=gen)
    stream = _stream()

    brute_pg = torch.empty((n_points, dim), device="cuda")
    winder.brute_force_payload_field_grad_wrt_payload_point_normal(
        g_out, pts, nrms, q, brute_pg, stream=stream
    )

    pf = winder.PayloadField(pts, nrms, payload, stream)
    wf = winder.WindingField(pts, nrms, stream)
    adj = winder.PayloadFieldAdjoint(q, g_out, stream)

    out_direct = torch.empty_like(brute_pg)
    pf.payload_gradients(g_out, q, out_direct, stream=stream)

    out_adj_pf = torch.empty_like(brute_pg)
    adj.payload_gradients_point_normal(
        pts, nrms, out_adj_pf, stream=stream, method="twostage", field=pf
    )

    out_adj_wf = torch.empty_like(brute_pg)
    adj.payload_gradients_point_normal(
        pts, nrms, out_adj_wf, stream=stream, method="twostage", field=wf
    )

    out_auto = torch.empty_like(brute_pg)
    adj.payload_gradients_point_normal(
        pts, nrms, out_auto, stream=stream, method="auto", field=pf
    )
    torch.cuda.synchronize()

    tol = 1e-4 if n_points <= 32 else 2e-3
    for label, out in [
        ("direct", out_direct),
        ("adj+pf", out_adj_pf),
        ("adj+wf", out_adj_wf),
        ("auto", out_auto),
    ]:
        err = _rel_rms(out, brute_pg)
        assert err < tol, f"{label} (N={n_points}, D={dim}) rel RMS {err:.3e} >= {tol}"


@requires_cuda
def test_error_handling_for_invalid_method_and_unsupported_types():
    pts, nrms = _sphere_point_cloud(64, seed=400)
    q = _queries(64, seed=401)
    g_s = torch.randn(64, device="cuda")
    g_p16 = torch.randn(64, 16, device="cuda")
    payload16 = torch.randn(64, 16, device="cuda")
    stream = _stream()

    wadj = winder.WindingFieldAdjoint(q, g_s, stream)
    out_g = torch.empty((64, 2, 3), device="cuda")
    out_e = torch.empty(1, device="cuda")
    with pytest.raises(ValueError, match="Unknown adjoint method"):
        wadj.point_normal_gradients(
            pts, nrms, out_g, out_e, stream=stream, method="bogus"
        )

    # D=16 two-stage raises ValueError, while auto falls back cleanly to reversed
    padj = winder.PayloadFieldAdjoint(q, g_p16, stream)
    pf16 = winder.PayloadField(pts, nrms, payload16, stream)
    out_pg16 = torch.empty((64, 16), device="cuda")
    with pytest.raises(ValueError, match="D <= 8"):
        padj.payload_gradients_point_normal(
            pts, nrms, out_pg16, stream=stream, method="twostage"
        )
    with pytest.raises((ValueError, RuntimeError)):
        pf16.payload_gradients(g_p16, q, out_pg16, stream=stream)
    # Auto succeeds for D=16
    padj.payload_gradients_point_normal(
        pts, nrms, out_pg16, stream=stream, method="auto", field=pf16
    )

    # Triangle-mesh WindingField cannot run point-normal geometry_gradients
    verts = torch.tensor(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=torch.float32, device="cuda"
    )
    faces = torch.tensor(
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=torch.uint32, device="cuda"
    )
    mesh_wf = winder.WindingField(verts, faces, stream)
    with pytest.raises((ValueError, RuntimeError)):
        mesh_wf.geometry_gradients(g_s, q, out_g, out_e, stream=stream)


@requires_cuda
@pytest.mark.parametrize("adjoint_method", ["auto", "reversed", "twostage"])
def test_torch_autograd_winding_and_payload(adjoint_method: str):
    n_points, m_queries, dim = 1000, 256, 4
    pts0, nrms0 = _sphere_point_cloud(n_points, seed=500)
    q0 = _queries(m_queries, seed=501)
    gen = torch.Generator(device="cuda").manual_seed(502)
    payload0 = torch.randn(n_points, dim, device="cuda", generator=gen)
    g_s = torch.randn(m_queries, device="cuda", generator=gen)
    g_p = torch.randn(m_queries, dim, device="cuda", generator=gen)
    stream = _stream()

    # Brute references
    ref_wg = torch.empty((n_points, 2, 3), device="cuda")
    ref_we = torch.empty(1, device="cuda")
    winder.brute_force_winding_number_grad_wrt_geometry_point_normal(
        g_s, pts0, nrms0, q0, ref_wg, ref_we, stream=stream
    )
    ref_pg = torch.empty((n_points, dim), device="cuda")
    winder.brute_force_payload_field_grad_wrt_payload_point_normal(
        g_p, pts0, nrms0, q0, ref_pg, stream=stream
    )

    # Scalar winding autograd
    pts = pts0.clone().requires_grad_(True)
    nrms = nrms0.clone().requires_grad_(True)
    q = q0.clone().requires_grad_(True)
    w = wt.winding_point_normals(pts, nrms, q, adjoint_method=adjoint_method)
    (w * g_s).sum().backward()

    assert _rel_rms(nrms.grad, ref_wg[:, 0, :]) < 2e-3
    assert _rel_rms(pts.grad, ref_wg[:, 1, :]) < 2e-3
    assert q.grad is not None and torch.isfinite(q.grad).all()

    # Payload autograd
    pts = pts0.clone().requires_grad_(True)
    nrms = nrms0.clone().requires_grad_(True)
    payload = payload0.clone().requires_grad_(True)
    q = q0.clone().requires_grad_(True)
    out = wt.payload_point_normals(pts, nrms, payload, q, adjoint_method=adjoint_method)
    (out * g_p).sum().backward()

    assert _rel_rms(payload.grad, ref_pg) < 2e-3
    assert pts.grad is not None and torch.isfinite(pts.grad).all()
    assert nrms.grad is not None and torch.isfinite(nrms.grad).all()
    assert q.grad is not None and torch.isfinite(q.grad).all()
