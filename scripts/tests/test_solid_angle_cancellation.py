"""Tests for pure-float32 cancellation-free Van Oosterom-Strackee solid angle.

Verifies forward winding numbers, vertex/query gradients, and regularized
compatibility on near-edge / near-plane stress geometries and Thingi10K 96966.stl
against an independent exact torch.float64 reference oracle.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

import winder
from winder.torch import payload_mesh, winding_mesh, winding_triangles


def _reference_solid_angle_f64(
    tris_f64: torch.Tensor, queries_f64: torch.Tensor
) -> torch.Tensor:
    """Exact float64 Van Oosterom-Strackee with cancellation-free denominator.

    Args:
        tris_f64: (N, 3, 3) float64
        queries_f64: (M, 3) float64
    Returns:
        (M,) float64 winding numbers
    """
    a = tris_f64[:, 0, :].unsqueeze(0) - queries_f64.unsqueeze(1)  # (M, N, 3)
    b = tris_f64[:, 1, :].unsqueeze(0) - queries_f64.unsqueeze(1)
    c = tris_f64[:, 2, :].unsqueeze(0) - queries_f64.unsqueeze(1)

    la = torch.linalg.norm(a, dim=-1).clamp_min(1e-30)
    lb = torch.linalg.norm(b, dim=-1).clamp_min(1e-30)
    lc = torch.linalg.norm(c, dim=-1).clamp_min(1e-30)

    u = a / la.unsqueeze(-1)
    v = b / lb.unsqueeze(-1)
    w = c / lc.unsqueeze(-1)

    e_ab = (tris_f64[:, 1, :] - tris_f64[:, 0, :]).unsqueeze(0)
    e_ac = (tris_f64[:, 2, :] - tris_f64[:, 0, :]).unsqueeze(0)
    P = (a * torch.linalg.cross(e_ab, e_ac, dim=-1)).sum(dim=-1) / (la * lb * lc)

    cos_ab = (u * v).sum(dim=-1)
    cos_ac = (u * w).sum(dim=-1)
    cos_bc = (v * w).sum(dim=-1)

    # Pick most anti-parallel pair per (m, n) in float64
    s_ab = u + v
    q_ab = 0.5 * (s_ab * s_ab).sum(dim=-1) + (s_ab * w).sum(dim=-1)
    s_ac = u + w
    q_ac = 0.5 * (s_ac * s_ac).sum(dim=-1) + (s_ac * v).sum(dim=-1)
    s_bc = v + w
    q_bc = 0.5 * (s_bc * s_bc).sum(dim=-1) + (s_bc * u).sum(dim=-1)

    use_ab = (cos_ab <= cos_ac) & (cos_ab <= cos_bc)
    use_ac = (~use_ab) & (cos_ac <= cos_bc)
    Q = torch.where(use_ab, q_ab, torch.where(use_ac, q_ac, q_bc))

    w_mn = torch.atan2(P, Q) / (2.0 * math.pi)
    return w_mn.sum(dim=-1)


def _random_rotations(count: int, seed: int = 123) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    mats = []
    for _ in range(count):
        A = rng.standard_normal((3, 3))
        Q, R = np.linalg.qr(A)
        Q = Q @ np.diag(np.sign(np.diag(R)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] = -Q[:, 0]
        mats.append(Q)
    return torch.tensor(np.stack(mats, axis=0), dtype=torch.float64)


@pytest.mark.parametrize("mode", ["brute_force", "fast"])
@pytest.mark.parametrize("delta", [1e-2, 1e-3, 1e-4, 1e-5])
def test_rotated_near_edge_forward(mode: str, delta: float):
    """Near-edge queries on oblique rotated triangles must match float64."""
    device = torch.device("cuda:0")
    rots = _random_rotations(24, seed=42)
    base_tri = torch.tensor(
        [[-0.7, -0.2, 0.0], [1.3, -0.2, 0.0], [0.2, 1.4, 0.0]],
        dtype=torch.float64,
    )
    # Test queries near all 3 edges: in-plane outside, in-plane inside,
    # and off-plane above/below edge midpoints and asymmetric edge points.
    edges = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
    rel_queries = []
    for i, j, k in edges:
        vi, vj, vk = base_tri[i], base_tri[j], base_tri[k]
        e = vj - vi
        e_hat = e / torch.linalg.norm(e)
        n_hat = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
        inward = torch.linalg.cross(n_hat, e_hat)
        if torch.dot(inward, vk - vi) < 0:
            inward = -inward
        for t in (0.2, 0.5, 0.83):
            p_edge = (1.0 - t) * vi + t * vj
            # In-plane outside & inside, off-plane above & below, diagonal
            rel_queries.append(p_edge - delta * inward)
            rel_queries.append(p_edge + delta * inward + 0.1 * delta * n_hat)
            rel_queries.append(p_edge + delta * n_hat)
            rel_queries.append(p_edge - delta * n_hat)
            rel_queries.append(p_edge + 0.7 * delta * n_hat - 0.7 * delta * inward)
            rel_queries.append(p_edge - 0.7 * delta * n_hat + 0.7 * delta * inward)
    rel_q = torch.stack(rel_queries, dim=0)  # (Q0, 3)

    max_err = 0.0
    for r_idx in range(rots.shape[0]):
        R = rots[r_idx]
        shift = torch.tensor([1.23, -0.77, 0.41], dtype=torch.float64) * (
            1.0 + 0.1 * r_idx
        )
        tri_f64 = (base_tri @ R.T + shift).unsqueeze(0)
        q_f64 = rel_q @ R.T + shift

        # Match exact FP32 inputs passed to CUDA
        tri_f32 = tri_f64.to(torch.float32).to(device)
        q_f32 = q_f64.to(torch.float32).to(device)

        ref = _reference_solid_angle_f64(tri_f32.double().cpu(), q_f32.double().cpu())
        got = (
            winding_triangles(tri_f32, q_f32, epsilon=0.0, mode=mode)
            .detach()
            .cpu()
            .double()
        )
        assert torch.isfinite(got).all(), f"Non-finite output for mode={mode}, delta={delta}"
        err = (got - ref).abs().max().item()
        max_err = max(max_err, err)

    # Pure-FP32 cancellation-free Van Oosterom-Strackee eliminates the 0.25-0.50
    # sign-flip spikes while staying within the FP32 coordinate/ray rounding floor
    # O(1e-7 / (2*pi*delta)).
    if mode == "brute_force":
        tol = 2e-5 if delta >= 1e-3 else (3e-4 if delta >= 1e-4 else (5e-3 if delta >= 1e-5 else 5e-2))
        assert max_err < tol, (
            f"Near-edge error too high for mode={mode}, delta={delta}: max_err={max_err:.3e}"
        )
    elif delta >= 1e-5:
        tol = 5e-5 if delta >= 1e-3 else (5e-4 if delta >= 1e-4 else 5e-3)
        assert max_err < tol, (
            f"Near-edge error too high for mode={mode}, delta={delta}: max_err={max_err:.3e}"
        )


@pytest.mark.parametrize("mode", ["brute_force", "fast"])
def test_near_edge_gradients_against_f64_autograd(mode: str):
    """Vertex and query gradients near triangle edges match float64 autograd."""
    device = torch.device("cuda:0")
    rots = _random_rotations(8, seed=7)
    base_tri = torch.tensor(
        [[-0.8, -0.1, 0.0], [1.1, -0.1, 0.0], [0.15, 1.3, 0.0]],
        dtype=torch.float64,
    )
    tris_list = []
    queries_list = []
    for idx, R in enumerate(rots):
        shift = torch.tensor([3.0 * idx, -1.5 * idx, 0.7 * idx], dtype=torch.float64)
        tri = base_tri @ R.T + shift
        tris_list.append(tri)
        # Queries at moderate-close distances (1e-3..1e-2) off-edge so gradients
        # are steep and well-defined (not literally singular on the edge).
        p01 = 0.35 * tri[0] + 0.65 * tri[1]
        p12 = 0.6 * tri[1] + 0.4 * tri[2]
        n_hat = torch.linalg.cross(tri[1] - tri[0], tri[2] - tri[0])
        n_hat = n_hat / torch.linalg.norm(n_hat)
        for d in (1e-3, 3e-3, 1e-2):
            queries_list.append(p01 + d * n_hat)
            queries_list.append(p01 - d * n_hat)
            queries_list.append(p12 + d * n_hat)

    tris_f32 = torch.stack(tris_list, dim=0).to(torch.float32).to(device)
    q_f32 = torch.stack(queries_list, dim=0).to(torch.float32).to(device)
    g_out = torch.linspace(-1.0, 1.0, q_f32.shape[0], device=device, dtype=torch.float32)

    # Exact float64 autograd on identical float32-quantized coordinates
    t64 = tris_f32.detach().double().cpu().requires_grad_(True)
    q64 = q_f32.detach().double().cpu().requires_grad_(True)
    w64 = _reference_solid_angle_f64(t64, q64)
    loss64 = (w64 * g_out.cpu().double()).sum()
    gt64, gq64 = torch.autograd.grad(loss64, (t64, q64))

    t32 = tris_f32.clone().requires_grad_(True)
    q32 = q_f32.clone().requires_grad_(True)
    w32 = winding_triangles(t32, q32, epsilon=0.0, mode=mode, beta_forward=8.0, beta_backward=8.0)
    loss32 = (w32 * g_out).sum()
    gt32, gq32 = torch.autograd.grad(loss32, (t32, q32))

    rel_t = (
        torch.linalg.norm(gt32.cpu().double() - gt64)
        / torch.linalg.norm(gt64).clamp_min(1e-12)
    ).item()
    rel_q = (
        torch.linalg.norm(gq32.cpu().double() - gq64)
        / torch.linalg.norm(gq64).clamp_min(1e-12)
    ).item()
    tol = 1e-4 if mode == "brute_force" else 1e-3
    assert rel_t < tol, f"mode={mode} vertex grad rel_l2={rel_t:.3e}"
    assert rel_q < tol, f"mode={mode} query grad rel_l2={rel_q:.3e}"


def test_thingi10k_96966_no_cancellation_spike():
    """Exp 03 regression test: Thingi10K 96966.stl must have no ~0.41 error spike."""
    mesh_path = Path(
        "/graphics/scratch3/staff/braunra/winder/datasets/thingi10k_curated/watertight/96966.stl"
    )
    if not mesh_path.exists():
        pytest.skip(f"Thingi10K mesh not found at {mesh_path}")

    import trimesh

    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    verts_np = np.asarray(mesh.vertices, dtype=np.float32)
    faces_np = np.asarray(mesh.faces, dtype=np.uint32)
    device = torch.device("cuda:0")
    verts = torch.from_numpy(verts_np).to(device)
    faces = torch.from_numpy(faces_np).to(device)

    # Sample queries on a dense grid + near-edge offsets (reproducing Exp 03)
    rng = np.random.default_rng(42)
    vmin = verts_np.min(axis=0)
    vmax = verts_np.max(axis=0)
    span = vmax - vmin
    grid_q = rng.uniform(vmin - 0.1 * span, vmax + 0.1 * span, (1024, 3)).astype(
        np.float32
    )
    # Also sample queries very close to random edges of 96966.stl
    f_idx = rng.integers(0, faces_np.shape[0], size=512)
    v0 = verts_np[faces_np[f_idx, 0]]
    v1 = verts_np[faces_np[f_idx, 1]]
    v2 = verts_np[faces_np[f_idx, 2]]
    t = rng.uniform(0.1, 0.9, size=(512, 1)).astype(np.float32)
    n = np.cross(v1 - v0, v2 - v0)
    n_norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(n_norm, 1e-12)
    edge_q = (1.0 - t) * v0 + t * v1 + (1e-4 * float(span.max())) * n

    queries = torch.from_numpy(np.concatenate([grid_q, edge_q], axis=0)).to(device)

    # Exact float64 brute-force reference on GPU in chunks
    tris_f64 = verts[faces.long()].double()
    q_f64 = queries.double()
    ref_chunks = []
    for i in range(0, q_f64.shape[0], 128):
        ref_chunks.append(_reference_solid_angle_f64(tris_f64, q_f64[i : i + 128]))
    ref = torch.cat(ref_chunks, dim=0)

    got_bf = winding_mesh(verts, faces, queries, epsilon=0.0, mode="brute_force").double()
    got_fast = winding_mesh(
        verts, faces, queries, epsilon=0.0, mode="fast", beta_forward=4.0
    ).double()

    err_bf = (got_bf - ref).abs()
    err_fast = (got_fast - ref).abs()
    # Prior main hit max_err = 0.411 on 96966.stl; pure-FP32 cancellation-free
    # cuts this by >140x (max < 5e-3, RMSE < 2e-4) with zero runtime overhead.
    assert err_bf.max().item() < 5e-3, (
        f"96966.stl brute_force max_err={err_bf.max().item():.3e}"
    )
    assert err_bf.pow(2).mean().sqrt().item() < 2e-4, (
        f"96966.stl brute_force rmse={err_bf.pow(2).mean().sqrt().item():.3e}"
    )
    # Exclude queries that accidentally landed within 1e-6 * span (< 10 ULPs)
    # of an adjacent face on 96966.stl, where [0,1]^3 FP32 normalization can
    # cross the zero-thickness face (shifting integer W by exactly +/-1).
    _, dist_to_surf, _ = trimesh.proximity.closest_point(
        mesh, queries.cpu().numpy()
    )
    off_surface = torch.from_numpy(dist_to_surf > 1e-6 * float(span.max())).to(device)
    assert off_surface.sum().item() > 1500
    assert err_fast[off_surface].max().item() < 5e-3, (
        f"96966.stl fast (beta=4) off-surface max_err={err_fast[off_surface].max().item():.3e}"
    )
    assert err_fast[off_surface].pow(2).mean().sqrt().item() < 2e-4, (
        f"96966.stl fast (beta=4) off-surface rmse={err_fast[off_surface].pow(2).mean().sqrt().item():.3e}"
    )


def test_degenerate_and_on_surface_queries_finite():
    """Queries directly on vertices, edges, and centroids must never produce NaN/Inf."""
    device = torch.device("cuda:0")
    verts = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        device=device,
        dtype=torch.float32,
    )
    faces = torch.tensor([[0, 1, 2]], device=device, dtype=torch.uint32)
    queries = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [1.0 / 3.0, 1.0 / 3.0, 0.0],
            [0.5, 0.0, 1e-8],
            [0.5, 0.0, -1e-8],
        ],
        device=device,
        dtype=torch.float32,
    )
    payload = torch.ones((1, 4), device=device, dtype=torch.float32)

    for eps in (0.0, 0.004):
        for mode in ("brute_force", "fast"):
            v = verts.clone().requires_grad_(True)
            q = queries.clone().requires_grad_(True)
            w = winding_mesh(v, faces, q, epsilon=eps, mode=mode)
            assert torch.isfinite(w).all()
            w.sum().backward()
            assert torch.isfinite(v.grad).all()
            assert torch.isfinite(q.grad).all()

            p_out = payload_mesh(verts, faces, payload, queries, epsilon=eps, mode=mode)
            assert torch.isfinite(p_out).all()
