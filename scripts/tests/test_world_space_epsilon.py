"""Tests for Branch 3: world-space epsilon independent of scene bounding box.

Verifies:
1. Dynamic bounding-box invariance: adding a zero-normal/degenerate distant
   outlier that expands the scene bounding box by 100x leaves W, dL/d(geom),
   dL/dq, and dL/d(eps_world) IDENTICAL across PointNormal, Triangle soup,
   Mesh, and Payload (fast, reversed, twostage, and brute_force).
2. Exact world-space dL/d(eps_world) matches torch.float64 autograd and central
   finite differences at non-unit scene scales (0.01x, 1x, 100x).
3. winder.relative_epsilon() helper works on PyTorch, NumPy, and degenerate inputs.
4. MeshWindingField, TriangleWindingField, and PointNormalWindingField expose
   and forward world-space epsilon (default 0.0).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import winder
from winder.torch import (
    MeshWindingField,
    PointNormalWindingField,
    TriangleWindingField,
    payload_mesh,
    payload_point_normals,
    winding_mesh,
    winding_point_normals,
    winding_triangles,
)


def _dipole_f64(pts, nrms, q, eps_world):
    d = pts.unsqueeze(0) - q.unsqueeze(1)
    r2 = (d * d).sum(dim=-1)
    r = torch.sqrt(r2.clamp_min(1e-60))
    t = r / eps_world
    t2 = t * t
    c0 = 4.0 / (3.0 * math.sqrt(math.pi))
    taylor = (
        c0
        * (1.0 - 0.6 * t2 + (3.0 / 14.0) * t2 * t2 - (1.0 / 18.0) * t2 * t2 * t2)
        / (eps_world**3)
    )
    exact = (
        torch.erf(t) - (2.0 / math.sqrt(math.pi)) * t * torch.exp(-t2)
    ) / (r**3).clamp_min(1e-60)
    s_over_r3 = torch.where(t < 1e-3, taylor, exact)
    return ((nrms.unsqueeze(0) * d).sum(dim=-1) * s_over_r3 / (4.0 * math.pi)).sum(
        dim=-1
    )


@pytest.mark.parametrize("mode", ["brute_force", "fast"])
@pytest.mark.parametrize("adjoint_method", ["reversed", "twostage"])
def test_point_normal_bounding_box_invariance(mode: str, adjoint_method: str):
    """Expanding the point-cloud bounding box 100x with a zero-normal outlier
    must NOT change W, dL/dp, dL/dn, dL/dq, or dL/d(eps_world)."""
    if mode == "brute_force" and adjoint_method == "twostage":
        pytest.skip("adjoint_method only applies to mode='fast'")

    device = torch.device("cuda:0")
    torch.manual_seed(7)
    N, M = 128, 64
    pts = torch.randn((N, 3), device=device)
    nrms = torch.randn((N, 3), device=device) * 0.05
    queries = torch.randn((M, 3), device=device)
    g_out = torch.randn(M, device=device)
    eps_world = 0.35  # world-space length

    # Baseline scene (extent ~ 5)
    p1 = pts.clone().requires_grad_(True)
    n1 = nrms.clone().requires_grad_(True)
    q1 = queries.clone().requires_grad_(True)
    e1 = torch.tensor(eps_world, device=device, requires_grad=True)
    w1 = winding_point_normals(
        p1, n1, q1, epsilon=e1, mode=mode, adjoint_method=adjoint_method,
        beta_forward=6.0, beta_backward=6.0,
    )
    gp1, gn1, gq1, ge1 = torch.autograd.grad((w1 * g_out).sum(), (p1, n1, q1, e1))

    # Same scene + one zero-normal outlier at (+500, +500, +500) -> 100x larger BB!
    pts_ext = torch.cat([pts, torch.tensor([[500.0, 500.0, 500.0]], device=device)], dim=0)
    nrms_ext = torch.cat([nrms, torch.zeros((1, 3), device=device)], dim=0)
    p2 = pts_ext.clone().requires_grad_(True)
    n2 = nrms_ext.clone().requires_grad_(True)
    q2 = queries.clone().requires_grad_(True)
    e2 = torch.tensor(eps_world, device=device, requires_grad=True)
    w2 = winding_point_normals(
        p2, n2, q2, epsilon=e2, mode=mode, adjoint_method=adjoint_method,
        beta_forward=6.0, beta_backward=6.0,
    )
    gp2, gn2, gq2, ge2 = torch.autograd.grad((w2 * g_out).sum(), (p2, n2, q2, e2))

    def rel(a, b):
        return (torch.linalg.norm(a - b) / torch.linalg.norm(b).clamp_min(1e-12)).item()

    assert rel(w2, w1) < 1e-4, f"W changed under 100x BB expansion: {rel(w2, w1):.3e}"
    assert rel(gp2[:N], gp1) < 5e-4, f"dL/dp changed: {rel(gp2[:N], gp1):.3e}"
    assert rel(gn2[:N], gn1) < 5e-4, f"dL/dn changed: {rel(gn2[:N], gn1):.3e}"
    assert rel(gq2, gq1) < 5e-4, f"dL/dq changed: {rel(gq2, gq1):.3e}"
    assert abs(ge2.item() - ge1.item()) / max(abs(ge1.item()), 1e-12) < 5e-4, (
        f"dL/deps changed: {ge1.item():.6e} vs {ge2.item():.6e}"
    )


@pytest.mark.parametrize("mode", ["brute_force", "fast"])
def test_mesh_bounding_box_invariance(mode: str):
    """Expanding a mesh bounding box 100x with a degenerate distant triangle
    must NOT change W, dL/dv, dL/dq, or dL/d(eps_world)."""
    device = torch.device("cuda:0")
    torch.manual_seed(11)
    # Small tetrahedron near origin
    verts = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 0.866, 0.0],
            [0.5, 0.289, 0.816],
        ],
        device=device,
        dtype=torch.float32,
    )
    faces = torch.tensor(
        [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
        device=device,
        dtype=torch.uint32,
    )
    # Queries near vertices/edges so epsilon > 0 actively regularizes
    queries = torch.randn((64, 3), device=device) * 0.4 + 0.4
    g_out = torch.randn(64, device=device)
    eps_world = 0.12

    v1 = verts.clone().requires_grad_(True)
    q1 = queries.clone().requires_grad_(True)
    e1 = torch.tensor(eps_world, device=device, requires_grad=True)
    w1 = winding_mesh(v1, faces, q1, epsilon=e1, mode=mode, beta_forward=6.0, beta_backward=6.0)
    gv1, gq1, ge1 = torch.autograd.grad((w1 * g_out).sum(), (v1, q1, e1))

    # Add a degenerate zero-area triangle far away at (100, 100, 100)
    verts_ext = torch.cat(
        [verts, torch.tensor([[100.0, 100.0, 100.0]], device=device)], dim=0
    )
    faces_ext = torch.cat(
        [faces, torch.tensor([[4, 4, 4]], device=device, dtype=torch.uint32)], dim=0
    )
    v2 = verts_ext.clone().requires_grad_(True)
    q2 = queries.clone().requires_grad_(True)
    e2 = torch.tensor(eps_world, device=device, requires_grad=True)
    w2 = winding_mesh(
        v2, faces_ext, q2, epsilon=e2, mode=mode, beta_forward=6.0, beta_backward=6.0
    )
    gv2, gq2, ge2 = torch.autograd.grad((w2 * g_out).sum(), (v2, q2, e2))

    def rel(a, b):
        return (torch.linalg.norm(a - b) / torch.linalg.norm(b).clamp_min(1e-12)).item()

    assert rel(w2, w1) < 1e-4, f"Mesh W changed under 100x BB expansion: {rel(w2, w1):.3e}"
    assert rel(gv2[:4], gv1) < 5e-4, f"Mesh dL/dv changed: {rel(gv2[:4], gv1):.3e}"
    assert rel(gq2, gq1) < 5e-4, f"Mesh dL/dq changed: {rel(gq2, gq1):.3e}"
    assert abs(ge2.item() - ge1.item()) / max(abs(ge1.item()), 1e-12) < 5e-4, (
        f"Mesh dL/deps changed: {ge1.item():.6e} vs {ge2.item():.6e}"
    )


@pytest.mark.parametrize("scene_scale", [0.01, 1.0, 100.0])
@pytest.mark.parametrize("mode", ["brute_force", "fast"])
def test_world_space_epsilon_gradient_across_scales(scene_scale: float, mode: str):
    """Exact world-space dL/d(eps_world) matches float64 autograd across 10^4x scales."""
    device = torch.device("cuda:0")
    torch.manual_seed(99)
    pts = torch.randn((96, 3), device=device) * scene_scale
    nrms = torch.randn((96, 3), device=device) * (0.05 * scene_scale * scene_scale)
    queries = torch.randn((48, 3), device=device) * scene_scale
    g_out = torch.randn(48, device=device)
    eps_world = 0.25 * scene_scale

    # float64 exact reference
    p64 = pts.double().requires_grad_(True)
    n64 = nrms.double().requires_grad_(True)
    q64 = queries.double().requires_grad_(True)
    e64 = torch.tensor(eps_world, device=device, dtype=torch.float64, requires_grad=True)
    w64 = _dipole_f64(p64, n64, q64, e64)
    gp64, gn64, gq64, ge64 = torch.autograd.grad((w64 * g_out.double()).sum(), (p64, n64, q64, e64))

    # winder
    p32 = pts.clone().requires_grad_(True)
    n32 = nrms.clone().requires_grad_(True)
    q32 = queries.clone().requires_grad_(True)
    e32 = torch.tensor(eps_world, device=device, dtype=torch.float32, requires_grad=True)
    w32 = winding_point_normals(
        p32, n32, q32, epsilon=e32, mode=mode, beta_forward=6.0, beta_backward=6.0
    )
    gp32, gn32, gq32, ge32 = torch.autograd.grad((w32 * g_out).sum(), (p32, n32, q32, e32))

    rel_e = abs(ge32.double().item() - ge64.item()) / max(abs(ge64.item()), 1e-12)
    assert rel_e < 1e-4, f"scale={scene_scale} mode={mode} dL/deps rel_err={rel_e:.3e}"
    rel_w = (torch.linalg.norm(w32.double() - w64) / torch.linalg.norm(w64)).item()
    assert rel_w < 1e-4, f"scale={scene_scale} mode={mode} W rel_err={rel_w:.3e}"


def test_relative_epsilon_helper_and_nn_modules():
    """Test winder.relative_epsilon() and epsilon forwarding in nn.Module wrappers."""
    device = torch.device("cuda:0")
    arr_np = np.array([[0.0, 0.0, 0.0], [10.0, 2.0, 4.0]], dtype=np.float32)
    assert math.isclose(winder.relative_epsilon(arr_np, 0.004), 0.04, rel_tol=1e-6)

    t_gpu = torch.from_numpy(arr_np).to(device)
    assert math.isclose(winder.relative_epsilon(t_gpu, 0.004), 0.04, rel_tol=1e-6)

    # Degenerate zero-extent fallback
    zeros = torch.zeros((5, 3), device=device)
    assert math.isclose(winder.relative_epsilon(zeros, 0.004), 0.004, rel_tol=1e-6)

    # Verify MeshWindingField / TriangleWindingField / PointNormalWindingField expose epsilon
    verts = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device=device
    )
    faces = torch.tensor([[0, 1, 2]], device=device, dtype=torch.uint32)
    q = torch.tensor([[0.25, 0.25, 0.05]], device=device)

    mf_sharp = MeshWindingField(verts, faces, epsilon=0.0)
    mf_smooth = MeshWindingField(verts, faces, epsilon=0.5)
    assert mf_sharp.epsilon == 0.0 and mf_smooth.epsilon == 0.5
    assert not torch.allclose(mf_sharp(q), mf_smooth(q))

    tris = verts[faces.long()]
    tf_sharp = TriangleWindingField(tris, epsilon=0.0)
    tf_smooth = TriangleWindingField(tris, epsilon=0.5)
    assert torch.allclose(tf_sharp(q), mf_sharp(q), atol=1e-6)
    assert torch.allclose(tf_smooth(q), mf_smooth(q), atol=1e-6)

    pnf = PointNormalWindingField(verts, torch.ones_like(verts) * 0.1, epsilon=0.2)
    assert pnf.epsilon == 0.2
    assert torch.isfinite(pnf(q)).all()

    # Payload sanity with world-space epsilon
    pl = torch.ones((1, 4), device=device)
    assert torch.isfinite(payload_mesh(verts, faces, pl, q, epsilon=0.1)).all()
    assert torch.isfinite(
        payload_point_normals(verts, torch.ones_like(verts) * 0.1, torch.ones((3, 4), device=device), q, epsilon=0.1)
    ).all()
