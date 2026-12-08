"""Epsilon-only gradient APIs vs full adjoint + brute force (CUDA float32).

Scalar `WindingFieldAdjoint.mesh_epsilon_gradient`, `.triangle_epsilon_gradient`,
`.point_normal_epsilon_gradient` return the SAME dL/d(epsilon) as the full
`mesh_gradients` / `triangle_gradients` / `point_normal_gradients`
`epsilon_gradient`, and match brute-force `brute_force_winding_number_grad_wrt_epsilon_*`.

Payload `PayloadFieldAdjoint.mesh_epsilon_gradient`, `.triangle_epsilon_gradient`,
`.point_normal_epsilon_gradient` return the SAME dL/d(epsilon) as the full
`PayloadFieldAdjoint.mesh_gradients` / `.triangle_gradients` / `.point_normal_gradients`
`epsilon_gradient`, and match brute-force `brute_force_payload_field_grad_wrt_epsilon_*`.

Scalar loss implicitly L = Σ_j dL_dW_j * W_j; payload loss implicitly
L = Σ_j <g_j, W(q_j)>, with per-primitive payloads `v_i`, both injected via
`grad_output`. Run: `CUDA_VISIBLE_DEVICES=1 python -m pytest scripts/tests/test_epsilon_only.py`.
"""

import numpy as np
import torch
import trimesh
import winder

STREAM = None
DEV = torch.device("cuda")
BETA = -1.0
EPS = 0.01
TOL = 1e-4


def _stream():
    return torch.cuda.current_stream().cuda_stream


def _t(a, dt=torch.float32):
    return torch.tensor(np.ascontiguousarray(a), dtype=dt, device=DEV).contiguous()


def _mesh():
    m = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    v = _t(m.vertices.astype(np.float32))
    f = _t(m.faces.astype(np.uint32), torch.uint32)
    return v, f, len(m.faces)


def _queries(M=64, seed=0):
    rng = np.random.default_rng(seed)
    return _t((rng.random((M, 3)) * 1.2 - 0.1).astype(np.float32))


def _grad(M, seed=1):
    rng = np.random.default_rng(seed)
    return _t(rng.random(M).astype(np.float32))


def _payload(N, D, seed=2):
    rng = np.random.default_rng(seed)
    return _t(rng.random((N, D)).astype(np.float32))


def _grad_payload(M, D, seed=3):
    rng = np.random.default_rng(seed)
    return _t(rng.random((M, D)).astype(np.float32))


def test_mesh_epsilon_gradient_matches_full_and_brute():
    v, f, _ = _mesh()
    q = _queries()
    g = _grad(len(q))
    sh = _stream()
    nv = v.shape[0]
    eps_full = torch.zeros(1, dtype=torch.float32, device=DEV)
    geo = torch.zeros(nv, 3, dtype=torch.float32, device=DEV)
    winder.WindingFieldAdjoint(q, g, sh).mesh_gradients(
        v, f, geo, eps_full, BETA, EPS, sh
    )
    torch.cuda.synchronize()
    full = eps_full.item()
    eps_only = torch.zeros(1, dtype=torch.float32, device=DEV)
    winder.WindingFieldAdjoint(q, g, sh).mesh_epsilon_gradient(
        v, f, eps_only, BETA, EPS, sh
    )
    torch.cuda.synchronize()
    # brute force full + epsilon-only
    eps_bf_full = torch.zeros(1, dtype=torch.float32, device=DEV)
    geo_bf = torch.zeros(nv, 3, dtype=torch.float32, device=DEV)
    winder.brute_force_winding_number_grad_wrt_geometry_mesh(
        g, v, f, q, geo_bf, eps_bf_full, EPS, sh, False
    )
    torch.cuda.synchronize()
    eps_bf_only = torch.zeros(1, dtype=torch.float32, device=DEV)
    winder.brute_force_winding_number_grad_wrt_epsilon_mesh(
        g, v, f, q, eps_bf_only, EPS, sh, False
    )
    torch.cuda.synchronize()
    print(
        "mesh: full=%.6f only=%.6f bf_full=%.6f bf_only=%.6f"
        % (full, eps_only.item(), eps_bf_full.item(), eps_bf_only.item())
    )
    assert np.isclose(eps_only.item(), full, rtol=TOL, atol=TOL)
    assert np.isclose(eps_only.item(), eps_bf_only.item(), rtol=TOL, atol=TOL)
    assert np.isclose(eps_only.item(), eps_bf_full.item(), rtol=TOL, atol=TOL)


def test_triangle_epsilon_gradient_matches_full_and_brute():
    v, f, N = _mesh()
    tris = v[f.long()].reshape(-1, 3, 3).contiguous()
    q = _queries()
    g = _grad(len(q))
    sh = _stream()
    n = tris.shape[0]
    eps_full = torch.zeros(1, dtype=torch.float32, device=DEV)
    geo = torch.zeros(n, 3, 3, dtype=torch.float32, device=DEV)
    winder.WindingFieldAdjoint(q, g, sh).triangle_gradients(
        tris, geo, eps_full, BETA, EPS, sh
    )
    torch.cuda.synchronize()
    full = eps_full.item()
    eps_only = torch.zeros(1, dtype=torch.float32, device=DEV)
    winder.WindingFieldAdjoint(q, g, sh).triangle_epsilon_gradient(
        tris, eps_only, BETA, EPS, sh
    )
    torch.cuda.synchronize()
    eps_bf_full = torch.zeros(1, dtype=torch.float32, device=DEV)
    geo_bf = torch.zeros(n, 3, 3, dtype=torch.float32, device=DEV)
    winder.brute_force_winding_number_grad_wrt_geometry_triangle_soup(
        g, tris, q, geo_bf, eps_bf_full, EPS, sh
    )
    torch.cuda.synchronize()
    eps_bf_only = torch.zeros(1, dtype=torch.float32, device=DEV)
    winder.brute_force_winding_number_grad_wrt_epsilon_triangle_soup(
        g, tris, q, eps_bf_only, EPS, sh, False
    )
    torch.cuda.synchronize()
    print(
        "tri: full=%.6f only=%.6f bf_full=%.6f bf_only=%.6f"
        % (full, eps_only.item(), eps_bf_full.item(), eps_bf_only.item())
    )
    assert np.isclose(eps_only.item(), full, rtol=TOL, atol=TOL)
    assert np.isclose(eps_only.item(), eps_bf_only.item(), rtol=TOL, atol=TOL)
    assert np.isclose(eps_only.item(), eps_bf_full.item(), rtol=TOL, atol=TOL)


def test_point_normal_epsilon_gradient_matches_full_and_brute():
    v, f, N = _mesh()
    tris = v[f.long()].reshape(-1, 3, 3)
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    pts = (v0 + v1 + v2) / 3.0
    nrm = 0.5 * torch.cross(v1 - v0, v2 - v0, dim=1)
    n = len(pts)
    q = _queries()
    g = _grad(len(q))
    sh = _stream()
    eps_full = torch.zeros(1, dtype=torch.float32, device=DEV)
    geo = torch.zeros(n, 2, 3, dtype=torch.float32, device=DEV)
    winder.WindingFieldAdjoint(q, g, sh).point_normal_gradients(
        pts.contiguous(), nrm.contiguous(), geo, eps_full, BETA, EPS, sh
    )
    torch.cuda.synchronize()
    full = eps_full.item()
    eps_only = torch.zeros(1, dtype=torch.float32, device=DEV)
    winder.WindingFieldAdjoint(q, g, sh).point_normal_epsilon_gradient(
        pts.contiguous(), nrm.contiguous(), eps_only, BETA, EPS, sh
    )
    torch.cuda.synchronize()
    eps_bf_full = torch.zeros(1, dtype=torch.float32, device=DEV)
    geo_bf = torch.zeros(n, 2, 3, dtype=torch.float32, device=DEV)
    winder.brute_force_winding_number_grad_wrt_geometry_point_normal(
        g, pts.contiguous(), nrm.contiguous(), q, geo_bf, eps_bf_full, EPS, sh
    )
    torch.cuda.synchronize()
    eps_bf_only = torch.zeros(1, dtype=torch.float32, device=DEV)
    winder.brute_force_winding_number_grad_wrt_epsilon_point_normal(
        g, pts.contiguous(), nrm.contiguous(), q, eps_bf_only, EPS, sh, False
    )
    torch.cuda.synchronize()
    print(
        "pn: full=%.6f only=%.6f bf_full=%.6f bf_only=%.6f"
        % (full, eps_only.item(), eps_bf_full.item(), eps_bf_only.item())
    )
    assert np.isclose(eps_only.item(), full, rtol=TOL, atol=TOL)
    assert np.isclose(eps_only.item(), eps_bf_only.item(), rtol=TOL, atol=TOL)
    assert np.isclose(eps_only.item(), eps_bf_full.item(), rtol=TOL, atol=TOL)


def test_payload_mesh_epsilon_gradient_matches_full_and_brute():
    v, f, N = _mesh()
    K = v.shape[0]
    D = 4
    q = _queries()
    g = _grad_payload(len(q), D)
    payload = _payload(N, D)
    sh = _stream()
    eps_full = torch.zeros(1, dtype=torch.float32, device=DEV)
    geo = torch.zeros(K, 3, dtype=torch.float32, device=DEV)
    winder.PayloadFieldAdjoint(q, g, sh).mesh_gradients(
        v, f, payload, geo, eps_full, BETA, EPS, sh
    )
    torch.cuda.synchronize()
    full = eps_full.item()
    eps_only = torch.zeros(1, dtype=torch.float32, device=DEV)
    winder.PayloadFieldAdjoint(q, g, sh).mesh_epsilon_gradient(
        v, f, payload, eps_only, BETA, EPS, sh
    )
    torch.cuda.synchronize()
    only = eps_only.item()
    eps_bf_full = torch.zeros(1, dtype=torch.float32, device=DEV)
    geo_bf = torch.zeros(K, 3, dtype=torch.float32, device=DEV)
    winder.brute_force_payload_field_grad_wrt_geometry_mesh(
        g, v, f, payload, q, geo_bf, eps_bf_full, EPS, sh, False
    )
    torch.cuda.synchronize()
    bf_full = eps_bf_full.item()
    eps_bf_only = torch.zeros(1, dtype=torch.float32, device=DEV)
    winder.brute_force_payload_field_grad_wrt_epsilon_mesh(
        g, v, f, payload, q, eps_bf_only, EPS, sh, False
    )
    torch.cuda.synchronize()
    bf_only = eps_bf_only.item()
    print(
        "payload mesh: full=%.6f only=%.6f bf_full=%.6f bf_only=%.6f"
        % (full, only, bf_full, bf_only)
    )
    assert np.isclose(only, full, rtol=TOL, atol=TOL)
    assert np.isclose(only, bf_only, rtol=TOL, atol=TOL)
    assert np.isclose(only, bf_full, rtol=TOL, atol=TOL)


def test_payload_triangle_epsilon_gradient_matches_full_and_brute():
    v, f, _ = _mesh()
    tris = v[f.long()].reshape(-1, 3, 3).contiguous()
    N = tris.shape[0]
    D = 4
    q = _queries()
    g = _grad_payload(len(q), D)
    payload = _payload(N, D)
    sh = _stream()
    eps_full = torch.zeros(1, dtype=torch.float32, device=DEV)
    geo = torch.zeros(N, 3, 3, dtype=torch.float32, device=DEV)
    winder.PayloadFieldAdjoint(q, g, sh).triangle_gradients(
        tris, payload, geo, eps_full, BETA, EPS, sh
    )
    torch.cuda.synchronize()
    full = eps_full.item()
    eps_only = torch.zeros(1, dtype=torch.float32, device=DEV)
    winder.PayloadFieldAdjoint(q, g, sh).triangle_epsilon_gradient(
        tris, payload, eps_only, BETA, EPS, sh
    )
    torch.cuda.synchronize()
    only = eps_only.item()
    eps_bf_full = torch.zeros(1, dtype=torch.float32, device=DEV)
    geo_bf = torch.zeros(N, 3, 3, dtype=torch.float32, device=DEV)
    winder.brute_force_payload_field_grad_wrt_geometry_triangle_soup(
        g, tris, payload, q, geo_bf, eps_bf_full, EPS, sh
    )
    torch.cuda.synchronize()
    bf_full = eps_bf_full.item()
    eps_bf_only = torch.zeros(1, dtype=torch.float32, device=DEV)
    winder.brute_force_payload_field_grad_wrt_epsilon_triangle_soup(
        g, tris, payload, q, eps_bf_only, EPS, sh, False
    )
    torch.cuda.synchronize()
    bf_only = eps_bf_only.item()
    print(
        "payload tri: full=%.6f only=%.6f bf_full=%.6f bf_only=%.6f"
        % (full, only, bf_full, bf_only)
    )
    assert np.isclose(only, full, rtol=TOL, atol=TOL)
    assert np.isclose(only, bf_only, rtol=TOL, atol=TOL)
    assert np.isclose(only, bf_full, rtol=TOL, atol=TOL)


def test_payload_point_normal_epsilon_gradient_matches_full_and_brute():
    v, f, _ = _mesh()
    tris = v[f.long()].reshape(-1, 3, 3)
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    pts = (v0 + v1 + v2) / 3.0
    nrm = 0.5 * torch.cross(v1 - v0, v2 - v0, dim=1)
    N = len(pts)
    D = 4
    q = _queries()
    g = _grad_payload(len(q), D)
    payload = _payload(N, D)
    sh = _stream()
    pts = pts.contiguous()
    nrm = nrm.contiguous()
    eps_full = torch.zeros(1, dtype=torch.float32, device=DEV)
    geo = torch.zeros(N, 2, 3, dtype=torch.float32, device=DEV)
    winder.PayloadFieldAdjoint(q, g, sh).point_normal_gradients(
        pts, nrm, payload, geo, eps_full, BETA, EPS, sh
    )
    torch.cuda.synchronize()
    full = eps_full.item()
    eps_only = torch.zeros(1, dtype=torch.float32, device=DEV)
    winder.PayloadFieldAdjoint(q, g, sh).point_normal_epsilon_gradient(
        pts, nrm, payload, eps_only, BETA, EPS, sh
    )
    torch.cuda.synchronize()
    only = eps_only.item()
    eps_bf_full = torch.zeros(1, dtype=torch.float32, device=DEV)
    geo_bf = torch.zeros(N, 2, 3, dtype=torch.float32, device=DEV)
    winder.brute_force_payload_field_grad_wrt_geometry_point_normal(
        g, pts, nrm, payload, q, geo_bf, eps_bf_full, EPS, sh
    )
    torch.cuda.synchronize()
    bf_full = eps_bf_full.item()
    eps_bf_only = torch.zeros(1, dtype=torch.float32, device=DEV)
    winder.brute_force_payload_field_grad_wrt_epsilon_point_normal(
        g, pts, nrm, payload, q, eps_bf_only, EPS, sh, False
    )
    torch.cuda.synchronize()
    bf_only = eps_bf_only.item()
    print(
        "payload pn: full=%.6f only=%.6f bf_full=%.6f bf_only=%.6f"
        % (full, only, bf_full, bf_only)
    )
    assert np.isclose(only, full, rtol=TOL, atol=TOL)
    assert np.isclose(only, bf_only, rtol=TOL, atol=TOL)
    assert np.isclose(only, bf_full, rtol=TOL, atol=TOL)


if __name__ == "__main__":
    test_mesh_epsilon_gradient_matches_full_and_brute()
    test_triangle_epsilon_gradient_matches_full_and_brute()
    test_point_normal_epsilon_gradient_matches_full_and_brute()
    test_payload_mesh_epsilon_gradient_matches_full_and_brute()
    test_payload_triangle_epsilon_gradient_matches_full_and_brute()
    test_payload_point_normal_epsilon_gradient_matches_full_and_brute()
    print("OK")
