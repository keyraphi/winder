"""Shared vectorized float64 PyTorch autograd reference kernels for Winder tests.

Provides exact, autograd-safe, batched (M, N) float64 reference evaluators
matching Winder's current CUDA kernels:
  - PointNormal:
      * dipole_kernel="gaussian": 5th-order Taylor for t < 0.1,
        erf(t) - (2/sqrt(pi))*t*exp(-t^2) for 0.1 <= t < 4.0, sharp for t >= 4.0.
      * dipole_kernel="compact": C^2 polynomial
        S_K(t) = (35/8)t^3 - (21/4)t^5 + (15/8)t^7 for t < 1.0, sharp for t >= 1.0.
  - Triangle / Mesh:
      * Exact sharp Van Oosterom-Strackee for eps = 0 or |h| >= eps.
      * Exact closed-form 3D radial compact convolution RegCompactConv
        w_{T,eps} = w_T * K_eps with K_eps(r) = (105/(32*pi*eps^3)) (1 - r^2/eps^2)_+^2
        for eps > 0 and |h| < eps.

Both evaluators accept world-space `eps` as either:
  - float / 0-D torch.Tensor (scalar epsilon), or
  - 1-D (N,) torch.Tensor (per-primitive or area-derived epsilon_i = c * sqrt(A_i)).
"""

from __future__ import annotations

import math
from typing import Union

import numpy as np
import torch

INV_FOUR_PI: float = 1.0 / (4.0 * math.pi)
INV_TWO_PI: float = 1.0 / (2.0 * math.pi)
TWO_OVER_SQRT_PI: float = 2.0 / math.sqrt(math.pi)
FOUR_OVER_3SQRT_PI: float = 4.0 / (3.0 * math.sqrt(math.pi))

EpsLike = Union[float, torch.Tensor]


def _as_eps_tensor(
    eps: EpsLike, *, n_prims: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Return epsilon broadcastable to (1, N) on (device, dtype), preserving grad."""
    if isinstance(eps, torch.Tensor):
        t = eps.to(device=device, dtype=dtype)
        if t.ndim == 0:
            return t.view(1, 1).expand(1, n_prims)
        if t.ndim == 1 and t.shape[0] == 1:
            return t.view(1, 1).expand(1, n_prims)
        if t.ndim == 1 and t.shape[0] == n_prims:
            return t.view(1, n_prims)
        raise ValueError(f"Expected scalar or ({n_prims},) eps tensor, got {tuple(t.shape)}")
    return torch.full((1, n_prims), float(eps), dtype=dtype, device=device)


# =============================================================================
# Point-Normal Reference Kernel (Gaussian & Compact, scalar or per-primitive)
# =============================================================================


def ref_pn_winding_matrix_f64(
    points: torch.Tensor,
    normals: torch.Tensor,
    queries: torch.Tensor,
    eps: EpsLike = 0.0,
    dipole_kernel: str = "gaussian",
) -> torch.Tensor:
    """Compute (M, N) point-normal winding matrix in float64 (autograd-safe).

    Parameters
    ----------
    points : (N, 3) float64 tensor
    normals : (N, 3) float64 tensor (area-scaled normals m_i = a_i * n_i)
    queries : (M, 3) float64 tensor
    eps : float, 0-D tensor, or (N,) tensor (world-space)
    dipole_kernel : "gaussian" or "compact"
    """
    if dipole_kernel not in ("gaussian", "compact"):
        raise ValueError(f"Unknown dipole_kernel: {dipole_kernel!r}")

    dtype = points.dtype
    device = points.device
    n_prims = points.shape[0]
    if n_prims == 0 or queries.shape[0] == 0:
        return torch.zeros((queries.shape[0], n_prims), dtype=dtype, device=device)

    d = points.unsqueeze(0) - queries.unsqueeze(1)  # (M, N, 3)
    dist2 = (d * d).sum(dim=-1)  # (M, N)
    dot_n_d = (normals.unsqueeze(0) * d).sum(dim=-1)  # (M, N)

    # Sharp branch: avoid 0/0 NaN backward at exact r = 0
    sharp_pos = dist2 > 0.0
    dist2_safe = torch.where(sharp_pos, dist2, torch.ones_like(dist2))
    inv_dist3_sharp = torch.where(
        sharp_pos, dist2_safe.pow(-1.5), torch.zeros_like(dist2)
    )

    eps_b = _as_eps_tensor(eps, n_prims=n_prims, dtype=dtype, device=device)
    has_eps = eps_b > 0.0
    if not bool(has_eps.detach().any()):
        return dot_n_d * inv_dist3_sharp * INV_FOUR_PI

    eps_safe = torch.where(has_eps, eps_b, torch.ones_like(eps_b))
    inv_eps = 1.0 / eps_safe
    inv_eps2 = inv_eps * inv_eps
    inv_eps3 = inv_eps2 * inv_eps

    if dipole_kernel == "compact":
        # S_K(t) / r^3 = (35/8 - 21/4 * t^2 + 15/8 * t^4) / eps^3 for t < 1
        t2 = dist2 * inv_eps2
        in_band = has_eps & (t2 < 1.0)
        compact_in = (35.0 / 8.0 - (21.0 / 4.0) * t2 + (15.0 / 8.0) * t2 * t2) * inv_eps3
        s_over_dist3 = torch.where(in_band, compact_in, inv_dist3_sharp)
        return dot_n_d * s_over_dist3 * INV_FOUR_PI

    # Gaussian dipole kernel:
    #   t < 0.1: (4/(3*sqrt(pi))) * (1 - 3/5 t^2 + 3/14 t^4) / eps^3
    #   0.1 <= t < 4.0: (erf(t) - (2/sqrt(pi)) t exp(-t^2)) / r^3
    #   t >= 4.0: 1 / r^3
    t2 = dist2 * inv_eps2
    near_mask = has_eps & (t2 < 0.01)
    mid_mask = has_eps & (t2 >= 0.01) & (t2 < 16.0)

    near_val = (FOUR_OVER_3SQRT_PI * inv_eps3) * (
        1.0 + t2 * (-0.6 + (3.0 / 14.0) * t2)
    )

    # Safe sqrt only on mid_mask (where t2 >= 0.01 > 0 strictly)
    dist_mid = torch.sqrt(torch.where(mid_mask, dist2, torch.ones_like(dist2)))
    t_mid = dist_mid * inv_eps
    s_mid = torch.erf(t_mid) - TWO_OVER_SQRT_PI * t_mid * torch.exp(-t_mid * t_mid)
    mid_val = s_mid / (dist_mid * dist_mid * dist_mid)

    s_over_dist3 = torch.where(
        near_mask, near_val, torch.where(mid_mask, mid_val, inv_dist3_sharp)
    )
    return dot_n_d * s_over_dist3 * INV_FOUR_PI


# =============================================================================
# Triangle / Mesh Reference Kernel (Exact Sharp & RegCompactConv, vectorized)
# =============================================================================


def _sharp_solid_angle_vec_f64(
    v0: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor, q: torch.Tensor
) -> torch.Tensor:
    """Vectorized sharp Van Oosterom-Strackee solid angle / (4*pi), shape (M, N)."""
    a = v0 - q
    b = v1 - q
    c = v2 - q

    a2 = (a * a).sum(dim=-1)
    b2 = (b * b).sum(dim=-1)
    c2 = (c * c).sum(dim=-1)

    la = torch.where(a2 > 0.0, torch.sqrt(torch.where(a2 > 0.0, a2, torch.ones_like(a2))), torch.zeros_like(a2))
    lb = torch.where(b2 > 0.0, torch.sqrt(torch.where(b2 > 0.0, b2, torch.ones_like(b2))), torch.zeros_like(b2))
    lc = torch.where(c2 > 0.0, torch.sqrt(torch.where(c2 > 0.0, c2, torch.ones_like(c2))), torch.zeros_like(c2))

    num = (a * torch.linalg.cross(b, c, dim=-1)).sum(dim=-1)
    den = (
        la * lb * lc
        + (a * b).sum(dim=-1) * lc
        + (b * c).sum(dim=-1) * la
        + (c * a).sum(dim=-1) * lb
    )

    nondeg = (num * num + den * den) > 0.0
    num_s = torch.where(nondeg, num, torch.zeros_like(num))
    den_s = torch.where(nondeg, den, torch.ones_like(den))
    return torch.where(nondeg, torch.atan2(num_s, den_s) * INV_TWO_PI, torch.zeros_like(num))


def _eval_M_poly_vec(zh_signed: torch.Tensor) -> torch.Tensor:
    """M(z) = 35/16 z - 35/16 z^3 + 21/16 z^5 - 5/16 z^7 for |z| <= 1."""
    z2 = zh_signed * zh_signed
    return zh_signed * (
        35.0 / 16.0 + z2 * (-35.0 / 16.0 + z2 * (21.0 / 16.0 - 5.0 / 16.0 * z2))
    )


def _eval_outside_segment_forward_vec(
    u0: torch.Tensor,
    u1: torch.Tensor,
    h: torch.Tensor,
    d: torch.Tensor,
    M_h: torch.Tensor,
    active: torch.Tensor,
) -> torch.Tensor:
    """Vectorized outside-segment integral (M_h * dtheta - dphi) for [u0, u1].

    Autograd-safe: inactive entries are replaced with strictly well-conditioned
    dummy values before any sqrt/div/atan2 and masked to zero at output.
    """
    eff = active & (u1 > u0)
    ones = torch.ones_like(u0)
    twos = torch.full_like(u0, 2.0)
    zeros = torch.zeros_like(u0)

    # Safe coordinates for inactive lanes (u0=1, u1=2, h=0, d=1 -> strictly outside)
    u0s = torch.where(eff, u0, ones)
    u1s = torch.where(eff, u1, twos)
    hs = torch.where(eff, h, zeros)
    ds = torch.where(eff, d, ones)

    p2 = hs * hs + ds * ds
    r0_sq = p2 + u0s * u0s
    r1_sq = p2 + u1s * u1s
    # On any genuinely active outside segment, r0, r1 >= eps > 0.
    r0 = torch.sqrt(torch.where(r0_sq > 0.0, r0_sq, ones))
    r1 = torch.sqrt(torch.where(r1_sq > 0.0, r1_sq, ones))

    # dtheta = atan2(d * (u1 - u0), d^2 + u0 * u1)
    dt_num = ds * (u1s - u0s)
    dt_den = ds * ds + u0s * u1s
    dt_ok = (dt_num * dt_num + dt_den * dt_den) > 0.0
    dtheta = torch.where(
        dt_ok,
        torch.atan2(
            torch.where(dt_ok, dt_num, zeros),
            torch.where(dt_ok, dt_den, ones),
        ),
        zeros,
    )

    # dphi: split by same-sign (u0 * u1 >= 0) vs opposite-sign (u0 < 0 < u1)
    same_sign = (u0s * u1s) >= 0.0

    # --- Same-sign branch ---
    denom_ss = u1s * r0 + u0s * r1
    denom_ss_ok = same_sign & (denom_ss.abs() > 0.0)
    denom_ss_safe = torch.where(denom_ss_ok, denom_ss, ones)
    num_ss = (u1s - u0s) * (u1s + u0s) * p2 / denom_ss_safe
    den_ss = ds * ds * r0 * r1 + hs * hs * u0s * u1s

    # Exact Taylor when both d == 0 and h == 0 (den_ss == 0 on same-sign active)
    u0_nz = torch.where(u0s.abs() > 0.0, u0s, ones)
    u1_nz = torch.where(u1s.abs() > 0.0, u1s, twos)
    sgn_u = torch.where(u0s > 0.0, ones, -ones)
    dphi_ss_taylor = ds * hs * 0.5 * sgn_u * (1.0 / (u0_nz * u0_nz) - 1.0 / (u1_nz * u1_nz))

    ss_atan_ok = denom_ss_ok & (den_ss.abs() > 0.0)
    dphi_ss_atan = torch.atan2(
        torch.where(ss_atan_ok, ds * hs * num_ss, zeros),
        torch.where(ss_atan_ok, den_ss, ones),
    )
    dphi_ss = torch.where(
        denom_ss_ok,
        torch.where(den_ss.abs() > 0.0, dphi_ss_atan, dphi_ss_taylor),
        zeros,
    )

    # --- Opposite-sign branch (u0 < 0 < u1 => p2 >= eps^2 > h^2 => d != 0 strictly) ---
    opp = eff & (~same_sign)
    d_opp = torch.where(opp, ds, ones)
    h_opp = torch.where(opp, hs, zeros)
    u0_opp = torch.where(opp, u0s, -ones)
    u1_opp = torch.where(opp, u1s, ones)
    r0_opp = torch.where(opp, r0, twos)
    r1_opp = torch.where(opp, r1, twos)
    dphi_os = torch.atan2(d_opp * h_opp * u1_opp, d_opp * d_opp * r1_opp) - torch.atan2(
        d_opp * h_opp * u0_opp, d_opp * d_opp * r0_opp
    )

    dphi = torch.where(same_sign, dphi_ss, dphi_os)
    return torch.where(eff, M_h * dtheta - dphi, zeros)


def ref_tri_winding_matrix_f64(
    triangles: torch.Tensor,
    queries: torch.Tensor,
    eps: EpsLike = 0.0,
) -> torch.Tensor:
    """Compute (M, N) triangle winding matrix (sharp or RegCompactConv) in float64.

    Parameters
    ----------
    triangles : (N, 3, 3) float64 tensor
    queries : (M, 3) float64 tensor
    eps : float, 0-D tensor, or (N,) tensor (world-space)
    """
    dtype = triangles.dtype
    device = triangles.device
    n_tris = triangles.shape[0]
    m_queries = queries.shape[0]
    if n_tris == 0 or m_queries == 0:
        return torch.zeros((m_queries, n_tris), dtype=dtype, device=device)

    v0 = triangles[:, 0, :].unsqueeze(0)  # (1, N, 3)
    v1 = triangles[:, 1, :].unsqueeze(0)
    v2 = triangles[:, 2, :].unsqueeze(0)
    q = queries.unsqueeze(1)  # (M, 1, 3)

    w_sharp = _sharp_solid_angle_vec_f64(v0, v1, v2, q)

    eps_b = _as_eps_tensor(eps, n_prims=n_tris, dtype=dtype, device=device).expand(
        m_queries, n_tris
    )
    if not bool((eps_b > 0.0).detach().any()):
        return w_sharp

    e01 = v1 - v0
    e02 = v2 - v0
    n_raw = torch.linalg.cross(e01, e02, dim=-1)  # (1, N, 3)
    two_area = torch.linalg.norm(n_raw, dim=-1)  # (1, N)
    valid_tri = two_area > 1e-30
    two_area_safe = torch.where(valid_tri, two_area, torch.ones_like(two_area))
    n_hat = n_raw / two_area_safe.unsqueeze(-1)  # (1, N, 3)

    h = ((v0 - q) * n_hat).sum(dim=-1)  # (M, N)
    use_reg = valid_tri.expand(m_queries, n_tris) & (eps_b > 0.0) & (h.abs() < eps_b)

    if not bool(use_reg.detach().any()):
        return torch.where(valid_tri.expand(m_queries, n_tris), w_sharp, torch.zeros_like(w_sharp))

    ones = torch.ones_like(h)
    zeros = torch.zeros_like(h)

    eps_s = torch.where(use_reg, eps_b, ones)
    inv_eps = 1.0 / eps_s
    ht = torch.where(use_reg, h * inv_eps, zeros)
    zh = ht * ht
    M_h = _eval_M_poly_vec(ht)

    c0 = (35.0 - 42.0 * zh + 15.0 * zh * zh) / 16.0
    c1 = (-21.0 + 15.0 * zh) / 16.0
    c2 = 5.0 / 16.0

    verts = (v0, v1, v2)
    total = torch.zeros_like(h)

    for k in range(3):
        va = verts[k]
        vb = verts[(k + 1) % 3]
        edge = vb - va  # (1, N, 3)
        L2 = (edge * edge).sum(dim=-1)  # (1, N)
        valid_e = L2 > 1e-60
        L = torch.sqrt(torch.where(valid_e, L2, torch.ones_like(L2)))  # (1, N)
        e_hat = edge / L.unsqueeze(-1)  # (1, N, 3)
        nu_hat = torch.linalg.cross(e_hat, n_hat, dim=-1)  # (1, N, 3)

        pa = va - q  # (M, N, 3)
        d = (pa * nu_hat).sum(dim=-1)  # (M, N)
        s0 = (pa * e_hat).sum(dim=-1)  # (M, N)
        s1 = s0 + L  # (M, N)

        edge_active = use_reg & valid_e.expand(m_queries, n_tris)
        D_k = eps_s * eps_s - h * h - d * d
        has_in = edge_active & (D_k > 0.0)
        s_max = torch.where(
            has_in,
            torch.sqrt(torch.where(has_in, D_k, ones)),
            zeros,
        )

        # Case 1: entire edge outside (D_k <= 0)
        I_all_out = _eval_outside_segment_forward_vec(
            s0, s1, h, d, M_h, edge_active & (~has_in)
        )

        # Case 2: edge intersects disk (D_k > 0)
        u1_l = torch.minimum(s1, -s_max)
        I_left = _eval_outside_segment_forward_vec(
            s0, u1_l, h, d, M_h, has_in & (s0 < -s_max)
        )

        u0_r = torch.maximum(s0, s_max)
        I_right = _eval_outside_segment_forward_vec(
            u0_r, s1, h, d, M_h, has_in & (s1 > s_max)
        )

        a_in = torch.maximum(s0, -s_max)
        b_in = torch.minimum(s1, s_max)
        in_seg = has_in & (a_in < b_in)
        at = torch.where(in_seg, a_in * inv_eps, zeros)
        bt = torch.where(in_seg, b_in * inv_eps, zeros)
        dt = torch.where(in_seg, d * inv_eps, zeros)
        dt2 = dt * dt
        p0 = c0 + c1 * dt2 + c2 * dt2 * dt2
        p2_poly = c1 + 2.0 * c2 * dt2
        diff1 = bt - at
        diff3 = (bt * bt * bt - at * at * at) / 3.0
        diff5 = (bt.pow(5) - at.pow(5)) / 5.0
        I_in = torch.where(
            in_seg,
            ht * dt * (p0 * diff1 + p2_poly * diff3 + c2 * diff5),
            zeros,
        )

        total = total + I_all_out + I_left + I_right + I_in

    w_reg = total * INV_FOUR_PI
    return torch.where(
        valid_tri.expand(m_queries, n_tris),
        torch.where(use_reg, w_reg, w_sharp),
        zeros,
    )


def triangle_areas_f64(triangles: torch.Tensor) -> torch.Tensor:
    """Triangle surface areas (N,) from (N, 3, 3) vertices, differentiable."""
    e01 = triangles[:, 1, :] - triangles[:, 0, :]
    e02 = triangles[:, 2, :] - triangles[:, 0, :]
    cross = torch.linalg.cross(e01, e02, dim=-1)
    n2 = (cross * cross).sum(dim=-1)
    pos = n2 > 0.0
    return 0.5 * torch.where(pos, torch.sqrt(torch.where(pos, n2, torch.ones_like(n2))), torch.zeros_like(n2))


def pn_areas_f64(normals: torch.Tensor) -> torch.Tensor:
    """Point-normal surfel areas (N,) = ||m_i|| from (N, 3) scaled normals."""
    n2 = (normals * normals).sum(dim=-1)
    pos = n2 > 0.0
    return torch.where(pos, torch.sqrt(torch.where(pos, n2, torch.ones_like(n2))), torch.zeros_like(n2))


# =============================================================================
# Synthetic Geometry Helpers
# =============================================================================


def make_synthetic_sphere(
    n_theta: int = 16, n_phi: int = 10, radius: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Closed triangulated UV sphere (vertices float32, indices int32)."""
    verts = [[0.0, 0.0, radius]]
    for ip in range(1, n_phi):
        phi = math.pi * ip / n_phi
        sp, cp = math.sin(phi), math.cos(phi)
        for it in range(n_theta):
            th = 2.0 * math.pi * it / n_theta
            verts.append([radius * sp * math.cos(th), radius * sp * math.sin(th), radius * cp])
    verts.append([0.0, 0.0, -radius])
    vertices = np.asarray(verts, dtype=np.float32)

    tris = []
    for it in range(n_theta):
        it_next = (it + 1) % n_theta
        tris.append([0, 1 + it, 1 + it_next])
    for ip in range(n_phi - 2):
        r0 = 1 + ip * n_theta
        r1 = 1 + (ip + 1) * n_theta
        for it in range(n_theta):
            it_next = (it + 1) % n_theta
            tris.append([r0 + it, r1 + it, r1 + it_next])
            tris.append([r0 + it, r1 + it_next, r0 + it_next])
    south = len(verts) - 1
    last_row = 1 + (n_phi - 2) * n_theta
    for it in range(n_theta):
        it_next = (it + 1) % n_theta
        tris.append([south, last_row + it_next, last_row + it])
    return vertices, np.asarray(tris, dtype=np.int32)


def mesh_to_point_surfels(
    vertices: np.ndarray, indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a triangle mesh to (centroids, unit_normals, areas) float32."""
    v0 = vertices[indices[:, 0]]
    v1 = vertices[indices[:, 1]]
    v2 = vertices[indices[:, 2]]
    points = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    mag = np.linalg.norm(cross, axis=-1, keepdims=True)
    areas = (mag / 2.0).flatten()
    normals = cross / np.where(mag == 0, 1e-8, mag)
    return (
        points.astype(np.float32),
        normals.astype(np.float32),
        areas.astype(np.float32),
    )
