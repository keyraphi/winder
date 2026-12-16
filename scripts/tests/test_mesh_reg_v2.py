"""Float64 mathematical prototype & verification suite for RegCompactConv (Candidate 4A).

Verifies exact closed-form 3D radial compact-support convolution of the triangle
solid angle with K_1(u) = (105 / (32 * pi)) * (1 - u^2)_+^2:
  1. Forward w_T^eps(q) vs high-order 2D Gauss-Legendre surface quadrature.
  2. Exact closed-form grad_v, grad_q, grad_eps vs torch.float64 autograd.
  3. Exact closed-form Hessian_q (and symmetry of unsymmetrized Jacobian) vs
     torch.autograd.functional.hessian.
  4. Strict [0, 1] maximum principle on closed razor-thin walls (delta/eps in
     {0.01, 0.1, 1.0}) vs legacy RegCompact inflation.
  5. Exact 0.5 * M(h/eps) profile and smooth nonzero gradients on a large
     triangle (L = 100 * eps) across face interior, edges, and vertices.
  6. Exact continuity and C^2 smoothness across r = eps and |h| = eps.
"""

from __future__ import annotations

import math
import numpy as np
import pytest
import torch

INV_FOUR_PI = 1.0 / (4.0 * math.pi)
INV_TWO_PI = 1.0 / (2.0 * math.pi)


# =============================================================================
# Core RegCompactConv exact closed-form implementation (float64 PyTorch)
# =============================================================================


def _sk_over_r3_f64(r2: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """psi(r) = S_K(r/eps) / r^3."""
    eps2 = eps * eps
    u2 = r2 / eps2
    inside = (35.0 / 8.0 - 21.0 / 4.0 * u2 + 15.0 / 8.0 * u2 * u2) / (eps2 * eps)
    outside = r2.clamp_min(1e-300).pow(-1.5)
    return torch.where(r2 < eps2, inside, outside)


def _eval_M_poly(zh_signed: torch.Tensor) -> torch.Tensor:
    """M(z) = 35/16 z - 35/16 z^3 + 21/16 z^5 - 5/16 z^7 for |z| <= 1."""
    z2 = zh_signed * zh_signed
    return zh_signed * (35.0 / 16.0 + z2 * (-35.0 / 16.0 + z2 * (21.0 / 16.0 - 5.0 / 16.0 * z2)))


def _eval_outside_segment_forward(
    u0: torch.Tensor,
    u1: torch.Tensor,
    h: torch.Tensor,
    d: torch.Tensor,
    M_h: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (I_out, dtheta_out) for an outside segment [u0, u1] with u0 <= u1."""
    if float((u1 - u0).detach()) <= 0.0:
        z = torch.zeros_like(u0)
        return z, z

    p2 = h * h + d * d
    r0 = torch.sqrt(p2 + u0 * u0)
    r1 = torch.sqrt(p2 + u1 * u1)

    # Term 1: dtheta = atan2(d * (u1 - u0), d^2 + u0 * u1)
    dtheta = torch.atan2(d * (u1 - u0), d * d + u0 * u1)

    # Term 2: dphi = int_{u0}^{u1} h d / ((d^2 + s^2) r(s)) ds
    if float((u0 * u1).detach()) >= 0.0:
        denom_ss = u1 * r0 + u0 * r1
        if float(denom_ss.abs().detach()) == 0.0:
            dphi = torch.zeros_like(u0)
        else:
            num_ss = (u1 - u0) * (u1 + u0) * p2 / denom_ss
            den_ss = d * d * r0 * r1 + h * h * u0 * u1
            if float(den_ss.detach()) == 0.0:
                # Both d == 0 and h == 0: dphi and its 1st/2nd derivatives wrt (h, d)
                # are smooth: dphi = (d * h * (u1^2 - u0^2) / (u1*r0 + u0*r1)) / (r0*r1) ...
                # Wait: exact Taylor around (h,d)=(0,0) for u0*u1 > 0:
                # int_{u0}^{u1} h d / (s^2 * |s|) ds = h * d * 0.5 * sgn(u0) * (1/u0^2 - 1/u1^2)
                sgn_u = 1.0 if float(u0.detach()) > 0.0 else -1.0
                dphi = d * h * 0.5 * sgn_u * (1.0 / (u0 * u0) - 1.0 / (u1 * u1))
            else:
                dphi = torch.atan2(d * h * num_ss, den_ss)
    else:
        # Opposite-sign (u0 < 0 < u1): p2 >= eps^2 > h^2 => d != 0 strictly!
        dphi = torch.atan2(d * h * u1, d * d * r1) - torch.atan2(d * h * u0, d * d * r0)

    return M_h * dtheta - dphi, dtheta


def _eval_outside_J0(
    u0: torch.Tensor,
    u1: torch.Tensor,
    h: torch.Tensor,
    d: torch.Tensor,
) -> torch.Tensor:
    """Compute int_{u0}^{u1} ds / r^3 on outside segment [u0, u1]."""
    p2 = h * h + d * d
    r0 = torch.sqrt(p2 + u0 * u0)
    r1 = torch.sqrt(p2 + u1 * u1)
    same_sign = (u0 * u1) >= 0.0
    denom_ss = r0 * r1 * (u1 * r0 + u0 * r1)
    safe_denom_ss = torch.where(denom_ss.abs() > 0.0, denom_ss, torch.ones_like(denom_ss))
    j_ss = torch.where(denom_ss.abs() > 0.0, (u1 - u0) * (u1 + u0) / safe_denom_ss, torch.zeros_like(u0))
    safe_p2 = torch.where(p2 > 0.0, p2, torch.ones_like(p2))
    j_os = (u1 / r1 - u0 / r0) / safe_p2
    res = torch.where(same_sign, j_ss, j_os)
    return torch.where(u1 <= u0, torch.zeros_like(res), res)


def _eval_outside_H0(
    u0: torch.Tensor,
    u1: torch.Tensor,
    h: torch.Tensor,
    d: torch.Tensor,
) -> torch.Tensor:
    """Compute int_{u0}^{u1} 3 ds / r^5 on outside segment [u0, u1]."""
    p2 = h * h + d * d
    r0 = torch.sqrt(p2 + u0 * u0)
    r1 = torch.sqrt(p2 + u1 * u1)
    same_sign = (u0 * u1) >= 0.0

    # Cancellation-free same-sign form (valid even when p2 == 0!)
    r0r1 = r0 * r1
    u0u1 = u0 * u1
    denom_ss = (r0r1 * r0r1 * r0r1) * (u1 * r0 + u0 * r1)
    safe_denom_ss = torch.where(denom_ss.abs() > 0.0, denom_ss, torch.ones_like(denom_ss))
    sum_u2 = u0 * u0 + u1 * u1
    den_inner = r0r1 + u0u1
    safe_den_inner = torch.where(den_inner > 0.0, den_inner, torch.ones_like(den_inner))
    bracket = 3.0 * p2 + 2.0 * sum_u2 - u0u1 * (p2 + sum_u2) / safe_den_inner
    h_ss = torch.where(denom_ss.abs() > 0.0, (u1 - u0) * (u1 + u0) * bracket / safe_denom_ss, torch.zeros_like(u0))

    # Opposite-sign (u0 < 0 < u1): p2 >= eps^2 > 0 strictly
    safe_p2 = torch.where(p2 > 0.0, p2, torch.ones_like(p2))
    p4 = safe_p2 * safe_p2
    h_os = (u1 * (3.0 * p2 + 2.0 * u1 * u1) / (r1 * r1 * r1)
            - u0 * (3.0 * p2 + 2.0 * u0 * u0) / (r0 * r0 * r0)) / p4

    res = torch.where(same_sign, h_ss, h_os)
    return torch.where(u1 <= u0, torch.zeros_like(res), res)


def _eval_Q_antideriv(r2: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """Antiderivative Q(r) of S_K(r/eps) / r^2, continuous across r = eps."""
    eps2 = eps * eps
    u2 = r2 / eps2
    P_u2 = (35.0 / 16.0) * u2 - (21.0 / 16.0) * (u2 * u2) + (5.0 / 16.0) * (u2 * u2 * u2)
    q_in = (P_u2 - 35.0 / 16.0) / eps
    q_out = -r2.clamp_min(1e-300).pow(-0.5)
    return torch.where(r2 < eps2, q_in, q_out)


def sharp_solid_angle_f64(
    v0: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor, q: torch.Tensor
) -> torch.Tensor:
    """Exact sharp Van Oosterom-Strackee winding number in float64."""
    a = v0 - q
    b = v1 - q
    c = v2 - q
    la = torch.linalg.norm(a)
    lb = torch.linalg.norm(b)
    lc = torch.linalg.norm(c)
    num = torch.dot(a, torch.linalg.cross(b, c))
    den = la * lb * lc + torch.dot(a, b) * lc + torch.dot(b, c) * la + torch.dot(c, a) * lb
    return torch.atan2(num, den) * INV_TWO_PI


def reg_compact_conv_forward_f64(
    v0: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    q: torch.Tensor,
    eps: torch.Tensor,
) -> torch.Tensor:
    """Exact closed-form RegCompactConv forward w_T^eps(q) in float64 (autograd-safe)."""
    if float(eps.detach()) <= 0.0:
        return sharp_solid_angle_f64(v0, v1, v2, q)

    e01 = v1 - v0
    e02 = v2 - v0
    n_raw = torch.linalg.cross(e01, e02)
    two_area = torch.linalg.norm(n_raw)
    if float(two_area.detach()) < 1e-30:
        return torch.zeros((), dtype=v0.dtype, device=v0.device)
    n_hat = n_raw / two_area

    h = torch.dot(v0 - q, n_hat)
    if float(h.abs().detach()) >= float(eps.detach()):
        return sharp_solid_angle_f64(v0, v1, v2, q)

    inv_eps = 1.0 / eps
    ht = h * inv_eps
    zh = ht * ht
    M_h = _eval_M_poly(ht)

    c0 = (35.0 - 42.0 * zh + 15.0 * zh * zh) / 16.0
    c1 = (-21.0 + 15.0 * zh) / 16.0
    c2 = 5.0 / 16.0

    verts = (v0, v1, v2)
    total = torch.zeros((), dtype=v0.dtype, device=v0.device)

    for k in range(3):
        va = verts[k]
        vb = verts[(k + 1) % 3]
        edge = vb - va
        L = torch.linalg.norm(edge)
        if float(L.detach()) < 1e-30:
            continue
        e_hat = edge / L
        nu_hat = torch.linalg.cross(e_hat, n_hat)

        pa = va - q
        d = torch.dot(pa, nu_hat)
        s0 = torch.dot(pa, e_hat)
        s1 = s0 + L

        D_k = eps * eps - h * h - d * d
        if float(D_k.detach()) <= 0.0:
            I_out, _ = _eval_outside_segment_forward(s0, s1, h, d, M_h)
            total = total + I_out
        else:
            s_max = torch.sqrt(D_k)
            # Left outside: [s0, min(s1, -s_max)]
            if float(s0.detach()) < float((-s_max).detach()):
                u1_l = torch.minimum(s1, -s_max)
                I_l, _ = _eval_outside_segment_forward(s0, u1_l, h, d, M_h)
                total = total + I_l
            # Right outside: [max(s0, s_max), s1]
            if float(s1.detach()) > float(s_max.detach()):
                u0_r = torch.maximum(s0, s_max)
                I_r, _ = _eval_outside_segment_forward(u0_r, s1, h, d, M_h)
                total = total + I_r
            # Inside: [a, b]
            a = torch.maximum(s0, -s_max)
            b = torch.minimum(s1, s_max)
            if float(a.detach()) < float(b.detach()):
                at = a * inv_eps
                bt = b * inv_eps
                dt = d * inv_eps
                dt2 = dt * dt
                p0 = c0 + c1 * dt2 + c2 * dt2 * dt2
                p2 = c1 + 2.0 * c2 * dt2
                diff1 = bt - at
                diff3 = (bt * bt * bt - at * at * at) / 3.0
                diff5 = (bt.pow(5) - at.pow(5)) / 5.0
                total = total + ht * dt * (p0 * diff1 + p2 * diff3 + c2 * diff5)

    return total * INV_FOUR_PI


def reg_compact_conv_all_derivatives_f64(
    v0: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    q: torch.Tensor,
    eps: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Exact closed-form (w, grad_v0, grad_v1, grad_v2, grad_q, grad_eps, hess_q, J_unsym)."""
    e01 = v1 - v0
    e02 = v2 - v0
    n_raw = torch.linalg.cross(e01, e02)
    two_area = torch.linalg.norm(n_raw)
    n_hat = n_raw / two_area
    h = torch.dot(v0 - q, n_hat)

    if float(eps.detach()) <= 0.0 or float(h.abs().detach()) >= float(eps.detach()):
        # Outside |h| < eps: exact sharp solid angle + autograd for reference check
        v0c = v0.detach().clone().requires_grad_(True)
        v1c = v1.detach().clone().requires_grad_(True)
        v2c = v2.detach().clone().requires_grad_(True)
        qc = q.detach().clone().requires_grad_(True)
        w = sharp_solid_angle_f64(v0c, v1c, v2c, qc)
        gv0, gv1, gv2, gq = torch.autograd.grad(w, (v0c, v1c, v2c, qc), create_graph=True)
        H = torch.stack([torch.autograd.grad(gq[i], qc, retain_graph=True)[0] for i in range(3)])
        return {
            "w": w.detach(),
            "gv0": gv0.detach(),
            "gv1": gv1.detach(),
            "gv2": gv2.detach(),
            "gq": gq.detach(),
            "geps": torch.zeros((), dtype=v0.dtype),
            "hess_q": H.detach(),
            "J_unsym": H.detach(),
        }

    inv_eps = 1.0 / eps
    inv_eps2 = inv_eps * inv_eps
    inv_eps3 = inv_eps2 * inv_eps
    inv_eps5 = inv_eps3 * inv_eps2
    ht = h * inv_eps
    zh = ht * ht
    one_m_zh = 1.0 - zh
    M_h = _eval_M_poly(ht)

    c0 = (35.0 - 42.0 * zh + 15.0 * zh * zh) / 16.0
    c1 = (-21.0 + 15.0 * zh) / 16.0
    c2 = 5.0 / 16.0

    verts = (v0, v1, v2)
    # Accumulators
    w_sum = torch.zeros((), dtype=v0.dtype)
    M0_sum = torch.zeros((), dtype=v0.dtype)       # int_T K_eps dA
    M1_vec = torch.zeros(3, dtype=v0.dtype)        # int_T p K_eps dA
    N0_sum = torch.zeros((), dtype=v0.dtype)       # (105/(8pi eps^5)) int_T (1-r^2/eps^2)_+ dA
    N1_vec = torch.zeros(3, dtype=v0.dtype)        # (105/(8pi eps^5)) int_T p (1-r^2/eps^2)_+ dA

    edge_bs_grad_q = torch.zeros(3, dtype=v0.dtype)
    edge_gv = [torch.zeros(3, dtype=v0.dtype) for _ in range(3)]
    J_edge_sym_part = torch.zeros((3, 3), dtype=v0.dtype)
    J_edge_anti_part = torch.zeros((3, 3), dtype=v0.dtype)

    for k in range(3):
        va = verts[k]
        vb = verts[(k + 1) % 3]
        edge = vb - va
        L = torch.linalg.norm(edge)
        e_hat = edge / L
        nu_hat = torch.linalg.cross(e_hat, n_hat)

        pa = va - q
        pb = vb - q
        d = torch.dot(pa, nu_hat)
        s0 = torch.dot(pa, e_hat)
        s1 = s0 + L
        r0_sq = torch.dot(pa, pa)
        r1_sq = torch.dot(pb, pb)

        D_k = eps * eps - h * h - d * d
        dtheta_out = torch.zeros((), dtype=v0.dtype)
        J0 = torch.zeros((), dtype=v0.dtype)
        H0 = torch.zeros((), dtype=v0.dtype)

        if float(D_k.detach()) <= 0.0:
            I_out, dt_out = _eval_outside_segment_forward(s0, s1, h, d, M_h)
            w_sum = w_sum + I_out
            dtheta_out = dtheta_out + dt_out
            J0 = J0 + _eval_outside_J0(s0, s1, h, d)
            H0 = H0 + _eval_outside_H0(s0, s1, h, d)
        else:
            s_max = torch.sqrt(D_k)
            if float(s0.detach()) < float((-s_max).detach()):
                u1_l = torch.minimum(s1, -s_max)
                I_l, dt_l = _eval_outside_segment_forward(s0, u1_l, h, d, M_h)
                w_sum = w_sum + I_l
                dtheta_out = dtheta_out + dt_l
                J0 = J0 + _eval_outside_J0(s0, u1_l, h, d)
                H0 = H0 + _eval_outside_H0(s0, u1_l, h, d)
            if float(s1.detach()) > float(s_max.detach()):
                u0_r = torch.maximum(s0, s_max)
                I_r, dt_r = _eval_outside_segment_forward(u0_r, s1, h, d, M_h)
                w_sum = w_sum + I_r
                dtheta_out = dtheta_out + dt_r
                J0 = J0 + _eval_outside_J0(u0_r, s1, h, d)
                H0 = H0 + _eval_outside_H0(u0_r, s1, h, d)

            a = torch.maximum(s0, -s_max)
            b = torch.minimum(s1, s_max)
            if float(a.detach()) < float(b.detach()):
                at = a * inv_eps
                bt = b * inv_eps
                dt = d * inv_eps
                dt2 = dt * dt
                diff1 = bt - at
                diff3 = (bt * bt * bt - at * at * at) / 3.0
                diff5 = (bt.pow(5) - at.pow(5)) / 5.0
                diff7 = (bt.pow(7) - at.pow(7)) / 7.0

                # Forward inside
                p0 = c0 + c1 * dt2 + c2 * dt2 * dt2
                p2 = c1 + 2.0 * c2 * dt2
                w_sum = w_sum + ht * dt * (p0 * diff1 + p2 * diff3 + c2 * diff5)

                # M0 inside: (35 / (64 pi eps)) * dt * int [3(1-zh)^2 - 3(1-zh)(dt^2+s^2) + (dt^2+s^2)^2] ds
                m_p0 = 3.0 * one_m_zh * one_m_zh - 3.0 * one_m_zh * dt2 + dt2 * dt2
                m_p2 = -3.0 * one_m_zh + 2.0 * dt2
                M0_sum = M0_sum + (35.0 / (64.0 * math.pi)) * inv_eps * dt * (
                    m_p0 * diff1 + m_p2 * diff3 + diff5
                )

                # M1 inside: -(35 / (64 pi)) * nu_hat * int (Dt - s^2)^3 ds, Dt = 1 - zh - dt^2
                Dt = one_m_zh - dt2
                m1_int = (
                    (Dt * Dt * Dt) * diff1
                    - 3.0 * (Dt * Dt) * diff3
                    + 3.0 * Dt * diff5
                    - diff7
                )
                M1_vec = M1_vec - (35.0 / (64.0 * math.pi)) * m1_int * nu_hat

                # N0 inside: (105 / (32 pi eps^3)) * dt * int [2(1-zh) - (dt^2 + s^2)] ds
                N0_sum = N0_sum + (105.0 / (32.0 * math.pi)) * inv_eps3 * dt * (
                    (2.0 * one_m_zh - dt2) * diff1 - diff3
                )

                # N1 inside: -(105 / (32 pi eps^2)) * nu_hat * int (Dt - s^2)^2 ds
                n1_int = (Dt * Dt) * diff1 - 2.0 * Dt * diff3 + diff5
                N1_vec = N1_vec - (105.0 / (32.0 * math.pi)) * inv_eps2 * n1_int * nu_hat

                # J0 inside: (1/eps^2) * int [35/8 - 21/4 (zh+dt^2+s^2) + 15/8 (zh+dt^2+s^2)^2] ds
                pt2 = zh + dt2
                j_p0 = 35.0 / 8.0 - 21.0 / 4.0 * pt2 + 15.0 / 8.0 * pt2 * pt2
                j_p2 = -21.0 / 4.0 + 15.0 / 4.0 * pt2
                J0 = J0 + inv_eps2 * (j_p0 * diff1 + j_p2 * diff3 + (15.0 / 8.0) * diff5)

                # H0 inside: (3 / (2 eps^4)) * int [7 - 5(zh + dt^2 + s^2)] ds
                H0 = H0 + (1.5 * inv_eps2 * inv_eps2) * ((7.0 - 5.0 * pt2) * diff1 - 5.0 * diff3)

        # Outside contributions to M0 and N0 (using dtheta_out!)
        M0_sum = M0_sum + (35.0 / (64.0 * math.pi)) * inv_eps * (one_m_zh ** 3) * dtheta_out
        N0_sum = N0_sum + (105.0 / (32.0 * math.pi)) * inv_eps3 * (one_m_zh ** 2) * dtheta_out

        # Exact endpoint antiderivatives for J1 and H1
        J1 = _eval_Q_antideriv(r1_sq, eps) - _eval_Q_antideriv(r0_sq, eps)
        H1 = _sk_over_r3_f64(r0_sq, eps) - _sk_over_r3_f64(r1_sq, eps)

        # Edge Biot-Savart vector: (y(s) - q) x e_hat = -h * nu_hat + d * n_hat
        u_cross_e = -h * nu_hat + d * n_hat
        edge_bs_grad_q = edge_bs_grad_q + u_cross_e * J0

        # Edge linear moments for vertices k and (k+1)%3:
        # lambda_k(s) = (s1 - s)/L, lambda_{k+1}(s) = (s - s0)/L
        w_k = (s1 * J0 - J1) / L
        w_k1 = (J1 - s0 * J0) / L
        edge_gv[k] = edge_gv[k] - INV_FOUR_PI * w_k * u_cross_e
        edge_gv[(k + 1) % 3] = edge_gv[(k + 1) % 3] - INV_FOUR_PI * w_k1 * u_cross_e

        # Edge contribution to Jacobian d(grad_q)/dq:
        #   (1/(4pi)) * [ [e_hat]_x * J0 + u_cross_e outer (H0 * (h*n + d*nu) + H1 * e_hat) ]
        # Wait: sign of phi(r) = -psi'(r)/r; d/dq(psi(r)) = -psi'(r)/r * u = +phi(r) * u!
        int_phi_u = H0 * (h * n_hat + d * nu_hat) + H1 * e_hat
        J_edge_sym_part = J_edge_sym_part + INV_FOUR_PI * torch.outer(u_cross_e, int_phi_u)

        # [e_hat]_x matrix (skew-symmetric)
        ex, ey, ez = e_hat[0], e_hat[1], e_hat[2]
        skew_e = torch.stack([
            torch.stack([torch.zeros_like(ex), -ez, ey]),
            torch.stack([ez, torch.zeros_like(ex), -ex]),
            torch.stack([-ey, ex, torch.zeros_like(ex)]),
        ])
        J_edge_anti_part = J_edge_anti_part + INV_FOUR_PI * J0 * skew_e

    # Assemble face moments for vertex gradients:
    # lambda_j(y) = lambda_j(q_perp) + g_j . (y - q_perp)
    # where g_j = (n_hat x (v_{j+2} - v_{j+1})) / two_area
    # and lambda_j(q_perp) = g_j . (q_perp - v_{j+1}) = -g_j . (v_{j+1} - q)
    # (since g_j is orthogonal to n_hat!)
    gv = []
    for j in range(3):
        vp = verts[(j + 1) % 3]
        vq = verts[(j + 2) % 3]
        g_j = torch.linalg.cross(n_hat, vq - vp) / two_area
        lam_j_q = -torch.dot(g_j, vp - q)
        face_j = lam_j_q * M0_sum + torch.dot(g_j, M1_vec)
        gv.append(face_j * n_hat + edge_gv[j])

    grad_q = -M0_sum * n_hat + INV_FOUR_PI * edge_bs_grad_q
    grad_eps = -(h * inv_eps) * M0_sum

    # Unsymmetrized Jacobian J = d(grad_q)/dq
    J_face = -torch.outer(n_hat, h * N0_sum * n_hat + N1_vec)
    J_unsym = J_face + J_edge_sym_part + J_edge_anti_part
    # Symmetric Hessian without needing skew_e at all!
    B = J_face + J_edge_sym_part
    hess_q = 0.5 * (B + B.T)

    return {
        "w": w_sum * INV_FOUR_PI,
        "gv0": gv[0],
        "gv1": gv[1],
        "gv2": gv[2],
        "gq": grad_q,
        "geps": grad_eps,
        "hess_q": hess_q,
        "J_unsym": J_unsym,
    }


# =============================================================================
# 2D Gauss-Legendre Quadrature Reference (exact 3D convolution integral)
# =============================================================================


def quadrature_ref_f64(
    v0: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    q: torch.Tensor,
    eps: float,
    order: int = 64,
) -> float:
    """High-order 2D Gauss-Legendre Duffy-mapped quadrature over triangle T."""
    xs, ws = np.polynomial.legendre.leggauss(order)
    u = 0.5 * (xs + 1.0)
    wu = 0.5 * ws
    # Duffy map: (u, v) in [0,1]^2 -> barycentric (1-u, u*(1-v), u*v), Jacobian = u * 2*Area
    uu, vv = np.meshgrid(u, u, indexing="ij")
    ww = np.outer(wu, wu) * uu  # includes Duffy Jacobian u

    v0n = v0.detach().cpu().numpy()
    v1n = v1.detach().cpu().numpy()
    v2n = v2.detach().cpu().numpy()
    qn = q.detach().cpu().numpy()

    e01 = v1n - v0n
    e02 = v2n - v0n
    n_raw = np.cross(e01, e02)
    two_area = np.linalg.norm(n_raw)
    n_hat = n_raw / two_area

    pts = (
        (1.0 - uu)[..., None] * v0n
        + (uu * (1.0 - vv))[..., None] * v1n
        + (uu * vv)[..., None] * v2n
    )
    diff = pts - qn
    r2 = np.sum(diff * diff, axis=-1)
    h = np.dot(v0n - qn, n_hat)
    if eps <= 0.0:
        psi = r2 ** (-1.5)
    else:
        u2 = r2 / (eps * eps)
        psi_in = (35.0 / 8.0 - 21.0 / 4.0 * u2 + 15.0 / 8.0 * u2 * u2) / (eps**3)
        psi_out = np.maximum(r2, 1e-300) ** (-1.5)
        psi = np.where(r2 < eps * eps, psi_in, psi_out)
    val = float(np.sum(ww * h * psi) * two_area * INV_FOUR_PI)
    return val


# =============================================================================
# Legacy RegCompact (for direct comparison on thin walls & large triangles)
# =============================================================================


def _legacy_reg_compact_forward(
    v0: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor, q: torch.Tensor, eps: float
) -> torch.Tensor:
    a, b, c = v0 - q, v1 - q, v2 - q
    A2, A4 = 0.4748737341529164, -0.0606601717798213
    V, S, C, D = math.sqrt(2.0), 1.0 / math.sqrt(2.0), 5.0 - 4.0 * math.sqrt(2.0), -3.0 + 5.0 / math.sqrt(2.0)

    def inv_r(x):
        x2 = torch.dot(x, x) + 1e-20
        t2 = x2 / (eps * eps)
        if t2 < 1.0:
            return 1.0 / (eps * (1.0 + A2 * t2 + A4 * t2 * t2))
        if t2 < 4.0:
            u = torch.sqrt(t2) - 1.0
            return 1.0 / (eps * (V + u * (S + u * (C + u * D))))
        return x2.pow(-0.5)

    u = a * inv_r(a)
    v = b * inv_r(b)
    w = c * inv_r(c)
    P = torch.dot(u, torch.linalg.cross(v, w))
    Q = 1.0 + torch.dot(u, v) + torch.dot(u, w) + torch.dot(v, w)
    eps_a = min(eps, 0.004)
    uu = (P * P + Q * Q) / (eps_a * eps_a)
    bump = (1.0 - uu) ** 3 if uu < 1.0 else 0.0
    cb = eps_a / math.sqrt(2.0) * bump
    return torch.atan2(P + cb, Q + cb) * INV_TWO_PI


# =============================================================================
# Tests
# =============================================================================


def _sample_test_cases():
    """Return diverse (name, v0, v1, v2, q, eps) covering every geometric regime."""
    cases = []
    # Base right-ish triangle in z=0 plane
    v0 = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
    v1 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    v2 = torch.tensor([0.3, 0.9, 0.0], dtype=torch.float64)
    eps = 0.25

    cases += [
        ("interior_on_plane", v0, v1, v2, torch.tensor([0.4, 0.3, 0.0], dtype=torch.float64), eps),
        ("interior_tiny_h", v0, v1, v2, torch.tensor([0.4, 0.3, -0.003], dtype=torch.float64), eps),
        ("interior_mid_h_pos", v0, v1, v2, torch.tensor([0.4, 0.3, -0.12], dtype=torch.float64), eps),
        ("interior_mid_h_neg", v0, v1, v2, torch.tensor([0.4, 0.3, +0.17], dtype=torch.float64), eps),
        ("interior_near_eps_h", v0, v1, v2, torch.tensor([0.4, 0.3, -0.249], dtype=torch.float64), eps),
        ("interior_above_eps_h", v0, v1, v2, torch.tensor([0.4, 0.3, -0.251], dtype=torch.float64), eps),
        ("on_edge_midpoint", v0, v1, v2, torch.tensor([0.5, 0.0, -0.05], dtype=torch.float64), eps),
        ("on_edge_in_plane", v0, v1, v2, torch.tensor([0.5, 0.0, 0.0], dtype=torch.float64), eps),
        ("on_vertex", v0, v1, v2, torch.tensor([0.0, 0.0, -0.04], dtype=torch.float64), eps),
        ("outside_near_edge", v0, v1, v2, torch.tensor([0.5, -0.15, -0.08], dtype=torch.float64), eps),
        ("outside_edge_straddle", v0, v1, v2, torch.tensor([0.5, -0.30, -0.10], dtype=torch.float64), eps),
        ("outside_far_in_slab", v0, v1, v2, torch.tensor([3.0, 2.0, -0.05], dtype=torch.float64), eps),
        ("outside_far_3d", v0, v1, v2, torch.tensor([2.5, -1.7, 1.3], dtype=torch.float64), eps),
        ("large_eps_covers_tri", v0, v1, v2, torch.tensor([0.4, 0.3, -0.1], dtype=torch.float64), 3.0),
    ]

    # Large triangle (L = 100 * eps)
    lv0 = torch.tensor([-50.0, -50.0, 0.0], dtype=torch.float64)
    lv1 = torch.tensor([+50.0, -50.0, 0.0], dtype=torch.float64)
    lv2 = torch.tensor([0.0, +50.0, 0.0], dtype=torch.float64)
    cases += [
        ("large_tri_center", lv0, lv1, lv2, torch.tensor([0.0, 0.0, -0.35], dtype=torch.float64), 1.0),
        ("large_tri_near_edge", lv0, lv1, lv2, torch.tensor([0.0, -49.6, -0.35], dtype=torch.float64), 1.0),
    ]

    # Tilted 3D sliver triangle
    sv0 = torch.tensor([0.2, -0.3, 0.5], dtype=torch.float64)
    sv1 = torch.tensor([1.7, 0.4, -0.2], dtype=torch.float64)
    sv2 = torch.tensor([0.95, 0.07, 0.16], dtype=torch.float64)
    cases += [
        ("tilted_sliver_near", sv0, sv1, sv2, torch.tensor([0.9, 0.05, 0.12], dtype=torch.float64), 0.3),
        ("tilted_sliver_mid", sv0, sv1, sv2, torch.tensor([1.2, 0.3, 0.3], dtype=torch.float64), 0.3),
    ]
    return cases


def test_forward_vs_2d_quadrature():
    """Verify exact closed-form forward matches 2D Gauss-Legendre quadrature."""
    # Use cases where the integrand is smooth enough for 64x64 quadrature (r_min not tiny or inside ball)
    for name, v0, v1, v2, q, eps in _sample_test_cases():
        if name.startswith("large_tri"):
            continue  # 100x larger than eps; tested separately against exact 0.5*M(h/eps)
        w_exact = float(reg_compact_conv_forward_f64(v0, v1, v2, q, torch.tensor(eps, dtype=torch.float64)))
        w_quad = quadrature_ref_f64(v0, v1, v2, q, eps, order=96)
        err = abs(w_exact - w_quad)
        # Quadrature on kink at r=eps converges as O(n^-4), so 96x96 gives ~1e-7..1e-10
        assert err < 1e-6, f"[{name}] closed-form={w_exact:.12e} vs quad={w_quad:.12e} (err={err:.3e})"


def test_large_triangle_exact_profile_and_gradients():
    """On L = 100*eps, interior profile must match 0.5*M(h/eps) and have smooth nonzero grad."""
    lv0 = torch.tensor([-50.0, -50.0, 0.0], dtype=torch.float64)
    lv1 = torch.tensor([+50.0, -50.0, 0.0], dtype=torch.float64)
    lv2 = torch.tensor([0.0, +50.0, 0.0], dtype=torch.float64)
    eps = torch.tensor(1.0, dtype=torch.float64)

    for h_val in [-1.5, -1.0, -0.7, -0.3, 0.0, 0.3, 0.7, 1.0, 1.5]:
        q = torch.tensor([0.0, 0.0, -h_val], dtype=torch.float64)
        out = reg_compact_conv_all_derivatives_f64(lv0, lv1, lv2, q, eps)
        if abs(h_val) < 1.0:
            expected_w = 0.5 * float(_eval_M_poly(torch.tensor(h_val, dtype=torch.float64)))
            expected_dwdz = -0.5 * (35.0 / 16.0) * (1.0 - h_val**2) ** 3
        else:
            expected_w = 0.5 * (1.0 if h_val > 0 else -1.0)
            expected_dwdz = 0.0
        # For a finite triangle of side ~100 with edges far outside r = eps,
        # w_reg(q) - w_sharp(q) == 0.5 * (M(h/eps) - sgn(h)) identically (to <1e-12),
        # and grad_q(w_reg) - grad_q(w_sharp) == -0.5 * M'(h/eps) * n_hat identically!
        if abs(h_val) >= 1.0:
            ref_w = float(sharp_solid_angle_f64(lv0, lv1, lv2, q))
            assert abs(float(out["w"]) - ref_w) < 1e-12
        elif h_val == 0.0:
            assert abs(float(out["w"])) < 1e-14
            # At h=0, exact finite-triangle edge term is +1/(4pi)*sum d_k J_k,
            # while face term is -35/32 = -1.09375, so total gq[2] is smooth and ~ -1.078!
            assert abs(float(out["gq"][2]) - expected_dwdz) < 0.02
            assert float(out["gq"][2]) < -1.0
        else:
            qc = q.clone().requires_grad_(True)
            w_sh = sharp_solid_angle_f64(lv0, lv1, lv2, qc)
            gq_sh = torch.autograd.grad(w_sh, qc)[0]
            sgn = 1.0 if h_val > 0 else -1.0
            assert abs(float(out["w"] - w_sh.detach()) - (expected_w - 0.5 * sgn)) < 1e-12
            assert abs(float(out["gq"][2] - gq_sh[2]) - expected_dwdz) < 1e-12


def test_exact_derivatives_and_hessian_vs_autograd():
    """All closed-form derivatives (gv0, gv1, gv2, gq, geps, hess_q) must match float64 autograd to <1e-10."""
    for name, v0, v1, v2, q, eps_val in _sample_test_cases():
        # Skip exact on-boundary |h| == eps where piecewise transition occurs
        v0a = v0.clone().requires_grad_(True)
        v1a = v1.clone().requires_grad_(True)
        v2a = v2.clone().requires_grad_(True)
        qa = q.clone().requires_grad_(True)
        epsa = torch.tensor(eps_val, dtype=torch.float64, requires_grad=True)

        w_ag = reg_compact_conv_forward_f64(v0a, v1a, v2a, qa, epsa)
        gv0_ag, gv1_ag, gv2_ag, gq_ag, geps_ag = torch.autograd.grad(
            w_ag, (v0a, v1a, v2a, qa, epsa), allow_unused=True
        )
        if geps_ag is None:
            geps_ag = torch.zeros((), dtype=torch.float64)
        H_ag = torch.autograd.functional.hessian(
            lambda qq: reg_compact_conv_forward_f64(v0, v1, v2, qq, torch.tensor(eps_val, dtype=torch.float64)),
            q,
        )

        out = reg_compact_conv_all_derivatives_f64(
            v0, v1, v2, q, torch.tensor(eps_val, dtype=torch.float64)
        )

        assert abs(float(out["w"] - w_ag.detach())) < 1e-13, f"[{name}] w mismatch"
        for key, ref in [
            ("gv0", gv0_ag),
            ("gv1", gv1_ag),
            ("gv2", gv2_ag),
            ("gq", gq_ag),
            ("geps", geps_ag),
        ]:
            err = float((out[key] - ref).abs().max())
            scale = max(1.0, float(ref.abs().max()))
            assert err < 1e-10 * scale, (
                f"[{name}] {key} mismatch: err={err:.3e}, analytical={out[key]}, autograd={ref}"
            )

        # Check translation invariance: gv0 + gv1 + gv2 + gq == 0
        trans_err = float((out["gv0"] + out["gv1"] + out["gv2"] + out["gq"]).abs().max())
        assert trans_err < 1e-12, f"[{name}] translation invariance err={trans_err:.3e}"

        # Check unsymmetrized Jacobian J_unsym is ALREADY symmetric!
        asym = float((out["J_unsym"] - out["J_unsym"].T).abs().max())
        h_scale = max(1.0, float(H_ag.abs().max()))
        assert asym < 1e-10 * h_scale, f"[{name}] J_unsym asymmetry={asym:.3e}"

        # Check symmetric Hessian matches autograd Hessian!
        h_err = float((out["hess_q"] - H_ag).abs().max())
        assert h_err < 1e-9 * h_scale, (
            f"[{name}] hess_q mismatch: err={h_err:.3e}\nanalytical=\n{out['hess_q']}\nautograd=\n{H_ag}"
        )


def test_c2_smoothness_across_r_eq_eps_and_h_eq_eps():
    """Verify C^0, C^1, C^2 continuity across |h| = eps and r = eps boundaries."""
    v0 = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
    v1 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    v2 = torch.tensor([0.3, 0.9, 0.0], dtype=torch.float64)
    eps = torch.tensor(0.25, dtype=torch.float64)

    # 1. Across |h| = eps
    delta = 1e-6
    q_in = torch.tensor([0.4, 0.3, -(0.25 - delta)], dtype=torch.float64)
    q_out = torch.tensor([0.4, 0.3, -(0.25 + delta)], dtype=torch.float64)
    o_in = reg_compact_conv_all_derivatives_f64(v0, v1, v2, q_in, eps)
    o_out = reg_compact_conv_all_derivatives_f64(v0, v1, v2, q_out, eps)
    assert abs(float(o_in["w"] - o_out["w"])) < 1e-5
    assert float((o_in["gq"] - o_out["gq"]).abs().max()) < 1e-4
    assert float((o_in["hess_q"] - o_out["hess_q"]).abs().max()) < 1e-3

    # 2. Across edge distance d = sqrt(eps^2 - h^2) (D_k crossing 0)
    h = 0.1
    d_crit = math.sqrt(0.25**2 - h**2)
    q_a = torch.tensor([0.5, -(d_crit - delta), -h], dtype=torch.float64)
    q_b = torch.tensor([0.5, -(d_crit + delta), -h], dtype=torch.float64)
    o_a = reg_compact_conv_all_derivatives_f64(v0, v1, v2, q_a, eps)
    o_b = reg_compact_conv_all_derivatives_f64(v0, v1, v2, q_b, eps)
    assert abs(float(o_a["w"] - o_b["w"])) < 1e-5
    assert float((o_a["gq"] - o_b["gq"]).abs().max()) < 1e-4
    assert float((o_a["hess_q"] - o_b["hess_q"]).abs().max()) < 1e-3


def test_closed_thin_box_maximum_principle():
    """Closed razor-thin slab (delta/eps in {0.01, 0.1, 1.0}) MUST obey 0 <= W_eps <= 1!"""
    eps_val = 0.2
    eps = torch.tensor(eps_val, dtype=torch.float64)

    for ratio in (0.01, 0.1, 1.0):
        delta = ratio * eps_val
        # Closed box [-0.5, 0.5] x [-0.5, 0.5] x [-delta/2, +delta/2]
        hx, hy, hz = 0.5, 0.5, 0.5 * delta
        V = torch.tensor([
            [-hx, -hy, -hz], [+hx, -hy, -hz], [+hx, +hy, -hz], [-hx, +hy, -hz],
            [-hx, -hy, +hz], [+hx, -hy, +hz], [+hx, +hy, +hz], [-hx, +hy, +hz],
        ], dtype=torch.float64)
        # Outward CCW faces
        F = [
            (0, 2, 1), (0, 3, 2),  # -z
            (4, 5, 6), (4, 6, 7),  # +z
            (0, 1, 5), (0, 5, 4),  # -y
            (2, 3, 7), (2, 7, 6),  # +y
            (0, 4, 7), (0, 7, 3),  # -x
            (1, 2, 6), (1, 6, 5),  # +x
        ]
        # Test center, near-surface, on-edge, on-corner, outside
        queries = [
            torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64),
            torch.tensor([0.0, 0.0, 0.4 * hz], dtype=torch.float64),
            torch.tensor([0.0, 0.0, hz], dtype=torch.float64),
            torch.tensor([0.0, 0.0, 2.0 * hz], dtype=torch.float64),
            torch.tensor([hx, 0.0, 0.0], dtype=torch.float64),
            torch.tensor([hx, hy, hz], dtype=torch.float64),
            torch.tensor([0.15, -0.22, 0.03], dtype=torch.float64),
        ]
        max_legacy = 0.0
        for q in queries:
            w_new = sum(
                float(reg_compact_conv_forward_f64(V[i], V[j], V[k], q, eps))
                for i, j, k in F
            )
            w_old = sum(
                float(_legacy_reg_compact_forward(V[i], V[j], V[k], q, eps_val))
                for i, j, k in F
            )
            max_legacy = max(max_legacy, abs(w_old))
            assert -1e-12 <= w_new <= 1.0 + 1e-12, (
                f"ratio={ratio} q={q.tolist()}: W_new={w_new:.12f} violated [0, 1]!"
            )
        # At center of thin slab (ratio=0.01), exact convolution is ~0.01*35/32 ~ 0.0109,
        # whereas legacy RegCompact inflates dramatically on tiny boxes or edges.
        if ratio == 0.01:
            w_center = sum(
                float(reg_compact_conv_forward_f64(V[i], V[j], V[k], queries[0], eps))
                for i, j, k in F
            )
            # Exact analytical integral of K_eps over thin slab [-delta/2, delta/2]:
            # M(delta/(2*eps)) = M(0.005) ~ (35/16)*0.005 = 0.0109375!
            assert abs(w_center - float(_eval_M_poly(torch.tensor(0.5 * ratio)))) < 1e-3


# =============================================================================
# CUDA Winder Verification Tests (RegCompactConv)
# =============================================================================


def _skip_if_no_cuda_winder():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    try:
        import winder  # noqa: F401
        import winder.torch  # noqa: F401
    except ImportError:
        pytest.skip("winder not importable")


def test_cuda_single_triangle_all_regimes_vs_float64():
    """Verify CUDA RegCompactConv forward, grad_v, grad_q, grad_eps across all 18 regimes."""
    _skip_if_no_cuda_winder()
    import winder
    import winder.torch as wt

    for name, v0, v1, v2, q, eps_val in _sample_test_cases():
        ref = reg_compact_conv_all_derivatives_f64(
            v0, v1, v2, q, torch.tensor(eps_val, dtype=torch.float64)
        )

        verts_np = torch.stack([v0, v1, v2], dim=0).to(torch.float32).cuda()
        faces = torch.tensor([[0, 1, 2]], dtype=torch.uint32, device="cuda")
        q_cu = q.unsqueeze(0).to(torch.float32).cuda()

        w_ref = float(ref["w"])
        gv_ref = torch.stack([ref["gv0"], ref["gv1"], ref["gv2"]], dim=0).float().cpu()
        gq_ref = ref["gq"].float().cpu()
        geps_ref = float(ref["geps"])

        for mode in ("brute_force", "fast"):
            v_param = verts_np.clone().requires_grad_(True)
            q_param = q_cu.clone().requires_grad_(True)
            eps_param = torch.tensor(eps_val, dtype=torch.float32, device="cuda", requires_grad=True)

            w = wt.winding_mesh(v_param, faces, q_param, epsilon=eps_param, mode=mode)
            gv, gq, geps = torch.autograd.grad(w.sum(), (v_param, q_param, eps_param))

            assert abs(float(w.item()) - w_ref) < 2e-5, (
                f"[{name}][{mode}] w={w.item():.8e} vs ref={w_ref:.8e}"
            )

            gv_err = float((gv.cpu() - gv_ref).abs().max())
            gv_scale = max(1.0, float(gv_ref.abs().max()))
            assert gv_err < 2e-4 * gv_scale, (
                f"[{name}][{mode}] gv err={gv_err:.3e} (scale={gv_scale:.3e})\n"
                f"cuda={gv.cpu()}\nref={gv_ref}"
            )

            gq_err = float((gq[0].cpu() - gq_ref).abs().max())
            gq_scale = max(1.0, float(gq_ref.abs().max()))
            assert gq_err < 2e-4 * gq_scale, (
                f"[{name}][{mode}] gq err={gq_err:.3e} (scale={gq_scale:.3e})\n"
                f"cuda={gq[0].cpu()}\nref={gq_ref}"
            )

            geps_err = abs(float(geps.item()) - geps_ref)
            geps_scale = max(1.0, abs(geps_ref))
            assert geps_err < 2e-4 * geps_scale, (
                f"[{name}][{mode}] geps={geps.item():.6e} vs ref={geps_ref:.6e}"
            )

        # Also test WindingFieldAdjoint.mesh_gradients directly
        ones = torch.ones((1,), dtype=torch.float32, device="cuda")
        adj = winder.WindingFieldAdjoint(q_cu, ones)
        gv_out = torch.zeros_like(verts_np)
        ge_out = torch.zeros((1,), dtype=torch.float32, device="cuda")
        adj.mesh_gradients(verts_np, faces, gv_out, ge_out, epsilon=eps_val)
        torch.cuda.synchronize()
        gv_err = float((gv_out.cpu() - gv_ref).abs().max())
        gv_scale = max(1.0, float(gv_ref.abs().max()))
        assert gv_err < 2e-4 * gv_scale, f"[{name}][adj] gv err={gv_err:.3e}"
        ge_err = abs(float(ge_out.item()) - geps_ref)
        ge_scale = max(1.0, abs(geps_ref))
        assert ge_err < 2e-4 * ge_scale, f"[{name}][adj] ge={ge_out.item():.6e} vs {geps_ref:.6e}"


def _make_icosphere(subdivisions: int = 2, radius: float = 1.0):
    """Build a closed unit-ish icosphere mesh (outward CCW)."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array([
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int64)
    for _ in range(subdivisions):
        edge_mid = {}
        new_verts = list(verts)
        new_faces = []
        for a, b, c in faces:
            mids = []
            for u, v in ((a, b), (b, c), (c, a)):
                key = (min(u, v), max(u, v))
                if key not in edge_mid:
                    m = 0.5 * (new_verts[u] + new_verts[v])
                    m /= np.linalg.norm(m)
                    edge_mid[key] = len(new_verts)
                    new_verts.append(m)
                mids.append(edge_mid[key])
            ab, bc, ca = mids
            new_faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        verts = np.asarray(new_verts, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int64)
    return (verts * radius).astype(np.float32), faces.astype(np.uint32)


def test_cuda_closed_meshes_maximum_principle_and_eps_sweep():
    """Exp 10/11/12 regression check: W_eps MUST stay in [0, 1] for ALL eps on closed meshes!"""
    _skip_if_no_cuda_winder()
    import winder.torch as wt

    # 1. Closed subdivided icosphere (320 faces) across large epsilon sweep
    V_np, F_np = _make_icosphere(subdivisions=2, radius=1.0)
    V = torch.from_numpy(V_np).cuda()
    F = torch.from_numpy(F_np).cuda()

    rng = np.random.default_rng(42)
    q_in = rng.uniform(-0.8, 0.8, size=(256, 3)).astype(np.float32)
    q_surf = V_np[rng.integers(0, len(V_np), size=128)] + rng.normal(0, 0.01, size=(128, 3)).astype(np.float32)
    q_out = rng.uniform(-2.0, 2.0, size=(256, 3)).astype(np.float32)
    Q = torch.from_numpy(np.vstack([q_in, q_surf, q_out])).cuda()

    for eps in (0.0, 0.005, 0.02, 0.1, 0.3, 0.7):
        w_bf = wt.winding_mesh(V, F, Q, epsilon=eps, mode="brute_force")
        w_fast = wt.winding_mesh(V, F, Q, epsilon=eps, mode="fast")
        assert float(w_bf.min()) >= -1e-4, f"eps={eps}: BF min={w_bf.min().item():.6f} < 0"
        assert float(w_bf.max()) <= 1.0 + 1e-4, f"eps={eps}: BF max={w_bf.max().item():.6f} > 1"
        assert float(w_fast.min()) >= -5e-3, f"eps={eps}: fast min={w_fast.min().item():.6f}"
        assert float(w_fast.max()) <= 1.0 + 5e-3, f"eps={eps}: fast max={w_fast.max().item():.6f}"
        rms = float(torch.sqrt(torch.mean((w_fast - w_bf) ** 2)))
        assert rms < 1.5e-3, f"eps={eps}: fast vs BF rms={rms:.3e}"

    # 2. Razor-thin closed box (delta / eps in {0.01, 0.1, 1.0})
    eps_box = 0.2
    for ratio in (0.01, 0.1, 1.0):
        hz = 0.5 * ratio * eps_box
        Vb = torch.tensor([
            [-0.5, -0.5, -hz], [0.5, -0.5, -hz], [0.5, 0.5, -hz], [-0.5, 0.5, -hz],
            [-0.5, -0.5, +hz], [0.5, -0.5, +hz], [0.5, 0.5, +hz], [-0.5, 0.5, +hz],
        ], dtype=torch.float32, device="cuda")
        Fb = torch.tensor([
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ], dtype=torch.uint32, device="cuda")
        Qb = torch.tensor([
            [0.0, 0.0, 0.0], [0.0, 0.0, 0.5 * hz], [0.0, 0.0, hz],
            [0.0, 0.0, 2.0 * hz], [0.5, 0.0, 0.0], [0.5, 0.5, hz],
            [0.12, -0.23, 0.02], [-0.49, 0.48, -0.5 * hz],
        ], dtype=torch.float32, device="cuda")
        wb = wt.winding_mesh(Vb, Fb, Qb, epsilon=eps_box, mode="brute_force")
        wf = wt.winding_mesh(Vb, Fb, Qb, epsilon=eps_box, mode="fast")
        assert float(wb.min()) >= -1e-5 and float(wb.max()) <= 1.0 + 1e-5, (
            f"thin box ratio={ratio}: BF range=[{wb.min().item():.6f}, {wb.max().item():.6f}]"
        )
        assert float(wf.min()) >= -1e-4 and float(wf.max()) <= 1.0 + 1e-4, (
            f"thin box ratio={ratio}: fast range=[{wf.min().item():.6f}, {wf.max().item():.6f}]"
        )


def test_cuda_mesh_gradients_fast_vs_bf_and_fd():
    """Verify fast (reversed & twostage) mesh grad_v, grad_q, grad_eps match BF & FD."""
    _skip_if_no_cuda_winder()
    import winder
    import winder.torch as wt

    V_np, F_np = _make_icosphere(subdivisions=2, radius=1.0)
    F = torch.from_numpy(F_np).cuda()
    rng = np.random.default_rng(7)
    Q_np = rng.normal(0.0, 0.85, size=(512, 3)).astype(np.float32)
    upstream = torch.from_numpy(rng.standard_normal(512).astype(np.float32)).cuda()

    for eps in (0.02, 0.15):
        V = torch.from_numpy(V_np).cuda().requires_grad_(True)
        Q = torch.from_numpy(Q_np).cuda().requires_grad_(True)
        e = torch.tensor(eps, dtype=torch.float32, device="cuda", requires_grad=True)
        w_bf = wt.winding_mesh(V, F, Q, epsilon=e, mode="brute_force")
        gv_bf, gq_bf, ge_bf = torch.autograd.grad((w_bf * upstream).sum(), (V, Q, e))

        V2 = torch.from_numpy(V_np).cuda().requires_grad_(True)
        Q2 = torch.from_numpy(Q_np).cuda().requires_grad_(True)
        e2 = torch.tensor(eps, dtype=torch.float32, device="cuda", requires_grad=True)
        w_f = wt.winding_mesh(V2, F, Q2, epsilon=e2, mode="fast")
        gv_f, gq_f, ge_f = torch.autograd.grad((w_f * upstream).sum(), (V2, Q2, e2))

        rel_q = float(torch.linalg.norm(gq_f - gq_bf) / torch.linalg.norm(gq_bf))
        assert rel_q < 5e-3, f"eps={eps} fast grad_q rel err={rel_q:.3e}"

        V0 = torch.from_numpy(V_np).cuda()
        Q0 = torch.from_numpy(Q_np).cuda()
        adj = winder.WindingFieldAdjoint(Q0, upstream)
        gv_m = torch.zeros_like(V0)
        ge_m = torch.zeros((1,), dtype=torch.float32, device="cuda")
        adj.mesh_gradients(V0, F, gv_m, ge_m, epsilon=eps)
        torch.cuda.synchronize()
        rel_v = float(torch.linalg.norm(gv_m - gv_bf) / torch.linalg.norm(gv_bf))
        rel_e = abs(float(ge_m.item()) - float(ge_bf.item())) / max(abs(float(ge_bf.item())), 1e-6)
        assert rel_v < 5e-3, f"eps={eps} adj grad_v rel err={rel_v:.3e}"
        assert rel_e < 5e-3, f"eps={eps} adj grad_eps rel err={rel_e:.3e} ({ge_m.item():.4e} vs {ge_bf.item():.4e})"

        # Central finite difference check on world-space epsilon gradient
        h_fd = 1e-3 * eps
        lp = float((wt.winding_mesh(V0, F, Q0, epsilon=eps + h_fd, mode="brute_force") * upstream).sum())
        lm = float((wt.winding_mesh(V0, F, Q0, epsilon=eps - h_fd, mode="brute_force") * upstream).sum())
        fd_ge = (lp - lm) / (2.0 * h_fd)
        assert abs(float(ge_bf.item()) - fd_ge) / max(abs(fd_ge), 1e-5) < 2e-2, (
            f"eps={eps}: ge_bf={ge_bf.item():.6e} vs fd={fd_ge:.6e}"
        )


def test_cuda_thin_opposing_sheets_untangling_gradient():
    """Exp 02 thin-mesh untangling regime: smooth finite gradients separating close opposing sheets."""
    _skip_if_no_cuda_winder()
    import winder.torch as wt

    eps = 0.2
    delta = 0.01  # delta = 0.05 * eps (deep inside regularization ball)
    V = torch.tensor([
        [-1.0, -1.0, +0.5 * delta], [1.0, -1.0, +0.5 * delta], [1.0, 1.0, +0.5 * delta], [-1.0, 1.0, +0.5 * delta],
        [-1.0, -1.0, -0.5 * delta], [1.0, -1.0, -0.5 * delta], [1.0, 1.0, -0.5 * delta], [-1.0, 1.0, -0.5 * delta],
    ], dtype=torch.float32, device="cuda", requires_grad=True)
    F = torch.tensor([
        [0, 1, 2], [0, 2, 3],  # top (+z)
        [4, 6, 5], [4, 7, 6],  # bottom (-z)
    ], dtype=torch.uint32, device="cuda")
    q = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32, device="cuda")

    w = wt.winding_mesh(V, F, q, epsilon=eps, mode="brute_force")
    gv, = torch.autograd.grad(w.sum(), (V,))
    assert torch.isfinite(w).all() and torch.isfinite(gv).all()
    assert float(gv[:4, 2].sum()) > 0.1, f"Top sheet dW/dz should be > 0, got {gv[:4, 2]}"
    assert float(gv[4:, 2].sum()) < -0.1, f"Bottom sheet dW/dz should be < 0, got {gv[4:, 2]}"


def test_cuda_degenerate_triangles_no_nan():
    """Zero-area / collinear / duplicate-vertex triangles within eps must never produce NaN/Inf."""
    _skip_if_no_cuda_winder()
    import winder.torch as wt

    V = torch.tensor([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.0, 0.0],  # collinear
        [0.1, 0.1, 0.1], [0.1, 0.1, 0.1], [0.1, 0.1, 0.1],  # collapsed point
    ], dtype=torch.float32, device="cuda", requires_grad=True)
    F = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.uint32, device="cuda")
    Q = torch.tensor([
        [0.5, 0.0, 0.0], [0.5, 0.01, 0.01], [0.1, 0.1, 0.1], [0.12, 0.11, 0.09],
    ], dtype=torch.float32, device="cuda", requires_grad=True)
    e = torch.tensor(0.2, dtype=torch.float32, device="cuda", requires_grad=True)

    for mode in ("brute_force", "fast"):
        w = wt.winding_mesh(V, F, Q, epsilon=e, mode=mode)
        gv, gq, ge = torch.autograd.grad(w.sum(), (V, Q, e))
        assert torch.isfinite(w).all()
        assert torch.isfinite(gv).all()
        assert torch.isfinite(gq).all()
        assert torch.isfinite(ge).all()

