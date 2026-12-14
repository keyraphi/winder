"""TensorFlow bindings for differentiable winding numbers and payload fields.

Mirrors :mod:`winder.torch`. Float32 CUDA tensors; triangle indices uint32.
``D`` = per-primitive payload dimension. Gradients w.r.t. geometry, queries,
scalar ``epsilon``, and (payload) payload. Built on :func:`tf.custom_gradient`.

Scalar ``winding_*`` output ``(M,)``; ``payload_*`` output ``(M, D)``.
``mode="fast"`` (BVH) or ``"brute_force"``. ``beta`` Barnes-Hut accuracy
(``-1`` library default); ``epsilon`` regularization.

Optimization::

    eps = tf.Variable(0.004)
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(tf.square(winding_mesh(verts, faces, queries, epsilon=eps)))
    grads = tape.gradient(loss, [verts, eps])     # grads wrt any watched arg
"""

from __future__ import annotations

from typing import Literal

import tensorflow as tf
import torch

from winder.winder_module import (  # type: ignore
    PayloadField,
    PayloadFieldAdjoint,
    WindingField,
    WindingFieldAdjoint,
    _should_use_twostage_payload,
    _should_use_twostage_winding,
    brute_force_payload_field_grad_wrt_geometry_mesh,
    brute_force_payload_field_grad_wrt_geometry_point_normal,
    brute_force_payload_field_grad_wrt_geometry_triangle_soup,
    brute_force_payload_field_grad_wrt_payload_mesh,
    brute_force_payload_field_grad_wrt_payload_point_normal,
    brute_force_payload_field_grad_wrt_payload_triangle_soup,
    brute_force_payload_field_grad_wrt_queries_mesh,
    brute_force_payload_field_grad_wrt_queries_point_normal,
    brute_force_payload_field_grad_wrt_queries_triangle_soup,
    brute_force_payload_field_mesh,
    brute_force_payload_field_point_normal,
    brute_force_payload_field_triangle_soup,
    brute_force_winding_number_grad_wrt_epsilon_mesh,
    brute_force_winding_number_grad_wrt_epsilon_point_normal,
    brute_force_winding_number_grad_wrt_epsilon_triangle_soup,
    brute_force_winding_number_grad_wrt_geometry_mesh,
    brute_force_winding_number_grad_wrt_geometry_point_normal,
    brute_force_winding_number_grad_wrt_geometry_triangle_soup,
    brute_force_winding_numbers_grad_wrt_queries_mesh,
    brute_force_winding_numbers_grad_wrt_queries_point_normal,
    brute_force_winding_numbers_grad_wrt_queries_triangle_soup,
    brute_force_winding_numbers_mesh,
    brute_force_winding_numbers_point_normal,
    brute_force_winding_numbers_triangle_soup,
)

ModeType = Literal["fast", "brute_force"]
AdjointMethodType = Literal["auto", "reversed", "twostage"]
_STREAM = 0


def _validate_adjoint_method(method: str) -> str:
    if method not in ("auto", "reversed", "twostage"):
        raise ValueError(
            f"Unknown adjoint_method {method!r}. "
            "Expected one of: 'auto', 'reversed', 'twostage'."
        )
    return method


def _f32(x) -> tf.Tensor:
    return tf.convert_to_tensor(x, dtype=tf.float32)


def _tf2torch(x):
    t = torch.utils.dlpack.from_dlpack(tf.experimental.dlpack.to_dlpack(x))
    return t


def _torch2tf(t: torch.Tensor):
    try:
        return tf.experimental.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(t))
    except Exception:
        return tf.convert_to_tensor(t.detach().cpu().numpy())


def _u32_torch(x) -> torch.Tensor:
    return _tf2torch(x).to(torch.uint32)


def _ev(e) -> float:
    try:
        return float(e.numpy().item() if hasattr(e, "numpy") else e)
    except Exception:
        return float(e)


def _sync():
    torch.cuda.synchronize()


# ===========================================================================
def winding_mesh(
    vertices,
    triangle_indices,
    queries,
    *,
    beta_forward=-1.0,
    beta_backward=-1.0,
    epsilon=0.004,
    mode="fast",
):
    r"""Differentiable scalar winding number for an indexed triangle mesh.

    Parameters
    ----------
    vertices : tf.Tensor
        ``(V, 3)`` float32 shared vertices.
    triangle_indices : tf.Tensor
        ``(N, 3)`` uint32 triangle indices, counter-clockwise. N triangles.
    queries : tf.Tensor
        ``(M, 3)`` float32 evaluation positions.
    beta_forward, beta_backward : float
        Barnes-Hut accuracy; ``-1`` = library default. Default ``-1.0``.
    epsilon : float or tf.Tensor
        Regularization scale (fraction of scene diagonal); ``<0`` disables.
        Default ``0.004``. Gradient returned if ``epsilon`` is watched.
    mode : {"fast", "brute_force"}
        BVH accelerated or exact. Default ``"fast"``.

    Returns
    -------
    tf.Tensor
        ``(M,)`` float32 winding numbers (~1 inside, ~0 outside).

    Notes
    -----
    Gradients flow to ``vertices``, ``queries``, scalar ``epsilon``.
    """
    v0 = _f32(vertices)
    i0 = tf.cast(triangle_indices, tf.uint32)
    q0 = _f32(queries)
    e0 = _f32(epsilon)
    m = mode
    bf = float(beta_forward)
    bb = float(beta_backward)
    sh = _STREAM

    @tf.custom_gradient
    def run(v, q, e):
        ev = _ev(e)
        vt = _tf2torch(v)
        qt = _tf2torch(q)
        it = _u32_torch(i0)
        out = torch.zeros((qt.shape[0],), dtype=torch.float32, device=vt.device)
        if m == "fast":
            WindingField(vt, it, sh).evaluate(qt, out, bf, ev, sh)
        else:
            brute_force_winding_numbers_mesh(vt, it, qt, out, ev, sh, True)
        _sync()
        out_tf = _torch2tf(out)

        def grad_fn(grad_output):
            g_t = _tf2torch(grad_output)
            eps_val = _ev(e)
            vt = _tf2torch(v)
            qt = _tf2torch(q)
            it = _u32_torch(i0)
            dev = vt.device
            grad_v_t = torch.zeros_like(vt)
            grad_q_t = torch.zeros_like(qt)
            eps_g_t = torch.zeros((1,), dtype=torch.float32, device=dev)
            if m == "fast":
                adj = WindingFieldAdjoint(qt, g_t, sh)
                adj.mesh_gradients(vt, it, grad_v_t, eps_g_t, bb, eps_val, sh)
                wf = WindingField(vt, it, sh)
                wf.query_gradients(g_t, qt, grad_q_t, bb, eps_val, sh)
            else:
                brute_force_winding_number_grad_wrt_geometry_mesh(
                    g_t, vt, it, qt, grad_v_t, eps_g_t, eps_val, sh, False
                )
                brute_force_winding_numbers_grad_wrt_queries_mesh(
                    g_t, vt, it, qt, grad_q_t, eps_val, sh
                )
            _sync()
            return (_torch2tf(grad_v_t), _torch2tf(grad_q_t), _torch2tf(eps_g_t[0]))

        return out_tf, grad_fn

    return run(v0, q0, e0)


def winding_triangles(
    triangles,
    queries,
    *,
    beta_forward=-1.0,
    beta_backward=-1.0,
    epsilon=0.004,
    mode="fast",
):
    r"""Differentiable scalar winding number for an explicit triangle soup.

    ``triangles`` ``(N,3,3)`` independent; ``queries`` ``(M,3)``. Returns
    ``(M,)``. Gradients wrt each triangle's 3 vertices independently,
    ``queries``, ``epsilon``. See :func:`winding_mesh`.
    """
    t0 = _f32(triangles)
    q0 = _f32(queries)
    e0 = _f32(epsilon)
    m = mode
    bf = float(beta_forward)
    bb = float(beta_backward)
    sh = _STREAM

    @tf.custom_gradient
    def run(t, q, e):
        ev = _ev(e)
        tt = _tf2torch(t)
        qt = _tf2torch(q)
        out = torch.zeros((qt.shape[0],), dtype=torch.float32, device=tt.device)
        if m == "fast":
            WindingField(tt, sh).evaluate(qt, out, bf, ev, sh)
        else:
            brute_force_winding_numbers_triangle_soup(tt, qt, out, ev, sh, True)
        _sync()
        out_tf = _torch2tf(out)

        def grad_fn(g):
            g_t = _tf2torch(g)
            ev = _ev(e)
            tt = _tf2torch(t)
            qt = _tf2torch(q)
            grad_t = torch.zeros_like(tt)
            grad_q = torch.zeros_like(qt)
            eps_g = torch.zeros((1,), dtype=torch.float32, device=qt.device)
            if m == "fast":
                adj = WindingFieldAdjoint(qt, g_t, sh)
                adj.triangle_gradients(tt, grad_t, eps_g, bb, ev, sh)
                wf = WindingField(tt, sh)
                wf.query_gradients(g_t, qt, grad_q, bb, ev, sh)
            else:
                brute_force_winding_number_grad_wrt_geometry_triangle_soup(
                    g_t, tt, qt, grad_t, eps_g, ev, sh
                )
                brute_force_winding_numbers_grad_wrt_queries_triangle_soup(
                    g_t, tt, qt, grad_q, ev, sh
                )
            _sync()
            return (_torch2tf(grad_t), _torch2tf(grad_q), _torch2tf(eps_g[0]))

        return out_tf, grad_fn

    return run(t0, q0, e0)


def winding_point_normals(
    points,
    scaled_normals,
    queries,
    *,
    beta_forward=-1.0,
    beta_backward=-1.0,
    epsilon=-1.0,
    mode="fast",
    adjoint_method: AdjointMethodType = "auto",
    exact_transpose: bool = False,
):
    r"""Differentiable scalar winding number for an oriented point cloud.

    ``points``/``scaled_normals`` ``(N,3)``; scaled_normals area-scaled
    (direction=normal, magnitude=area). ``epsilon`` ``<0`` = library default.
    ``queries`` ``(M,3)``. Returns ``(M,)``. Gradients wrt points,
    scaled_normals, queries, epsilon. ``point_normal_gradients`` order
    ``[i,0]=dL/dn``, ``[i,1]=dL/dp``.
    ``adjoint_method`` selects ``"auto"``, ``"reversed"``, or ``"twostage"``.
    See :func:`winding_mesh`.
    """
    _validate_adjoint_method(adjoint_method)
    p0 = _f32(points)
    n0 = _f32(scaled_normals)
    q0 = _f32(queries)
    e0 = _f32(epsilon)
    m = mode
    am = adjoint_method
    et = bool(exact_transpose)
    bf = float(beta_forward)
    bb = float(beta_backward)
    sh = _STREAM

    @tf.custom_gradient
    def run(p, n, q, e):
        ev = _ev(e)
        pt = _tf2torch(p)
        nt = _tf2torch(n)
        qt = _tf2torch(q)
        out = torch.zeros((qt.shape[0],), dtype=torch.float32, device=pt.device)
        if m == "fast":
            WindingField(pt, nt, sh).evaluate(qt, out, bf, ev, sh)
        else:
            brute_force_winding_numbers_point_normal(pt, nt, qt, out, ev, sh, True)
        _sync()
        out_tf = _torch2tf(out)

        def grad_fn(g):
            g_t = _tf2torch(g)
            ev = _ev(e)
            pt = _tf2torch(p)
            nt = _tf2torch(n)
            qt = _tf2torch(q)
            both = torch.zeros(
                (pt.shape[0], 2, 3), dtype=torch.float32, device=pt.device
            )
            grad_q = torch.zeros_like(qt)
            eps_g = torch.zeros((1,), dtype=torch.float32, device=qt.device)
            if m == "fast":
                wf = WindingField(pt, nt, sh)
                use_ts = am == "twostage" or (
                    am == "auto"
                    and _should_use_twostage_winding(pt.shape[0], qt.shape[0], True)
                )
                if use_ts:
                    wf.geometry_gradients(g_t, qt, both, eps_g, bb, ev, sh, et)
                else:
                    adj = WindingFieldAdjoint(qt, g_t, sh)
                    adj.point_normal_gradients(
                        pt, nt, both, eps_g, bb, ev, sh, "reversed"
                    )
                wf.query_gradients(g_t, qt, grad_q, bb, ev, sh)
            else:
                brute_force_winding_number_grad_wrt_geometry_point_normal(
                    g_t, pt, nt, qt, both, eps_g, ev, sh
                )
                brute_force_winding_numbers_grad_wrt_queries_point_normal(
                    g_t, pt, nt, qt, grad_q, ev, sh
                )
            _sync()
            return (
                _torch2tf(both[:, 1, :].contiguous()),
                _torch2tf(both[:, 0, :].contiguous()),
                _torch2tf(grad_q),
                _torch2tf(eps_g[0]),
            )

        return out_tf, grad_fn

    return run(p0, n0, q0, e0)


# ===========================================================================
def payload_mesh(
    vertices,
    triangle_indices,
    payload,
    queries,
    *,
    beta_forward=-1.0,
    beta_backward=-1.0,
    epsilon=0.004,
    mode="fast",
    use_kahan=False,
):
    r"""Differentiable per-triangle payload field on an indexed triangle mesh.

    ``vertices`` ``(V,3)``; ``triangle_indices`` ``(N,3)`` uint32; ``payload``
    ``(N,D)`` per-triangle; ``queries`` ``(M,3)``. Returns ``(M,D)``.

    ``W_c(q)=Σ_i w_i(q) v_{i,c}``; payload per-triangle; outside ``W→0``.
    Gradients wrt **payload**, **geometry**, **queries**, **epsilon**. Field
    affine in payload. See :func:`winding_mesh`. ``use_kahan`` compensated
    summation.
    """
    v0 = _f32(vertices)
    i0 = tf.cast(triangle_indices, tf.uint32)
    p0 = _f32(payload)
    q0 = _f32(queries)
    e0 = _f32(epsilon)
    m = mode
    bf = float(beta_forward)
    bb = float(beta_backward)
    kah = bool(use_kahan)
    sh = _STREAM

    @tf.custom_gradient
    def run(v, p, q, e):
        D = p.shape[1]
        ev = _ev(e)
        vt = _tf2torch(v)
        pt = _tf2torch(p)
        qt = _tf2torch(q)
        it = _u32_torch(i0)
        out = torch.zeros((qt.shape[0], D), dtype=torch.float32, device=vt.device)
        if m == "fast":
            PayloadField(vt, it, pt, sh).evaluate(qt, out, bf, ev, sh, kah)
        else:
            brute_force_payload_field_mesh(vt, it, pt, qt, out, ev, sh, kah)
        _sync()
        out_tf = _torch2tf(out)

        def grad_fn(g):
            g_t = _tf2torch(g)
            ev = _ev(e)
            vt = _tf2torch(v)
            pt = _tf2torch(p)
            qt = _tf2torch(q)
            it = _u32_torch(i0)
            dev = vt.device
            grad_v = torch.zeros_like(vt)
            grad_p = torch.zeros_like(pt)
            grad_q = torch.zeros_like(qt)
            eps_g = torch.zeros((1,), dtype=torch.float32, device=dev)
            if m == "fast":
                adj = PayloadFieldAdjoint(qt, g_t, sh)
                adj.mesh_gradients(vt, it, pt, grad_v, eps_g, bb, ev, sh, kah)
                a2 = PayloadFieldAdjoint(qt, g_t, sh)
                a2.payload_gradients_mesh(vt, it, grad_p, bb, ev, sh, kah)
                pf = PayloadField(vt, it, pt, sh)
                pf.query_gradients(g_t, qt, grad_q, bb, ev, sh, kah)
            else:
                brute_force_payload_field_grad_wrt_geometry_mesh(
                    g_t, vt, it, pt, qt, grad_v, eps_g, ev, sh, kah
                )
                brute_force_payload_field_grad_wrt_payload_mesh(
                    g_t, vt, it, qt, grad_p, ev, sh, kah
                )
                brute_force_payload_field_grad_wrt_queries_mesh(
                    g_t, vt, it, pt, qt, grad_q, ev, sh, kah
                )
            _sync()
            return (
                _torch2tf(grad_v),
                _torch2tf(grad_p),
                _torch2tf(grad_q),
                _torch2tf(eps_g[0]),
            )

        return out_tf, grad_fn

    return run(v0, p0, q0, e0)


def payload_triangles(
    triangles,
    payload,
    queries,
    *,
    beta_forward=-1.0,
    beta_backward=-1.0,
    epsilon=0.004,
    mode="fast",
    use_kahan=False,
):
    r"""Differentiable per-triangle payload field on an explicit triangle soup.

    ``triangles`` ``(N,3,3)``; ``payload`` ``(N,D)``; ``queries`` ``(M,3)``.
    Returns ``(M,D)``. Gradients wrt triangle vertices (independently),
    payload, queries, epsilon. See :func:`payload_mesh`.
    """
    t0 = _f32(triangles)
    p0 = _f32(payload)
    q0 = _f32(queries)
    e0 = _f32(epsilon)
    m = mode
    bf = float(beta_forward)
    bb = float(beta_backward)
    kah = bool(use_kahan)
    sh = _STREAM

    @tf.custom_gradient
    def run(t, p, q, e):
        D = p.shape[1]
        ev = _ev(e)
        tt = _tf2torch(t)
        pt = _tf2torch(p)
        qt = _tf2torch(q)
        out = torch.zeros((qt.shape[0], D), dtype=torch.float32, device=tt.device)
        if m == "fast":
            PayloadField(tt, pt, sh).evaluate(qt, out, bf, ev, sh, kah)
        else:
            brute_force_payload_field_triangle_soup(tt, pt, qt, out, ev, sh, kah)
        _sync()
        out_tf = _torch2tf(out)

        def grad_fn(g):
            g_t = _tf2torch(g)
            ev = _ev(e)
            tt = _tf2torch(t)
            pt = _tf2torch(p)
            qt = _tf2torch(q)
            grad_t = torch.zeros_like(tt)
            grad_p = torch.zeros_like(pt)
            grad_q = torch.zeros_like(qt)
            eps_g = torch.zeros((1,), dtype=torch.float32, device=qt.device)
            if m == "fast":
                adj = PayloadFieldAdjoint(qt, g_t, sh)
                adj.triangle_gradients(tt, pt, grad_t, eps_g, bb, ev, sh, kah)
                a2 = PayloadFieldAdjoint(qt, g_t, sh)
                a2.payload_gradients_triangle(tt, grad_p, bb, ev, sh, kah)
                pf = PayloadField(tt, pt, sh)
                pf.query_gradients(g_t, qt, grad_q, bb, ev, sh, kah)
            else:
                brute_force_payload_field_grad_wrt_geometry_triangle_soup(
                    g_t, tt, pt, qt, grad_t, eps_g, ev, sh, kah
                )
                brute_force_payload_field_grad_wrt_payload_triangle_soup(
                    g_t, tt, qt, grad_p, ev, sh, kah
                )
                brute_force_payload_field_grad_wrt_queries_triangle_soup(
                    g_t, tt, pt, qt, grad_q, ev, sh, kah
                )
            _sync()
            return (
                _torch2tf(grad_t),
                _torch2tf(grad_p),
                _torch2tf(grad_q),
                _torch2tf(eps_g[0]),
            )

        return out_tf, grad_fn

    return run(t0, p0, q0, e0)


def payload_point_normals(
    points,
    scaled_normals,
    payload,
    queries,
    *,
    beta_forward=-1.0,
    beta_backward=-1.0,
    epsilon=0.004,
    mode="fast",
    use_kahan=False,
    adjoint_method: AdjointMethodType = "auto",
):
    r"""Differentiable per-primitive payload field on an oriented point cloud.

    ``points``/``scaled_normals`` ``(N,3)``; ``payload`` ``(N,D)``; ``queries``
    ``(M,3)``. Returns ``(M,D)``. Gradients wrt points, scaled_normals,
    payload, queries, epsilon. ``[i,0]=dL/dn``, ``[i,1]=dL/dp``.
    ``adjoint_method`` selects ``"auto"``, ``"reversed"``, or ``"twostage"``
    (for ``dL/dpayload``, ``D <= 8``). See :func:`payload_mesh`.
    """
    _validate_adjoint_method(adjoint_method)
    p0 = _f32(points)
    n0 = _f32(scaled_normals)
    pl0 = _f32(payload)
    q0 = _f32(queries)
    e0 = _f32(epsilon)
    m = mode
    am = adjoint_method
    bf = float(beta_forward)
    bb = float(beta_backward)
    kah = bool(use_kahan)
    sh = _STREAM

    @tf.custom_gradient
    def run(p, n, pl, q, e):
        D = pl.shape[1]
        ev = _ev(e)
        pt = _tf2torch(p)
        nt = _tf2torch(n)
        plt = _tf2torch(pl)
        qt = _tf2torch(q)
        out = torch.zeros((qt.shape[0], D), dtype=torch.float32, device=pt.device)
        if m == "fast":
            PayloadField(pt, nt, plt, sh).evaluate(qt, out, bf, ev, sh, kah)
        else:
            brute_force_payload_field_point_normal(pt, nt, plt, qt, out, ev, sh, kah)
        _sync()
        out_tf = _torch2tf(out)

        def grad_fn(g):
            g_t = _tf2torch(g)
            ev = _ev(e)
            pt = _tf2torch(p)
            nt = _tf2torch(n)
            plt = _tf2torch(pl)
            qt = _tf2torch(q)
            both = torch.zeros(
                (pt.shape[0], 2, 3), dtype=torch.float32, device=pt.device
            )
            grad_pl = torch.zeros_like(plt)
            grad_q = torch.zeros_like(qt)
            eps_g = torch.zeros((1,), dtype=torch.float32, device=qt.device)
            if m == "fast":
                adj = PayloadFieldAdjoint(qt, g_t, sh)
                adj.point_normal_gradients(pt, nt, plt, both, eps_g, bb, ev, sh, kah)
                pf = PayloadField(pt, nt, plt, sh)
                use_ts = am == "twostage" or (
                    am == "auto"
                    and _should_use_twostage_payload(pt.shape[0], qt.shape[0], D, True)
                )
                if use_ts:
                    pf.payload_gradients(g_t, qt, grad_pl, bb, ev, sh)
                else:
                    adj.payload_gradients_point_normal(
                        pt, nt, grad_pl, bb, ev, sh, kah, "reversed"
                    )
                pf.query_gradients(g_t, qt, grad_q, bb, ev, sh, kah)
            else:
                brute_force_payload_field_grad_wrt_geometry_point_normal(
                    g_t, pt, nt, plt, qt, both, eps_g, ev, sh, kah
                )
                brute_force_payload_field_grad_wrt_payload_point_normal(
                    g_t, pt, nt, qt, grad_pl, ev, sh, kah
                )
                brute_force_payload_field_grad_wrt_queries_point_normal(
                    g_t, pt, nt, plt, qt, grad_q, ev, sh, kah
                )
            _sync()
            return (
                _torch2tf(both[:, 1, :].contiguous()),
                _torch2tf(both[:, 0, :].contiguous()),
                _torch2tf(grad_pl),
                _torch2tf(grad_q),
                _torch2tf(eps_g[0]),
            )

        return out_tf, grad_fn

    return run(p0, n0, pl0, q0, e0)


# ===========================================================================
def winding_mesh_epsilon(
    vertices,
    triangle_indices,
    queries,
    grad_output,
    *,
    beta=-1.0,
    epsilon=0.004,
    mode="fast",
):
    r"""Gradient w.r.t. ``epsilon`` ONLY for an indexed triangle mesh. Returns scalar.
    ``grad_output`` ``(M,)``. BVH ``mesh_epsilon_gradient``; brute
    ``brute_force_winding_number_grad_wrt_epsilon_mesh``. Skips per-primitive
    outputs.
    """
    v = _f32(vertices)
    i = tf.cast(triangle_indices, tf.uint32)
    q = _f32(queries)
    g = _f32(grad_output)
    ev = float(epsilon)
    b = float(beta)
    sh = _STREAM
    m = mode
    vt = _tf2torch(v)
    it = _u32_torch(i)
    qt = _tf2torch(q)
    g_t = _tf2torch(g)
    eps = torch.zeros((1,), dtype=torch.float32, device=vt.device)
    if m == "fast":
        adj = WindingFieldAdjoint(qt, g_t, sh)
        adj.mesh_epsilon_gradient(vt, it, eps, b, ev, sh)
    else:
        brute_force_winding_number_grad_wrt_epsilon_mesh(
            g_t, vt, it, qt, eps, ev, sh, False
        )
    _sync()
    return _torch2tf(eps[0])


def winding_triangles_epsilon(
    triangles, queries, grad_output, *, beta=-1.0, epsilon=0.004, mode="fast"
):
    r"""Gradient w.r.t. ``epsilon`` ONLY for an explicit triangle soup. Returns scalar. See :func:`winding_mesh_epsilon`."""
    t = _f32(triangles)
    q = _f32(queries)
    g = _f32(grad_output)
    ev = float(epsilon)
    b = float(beta)
    sh = _STREAM
    m = mode
    tt = _tf2torch(t)
    qt = _tf2torch(q)
    g_t = _tf2torch(g)
    eps = torch.zeros((1,), dtype=torch.float32, device=tt.device)
    if m == "fast":
        adj = WindingFieldAdjoint(qt, g_t, sh)
        adj.triangle_epsilon_gradient(tt, eps, b, ev, sh)
    else:
        brute_force_winding_number_grad_wrt_epsilon_triangle_soup(
            g_t, tt, qt, eps, ev, sh, False
        )
    _sync()
    return _torch2tf(eps[0])


def winding_point_normals_epsilon(
    points,
    scaled_normals,
    queries,
    grad_output,
    *,
    beta=-1.0,
    epsilon=-1.0,
    mode="fast",
):
    r"""Gradient w.r.t. ``epsilon`` ONLY for an oriented point cloud. Returns scalar. See :func:`winding_mesh_epsilon`."""
    p = _f32(points)
    n = _f32(scaled_normals)
    q = _f32(queries)
    g = _f32(grad_output)
    ev = float(epsilon)
    b = float(beta)
    sh = _STREAM
    m = mode
    pt = _tf2torch(p)
    nt = _tf2torch(n)
    qt = _tf2torch(q)
    g_t = _tf2torch(g)
    eps = torch.zeros((1,), dtype=torch.float32, device=pt.device)
    if m == "fast":
        adj = WindingFieldAdjoint(qt, g_t, sh)
        adj.point_normal_epsilon_gradient(pt, nt, eps, b, ev, sh)
    else:
        brute_force_winding_number_grad_wrt_epsilon_point_normal(
            g_t, pt, nt, qt, eps, ev, sh, False
        )
    _sync()
    return _torch2tf(eps[0])


__all__ = [
    "AdjointMethodType",
    "ModeType",
    "winding_mesh",
    "winding_triangles",
    "winding_point_normals",
    "winding_mesh_epsilon",
    "winding_triangles_epsilon",
    "winding_point_normals_epsilon",
    "payload_mesh",
    "payload_triangles",
    "payload_point_normals",
]
