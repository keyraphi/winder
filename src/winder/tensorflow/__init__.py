"""TensorFlow bindings for differentiable winding numbers and payload fields.

Mirrors :mod:`winder.torch`. Float32 CUDA tensors; triangle indices uint32.
``D`` = per-primitive payload dimension. Gradients w.r.t. geometry, queries,
scalar ``epsilon``, and (payload) payload. Built on :func:`tf.custom_gradient`
using direct zero-copy DLPack interop (no PyTorch or CuPy required).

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

from winder.winder_module import (  # type: ignore
    PayloadField,
    PayloadFieldAdjoint,
    WindingField,
    WindingFieldAdjoint,
    _cuda_synchronize,
    _empty_cuda,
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


def _tf_device_id(t: tf.Tensor) -> int:
    dev = getattr(t, "device", "") or ""
    if ":GPU:" in dev:
        return int(dev.rsplit(":", 1)[-1])
    raise ValueError(
        f"winder.tensorflow requires CUDA GPU tensors, got tensor on {dev!r}."
    )


class _TFDLPackView:
    """Zero-copy reusable DLPack view over a GPU tf.Tensor."""

    __slots__ = ("_t", "_dev")

    def __init__(self, t: tf.Tensor, dev: int):
        self._t = t
        self._dev = dev

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        return tf.experimental.dlpack.to_dlpack(self._t)

    def __dlpack_device__(self) -> tuple[int, int]:
        return (2, self._dev)


def _tf2dl(t: tf.Tensor, dev: int) -> _TFDLPackView:
    return _TFDLPackView(t, dev)


def _alloc(shape: tuple[int, ...], dev: int):
    return _empty_cuda([int(s) for s in shape], dev, True)


def _buf2tf(buf) -> tf.Tensor:
    return tf.experimental.dlpack.from_dlpack(buf.__dlpack__())


def _ev(e) -> float:
    try:
        return float(e.numpy().item() if hasattr(e, "numpy") else e)
    except Exception:
        return float(e)


def _sync(dev: int) -> None:
    _cuda_synchronize(dev)


# ===========================================================================
def winding_mesh(
    vertices,
    triangle_indices,
    queries,
    *,
    beta_forward=-1.0,
    beta_backward=-1.0,
    epsilon=0.0,
    mode="fast",
):
    r"""Differentiable scalar winding number for an indexed triangle mesh.

    Parameters
    ----------
    vertices : tf.Tensor
        ``(V, 3)`` float32 shared vertices on GPU.
    triangle_indices : tf.Tensor
        ``(N, 3)`` uint32 triangle indices on GPU, counter-clockwise.
    queries : tf.Tensor
        ``(M, 3)`` float32 evaluation positions on GPU.
    beta_forward, beta_backward : float
        Barnes-Hut opening parameter (Barill et al. convention:
        ``dist > max(beta * R, R + reg_band)`` where ``reg_band = eps`` for
        meshes/triangles and ``4 * eps`` for Gaussian dipoles; ``beta > 1`` required for
        convergence; ``-1`` = calibrated library default). Default ``-1.0``.
    epsilon : float or tf.Tensor
        Regularization length in world-space units (independent of scene
        bounding-box size); ``<= 0`` disables. Use
        :func:`winder.relative_epsilon` to initialize from a bounding-box
        fraction. Default ``0.0``. Gradient returned if ``epsilon`` is watched.
    mode : {"fast", "brute_force"}
        BVH accelerated or exact. Default ``"fast"``.

    Returns
    -------
    tf.Tensor
        ``(M,)`` float32 winding numbers (~1 inside, ~0 outside).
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
        dev = _tf_device_id(v)
        _sync(dev)
        vt = _tf2dl(v, dev)
        qt = _tf2dl(q, dev)
        it = _tf2dl(i0, dev)
        out = _alloc((q.shape[0],), dev)
        if m == "fast":
            WindingField(vt, it, sh).evaluate(qt, out, bf, ev, sh)
        else:
            brute_force_winding_numbers_mesh(vt, it, qt, out, ev, sh, True)
        _sync(dev)
        out_tf = _buf2tf(out)

        def grad_fn(grad_output):
            g_tf = _f32(grad_output)
            eps_val = _ev(e)
            g_dev = _tf_device_id(v)
            _sync(g_dev)
            g_t = _tf2dl(g_tf, g_dev)
            vt_b = _tf2dl(v, g_dev)
            qt_b = _tf2dl(q, g_dev)
            it_b = _tf2dl(i0, g_dev)
            grad_v = _alloc(tuple(v.shape), g_dev)
            grad_q = _alloc(tuple(q.shape), g_dev)
            eps_g = _alloc((1,), g_dev)
            if m == "fast":
                adj = WindingFieldAdjoint(qt_b, g_t, sh)
                adj.mesh_gradients(vt_b, it_b, grad_v, eps_g, bb, eps_val, sh)
                wf = WindingField(vt_b, it_b, sh)
                wf.query_gradients(g_t, qt_b, grad_q, bb, eps_val, sh)
            else:
                brute_force_winding_number_grad_wrt_geometry_mesh(
                    g_t, vt_b, it_b, qt_b, grad_v, eps_g, eps_val, sh, False
                )
                brute_force_winding_numbers_grad_wrt_queries_mesh(
                    g_t, vt_b, it_b, qt_b, grad_q, eps_val, sh
                )
            _sync(g_dev)
            return (_buf2tf(grad_v), _buf2tf(grad_q), _buf2tf(eps_g)[0])

        return out_tf, grad_fn

    return run(v0, q0, e0)


def winding_triangles(
    triangles,
    queries,
    *,
    beta_forward=-1.0,
    beta_backward=-1.0,
    epsilon=0.0,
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
        dev = _tf_device_id(t)
        _sync(dev)
        tt = _tf2dl(t, dev)
        qt = _tf2dl(q, dev)
        out = _alloc((q.shape[0],), dev)
        if m == "fast":
            WindingField(tt, sh).evaluate(qt, out, bf, ev, sh)
        else:
            brute_force_winding_numbers_triangle_soup(tt, qt, out, ev, sh, True)
        _sync(dev)
        out_tf = _buf2tf(out)

        def grad_fn(g):
            g_tf = _f32(g)
            ev_b = _ev(e)
            g_dev = _tf_device_id(t)
            _sync(g_dev)
            g_t = _tf2dl(g_tf, g_dev)
            tt_b = _tf2dl(t, g_dev)
            qt_b = _tf2dl(q, g_dev)
            grad_t = _alloc(tuple(t.shape), g_dev)
            grad_q = _alloc(tuple(q.shape), g_dev)
            eps_g = _alloc((1,), g_dev)
            if m == "fast":
                adj = WindingFieldAdjoint(qt_b, g_t, sh)
                adj.triangle_gradients(tt_b, grad_t, eps_g, bb, ev_b, sh)
                wf = WindingField(tt_b, sh)
                wf.query_gradients(g_t, qt_b, grad_q, bb, ev_b, sh)
            else:
                brute_force_winding_number_grad_wrt_geometry_triangle_soup(
                    g_t, tt_b, qt_b, grad_t, eps_g, ev_b, sh
                )
                brute_force_winding_numbers_grad_wrt_queries_triangle_soup(
                    g_t, tt_b, qt_b, grad_q, ev_b, sh
                )
            _sync(g_dev)
            return (_buf2tf(grad_t), _buf2tf(grad_q), _buf2tf(eps_g)[0])

        return out_tf, grad_fn

    return run(t0, q0, e0)


def winding_point_normals(
    points,
    scaled_normals,
    queries,
    *,
    beta_forward=-1.0,
    beta_backward=-1.0,
    epsilon=0.0,
    mode="fast",
    adjoint_method: AdjointMethodType = "auto",
    exact_transpose: bool = False,
):
    r"""Differentiable scalar winding number for an oriented point cloud.

    ``points``/``scaled_normals`` ``(N,3)``; scaled_normals area-scaled
    (direction=normal, magnitude=area). ``epsilon`` ``<0`` = library default.
    ``queries`` ``(M,3)``. Returns ``(M,)``. Gradients wrt points,
    scaled_normals, queries, epsilon.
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
        dev = _tf_device_id(p)
        _sync(dev)
        pt = _tf2dl(p, dev)
        nt = _tf2dl(n, dev)
        qt = _tf2dl(q, dev)
        out = _alloc((q.shape[0],), dev)
        if m == "fast":
            WindingField(pt, nt, sh).evaluate(qt, out, bf, ev, sh)
        else:
            brute_force_winding_numbers_point_normal(pt, nt, qt, out, ev, sh, True)
        _sync(dev)
        out_tf = _buf2tf(out)

        def grad_fn(g):
            g_tf = _f32(g)
            ev_b = _ev(e)
            g_dev = _tf_device_id(p)
            _sync(g_dev)
            g_t = _tf2dl(g_tf, g_dev)
            pt_b = _tf2dl(p, g_dev)
            nt_b = _tf2dl(n, g_dev)
            qt_b = _tf2dl(q, g_dev)
            both = _alloc((p.shape[0], 2, 3), g_dev)
            grad_q = _alloc(tuple(q.shape), g_dev)
            eps_g = _alloc((1,), g_dev)
            if m == "fast":
                wf = WindingField(pt_b, nt_b, sh)
                use_ts = am == "twostage" or (
                    am == "auto"
                    and _should_use_twostage_winding(
                        int(p.shape[0]), int(q.shape[0]), True
                    )
                )
                if use_ts:
                    wf.geometry_gradients(g_t, qt_b, both, eps_g, bb, ev_b, sh, et)
                else:
                    adj = WindingFieldAdjoint(qt_b, g_t, sh)
                    adj.point_normal_gradients(
                        pt_b, nt_b, both, eps_g, bb, ev_b, sh, "reversed"
                    )
                wf.query_gradients(g_t, qt_b, grad_q, bb, ev_b, sh)
            else:
                brute_force_winding_number_grad_wrt_geometry_point_normal(
                    g_t, pt_b, nt_b, qt_b, both, eps_g, ev_b, sh
                )
                brute_force_winding_numbers_grad_wrt_queries_point_normal(
                    g_t, pt_b, nt_b, qt_b, grad_q, ev_b, sh
                )
            _sync(g_dev)
            both_tf = _buf2tf(both)
            return (
                both_tf[:, 1, :],
                both_tf[:, 0, :],
                _buf2tf(grad_q),
                _buf2tf(eps_g)[0],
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
    epsilon=0.0,
    mode="fast",
    use_kahan=False,
):
    r"""Differentiable per-triangle payload field on an indexed triangle mesh.

    ``vertices`` ``(V,3)``; ``triangle_indices`` ``(N,3)`` uint32; ``payload``
    ``(N,D)`` per-triangle; ``queries`` ``(M,3)``. Returns ``(M,D)``.
    See :func:`winding_mesh`. ``use_kahan`` requests compensated summation.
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
        d_dim = int(p.shape[1])
        ev = _ev(e)
        dev = _tf_device_id(v)
        _sync(dev)
        vt = _tf2dl(v, dev)
        pt = _tf2dl(p, dev)
        qt = _tf2dl(q, dev)
        it = _tf2dl(i0, dev)
        out = _alloc((q.shape[0], d_dim), dev)
        if m == "fast":
            PayloadField(vt, it, pt, sh).evaluate(qt, out, bf, ev, sh, kah)
        else:
            brute_force_payload_field_mesh(vt, it, pt, qt, out, ev, sh, kah)
        _sync(dev)
        out_tf = _buf2tf(out)

        def grad_fn(g):
            g_tf = _f32(g)
            ev_b = _ev(e)
            g_dev = _tf_device_id(v)
            _sync(g_dev)
            g_t = _tf2dl(g_tf, g_dev)
            vt_b = _tf2dl(v, g_dev)
            pt_b = _tf2dl(p, g_dev)
            qt_b = _tf2dl(q, g_dev)
            it_b = _tf2dl(i0, g_dev)
            grad_v = _alloc(tuple(v.shape), g_dev)
            grad_p = _alloc(tuple(p.shape), g_dev)
            grad_q = _alloc(tuple(q.shape), g_dev)
            eps_g = _alloc((1,), g_dev)
            if m == "fast":
                adj = PayloadFieldAdjoint(qt_b, g_t, sh)
                adj.mesh_gradients(vt_b, it_b, pt_b, grad_v, eps_g, bb, ev_b, sh, kah)
                adj.payload_gradients_mesh(vt_b, it_b, grad_p, bb, ev_b, sh, kah)
                pf = PayloadField(vt_b, it_b, pt_b, sh)
                pf.query_gradients(g_t, qt_b, grad_q, bb, ev_b, sh, kah)
            else:
                brute_force_payload_field_grad_wrt_geometry_mesh(
                    g_t, vt_b, it_b, pt_b, qt_b, grad_v, eps_g, ev_b, sh, kah
                )
                brute_force_payload_field_grad_wrt_payload_mesh(
                    g_t, vt_b, it_b, qt_b, grad_p, ev_b, sh, kah
                )
                brute_force_payload_field_grad_wrt_queries_mesh(
                    g_t, vt_b, it_b, pt_b, qt_b, grad_q, ev_b, sh, kah
                )
            _sync(g_dev)
            return (
                _buf2tf(grad_v),
                _buf2tf(grad_p),
                _buf2tf(grad_q),
                _buf2tf(eps_g)[0],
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
    epsilon=0.0,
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
        d_dim = int(p.shape[1])
        ev = _ev(e)
        dev = _tf_device_id(t)
        _sync(dev)
        tt = _tf2dl(t, dev)
        pt = _tf2dl(p, dev)
        qt = _tf2dl(q, dev)
        out = _alloc((q.shape[0], d_dim), dev)
        if m == "fast":
            PayloadField(tt, pt, sh).evaluate(qt, out, bf, ev, sh, kah)
        else:
            brute_force_payload_field_triangle_soup(tt, pt, qt, out, ev, sh, kah)
        _sync(dev)
        out_tf = _buf2tf(out)

        def grad_fn(g):
            g_tf = _f32(g)
            ev_b = _ev(e)
            g_dev = _tf_device_id(t)
            _sync(g_dev)
            g_t = _tf2dl(g_tf, g_dev)
            tt_b = _tf2dl(t, g_dev)
            pt_b = _tf2dl(p, g_dev)
            qt_b = _tf2dl(q, g_dev)
            grad_t = _alloc(tuple(t.shape), g_dev)
            grad_p = _alloc(tuple(p.shape), g_dev)
            grad_q = _alloc(tuple(q.shape), g_dev)
            eps_g = _alloc((1,), g_dev)
            if m == "fast":
                adj = PayloadFieldAdjoint(qt_b, g_t, sh)
                adj.triangle_gradients(tt_b, pt_b, grad_t, eps_g, bb, ev_b, sh, kah)
                adj.payload_gradients_triangle(tt_b, grad_p, bb, ev_b, sh, kah)
                pf = PayloadField(tt_b, pt_b, sh)
                pf.query_gradients(g_t, qt_b, grad_q, bb, ev_b, sh, kah)
            else:
                brute_force_payload_field_grad_wrt_geometry_triangle_soup(
                    g_t, tt_b, pt_b, qt_b, grad_t, eps_g, ev_b, sh, kah
                )
                brute_force_payload_field_grad_wrt_payload_triangle_soup(
                    g_t, tt_b, qt_b, grad_p, ev_b, sh, kah
                )
                brute_force_payload_field_grad_wrt_queries_triangle_soup(
                    g_t, tt_b, pt_b, qt_b, grad_q, ev_b, sh, kah
                )
            _sync(g_dev)
            return (
                _buf2tf(grad_t),
                _buf2tf(grad_p),
                _buf2tf(grad_q),
                _buf2tf(eps_g)[0],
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
    epsilon=0.0,
    mode="fast",
    use_kahan=False,
    adjoint_method: AdjointMethodType = "auto",
):
    r"""Differentiable per-primitive payload field on an oriented point cloud.

    ``points``/``scaled_normals`` ``(N,3)``; ``payload`` ``(N,D)``; ``queries``
    ``(M,3)``. Returns ``(M,D)``. Gradients wrt points, scaled_normals,
    payload, queries, epsilon.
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
        d_dim = int(pl.shape[1])
        ev = _ev(e)
        dev = _tf_device_id(p)
        _sync(dev)
        pt = _tf2dl(p, dev)
        nt = _tf2dl(n, dev)
        plt = _tf2dl(pl, dev)
        qt = _tf2dl(q, dev)
        out = _alloc((q.shape[0], d_dim), dev)
        if m == "fast":
            PayloadField(pt, nt, plt, sh).evaluate(qt, out, bf, ev, sh, kah)
        else:
            brute_force_payload_field_point_normal(pt, nt, plt, qt, out, ev, sh, kah)
        _sync(dev)
        out_tf = _buf2tf(out)

        def grad_fn(g):
            g_tf = _f32(g)
            ev_b = _ev(e)
            g_dev = _tf_device_id(p)
            _sync(g_dev)
            g_t = _tf2dl(g_tf, g_dev)
            pt_b = _tf2dl(p, g_dev)
            nt_b = _tf2dl(n, g_dev)
            plt_b = _tf2dl(pl, g_dev)
            qt_b = _tf2dl(q, g_dev)
            both = _alloc((p.shape[0], 2, 3), g_dev)
            grad_pl = _alloc(tuple(pl.shape), g_dev)
            grad_q = _alloc(tuple(q.shape), g_dev)
            eps_g = _alloc((1,), g_dev)
            if m == "fast":
                adj = PayloadFieldAdjoint(qt_b, g_t, sh)
                adj.point_normal_gradients(
                    pt_b, nt_b, plt_b, both, eps_g, bb, ev_b, sh, kah
                )
                pf = PayloadField(pt_b, nt_b, plt_b, sh)
                use_ts = am == "twostage" or (
                    am == "auto"
                    and _should_use_twostage_payload(
                        int(p.shape[0]), int(q.shape[0]), d_dim, True
                    )
                )
                if use_ts:
                    pf.payload_gradients(g_t, qt_b, grad_pl, bb, ev_b, sh)
                else:
                    adj.payload_gradients_point_normal(
                        pt_b, nt_b, grad_pl, bb, ev_b, sh, kah, "reversed"
                    )
                pf.query_gradients(g_t, qt_b, grad_q, bb, ev_b, sh, kah)
            else:
                brute_force_payload_field_grad_wrt_geometry_point_normal(
                    g_t, pt_b, nt_b, plt_b, qt_b, both, eps_g, ev_b, sh, kah
                )
                brute_force_payload_field_grad_wrt_payload_point_normal(
                    g_t, pt_b, nt_b, qt_b, grad_pl, ev_b, sh, kah
                )
                brute_force_payload_field_grad_wrt_queries_point_normal(
                    g_t, pt_b, nt_b, plt_b, qt_b, grad_q, ev_b, sh, kah
                )
            _sync(g_dev)
            both_tf = _buf2tf(both)
            return (
                both_tf[:, 1, :],
                both_tf[:, 0, :],
                _buf2tf(grad_pl),
                _buf2tf(grad_q),
                _buf2tf(eps_g)[0],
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
    epsilon=0.0,
    mode="fast",
):
    r"""Gradient w.r.t. ``epsilon`` ONLY for an indexed triangle mesh. Returns scalar."""
    v = _f32(vertices)
    i = tf.cast(triangle_indices, tf.uint32)
    q = _f32(queries)
    g = _f32(grad_output)
    ev = float(epsilon)
    b = float(beta)
    sh = _STREAM
    dev = _tf_device_id(v)
    _sync(dev)
    vt = _tf2dl(v, dev)
    it = _tf2dl(i, dev)
    qt = _tf2dl(q, dev)
    g_t = _tf2dl(g, dev)
    eps = _alloc((1,), dev)
    if mode == "fast":
        adj = WindingFieldAdjoint(qt, g_t, sh)
        adj.mesh_epsilon_gradient(vt, it, eps, b, ev, sh)
    else:
        brute_force_winding_number_grad_wrt_epsilon_mesh(
            g_t, vt, it, qt, eps, ev, sh, False
        )
    _sync(dev)
    return _buf2tf(eps)[0]


def winding_triangles_epsilon(
    triangles, queries, grad_output, *, beta=-1.0, epsilon=0.004, mode="fast"
):
    r"""Gradient w.r.t. ``epsilon`` ONLY for an explicit triangle soup. Returns scalar."""
    t = _f32(triangles)
    q = _f32(queries)
    g = _f32(grad_output)
    ev = float(epsilon)
    b = float(beta)
    sh = _STREAM
    dev = _tf_device_id(t)
    _sync(dev)
    tt = _tf2dl(t, dev)
    qt = _tf2dl(q, dev)
    g_t = _tf2dl(g, dev)
    eps = _alloc((1,), dev)
    if mode == "fast":
        adj = WindingFieldAdjoint(qt, g_t, sh)
        adj.triangle_epsilon_gradient(tt, eps, b, ev, sh)
    else:
        brute_force_winding_number_grad_wrt_epsilon_triangle_soup(
            g_t, tt, qt, eps, ev, sh, False
        )
    _sync(dev)
    return _buf2tf(eps)[0]


def winding_point_normals_epsilon(
    points,
    scaled_normals,
    queries,
    grad_output,
    *,
    beta=-1.0,
    epsilon=0.0,
    mode="fast",
):
    r"""Gradient w.r.t. ``epsilon`` ONLY for an oriented point cloud. Returns scalar."""
    p = _f32(points)
    n = _f32(scaled_normals)
    q = _f32(queries)
    g = _f32(grad_output)
    ev = float(epsilon)
    b = float(beta)
    sh = _STREAM
    dev = _tf_device_id(p)
    _sync(dev)
    pt = _tf2dl(p, dev)
    nt = _tf2dl(n, dev)
    qt = _tf2dl(q, dev)
    g_t = _tf2dl(g, dev)
    eps = _alloc((1,), dev)
    if mode == "fast":
        adj = WindingFieldAdjoint(qt, g_t, sh)
        adj.point_normal_epsilon_gradient(pt, nt, eps, b, ev, sh)
    else:
        brute_force_winding_number_grad_wrt_epsilon_point_normal(
            g_t, pt, nt, qt, eps, ev, sh, False
        )
    _sync(dev)
    return _buf2tf(eps)[0]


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
