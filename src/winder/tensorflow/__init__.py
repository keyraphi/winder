"""TensorFlow bindings for differentiable winding numbers and payload fields.

Mirrors :mod:`winder.torch`. Float32 CUDA tensors; triangle indices uint32.
``D`` = per-primitive payload dimension. Gradients w.r.t. geometry, queries,
scalar or per-primitive ``(N,)`` ``epsilon``, ``epsilon_area_scale``, and
(payload) payload. Built on :func:`tf.custom_gradient` using direct zero-copy
DLPack interop (no PyTorch or CuPy required).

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
DipoleKernelType = Literal["gaussian", "compact"]
_STREAM = 0


def _validate_adjoint_method(method: str) -> str:
    if method not in ("auto", "reversed", "twostage"):
        raise ValueError(
            f"Unknown adjoint_method {method!r}. "
            "Expected one of: 'auto', 'reversed', 'twostage'."
        )
    return method


def _validate_dipole_kernel(kernel: str) -> str:
    if kernel not in ("gaussian", "compact"):
        raise ValueError(
            f"Unknown dipole_kernel {kernel!r}. "
            "Expected one of: 'gaussian', 'compact'."
        )
    return kernel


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


def _prepare_eps(e: tf.Tensor, eas: tf.Tensor, n_prims: int, dev: int):
    """Return ``(eps_arg, eps_grad_shape, is_per_prim, as_val)``."""
    as_val = _ev(eas)
    rank = len(e.shape)
    if rank == 0 or (rank == 1 and int(e.shape[0]) == 1 and n_prims != 1):
        return _ev(e), (1,), False, as_val
    if rank == 1 and int(e.shape[0]) == n_prims:
        if n_prims == 1 and as_val > 0.0 and _ev(e) == 0.0:
            return 0.0, (1,), False, as_val
        return _tf2dl(e, dev), (n_prims,), True, as_val
    # Let C++ raise a descriptive shape/device error.
    return _tf2dl(e, dev), (n_prims,), True, as_val


def _unpack_eps_grads(
    eps_g_tf: tf.Tensor,
    e: tf.Tensor,
    eas: tf.Tensor,
    is_per_prim: bool,
    as_val: float,
):
    if as_val > 0.0:
        return tf.zeros_like(e), tf.reshape(eps_g_tf[0], tf.shape(eas))
    grad_e = eps_g_tf if is_per_prim else tf.reshape(eps_g_tf[0], tf.shape(e))
    return grad_e, tf.zeros_like(eas)


# ===========================================================================
def winding_mesh(
    vertices,
    triangle_indices,
    queries,
    *,
    beta_forward=-1.0,
    beta_backward=-1.0,
    epsilon=0.0,
    epsilon_area_scale=0.0,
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
        bounding-box size); scalar ``<= 0`` disables, or a 1-D ``(N,)`` float32
        GPU tensor specifies a distinct non-negative regularization length per
        triangle (returning an ``(N,)`` gradient). Mutually exclusive with
        ``epsilon_area_scale > 0``. Use :func:`winder.relative_epsilon` to
        initialize a scalar from a bounding-box fraction. Default ``0.0``.
    epsilon_area_scale : float or tf.Tensor
        Zero-extra-memory area-derived per-triangle regularization scale ``c``
        setting ``eps_i = c * sqrt(A_i)`` on the fly, with exact chain-rule
        gradients into ``vertices`` and scalar gradient w.r.t.
        ``epsilon_area_scale``. Mutually exclusive with ``epsilon > 0`` or a
        per-primitive ``epsilon`` tensor. Default ``0.0`` (disabled).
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
    as0 = _f32(epsilon_area_scale)
    n_prims = int(i0.shape[0])
    m = mode
    bf = float(beta_forward)
    bb = float(beta_backward)
    sh = _STREAM

    @tf.custom_gradient
    def run(v, q, e, eas):
        dev = _tf_device_id(v)
        eps_arg, _, _, as_val = _prepare_eps(e, eas, n_prims, dev)
        _sync(dev)
        vt = _tf2dl(v, dev)
        qt = _tf2dl(q, dev)
        it = _tf2dl(i0, dev)
        out = _alloc((q.shape[0],), dev)
        if m == "fast":
            WindingField(vt, it, sh).evaluate(
                qt, out, bf, eps_arg, sh, epsilon_area_scale=as_val
            )
        else:
            brute_force_winding_numbers_mesh(
                vt, it, qt, out, eps_arg, sh, True, epsilon_area_scale=as_val
            )
        _sync(dev)
        out_tf = _buf2tf(out)

        def grad_fn(grad_output):
            g_tf = _f32(grad_output)
            g_dev = _tf_device_id(v)
            eps_b, eps_grad_shape, is_pp, as_b = _prepare_eps(e, eas, n_prims, g_dev)
            _sync(g_dev)
            g_t = _tf2dl(g_tf, g_dev)
            vt_b = _tf2dl(v, g_dev)
            qt_b = _tf2dl(q, g_dev)
            it_b = _tf2dl(i0, g_dev)
            grad_v = _alloc(tuple(v.shape), g_dev)
            grad_q = _alloc(tuple(q.shape), g_dev)
            eps_g = _alloc(eps_grad_shape, g_dev)
            if m == "fast":
                adj = WindingFieldAdjoint(qt_b, g_t, sh)
                adj.mesh_gradients(
                    vt_b, it_b, grad_v, eps_g, bb, eps_b, sh,
                    epsilon_area_scale=as_b,
                )
                wf = WindingField(vt_b, it_b, sh)
                wf.query_gradients(
                    g_t, qt_b, grad_q, bb, eps_b, sh, epsilon_area_scale=as_b
                )
            else:
                brute_force_winding_number_grad_wrt_geometry_mesh(
                    g_t, vt_b, it_b, qt_b, grad_v, eps_g, eps_b, sh, False,
                    epsilon_area_scale=as_b,
                )
                brute_force_winding_numbers_grad_wrt_queries_mesh(
                    g_t, vt_b, it_b, qt_b, grad_q, eps_b, sh,
                    epsilon_area_scale=as_b,
                )
            _sync(g_dev)
            grad_e, grad_as = _unpack_eps_grads(_buf2tf(eps_g), e, eas, is_pp, as_b)
            return (_buf2tf(grad_v), _buf2tf(grad_q), grad_e, grad_as)

        return out_tf, grad_fn

    return run(v0, q0, e0, as0)


def winding_triangles(
    triangles,
    queries,
    *,
    beta_forward=-1.0,
    beta_backward=-1.0,
    epsilon=0.0,
    epsilon_area_scale=0.0,
    mode="fast",
):
    r"""Differentiable scalar winding number for an explicit triangle soup.

    ``triangles`` ``(N,3,3)`` independent; ``queries`` ``(M,3)``. Returns
    ``(M,)``. Gradients wrt each triangle's 3 vertices independently,
    ``queries``, ``epsilon`` (scalar or ``(N,)``), and ``epsilon_area_scale``.
    See :func:`winding_mesh`.
    """
    t0 = _f32(triangles)
    q0 = _f32(queries)
    e0 = _f32(epsilon)
    as0 = _f32(epsilon_area_scale)
    n_prims = int(t0.shape[0])
    m = mode
    bf = float(beta_forward)
    bb = float(beta_backward)
    sh = _STREAM

    @tf.custom_gradient
    def run(t, q, e, eas):
        dev = _tf_device_id(t)
        eps_arg, _, _, as_val = _prepare_eps(e, eas, n_prims, dev)
        _sync(dev)
        tt = _tf2dl(t, dev)
        qt = _tf2dl(q, dev)
        out = _alloc((q.shape[0],), dev)
        if m == "fast":
            WindingField(tt, sh).evaluate(
                qt, out, bf, eps_arg, sh, epsilon_area_scale=as_val
            )
        else:
            brute_force_winding_numbers_triangle_soup(
                tt, qt, out, eps_arg, sh, True, epsilon_area_scale=as_val
            )
        _sync(dev)
        out_tf = _buf2tf(out)

        def grad_fn(g):
            g_tf = _f32(g)
            g_dev = _tf_device_id(t)
            eps_b, eps_grad_shape, is_pp, as_b = _prepare_eps(e, eas, n_prims, g_dev)
            _sync(g_dev)
            g_t = _tf2dl(g_tf, g_dev)
            tt_b = _tf2dl(t, g_dev)
            qt_b = _tf2dl(q, g_dev)
            grad_t = _alloc(tuple(t.shape), g_dev)
            grad_q = _alloc(tuple(q.shape), g_dev)
            eps_g = _alloc(eps_grad_shape, g_dev)
            if m == "fast":
                adj = WindingFieldAdjoint(qt_b, g_t, sh)
                adj.triangle_gradients(
                    tt_b, grad_t, eps_g, bb, eps_b, sh, epsilon_area_scale=as_b
                )
                wf = WindingField(tt_b, sh)
                wf.query_gradients(
                    g_t, qt_b, grad_q, bb, eps_b, sh, epsilon_area_scale=as_b
                )
            else:
                brute_force_winding_number_grad_wrt_geometry_triangle_soup(
                    g_t, tt_b, qt_b, grad_t, eps_g, eps_b, sh,
                    epsilon_area_scale=as_b,
                )
                brute_force_winding_numbers_grad_wrt_queries_triangle_soup(
                    g_t, tt_b, qt_b, grad_q, eps_b, sh, epsilon_area_scale=as_b
                )
            _sync(g_dev)
            grad_e, grad_as = _unpack_eps_grads(_buf2tf(eps_g), e, eas, is_pp, as_b)
            return (_buf2tf(grad_t), _buf2tf(grad_q), grad_e, grad_as)

        return out_tf, grad_fn

    return run(t0, q0, e0, as0)


def winding_point_normals(
    points,
    scaled_normals,
    queries,
    *,
    beta_forward=-1.0,
    beta_backward=-1.0,
    epsilon=0.0,
    epsilon_area_scale=0.0,
    mode="fast",
    adjoint_method: AdjointMethodType = "auto",
    exact_transpose: bool = False,
    dipole_kernel: DipoleKernelType = "gaussian",
):
    r"""Differentiable scalar winding number for an oriented point cloud.

    ``points``/``scaled_normals`` ``(N,3)``; scaled_normals area-scaled
    (direction=normal, magnitude=area). ``epsilon`` may be a scalar (``<= 0``
    disables) or a 1-D ``(N,)`` float32 GPU tensor; alternatively
    ``epsilon_area_scale > 0`` sets ``eps_i = c * sqrt(||n_i||)`` with exact
    chain-rule gradients into ``scaled_normals``.
    ``dipole_kernel`` selects ``"gaussian"`` (default, ``C^inf``, band ``R + 4*eps``)
    or ``"compact"`` (opt-in, ``C^2`` polynomial, band ``R + eps``, faster at
    moderate/large ``epsilon``).
    ``queries`` ``(M,3)``. Returns ``(M,)``. Gradients wrt points,
    scaled_normals, queries, epsilon, and epsilon_area_scale.
    ``adjoint_method`` selects ``"auto"``, ``"reversed"``, or ``"twostage"``.
    See :func:`winding_mesh`.
    """
    _validate_adjoint_method(adjoint_method)
    _validate_dipole_kernel(dipole_kernel)
    p0 = _f32(points)
    n0 = _f32(scaled_normals)
    q0 = _f32(queries)
    e0 = _f32(epsilon)
    as0 = _f32(epsilon_area_scale)
    n_prims = int(p0.shape[0])
    m = mode
    am = adjoint_method
    et = bool(exact_transpose)
    dk = dipole_kernel
    bf = float(beta_forward)
    bb = float(beta_backward)
    sh = _STREAM

    @tf.custom_gradient
    def run(p, n, q, e, eas):
        dev = _tf_device_id(p)
        eps_arg, _, _, as_val = _prepare_eps(e, eas, n_prims, dev)
        _sync(dev)
        pt = _tf2dl(p, dev)
        nt = _tf2dl(n, dev)
        qt = _tf2dl(q, dev)
        out = _alloc((q.shape[0],), dev)
        if m == "fast":
            WindingField(pt, nt, sh).evaluate(
                qt, out, bf, eps_arg, sh, epsilon_area_scale=as_val,
                dipole_kernel=dk,
            )
        else:
            brute_force_winding_numbers_point_normal(
                pt, nt, qt, out, eps_arg, sh, True, epsilon_area_scale=as_val,
                dipole_kernel=dk,
            )
        _sync(dev)
        out_tf = _buf2tf(out)

        def grad_fn(g):
            g_tf = _f32(g)
            g_dev = _tf_device_id(p)
            eps_b, eps_grad_shape, is_pp, as_b = _prepare_eps(e, eas, n_prims, g_dev)
            _sync(g_dev)
            g_t = _tf2dl(g_tf, g_dev)
            pt_b = _tf2dl(p, g_dev)
            nt_b = _tf2dl(n, g_dev)
            qt_b = _tf2dl(q, g_dev)
            both = _alloc((p.shape[0], 2, 3), g_dev)
            grad_q = _alloc(tuple(q.shape), g_dev)
            eps_g = _alloc(eps_grad_shape, g_dev)
            if m == "fast":
                wf = WindingField(pt_b, nt_b, sh)
                use_ts = am == "twostage" or (
                    am == "auto"
                    and _should_use_twostage_winding(
                        int(p.shape[0]), int(q.shape[0]), True
                    )
                )
                if use_ts:
                    wf.geometry_gradients(
                        g_t, qt_b, both, eps_g, bb, eps_b, sh, et,
                        epsilon_area_scale=as_b, dipole_kernel=dk,
                    )
                else:
                    adj = WindingFieldAdjoint(qt_b, g_t, sh)
                    adj.point_normal_gradients(
                        pt_b, nt_b, both, eps_g, bb, eps_b, sh, "reversed",
                        epsilon_area_scale=as_b, dipole_kernel=dk,
                    )
                wf.query_gradients(
                    g_t, qt_b, grad_q, bb, eps_b, sh, epsilon_area_scale=as_b,
                    dipole_kernel=dk,
                )
            else:
                brute_force_winding_number_grad_wrt_geometry_point_normal(
                    g_t, pt_b, nt_b, qt_b, both, eps_g, eps_b, sh,
                    epsilon_area_scale=as_b, dipole_kernel=dk,
                )
                brute_force_winding_numbers_grad_wrt_queries_point_normal(
                    g_t, pt_b, nt_b, qt_b, grad_q, eps_b, sh,
                    epsilon_area_scale=as_b, dipole_kernel=dk,
                )
            _sync(g_dev)
            both_tf = _buf2tf(both)
            grad_e, grad_as = _unpack_eps_grads(_buf2tf(eps_g), e, eas, is_pp, as_b)
            return (
                both_tf[:, 1, :],
                both_tf[:, 0, :],
                _buf2tf(grad_q),
                grad_e,
                grad_as,
            )

        return out_tf, grad_fn

    return run(p0, n0, q0, e0, as0)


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
    epsilon_area_scale=0.0,
    mode="fast",
    use_kahan=False,
):
    r"""Differentiable per-triangle payload field on an indexed triangle mesh.

    ``vertices`` ``(V,3)``; ``triangle_indices`` ``(N,3)`` uint32; ``payload``
    ``(N,D)`` per-triangle; ``queries`` ``(M,3)``. Returns ``(M,D)``.
    See :func:`winding_mesh` for ``epsilon`` / ``epsilon_area_scale``.
    ``use_kahan`` requests compensated summation.
    """
    v0 = _f32(vertices)
    i0 = tf.cast(triangle_indices, tf.uint32)
    p0 = _f32(payload)
    q0 = _f32(queries)
    e0 = _f32(epsilon)
    as0 = _f32(epsilon_area_scale)
    n_prims = int(i0.shape[0])
    m = mode
    bf = float(beta_forward)
    bb = float(beta_backward)
    kah = bool(use_kahan)
    sh = _STREAM

    @tf.custom_gradient
    def run(v, p, q, e, eas):
        d_dim = int(p.shape[1])
        dev = _tf_device_id(v)
        eps_arg, _, _, as_val = _prepare_eps(e, eas, n_prims, dev)
        _sync(dev)
        vt = _tf2dl(v, dev)
        pt = _tf2dl(p, dev)
        qt = _tf2dl(q, dev)
        it = _tf2dl(i0, dev)
        out = _alloc((q.shape[0], d_dim), dev)
        if m == "fast":
            PayloadField(vt, it, pt, sh).evaluate(
                qt, out, bf, eps_arg, sh, kah, epsilon_area_scale=as_val
            )
        else:
            brute_force_payload_field_mesh(
                vt, it, pt, qt, out, eps_arg, sh, kah, epsilon_area_scale=as_val
            )
        _sync(dev)
        out_tf = _buf2tf(out)

        def grad_fn(g):
            g_tf = _f32(g)
            g_dev = _tf_device_id(v)
            eps_b, eps_grad_shape, is_pp, as_b = _prepare_eps(e, eas, n_prims, g_dev)
            _sync(g_dev)
            g_t = _tf2dl(g_tf, g_dev)
            vt_b = _tf2dl(v, g_dev)
            pt_b = _tf2dl(p, g_dev)
            qt_b = _tf2dl(q, g_dev)
            it_b = _tf2dl(i0, g_dev)
            grad_v = _alloc(tuple(v.shape), g_dev)
            grad_p = _alloc(tuple(p.shape), g_dev)
            grad_q = _alloc(tuple(q.shape), g_dev)
            eps_g = _alloc(eps_grad_shape, g_dev)
            if m == "fast":
                adj = PayloadFieldAdjoint(qt_b, g_t, sh)
                adj.mesh_gradients(
                    vt_b, it_b, pt_b, grad_v, eps_g, bb, eps_b, sh, kah,
                    epsilon_area_scale=as_b,
                )
                adj.payload_gradients_mesh(
                    vt_b, it_b, grad_p, bb, eps_b, sh, kah,
                    epsilon_area_scale=as_b,
                )
                pf = PayloadField(vt_b, it_b, pt_b, sh)
                pf.query_gradients(
                    g_t, qt_b, grad_q, bb, eps_b, sh, kah,
                    epsilon_area_scale=as_b,
                )
            else:
                brute_force_payload_field_grad_wrt_geometry_mesh(
                    g_t, vt_b, it_b, pt_b, qt_b, grad_v, eps_g, eps_b, sh, kah,
                    epsilon_area_scale=as_b,
                )
                brute_force_payload_field_grad_wrt_payload_mesh(
                    g_t, vt_b, it_b, qt_b, grad_p, eps_b, sh, kah,
                    epsilon_area_scale=as_b,
                )
                brute_force_payload_field_grad_wrt_queries_mesh(
                    g_t, vt_b, it_b, pt_b, qt_b, grad_q, eps_b, sh, kah,
                    epsilon_area_scale=as_b,
                )
            _sync(g_dev)
            grad_e, grad_as = _unpack_eps_grads(_buf2tf(eps_g), e, eas, is_pp, as_b)
            return (
                _buf2tf(grad_v),
                _buf2tf(grad_p),
                _buf2tf(grad_q),
                grad_e,
                grad_as,
            )

        return out_tf, grad_fn

    return run(v0, p0, q0, e0, as0)


def payload_triangles(
    triangles,
    payload,
    queries,
    *,
    beta_forward=-1.0,
    beta_backward=-1.0,
    epsilon=0.0,
    epsilon_area_scale=0.0,
    mode="fast",
    use_kahan=False,
):
    r"""Differentiable per-triangle payload field on an explicit triangle soup.

    ``triangles`` ``(N,3,3)``; ``payload`` ``(N,D)``; ``queries`` ``(M,3)``.
    Returns ``(M,D)``. Gradients wrt triangle vertices (independently),
    payload, queries, epsilon, and epsilon_area_scale. See :func:`payload_mesh`.
    """
    t0 = _f32(triangles)
    p0 = _f32(payload)
    q0 = _f32(queries)
    e0 = _f32(epsilon)
    as0 = _f32(epsilon_area_scale)
    n_prims = int(t0.shape[0])
    m = mode
    bf = float(beta_forward)
    bb = float(beta_backward)
    kah = bool(use_kahan)
    sh = _STREAM

    @tf.custom_gradient
    def run(t, p, q, e, eas):
        d_dim = int(p.shape[1])
        dev = _tf_device_id(t)
        eps_arg, _, _, as_val = _prepare_eps(e, eas, n_prims, dev)
        _sync(dev)
        tt = _tf2dl(t, dev)
        pt = _tf2dl(p, dev)
        qt = _tf2dl(q, dev)
        out = _alloc((q.shape[0], d_dim), dev)
        if m == "fast":
            PayloadField(tt, pt, sh).evaluate(
                qt, out, bf, eps_arg, sh, kah, epsilon_area_scale=as_val
            )
        else:
            brute_force_payload_field_triangle_soup(
                tt, pt, qt, out, eps_arg, sh, kah, epsilon_area_scale=as_val
            )
        _sync(dev)
        out_tf = _buf2tf(out)

        def grad_fn(g):
            g_tf = _f32(g)
            g_dev = _tf_device_id(t)
            eps_b, eps_grad_shape, is_pp, as_b = _prepare_eps(e, eas, n_prims, g_dev)
            _sync(g_dev)
            g_t = _tf2dl(g_tf, g_dev)
            tt_b = _tf2dl(t, g_dev)
            pt_b = _tf2dl(p, g_dev)
            qt_b = _tf2dl(q, g_dev)
            grad_t = _alloc(tuple(t.shape), g_dev)
            grad_p = _alloc(tuple(p.shape), g_dev)
            grad_q = _alloc(tuple(q.shape), g_dev)
            eps_g = _alloc(eps_grad_shape, g_dev)
            if m == "fast":
                adj = PayloadFieldAdjoint(qt_b, g_t, sh)
                adj.triangle_gradients(
                    tt_b, pt_b, grad_t, eps_g, bb, eps_b, sh, kah,
                    epsilon_area_scale=as_b,
                )
                adj.payload_gradients_triangle(
                    tt_b, grad_p, bb, eps_b, sh, kah, epsilon_area_scale=as_b
                )
                pf = PayloadField(tt_b, pt_b, sh)
                pf.query_gradients(
                    g_t, qt_b, grad_q, bb, eps_b, sh, kah,
                    epsilon_area_scale=as_b,
                )
            else:
                brute_force_payload_field_grad_wrt_geometry_triangle_soup(
                    g_t, tt_b, pt_b, qt_b, grad_t, eps_g, eps_b, sh, kah,
                    epsilon_area_scale=as_b,
                )
                brute_force_payload_field_grad_wrt_payload_triangle_soup(
                    g_t, tt_b, qt_b, grad_p, eps_b, sh, kah,
                    epsilon_area_scale=as_b,
                )
                brute_force_payload_field_grad_wrt_queries_triangle_soup(
                    g_t, tt_b, pt_b, qt_b, grad_q, eps_b, sh, kah,
                    epsilon_area_scale=as_b,
                )
            _sync(g_dev)
            grad_e, grad_as = _unpack_eps_grads(_buf2tf(eps_g), e, eas, is_pp, as_b)
            return (
                _buf2tf(grad_t),
                _buf2tf(grad_p),
                _buf2tf(grad_q),
                grad_e,
                grad_as,
            )

        return out_tf, grad_fn

    return run(t0, p0, q0, e0, as0)


def payload_point_normals(
    points,
    scaled_normals,
    payload,
    queries,
    *,
    beta_forward=-1.0,
    beta_backward=-1.0,
    epsilon=0.0,
    epsilon_area_scale=0.0,
    mode="fast",
    use_kahan=False,
    adjoint_method: AdjointMethodType = "auto",
    dipole_kernel: DipoleKernelType = "gaussian",
):
    r"""Differentiable per-primitive payload field on an oriented point cloud.

    ``points``/``scaled_normals`` ``(N,3)``; ``payload`` ``(N,D)``; ``queries``
    ``(M,3)``. Returns ``(M,D)``. Gradients wrt points, scaled_normals,
    payload, queries, epsilon, and epsilon_area_scale.
    ``adjoint_method`` selects ``"auto"``, ``"reversed"``, or ``"twostage"``
    (for ``dL/dpayload``, ``D <= 8``). ``dipole_kernel`` selects ``"gaussian"``
    or ``"compact"``. See :func:`payload_mesh` and :func:`winding_point_normals`.
    """
    _validate_adjoint_method(adjoint_method)
    _validate_dipole_kernel(dipole_kernel)
    p0 = _f32(points)
    n0 = _f32(scaled_normals)
    pl0 = _f32(payload)
    q0 = _f32(queries)
    e0 = _f32(epsilon)
    as0 = _f32(epsilon_area_scale)
    n_prims = int(p0.shape[0])
    m = mode
    am = adjoint_method
    dk = dipole_kernel
    bf = float(beta_forward)
    bb = float(beta_backward)
    kah = bool(use_kahan)
    sh = _STREAM

    @tf.custom_gradient
    def run(p, n, pl, q, e, eas):
        d_dim = int(pl.shape[1])
        dev = _tf_device_id(p)
        eps_arg, _, _, as_val = _prepare_eps(e, eas, n_prims, dev)
        _sync(dev)
        pt = _tf2dl(p, dev)
        nt = _tf2dl(n, dev)
        plt = _tf2dl(pl, dev)
        qt = _tf2dl(q, dev)
        out = _alloc((q.shape[0], d_dim), dev)
        if m == "fast":
            PayloadField(pt, nt, plt, sh).evaluate(
                qt, out, bf, eps_arg, sh, kah, epsilon_area_scale=as_val,
                dipole_kernel=dk,
            )
        else:
            brute_force_payload_field_point_normal(
                pt, nt, plt, qt, out, eps_arg, sh, kah,
                epsilon_area_scale=as_val, dipole_kernel=dk,
            )
        _sync(dev)
        out_tf = _buf2tf(out)

        def grad_fn(g):
            g_tf = _f32(g)
            g_dev = _tf_device_id(p)
            eps_b, eps_grad_shape, is_pp, as_b = _prepare_eps(e, eas, n_prims, g_dev)
            _sync(g_dev)
            g_t = _tf2dl(g_tf, g_dev)
            pt_b = _tf2dl(p, g_dev)
            nt_b = _tf2dl(n, g_dev)
            plt_b = _tf2dl(pl, g_dev)
            qt_b = _tf2dl(q, g_dev)
            both = _alloc((p.shape[0], 2, 3), g_dev)
            grad_pl = _alloc(tuple(pl.shape), g_dev)
            grad_q = _alloc(tuple(q.shape), g_dev)
            eps_g = _alloc(eps_grad_shape, g_dev)
            if m == "fast":
                adj = PayloadFieldAdjoint(qt_b, g_t, sh)
                adj.point_normal_gradients(
                    pt_b, nt_b, plt_b, both, eps_g, bb, eps_b, sh, kah,
                    epsilon_area_scale=as_b, dipole_kernel=dk,
                )
                pf = PayloadField(pt_b, nt_b, plt_b, sh)
                use_ts = am == "twostage" or (
                    am == "auto"
                    and _should_use_twostage_payload(
                        int(p.shape[0]), int(q.shape[0]), d_dim, True
                    )
                )
                if use_ts:
                    pf.payload_gradients(
                        g_t, qt_b, grad_pl, bb, eps_b, sh,
                        epsilon_area_scale=as_b, dipole_kernel=dk,
                    )
                else:
                    adj.payload_gradients_point_normal(
                        pt_b, nt_b, grad_pl, bb, eps_b, sh, kah, "reversed",
                        epsilon_area_scale=as_b, dipole_kernel=dk,
                    )
                pf.query_gradients(
                    g_t, qt_b, grad_q, bb, eps_b, sh, kah,
                    epsilon_area_scale=as_b, dipole_kernel=dk,
                )
            else:
                brute_force_payload_field_grad_wrt_geometry_point_normal(
                    g_t, pt_b, nt_b, plt_b, qt_b, both, eps_g, eps_b, sh, kah,
                    epsilon_area_scale=as_b, dipole_kernel=dk,
                )
                brute_force_payload_field_grad_wrt_payload_point_normal(
                    g_t, pt_b, nt_b, qt_b, grad_pl, eps_b, sh, kah,
                    epsilon_area_scale=as_b, dipole_kernel=dk,
                )
                brute_force_payload_field_grad_wrt_queries_point_normal(
                    g_t, pt_b, nt_b, plt_b, qt_b, grad_q, eps_b, sh, kah,
                    epsilon_area_scale=as_b, dipole_kernel=dk,
                )
            _sync(g_dev)
            both_tf = _buf2tf(both)
            grad_e, grad_as = _unpack_eps_grads(_buf2tf(eps_g), e, eas, is_pp, as_b)
            return (
                both_tf[:, 1, :],
                both_tf[:, 0, :],
                _buf2tf(grad_pl),
                _buf2tf(grad_q),
                grad_e,
                grad_as,
            )

        return out_tf, grad_fn

    return run(p0, n0, pl0, q0, e0, as0)


# ===========================================================================
def winding_mesh_epsilon(
    vertices,
    triangle_indices,
    queries,
    grad_output,
    *,
    beta=-1.0,
    epsilon=0.0,
    epsilon_area_scale=0.0,
    mode="fast",
):
    r"""Gradient w.r.t. ``epsilon`` (or ``epsilon_area_scale``) ONLY for an indexed triangle mesh.

    Returns a scalar for scalar ``epsilon`` / ``epsilon_area_scale > 0`` or an
    ``(N,)`` tensor for per-triangle ``epsilon``.
    """
    v = _f32(vertices)
    i = tf.cast(triangle_indices, tf.uint32)
    q = _f32(queries)
    g = _f32(grad_output)
    e = _f32(epsilon)
    eas = _f32(epsilon_area_scale)
    b = float(beta)
    sh = _STREAM
    dev = _tf_device_id(v)
    eps_arg, eps_grad_shape, is_pp, as_val = _prepare_eps(e, eas, int(i.shape[0]), dev)
    _sync(dev)
    vt = _tf2dl(v, dev)
    it = _tf2dl(i, dev)
    qt = _tf2dl(q, dev)
    g_t = _tf2dl(g, dev)
    eps = _alloc(eps_grad_shape, dev)
    if mode == "fast":
        adj = WindingFieldAdjoint(qt, g_t, sh)
        adj.mesh_epsilon_gradient(
            vt, it, eps, b, eps_arg, sh, epsilon_area_scale=as_val
        )
    else:
        brute_force_winding_number_grad_wrt_epsilon_mesh(
            g_t, vt, it, qt, eps, eps_arg, sh, False, epsilon_area_scale=as_val
        )
    _sync(dev)
    res = _buf2tf(eps)
    return res if is_pp else res[0]


def winding_triangles_epsilon(
    triangles,
    queries,
    grad_output,
    *,
    beta=-1.0,
    epsilon=0.004,
    epsilon_area_scale=0.0,
    mode="fast",
):
    r"""Gradient w.r.t. ``epsilon`` (or ``epsilon_area_scale``) ONLY for an explicit triangle soup.

    Returns a scalar for scalar ``epsilon`` / ``epsilon_area_scale > 0`` or an
    ``(N,)`` tensor for per-triangle ``epsilon``.
    """
    t = _f32(triangles)
    q = _f32(queries)
    g = _f32(grad_output)
    e = _f32(epsilon)
    eas = _f32(epsilon_area_scale)
    b = float(beta)
    sh = _STREAM
    dev = _tf_device_id(t)
    eps_arg, eps_grad_shape, is_pp, as_val = _prepare_eps(e, eas, int(t.shape[0]), dev)
    _sync(dev)
    tt = _tf2dl(t, dev)
    qt = _tf2dl(q, dev)
    g_t = _tf2dl(g, dev)
    eps = _alloc(eps_grad_shape, dev)
    if mode == "fast":
        adj = WindingFieldAdjoint(qt, g_t, sh)
        adj.triangle_epsilon_gradient(
            tt, eps, b, eps_arg, sh, epsilon_area_scale=as_val
        )
    else:
        brute_force_winding_number_grad_wrt_epsilon_triangle_soup(
            g_t, tt, qt, eps, eps_arg, sh, False, epsilon_area_scale=as_val
        )
    _sync(dev)
    res = _buf2tf(eps)
    return res if is_pp else res[0]


def winding_point_normals_epsilon(
    points,
    scaled_normals,
    queries,
    grad_output,
    *,
    beta=-1.0,
    epsilon=0.0,
    epsilon_area_scale=0.0,
    mode="fast",
    dipole_kernel: DipoleKernelType = "gaussian",
):
    r"""Gradient w.r.t. ``epsilon`` (or ``epsilon_area_scale``) ONLY for an oriented point cloud.

    Returns a scalar for scalar ``epsilon`` / ``epsilon_area_scale > 0`` or an
    ``(N,)`` tensor for per-point ``epsilon``.
    """
    _validate_dipole_kernel(dipole_kernel)
    p = _f32(points)
    n = _f32(scaled_normals)
    q = _f32(queries)
    g = _f32(grad_output)
    e = _f32(epsilon)
    eas = _f32(epsilon_area_scale)
    b = float(beta)
    sh = _STREAM
    dev = _tf_device_id(p)
    eps_arg, eps_grad_shape, is_pp, as_val = _prepare_eps(e, eas, int(p.shape[0]), dev)
    _sync(dev)
    pt = _tf2dl(p, dev)
    nt = _tf2dl(n, dev)
    qt = _tf2dl(q, dev)
    g_t = _tf2dl(g, dev)
    eps = _alloc(eps_grad_shape, dev)
    if mode == "fast":
        adj = WindingFieldAdjoint(qt, g_t, sh)
        adj.point_normal_epsilon_gradient(
            pt, nt, eps, b, eps_arg, sh, epsilon_area_scale=as_val,
            dipole_kernel=dipole_kernel,
        )
    else:
        brute_force_winding_number_grad_wrt_epsilon_point_normal(
            g_t, pt, nt, qt, eps, eps_arg, sh, False,
            epsilon_area_scale=as_val, dipole_kernel=dipole_kernel,
        )
    _sync(dev)
    res = _buf2tf(eps)
    return res if is_pp else res[0]


__all__ = [
    "AdjointMethodType",
    "DipoleKernelType",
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
