"""JAX bindings for differentiable winding numbers and payload fields.

Mirrors :mod:`winder.torch`. Float32 CUDA arrays; triangle indices uint32.
``D`` = per-primitive payload dimension. Gradients w.r.t. geometry, queries,
scalar ``epsilon``, and (payload) payload. Built on :func:`jax.custom_vjp`
using direct zero-copy DLPack interop (no CuPy or PyTorch required).

Scalar ``winding_*`` output ``(M,)``; ``payload_*`` output ``(M, D)``.
``mode="fast"`` (BVH) or ``"brute_force"``. ``beta`` Barnes-Hut accuracy
(``-1`` library default); ``epsilon`` regularization.

Optimization::

    def loss_fn(v, eps):
        return jnp.square(winding_mesh(v, faces, queries, epsilon=eps)).mean()
    g = jax.grad(loss_fn, argnums=(0, 1))(verts, eps)   # grads wrt any diff arg
"""

from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp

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


def _f32(x) -> jnp.ndarray:
    return jnp.asarray(x, dtype=jnp.float32)


def _u32(x) -> jnp.ndarray:
    return jnp.asarray(x, dtype=jnp.uint32)


def _jax_device_id(x: jnp.ndarray) -> int:
    dev_type, dev_id = x.__dlpack_device__()
    if int(dev_type) != 2:  # kDLCUDA
        raise ValueError(
            f"winder.jax requires CUDA GPU arrays, got DLPack device ({dev_type}, {dev_id})."
        )
    return int(dev_id)


def _alloc(shape: tuple[int, ...], dev: int):
    return _empty_cuda([int(s) for s in shape], dev, True)


def _buf2j(buf) -> jnp.ndarray:
    return jax.dlpack.from_dlpack(buf)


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
    vertices : jax.Array
        ``(V, 3)`` float32 shared vertices on GPU.
    triangle_indices : jax.Array
        ``(N, 3)`` uint32 triangle indices on GPU, counter-clockwise.
    queries : jax.Array
        ``(M, 3)`` float32 evaluation positions on GPU.
    beta_forward, beta_backward : float
        Barnes-Hut opening parameter (Barill et al. convention:
        ``dist > max(beta * R, R + reg_band)`` where ``reg_band = eps`` for
        meshes/triangles and ``4 * eps`` for Gaussian dipoles; ``beta > 1`` required for
        convergence; larger=slower+more precise; ``-1``=calibrated library
        default). Default ``-1.0``.
    epsilon : float
        Regularization length in world-space units (independent of scene
        bounding-box size); ``<= 0`` disables. Use
        :func:`winder.relative_epsilon` to initialize from a bounding-box
        fraction. Default ``0.0``.
    mode : {"fast", "brute_force"}
        BVH accelerated or exact. Default ``"fast"``.

    Returns
    -------
    jax.Array
        ``(M,)`` float32 winding numbers (~1 inside, ~0 outside).
    """
    v0 = _f32(vertices)
    i0 = _u32(triangle_indices)
    q0 = _f32(queries)
    e0 = _f32(epsilon)
    m = mode
    bf = float(beta_forward)
    bb = float(beta_backward)
    sh = _STREAM

    @jax.custom_vjp
    def run(v, q, e):
        eps_val = float(e)
        dev = _jax_device_id(v)
        jax.block_until_ready((v, i0, q))
        _sync(dev)
        out = _alloc((q.shape[0],), dev)
        if m == "fast":
            WindingField(v, i0, sh).evaluate(q, out, bf, eps_val, sh)
        else:
            brute_force_winding_numbers_mesh(v, i0, q, out, eps_val, sh, True)
        _sync(dev)
        return _buf2j(out)

    def fwd(v, q, e):
        return run(v, q, e), (v, q, e)

    def bwd(res, g):
        v, q, e = res
        g_j = _f32(g)
        eps_val = float(e)
        dev = _jax_device_id(v)
        jax.block_until_ready((v, i0, q, g_j))
        _sync(dev)
        grad_v = _alloc(tuple(v.shape), dev)
        grad_q = _alloc(tuple(q.shape), dev)
        eps_g = _alloc((1,), dev)
        if m == "fast":
            adj = WindingFieldAdjoint(q, g_j, sh)
            adj.mesh_gradients(v, i0, grad_v, eps_g, bb, eps_val, sh)
            wf = WindingField(v, i0, sh)
            wf.query_gradients(g_j, q, grad_q, bb, eps_val, sh)
        else:
            brute_force_winding_number_grad_wrt_geometry_mesh(
                g_j, v, i0, q, grad_v, eps_g, eps_val, sh, False
            )
            brute_force_winding_numbers_grad_wrt_queries_mesh(
                g_j, v, i0, q, grad_q, eps_val, sh
            )
        _sync(dev)
        return (_buf2j(grad_v), _buf2j(grad_q), _buf2j(eps_g)[0])

    run.defvjp(fwd, bwd)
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

    ``triangles`` ``(N,3,3)`` independent per-triangle vertices; no shared
    connectivity; ``queries`` ``(M,3)``. Returns ``(M,)``. Gradients wrt each
    triangle's 3 vertices independently, ``queries``, ``epsilon``.
    See :func:`winding_mesh`.
    """
    t0 = _f32(triangles)
    q0 = _f32(queries)
    e0 = _f32(epsilon)
    m = mode
    bf = float(beta_forward)
    bb = float(beta_backward)
    sh = _STREAM

    @jax.custom_vjp
    def run(t, q, e):
        ev = float(e)
        dev = _jax_device_id(t)
        jax.block_until_ready((t, q))
        _sync(dev)
        out = _alloc((q.shape[0],), dev)
        if m == "fast":
            WindingField(t, sh).evaluate(q, out, bf, ev, sh)
        else:
            brute_force_winding_numbers_triangle_soup(t, q, out, ev, sh, True)
        _sync(dev)
        return _buf2j(out)

    def fwd(t, q, e):
        return run(t, q, e), (t, q, e)

    def bwd(res, g):
        t, q, e = res
        g_j = _f32(g)
        ev = float(e)
        dev = _jax_device_id(t)
        jax.block_until_ready((t, q, g_j))
        _sync(dev)
        grad_t = _alloc(tuple(t.shape), dev)
        grad_q = _alloc(tuple(q.shape), dev)
        eps_g = _alloc((1,), dev)
        if m == "fast":
            adj = WindingFieldAdjoint(q, g_j, sh)
            adj.triangle_gradients(t, grad_t, eps_g, bb, ev, sh)
            wf = WindingField(t, sh)
            wf.query_gradients(g_j, q, grad_q, bb, ev, sh)
        else:
            brute_force_winding_number_grad_wrt_geometry_triangle_soup(
                g_j, t, q, grad_t, eps_g, ev, sh
            )
            brute_force_winding_numbers_grad_wrt_queries_triangle_soup(
                g_j, t, q, grad_q, ev, sh
            )
        _sync(dev)
        return (_buf2j(grad_t), _buf2j(grad_q), _buf2j(eps_g)[0])

    run.defvjp(fwd, bwd)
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

    @jax.custom_vjp
    def run(p, n, q, e):
        ev = float(e)
        dev = _jax_device_id(p)
        jax.block_until_ready((p, n, q))
        _sync(dev)
        out = _alloc((q.shape[0],), dev)
        if m == "fast":
            WindingField(p, n, sh).evaluate(q, out, bf, ev, sh)
        else:
            brute_force_winding_numbers_point_normal(p, n, q, out, ev, sh, True)
        _sync(dev)
        return _buf2j(out)

    def fwd(p, n, q, e):
        return run(p, n, q, e), (p, n, q, e)

    def bwd(res, g):
        p, n, q, e = res
        g_j = _f32(g)
        ev = float(e)
        num = int(p.shape[0])
        dev = _jax_device_id(p)
        jax.block_until_ready((p, n, q, g_j))
        _sync(dev)
        both = _alloc((num, 2, 3), dev)
        grad_q = _alloc(tuple(q.shape), dev)
        eps_g = _alloc((1,), dev)
        if m == "fast":
            wf = WindingField(p, n, sh)
            use_ts = am == "twostage" or (
                am == "auto"
                and _should_use_twostage_winding(num, int(q.shape[0]), True)
            )
            if use_ts:
                wf.geometry_gradients(g_j, q, both, eps_g, bb, ev, sh, et)
            else:
                adj = WindingFieldAdjoint(q, g_j, sh)
                adj.point_normal_gradients(p, n, both, eps_g, bb, ev, sh, "reversed")
            wf.query_gradients(g_j, q, grad_q, bb, ev, sh)
        else:
            brute_force_winding_number_grad_wrt_geometry_point_normal(
                g_j, p, n, q, both, eps_g, ev, sh
            )
            brute_force_winding_numbers_grad_wrt_queries_point_normal(
                g_j, p, n, q, grad_q, ev, sh
            )
        _sync(dev)
        both_j = _buf2j(both)
        return (both_j[:, 1, :], both_j[:, 0, :], _buf2j(grad_q), _buf2j(eps_g)[0])

    run.defvjp(fwd, bwd)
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
    i0 = _u32(triangle_indices)
    p0 = _f32(payload)
    q0 = _f32(queries)
    e0 = _f32(epsilon)
    m = mode
    bf = float(beta_forward)
    bb = float(beta_backward)
    kah = bool(use_kahan)
    sh = _STREAM

    @jax.custom_vjp
    def run(v, p, q, e):
        d_dim = int(p.shape[1])
        ev = float(e)
        dev = _jax_device_id(v)
        jax.block_until_ready((v, i0, p, q))
        _sync(dev)
        out = _alloc((q.shape[0], d_dim), dev)
        if m == "fast":
            PayloadField(v, i0, p, sh).evaluate(q, out, bf, ev, sh, kah)
        else:
            brute_force_payload_field_mesh(v, i0, p, q, out, ev, sh, kah)
        _sync(dev)
        return _buf2j(out)

    def fwd(v, p, q, e):
        return run(v, p, q, e), (v, p, q, e)

    def bwd(res, g):
        v, p, q, e = res
        g_j = _f32(g)
        ev = float(e)
        dev = _jax_device_id(v)
        jax.block_until_ready((v, i0, p, q, g_j))
        _sync(dev)
        grad_v = _alloc(tuple(v.shape), dev)
        grad_p = _alloc(tuple(p.shape), dev)
        grad_q = _alloc(tuple(q.shape), dev)
        eps_g = _alloc((1,), dev)
        if m == "fast":
            adj = PayloadFieldAdjoint(q, g_j, sh)
            adj.mesh_gradients(v, i0, p, grad_v, eps_g, bb, ev, sh, kah)
            adj.payload_gradients_mesh(v, i0, grad_p, bb, ev, sh, kah)
            pf = PayloadField(v, i0, p, sh)
            pf.query_gradients(g_j, q, grad_q, bb, ev, sh, kah)
        else:
            brute_force_payload_field_grad_wrt_geometry_mesh(
                g_j, v, i0, p, q, grad_v, eps_g, ev, sh, kah
            )
            brute_force_payload_field_grad_wrt_payload_mesh(
                g_j, v, i0, q, grad_p, ev, sh, kah
            )
            brute_force_payload_field_grad_wrt_queries_mesh(
                g_j, v, i0, p, q, grad_q, ev, sh, kah
            )
        _sync(dev)
        return (_buf2j(grad_v), _buf2j(grad_p), _buf2j(grad_q), _buf2j(eps_g)[0])

    run.defvjp(fwd, bwd)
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

    @jax.custom_vjp
    def run(t, p, q, e):
        d_dim = int(p.shape[1])
        ev = float(e)
        dev = _jax_device_id(t)
        jax.block_until_ready((t, p, q))
        _sync(dev)
        out = _alloc((q.shape[0], d_dim), dev)
        if m == "fast":
            PayloadField(t, p, sh).evaluate(q, out, bf, ev, sh, kah)
        else:
            brute_force_payload_field_triangle_soup(t, p, q, out, ev, sh, kah)
        _sync(dev)
        return _buf2j(out)

    def fwd(t, p, q, e):
        return run(t, p, q, e), (t, p, q, e)

    def bwd(res, g):
        t, p, q, e = res
        g_j = _f32(g)
        ev = float(e)
        dev = _jax_device_id(t)
        jax.block_until_ready((t, p, q, g_j))
        _sync(dev)
        grad_t = _alloc(tuple(t.shape), dev)
        grad_p = _alloc(tuple(p.shape), dev)
        grad_q = _alloc(tuple(q.shape), dev)
        eps_g = _alloc((1,), dev)
        if m == "fast":
            adj = PayloadFieldAdjoint(q, g_j, sh)
            adj.triangle_gradients(t, p, grad_t, eps_g, bb, ev, sh, kah)
            adj.payload_gradients_triangle(t, grad_p, bb, ev, sh, kah)
            pf = PayloadField(t, p, sh)
            pf.query_gradients(g_j, q, grad_q, bb, ev, sh, kah)
        else:
            brute_force_payload_field_grad_wrt_geometry_triangle_soup(
                g_j, t, p, q, grad_t, eps_g, ev, sh, kah
            )
            brute_force_payload_field_grad_wrt_payload_triangle_soup(
                g_j, t, q, grad_p, ev, sh, kah
            )
            brute_force_payload_field_grad_wrt_queries_triangle_soup(
                g_j, t, p, q, grad_q, ev, sh, kah
            )
        _sync(dev)
        return (_buf2j(grad_t), _buf2j(grad_p), _buf2j(grad_q), _buf2j(eps_g)[0])

    run.defvjp(fwd, bwd)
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

    @jax.custom_vjp
    def run(p, n, pl, q, e):
        d_dim = int(pl.shape[1])
        ev = float(e)
        dev = _jax_device_id(p)
        jax.block_until_ready((p, n, pl, q))
        _sync(dev)
        out = _alloc((q.shape[0], d_dim), dev)
        if m == "fast":
            PayloadField(p, n, pl, sh).evaluate(q, out, bf, ev, sh, kah)
        else:
            brute_force_payload_field_point_normal(p, n, pl, q, out, ev, sh, kah)
        _sync(dev)
        return _buf2j(out)

    def fwd(p, n, pl, q, e):
        return run(p, n, pl, q, e), (p, n, pl, q, e)

    def bwd(res, g):
        p, n, pl, q, e = res
        g_j = _f32(g)
        ev = float(e)
        num = int(p.shape[0])
        d_dim = int(pl.shape[1])
        dev = _jax_device_id(p)
        jax.block_until_ready((p, n, pl, q, g_j))
        _sync(dev)
        both = _alloc((num, 2, 3), dev)
        grad_payload = _alloc(tuple(pl.shape), dev)
        grad_q = _alloc(tuple(q.shape), dev)
        eps_g = _alloc((1,), dev)
        if m == "fast":
            adj = PayloadFieldAdjoint(q, g_j, sh)
            adj.point_normal_gradients(p, n, pl, both, eps_g, bb, ev, sh, kah)
            pf = PayloadField(p, n, pl, sh)
            use_ts = am == "twostage" or (
                am == "auto"
                and _should_use_twostage_payload(num, int(q.shape[0]), d_dim, True)
            )
            if use_ts:
                pf.payload_gradients(g_j, q, grad_payload, bb, ev, sh)
            else:
                adj.payload_gradients_point_normal(
                    p, n, grad_payload, bb, ev, sh, kah, "reversed"
                )
            pf.query_gradients(g_j, q, grad_q, bb, ev, sh, kah)
        else:
            brute_force_payload_field_grad_wrt_geometry_point_normal(
                g_j, p, n, pl, q, both, eps_g, ev, sh, kah
            )
            brute_force_payload_field_grad_wrt_payload_point_normal(
                g_j, p, n, q, grad_payload, ev, sh, kah
            )
            brute_force_payload_field_grad_wrt_queries_point_normal(
                g_j, p, n, pl, q, grad_q, ev, sh, kah
            )
        _sync(dev)
        both_j = _buf2j(both)
        return (
            both_j[:, 1, :],
            both_j[:, 0, :],
            _buf2j(grad_payload),
            _buf2j(grad_q),
            _buf2j(eps_g)[0],
        )

    run.defvjp(fwd, bwd)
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
    i = _u32(triangle_indices)
    q = _f32(queries)
    g = _f32(grad_output)
    ev = float(epsilon)
    b = float(beta)
    sh = _STREAM
    dev = _jax_device_id(v)
    jax.block_until_ready((v, i, q, g))
    _sync(dev)
    eps = _alloc((1,), dev)
    if mode == "fast":
        adj = WindingFieldAdjoint(q, g, sh)
        adj.mesh_epsilon_gradient(v, i, eps, b, ev, sh)
    else:
        brute_force_winding_number_grad_wrt_epsilon_mesh(g, v, i, q, eps, ev, sh, False)
    _sync(dev)
    return _buf2j(eps)[0]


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
    dev = _jax_device_id(t)
    jax.block_until_ready((t, q, g))
    _sync(dev)
    eps = _alloc((1,), dev)
    if mode == "fast":
        adj = WindingFieldAdjoint(q, g, sh)
        adj.triangle_epsilon_gradient(t, eps, b, ev, sh)
    else:
        brute_force_winding_number_grad_wrt_epsilon_triangle_soup(
            g, t, q, eps, ev, sh, False
        )
    _sync(dev)
    return _buf2j(eps)[0]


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
    dev = _jax_device_id(p)
    jax.block_until_ready((p, n, q, g))
    _sync(dev)
    eps = _alloc((1,), dev)
    if mode == "fast":
        adj = WindingFieldAdjoint(q, g, sh)
        adj.point_normal_epsilon_gradient(p, n, eps, b, ev, sh)
    else:
        brute_force_winding_number_grad_wrt_epsilon_point_normal(
            g, p, n, q, eps, ev, sh, False
        )
    _sync(dev)
    return _buf2j(eps)[0]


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
