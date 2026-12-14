"""JAX bindings for differentiable winding numbers and payload fields.

Mirrors :mod:`winder.torch`. Float32 CUDA arrays; triangle indices uint32.
``D`` = per-primitive payload dimension. Gradients w.r.t. geometry, queries,
scalar ``epsilon``, and (payload) payload. Built on :func:`jax.custom_vjp`.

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

import cupy as cp
import jax
import jax.numpy as jnp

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


def _f32(x) -> jnp.ndarray:
    return jnp.asarray(x, dtype=jnp.float32)


def _out(shape) -> cp.ndarray:
    return cp.empty(shape, dtype=cp.float32)


def _sync(x=None):
    # `winder` CUDA calls are async; order completion before releasing inputs,
    # outputs, engine, stream + before returning. `_STREAM = 0`.
    try:
        cp.cuda.Stream.null.synchronize()
    except Exception:
        cp.cuda.Device().synchronize()
    if x is not None:
        return x


# --- interop bridge ---------------------------------------------------------
# `winder` needs caller-allocated, writable CUDA + takes CUDA inputs. JAX is
# functional + immutable + read-only DLPack; its `jnp` outputs can't back
# `winder`. `winder` itself allocates nothing + speaks DLPack, but *someone*
# must provide mutable CUDA memory.
#
# `winder.jax` uses **CuPy** (lightweight NumPy-like GPU + DLPack) as output/
# staging bridge, NOT torch:
#   JAX -> CuPy (read-only share) -> winder; winder writes CuPy output in
#   place on stream -> CuPy -> JAX.
# CuPy owns temporaries + output; `winder` doesn't; outputs returned to JAX;
# stream ordered + synchronized; sources + outputs + engine + stream stay alive
# until kernels returned. (Read-only JAX *inputs* don't need aliases for this
# bridge; JAX *outputs* still need mutable staging.)
def _j2cp(x):
    return cp.from_dlpack(x)


def _cp2j(x):
    return jax.dlpack.from_dlpack(x)


def _j2cp_u32(x):
    return _j2cp(x).astype(cp.uint32, copy=False)


def _cp_empty(shape, like=None):
    return cp.empty(shape, dtype=cp.float32)


def _zeros(shape):
    return cp.zeros(shape, dtype=cp.float32)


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
    vertices : jax.Array
        ``(V, 3)`` float32 shared vertices.
    triangle_indices : jax.Array
        ``(N, 3)`` uint32 triangle indices, counter-clockwise. N triangles.
    queries : jax.Array
        ``(M, 3)`` float32 evaluation positions.
    beta_forward, beta_backward : float
        Barnes-Hut accuracy; larger=slower+more precise; ``-1``=library
        default. Default ``-1.0``.
    epsilon : float
        Regularization scale (fraction of scene diagonal); ``<0`` disables.
        Default ``0.004``.
    mode : {"fast", "brute_force"}
        BVH accelerated or exact. Default ``"fast"``.

    Returns
    -------
    jax.Array
        ``(M,)`` float32 winding numbers (~1 inside, ~0 outside).

    Notes
    -----
    Gradients flow to ``vertices``, ``queries``, scalar ``epsilon``.
    """
    v0 = _f32(vertices)
    i0 = triangle_indices
    q0 = _f32(queries)
    e0 = _f32(epsilon)
    m = mode
    bf = float(beta_forward)
    bb = float(beta_backward)
    sh = _STREAM

    @jax.custom_vjp
    def run(v, q, e):
        eps_val = float(e)
        vt = _j2cp(v)
        it = _j2cp_u32(i0)
        qt = _j2cp(q)
        out = _cp_empty((qt.shape[0],), qt)
        if m == "fast":
            WindingField(vt, it, sh).evaluate(qt, out, bf, eps_val, sh)
        else:
            brute_force_winding_numbers_mesh(vt, it, qt, out, eps_val, sh, True)
        _sync()
        return _sync(_cp2j(out))

    def fwd(v, q, e):
        return run(v, q, e), (v, q, e)

    def bwd(res, g):
        v, q, e = res
        g_t = _j2cp(_f32(g))
        eps_val = float(e)
        nv = v.shape[0]
        n = i0.shape[0]
        vt = _j2cp(v)
        it = _j2cp_u32(i0)
        qt = _j2cp(q)
        sh_dev = qt.device
        grad_v_t = _cp_empty(v.shape, vt)
        grad_q_t = _cp_empty(q.shape, qt)
        eps_g_t = _cp_empty((1,), qt)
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
        return (_cp2j(grad_v_t), _cp2j(grad_q_t), _cp2j(eps_g_t)[0])

    run.defvjp(fwd, bwd)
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
        tt = _j2cp(t)
        qt = _j2cp(q)
        out = _cp_empty((qt.shape[0],), qt)
        if m == "fast":
            WindingField(tt, sh).evaluate(qt, out, bf, ev, sh)
        else:
            brute_force_winding_numbers_triangle_soup(tt, qt, out, ev, sh, True)
        _sync()
        return _sync(_cp2j(out))

    def fwd(t, q, e):
        return run(t, q, e), (t, q, e)

    def bwd(res, g):
        t, q, e = res
        g_t = _j2cp(_f32(g))
        ev = float(e)
        n = t.shape[0]
        tt = _j2cp(t)
        qt = _j2cp(q)
        grad_t_t = _cp_empty(t.shape, tt)
        grad_q_t = _cp_empty(q.shape, qt)
        eps_g_t = _cp_empty((1,), qt)
        if m == "fast":
            adj = WindingFieldAdjoint(qt, g_t, sh)
            adj.triangle_gradients(tt, grad_t_t, eps_g_t, bb, ev, sh)
            wf = WindingField(tt, sh)
            wf.query_gradients(g_t, qt, grad_q_t, bb, ev, sh)
        else:
            brute_force_winding_number_grad_wrt_geometry_triangle_soup(
                g_t, tt, qt, grad_t_t, eps_g_t, ev, sh
            )
            brute_force_winding_numbers_grad_wrt_queries_triangle_soup(
                g_t, tt, qt, grad_q_t, ev, sh
            )
        _sync()
        return (_cp2j(grad_t_t), _cp2j(grad_q_t), _cp2j(eps_g_t)[0])

    run.defvjp(fwd, bwd)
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
    ``[i,0]=dL/d(scaled_normal)``, ``[i,1]=dL/d(point)``.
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
        pt = _j2cp(p)
        nt = _j2cp(n)
        qt = _j2cp(q)
        out = _cp_empty((qt.shape[0],), qt)
        if m == "fast":
            WindingField(pt, nt, sh).evaluate(qt, out, bf, ev, sh)
        else:
            brute_force_winding_numbers_point_normal(pt, nt, qt, out, ev, sh, True)
        _sync()
        return _sync(_cp2j(out))

    def fwd(p, n, q, e):
        return run(p, n, q, e), (p, n, q, e)

    def bwd(res, g):
        p, n, q, e = res
        g_t = _j2cp(_f32(g))
        ev = float(e)
        num = p.shape[0]
        pt = _j2cp(p)
        nt = _j2cp(n)
        qt = _j2cp(q)
        both_t = _cp_empty((num, 2, 3), pt)
        grad_q_t = _cp_empty(q.shape, qt)
        eps_g_t = _cp_empty((1,), qt)
        if m == "fast":
            wf = WindingField(pt, nt, sh)
            use_ts = am == "twostage" or (
                am == "auto" and _should_use_twostage_winding(num, q.shape[0], True)
            )
            if use_ts:
                wf.geometry_gradients(g_t, qt, both_t, eps_g_t, bb, ev, sh, et)
            else:
                adj = WindingFieldAdjoint(qt, g_t, sh)
                adj.point_normal_gradients(
                    pt, nt, both_t, eps_g_t, bb, ev, sh, "reversed"
                )
            wf.query_gradients(g_t, qt, grad_q_t, bb, ev, sh)
        else:
            brute_force_winding_number_grad_wrt_geometry_point_normal(
                g_t, pt, nt, qt, both_t, eps_g_t, ev, sh
            )
            brute_force_winding_numbers_grad_wrt_queries_point_normal(
                g_t, pt, nt, qt, grad_q_t, ev, sh
            )
        _sync()
        both_j = _cp2j(both_t)
        return (both_j[:, 1, :], both_j[:, 0, :], _cp2j(grad_q_t), _cp2j(eps_g_t)[0])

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
    epsilon=0.004,
    mode="fast",
    use_kahan=False,
):
    r"""Differentiable per-triangle payload field on an indexed triangle mesh.

    ``vertices`` ``(V,3)``; ``triangle_indices`` ``(N,3)`` uint32; ``payload``
    ``(N,D)`` per-triangle; ``queries`` ``(M,3)``. Returns ``(M,D)``.

    ``W_c(q)=Σ_i w_i(q) v_{i,c}``; payload per-triangle; outside ``W→0``.
    Gradients wrt **payload**, **geometry**, **queries**, **epsilon**. Field
    affine in payload. ``mode``,``beta_*`` see :func:`winding_mesh`;
    ``use_kahan`` compensated summation.
    """
    v0 = _f32(vertices)
    i0 = triangle_indices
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
        D = p.shape[1]
        ev = float(e)
        vt = _j2cp(v)
        it = _j2cp_u32(i0)
        pt = _j2cp(p)
        qt = _j2cp(q)
        out = _cp_empty((qt.shape[0], D), qt)
        if m == "fast":
            PayloadField(vt, it, pt, sh).evaluate(qt, out, bf, ev, sh, kah)
        else:
            brute_force_payload_field_mesh(vt, it, pt, qt, out, ev, sh, kah)
        _sync()
        return _sync(_cp2j(out))

    def fwd(v, p, q, e):
        return run(v, p, q, e), (v, p, q, e)

    def bwd(res, g):
        v, p, q, e = res
        g_t = _j2cp(_f32(g))
        ev = float(e)
        n_tri = i0.shape[0]
        num = n_tri
        vt = _j2cp(v)
        it = _j2cp_u32(i0)
        pt = _j2cp(p)
        qt = _j2cp(q)
        grad_v_t = _cp_empty(v.shape, vt)
        grad_p_t = _cp_empty(p.shape, pt)
        grad_q_t = _cp_empty(q.shape, qt)
        eps_g_t = _cp_empty((1,), qt)
        if m == "fast":
            adj = PayloadFieldAdjoint(qt, g_t, sh)
            adj.mesh_gradients(vt, it, pt, grad_v_t, eps_g_t, bb, ev, sh, kah)
            a2 = PayloadFieldAdjoint(qt, g_t, sh)
            a2.payload_gradients_mesh(vt, it, grad_p_t, bb, ev, sh, kah)
            pf = PayloadField(vt, it, pt, sh)
            pf.query_gradients(g_t, qt, grad_q_t, bb, ev, sh, kah)
        else:
            brute_force_payload_field_grad_wrt_geometry_mesh(
                g_t, vt, it, pt, qt, grad_v_t, eps_g_t, ev, sh, kah
            )
            brute_force_payload_field_grad_wrt_payload_mesh(
                g_t, vt, it, qt, grad_p_t, ev, sh, kah
            )
            brute_force_payload_field_grad_wrt_queries_mesh(
                g_t, vt, it, pt, qt, grad_q_t, ev, sh, kah
            )
        _sync()
        return (_cp2j(grad_v_t), _cp2j(grad_p_t), _cp2j(grad_q_t), _cp2j(eps_g_t)[0])

    run.defvjp(fwd, bwd)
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

    @jax.custom_vjp
    def run(t, p, q, e):
        D = p.shape[1]
        ev = float(e)
        tt = _j2cp(t)
        pt = _j2cp(p)
        qt = _j2cp(q)
        out = _cp_empty((qt.shape[0], D), qt)
        if m == "fast":
            PayloadField(tt, pt, sh).evaluate(qt, out, bf, ev, sh, kah)
        else:
            brute_force_payload_field_triangle_soup(tt, pt, qt, out, ev, sh, kah)
        _sync()
        return _sync(_cp2j(out))

    def fwd(t, p, q, e):
        return run(t, p, q, e), (t, p, q, e)

    def bwd(res, g):
        t, p, q, e = res
        g_t = _j2cp(_f32(g))
        ev = float(e)
        n = t.shape[0]
        tt = _j2cp(t)
        pt = _j2cp(p)
        qt = _j2cp(q)
        grad_t_t = _cp_empty(t.shape, tt)
        grad_p_t = _cp_empty(p.shape, pt)
        grad_q_t = _cp_empty(q.shape, qt)
        eps_g_t = _cp_empty((1,), qt)
        if m == "fast":
            adj = PayloadFieldAdjoint(qt, g_t, sh)
            adj.triangle_gradients(tt, pt, grad_t_t, eps_g_t, bb, ev, sh, kah)
            a2 = PayloadFieldAdjoint(qt, g_t, sh)
            a2.payload_gradients_triangle(tt, grad_p_t, bb, ev, sh, kah)
            pf = PayloadField(tt, pt, sh)
            pf.query_gradients(g_t, qt, grad_q_t, bb, ev, sh, kah)
        else:
            brute_force_payload_field_grad_wrt_geometry_triangle_soup(
                g_t, tt, pt, qt, grad_t_t, eps_g_t, ev, sh, kah
            )
            brute_force_payload_field_grad_wrt_payload_triangle_soup(
                g_t, tt, qt, grad_p_t, ev, sh, kah
            )
            brute_force_payload_field_grad_wrt_queries_triangle_soup(
                g_t, tt, pt, qt, grad_q_t, ev, sh, kah
            )
        _sync()
        return (_cp2j(grad_t_t), _cp2j(grad_p_t), _cp2j(grad_q_t), _cp2j(eps_g_t)[0])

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

    @jax.custom_vjp
    def run(p, n, pl, q, e):
        D = pl.shape[1]
        ev = float(e)
        p_t = _j2cp(p)
        n_t = _j2cp(n)
        pl_t = _j2cp(pl)
        qt = _j2cp(q)
        out = _cp_empty((qt.shape[0], D), qt)
        if m == "fast":
            PayloadField(p_t, n_t, pl_t, sh).evaluate(qt, out, bf, ev, sh, kah)
        else:
            brute_force_payload_field_point_normal(p_t, n_t, pl_t, qt, out, ev, sh, kah)
        _sync()
        return _sync(_cp2j(out))

    def fwd(p, n, pl, q, e):
        return run(p, n, pl, q, e), (p, n, pl, q, e)

    def bwd(res, g):
        p, n, pl, q, e = res
        g_t = _j2cp(_f32(g))
        ev = float(e)
        num = p.shape[0]
        D = pl.shape[1]
        p_t = _j2cp(p)
        n_t = _j2cp(n)
        pl_t = _j2cp(pl)
        qt = _j2cp(q)
        both_t = _cp_empty((num, 2, 3), p_t)
        grad_payload_t = _cp_empty(pl.shape, pl_t)
        grad_q_t = _cp_empty(q.shape, qt)
        eps_g_t = _cp_empty((1,), qt)
        if m == "fast":
            adj = PayloadFieldAdjoint(qt, g_t, sh)
            adj.point_normal_gradients(p_t, n_t, pl_t, both_t, eps_g_t, bb, ev, sh, kah)
            pf = PayloadField(p_t, n_t, pl_t, sh)
            use_ts = am == "twostage" or (
                am == "auto" and _should_use_twostage_payload(num, q.shape[0], D, True)
            )
            if use_ts:
                pf.payload_gradients(g_t, qt, grad_payload_t, bb, ev, sh)
            else:
                adj.payload_gradients_point_normal(
                    p_t, n_t, grad_payload_t, bb, ev, sh, kah, "reversed"
                )
            pf.query_gradients(g_t, qt, grad_q_t, bb, ev, sh, kah)
        else:
            brute_force_payload_field_grad_wrt_geometry_point_normal(
                g_t, p_t, n_t, pl_t, qt, both_t, eps_g_t, ev, sh, kah
            )
            brute_force_payload_field_grad_wrt_payload_point_normal(
                g_t, p_t, n_t, qt, grad_payload_t, ev, sh, kah
            )
            brute_force_payload_field_grad_wrt_queries_point_normal(
                g_t, p_t, n_t, pl_t, qt, grad_q_t, ev, sh, kah
            )
        _sync()
        both_j = _cp2j(both_t)
        return (
            both_j[:, 1, :],
            both_j[:, 0, :],
            _cp2j(grad_payload_t),
            _cp2j(grad_q_t),
            _cp2j(eps_g_t)[0],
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
    epsilon=0.004,
    mode="fast",
):
    r"""Gradient w.r.t. ``epsilon`` ONLY for an indexed triangle mesh.
    Returns scalar. ``grad_output`` ``(M,)``. ``mode`` fast/brute_force.
    BVH ``mesh_epsilon_gradient``; brute ``brute_force_winding_number_grad_wrt_epsilon_mesh``.
    Skips per-primitive output accumulation + scatter.
    """
    v0 = _f32(vertices)
    i0 = triangle_indices
    q0 = _f32(queries)
    g0 = _f32(grad_output)
    e = float(epsilon)
    b = float(beta)
    m = mode
    sh = _STREAM
    vt = _j2cp(v0)
    it = _j2cp_u32(i0)
    qt = _j2cp(q0)
    g_t = _j2cp(g0)
    eps = _cp_empty((1,), qt)
    if m == "fast":
        adj = WindingFieldAdjoint(qt, g_t, sh)
        adj.mesh_epsilon_gradient(vt, it, eps, b, e, sh)
    else:
        brute_force_winding_number_grad_wrt_epsilon_mesh(g_t, vt, it, qt, eps, e, sh, False)
    _sync(eps)
    return _cp2j(eps[0])


def winding_triangles_epsilon(
    triangles, queries, grad_output, *, beta=-1.0, epsilon=0.004, mode="fast"
):
    r"""Gradient w.r.t. ``epsilon`` ONLY for an explicit triangle soup. Returns scalar. See :func:`winding_mesh_epsilon`."""
    t0 = _f32(triangles)
    q0 = _f32(queries)
    g0 = _f32(grad_output)
    e = float(epsilon)
    b = float(beta)
    m = mode
    sh = _STREAM
    tt = _j2cp(t0)
    qt = _j2cp(q0)
    g_t = _j2cp(g0)
    eps = _cp_empty((1,), qt)
    if m == "fast":
        adj = WindingFieldAdjoint(qt, g_t, sh)
        adj.triangle_epsilon_gradient(tt, eps, b, e, sh)
    else:
        brute_force_winding_number_grad_wrt_epsilon_triangle_soup(
            g_t, tt, qt, eps, e, sh, False
        )
    _sync(eps)
    return _cp2j(eps[0])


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
    p0 = _f32(points)
    n0 = _f32(scaled_normals)
    q0 = _f32(queries)
    g0 = _f32(grad_output)
    e = float(epsilon)
    b = float(beta)
    m = mode
    sh = _STREAM
    pt = _j2cp(p0)
    nt = _j2cp(n0)
    qt = _j2cp(q0)
    g_t = _j2cp(g0)
    eps = _cp_empty((1,), qt)
    if m == "fast":
        adj = WindingFieldAdjoint(qt, g_t, sh)
        adj.point_normal_epsilon_gradient(pt, nt, eps, b, e, sh)
    else:
        brute_force_winding_number_grad_wrt_epsilon_point_normal(
            g_t, pt, nt, qt, eps, e, sh, False
        )
    _sync(eps)
    return _cp2j(eps[0])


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
