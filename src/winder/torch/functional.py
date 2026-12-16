"""PyTorch autograd bindings for differentiable winding numbers and payload fields.

Three geometry formats, each for scalar *winding* and per-primitive *payload* fields:

* ``*_mesh``          indexed triangle meshes: shared ``vertices`` + ``triangle_indices``
* ``*_triangles``     explicit triangle soups: independent ``triangles``
* ``*_point_normals`` oriented point clouds: ``points`` + area-scaled ``scaled_normals``

All tensors must be **float32 CUDA** (``triangle_indices`` uint32, contiguous on one
device). ``D`` = payload dimension per primitive (``D=3`` e.g. RGB). Queries are
``(M, 3)``; output is ``(M,)`` for winding, ``(M, D)`` for payload.

Gradients flow to **geometry**, **queries**, **payload**, and **epsilon** (w.r.t. the
scalar loss ``L`` summed downstream; ``grad_output = dL/dW``). ``epsilon`` is the
regularization scale; ``beta`` is the Barnes-Hut accuracy knob (``-1`` = library
default); ``mode`` selects ``"fast"`` (BVH) or ``"brute_force"`` (exact).
``use_kahan`` requests compensated summation (payload / brute-force paths).

Easy optimization pattern::

    v = verts.clone().requires_grad_(True)
    opt = torch.optim.Adam([v], lr=1e-3)
    def loss():
        opt.zero_grad(set_to_none=True)
        return winding_mesh(v, faces, queries, epsilon=eps).square().mean()
    for _ in range(steps):
        loss().backward(); opt.step()
"""

from __future__ import annotations

from typing import Literal

import torch

try:
    from ..winder_module import (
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
except ImportError as e:  # pragma: no cover - allows doc building w/o extension
    raise ImportError(
        "winder.torch requires the compiled 'winder_module' extension."
    ) from e

ModeType = Literal["fast", "brute_force"]
AdjointMethodType = Literal["auto", "reversed", "twostage"]


def _validate_adjoint_method(method: str) -> str:
    if method not in ("auto", "reversed", "twostage"):
        raise ValueError(
            f"Unknown adjoint_method {method!r}. "
            "Expected one of: 'auto', 'reversed', 'twostage'."
        )
    return method


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def _eps_value(epsilon) -> float:
    if torch.is_tensor(epsilon):
        return float(epsilon.detach().item())
    return float(epsilon)


def _c(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous()


def _empty(shape, like: torch.Tensor) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.float32, device=like.device)


def _zeros(shape, like: torch.Tensor) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.float32, device=like.device)


def _need(ctx, i: int) -> bool:
    ng = ctx.needs_input_grad
    return bool(ng[i]) if i < len(ng) else False


# ===========================================================================
# Scalar winding number
# ===========================================================================
class _WindingMesh(torch.autograd.Function):
    """Autograd: scalar winding number for an indexed triangle mesh."""

    @staticmethod
    def forward(
        ctx,
        vertices,
        triangle_indices,
        queries,
        beta_forward,
        beta_backward,
        epsilon,
        mode,
    ):
        ctx.save_for_backward(vertices, triangle_indices, queries)
        ctx.beta_backward = beta_backward
        ctx.epsilon_value = _eps_value(epsilon)
        ctx.mode = mode
        eps_val = ctx.epsilon_value
        stream = _stream()
        out = _empty(queries.shape[0], queries)
        if mode == "fast":
            engine = WindingField(_c(vertices), _c(triangle_indices), stream=stream)
            engine.evaluate(
                _c(queries), out, beta=beta_forward, epsilon=eps_val, stream=stream
            )
        else:
            brute_force_winding_numbers_mesh(
                _c(vertices),
                _c(triangle_indices),
                _c(queries),
                out,
                eps_val,
                stream,
                True,
            )
        return out

    @staticmethod
    def backward(ctx, grad_output):
        vertices, triangle_indices, queries = ctx.saved_tensors
        stream = _stream()
        grad_output = _c(grad_output)
        epsilon = ctx.epsilon_value
        beta = ctx.beta_backward
        need_v, need_q, need_eps = _need(ctx, 0), _need(ctx, 2), _need(ctx, 5)
        grad_v = _zeros(vertices.shape, vertices) if need_v else None
        grad_q = _zeros(queries.shape, queries) if need_q else None
        grad_eps = _zeros((1,), queries) if need_eps else None
        if ctx.mode == "fast":
            if need_v or need_eps:
                v = grad_v if need_v else _zeros(vertices.shape, vertices)
                e = grad_eps if need_eps else _zeros((1,), queries)
                adj = WindingFieldAdjoint(_c(queries), grad_output, stream=stream)
                adj.mesh_gradients(
                    _c(vertices),
                    _c(triangle_indices),
                    v,
                    e,
                    beta=beta,
                    epsilon=_eps_value(epsilon),
                    stream=stream,
                )
            if need_q:
                wf = WindingField(_c(vertices), _c(triangle_indices), stream=stream)
                wf.query_gradients(
                    grad_output,
                    _c(queries),
                    grad_q,
                    beta=beta,
                    epsilon=_eps_value(epsilon),
                    stream=stream,
                )
        else:
            if need_v or need_eps:
                v = grad_v if need_v else _zeros(vertices.shape, vertices)
                e = grad_eps if need_eps else _zeros((1,), queries)
                brute_force_winding_number_grad_wrt_geometry_mesh(
                    grad_output,
                    _c(vertices),
                    _c(triangle_indices),
                    _c(queries),
                    v,
                    e,
                    epsilon=_eps_value(epsilon),
                    stream=stream,
                )
            if need_q:
                brute_force_winding_numbers_grad_wrt_queries_mesh(
                    grad_output,
                    _c(vertices),
                    _c(triangle_indices),
                    _c(queries),
                    grad_q,
                    epsilon=_eps_value(epsilon),
                    stream=stream,
                )
        return grad_v, None, grad_q, None, None, grad_eps, None


def winding_mesh(
    vertices: torch.Tensor,
    triangle_indices: torch.Tensor,
    queries: torch.Tensor,
    *,
    beta_forward: float = -1.0,
    beta_backward: float = -1.0,
    epsilon: float | torch.Tensor = 0.0,
    mode: ModeType = "fast",
) -> torch.Tensor:
    r"""Differentiable scalar winding number for an indexed triangle mesh.

    Parameters
    ----------
    vertices : torch.Tensor
        ``(V, 3)`` float32 CUDA shared vertex coordinates.
    triangle_indices : torch.Tensor
        ``(N, 3)`` uint32 CUDA triangle vertex indices, counter-clockwise seen
        from the front. ``N`` triangles.
    queries : torch.Tensor
        ``(M, 3)`` float32 CUDA evaluation positions.
    beta_forward, beta_backward : float, optional
        Barnes-Hut opening parameter (Barill et al. convention: a node of
        radius ``R`` is approximated when ``dist > max(beta * R, R + reg_band)``
        where ``reg_band = eps`` for meshes/triangles and ``4 * eps`` for
        Gaussian point-normal dipoles; ``beta > 1`` required for convergence;
        ``-1`` = calibrated per-pass library default). Default ``-1.0``.
    epsilon : float or torch.Tensor, optional
        Regularization length in **world-space units** (independent of scene
        bounding-box size), softens singularities without changing topology;
        ``<= 0`` disables. Use :func:`winder.relative_epsilon` to initialize
        from a bounding-box fraction once before optimization. Default ``0.0``.
    mode : {"fast", "brute_force"}, optional
        ``"fast"`` BVH accelerated :math:`O(M\log N)`; ``"brute_force"`` exact
        :math:`O(M\cdot N)`. Default ``"fast"``.

    Returns
    -------
    torch.Tensor
        ``(M,)`` float32 CUDA winding numbers (~1 inside, ~0 outside, smooth).

    Notes
    -----
    Gradients flow to ``vertices``, ``queries``, and scalar ``epsilon`` w.r.t.
    your loss. Per-triangle payloads are a separate :func:`payload_mesh`.
    """
    return _WindingMesh.apply(
        vertices, triangle_indices, queries, beta_forward, beta_backward, epsilon, mode
    )


class _WindingTriangles(torch.autograd.Function):
    """Autograd: scalar winding number for an explicit triangle soup."""

    @staticmethod
    def forward(ctx, triangles, queries, beta_forward, beta_backward, epsilon, mode):
        ctx.save_for_backward(triangles, queries)
        ctx.beta_backward = beta_backward
        ctx.epsilon_value = _eps_value(epsilon)
        ctx.mode = mode
        stream = _stream()
        out = _empty(queries.shape[0], queries)
        if mode == "fast":
            engine = WindingField(_c(triangles), stream=stream)
            engine.evaluate(
                _c(queries),
                out,
                beta=beta_forward,
                epsilon=_eps_value(epsilon),
                stream=stream,
            )
        else:
            brute_force_winding_numbers_triangle_soup(
                _c(triangles), _c(queries), out, _eps_value(epsilon), stream, True
            )
        return out

    @staticmethod
    def backward(ctx, grad_output):
        triangles, queries = ctx.saved_tensors
        stream = _stream()
        sh = stream
        g = _c(grad_output)
        epsilon = ctx.epsilon_value
        beta = ctx.beta_backward
        need_t, need_q, need_eps = _need(ctx, 0), _need(ctx, 1), _need(ctx, 4)
        grad_t = _zeros(triangles.shape, triangles) if need_t else None
        grad_q = _zeros(queries.shape, queries) if need_q else None
        grad_eps = _zeros((1,), queries) if need_eps else None
        if ctx.mode == "fast":
            if need_t or need_eps:
                t = grad_t if need_t else _zeros(triangles.shape, triangles)
                e = grad_eps if need_eps else _zeros((1,), queries)
                adj = WindingFieldAdjoint(_c(queries), g, stream=stream)
                adj.triangle_gradients(
                    _c(triangles),
                    t,
                    e,
                    beta=beta,
                    epsilon=_eps_value(epsilon),
                    stream=stream,
                )
            if need_q:
                wf = WindingField(_c(triangles), stream=stream)
                wf.query_gradients(
                    g,
                    _c(queries),
                    grad_q,
                    beta=beta,
                    epsilon=_eps_value(epsilon),
                    stream=stream,
                )
        else:
            if need_t or need_eps:
                t = grad_t if need_t else _zeros(triangles.shape, triangles)
                e = grad_eps if need_eps else _zeros((1,), queries)
                brute_force_winding_number_grad_wrt_geometry_triangle_soup(
                    g,
                    _c(triangles),
                    _c(queries),
                    t,
                    e,
                    epsilon=_eps_value(epsilon),
                    stream=stream,
                )
            if need_q:
                brute_force_winding_numbers_grad_wrt_queries_triangle_soup(
                    g,
                    _c(triangles),
                    _c(queries),
                    grad_q,
                    epsilon=_eps_value(epsilon),
                    stream=stream,
                )
        return grad_t, grad_q, None, None, grad_eps, None


def winding_triangles(
    triangles: torch.Tensor,
    queries: torch.Tensor,
    *,
    beta_forward: float = -1.0,
    beta_backward: float = -1.0,
    epsilon: float | torch.Tensor = 0.0,
    mode: ModeType = "fast",
) -> torch.Tensor:
    r"""Differentiable scalar winding number for an explicit triangle soup.

    Parameters
    ----------
    triangles : torch.Tensor
        ``(N, 3, 3)`` float32 CUDA; N independent triangles, vertices
        counter-clockwise seen from the front. No shared-vertex connectivity.
    queries : torch.Tensor
        ``(M, 3)`` float32 CUDA evaluation positions.
    beta_forward, beta_backward, epsilon, mode
        See :func:`winding_mesh`.

    Returns
    -------
    torch.Tensor
        ``(M,)`` float32 CUDA winding numbers.

    Notes
    -----
    Gradients flow to **each triangle's 3 vertices independently**, ``queries``,
    and ``epsilon``. (For shared-vertex meshes use :func:`winding_mesh`.)
    """
    return _WindingTriangles.apply(
        triangles, queries, beta_forward, beta_backward, epsilon, mode
    )


class _WindingPointNormals(torch.autograd.Function):
    """Autograd: scalar winding number for an oriented point cloud (surfels)."""

    @staticmethod
    def forward(
        ctx,
        points,
        scaled_normals,
        queries,
        beta_forward,
        beta_backward,
        epsilon,
        mode,
        adjoint_method,
        exact_transpose,
    ):
        ctx.save_for_backward(points, scaled_normals, queries)
        ctx.beta_backward = beta_backward
        ctx.epsilon_value = _eps_value(epsilon)
        ctx.mode = mode
        ctx.adjoint_method = adjoint_method
        ctx.exact_transpose = exact_transpose
        ctx.engine = None
        stream = _stream()
        out = _empty(queries.shape[0], queries)
        if mode == "fast":
            engine = WindingField(_c(points), _c(scaled_normals), stream=stream)
            engine.evaluate(
                _c(queries),
                out,
                beta=beta_forward,
                epsilon=_eps_value(epsilon),
                stream=stream,
            )
            if torch.is_grad_enabled() and any(
                torch.is_tensor(t) and t.requires_grad
                for t in (points, scaled_normals, queries, epsilon)
            ):
                ctx.engine = engine
        else:
            brute_force_winding_numbers_point_normal(
                _c(points),
                _c(scaled_normals),
                _c(queries),
                out,
                _eps_value(epsilon),
                stream,
                True,
            )
        return out

    @staticmethod
    def backward(ctx, grad_output):
        points, scaled_normals, queries = ctx.saved_tensors
        stream = _stream()
        g = _c(grad_output)
        eps_val = ctx.epsilon_value
        beta = ctx.beta_backward
        need_p, need_n, need_q, need_eps = (
            _need(ctx, 0),
            _need(ctx, 1),
            _need(ctx, 2),
            _need(ctx, 5),
        )
        n = points.shape[0]
        m = queries.shape[0]
        grad_p = _zeros(points.shape, points) if need_p else None
        grad_n = _zeros(scaled_normals.shape, scaled_normals) if need_n else None
        grad_q = _zeros(queries.shape, queries) if need_q else None
        grad_eps = _zeros((1,), queries) if need_eps else None
        if ctx.mode == "fast":
            wf = ctx.engine
            if need_p or need_n or need_eps:
                if not (need_p or need_n) and need_eps:
                    adj = WindingFieldAdjoint(_c(queries), g, stream=stream)
                    adj.point_normal_epsilon_gradient(
                        _c(points),
                        _c(scaled_normals),
                        grad_eps,
                        beta=beta,
                        epsilon=eps_val,
                        stream=stream,
                    )
                else:
                    use_ts = ctx.adjoint_method == "twostage" or (
                        ctx.adjoint_method == "auto"
                        and _should_use_twostage_winding(n, m, wf is not None)
                    )
                    both = _zeros((n, 2, 3), points)
                    e = grad_eps if need_eps else _zeros((1,), queries)
                    if use_ts:
                        if wf is None:
                            wf = WindingField(
                                _c(points), _c(scaled_normals), stream=stream
                            )
                        wf.geometry_gradients(
                            g,
                            _c(queries),
                            both,
                            e,
                            beta=beta,
                            epsilon=eps_val,
                            stream=stream,
                            exact_transpose=ctx.exact_transpose,
                        )
                    else:
                        adj = WindingFieldAdjoint(_c(queries), g, stream=stream)
                        adj.point_normal_gradients(
                            _c(points),
                            _c(scaled_normals),
                            both,
                            e,
                            beta=beta,
                            epsilon=eps_val,
                            stream=stream,
                            method="reversed",
                        )
                    if need_p:
                        grad_p = both[:, 1, :].contiguous()  # dL/d(point)
                    if need_n:
                        grad_n = both[:, 0, :].contiguous()  # dL/d(scaled_normal)
            if need_q:
                if wf is None:
                    wf = WindingField(_c(points), _c(scaled_normals), stream=stream)
                wf.query_gradients(
                    g,
                    _c(queries),
                    grad_q,
                    beta=beta,
                    epsilon=eps_val,
                    stream=stream,
                )
        else:
            if need_p or need_n or need_eps:
                both = _zeros((n, 2, 3), points)
                e = grad_eps if need_eps else _zeros((1,), queries)
                brute_force_winding_number_grad_wrt_geometry_point_normal(
                    g,
                    _c(points),
                    _c(scaled_normals),
                    _c(queries),
                    both,
                    e,
                    epsilon=eps_val,
                    stream=stream,
                )
                if need_p:
                    grad_p = both[:, 1, :].contiguous()
                if need_n:
                    grad_n = both[:, 0, :].contiguous()
            if need_q:
                brute_force_winding_numbers_grad_wrt_queries_point_normal(
                    g,
                    _c(points),
                    _c(scaled_normals),
                    _c(queries),
                    grad_q,
                    epsilon=eps_val,
                    stream=stream,
                )
        return grad_p, grad_n, grad_q, None, None, grad_eps, None, None, None


def winding_point_normals(
    points: torch.Tensor,
    scaled_normals: torch.Tensor,
    queries: torch.Tensor,
    *,
    beta_forward: float = -1.0,
    beta_backward: float = -1.0,
    epsilon: float | torch.Tensor = 0.0,
    mode: ModeType = "fast",
    adjoint_method: AdjointMethodType = "auto",
    exact_transpose: bool = False,
) -> torch.Tensor:
    r"""Differentiable scalar winding number for an oriented point cloud.

    Parameters
    ----------
    points : torch.Tensor
        ``(N, 3)`` float32 CUDA point positions.
    scaled_normals : torch.Tensor
        ``(N, 3)`` float32 CUDA **area-scaled** normals: direction = normal,
        magnitude = local area weight. Same shape as ``points``.
    queries : torch.Tensor
        ``(M, 3)`` float32 CUDA evaluation positions.
    beta_forward, beta_backward : float, optional
        Barnes-Hut accuracy; ``-1`` = calibrated library default per method.
        Default ``-1.0``.
    epsilon : float, optional
        Regularization scale; ``<0`` = library default (1/250); ``0`` disables
        regularization. Default ``-1.0``.
    mode : {"fast", "brute_force"}, optional
        Backend. Default ``"fast"``.
    adjoint_method : {"auto", "reversed", "twostage"}, optional
        Geometry-gradient traversal algorithm for ``mode="fast"``.
        ``"auto"`` (default) picks ``"reversed"`` for small/medium clouds and
        ``"twostage"`` (reusing the forward geometry BVH) for large clouds.
    exact_transpose : bool, optional
        Two-stage only: restrict ``dL/d(scaled_normals)`` to rank 3 (exact
        transpose of order-2 forward) instead of full harmonic rank 5.
        Default ``False``.

    Returns
    -------
    torch.Tensor
        ``(M,)`` float32 CUDA winding numbers.

    Notes
    -----
    Gradients flow to ``points``, ``scaled_normals``, ``queries``, ``epsilon``.
    Output order internally: ``point_normal_gradients`` returns
    ``[i,0]=dL/d(scaled_normal)``, ``[i,1]=dL/d(point)``; this wrapper unpacks
    them correctly.
    """
    _validate_adjoint_method(adjoint_method)
    return _WindingPointNormals.apply(
        points,
        scaled_normals,
        queries,
        beta_forward,
        beta_backward,
        epsilon,
        mode,
        adjoint_method,
        exact_transpose,
    )


# ===========================================================================
# Payload field (D-dimensional per-primitive features blended into a smooth field)
# ===========================================================================
class _PayloadMesh(torch.autograd.Function):
    """Autograd: per-triangle payload field on an indexed mesh (D features)."""

    @staticmethod
    def forward(
        ctx,
        vertices,
        triangle_indices,
        payload,
        queries,
        beta_forward,
        beta_backward,
        epsilon,
        mode,
        use_kahan,
    ):
        ctx.save_for_backward(vertices, triangle_indices, payload, queries)
        ctx.beta_backward = beta_backward
        ctx.epsilon_value = _eps_value(epsilon)
        ctx.mode = mode
        ctx.use_kahan = use_kahan
        stream = _stream()
        sh = stream
        D = payload.shape[1]
        out = _empty((queries.shape[0], D), queries)
        if mode == "fast":
            engine = PayloadField(
                _c(vertices), _c(triangle_indices), _c(payload), stream=stream
            )
            engine.evaluate(
                _c(queries),
                out,
                beta=beta_forward,
                epsilon=_eps_value(epsilon),
                stream=stream,
                use_kahan=use_kahan,
            )
        else:
            brute_force_payload_field_mesh(
                _c(vertices),
                _c(triangle_indices),
                _c(payload),
                _c(queries),
                out,
                _eps_value(epsilon),
                stream,
                use_kahan,
            )
        return out

    @staticmethod
    def backward(ctx, grad_output):
        vertices, triangle_indices, payload, queries = ctx.saved_tensors
        stream = _stream()
        sh = stream
        g = _c(grad_output)
        epsilon = ctx.epsilon_value
        beta = ctx.beta_backward
        kahan = ctx.use_kahan
        need_v, need_q, need_p, need_eps, need_payload_grad = (
            _need(ctx, 0),
            _need(ctx, 3),
            _need(ctx, 2),
            _need(ctx, 6),
            _need(ctx, 2),
        )
        n_tri = triangle_indices.shape[0]
        n_v = vertices.shape[0]
        grad_v = _zeros(vertices.shape, vertices) if need_v else None
        grad_q = _zeros(queries.shape, queries) if need_q else None
        grad_payload = _zeros(payload.shape, payload) if need_payload_grad else None
        grad_eps = _zeros((1,), queries) if need_eps else None
        if ctx.mode == "fast":
            if need_v or need_eps:
                v = grad_v if need_v else _zeros(vertices.shape, vertices)
                e = grad_eps if need_eps else _zeros((1,), queries)
                adj = PayloadFieldAdjoint(_c(queries), g, stream=stream)
                adj.mesh_gradients(
                    _c(vertices),
                    _c(triangle_indices),
                    _c(payload),
                    v,
                    e,
                    beta=beta,
                    epsilon=_eps_value(epsilon),
                    stream=stream,
                    use_kahan=kahan,
                )
            if need_payload_grad:
                adj = PayloadFieldAdjoint(_c(queries), g, stream=stream)
                adj.payload_gradients_mesh(
                    _c(vertices),
                    _c(triangle_indices),
                    grad_payload,
                    beta=beta,
                    epsilon=_eps_value(epsilon),
                    stream=stream,
                    use_kahan=kahan,
                )
            if need_q:
                pf = PayloadField(
                    _c(vertices), _c(triangle_indices), _c(payload), stream=stream
                )
                pf.query_gradients(
                    g,
                    _c(queries),
                    grad_q,
                    beta=beta,
                    epsilon=_eps_value(epsilon),
                    stream=stream,
                    use_kahan=kahan,
                )
        else:
            if need_v or need_eps:
                v = grad_v if need_v else _zeros(vertices.shape, vertices)
                e = grad_eps if need_eps else _zeros((1,), queries)
                brute_force_payload_field_grad_wrt_geometry_mesh(
                    g,
                    _c(vertices),
                    _c(triangle_indices),
                    _c(payload),
                    _c(queries),
                    v,
                    e,
                    epsilon,
                    stream,
                    kahan,
                )
            if need_payload_grad:
                brute_force_payload_field_grad_wrt_payload_mesh(
                    g,
                    _c(vertices),
                    _c(triangle_indices),
                    _c(queries),
                    grad_payload,
                    epsilon,
                    stream,
                    kahan,
                )
            if need_q:
                brute_force_payload_field_grad_wrt_queries_mesh(
                    g,
                    _c(vertices),
                    _c(triangle_indices),
                    _c(payload),
                    _c(queries),
                    grad_q,
                    epsilon,
                    stream,
                    kahan,
                )
        return grad_v, None, grad_payload, grad_q, None, None, grad_eps, None, None


def payload_mesh(
    vertices: torch.Tensor,
    triangle_indices: torch.Tensor,
    payload: torch.Tensor,
    queries: torch.Tensor,
    *,
    beta_forward: float = -1.0,
    beta_backward: float = -1.0,
    epsilon: float | torch.Tensor = 0.0,
    mode: ModeType = "fast",
    use_kahan: bool = False,
) -> torch.Tensor:
    r"""Differentiable per-triangle payload field on an indexed triangle mesh.

    Parameters
    ----------
    vertices : torch.Tensor
        ``(V, 3)`` float32 CUDA shared vertices.
    triangle_indices : torch.Tensor
        ``(N, 3)`` uint32 CUDA triangle indices, counter-clockwise; N triangles.
    payload : torch.Tensor
        ``(N, D)`` float32 CUDA per-triangle payload (e.g. RGB for D=3, or any
        feature; payload lives on triangles, not vertices). Grad flows to it.
    queries : torch.Tensor
        ``(M, 3)`` float32 CUDA evaluation positions.
    beta_forward, beta_backward, epsilon, mode
        See :func:`winding_mesh`.
    use_kahan : bool, optional
        Compensated (Kahan) summation. Default ``False``.

    Returns
    -------
    torch.Tensor
        ``(M, D)`` float32 CUDA blended payload. ``W_c(q) = Σ_i w_i(q) v_{i,c}``;
        outside the mesh ``W→0``; smooth + robust on non-watertight inputs.

    Notes
    -----
    Gradients w.r.t. your scalar loss flow to **payload**, **geometry**,
    **queries**, **epsilon**. ``grad_output`` shape ``(M, D)``. The field is
    affine in ``payload``.
    """
    return _PayloadMesh.apply(
        vertices,
        triangle_indices,
        payload,
        queries,
        beta_forward,
        beta_backward,
        epsilon,
        mode,
        use_kahan,
    )


class _PayloadTriangles(torch.autograd.Function):
    """Autograd: per-triangle payload field on an explicit triangle soup."""

    @staticmethod
    def forward(
        ctx,
        triangles,
        payload,
        queries,
        beta_forward,
        beta_backward,
        epsilon,
        mode,
        use_kahan,
    ):
        ctx.save_for_backward(triangles, payload, queries)
        ctx.beta_backward = beta_backward
        ctx.epsilon_value = _eps_value(epsilon)
        ctx.mode = mode
        ctx.use_kahan = use_kahan
        stream = _stream()
        sh = stream
        D = payload.shape[1]
        out = _empty((queries.shape[0], D), queries)
        if mode == "fast":
            engine = PayloadField(_c(triangles), _c(payload), stream=stream)
            engine.evaluate(
                _c(queries),
                out,
                beta=beta_forward,
                epsilon=_eps_value(epsilon),
                stream=stream,
                use_kahan=use_kahan,
            )
        else:
            brute_force_payload_field_triangle_soup(
                _c(triangles), _c(payload), _c(queries), out, epsilon, stream, use_kahan
            )
        return out

    @staticmethod
    def backward(ctx, grad_output):
        triangles, payload, queries = ctx.saved_tensors
        stream = _stream()
        sh = stream
        g = _c(grad_output)
        epsilon = ctx.epsilon_value
        beta = ctx.beta_backward
        kahan = ctx.use_kahan
        need_t, need_q, need_eps, need_payload_grad = (
            _need(ctx, 0),
            _need(ctx, 2),
            _need(ctx, 5),
            _need(ctx, 1),
        )
        n = triangles.shape[0]
        grad_t = _zeros(triangles.shape, triangles) if need_t else None
        grad_payload = _zeros(payload.shape, payload) if need_payload_grad else None
        grad_q = _zeros(queries.shape, queries) if need_q else None
        grad_eps = _zeros((1,), queries) if need_eps else None
        if ctx.mode == "fast":
            if need_t or need_eps:
                t = grad_t if need_t else _zeros(triangles.shape, triangles)
                e = grad_eps if need_eps else _zeros((1,), queries)
                adj = PayloadFieldAdjoint(_c(queries), g, stream=stream)
                adj.triangle_gradients(
                    _c(triangles),
                    _c(payload),
                    t,
                    e,
                    beta=beta,
                    epsilon=_eps_value(epsilon),
                    stream=stream,
                    use_kahan=kahan,
                )
            if need_payload_grad:
                adj = PayloadFieldAdjoint(_c(queries), g, stream=stream)
                adj.payload_gradients_triangle(
                    _c(triangles),
                    grad_payload,
                    beta=beta,
                    epsilon=_eps_value(epsilon),
                    stream=stream,
                    use_kahan=kahan,
                )
            if need_q:
                pf = PayloadField(_c(triangles), _c(payload), stream=stream)
                pf.query_gradients(
                    g,
                    _c(queries),
                    grad_q,
                    beta=beta,
                    epsilon=_eps_value(epsilon),
                    stream=stream,
                    use_kahan=kahan,
                )
        else:
            if need_t or need_eps:
                t = grad_t if need_t else _zeros(triangles.shape, triangles)
                e = grad_eps if need_eps else _zeros((1,), queries)
                brute_force_payload_field_grad_wrt_geometry_triangle_soup(
                    g,
                    _c(triangles),
                    _c(payload),
                    _c(queries),
                    t,
                    e,
                    epsilon,
                    stream,
                    kahan,
                )
            if need_payload_grad:
                brute_force_payload_field_grad_wrt_payload_triangle_soup(
                    g, _c(triangles), _c(queries), grad_payload, epsilon, stream, kahan
                )
            if need_q:
                brute_force_payload_field_grad_wrt_queries_triangle_soup(
                    g,
                    _c(triangles),
                    _c(payload),
                    _c(queries),
                    grad_q,
                    epsilon,
                    stream,
                    kahan,
                )
        return grad_t, grad_payload, grad_q, None, None, grad_eps, None, None


def payload_triangles(
    triangles: torch.Tensor,
    payload: torch.Tensor,
    queries: torch.Tensor,
    *,
    beta_forward: float = -1.0,
    beta_backward: float = -1.0,
    epsilon: float | torch.Tensor = 0.0,
    mode: ModeType = "fast",
    use_kahan: bool = False,
) -> torch.Tensor:
    r"""Differentiable per-triangle payload field on an explicit triangle soup.

    Parameters
    ----------
    triangles : torch.Tensor
        ``(N, 3, 3)`` float32 CUDA independent triangles; N triangles;
        counter-clockwise.
    payload : torch.Tensor
        ``(N, D)`` float32 CUDA per-triangle payload.
    queries : torch.Tensor
        ``(M, 3)`` float32 CUDA evaluation positions.
    beta_forward, beta_backward, epsilon, mode, use_kahan
        See :func:`payload_mesh`.

    Returns
    -------
    torch.Tensor
        ``(M, D)`` float32 CUDA blended payload.

    Notes
    -----
    Gradients flow to each triangle's 3 vertices (independently), **payload**,
    **queries**, **epsilon**.
    """
    return _PayloadTriangles.apply(
        triangles,
        payload,
        queries,
        beta_forward,
        beta_backward,
        epsilon,
        mode,
        use_kahan,
    )


class _PayloadPointNormals(torch.autograd.Function):
    """Autograd: per-primitive payload field on an oriented point cloud."""

    @staticmethod
    def forward(
        ctx,
        points,
        scaled_normals,
        payload,
        queries,
        beta_forward,
        beta_backward,
        epsilon,
        mode,
        use_kahan,
        adjoint_method,
    ):
        ctx.save_for_backward(points, scaled_normals, payload, queries)
        ctx.beta_backward = beta_backward
        ctx.epsilon_value = _eps_value(epsilon)
        ctx.mode = mode
        ctx.use_kahan = use_kahan
        ctx.adjoint_method = adjoint_method
        ctx.engine = None
        stream = _stream()
        D = payload.shape[1]
        out = _empty((queries.shape[0], D), queries)
        if mode == "fast":
            engine = PayloadField(
                _c(points), _c(scaled_normals), _c(payload), stream=stream
            )
            engine.evaluate(
                _c(queries),
                out,
                beta=beta_forward,
                epsilon=_eps_value(epsilon),
                stream=stream,
                use_kahan=use_kahan,
            )
            if torch.is_grad_enabled() and any(
                torch.is_tensor(t) and t.requires_grad
                for t in (points, scaled_normals, payload, queries, epsilon)
            ):
                ctx.engine = engine
        else:
            brute_force_payload_field_point_normal(
                _c(points),
                _c(scaled_normals),
                _c(payload),
                _c(queries),
                out,
                ctx.epsilon_value,
                stream,
                use_kahan,
            )
        return out

    @staticmethod
    def backward(ctx, grad_output):
        points, scaled_normals, payload, queries = ctx.saved_tensors
        stream = _stream()
        g = _c(grad_output)
        eps_val = ctx.epsilon_value
        beta = ctx.beta_backward
        kahan = ctx.use_kahan
        need_p, need_n, need_q, need_eps, need_payload_grad = (
            _need(ctx, 0),
            _need(ctx, 1),
            _need(ctx, 3),
            _need(ctx, 6),
            _need(ctx, 2),
        )
        n = points.shape[0]
        m = queries.shape[0]
        D = payload.shape[1]
        grad_points = _zeros(points.shape, points) if need_p else None
        grad_normals = _zeros(scaled_normals.shape, scaled_normals) if need_n else None
        grad_payload = _zeros(payload.shape, payload) if need_payload_grad else None
        grad_q = _zeros(queries.shape, queries) if need_q else None
        grad_eps = _zeros((1,), queries) if need_eps else None
        if ctx.mode == "fast":
            pf = ctx.engine
            adj = None
            if need_p or need_n or need_eps:
                both = _zeros((n, 2, 3), points)
                e = grad_eps if need_eps else _zeros((1,), queries)
                adj = PayloadFieldAdjoint(_c(queries), g, stream=stream)
                adj.point_normal_gradients(
                    _c(points),
                    _c(scaled_normals),
                    _c(payload),
                    both,
                    e,
                    beta=beta,
                    epsilon=eps_val,
                    stream=stream,
                    use_kahan=kahan,
                )
                if need_n:
                    grad_normals = both[:, 0, :].contiguous()  # dL/d(scaled_normal)
                if need_p:
                    grad_points = both[:, 1, :].contiguous()  # dL/d(point)
            if need_payload_grad:
                use_ts = ctx.adjoint_method == "twostage" or (
                    ctx.adjoint_method == "auto"
                    and _should_use_twostage_payload(n, m, D, pf is not None)
                )
                if use_ts:
                    if pf is None:
                        pf = PayloadField(
                            _c(points), _c(scaled_normals), _c(payload), stream=stream
                        )
                    pf.payload_gradients(
                        g,
                        _c(queries),
                        grad_payload,
                        beta=beta,
                        epsilon=eps_val,
                        stream=stream,
                    )
                else:
                    if adj is None:
                        adj = PayloadFieldAdjoint(_c(queries), g, stream=stream)
                    adj.payload_gradients_point_normal(
                        _c(points),
                        _c(scaled_normals),
                        grad_payload,
                        beta=beta,
                        epsilon=eps_val,
                        stream=stream,
                        use_kahan=kahan,
                        method="reversed",
                    )
            if need_q:
                if pf is None:
                    pf = PayloadField(
                        _c(points), _c(scaled_normals), _c(payload), stream=stream
                    )
                pf.query_gradients(
                    g,
                    _c(queries),
                    grad_q,
                    beta=beta,
                    epsilon=eps_val,
                    stream=stream,
                    use_kahan=kahan,
                )
        else:
            if need_p or need_n or need_eps:
                both = _zeros((n, 2, 3), points)
                e = grad_eps if need_eps else _zeros((1,), queries)
                brute_force_payload_field_grad_wrt_geometry_point_normal(
                    g,
                    _c(points),
                    _c(scaled_normals),
                    _c(payload),
                    _c(queries),
                    both,
                    e,
                    eps_val,
                    stream,
                    kahan,
                )
                if need_n:
                    grad_normals = both[:, 0, :].contiguous()
                if need_p:
                    grad_points = both[:, 1, :].contiguous()
            if need_payload_grad:
                brute_force_payload_field_grad_wrt_payload_point_normal(
                    g,
                    _c(points),
                    _c(scaled_normals),
                    _c(queries),
                    grad_payload,
                    eps_val,
                    stream,
                    kahan,
                )
            if need_q:
                brute_force_payload_field_grad_wrt_queries_point_normal(
                    g,
                    _c(points),
                    _c(scaled_normals),
                    _c(payload),
                    _c(queries),
                    grad_q,
                    eps_val,
                    stream,
                    kahan,
                )
        return (
            grad_points,
            grad_normals,
            grad_payload,
            grad_q,
            None,
            None,
            grad_eps,
            None,
            None,
            None,
        )


def payload_point_normals(
    points: torch.Tensor,
    scaled_normals: torch.Tensor,
    payload: torch.Tensor,
    queries: torch.Tensor,
    *,
    beta_forward: float = -1.0,
    beta_backward: float = -1.0,
    epsilon: float | torch.Tensor = 0.0,
    mode: ModeType = "fast",
    use_kahan: bool = False,
    adjoint_method: AdjointMethodType = "auto",
) -> torch.Tensor:
    r"""Differentiable per-primitive payload field on an oriented point cloud.

    Parameters
    ----------
    points : torch.Tensor
        ``(N, 3)`` float32 CUDA point positions.
    scaled_normals : torch.Tensor
        ``(N, 3)`` float32 CUDA area-scaled normals.
    payload : torch.Tensor
        ``(N, D)`` float32 CUDA per-primitive payload.
    queries : torch.Tensor
        ``(M, 3)`` float32 CUDA evaluation positions.
    beta_forward, beta_backward, epsilon, mode, use_kahan
        See :func:`payload_mesh`. ``epsilon < 0`` = library default.
    adjoint_method : {"auto", "reversed", "twostage"}, optional
        Payload-gradient traversal algorithm for ``mode="fast"`` (``"twostage"``
        supports ``D <= 8`` and reuses the forward geometry BVH). Default ``"auto"``.

    Returns
    -------
    torch.Tensor
        ``(M, D)`` float32 CUDA blended payload.

    Notes
    -----
    Gradients flow to ``points``, ``scaled_normals``, ``payload``, ``queries``,
    ``epsilon``. ``point_normal_gradients`` order: ``[i,0]=dL/d(scaled_normal)``,
    ``[i,1]=dL/d(point)``.
    """
    _validate_adjoint_method(adjoint_method)
    return _PayloadPointNormals.apply(
        points,
        scaled_normals,
        payload,
        queries,
        beta_forward,
        beta_backward,
        epsilon,
        mode,
        use_kahan,
        adjoint_method,
    )


# ===========================================================================
# Epsilon-only gradients (faster: no per-primitive output accumulation/scatter)
# ===========================================================================
def winding_mesh_epsilon(
    vertices: torch.Tensor,
    triangle_indices: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    beta: float = -1.0,
    epsilon: float | torch.Tensor = 0.0,
    mode: ModeType = "fast",
) -> torch.Tensor:
    r"""Gradient w.r.t. ``epsilon`` ONLY for an indexed triangle mesh.

    Returns scalar ``(1,)`` ``dL/d(epsilon)``; same ``grad_output`` ``(M,)``
    ``dL/dW`` at queries as :func:`winding_mesh`. Skips per-vertex output
    accumulation + scatter; traversal speedup per winder benchmarks.
    ``mode="fast"`` (BVH ``mesh_epsilon_gradient``) or ``"brute_force"``
    (``brute_force_winding_number_grad_wrt_epsilon_mesh``). Equivalent numerical
    output to ``epsilon_gradient`` returned by ``mesh_gradients``.
    """
    stream = _stream()
    sh = stream
    ev = _eps_value(epsilon)
    eps_out = _zeros((1,), queries if torch.is_tensor(queries) else vertices)
    v = _c(vertices)
    i = _c(triangle_indices)
    q = _c(queries)
    g = _c(grad_output)
    if mode == "fast":
        adj = WindingFieldAdjoint(q, g, stream=stream)
        adj.mesh_epsilon_gradient(v, i, eps_out, beta=beta, epsilon=ev, stream=stream)
    else:
        brute_force_winding_number_grad_wrt_epsilon_mesh(
            g, v, i, q, eps_out, epsilon=ev, stream=stream
        )
    return eps_out


def winding_triangles_epsilon(
    triangles: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    beta: float = -1.0,
    epsilon: float | torch.Tensor = 0.0,
    mode: ModeType = "fast",
) -> torch.Tensor:
    r"""Gradient w.r.t. ``epsilon`` ONLY for an explicit triangle soup.

    Returns ``(1,)``. Same ``grad_output`` as :func:`winding_triangles`.
    ``mode="fast"`` BVH ``triangle_epsilon_gradient``; ``"brute_force"``
    ``brute_force_winding_number_grad_wrt_epsilon_triangle_soup``.
    """
    stream = _stream()
    ev = _eps_value(epsilon)
    eps_out = _zeros((1,), queries)
    t = _c(triangles)
    q = _c(queries)
    g = _c(grad_output)
    if mode == "fast":
        adj = WindingFieldAdjoint(q, g, stream=stream)
        adj.triangle_epsilon_gradient(t, eps_out, beta=beta, epsilon=ev, stream=stream)
    else:
        brute_force_winding_number_grad_wrt_epsilon_triangle_soup(
            g, t, q, eps_out, epsilon=ev, stream=stream
        )
    return eps_out


def winding_point_normals_epsilon(
    points: torch.Tensor,
    scaled_normals: torch.Tensor,
    queries: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    beta: float = -1.0,
    epsilon: float | torch.Tensor = 0.0,
    mode: ModeType = "fast",
) -> torch.Tensor:
    r"""Gradient w.r.t. ``epsilon`` ONLY for an oriented point cloud.

    Returns ``(1,)``. Same ``grad_output`` as :func:`winding_point_normals`.
    ``mode="fast"`` BVH ``point_normal_epsilon_gradient``; ``"brute_force"``
    ``brute_force_winding_number_grad_wrt_epsilon_point_normal``.
    """
    stream = _stream()
    ev = _eps_value(epsilon)
    eps_out = _zeros((1,), queries)
    p = _c(points)
    n = _c(scaled_normals)
    q = _c(queries)
    g = _c(grad_output)
    if mode == "fast":
        adj = WindingFieldAdjoint(q, g, stream=stream)
        adj.point_normal_epsilon_gradient(
            p, n, eps_out, beta=beta, epsilon=ev, stream=stream
        )
    else:
        brute_force_winding_number_grad_wrt_epsilon_point_normal(
            g, p, n, q, eps_out, epsilon=ev, stream=stream
        )
    return eps_out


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
