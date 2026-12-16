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
DipoleKernelType = Literal["gaussian", "compact"]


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


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def _eps_value(epsilon) -> float:
    if torch.is_tensor(epsilon):
        return float(epsilon.detach().item())
    return float(epsilon)


def _prepare_eps(epsilon, epsilon_area_scale, n_prims: int):
    """Normalize scalar/(N,) epsilon and scalar epsilon_area_scale for C++ calls.

    Returns ``(eps_arg, eps_grad_shape, eps_orig_shape, area_scale_val,
    area_scale_orig_shape)``.
    """
    area_scale_orig_shape = (
        tuple(epsilon_area_scale.shape) if torch.is_tensor(epsilon_area_scale) else None
    )
    area_scale_val = (
        float(epsilon_area_scale.detach().item())
        if torch.is_tensor(epsilon_area_scale)
        else float(epsilon_area_scale)
    )
    if torch.is_tensor(epsilon):
        eps_orig_shape = tuple(epsilon.shape)
        if epsilon.ndim == 0 or (epsilon.ndim == 1 and epsilon.numel() == 1 and n_prims != 1):
            return (
                float(epsilon.detach().item()),
                (1,),
                eps_orig_shape,
                area_scale_val,
                area_scale_orig_shape,
            )
        if epsilon.ndim == 1 and epsilon.shape[0] == n_prims:
            # For N == 1, a 1-D tensor (1,) is identical whether passed as
            # per-primitive array or scalar; if area_scale > 0 and eps == 0,
            # pass scalar 0.0 so C++ does not reject mutual exclusivity.
            if n_prims == 1 and area_scale_val > 0.0 and float(epsilon.detach().item()) == 0.0:
                return (
                    0.0,
                    (1,),
                    eps_orig_shape,
                    area_scale_val,
                    area_scale_orig_shape,
                )
            return (
                _c(epsilon.detach().to(dtype=torch.float32)),
                (n_prims,),
                eps_orig_shape,
                area_scale_val,
                area_scale_orig_shape,
            )
        # Let C++ raise a descriptive shape/device error for invalid tensors
        return (
            _c(epsilon.detach().to(dtype=torch.float32)),
            (n_prims,),
            eps_orig_shape,
            area_scale_val,
            area_scale_orig_shape,
        )
    return (
        float(epsilon),
        (1,),
        None,
        area_scale_val,
        area_scale_orig_shape,
    )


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
        epsilon_area_scale,
    ):
        ctx.save_for_backward(vertices, triangle_indices, queries)
        ctx.beta_backward = beta_backward
        n_prims = int(triangle_indices.shape[0])
        (
            eps_arg,
            eps_grad_shape,
            eps_orig_shape,
            area_scale_val,
            area_scale_orig_shape,
        ) = _prepare_eps(epsilon, epsilon_area_scale, n_prims)
        ctx.eps_arg = eps_arg
        ctx.eps_grad_shape = eps_grad_shape
        ctx.eps_orig_shape = eps_orig_shape
        ctx.area_scale_val = area_scale_val
        ctx.area_scale_orig_shape = area_scale_orig_shape
        ctx.mode = mode
        stream = _stream()
        out = _empty(queries.shape[0], queries)
        if mode == "fast":
            engine = WindingField(_c(vertices), _c(triangle_indices), stream=stream)
            engine.evaluate(
                _c(queries),
                out,
                beta=beta_forward,
                epsilon=eps_arg,
                stream=stream,
                epsilon_area_scale=area_scale_val,
            )
        else:
            brute_force_winding_numbers_mesh(
                _c(vertices),
                _c(triangle_indices),
                _c(queries),
                out,
                eps_arg,
                stream,
                True,
                area_scale_val,
            )
        return out

    @staticmethod
    def backward(ctx, grad_output):
        vertices, triangle_indices, queries = ctx.saved_tensors
        stream = _stream()
        grad_output = _c(grad_output)
        eps_arg = ctx.eps_arg
        area_scale = ctx.area_scale_val
        beta = ctx.beta_backward
        need_v, need_q, need_eps, need_as = (
            _need(ctx, 0),
            _need(ctx, 2),
            _need(ctx, 5),
            _need(ctx, 7),
        )
        grad_v = _zeros(vertices.shape, vertices) if need_v else None
        grad_q = _zeros(queries.shape, queries) if need_q else None
        grad_eps = None
        grad_as = None
        if ctx.mode == "fast":
            if need_v or need_eps or need_as:
                v = grad_v if need_v else _zeros(vertices.shape, vertices)
                e = _zeros(ctx.eps_grad_shape, queries)
                adj = WindingFieldAdjoint(_c(queries), grad_output, stream=stream)
                adj.mesh_gradients(
                    _c(vertices),
                    _c(triangle_indices),
                    v,
                    e,
                    beta=beta,
                    epsilon=eps_arg,
                    stream=stream,
                    epsilon_area_scale=area_scale,
                )
                if need_eps:
                    grad_eps = (
                        e.reshape(ctx.eps_orig_shape)
                        if ctx.eps_orig_shape is not None
                        else e
                    )
                if need_as:
                    grad_as = (
                        e.reshape(ctx.area_scale_orig_shape)
                        if ctx.area_scale_orig_shape is not None
                        else e
                    )
            if need_q:
                wf = WindingField(_c(vertices), _c(triangle_indices), stream=stream)
                wf.query_gradients(
                    grad_output,
                    _c(queries),
                    grad_q,
                    beta=beta,
                    epsilon=eps_arg,
                    stream=stream,
                    epsilon_area_scale=area_scale,
                )
        else:
            if need_v or need_eps or need_as:
                v = grad_v if need_v else _zeros(vertices.shape, vertices)
                e = _zeros(ctx.eps_grad_shape, queries)
                brute_force_winding_number_grad_wrt_geometry_mesh(
                    grad_output,
                    _c(vertices),
                    _c(triangle_indices),
                    _c(queries),
                    v,
                    e,
                    epsilon=eps_arg,
                    stream=stream,
                    epsilon_area_scale=area_scale,
                )
                if need_eps:
                    grad_eps = (
                        e.reshape(ctx.eps_orig_shape)
                        if ctx.eps_orig_shape is not None
                        else e
                    )
                if need_as:
                    grad_as = (
                        e.reshape(ctx.area_scale_orig_shape)
                        if ctx.area_scale_orig_shape is not None
                        else e
                    )
            if need_q:
                brute_force_winding_numbers_grad_wrt_queries_mesh(
                    grad_output,
                    _c(vertices),
                    _c(triangle_indices),
                    _c(queries),
                    grad_q,
                    epsilon=eps_arg,
                    stream=stream,
                    epsilon_area_scale=area_scale,
                )
        return grad_v, None, grad_q, None, None, grad_eps, None, grad_as


def winding_mesh(
    vertices: torch.Tensor,
    triangle_indices: torch.Tensor,
    queries: torch.Tensor,
    *,
    beta_forward: float = -1.0,
    beta_backward: float = -1.0,
    epsilon: float | torch.Tensor = 0.0,
    mode: ModeType = "fast",
    epsilon_area_scale: float | torch.Tensor = 0.0,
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
        bounding-box size), softens singularities without changing topology.
        Accepts either a scalar float/0-D tensor (``<= 0`` disables) or a
        1-D ``(N,)`` float32 CUDA tensor specifying an independent radius
        ``epsilon[i]`` per triangle (returning ``(N,)`` gradient). Use
        :func:`winder.relative_epsilon` to initialize a scalar from a
        bounding-box fraction once before optimization. Default ``0.0``.
    mode : {"fast", "brute_force"}, optional
        ``"fast"`` BVH accelerated :math:`O(M\log N)`; ``"brute_force"`` exact
        :math:`O(M\cdot N)`. Default ``"fast"``.
    epsilon_area_scale : float or torch.Tensor, optional
        Zero-extra-memory area-derived per-primitive regularization mode: when
        ``> 0``, triangle ``i`` uses :math:`\varepsilon_i = c\sqrt{A_i}` with
        exact chain-rule gradients flowing into ``vertices`` and scalar
        ``epsilon_area_scale``. Mutually exclusive with ``epsilon > 0`` or a
        per-primitive ``epsilon`` tensor. Default ``0.0``.

    Returns
    -------
    torch.Tensor
        ``(M,)`` float32 CUDA winding numbers (~1 inside, ~0 outside, smooth).

    Notes
    -----
    Gradients flow to ``vertices``, ``queries``, scalar or per-primitive
    ``epsilon``, and ``epsilon_area_scale`` w.r.t. your loss. Per-triangle
    payloads are a separate :func:`payload_mesh`.
    """
    return _WindingMesh.apply(
        vertices,
        triangle_indices,
        queries,
        beta_forward,
        beta_backward,
        epsilon,
        mode,
        epsilon_area_scale,
    )


class _WindingTriangles(torch.autograd.Function):
    """Autograd: scalar winding number for an explicit triangle soup."""

    @staticmethod
    def forward(
        ctx,
        triangles,
        queries,
        beta_forward,
        beta_backward,
        epsilon,
        mode,
        epsilon_area_scale,
    ):
        ctx.save_for_backward(triangles, queries)
        ctx.beta_backward = beta_backward
        n_prims = int(triangles.shape[0])
        (
            eps_arg,
            eps_grad_shape,
            eps_orig_shape,
            area_scale_val,
            area_scale_orig_shape,
        ) = _prepare_eps(epsilon, epsilon_area_scale, n_prims)
        ctx.eps_arg = eps_arg
        ctx.eps_grad_shape = eps_grad_shape
        ctx.eps_orig_shape = eps_orig_shape
        ctx.area_scale_val = area_scale_val
        ctx.area_scale_orig_shape = area_scale_orig_shape
        ctx.mode = mode
        stream = _stream()
        out = _empty(queries.shape[0], queries)
        if mode == "fast":
            engine = WindingField(_c(triangles), stream=stream)
            engine.evaluate(
                _c(queries),
                out,
                beta=beta_forward,
                epsilon=eps_arg,
                stream=stream,
                epsilon_area_scale=area_scale_val,
            )
        else:
            brute_force_winding_numbers_triangle_soup(
                _c(triangles),
                _c(queries),
                out,
                eps_arg,
                stream,
                True,
                area_scale_val,
            )
        return out

    @staticmethod
    def backward(ctx, grad_output):
        triangles, queries = ctx.saved_tensors
        stream = _stream()
        g = _c(grad_output)
        eps_arg = ctx.eps_arg
        area_scale = ctx.area_scale_val
        beta = ctx.beta_backward
        need_t, need_q, need_eps, need_as = (
            _need(ctx, 0),
            _need(ctx, 1),
            _need(ctx, 4),
            _need(ctx, 6),
        )
        grad_t = _zeros(triangles.shape, triangles) if need_t else None
        grad_q = _zeros(queries.shape, queries) if need_q else None
        grad_eps = None
        grad_as = None
        if ctx.mode == "fast":
            if need_t or need_eps or need_as:
                t = grad_t if need_t else _zeros(triangles.shape, triangles)
                e = _zeros(ctx.eps_grad_shape, queries)
                adj = WindingFieldAdjoint(_c(queries), g, stream=stream)
                adj.triangle_gradients(
                    _c(triangles),
                    t,
                    e,
                    beta=beta,
                    epsilon=eps_arg,
                    stream=stream,
                    epsilon_area_scale=area_scale,
                )
                if need_eps:
                    grad_eps = (
                        e.reshape(ctx.eps_orig_shape)
                        if ctx.eps_orig_shape is not None
                        else e
                    )
                if need_as:
                    grad_as = (
                        e.reshape(ctx.area_scale_orig_shape)
                        if ctx.area_scale_orig_shape is not None
                        else e
                    )
            if need_q:
                wf = WindingField(_c(triangles), stream=stream)
                wf.query_gradients(
                    g,
                    _c(queries),
                    grad_q,
                    beta=beta,
                    epsilon=eps_arg,
                    stream=stream,
                    epsilon_area_scale=area_scale,
                )
        else:
            if need_t or need_eps or need_as:
                t = grad_t if need_t else _zeros(triangles.shape, triangles)
                e = _zeros(ctx.eps_grad_shape, queries)
                brute_force_winding_number_grad_wrt_geometry_triangle_soup(
                    g,
                    _c(triangles),
                    _c(queries),
                    t,
                    e,
                    epsilon=eps_arg,
                    stream=stream,
                    epsilon_area_scale=area_scale,
                )
                if need_eps:
                    grad_eps = (
                        e.reshape(ctx.eps_orig_shape)
                        if ctx.eps_orig_shape is not None
                        else e
                    )
                if need_as:
                    grad_as = (
                        e.reshape(ctx.area_scale_orig_shape)
                        if ctx.area_scale_orig_shape is not None
                        else e
                    )
            if need_q:
                brute_force_winding_numbers_grad_wrt_queries_triangle_soup(
                    g,
                    _c(triangles),
                    _c(queries),
                    grad_q,
                    epsilon=eps_arg,
                    stream=stream,
                    epsilon_area_scale=area_scale,
                )
        return grad_t, grad_q, None, None, grad_eps, None, grad_as


def winding_triangles(
    triangles: torch.Tensor,
    queries: torch.Tensor,
    *,
    beta_forward: float = -1.0,
    beta_backward: float = -1.0,
    epsilon: float | torch.Tensor = 0.0,
    mode: ModeType = "fast",
    epsilon_area_scale: float | torch.Tensor = 0.0,
) -> torch.Tensor:
    r"""Differentiable scalar winding number for an explicit triangle soup.

    Parameters
    ----------
    triangles : torch.Tensor
        ``(N, 3, 3)`` float32 CUDA; N independent triangles, vertices
        counter-clockwise seen from the front. No shared-vertex connectivity.
    queries : torch.Tensor
        ``(M, 3)`` float32 CUDA evaluation positions.
    beta_forward, beta_backward, epsilon, mode, epsilon_area_scale
        See :func:`winding_mesh`.

    Returns
    -------
    torch.Tensor
        ``(M,)`` float32 CUDA winding numbers.

    Notes
    -----
    Gradients flow to **each triangle's 3 vertices independently**, ``queries``,
    scalar or per-triangle ``epsilon``, and ``epsilon_area_scale``.
    (For shared-vertex meshes use :func:`winding_mesh`.)
    """
    return _WindingTriangles.apply(
        triangles,
        queries,
        beta_forward,
        beta_backward,
        epsilon,
        mode,
        epsilon_area_scale,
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
        epsilon_area_scale,
        dipole_kernel,
    ):
        ctx.save_for_backward(points, scaled_normals, queries)
        ctx.beta_backward = beta_backward
        n_prims = int(points.shape[0])
        (
            eps_arg,
            eps_grad_shape,
            eps_orig_shape,
            area_scale_val,
            area_scale_orig_shape,
        ) = _prepare_eps(epsilon, epsilon_area_scale, n_prims)
        ctx.eps_arg = eps_arg
        ctx.eps_grad_shape = eps_grad_shape
        ctx.eps_orig_shape = eps_orig_shape
        ctx.area_scale_val = area_scale_val
        ctx.area_scale_orig_shape = area_scale_orig_shape
        ctx.mode = mode
        ctx.adjoint_method = adjoint_method
        ctx.exact_transpose = exact_transpose
        ctx.dipole_kernel = dipole_kernel
        ctx.engine = None
        stream = _stream()
        out = _empty(queries.shape[0], queries)
        if mode == "fast":
            engine = WindingField(_c(points), _c(scaled_normals), stream=stream)
            engine.evaluate(
                _c(queries),
                out,
                beta=beta_forward,
                epsilon=eps_arg,
                stream=stream,
                epsilon_area_scale=area_scale_val,
                dipole_kernel=dipole_kernel,
            )
            if torch.is_grad_enabled() and any(
                torch.is_tensor(t) and t.requires_grad
                for t in (
                    points,
                    scaled_normals,
                    queries,
                    epsilon,
                    epsilon_area_scale,
                )
            ):
                ctx.engine = engine
        else:
            brute_force_winding_numbers_point_normal(
                _c(points),
                _c(scaled_normals),
                _c(queries),
                out,
                eps_arg,
                stream,
                True,
                area_scale_val,
                dipole_kernel,
            )
        return out

    @staticmethod
    def backward(ctx, grad_output):
        points, scaled_normals, queries = ctx.saved_tensors
        stream = _stream()
        g = _c(grad_output)
        eps_arg = ctx.eps_arg
        area_scale = ctx.area_scale_val
        beta = ctx.beta_backward
        dk = ctx.dipole_kernel
        need_p, need_n, need_q, need_eps, need_as = (
            _need(ctx, 0),
            _need(ctx, 1),
            _need(ctx, 2),
            _need(ctx, 5),
            _need(ctx, 9),
        )
        n = points.shape[0]
        m = queries.shape[0]
        grad_p = _zeros(points.shape, points) if need_p else None
        grad_n = _zeros(scaled_normals.shape, scaled_normals) if need_n else None
        grad_q = _zeros(queries.shape, queries) if need_q else None
        grad_eps = None
        grad_as = None
        if ctx.mode == "fast":
            wf = ctx.engine
            if need_p or need_n or need_eps or need_as:
                e = _zeros(ctx.eps_grad_shape, queries)
                if not (need_p or need_n) and (need_eps or need_as):
                    adj = WindingFieldAdjoint(_c(queries), g, stream=stream)
                    adj.point_normal_epsilon_gradient(
                        _c(points),
                        _c(scaled_normals),
                        e,
                        beta=beta,
                        epsilon=eps_arg,
                        stream=stream,
                        epsilon_area_scale=area_scale,
                        dipole_kernel=dk,
                    )
                else:
                    use_ts = ctx.adjoint_method == "twostage" or (
                        ctx.adjoint_method == "auto"
                        and _should_use_twostage_winding(n, m, wf is not None)
                    )
                    both = _zeros((n, 2, 3), points)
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
                            epsilon=eps_arg,
                            stream=stream,
                            exact_transpose=ctx.exact_transpose,
                            epsilon_area_scale=area_scale,
                            dipole_kernel=dk,
                        )
                    else:
                        adj = WindingFieldAdjoint(_c(queries), g, stream=stream)
                        adj.point_normal_gradients(
                            _c(points),
                            _c(scaled_normals),
                            both,
                            e,
                            beta=beta,
                            epsilon=eps_arg,
                            stream=stream,
                            method="reversed",
                            epsilon_area_scale=area_scale,
                            dipole_kernel=dk,
                        )
                    if need_p:
                        grad_p = both[:, 1, :].contiguous()  # dL/d(point)
                    if need_n:
                        grad_n = both[:, 0, :].contiguous()  # dL/d(scaled_normal)
                if need_eps:
                    grad_eps = (
                        e.reshape(ctx.eps_orig_shape)
                        if ctx.eps_orig_shape is not None
                        else e
                    )
                if need_as:
                    grad_as = (
                        e.reshape(ctx.area_scale_orig_shape)
                        if ctx.area_scale_orig_shape is not None
                        else e
                    )
            if need_q:
                if wf is None:
                    wf = WindingField(_c(points), _c(scaled_normals), stream=stream)
                wf.query_gradients(
                    g,
                    _c(queries),
                    grad_q,
                    beta=beta,
                    epsilon=eps_arg,
                    stream=stream,
                    epsilon_area_scale=area_scale,
                    dipole_kernel=dk,
                )
        else:
            if need_p or need_n or need_eps or need_as:
                both = _zeros((n, 2, 3), points)
                e = _zeros(ctx.eps_grad_shape, queries)
                brute_force_winding_number_grad_wrt_geometry_point_normal(
                    g,
                    _c(points),
                    _c(scaled_normals),
                    _c(queries),
                    both,
                    e,
                    epsilon=eps_arg,
                    stream=stream,
                    epsilon_area_scale=area_scale,
                    dipole_kernel=dk,
                )
                if need_p:
                    grad_p = both[:, 1, :].contiguous()
                if need_n:
                    grad_n = both[:, 0, :].contiguous()
                if need_eps:
                    grad_eps = (
                        e.reshape(ctx.eps_orig_shape)
                        if ctx.eps_orig_shape is not None
                        else e
                    )
                if need_as:
                    grad_as = (
                        e.reshape(ctx.area_scale_orig_shape)
                        if ctx.area_scale_orig_shape is not None
                        else e
                    )
            if need_q:
                brute_force_winding_numbers_grad_wrt_queries_point_normal(
                    g,
                    _c(points),
                    _c(scaled_normals),
                    _c(queries),
                    grad_q,
                    epsilon=eps_arg,
                    stream=stream,
                    epsilon_area_scale=area_scale,
                    dipole_kernel=dk,
                )
        return (
            grad_p,
            grad_n,
            grad_q,
            None,
            None,
            grad_eps,
            None,
            None,
            None,
            grad_as,
            None,
        )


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
    epsilon_area_scale: float | torch.Tensor = 0.0,
    dipole_kernel: DipoleKernelType = "gaussian",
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
    epsilon : float or torch.Tensor, optional
        Regularization length in world-space units: scalar float/0-D tensor
        (``<= 0`` disables) or ``(N,)`` float32 CUDA tensor for per-point
        smoothing radii (returning ``(N,)`` gradient). Default ``0.0``.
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
    epsilon_area_scale : float or torch.Tensor, optional
        Zero-extra-memory area-derived per-point regularization: when ``> 0``,
        point ``i`` uses :math:`\varepsilon_i = c\sqrt{\|n_i\|}` with exact
        chain-rule gradients flowing into ``scaled_normals`` and scalar
        ``epsilon_area_scale``. Mutually exclusive with ``epsilon > 0`` or a
        per-point ``epsilon`` tensor. Default ``0.0``.
    dipole_kernel : {"gaussian", "compact"}, optional
        Radial dipole mollifier used when ``epsilon > 0`` or
        ``epsilon_area_scale > 0``:

        * ``"gaussian"`` (default): :math:`C^\infty` Gaussian mollifier
          :math:`K_\varepsilon(r) = \pi^{-3/2}\varepsilon^{-3}e^{-r^2/\varepsilon^2}`,
          with BVH exclusion band ``R + 4 * eps`` and RMS radius
          :math:`\sqrt{3/2}\,\varepsilon`.
        * ``"compact"``: :math:`C^2` compactly supported polynomial mollifier
          :math:`K_\varepsilon(r) = \frac{105}{32\pi\varepsilon^3}(1 - r^2/\varepsilon^2)_+^2`
          (matching the triangle-mesh ``RegCompactConv`` kernel), with exact
          compact support :math:`r \le \varepsilon`, zero ``erff``/``expf``
          calls, RMS radius :math:`\varepsilon/\sqrt{3}`, and a 4x tighter BVH
          exclusion band ``R + eps`` (significantly faster at moderate/large
          ``epsilon``; set ``eps_compact ≈ 2.12 * eps_gaussian`` to match RMS
          smoothing width, which still yields an ~1.9x tighter BVH band).

    Returns
    -------
    torch.Tensor
        ``(M,)`` float32 CUDA winding numbers.

    Notes
    -----
    Gradients flow to ``points``, ``scaled_normals``, ``queries``, scalar or
    per-point ``epsilon``, and ``epsilon_area_scale``.
    Output order internally: ``point_normal_gradients`` returns
    ``[i,0]=dL/d(scaled_normal)``, ``[i,1]=dL/d(point)``; this wrapper unpacks
    them correctly.
    """
    _validate_adjoint_method(adjoint_method)
    _validate_dipole_kernel(dipole_kernel)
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
        epsilon_area_scale,
        dipole_kernel,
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
        epsilon_area_scale,
    ):
        ctx.save_for_backward(vertices, triangle_indices, payload, queries)
        ctx.beta_backward = beta_backward
        n_prims = int(triangle_indices.shape[0])
        (
            eps_arg,
            eps_grad_shape,
            eps_orig_shape,
            area_scale_val,
            area_scale_orig_shape,
        ) = _prepare_eps(epsilon, epsilon_area_scale, n_prims)
        ctx.eps_arg = eps_arg
        ctx.eps_grad_shape = eps_grad_shape
        ctx.eps_orig_shape = eps_orig_shape
        ctx.area_scale_val = area_scale_val
        ctx.area_scale_orig_shape = area_scale_orig_shape
        ctx.mode = mode
        ctx.use_kahan = use_kahan
        stream = _stream()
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
                epsilon=eps_arg,
                stream=stream,
                use_kahan=use_kahan,
                epsilon_area_scale=area_scale_val,
            )
        else:
            brute_force_payload_field_mesh(
                _c(vertices),
                _c(triangle_indices),
                _c(payload),
                _c(queries),
                out,
                eps_arg,
                stream,
                use_kahan,
                area_scale_val,
            )
        return out

    @staticmethod
    def backward(ctx, grad_output):
        vertices, triangle_indices, payload, queries = ctx.saved_tensors
        stream = _stream()
        g = _c(grad_output)
        eps_arg = ctx.eps_arg
        area_scale = ctx.area_scale_val
        beta = ctx.beta_backward
        kahan = ctx.use_kahan
        need_v, need_q, need_eps, need_payload_grad, need_as = (
            _need(ctx, 0),
            _need(ctx, 3),
            _need(ctx, 6),
            _need(ctx, 2),
            _need(ctx, 9),
        )
        grad_v = _zeros(vertices.shape, vertices) if need_v else None
        grad_q = _zeros(queries.shape, queries) if need_q else None
        grad_payload = _zeros(payload.shape, payload) if need_payload_grad else None
        grad_eps = None
        grad_as = None
        if ctx.mode == "fast":
            if need_v or need_eps or need_as:
                v = grad_v if need_v else _zeros(vertices.shape, vertices)
                e = _zeros(ctx.eps_grad_shape, queries)
                adj = PayloadFieldAdjoint(_c(queries), g, stream=stream)
                adj.mesh_gradients(
                    _c(vertices),
                    _c(triangle_indices),
                    _c(payload),
                    v,
                    e,
                    beta=beta,
                    epsilon=eps_arg,
                    stream=stream,
                    use_kahan=kahan,
                    epsilon_area_scale=area_scale,
                )
                if need_eps:
                    grad_eps = (
                        e.reshape(ctx.eps_orig_shape)
                        if ctx.eps_orig_shape is not None
                        else e
                    )
                if need_as:
                    grad_as = (
                        e.reshape(ctx.area_scale_orig_shape)
                        if ctx.area_scale_orig_shape is not None
                        else e
                    )
            if need_payload_grad:
                adj = PayloadFieldAdjoint(_c(queries), g, stream=stream)
                adj.payload_gradients_mesh(
                    _c(vertices),
                    _c(triangle_indices),
                    grad_payload,
                    beta=beta,
                    epsilon=eps_arg,
                    stream=stream,
                    use_kahan=kahan,
                    epsilon_area_scale=area_scale,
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
                    epsilon=eps_arg,
                    stream=stream,
                    use_kahan=kahan,
                    epsilon_area_scale=area_scale,
                )
        else:
            if need_v or need_eps or need_as:
                v = grad_v if need_v else _zeros(vertices.shape, vertices)
                e = _zeros(ctx.eps_grad_shape, queries)
                brute_force_payload_field_grad_wrt_geometry_mesh(
                    g,
                    _c(vertices),
                    _c(triangle_indices),
                    _c(payload),
                    _c(queries),
                    v,
                    e,
                    eps_arg,
                    stream,
                    kahan,
                    area_scale,
                )
                if need_eps:
                    grad_eps = (
                        e.reshape(ctx.eps_orig_shape)
                        if ctx.eps_orig_shape is not None
                        else e
                    )
                if need_as:
                    grad_as = (
                        e.reshape(ctx.area_scale_orig_shape)
                        if ctx.area_scale_orig_shape is not None
                        else e
                    )
            if need_payload_grad:
                brute_force_payload_field_grad_wrt_payload_mesh(
                    g,
                    _c(vertices),
                    _c(triangle_indices),
                    _c(queries),
                    grad_payload,
                    eps_arg,
                    stream,
                    kahan,
                    area_scale,
                )
            if need_q:
                brute_force_payload_field_grad_wrt_queries_mesh(
                    g,
                    _c(vertices),
                    _c(triangle_indices),
                    _c(payload),
                    _c(queries),
                    grad_q,
                    eps_arg,
                    stream,
                    kahan,
                    area_scale,
                )
        return (
            grad_v,
            None,
            grad_payload,
            grad_q,
            None,
            None,
            grad_eps,
            None,
            None,
            grad_as,
        )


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
    epsilon_area_scale: float | torch.Tensor = 0.0,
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
    beta_forward, beta_backward, epsilon, mode, epsilon_area_scale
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
    **queries**, scalar or per-triangle **epsilon**, and
    **epsilon_area_scale**. ``grad_output`` shape ``(M, D)``. The field is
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
        epsilon_area_scale,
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
        epsilon_area_scale,
    ):
        ctx.save_for_backward(triangles, payload, queries)
        ctx.beta_backward = beta_backward
        n_prims = int(triangles.shape[0])
        (
            eps_arg,
            eps_grad_shape,
            eps_orig_shape,
            area_scale_val,
            area_scale_orig_shape,
        ) = _prepare_eps(epsilon, epsilon_area_scale, n_prims)
        ctx.eps_arg = eps_arg
        ctx.eps_grad_shape = eps_grad_shape
        ctx.eps_orig_shape = eps_orig_shape
        ctx.area_scale_val = area_scale_val
        ctx.area_scale_orig_shape = area_scale_orig_shape
        ctx.mode = mode
        ctx.use_kahan = use_kahan
        stream = _stream()
        D = payload.shape[1]
        out = _empty((queries.shape[0], D), queries)
        if mode == "fast":
            engine = PayloadField(_c(triangles), _c(payload), stream=stream)
            engine.evaluate(
                _c(queries),
                out,
                beta=beta_forward,
                epsilon=eps_arg,
                stream=stream,
                use_kahan=use_kahan,
                epsilon_area_scale=area_scale_val,
            )
        else:
            brute_force_payload_field_triangle_soup(
                _c(triangles),
                _c(payload),
                _c(queries),
                out,
                eps_arg,
                stream,
                use_kahan,
                area_scale_val,
            )
        return out

    @staticmethod
    def backward(ctx, grad_output):
        triangles, payload, queries = ctx.saved_tensors
        stream = _stream()
        g = _c(grad_output)
        eps_arg = ctx.eps_arg
        area_scale = ctx.area_scale_val
        beta = ctx.beta_backward
        kahan = ctx.use_kahan
        need_t, need_q, need_eps, need_payload_grad, need_as = (
            _need(ctx, 0),
            _need(ctx, 2),
            _need(ctx, 5),
            _need(ctx, 1),
            _need(ctx, 8),
        )
        grad_t = _zeros(triangles.shape, triangles) if need_t else None
        grad_payload = _zeros(payload.shape, payload) if need_payload_grad else None
        grad_q = _zeros(queries.shape, queries) if need_q else None
        grad_eps = None
        grad_as = None
        if ctx.mode == "fast":
            if need_t or need_eps or need_as:
                t = grad_t if need_t else _zeros(triangles.shape, triangles)
                e = _zeros(ctx.eps_grad_shape, queries)
                adj = PayloadFieldAdjoint(_c(queries), g, stream=stream)
                adj.triangle_gradients(
                    _c(triangles),
                    _c(payload),
                    t,
                    e,
                    beta=beta,
                    epsilon=eps_arg,
                    stream=stream,
                    use_kahan=kahan,
                    epsilon_area_scale=area_scale,
                )
                if need_eps:
                    grad_eps = (
                        e.reshape(ctx.eps_orig_shape)
                        if ctx.eps_orig_shape is not None
                        else e
                    )
                if need_as:
                    grad_as = (
                        e.reshape(ctx.area_scale_orig_shape)
                        if ctx.area_scale_orig_shape is not None
                        else e
                    )
            if need_payload_grad:
                adj = PayloadFieldAdjoint(_c(queries), g, stream=stream)
                adj.payload_gradients_triangle(
                    _c(triangles),
                    grad_payload,
                    beta=beta,
                    epsilon=eps_arg,
                    stream=stream,
                    use_kahan=kahan,
                    epsilon_area_scale=area_scale,
                )
            if need_q:
                pf = PayloadField(_c(triangles), _c(payload), stream=stream)
                pf.query_gradients(
                    g,
                    _c(queries),
                    grad_q,
                    beta=beta,
                    epsilon=eps_arg,
                    stream=stream,
                    use_kahan=kahan,
                    epsilon_area_scale=area_scale,
                )
        else:
            if need_t or need_eps or need_as:
                t = grad_t if need_t else _zeros(triangles.shape, triangles)
                e = _zeros(ctx.eps_grad_shape, queries)
                brute_force_payload_field_grad_wrt_geometry_triangle_soup(
                    g,
                    _c(triangles),
                    _c(payload),
                    _c(queries),
                    t,
                    e,
                    eps_arg,
                    stream,
                    kahan,
                    area_scale,
                )
                if need_eps:
                    grad_eps = (
                        e.reshape(ctx.eps_orig_shape)
                        if ctx.eps_orig_shape is not None
                        else e
                    )
                if need_as:
                    grad_as = (
                        e.reshape(ctx.area_scale_orig_shape)
                        if ctx.area_scale_orig_shape is not None
                        else e
                    )
            if need_payload_grad:
                brute_force_payload_field_grad_wrt_payload_triangle_soup(
                    g,
                    _c(triangles),
                    _c(queries),
                    grad_payload,
                    eps_arg,
                    stream,
                    kahan,
                    area_scale,
                )
            if need_q:
                brute_force_payload_field_grad_wrt_queries_triangle_soup(
                    g,
                    _c(triangles),
                    _c(payload),
                    _c(queries),
                    grad_q,
                    eps_arg,
                    stream,
                    kahan,
                    area_scale,
                )
        return grad_t, grad_payload, grad_q, None, None, grad_eps, None, None, grad_as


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
    epsilon_area_scale: float | torch.Tensor = 0.0,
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
    beta_forward, beta_backward, epsilon, mode, use_kahan, epsilon_area_scale
        See :func:`payload_mesh`.

    Returns
    -------
    torch.Tensor
        ``(M, D)`` float32 CUDA blended payload.

    Notes
    -----
    Gradients flow to each triangle's 3 vertices (independently), **payload**,
    **queries**, scalar or per-triangle **epsilon**, and
    **epsilon_area_scale**.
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
        epsilon_area_scale,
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
        epsilon_area_scale,
        dipole_kernel,
    ):
        ctx.save_for_backward(points, scaled_normals, payload, queries)
        ctx.beta_backward = beta_backward
        n_prims = int(points.shape[0])
        (
            eps_arg,
            eps_grad_shape,
            eps_orig_shape,
            area_scale_val,
            area_scale_orig_shape,
        ) = _prepare_eps(epsilon, epsilon_area_scale, n_prims)
        ctx.eps_arg = eps_arg
        ctx.eps_grad_shape = eps_grad_shape
        ctx.eps_orig_shape = eps_orig_shape
        ctx.area_scale_val = area_scale_val
        ctx.area_scale_orig_shape = area_scale_orig_shape
        ctx.mode = mode
        ctx.use_kahan = use_kahan
        ctx.adjoint_method = adjoint_method
        ctx.dipole_kernel = dipole_kernel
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
                epsilon=eps_arg,
                stream=stream,
                use_kahan=use_kahan,
                epsilon_area_scale=area_scale_val,
                dipole_kernel=dipole_kernel,
            )
            if torch.is_grad_enabled() and any(
                torch.is_tensor(t) and t.requires_grad
                for t in (
                    points,
                    scaled_normals,
                    payload,
                    queries,
                    epsilon,
                    epsilon_area_scale,
                )
            ):
                ctx.engine = engine
        else:
            brute_force_payload_field_point_normal(
                _c(points),
                _c(scaled_normals),
                _c(payload),
                _c(queries),
                out,
                eps_arg,
                stream,
                use_kahan,
                area_scale_val,
                dipole_kernel,
            )
        return out

    @staticmethod
    def backward(ctx, grad_output):
        points, scaled_normals, payload, queries = ctx.saved_tensors
        stream = _stream()
        g = _c(grad_output)
        eps_arg = ctx.eps_arg
        area_scale = ctx.area_scale_val
        beta = ctx.beta_backward
        kahan = ctx.use_kahan
        dk = ctx.dipole_kernel
        need_p, need_n, need_q, need_eps, need_payload_grad, need_as = (
            _need(ctx, 0),
            _need(ctx, 1),
            _need(ctx, 3),
            _need(ctx, 6),
            _need(ctx, 2),
            _need(ctx, 10),
        )
        n = points.shape[0]
        m = queries.shape[0]
        D = payload.shape[1]
        grad_points = _zeros(points.shape, points) if need_p else None
        grad_normals = _zeros(scaled_normals.shape, scaled_normals) if need_n else None
        grad_payload = _zeros(payload.shape, payload) if need_payload_grad else None
        grad_q = _zeros(queries.shape, queries) if need_q else None
        grad_eps = None
        grad_as = None
        if ctx.mode == "fast":
            pf = ctx.engine
            adj = None
            if need_p or need_n or need_eps or need_as:
                both = _zeros((n, 2, 3), points)
                e = _zeros(ctx.eps_grad_shape, queries)
                adj = PayloadFieldAdjoint(_c(queries), g, stream=stream)
                adj.point_normal_gradients(
                    _c(points),
                    _c(scaled_normals),
                    _c(payload),
                    both,
                    e,
                    beta=beta,
                    epsilon=eps_arg,
                    stream=stream,
                    use_kahan=kahan,
                    epsilon_area_scale=area_scale,
                    dipole_kernel=dk,
                )
                if need_n:
                    grad_normals = both[:, 0, :].contiguous()  # dL/d(scaled_normal)
                if need_p:
                    grad_points = both[:, 1, :].contiguous()  # dL/d(point)
                if need_eps:
                    grad_eps = (
                        e.reshape(ctx.eps_orig_shape)
                        if ctx.eps_orig_shape is not None
                        else e
                    )
                if need_as:
                    grad_as = (
                        e.reshape(ctx.area_scale_orig_shape)
                        if ctx.area_scale_orig_shape is not None
                        else e
                    )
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
                        epsilon=eps_arg,
                        stream=stream,
                        epsilon_area_scale=area_scale,
                        dipole_kernel=dk,
                    )
                else:
                    if adj is None:
                        adj = PayloadFieldAdjoint(_c(queries), g, stream=stream)
                    adj.payload_gradients_point_normal(
                        _c(points),
                        _c(scaled_normals),
                        grad_payload,
                        beta=beta,
                        epsilon=eps_arg,
                        stream=stream,
                        use_kahan=kahan,
                        method="reversed",
                        epsilon_area_scale=area_scale,
                        dipole_kernel=dk,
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
                    epsilon=eps_arg,
                    stream=stream,
                    use_kahan=kahan,
                    epsilon_area_scale=area_scale,
                    dipole_kernel=dk,
                )
        else:
            if need_p or need_n or need_eps or need_as:
                both = _zeros((n, 2, 3), points)
                e = _zeros(ctx.eps_grad_shape, queries)
                brute_force_payload_field_grad_wrt_geometry_point_normal(
                    g,
                    _c(points),
                    _c(scaled_normals),
                    _c(payload),
                    _c(queries),
                    both,
                    e,
                    eps_arg,
                    stream,
                    kahan,
                    area_scale,
                    dk,
                )
                if need_n:
                    grad_normals = both[:, 0, :].contiguous()
                if need_p:
                    grad_points = both[:, 1, :].contiguous()
                if need_eps:
                    grad_eps = (
                        e.reshape(ctx.eps_orig_shape)
                        if ctx.eps_orig_shape is not None
                        else e
                    )
                if need_as:
                    grad_as = (
                        e.reshape(ctx.area_scale_orig_shape)
                        if ctx.area_scale_orig_shape is not None
                        else e
                    )
            if need_payload_grad:
                brute_force_payload_field_grad_wrt_payload_point_normal(
                    g,
                    _c(points),
                    _c(scaled_normals),
                    _c(queries),
                    grad_payload,
                    eps_arg,
                    stream,
                    kahan,
                    area_scale,
                    dk,
                )
            if need_q:
                brute_force_payload_field_grad_wrt_queries_point_normal(
                    g,
                    _c(points),
                    _c(scaled_normals),
                    _c(payload),
                    _c(queries),
                    grad_q,
                    eps_arg,
                    stream,
                    kahan,
                    area_scale,
                    dk,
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
            grad_as,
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
    epsilon_area_scale: float | torch.Tensor = 0.0,
    dipole_kernel: DipoleKernelType = "gaussian",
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
    beta_forward, beta_backward, epsilon, mode, use_kahan, epsilon_area_scale, dipole_kernel
        See :func:`payload_mesh` and :func:`winding_point_normals`.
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
    scalar or per-point ``epsilon``, and ``epsilon_area_scale``.
    ``point_normal_gradients`` order: ``[i,0]=dL/d(scaled_normal)``,
    ``[i,1]=dL/d(point)``.
    """
    _validate_adjoint_method(adjoint_method)
    _validate_dipole_kernel(dipole_kernel)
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
        epsilon_area_scale,
        dipole_kernel,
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
    epsilon_area_scale: float | torch.Tensor = 0.0,
) -> torch.Tensor:
    r"""Gradient w.r.t. ``epsilon`` (or ``epsilon_area_scale``) ONLY for an indexed triangle mesh.

    Returns ``(1,)`` for scalar ``epsilon`` or ``epsilon_area_scale``, or
    ``(N,)`` for per-triangle ``epsilon``. Same ``grad_output`` ``(M,)``
    ``dL/dW`` at queries as :func:`winding_mesh`.
    """
    stream = _stream()
    eps_arg, eps_grad_shape, _, area_scale_val, _ = _prepare_eps(
        epsilon, epsilon_area_scale, int(triangle_indices.shape[0])
    )
    eps_out = _zeros(eps_grad_shape, queries if torch.is_tensor(queries) else vertices)
    v = _c(vertices)
    i = _c(triangle_indices)
    q = _c(queries)
    g = _c(grad_output)
    if mode == "fast":
        adj = WindingFieldAdjoint(q, g, stream=stream)
        adj.mesh_epsilon_gradient(
            v,
            i,
            eps_out,
            beta=beta,
            epsilon=eps_arg,
            stream=stream,
            epsilon_area_scale=area_scale_val,
        )
    else:
        brute_force_winding_number_grad_wrt_epsilon_mesh(
            g,
            v,
            i,
            q,
            eps_out,
            epsilon=eps_arg,
            stream=stream,
            epsilon_area_scale=area_scale_val,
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
    epsilon_area_scale: float | torch.Tensor = 0.0,
) -> torch.Tensor:
    r"""Gradient w.r.t. ``epsilon`` (or ``epsilon_area_scale``) ONLY for an explicit triangle soup.

    Returns ``(1,)`` for scalar ``epsilon`` or ``epsilon_area_scale``, or
    ``(N,)`` for per-triangle ``epsilon``.
    """
    stream = _stream()
    eps_arg, eps_grad_shape, _, area_scale_val, _ = _prepare_eps(
        epsilon, epsilon_area_scale, int(triangles.shape[0])
    )
    eps_out = _zeros(eps_grad_shape, queries)
    t = _c(triangles)
    q = _c(queries)
    g = _c(grad_output)
    if mode == "fast":
        adj = WindingFieldAdjoint(q, g, stream=stream)
        adj.triangle_epsilon_gradient(
            t,
            eps_out,
            beta=beta,
            epsilon=eps_arg,
            stream=stream,
            epsilon_area_scale=area_scale_val,
        )
    else:
        brute_force_winding_number_grad_wrt_epsilon_triangle_soup(
            g,
            t,
            q,
            eps_out,
            epsilon=eps_arg,
            stream=stream,
            epsilon_area_scale=area_scale_val,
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
    epsilon_area_scale: float | torch.Tensor = 0.0,
    dipole_kernel: DipoleKernelType = "gaussian",
) -> torch.Tensor:
    r"""Gradient w.r.t. ``epsilon`` (or ``epsilon_area_scale``) ONLY for an oriented point cloud.

    Returns ``(1,)`` for scalar ``epsilon`` or ``epsilon_area_scale``, or
    ``(N,)`` for per-point ``epsilon``. See :func:`winding_point_normals` for
    ``dipole_kernel``.
    """
    _validate_dipole_kernel(dipole_kernel)
    stream = _stream()
    eps_arg, eps_grad_shape, _, area_scale_val, _ = _prepare_eps(
        epsilon, epsilon_area_scale, int(points.shape[0])
    )
    eps_out = _zeros(eps_grad_shape, queries)
    p = _c(points)
    n = _c(scaled_normals)
    q = _c(queries)
    g = _c(grad_output)
    if mode == "fast":
        adj = WindingFieldAdjoint(q, g, stream=stream)
        adj.point_normal_epsilon_gradient(
            p,
            n,
            eps_out,
            beta=beta,
            epsilon=eps_arg,
            stream=stream,
            epsilon_area_scale=area_scale_val,
            dipole_kernel=dipole_kernel,
        )
    else:
        brute_force_winding_number_grad_wrt_epsilon_point_normal(
            g,
            p,
            n,
            q,
            eps_out,
            epsilon=eps_arg,
            stream=stream,
            epsilon_area_scale=area_scale_val,
            dipole_kernel=dipole_kernel,
        )
    return eps_out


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
