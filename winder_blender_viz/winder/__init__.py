from . import types

try:
    from .winder_module import (
        WindingField,
        WindingFieldAdjoint,
        PayloadField,
        PayloadFieldAdjoint,
        brute_force_winding_numbers_mesh,
        brute_force_winding_numbers_point_normal,
        brute_force_winding_numbers_triangle_soup,
        brute_force_winding_number_grad_wrt_epsilon_mesh,
        brute_force_winding_number_grad_wrt_epsilon_point_normal,
        brute_force_winding_number_grad_wrt_epsilon_triangle_soup,
        brute_force_winding_number_grad_wrt_geometry_mesh,
        brute_force_winding_number_grad_wrt_geometry_point_normal,
        brute_force_winding_number_grad_wrt_geometry_triangle_soup,
        brute_force_winding_numbers_grad_wrt_queries_point_normal,
        brute_force_winding_numbers_grad_wrt_queries_triangle_soup,
        brute_force_winding_numbers_grad_wrt_queries_mesh,
        brute_force_payload_field_point_normal,
        brute_force_payload_field_triangle_soup,
        brute_force_payload_field_mesh,
        brute_force_payload_field_grad_wrt_payload_point_normal,
        brute_force_payload_field_grad_wrt_payload_triangle_soup,
        brute_force_payload_field_grad_wrt_payload_mesh,
        brute_force_payload_field_grad_wrt_geometry_point_normal,
        brute_force_payload_field_grad_wrt_geometry_triangle_soup,
        brute_force_payload_field_grad_wrt_geometry_mesh,
        brute_force_payload_field_grad_wrt_epsilon_point_normal,
        brute_force_payload_field_grad_wrt_epsilon_triangle_soup,
        brute_force_payload_field_grad_wrt_epsilon_mesh,
        brute_force_payload_field_grad_wrt_queries_point_normal,
        brute_force_payload_field_grad_wrt_queries_triangle_soup,
        brute_force_payload_field_grad_wrt_queries_mesh,
        _should_use_twostage_winding,
        _should_use_twostage_payload,
    )
except ImportError as e:
    import warnings

    warnings.warn(
        f"Failed to load compiled extension 'winder_module': {e}. "
        "Native C++/CUDA routines will be unavailable.",
        ImportWarning,
        stacklevel=2,
    )


def relative_epsilon(geometry, fraction: float = 0.004) -> float:
    """Compute a fixed world-space ``epsilon`` from a geometry's bounding-box extent.

    Returns ``fraction * max(extent_x, extent_y, extent_z)`` (falling back to
    ``fraction`` if the geometry is empty or has zero extent). Accepts PyTorch
    tensors, JAX arrays, TensorFlow tensors, NumPy arrays, or any array-like of
    shape ``(..., 3)``.

    Call this once before a differentiable optimization loop so ``epsilon``
    remains constant in world-space units as vertices or points move.
    """
    pts = geometry
    # Detach framework tensors without importing optional frameworks
    if hasattr(pts, "detach"):
        pts = pts.detach()
    if hasattr(pts, "reshape"):
        pts = pts.reshape(-1, 3)
        if pts.shape[0] == 0:
            return float(fraction)
        pmin = pts.min(axis=0)
        pmax = pts.max(axis=0)
        # PyTorch returns (values, indices) namedtuples from .min(dim/axis)
        if hasattr(pmin, "values"):
            pmin = pmin.values
        if hasattr(pmax, "values"):
            pmax = pmax.values
        extent = pmax - pmin
        max_dim = float(extent.max().item() if hasattr(extent.max(), "item") else extent.max())
    else:
        import numpy as np

        arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        if arr.shape[0] == 0:
            return float(fraction)
        max_dim = float(np.max(arr.max(axis=0) - arr.min(axis=0)))

    if not (max_dim > 1e-20) or max_dim != max_dim:
        max_dim = 1.0
    return float(fraction) * max_dim


__all__ = [
    "relative_epsilon",
    "WindingField",
    "WindingFieldAdjoint",
    "PayloadField",
    "PayloadFieldAdjoint",
    "brute_force_winding_numbers_mesh",
    "brute_force_winding_numbers_point_normal",
    "brute_force_winding_numbers_triangle_soup",
    "brute_force_winding_number_grad_wrt_epsilon_mesh",
    "brute_force_winding_number_grad_wrt_epsilon_point_normal",
    "brute_force_winding_number_grad_wrt_epsilon_triangle_soup",
    "brute_force_winding_number_grad_wrt_geometry_mesh",
    "brute_force_winding_number_grad_wrt_geometry_point_normal",
    "brute_force_winding_number_grad_wrt_geometry_triangle_soup",
    "brute_force_winding_numbers_grad_wrt_queries_point_normal",
    "brute_force_winding_numbers_grad_wrt_queries_triangle_soup",
    "brute_force_winding_numbers_grad_wrt_queries_mesh",
    "brute_force_payload_field_point_normal",
    "brute_force_payload_field_triangle_soup",
    "brute_force_payload_field_mesh",
    "brute_force_payload_field_grad_wrt_payload_point_normal",
    "brute_force_payload_field_grad_wrt_payload_triangle_soup",
    "brute_force_payload_field_grad_wrt_payload_mesh",
    "brute_force_payload_field_grad_wrt_geometry_point_normal",
    "brute_force_payload_field_grad_wrt_geometry_triangle_soup",
    "brute_force_payload_field_grad_wrt_geometry_mesh",
    "brute_force_payload_field_grad_wrt_epsilon_point_normal",
    "brute_force_payload_field_grad_wrt_epsilon_triangle_soup",
    "brute_force_payload_field_grad_wrt_epsilon_mesh",
    "brute_force_payload_field_grad_wrt_queries_point_normal",
    "brute_force_payload_field_grad_wrt_queries_triangle_soup",
    "brute_force_payload_field_grad_wrt_queries_mesh",
    "types",
]
