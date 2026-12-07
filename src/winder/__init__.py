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
        brute_force_winding_number_grad_epsilon_mesh,
        brute_force_winding_number_grad_epsilon_point_normal,
        brute_force_winding_number_grad_epsilon_triangle_soup,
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
        brute_force_payload_field_grad_wrt_queries_point_normal,
        brute_force_payload_field_grad_wrt_queries_triangle_soup,
        brute_force_payload_field_grad_wrt_queries_mesh,
    )
except ImportError as e:
    import warnings

    warnings.warn(
        f"Failed to load compiled extension 'winder_module': {e}. "
        "Native C++/CUDA routines will be unavailable.",
        ImportWarning,
        stacklevel=2,
    )


__all__ = [
    "WindingField",
    "WindingFieldAdjoint",
    "PayloadField",
    "PayloadFieldAdjoint",
    "brute_force_winding_numbers_mesh",
    "brute_force_winding_numbers_point_normal",
    "brute_force_winding_numbers_triangle_soup",
    "brute_force_winding_number_grad_epsilon_mesh",
    "brute_force_winding_number_grad_epsilon_point_normal",
    "brute_force_winding_number_grad_epsilon_triangle_soup",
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
    "brute_force_payload_field_grad_wrt_queries_point_normal",
    "brute_force_payload_field_grad_wrt_queries_triangle_soup",
    "brute_force_payload_field_grad_wrt_queries_mesh",
    "types",
]
