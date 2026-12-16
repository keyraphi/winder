## Correctness tests

The scripts here are used to verify the correctness of the implementations.
The brute force implementations are tested against torch.autograd implementations.
The fast Barnes Hut schemes are tested against the brute force implementations.

### test_brute_force_payload_forward.py
Tests the following functions against float64 implementations (via `_ref_kernels.py`, covering `RegCompactConv`, Gaussian & compact dipoles, per-primitive `(N,)` epsilon, and `epsilon_area_scale`):

* brute_force_payload_field_point_normal
* brute_force_payload_field_triangle_soup
* brute_force_payload_field_mesh

Also verifies that the payload implementation for D=1 equals the winding numbers implementation.

### test_brute_force_payload_grad_wrt_everything.py
Tests the following functions against float64 `torch.autograd` implementations (via `_ref_kernels.py`):

* brute_force_payload_field_grad_wrt_payload_point_normal
* brute_force_payload_field_grad_wrt_payload_triangle_soup
* brute_force_payload_field_grad_wrt_payload_mesh
* brute_force_payload_field_grad_wrt_geometry_point_normal
* brute_force_payload_field_grad_wrt_geometry_triangle_soup
* brute_force_payload_field_grad_wrt_geometry_mesh
* brute_force_payload_field_grad_wrt_queries_point_normal
* brute_force_payload_field_grad_wrt_queries_triangle_soup
* brute_force_payload_field_grad_wrt_queries_mesh

Also verifies consistency to winding number implementations (scalar) for D=1, per-primitive `(N,)` epsilon, `epsilon_area_scale`, and `dipole_kernel="compact"`.

### test_brute_force_winding.py
Tests the following functions against float64 `torch.autograd` implementations (via `_ref_kernels.py`):

* brute_force_winding_numbers_triangle_soup / _mesh / _point_normal
* brute_force_winding_number_grad_wrt_geometry_triangle_soup / _mesh / _point_normal
* brute_force_winding_numbers_grad_wrt_queries_triangle_soup / _mesh / _point_normal
* per-primitive `(N,)` epsilon, `epsilon_area_scale`, and `dipole_kernel="compact"`


### payload_forward.py
Tests the forward functions in PayloadField against the brute force implementations with timing comparisons.

Consistency checks with the winding numbers engine for D=1.

### payload_grad_wrt_geometry.py
Tests the gradients wrt. geometry in PayloadFieldGeometryGradient against the brute force implementations with timing comparisons.

Consistency checks with the winding numbers gradient engine for D=1.

### payload_grad_wrt_payload.py
Tests the gradients wrt. the payload in PayloadFieldGeometryGradient against the brute force implementations with timing comparisons.

### payload_grad_wrt_query.py
Tests the gradients wrt. queries in PayloadField against the brute force implementations with timing comparisions.

### winding_forward.py
Tests the forward functions in WindingField against the brute force implementations with timing comparisons.

### winding_grad_wrt_everything.py
Tests the query gradients in WindingField and the GradEngine for the gradients wrt. geometry against the brute force implementations.
