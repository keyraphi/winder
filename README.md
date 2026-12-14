# winder

**GPU-accelerated, differentiable winding numbers and payload fields.**

[![PyPI](https://img.shields.io/pypi/v/winder.svg?label=PyPI&color=blue)](https://pypi.org/project/winder/)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/CUDA-13.3%20(sm__75--sm__121)-green)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/license-MIT-brightgreen)](./LICENSE)

> **Beta:** `winder` is usable and actively maintained; expect occasional API refinements as it approaches `1.0`.

<div align="center">
  <video src="https://github.com/user-attachments/assets/9b855b1c-bf1f-4957-92f2-1751eb4b12cf" width="100%" alt="winder demo"></video>
</div>

## What is `winder`?

The generalized winding number measures how much a surface surrounds a 3D query point (~`1` inside, ~`0` outside). Unlike signed distance fields or ray casting, it is **smooth and well-defined even on non-watertight geometry**—raw scans, open CAD surfaces, broken meshes, or oriented point clouds.

`winder` evaluates generalized winding numbers and per-primitive **payload fields** on the GPU using a BVH8 with Barnes–Hut approximation:

- **Three geometry formats:** indexed triangle meshes, explicit triangle soups, and oriented point clouds (surfels).
- **Payload fields (`D = 1..128`):** smoothly interpolate any per-primitive vector (RGB colors, neural features, semantics, …) using the same winding weights.
- **Full differentiability:** analytic gradients w.r.t. query positions, geometry (vertices or points + normals), per-primitive payloads, and the regularization scale `ε`.
- **Framework bindings & zero-copy DLPack:** drop-in autodiff wrappers for **PyTorch**, **JAX**, and **TensorFlow**, plus a zero-copy low-level CUDA API usable from any DLPack library (PyTorch, CuPy, JAX, …).

---

## Installation

### Prebuilt wheel (recommended)

```bash
pip install winder
```

A single universal wheel (`~22 MB`, `cp312-abi3` + free-threaded `3.13t`/`3.14t`) is published on PyPI with precompiled kernels for **Turing through Blackwell** (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_103`, `sm_120`, `sm_121`) plus a PTX fallback for newer GPUs. The CUDA runtime is statically linked, so **no local CUDA Toolkit installation is required**.

**Requirements for prebuilt wheels:**
- Linux `x86_64` (`manylinux_2_28`)
- Python `3.12+`
- NVIDIA GPU (`sm_75` / Turing or newer) with NVIDIA Linux driver **`>= 580`** (CUDA 13.3 runtime)

### Framework dependencies

The core `winder` extension has no heavy ML dependencies. Install the framework you plan to use alongside it:

| Module | Required runtime packages |
| :--- | :--- |
| `winder` (low-level DLPack API) | Any CUDA array library supporting DLPack (e.g., `torch`, `cupy`, `jax`, `tensorflow`) |
| `winder.torch` | `torch` (CUDA build) — or `pip install "winder[torch]"` |
| `winder.jax` | `jax` (CUDA build) — zero-copy DLPack, no CuPy or PyTorch needed |
| `winder.tensorflow` | `tensorflow` (GPU) — zero-copy DLPack, no PyTorch or CuPy needed |

### Building from source

Build from source if you are on an **older NVIDIA driver (`< 580`, e.g., CUDA 12.x)**, want a minimal binary for one specific GPU, or are developing `winder`. Requires a CUDA Toolkit (`nvcc` ≥ 12.x), CMake ≥ 3.25, and a C++20 compiler:

```bash
# Auto-detect local GPU compute capability via nvidia-smi (falls back to sm_89)
pip install --no-binary winder winder

# Target one or more explicit architectures (accepts sm89, sm_89, 89, 8.9, 89-real, 121-virtual)
WINDER_SM=sm89 pip install --no-binary winder winder
WINDER_SM="sm89,sm120" pip install --no-binary winder winder
```

CMake architecture resolution order: `-C cmake.define.CMAKE_CUDA_ARCHITECTURES` → `WINDER_SM` → `CMAKE_CUDA_ARCHITECTURES` → `nvidia-smi` → `89`.

For local development:

```bash
git clone https://github.com/keyraphi/winder.git
cd winder
pip install -e ".[dev]" --no-build-isolation
```

---

## Quick Start

### PyTorch (`winder.torch`)

Functional autodiff wrappers work directly with `torch.autograd` and automatically reuse the forward BVH in the backward pass:

```python
import torch
from winder.torch import winding_mesh, payload_mesh, winding_point_normals

# Tetrahedron mesh: (V, 3) float32 vertices, (N, 3) uint32 CCW faces
vertices = torch.tensor(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
    dtype=torch.float32, device="cuda", requires_grad=True,
)
faces = torch.tensor(
    [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    dtype=torch.uint32, device="cuda",
)
queries = torch.rand(10_000, 3, device="cuda", requires_grad=True)
epsilon = torch.tensor(0.004, device="cuda", requires_grad=True)

# 1. Differentiable scalar winding field: shape (M,)
w = winding_mesh(vertices, faces, queries, epsilon=epsilon)
w.square().mean().backward()
# Populates vertices.grad, queries.grad, and epsilon.grad

# 2. Differentiable D-dimensional payload field (e.g., per-face RGB): shape (M, D)
colors = torch.rand(len(faces), 3, device="cuda", requires_grad=True)
rgb = payload_mesh(vertices, faces, colors, queries, epsilon=epsilon)
rgb.sum().backward()
# Populates colors.grad, vertices.grad, queries.grad, and epsilon.grad

# 3. Oriented point cloud (points + area-scaled normals)
v0, v1, v2 = vertices.detach()[faces[:, 0].long()], vertices.detach()[faces[:, 1].long()], vertices.detach()[faces[:, 2].long()]
points = ((v0 + v1 + v2) / 3.0).requires_grad_(True)
scaled_normals = (0.5 * torch.cross(v1 - v0, v2 - v0, dim=-1)).requires_grad_(True)
w_pc = winding_point_normals(points, scaled_normals, queries)
w_pc.sum().backward()
```

Stateful `nn.Module` wrappers are also available for optimization loops:

```python
from winder.torch import MeshWindingField, PointNormalWindingField

field = MeshWindingField(vertices.detach(), faces)  # registers vertices as nn.Parameter
optimizer = torch.optim.Adam(field.parameters(), lr=1e-3)
loss = field(queries).square().mean()
loss.backward()
optimizer.step()
```

### JAX (`winder.jax`) and TensorFlow (`winder.tensorflow`)

Both modules mirror the exact functional API of `winder.torch` (`winding_mesh`, `winding_triangles`, `winding_point_normals`, `payload_*`, and `winding_*_epsilon`):

```python
# JAX (supports jax.grad)
import jax, jax.numpy as jnp
from winder.jax import winding_mesh

def loss_fn(v, q, eps):
    return jnp.mean(winding_mesh(v, faces, q, epsilon=eps) ** 2)

grad_v, grad_q, grad_eps = jax.grad(loss_fn, argnums=(0, 1, 2))(vertices, queries, 0.004)
```

```python
# TensorFlow (supports tf.GradientTape)
import tensorflow as tf
from winder.tensorflow import winding_mesh

eps = tf.Variable(0.004)
with tf.GradientTape() as tape:
    tape.watch([vertices, queries])
    loss = tf.reduce_mean(tf.square(winding_mesh(vertices, faces, queries, epsilon=eps)))
grad_v, grad_q, grad_eps = tape.gradient(loss, [vertices, queries, eps])
```

### Low-level CUDA API (`winder`)

Use the core C++/CUDA bindings directly when you want to **build the BVH once and evaluate many times**, control exact memory allocations, or integrate with CuPy / custom CUDA streams. All calls execute asynchronously on the provided `stream`:

```python
import torch
import winder

stream = torch.cuda.current_stream().cuda_stream

# Build BVH once, evaluate repeatedly into preallocated CUDA arrays
field = winder.WindingField(vertices, faces, stream)
out = torch.empty(len(queries), device="cuda")
field.evaluate(queries, out, stream=stream)

# Payload field (D-vector per primitive)
payload = torch.rand(len(faces), 3, device="cuda")
colors = winder.PayloadField(vertices, faces, payload, stream)
out_rgb = torch.empty((len(queries), 3), device="cuda")
colors.evaluate(queries, out_rgb, stream=stream)

# Explicit gradients w.r.t. queries (reuses `field`'s BVH)
grad_out = torch.randn(len(queries), device="cuda")
grad_q = torch.empty_like(queries)
field.query_gradients(grad_out, queries, grad_q, stream=stream)

# Explicit gradients w.r.t. mesh vertices and epsilon
adjoint = winder.WindingFieldAdjoint(queries, grad_out, stream)
grad_v = torch.empty_like(vertices)
grad_eps = torch.empty(1, device="cuda")
adjoint.mesh_gradients(vertices, faces, grad_v, grad_eps, stream=stream)
```

For **oriented point clouds**, you can also compute two-stage geometry or payload gradients directly on an existing `WindingField` or `PayloadField`—reusing its geometry BVH with **no query-BVH build**:

```python
pc_field = winder.WindingField(points, scaled_normals, stream)
pc_field.evaluate(queries, out, stream=stream)

grad_pn = torch.empty((len(points), 2, 3), device="cuda")  # [:, 0] = dL/dn, [:, 1] = dL/dp
grad_eps = torch.empty(1, device="cuda")
pc_field.geometry_gradients(grad_out, queries, grad_pn, grad_eps, stream=stream)
```

---

## Geometry & Tensor Conventions

All inputs and outputs must be **contiguous CUDA tensors on the same GPU**:

| Geometry format | Inputs | Shapes & dtypes | Notes |
| :--- | :--- | :--- | :--- |
| **Indexed mesh** (`*_mesh`) | `vertices`, `triangle_indices` | `(V, 3)` `float32`, `(N, 3)` `uint32` | Counter-clockwise outward winding |
| **Triangle soup** (`*_triangles`) | `triangles` | `(N, 3, 3)` `float32` | Independent per-triangle vertices |
| **Point cloud** (`*_point_normals`) | `points`, `scaled_normals` | `(N, 3)` `float32`, `(N, 3)` `float32` | `scaled_normals = unit_normal * surfel_area` (for a triangle: `0.5 * cross(v1 - v0, v2 - v0)`) |

- **Queries:** `(M, 3)` `float32` → scalar output `(M,)`, payload output `(M, D)`.
- **Payload:** `(N, D)` `float32` with `1 <= D <= 128` (`N` = number of triangles or points).
- **Point-cloud geometry gradient layout (low-level API):** `out_gradients` has shape **`(N, 2, 3)`**, where **`[:, 0, :]` is `dL/d(scaled_normals)`** and **`[:, 1, :]` is `dL/d(points)`**. (Framework wrappers in `winder.torch`/`jax`/`tensorflow` unpack this automatically.)

### Key Parameters

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `beta` / `beta_forward` / `beta_backward` | `-1.0` | Barnes–Hut opening criterion. Larger = more accurate & slower; **`-1.0` selects calibrated per-geometry & per-method defaults** matched across reversed and two-stage adjoints. |
| `epsilon` | `0.004` (`-1.0` for `*_point_normals`) | Dimensionless regularization scale (fraction of scene diagonal). Smooths the singularity near the surface so gradients stay well-behaved. |
| `mode` *(frameworks)* | `"fast"` | `"fast"` (BVH8 Barnes–Hut) or `"brute_force"` (exact `O(N·M)` reference). |
| `adjoint_method` / `method` *(point clouds)* | `"auto"` | `"auto"`, `"reversed"`, or `"twostage"` — see [Point-Cloud Adjoint Methods](#point-cloud-adjoint-methods--performance). |
| `exact_transpose` *(point clouds)* | `False` | When `True` in two-stage scalar winding adjoints, uses rank-3 `dL/dn` (exact transpose of the order-2 forward pass) instead of default harmonic rank-5 `dL/dn`. |
| `use_kahan` | `False` (`True` in brute-force adjoints) | Enables Kahan compensated summation for higher floating-point precision on payload and brute-force paths. |
| `stream` *(low-level)* | `0` | Raw 64-bit CUDA stream handle (e.g., `torch.cuda.current_stream().cuda_stream` or `cp.cuda.get_current_stream().ptr`). |

---

## API Reference Summary

### Framework API (`winder.torch`, `winder.jax`, `winder.tensorflow`)

| Category | Functions / Classes |
| :--- | :--- |
| **Scalar winding** | `winding_mesh`, `winding_triangles`, `winding_point_normals` |
| **Payload fields** | `payload_mesh`, `payload_triangles`, `payload_point_normals` |
| **`ε`-only gradients** *(skips per-primitive outputs)* | `winding_mesh_epsilon`, `winding_triangles_epsilon`, `winding_point_normals_epsilon` |
| **PyTorch `nn.Module`s** (`winder.torch`) | `MeshWindingField`, `TriangleWindingField`, `PointNormalWindingField` |

### Low-Level CUDA API (`winder`)

| Class | Methods |
| :--- | :--- |
| `WindingField` | `evaluate`, `query_gradients`, `geometry_gradients` *(point clouds, two-stage)* |
| `PayloadField` | `evaluate`, `query_gradients`, `payload_gradients` *(point clouds, two-stage, `D <= 8`)* |
| `WindingFieldAdjoint` | `mesh_gradients`, `triangle_gradients`, `point_normal_gradients`, `*_epsilon_gradient` |
| `PayloadFieldAdjoint` | `mesh_gradients`, `triangle_gradients`, `point_normal_gradients`, `payload_gradients_*`, `*_epsilon_gradient` |

Exact `O(N·M)` brute-force reference functions (`winder.brute_force_*`) are also exposed for every forward and gradient operation (using Kahan summation by default for adjoints).

---

## Point-Cloud Adjoint Methods & Performance

For oriented point clouds, `winder` ships two adjoint backends with **calibrated defaults (`beta = -1.0`)** so users get consistent accuracy (`~1e-5–1e-4` relative RMS on both `dL/dn` and `dL/dp`, `~1e-5–3e-4` on `dL/dv`) without manually tuning `beta`:

- **`"reversed"`:** Builds a query BVH (`O(N log M)`) with automatic subtree splitting. Fastest when `N < M` (small/medium clouds or dense grids).
- **`"twostage"`:** Reuses the geometry BVH (`O(M log N)`, zero query-BVH build) using harmonic rank-5 local expansions for both `dL/dn` and `dL/dp` (and order-2 expansions for payload gradients with `D <= 8`). Fastest on large point clouds and near-surface query regimes.
- **`"auto"` (default):** Picks the faster backend automatically based on `(N, M, D)` and whether a geometry `field` is provided.

### RTX 4090 Highlights (`beta = -1.0`, `D = 4`, point clouds)

| Mesh | Surfels `N` | Near-surface `400k` `gg` (`auto` vs `rev`) | Dense `128³` grid `gg` (`auto` vs `rev`) | `auto` `dL/dn` / `dL/dp` Rel. RMS |
| :--- | ---: | :--- | :--- | :--- |
| `bun_zipper` | 69k | `17.8 ms` (`reversed`, `1.0×`) | `7.6 ms` (`reversed`, `1.0×`) | `1.1e-5` / `1.2e-5` *(near)* |
| `Armadillo` | 346k | `51.5 ms` vs `68.6 ms` (`twostage`, **1.33×**) | `18.6 ms` (`reversed`, `1.0×`) | `1.7e-5` / `3.9e-5` *(near)* |
| `dragon_vrip` | 871k | `88.7 ms` vs `184.4 ms` (`twostage`, **2.08×**) | `42.3 ms` (`reversed`, `1.0×`) | `2.4e-5` / `8.8e-5` *(near)* |
| `happy_vrip` | 1.09M | `89.6 ms` vs `226.0 ms` (`twostage`, **2.52×**) | `51.4 ms` (`reversed`, `1.0×`) | `2.5e-5` / `1.1e-4` *(near)* |
| `lucy` | 28.1M | `280 ms` vs `5.67 s` (`twostage`, **20.2×**) | `207 ms` vs `1.22 s` (`twostage`, **5.92×**) | `1.9e-5` / `1.1e-4` *(near)* |

On `lucy` payload gradients (`pg`, `D = 4`), `auto` also switches to `twostage` for **4.41×** speedup on near-surface queries (`519 ms` vs `2.29 s`) and **2.18×** on the `128³` grid (`474 ms` vs `1.03 s`).

See [`scripts/bench/README.md`](./scripts/bench/README.md) for full tables, charts, and reproduction commands.

---

## Building Release Wheels (Maintainers)

Universal `manylinux_2_28` wheels (`cp312-abi3` + free-threaded `cp313t`/`cp314t`) and the clean `sdist` are built via Docker (`Dockerfile.dev`):

```bash
docker build -f Dockerfile.dev -t cuda13_builder .
docker run --rm -v "$(pwd)":/io cuda13_builder /io/build_wheels.sh
# Artifacts are written to wheelhouse/ (ready for `twine upload wheelhouse/*`)
```

---

## Documentation & Resources

- [Website: API reference, benchmarks & technical report](https://keyraphi.github.io/winder/)
- [`scripts/bench/`](./scripts/bench): benchmark suite and RTX 4090 reports
- [`scripts/tests/`](./scripts/tests): correctness & GPU unit test suite
- [`winder_blender_viz/`](./winder_blender_viz): Blender plugin for debugging and visualization

## Citation

```bibtex
@software{winder2026,
  author = {Raphael Braun},
  title  = {winder: GPU-accelerated differentiable winding numbers},
  year   = {2026},
  url    = {https://github.com/keyraphi/winder},
}
```

## License

MIT. See [LICENSE](./LICENSE).
