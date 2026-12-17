# winder

**GPU-accelerated, differentiable generalized winding numbers and payload fields.**

[![PyPI](https://img.shields.io/pypi/v/winder.svg?label=PyPI&color=blue)](https://pypi.org/project/winder/)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/CUDA-13.3%20(sm__75--sm__121)-green)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/license-MIT-brightgreen)](https://github.com/keyraphi/winder/blob/main/LICENSE)

> **Beta:** `winder` is usable and actively maintained; expect occasional API refinements on the way to `1.0`.

<div align="center">
  <video src="https://github.com/user-attachments/assets/9b855b1c-bf1f-4957-92f2-1751eb4b12cf" width="100%" alt="winder demo"></video>
</div>

📖 **[Documentation, Benchmarks & Technical Report](https://keyraphi.github.io/winder/)**

---

## Overview

The generalized winding number `W(q)` measures how much a surface surrounds a 3D query point (`~1` inside, `~0` outside). Unlike signed distance fields or ray casting, it stays **smooth and well-defined on non-watertight geometry**—raw scans, open CAD surfaces, broken meshes, or oriented point clouds.

`winder` evaluates generalized winding numbers and per-primitive **payload fields** on NVIDIA GPUs using a BVH8 with Barnes–Hut approximation:

- **Three geometry formats:** indexed triangle meshes, explicit triangle soups, and oriented point clouds (surfels), with a pure-`float32` cancellation-free Van Oosterom–Strackee solid-angle kernel.
- **Payload fields (`D = 1..128`):** smoothly blend any per-primitive vector `vᵢ ∈ ℝᴰ` (RGB colors, neural features, labels, …) via the winding-weighted sum `W_V(q) = Σᵢ wᵢ(q) · vᵢ` (approaches `0` outside the surface; divide by `W(q)` for normalized interpolation).
- **Exact $C^2$ regularization & adaptive scales:** world-space `epsilon` (default `0.0`, bounding-box independent) supporting scalar, per-primitive `(N,)` arrays, and zero-overhead area-derived `epsilon_area_scale` (`εᵢ = c · √Aᵢ`). Triangle meshes use exact 3D radial compact convolution (`RegCompactConv`, strict `[0, 1]` maximum principle, smooth face-interior gradients); point clouds support both default Gaussian (`"gaussian"`) and fast compact-support (`"compact"`, 4×–15× faster at large `ε`) dipole kernels.
- **Full differentiability:** analytic gradients w.r.t. query positions, geometry (vertices or points + normals), per-primitive payloads, scalar/per-primitive `ε`, and `epsilon_area_scale`.
- **Fast BVH8 + exact GPU brute-force kernels:** every forward and gradient operation is available both via the Barnes–Hut BVH8 (`mode="fast"`) and as a dedicated, optimized exact `O(N·M)` CUDA brute-force kernel (`mode="brute_force"` / `winder.brute_force_*`)—handy for small geometries, exact ground truth, or accuracy verification.
- **Framework bindings & zero-copy DLPack:** drop-in autodiff wrappers for **PyTorch**, **JAX**, and **TensorFlow**, plus a zero-copy low-level CUDA API usable with any DLPack array library.

---

## Installation

### Prebuilt Wheel (Recommended)

```bash
pip install winder
```

PyPI ships a single universal wheel (`~22 MB`, `cp312-abi3` + free-threaded `3.13t`/`3.14t`) with precompiled kernels for **Turing through Blackwell** (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_103`, `sm_120`, `sm_121`) plus a PTX fallback for newer GPUs. The CUDA runtime is statically linked, so **no local CUDA Toolkit installation is required**.

**Requirements:**
- **OS:** Linux `x86_64` (`manylinux_2_28`; Windows and macOS are not supported yet)
- **Python:** `3.12+`
- **GPU & driver:** NVIDIA GPU (`sm_75` / Turing or newer) with Linux driver **`>= 580`** *(check with `nvidia-smi`)*

> **Older NVIDIA driver (`< 580`, e.g. CUDA 12.x clusters)?** Build from source in one line — `winder` auto-detects your local GPU via `nvidia-smi`:
> ```bash
> pip install --no-binary winder winder
> ```

### Framework Support & Execution Model

The core `winder` extension has no heavy ML dependencies. Install whichever framework you use alongside it:

| Module | Required package | Execution model |
| :--- | :--- | :--- |
| `winder` *(low-level)* | Any DLPack CUDA library (`torch`, `cupy`, `jax`, `tensorflow`) | Async on caller-supplied `stream`; persistent reusable BVH |
| `winder.torch` | `torch` (CUDA) — or `pip install "winder[torch]"` | **Async** on PyTorch's current CUDA stream (zero host sync; reuses forward BVH in point-cloud backward passes) |
| `winder.jax` | `jax` (CUDA) | **Eager mode** (`jax.grad` via zero-copy DLPack; syncs device around calls; no `jax.jit` yet) |
| `winder.tensorflow` | `tensorflow` (GPU) | **Eager mode** (`tf.GradientTape` via zero-copy DLPack; syncs device around calls; no `tf.function(jit_compile=True)` yet) |

### Building from Source

Requires a CUDA Toolkit (`nvcc >= 12.x`), CMake `>= 3.25`, and a C++20 compiler:

```bash
# Auto-detect local GPU(s) via nvidia-smi (falls back to sm_89)
pip install --no-binary winder winder

# Target explicit SM(s) (accepts sm89, sm_89, 89, 8.9, 89-real, 121-virtual)
WINDER_SM=sm89 pip install --no-binary winder winder
WINDER_SM="sm89,sm120" pip install --no-binary winder winder
```

Architecture resolution priority: `-C cmake.define.CMAKE_CUDA_ARCHITECTURES` → `WINDER_SM` → `CMAKE_CUDA_ARCHITECTURES` → `nvidia-smi` → `89`.

For local development:

```bash
git clone https://github.com/keyraphi/winder.git
cd winder
pip install -e ".[dev]" --no-build-isolation
```

---

## Quick Start

### 1. Hello World (PyTorch)

```python
import torch
from winder.torch import winding_mesh

vertices = torch.tensor(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
    dtype=torch.float32, device="cuda", requires_grad=True,
)
faces = torch.tensor(
    [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    dtype=torch.uint32, device="cuda",
)
queries = torch.rand(10_000, 3, device="cuda", requires_grad=True)
# `epsilon` is in world-space units (default 0.0 = exact sharp solid angle).
# Use `winder.relative_epsilon(vertices, 0.004)` to scale from the scene extent.
epsilon = torch.tensor(0.01, device="cuda", requires_grad=True)

w = winding_mesh(vertices, faces, queries, epsilon=epsilon)  # shape (10_000,)
w.square().mean().backward()
# Populates vertices.grad, queries.grad, and epsilon.grad
```

### 2. Payload Fields, Oriented Point Clouds & Adaptive Regularization (PyTorch)

```python
import torch
import winder
from winder.torch import payload_mesh, winding_point_normals, payload_point_normals

# Per-face RGB payload field: output shape (M, 3)
colors = torch.rand(len(faces), 3, device="cuda", requires_grad=True)
eps = winder.relative_epsilon(vertices, 0.004)  # world-space scalar from scene extent
rgb = payload_mesh(vertices, faces, colors, queries, epsilon=eps)
rgb.sum().backward()

# Oriented point cloud: centroids + area-scaled normals (0.5 * cross(e1, e2))
v0 = vertices.detach()[faces[:, 0].long()]
v1 = vertices.detach()[faces[:, 1].long()]
v2 = vertices.detach()[faces[:, 2].long()]
points = ((v0 + v1 + v2) / 3.0).requires_grad_(True)
scaled_normals = (0.5 * torch.cross(v1 - v0, v2 - v0, dim=-1)).requires_grad_(True)

# Default Gaussian dipole ("gaussian") or fast C^2 compact dipole ("compact"),
# with scalar epsilon, per-primitive (N,) epsilon, or area-derived epsilon_area_scale:
w_pc = winding_point_normals(
    points, scaled_normals, queries,
    epsilon_area_scale=0.5,          # εᵢ = 0.5 * sqrt(||scaled_normalᵢ||)
    dipole_kernel="compact",         # exact support R + ε (4x-15x faster at large ε)
)
rgb_pc = payload_point_normals(
    points, scaled_normals, colors.detach().requires_grad_(True), queries, epsilon=eps
)
(w_pc.sum() + rgb_pc.sum()).backward()
```

### 3. Stateful `nn.Module` Optimization Loop (PyTorch)

```python
import torch
from winder.torch import MeshWindingField, PointNormalWindingField

field = MeshWindingField(vertices.detach(), faces, epsilon=0.01)  # registers vertices as nn.Parameter
optimizer = torch.optim.Adam(field.parameters(), lr=1e-3)

for _ in range(10):
    optimizer.zero_grad()
    loss = field(queries.detach()).square().mean()
    loss.backward()
    optimizer.step()
```

### 4. JAX & TensorFlow

Both modules expose the exact same functional API as `winder.torch`:

```python
# JAX
import jax, jax.numpy as jnp
from winder.jax import winding_mesh

verts = jnp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=jnp.float32)
faces = jnp.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=jnp.uint32)
queries = jnp.array([[0.1, 0.1, 0.1], [2.0, 2.0, 2.0]], dtype=jnp.float32)

def loss_fn(v, q, eps):
    return jnp.mean(winding_mesh(v, faces, q, epsilon=eps) ** 2)

grad_v, grad_q, grad_eps = jax.grad(loss_fn, argnums=(0, 1, 2))(verts, queries, 0.004)
```

```python
# TensorFlow
import tensorflow as tf
from winder.tensorflow import winding_mesh

with tf.device("/GPU:0"):
    verts = tf.constant([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=tf.float32)
    faces = tf.constant([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=tf.uint32)
    queries = tf.constant([[0.1, 0.1, 0.1], [2.0, 2.0, 2.0]], dtype=tf.float32)
    eps = tf.Variable(0.004, dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch([verts, queries])
        loss = tf.reduce_mean(tf.square(winding_mesh(verts, faces, queries, epsilon=eps)))
    grad_v, grad_q, grad_eps = tape.gradient(loss, [verts, queries, eps])
```

### 5. Low-Level CUDA API (Persistent BVH & Zero-Copy DLPack)

Use the core `winder` classes directly to **build the BVH once and evaluate repeatedly**, control exact buffer allocations, or integrate with CuPy / custom CUDA streams:

```python
import torch
import winder

stream = torch.cuda.current_stream().cuda_stream

# Build BVH once, evaluate repeatedly into preallocated CUDA arrays
field = winder.WindingField(vertices.detach(), faces, stream)
out = torch.empty(len(queries), device="cuda")
field.evaluate(queries.detach(), out, stream=stream)

# Payload field (D-vector per primitive)
payload = torch.rand(len(faces), 3, device="cuda")
colors = winder.PayloadField(vertices.detach(), faces, payload, stream)
out_rgb = torch.empty((len(queries), 3), device="cuda")
colors.evaluate(queries.detach(), out_rgb, stream=stream)

# Explicit gradients w.r.t. queries (reuses `field`'s BVH)
grad_out = torch.randn(len(queries), device="cuda")
grad_q = torch.empty_like(queries)
field.query_gradients(grad_out, queries.detach(), grad_q, stream=stream)

# Explicit gradients w.r.t. mesh vertices and epsilon
adjoint = winder.WindingFieldAdjoint(queries.detach(), grad_out, stream)
grad_v = torch.empty_like(vertices)
grad_eps = torch.empty(1, device="cuda")
adjoint.mesh_gradients(vertices.detach(), faces, grad_v, grad_eps, stream=stream)
```

For **oriented point clouds**, you can also compute two-stage gradients directly on an existing `WindingField` or `PayloadField`—reusing its geometry BVH with **zero query-BVH build**:

```python
pc_field = winder.WindingField(points.detach(), scaled_normals.detach(), stream)
pc_field.evaluate(queries.detach(), out, stream=stream)

grad_pn = torch.empty((len(points), 2, 3), device="cuda")  # [:, 0] = dL/dn, [:, 1] = dL/dp
grad_eps = torch.empty(1, device="cuda")
pc_field.geometry_gradients(grad_out, queries.detach(), grad_pn, grad_eps, stream=stream)
```

---

## Conventions & Common Gotchas

All inputs and outputs must be **contiguous CUDA tensors on the same GPU**:

| Geometry format | Inputs | Shapes & dtypes | Notes |
| :--- | :--- | :--- | :--- |
| **Indexed mesh** (`*_mesh`) | `vertices`, `triangle_indices` | `(V, 3)` `float32`, `(N, 3)` `uint32` | Counter-clockwise outward faces |
| **Triangle soup** (`*_triangles`) | `triangles` | `(N, 3, 3)` `float32` | Independent per-triangle vertices |
| **Point cloud** (`*_point_normals`) | `points`, `scaled_normals` | `(N, 3)` `float32`, `(N, 3)` `float32` | Area-scaled normals (`unit_normal * area`) |

- **Queries & payloads:** `queries` is `(M, 3)` `float32` → scalar output `(M,)`, payload output `(M, D)`. `payload` is `(N, D)` `float32` with `1 <= D <= 128` (`N` = triangles or points).
- **Watch out for face dtypes:** PyTorch integer tensors default to `int64` (`torch.long`); cast with `faces.to(torch.uint32)` before calling `winder` / `winder.torch`.
- **Winding sign:** Counter-clockwise outward-facing triangles give `+1` inside and `0` outside; clockwise faces flip the sign to `-1`.
- **Point-cloud normals must be area-scaled:** Passing unit normals instead of `unit_normal * surfel_area` will produce uncalibrated winding values. For triangle centroids, use `0.5 * cross(v1 - v0, v2 - v0)`.
- **Low-level point-cloud gradient layout:** `out_gradients` has shape `(N, 2, 3)` where **`[:, 0, :]` is `dL/d(scaled_normals)`** and **`[:, 1, :]` is `dL/d(points)`** (reversed from the `(points, scaled_normals)` input order). High-level wrappers (`winder.torch`/`jax`/`tensorflow`) unpack this automatically.
- **Regularization (`epsilon` & `epsilon_area_scale`):** `epsilon` is a **world-space length** (default **`0.0`** — exact unregularized kernel, bounding-box independent so deforming shapes never leak gradients through scene bounds). Pass a scalar `float` / 0-D tensor, a `(N,)` per-primitive CUDA `float32` tensor (yielding `(N,)` `grad_epsilon`), or use `epsilon_area_scale` (`εᵢ = c · √Aᵢ` with zero extra memory and exact chain-rule gradients). Use `winder.relative_epsilon(points, fraction=0.004)` if you want to initialize a fixed world-space scalar from a scene's extent. Triangle meshes use exact 3D radial compact convolution (`RegCompactConv`, strictly preserving `[0, 1]` on closed shells).

### Key Parameters

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `beta` / `beta_forward` / `beta_backward` | `-1.0` | Unified Barill et al. Barnes–Hut opening criterion `‖q − p̃‖ > max(β·R, R + b_reg)`. Higher = more accurate & slower. **`-1.0` selects calibrated defaults** (`Triangle`: `2.0 / 2.5 / 3.3`; `PointNormal`: `2.3 / 3.3 / 4.5 / 5.0 / 6.5`). |
| `epsilon` | `0.0` | World-space regularization radius: scalar `float` / 0-D tensor, or `(N,)` per-primitive `float32` CUDA tensor. `0.0` evaluates the exact unregularized kernel. |
| `epsilon_area_scale` | `0.0` | Zero-memory area-derived per-primitive scale `εᵢ = c · √Aᵢ` (mutually exclusive with `epsilon > 0`; supports differentiable scalar `c` with exact chain-rule gradients into geometry). |
| `dipole_kernel` *(point clouds)* | `"gaussian"` | `"gaussian"` (Chen et al. smooth dipole, 5th-order `t < 0.1` Taylor, `t < 4.0` cutoff, BVH band `R + 4ε`) or `"compact"` ($C^2$ compact polynomial matching `RegCompactConv`, BVH band `R + ε`, **4×–15× faster** at equal `ε` / **2.7×–4.6× faster** at matched RMS width). |
| `mode` *(frameworks)* | `"fast"` | `"fast"` (BVH8 Barnes–Hut) or `"brute_force"` (exact `O(N·M)` reference). |
| `adjoint_method` / `method` *(point clouds)* | `"auto"` | `"auto"`, `"reversed"`, or `"twostage"` — see [Adjoint Methods & Performance](#adjoint-methods--performance). |
| `exact_transpose` *(point clouds)* | `False` | In two-stage scalar winding adjoints, uses rank-3 `dL/dn` (exact transpose of the order-2 forward pass) instead of default harmonic rank-5 `dL/dn`. |
| `use_kahan` | `False` (`True` in brute-force adjoints) | Enables Kahan compensated summation for higher floating-point precision on payload and brute-force paths. |
| `stream` *(low-level)* | `0` | Raw 64-bit CUDA stream handle (e.g., `torch.cuda.current_stream().cuda_stream` or `cp.cuda.get_current_stream().ptr`). |

---

## API Overview

### Framework API (`winder.torch`, `winder.jax`, `winder.tensorflow`)

| Category | Functions / Classes |
| :--- | :--- |
| **Scalar winding** | `winding_mesh`, `winding_triangles`, `winding_point_normals` |
| **Payload fields** | `payload_mesh`, `payload_triangles`, `payload_point_normals` |
| **`ε`-only gradients** *(skips per-primitive outputs)* | `winding_mesh_epsilon`, `winding_triangles_epsilon`, `winding_point_normals_epsilon` |
| **PyTorch `nn.Module`s** (`winder.torch`) | `MeshWindingField`, `TriangleWindingField`, `PointNormalWindingField` (all support `epsilon`, `epsilon_area_scale`, and `dipole_kernel` on point clouds) |
| **Helpers** (`winder`) | `winder.relative_epsilon(geometry, fraction=0.004)` |

### Low-Level CUDA API (`winder`)

| Class | Methods |
| :--- | :--- |
| `WindingField` | `evaluate`, `query_gradients`, `geometry_gradients` *(point clouds, two-stage)* |
| `PayloadField` | `evaluate`, `query_gradients`, `payload_gradients` *(point clouds, two-stage, `D <= 8`)* |
| `WindingFieldAdjoint` | `mesh_gradients`, `triangle_gradients`, `point_normal_gradients`, `*_epsilon_gradient` |
| `PayloadFieldAdjoint` | `mesh_gradients`, `triangle_gradients`, `point_normal_gradients`, `payload_gradients_*`, `*_epsilon_gradient` |

### Optimized GPU Brute-Force Kernels

Every forward and gradient operation in `winder` also has a dedicated, optimized exact `O(N·M)` CUDA brute-force implementation (no BVH build overhead; useful for small scenes, exact evaluation, or validating Barnes–Hut accuracy):

- **In `winder.torch` / `winder.jax` / `winder.tensorflow`:** pass `mode="brute_force"` to any `winding_*`, `payload_*`, or `MeshWindingField` / `TriangleWindingField` / `PointNormalWindingField` call.
- **In the low-level `winder` API:** call `winder.brute_force_*` directly for all three geometry suffixes (`mesh`, `triangle_soup`, `point_normal`):

| Operation | Function naming pattern |
| :--- | :--- |
| **Forward (scalar / payload)** | `brute_force_winding_numbers_<geom>`, `brute_force_payload_field_<geom>` |
| **Query gradients** | `brute_force_{winding_numbers,payload_field}_grad_wrt_queries_<geom>` |
| **Geometry + `ε` gradients** | `brute_force_{winding_number,payload_field}_grad_wrt_geometry_<geom>` |
| **Payload gradients** | `brute_force_payload_field_grad_wrt_payload_<geom>` |
| **`ε`-only gradients** | `brute_force_{winding_number,payload_field}_grad_wrt_epsilon_<geom>` |

```python
# Exact GPU evaluation without building a BVH (Kahan summation enabled by default for adjoints)
out = torch.empty(len(queries), device="cuda")
winder.brute_force_winding_numbers_mesh(vertices.detach(), faces, queries.detach(), out, stream=stream)
```

---

## Adjoint Methods & Performance

For oriented point clouds, `winder` provides two geometry/payload adjoint backends with **calibrated defaults (`beta = -1.0`)** that match accuracy (`~1e-5–1e-4` relative RMS on both `dL/dn` and `dL/dp`; `~1e-5–3e-4` on `dL/dv`) without manual `beta` tuning:

- **`"reversed"`:** Builds a query BVH (`O(N log M)`) with automatic subtree splitting. Fastest when `N < M` (small/medium clouds or dense grids).
- **`"twostage"`:** Reuses the geometry BVH (`O(M log N)`, zero query-BVH build) using harmonic rank-5 local expansions for scalar geometry gradients and order-2 local expansions for payload gradients (`D <= 8`). Fastest on large point clouds and near-surface queries.
- **`"auto"` (default):** Selects `"reversed"` or `"twostage"` automatically from `(N, M, D)` and whether a geometry BVH is already available.

| Adjoint operation | Triangle mesh / soup | Point cloud (`PointNormal`) |
| :--- | :--- | :--- |
| **Scalar geometry grad** (`dL/dv` or `dL/dn, dL/dp`) | `reversed` | `auto` (`reversed` or `twostage`) |
| **Payload grad** (`dL/dpayload`) | `reversed` | `auto` (`reversed`, or `twostage` for `D <= 8`) |
| **Payload geometry grad** | `reversed` | `reversed` |
| **Query grad** (`dL/dq`) | Forward BVH traversal | Forward BVH traversal |

### RTX 4090 Highlights (`beta = -1.0`, `D = 4`, point clouds)

On typical `128³` (`2.1M` query) grids over `1M`-primitive scenes, `winder` runs **50×–500× faster than brute force** in tens of milliseconds. For point-cloud scalar geometry gradients (`gg`), `method="auto"` tracks the lower runtime envelope across both near-surface and dense-grid workloads:

| Mesh | Surfels `N` | Near-surface `400k` `gg` (`auto` vs `rev`) | Dense `128³` grid `gg` (`auto` vs `rev`) | `auto` `dL/dn` / `dL/dp` Rel. RMS *(near)* |
| :--- | ---: | :--- | :--- | :--- |
| `bun_zipper` | 69k | `17.8 ms` (`reversed`, `1.0×`) | `7.6 ms` (`reversed`, `1.0×`) | `1.1e-5` / `1.2e-5` |
| `Armadillo` | 346k | `51.5 ms` vs `68.6 ms` (`twostage`, **1.33×**) | `18.6 ms` (`reversed`, `1.0×`) | `1.7e-5` / `3.9e-5` |
| `dragon_vrip` | 871k | `88.7 ms` vs `184.4 ms` (`twostage`, **2.08×**) | `42.3 ms` (`reversed`, `1.0×`) | `2.4e-5` / `8.8e-5` |
| `happy_vrip` | 1.09M | `89.6 ms` vs `226.0 ms` (`twostage`, **2.52×**) | `51.4 ms` (`reversed`, `1.0×`) | `2.5e-5` / `1.1e-4` |
| `lucy` | 28.1M | `280 ms` vs `5.67 s` (`twostage`, **20.2×**) | `207 ms` vs `1.22 s` (`twostage`, **5.92×**) | `1.9e-5` / `1.1e-4` |

On `lucy` payload gradients (`pg`, `D = 4`), `auto` also switches to `twostage` for **4.41×** speedup on near-surface queries (`519 ms` vs `2.29 s`) and **2.18×** on the `128³` grid (`474 ms` vs `1.03 s`).

See the full RTX 4090 reports, charts, and reproduction commands in [`scripts/bench/README.md`](https://github.com/keyraphi/winder/blob/main/scripts/bench/README.md).

---

## Resources

- [Documentation, API reference & technical report](https://keyraphi.github.io/winder/)
- [Benchmark suite & RTX 4090 results](https://github.com/keyraphi/winder/tree/main/scripts/bench)
- [Correctness & GPU unit tests](https://github.com/keyraphi/winder/tree/main/scripts/tests)
- [Blender visualization plugin](https://github.com/keyraphi/winder/tree/main/winder_blender_viz)

<details>
<summary><b>Maintainers: building universal PyPI release wheels</b></summary>

```bash
docker build -f Dockerfile.dev -t cuda13_builder .
docker run --rm -v "$(pwd)":/io cuda13_builder /io/build_wheels.sh
# Outputs clean sdist + manylinux_2_28 cp312-abi3 / cp313t / cp314t wheels in wheelhouse/
twine upload wheelhouse/*
```

</details>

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

MIT. See [LICENSE](https://github.com/keyraphi/winder/blob/main/LICENSE).
