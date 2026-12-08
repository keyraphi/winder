# winder

**GPU-accelerated, differentiable winding numbers and payload fields.**

[![PyPI](https://img.shields.io/pypi/v/winder.svg?label=PyPI&color=blue)](https://pypi.org/project/winder/)
[![Python](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/CUDA-13.3-green)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/license-MIT-brightgreen)](./LICENSE)

> ⚠️ **Beta.** The API is usable and in active development, so expect additions and the occasional rename.


<div align="center">
  <video src="https://github.com/user-attachments/assets/9b855b1c-bf1f-4957-92f2-1751eb4b12cf" width="100%" alt="winder demo"></video>
</div>

## What is winder?

The generalized winding number tells you how much a surface "surrounds" a point. It is a smooth inside/outside indicator that, unlike SDFs or ray casting, **still works on meshes that are not watertight** (scans, CAD exports, broken or partial geometry).

`winder` evaluates it on the GPU for triangle meshes, triangle soups and oriented point clouds, using a BVH with Barnes–Hut-style approximation. You get:

- **Fast winding numbers** for millions of queries against millions of primitives.
- **Payload fields**: blend any per-primitive D-vector (colors, features, labels, …) into a smooth field with the same robustness.
- **Gradients** with respect to query positions, geometry, per-primitive payloads and the regularization scale ε.
- **Zero-copy interop** with PyTorch, Tensorflow, CuPy and anything else that speaks DLPack.

## Installation

**Requirements:** Linux (`x86_64`), Python 3.12+, and an NVIDIA GPU with up-to-date CUDA drivers.

### Option 1: Install a Precompiled Wheel (Recommended)

Precompiled wheels are published on PyPI per GPU architecture (`sm_XX`). Install **only one** package matching your GPU—they all provide the same `winder` module and cannot be installed side-by-side:

| Package | Architecture | Compute Capability | Example GPUs |
| :--- | :--- | :--- | :--- |
| `pip install winder-sm75` | Turing | `sm_75` | RTX 20-series, T4 |
| `pip install winder-sm80` | Ampere | `sm_80` | A100 |
| `pip install winder-sm86` | Ampere | `sm_86` | RTX 30-series |
| `pip install winder-sm89` | Ada Lovelace | `sm_89` | RTX 40-series, L4 |
| `pip install winder-sm90` | Hopper | `sm_90` | H100, H200 |
| `pip install winder-sm100` | Blackwell | `sm_100` | B200, GB200 |
| `pip install winder-sm103` | Blackwell Ultra | `sm_103` | B300, GB300 |
| `pip install winder-sm120` | Blackwell | `sm_120` | RTX 50-series, RTX PRO Blackwell |
| `pip install winder-sm121` | Blackwell | `sm_121` | DGX Spark / GB10 |

> **Tip:** Not sure which architecture you have? Run:
> ```bash
> nvidia-smi --query-gpu=compute_cap --format=csv,noheader
> ```
> For example, `8.9` corresponds to `winder-sm89`.

### Option 2: Build from Source

The base `winder` package is distributed as a source package (`sdist`) and compiles locally for your GPU upon installation (requires the CUDA Toolkit / `nvcc` and a C++20 compiler):

```bash
# Auto-detect all visible local GPUs via nvidia-smi (falls back to sm_89)
pip install winder

# Target a specific architecture (accepts sm89, sm_89, 89, 8.9, 89-real, 120a, etc.)
WINDER_SM=sm89 pip install winder

# Target multiple architectures in a single fatbin (comma, space, or semicolon separated)
WINDER_SM="sm89,sm120" pip install winder
```

Standard CMake overrides are also supported (resolution priority: `-C cmake.define.CMAKE_CUDA_ARCHITECTURES` → `WINDER_SM` → `CMAKE_CUDA_ARCHITECTURES` → `nvidia-smi` → `89`):

```bash
CMAKE_CUDA_ARCHITECTURES="89;120" pip install winder
# or
pip install winder -C cmake.define.CMAKE_CUDA_ARCHITECTURES="89;120"
```

## Quick start

### Differentiable framework bindings (`PyTorch`, `JAX`, `TensorFlow`)

Winder provides native autodiff wrappers under `winder.torch`, `winder.jax`, and `winder.tensorflow` that plug directly into standard gradient loops without manual stream management or buffer allocation:

```python
import torch
from winder.torch import winding_mesh, payload_mesh

# Tetrahedron mesh: (K, 3) float32 vertices and (N, 3) uint32 faces
vertices = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                        dtype=torch.float32, device="cuda", requires_grad=True)
faces = torch.tensor([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
                     dtype=torch.uint32, device="cuda")

queries = torch.rand(10_000, 3, device="cuda", requires_grad=True)
epsilon = torch.tensor(0.05, device="cuda", requires_grad=True)

# Differentiable scalar winding field (approx. 1 inside, 0 outside)
w = winding_mesh(vertices, faces, queries, epsilon=epsilon)
w.sum().backward()
# Gradients are now populated in vertices.grad, queries.grad, and epsilon.grad

# Differentiable D-dimensional payload field (e.g. per-triangle RGB)
colors = torch.rand(len(faces), 3, device="cuda", requires_grad=True)
field_rgb = payload_mesh(vertices, faces, colors, queries, epsilon=epsilon)
field_rgb.sum().backward()
```

The same functional API (`winding_mesh`, `winding_triangle_soup`, `winding_point_normal`, and `payload_*` counterparts) is available in `winder.jax` (compatible with `jax.jit` and `jax.grad`) and `winder.tensorflow` (`tf.GradientTape`).

---

### Low-level CUDA API (zero-copy & persistent BVH)

When you want to build the BVH once and reuse it across many evaluations—or integrate with any DLPack/CUDA array library—use the core C++/CUDA bindings directly. All calls are asynchronous on the CUDA stream you pass in:

```python
import torch
import winder

stream = torch.cuda.current_stream().cuda_stream

vertices = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                        dtype=torch.float32, device="cuda")
faces = torch.tensor([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
                     dtype=torch.uint32, device="cuda")
queries = torch.rand(1_000_000, 3, device="cuda")

# Build the BVH once, then evaluate as often as you like
field = winder.WindingField(vertices, faces, stream)

out = torch.empty(len(queries), device="cuda")  # preallocate output in your framework
field.evaluate(queries, out, stream=stream)     # out[j] = winding number at queries[j]
```

Triangle soups `(N, 3, 3)` and point clouds (`points`, `scaled_normals`) are constructed the same way. `beta` trades speed for accuracy (Barnes–Hut opening criterion) and `epsilon` sets the regularization scale.

#### Payload fields

Attach a `D`-vector to every primitive and evaluate a smooth `D`-dimensional field:

```python
payload = torch.rand(len(faces), 3, device="cuda")  # e.g. RGB per triangle

colors = winder.PayloadField(vertices, faces, payload, stream)
out = torch.empty(len(queries), 3, device="cuda")
colors.evaluate(queries, out, stream=stream)
```

#### Explicit gradients

For custom backward passes, dedicated engines consume the upstream adjoint `dL/d(output)`:

```python
grad_out = torch.randn(len(queries), device="cuda")  # dL/d(winding numbers)

# w.r.t. query positions
grad_q = torch.empty_like(queries)
field.query_gradients(grad_out, queries, grad_q, stream=stream)

# w.r.t. geometry (and ε); queries + grad_out are fixed for the adjoint engine
adjoint = winder.WindingFieldAdjoint(queries, grad_out, stream)
grad_v = torch.empty_like(vertices)
grad_eps = torch.empty(1, device="cuda")
adjoint.mesh_gradients(vertices, faces, grad_v, grad_eps, stream=stream)
```

| Gradient w.r.t. | Scalar winding number | Payload field |
| :--- | :--- | :--- |
| **Query positions** | `WindingField.query_gradients` | `PayloadField.query_gradients` |
| **Geometry and ε** | `WindingFieldAdjoint.mesh_gradients`<br>`.triangle_gradients`<br>`.point_normal_gradients` | `PayloadFieldAdjoint.mesh_gradients`<br>`.triangle_gradients`<br>`.point_normal_gradients` |
| **Per-primitive payload** | n/a | `PayloadFieldAdjoint.payload_gradients_mesh`<br>`.payload_gradients_triangle`<br>`.payload_gradients_point_normal` |
| **ε only** *(no per-primitive outputs)* | `WindingFieldAdjoint.mesh_epsilon_gradient`<br>`.triangle_epsilon_gradient`<br>`.point_normal_epsilon_gradient` | `PayloadFieldAdjoint.mesh_epsilon_gradient`<br>`.triangle_epsilon_gradient`<br>`.point_normal_epsilon_gradient` |

**Gradient w.r.t. ε only.** When you don't need per-primitive gradients, use the faster epsilon-only entry points—they compute `dL/dε` without accumulating or scattering per-primitive outputs (`grad_eps` shape `(1,)`):

```python
adjoint = winder.WindingFieldAdjoint(queries, grad_out, stream)
grad_eps = torch.empty(1, device="cuda")

adjoint.mesh_epsilon_gradient(vertices, faces, grad_eps, stream=stream)
# or: adjoint.triangle_epsilon_gradient(triangles, grad_eps, stream=stream)
# or: adjoint.point_normal_epsilon_gradient(points, scaled_normals, grad_eps, stream=stream)
```

Exact brute-force reference implementations (`winder.brute_force_*`) are also included for epsilon only:

```python
winder.brute_force_winding_number_grad_wrt_epsilon_mesh(grad_out, vertices, faces, queries, grad_eps, stream=stream)
winder.brute_force_winding_number_grad_wrt_epsilon_triangle_soup(grad_out, triangles, queries, grad_eps, stream=stream)
winder.brute_force_winding_number_grad_wrt_epsilon_point_normal(grad_out, points, scaled_normals, queries, grad_eps, stream=stream)

# Payload field (grad_out is (M, D); per-primitive payloads; output is dL/dε only)
payload_adjoint = winder.PayloadFieldAdjoint(queries, grad_out, stream)
payload_adjoint.mesh_epsilon_gradient(vertices, faces, payload, grad_eps, stream=stream)   # or
payload_adjoint.triangle_epsilon_gradient(triangles, payload, grad_eps, stream=stream)     # or
payload_adjoint.point_normal_epsilon_gradient(points, scaled_normals, payload, grad_eps, stream=stream)

winder.brute_force_payload_field_grad_wrt_epsilon_mesh(grad_out, vertices, faces, payload, queries, grad_eps, stream=stream)
winder.brute_force_payload_field_grad_wrt_epsilon_triangle_soup(grad_out, triangles, payload, queries, grad_eps, stream=stream)
winder.brute_force_payload_field_grad_wrt_epsilon_point_normal(grad_out, points, scaled_normals, payload, queries, grad_eps, stream=stream)
```

### Adjoint tuning switches (environment variables)

Read at every adjoint call; unset means the default.

| Variable | Values | Effect |
|---|---|---|
| `WINDER_SPLIT` | integer ≥ 1 | Number of query subtrees each geometry tile is split over in the point-normal winding adjoint and the payload-w.r.t.-payload adjoint. Default: automatic (1 when there are enough geometry tiles to fill the GPU). `1` = no split. |
| `WINDER_ADJOINT` | `twostage`, `twostage_scatter`, `twostage_deferred` | Two-stage adjoint for point clouds (`WindingFieldAdjoint.point_normal_gradients`, and payload gradients with payload dimension ≤ 8): queries walk the geometry tree and deposit local expansions, then every point gathers from its ancestors. In our measurements (one GPU, bumpy-sphere test cloud) it was faster than the default reversed adjoint from about 3·10⁵ points and slower below 10⁵. Its error at a given `beta` is not the same as the reversed adjoint's; compare at equal error, not equal `beta`. Default: reversed adjoint. |
| `WINDER_TS_DP_ORDER` | `2` | Two-stage only: drop the third-order term of the position gradient (faster, position gradient one order less accurate than the normal gradient). Default: third order. |
| `WINDER_TWOSTAGE_CACHE` | any | Two-stage only, benchmarking aid: reuse the geometry tree of the previous call if the geometry pointers and count are unchanged. Only valid if the data behind the pointers did not change. |

The brute-force adjoints (`brute_force_*_grad_wrt_geometry_*`, `brute_force_*_grad_epsilon_*`, `brute_force_payload_field_grad_wrt_payload_*`) use Kahan summation by default (`use_kahan=True`), so they can serve as the reference for the tree adjoints at large sizes.


## Performance

Numbers from one **RTX 4090** run (FP32, default parameters, D = 4 payload, **SM89**), 2.1 M queries (128³ grid), triangle mesh, `seed=42`, default `beta` + `epsilon`. Brute force is the exact O(N·M) GPU kernel. **Geometry gradient** = payload-field geometry gradient; query-gradient + scalar-geometry + epsilon breakdowns aren't in this table.

| Mesh | Triangles | Winding number | Payload field | Geometry gradient | Payload gradient |
|:--|--:|--:|--:|--:|--:|
| Armadillo | 345 k | 10.40 ms (**4,257×**) | 30.95 ms (**1,765×**) | 69.54 ms (**106×**) | 29.50 ms (**135×**) |
| Dragon | 871 k | 11.17 ms (**9,968×**) | 31.48 ms (**4,367×**) | 826.50 ms (**21.4×**) | 836.23 ms (**10.6×**) |
| Lucy | 28 M | 13.24 ms (**270,338×**) | 29.83 ms (**173,698×**) | 5.28 s (**107×**) | 2.26 s (**123×**) |

Speedups are relative to exact brute force, which is timed on a smaller grid and extrapolated. **Accuracy.** Winding-number relative RMS on the accuracy check grid: Armadillo **~0.26 %**, Dragon **~0.40 %**, Lucy **~0.54 %**; across scalar + payload + query + geometry + payload + epsilon checks, *worst per-mesh relative RMS* is higher (Armadillo ~.045, Dragon ~.065, Lucy ~.067 for D=4 mesh; per-mode results vary). Claimed "typically within ~1 % relative RMS of the exact result at the default `beta`" refers to **winding-number forward accuracy**, not every operation.

**Verified run.** `scripts/bench/bench_winder.py <stanford>/reconstructions --d-payload 4 8 --geometry mesh soup pn --seed 42`. Runs **`mesh`, `soup`, `pn`.** **`D=4,8`.** Full per-mesh tables, accuracy-vs-speed curves, results on other GPUs, and the benchmark methodology are on the [project website](https://keyraphi.github.io/winder/).

To reproduce locally, download the models from the [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/), unpack them into one directory, and point the benchmark script at it:

```bash
python scripts/bench/bench_winder.py /path/to/unpacked/models --d-payload 4 -o results.md
```

## Documentation

- 📖 [Website: API reference, benchmarks and technical report](https://keyraphi.github.io/winder/)
- 📊 [`scripts/bench/`](./scripts/bench): benchmark script
- ✅ [`scripts/tests/`](./scripts/tests): correctness tests (see its README)
- 🎨 [`winder_blender_viz/`](./winder_blender_viz): rudimentary Blender plugin used for debugging and visualization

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
