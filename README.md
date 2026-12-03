# winder

**GPU-accelerated differentiable winding numbers — and their vector-valued payloads.**

[![PyPI](https://img.shields.io/pypi/v/winder.svg?label=PyPI&color=blue)](https://pypi.org/project/winder/)
[![Python](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/CUDA-13.3-green)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/license-MIT-brightgreen)](./LICENSE)

> ⚠️ **Beta**: the API is stable enough to build on but pre-1.0. Expect additions, not breakage.

<!--
  VIDEO DEMO
  ──────────
  media/readme.mp4 shows the Stanford bunny, its winding-number field, its
  iso-surface, the same pipeline on a 50%-broken mesh, the payload-field
  pipeline (D=3 checkerboard colors), and gradient field lines / quivers.

  GitHub README rendering of <video> is spotty. If the embed shows up as a
  broken player on github.com, either:
    - upload media/readme.mp4 via the GitHub issue-attachment UI to get a
      https://user-images.githubusercontent.com/... URL and paste that into
      <source src="...">, or
    - convert to a looping GIF (`ffmpeg -i readme.mp4 -vf "fps=15,scale=720:-1" readme.gif`)
      and swap the <source> tag for `![demo](media/readme.gif)`.
-->
<video controls autoplay loop muted playsinline width="100%">
  <source src="media/readme.mp4" type="video/mp4">
  <a href="media/readme.mp4">Download the demo video (media/readme.mp4)</a>
</video>

The demo walks through, in order: **(1)** a triangle mesh; **(2)** its
winding-number field as a volume; **(3)** the winding-number iso-surface;
**(4)–(6)** the same three steps on a copy of the mesh with 50% of triangles
removed; **(7)–(9)** the D=3 payload field (checkerboard colors) and its
iso-surface; **(10)–(12)** the same payload pipeline on the broken mesh;
**(13)** field lines of query gradients for the broken mesh; **(14)** field
lines of query gradients for the broken payload field; **(15)** geometry
gradients of the broken mesh drawn as a quiver at vertex positions.

Compute winding numbers for millions of queries against millions of triangles,
with **exact** brute-force or **BVH-accelerated** traversal, on the GPU, and
differentiate through any of {geometry positions, query positions, payloads,
regularization scale}. Robust to non-watertight scans.

> 🔥 **Up to 65,000× faster than GPU brute-force** on real scans, with
> relative RMS error under 1.5% (default parameters). See [benchmarks](#benchmarks).

---

## Why winder?

Winding numbers are a smooth, differentiable indicator of *inside vs outside*
that **doesn't require watertight meshes** — the classical failure mode of
SDF-based and ray-casting-based approaches. `winder` gives you the same
robustness on the GPU, and lets you backpropagate through it.

| | `winder` | CPU libigl | SDF / ray casting | GPU brute force |
|---|:---:|:---:|:---:|:---:|
| GPU acceleration | ✅ | ❌ | ⚠️ | ✅ |
| Robust to non-watertight meshes | ✅ | ✅ | ❌ | ✅ |
| Differentiable w.r.t. vertices | ✅ | ❌ | ⚠️ | ✅ |
| Differentiable w.r.t. query positions | ✅ | ❌ | ⚠️ | ✅ |
| Vector-valued outputs (payloads) | ✅ | ❌ | ❌ | ❌ |
| Asymptotic complexity | O(log N · M) | O(log N · M) | O(log N · M) | O(N · M) |

---

## Installation

```bash
pip install winder --pre
```

**System requirements**

- **OS**: Linux x86_64 (ManyLinux 2.28+)
- **GPU**: NVIDIA GPU
- **Driver**: supporting CUDA 13.3 or newer — the wheel bundles the CUDA 13 runtime, so you don't need the toolkit installed, only a recent driver.
- **Python**: 3.12 for the pre-built wheel. Other versions (≥3.10) build from source and require the CUDA 13.3 toolkit + `gcc-toolset-13`.

Interop via DLPack means `winder` works with **PyTorch, JAX, CuPy**, and anything else that speaks DLPack — no host round-trips.

---

## Quick start

```python
import torch
import winder

device = torch.device("cuda:0")
stream = torch.cuda.current_stream().cuda_stream

# A single triangle. Any mesh works.
triangles = torch.tensor([[
    [0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
]], dtype=torch.float32, device=device)

queries = torch.rand((1_000_000, 3), dtype=torch.float32, device=device)

# Build the BVH once; reuse for many queries.
engine = winder.WindingNumberEngine(triangles, stream)

out = torch.empty(queries.shape[0], dtype=torch.float32, device=device)
engine.compute(queries, out, beta=-1.0, epsilon=0.004, stream=stream)

print(out.shape)  # torch.Size([1000000])
```

The reference O(N·M) implementation is available side-by-side for correctness
checks:

```python
ref = torch.empty_like(out)
winder.brute_force_winding_numbers_triangle_soup(
    triangles, queries, ref, epsilon=0.004, stream=stream,
)
```

---

## Benchmarks

All benchmarks below were run with `bench/bench_meshes.py` on an NVIDIA A100-80GB
(FP32, default parameters: `epsilon=0.004`, `beta=-1` → per-geometry default
`beta=2.0` for triangles). **Queries**: a regular 128³ = 2,097,152 grid
spanning the mesh bounding box +5%. **Brute-force** timings are measured on a
16³ = 4,096-query grid and extrapolated ×512 to the full 128³ grid; brute
force is exactly linear in `M`, so this extrapolation is exact up to constant
overhead. **Fast** timings are end-to-end GPU time for one forward call,
excluding the one-time BVH build.

"Rel. RMS" is `RMS(fast − brute) / RMS(brute)`, i.e. the relative magnitude of
the approximation error.

<!--
  ─────────────────────────────────────────────────────────────────────────────
  HEADLINE number update: when D=4 results are in, replace the phrase
  "up to 65,000×" above and the corresponding headline in this section if the
  D=4 curve is markedly different. The D=3 numbers below are the current
  baseline; the D=4 sections are placeholders you fill in from
  `python bench/bench_meshes.py meshes/ --d-payload 4`.
  ─────────────────────────────────────────────────────────────────────────────
-->

> **Headline (D=3, intact mesh).** On the largest test mesh —
> `diaggihl_the_master.obj`, 5.15M triangles × 2.1M queries — `winder`
> returns the winding number in **9.75 ms** with 0.93% relative RMS error,
> where GPU brute force would take **10.7 minutes**. Every operation in the
> library scales similarly.

<details>
<summary>📊 <b>Full benchmark — D=3, intact meshes</b> (11 meshes, 225k–5M triangles)</summary>

### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|
| `Cesar.obj` | 499,944 | 249,970 | **5,813×** | **2,495×** | 6.7e-03 | 340.0 ms |
| `benchy.obj` | 225,154 | 635,842 | **1,358×** | **577×** | 2.1e-03 | 402.1 ms |
| `cheeky_monkey.obj` | 910,154 | 2,704,071 | **8,470×** | **3,944×** | 6.9e-03 | 545.7 ms |
| `diaggihl_the_master.obj` | 5,145,676 | 15,435,088 | **65,640×** | **37,067×** | 1.9e-02 | 2.05 s |
| `ghost_benchy.obj` | 233,870 | 694,938 | **2,510×** | **1,066×** | 4.0e-03 | 271.6 ms |
| `jaws_attack_benchy.obj` | 538,660 | 1,597,358 | **3,795×** | **1,731×** | 6.9e-03 | 458.5 ms |
| `mack_rhukta.obj` | 2,754,400 | 8,260,388 | **22,280×** | **10,415×** | 7.2e-03 | 1.23 s |
| `orc_chief_nakhbruh.obj` | 2,118,386 | 6,353,085 | **18,859×** | **9,476×** | 8.8e-03 | 995 ms |
| `salty_mc_creedy.obj` | 1,990,670 | 5,949,090 | **17,998×** | **8,876×** | 9.3e-03 | 950 ms |
| `snakeman.obj` | 5,000,608 | 15,000,383 | **58,936×** | **41,259×** | 1.3e-02 | 1.95 s |
| `su_laegildah.obj` | 3,356,812 | 10,061,791 | **28,665×** | **13,879×** | 1.2e-02 | 1.47 s |

<details>
<summary>Per-mesh breakdown (click to expand)</summary>

#### `Cesar.obj`

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.71 ms | 62.28 s | **5,813×** | 6.6e-04 | 3.0e-03 |
| Payload forward (D=3) | 30.52 ms | 76.14 s | **2,495×** | 4.0e-04 | 3.6e-03 |
| Query grad (scalar) | 24.45 ms | 75.54 s | **3,090×** | 2.0e-02 | 6.7e-03 |
| Query grad (payload) | 71.36 ms | 110.12 s | **1,543×** | 1.9e-02 | 6.2e-03 |
| Geometry grad (mesh, scalar) | 102.76 ms | 8.28 s | **80.6×** | 3.4e-05 | 2.1e-04 |
| Geometry grad (mesh, payload) | 100.19 ms | 10.05 s | **100×** | 9.7e-05 | 5.6e-04 |

#### `benchy.obj`

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 20.75 ms | 28.17 s | **1,358×** | 3.9e-04 | 1.9e-03 |
| Payload forward (D=3) | 59.80 ms | 34.51 s | **577×** | 2.3e-04 | 2.1e-03 |
| Query grad (scalar) | 51.95 ms | 34.14 s | **657×** | 1.3e-04 | 7.2e-04 |
| Query grad (payload) | 149.02 ms | 49.82 s | **334×** | 1.9e-04 | 1.3e-03 |
| Geometry grad (mesh, scalar) | 60.58 ms | 3.70 s | **61.2×** | 1.1e-05 | 7.8e-04 |
| Geometry grad (mesh, payload) | 60.03 ms | 4.80 s | **80.0×** | 1.2e-05 | 9.5e-04 |

#### `cheeky_monkey.obj`

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 13.36 ms | 113.14 s | **8,470×** | 7.3e-04 | 2.8e-03 |
| Payload forward (D=3) | 39.31 ms | 155.04 s | **3,944×** | 4.4e-04 | 3.4e-03 |
| Query grad (scalar) | 34.03 ms | 137.51 s | **4,041×** | 3.3e-04 | 3.7e-03 |
| Query grad (payload) | 93.59 ms | 217.08 s | **2,320×** | 3.6e-04 | 6.9e-03 |
| Geometry grad (mesh, scalar) | 185.34 ms | 14.77 s | **79.7×** | 9.4e-07 | 5.2e-04 |
| Geometry grad (mesh, payload) | 180.07 ms | 18.18 s | **101×** | 1.6e-06 | 9.5e-04 |

#### `diaggihl_the_master.obj`

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.75 ms | 640.11 s | **65,640×** | 9.1e-04 | 9.3e-03 |
| Payload forward (D=3) | 23.82 ms | 882.80 s | **37,067×** | 5.9e-04 | 1.2e-02 |
| Query grad (scalar) | 20.58 ms | 777.04 s | **37,750×** | 4.6e-04 | 1.9e-02 |
| Query grad (payload) | 53.43 ms | 1234.14 s | **23,097×** | 4.2e-04 | 1.5e-02 |
| Geometry grad (mesh, scalar) | 989.26 ms | 82.19 s | **83.1×** | 2.2e-07 | 6.1e-04 |
| Geometry grad (mesh, payload) | 955.72 ms | 99.60 s | **104×** | 4.4e-07 | 1.3e-03 |

#### `ghost_benchy.obj`

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 11.65 ms | 29.23 s | **2,510×** | 7.5e-04 | 3.6e-03 |
| Payload forward (D=3) | 33.59 ms | 35.81 s | **1,066×** | 4.3e-04 | 4.0e-03 |
| Query grad (scalar) | 29.48 ms | 35.60 s | **1,208×** | 1.7e-04 | 1.1e-03 |
| Query grad (payload) | 82.80 ms | 51.86 s | **626×** | 2.1e-04 | 1.8e-03 |
| Geometry grad (mesh, scalar) | 57.75 ms | 4.15 s | **71.9×** | 3.6e-06 | 4.4e-04 |
| Geometry grad (mesh, payload) | 56.36 ms | 5.29 s | **93.9×** | 5.2e-06 | 7.7e-04 |

#### `jaws_attack_benchy.obj`

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 17.69 ms | 67.15 s | **3,795×** | 4.8e-04 | 3.2e-03 |
| Payload forward (D=3) | 47.61 ms | 82.41 s | **1,731×** | 3.3e-04 | 4.3e-03 |
| Query grad (scalar) | 43.22 ms | 81.67 s | **1,890×** | 2.5e-04 | 6.9e-03 |
| Query grad (payload) | 117.36 ms | 119.24 s | **1,016×** | 2.4e-04 | 5.5e-03 |
| Geometry grad (mesh, scalar) | 118.23 ms | 9.14 s | **77.3×** | 1.4e-06 | 7.6e-04 |
| Geometry grad (mesh, payload) | 114.35 ms | 10.61 s | **92.8×** | 2.0e-06 | 1.0e-03 |

#### `mack_rhukta.obj`

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 15.40 ms | 343.05 s | **22,280×** | 7.1e-04 | 2.5e-03 |
| Payload forward (D=3) | 45.53 ms | 474.16 s | **10,415×** | 7.3e-04 | 5.0e-03 |
| Query grad (scalar) | 35.78 ms | 416.23 s | **11,634×** | 2.8e-04 | 5.3e-03 |
| Query grad (payload) | 96.48 ms | 662.60 s | **6,868×** | 2.8e-04 | 7.2e-03 |
| Geometry grad (mesh, scalar) | 524.87 ms | 44.96 s | **85.7×** | 4.2e-07 | 5.2e-04 |
| Geometry grad (mesh, payload) | 507.18 ms | 54.37 s | **107×** | 7.5e-07 | 9.3e-04 |

#### `orc_chief_nakhbruh.obj`

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 13.98 ms | 263.68 s | **18,859×** | 8.9e-04 | 3.4e-03 |
| Payload forward (D=3) | 38.46 ms | 364.47 s | **9,476×** | 5.4e-04 | 4.1e-03 |
| Query grad (scalar) | 33.28 ms | 320.01 s | **9,616×** | 5.7e-04 | 8.0e-03 |
| Query grad (payload) | 90.57 ms | 509.59 s | **5,627×** | 5.2e-04 | 8.8e-03 |
| Geometry grad (mesh, scalar) | 415.33 ms | 34.18 s | **82.3×** | 4.4e-07 | 4.7e-04 |
| Geometry grad (mesh, payload) | 403.56 ms | 41.41 s | **103×** | 7.7e-07 | 7.6e-04 |

#### `salty_mc_creedy.obj`

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 13.78 ms | 247.99 s | **17,998×** | 8.5e-04 | 3.8e-03 |
| Payload forward (D=3) | 38.59 ms | 342.52 s | **8,876×** | 5.4e-04 | 4.7e-03 |
| Query grad (scalar) | 34.48 ms | 300.70 s | **8,721×** | 4.0e-04 | 8.4e-03 |
| Query grad (payload) | 93.24 ms | 478.81 s | **5,135×** | 4.2e-04 | 9.3e-03 |
| Geometry grad (mesh, scalar) | 389.94 ms | 32.14 s | **82.4×** | 4.3e-07 | 4.9e-04 |
| Geometry grad (mesh, payload) | 379.59 ms | 39.38 s | **104×** | 7.7e-07 | 9.0e-04 |

#### `snakeman.obj`

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.57 ms | 622.83 s | **58,936×** | 7.0e-04 | 7.8e-03 |
| Payload forward (D=3) | 20.80 ms | 858.03 s | **41,259×** | 4.6e-04 | 1.0e-02 |
| Query grad (scalar) | 17.87 ms | 755.73 s | **42,283×** | 3.4e-04 | 1.3e-02 |
| Query grad (payload) | 40.93 ms | 1202.98 s | **29,389×** | 3.9e-04 | 1.3e-02 |
| Geometry grad (mesh, scalar) | 947.16 ms | 81.54 s | **86.1×** | 2.1e-07 | 7.6e-04 |
| Geometry grad (mesh, payload) | 913.41 ms | 98.31 s | **108×** | 3.7e-07 | 1.0e-03 |

#### `su_laegildah.obj`

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 14.60 ms | 418.40 s | **28,665×** | 1.0e-03 | 4.2e-03 |
| Payload forward (D=3) | 41.65 ms | 578.08 s | **13,879×** | 6.4e-04 | 5.1e-03 |
| Query grad (scalar) | 35.51 ms | 507.48 s | **14,290×** | 4.6e-04 | 1.1e-02 |
| Query grad (payload) | 97.04 ms | 805.34 s | **8,299×** | 5.0e-04 | 1.2e-02 |
| Geometry grad (mesh, scalar) | 652.62 ms | 55.03 s | **84.3×** | 4.0e-07 | 7.0e-04 |
| Geometry grad (mesh, payload) | 630.09 ms | 66.20 s | **105×** | 6.1e-07 | 9.3e-04 |

</details>

</details>

<!--
  ─────────────────────────────────────────────────────────────────────────────
  D=4 PLACEHOLDER — replace the whole <details> block below with the output of

      python bench/bench_meshes.py meshes/ --d-payload 4 -o bench/d4.md

  Everything between <!-- D4_START --> and <!-- D4_END --> can be replaced
  wholesale. Then update the "Headline" callout above if the D=4 numbers
  warrant a different claim.
  ─────────────────────────────────────────────────────────────────────────────
-->

<!-- D4_START -->
<details>
<summary>📊 <b>Full benchmark — D=4, intact meshes</b> (placeholder — paste results here)</summary>

> _TODO: run_
> _`python bench/bench_meshes.py meshes/ --d-payload 4 -o bench/d4.md`_
> _and replace this block with the resulting markdown._

</details>
<!-- D4_END -->

<details>
<summary>🔨 <b>Robustness: 50% of triangles removed</b> — D=3</summary>

Same pipeline as above, but on each mesh with 50% of its triangles deleted at
random. The winding-number field remains a smooth inside/outside indicator;
the iso-surface shrinks slightly but does not tear. This is the property that
SDF-based and ray-casting-based approaches cannot replicate.

### Summary

| Mesh | Triangles | WN speedup | Payload speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|
| `Cesar.obj` | 249,823 | **2,975×** | **1,353×** | 4.4e-03 | 239.0 ms |
| `benchy.obj` | 112,316 | **889×** | **363×** | 2.2e-03 | 305.5 ms |
| `cheeky_monkey.obj` | 454,732 | **4,672×** | **1,984×** | 4.7e-03 | 353.0 ms |
| `diaggihl_the_master.obj` | 2,573,265 | **35,941×** | **21,502×** | 2.2e-02 | 1.08 s |
| `ghost_benchy.obj` | 116,715 | **1,353×** | **569×** | 4.1e-03 | 215.5 ms |
| `jaws_attack_benchy.obj` | 269,144 | **2,193×** | **1,047×** | 4.5e-03 | 313.6 ms |
| `mack_rhukta.obj` | 1,378,174 | **11,992×** | **5,930×** | 7.0e-03 | 704.3 ms |
| `orc_chief_nakhbruh.obj` | 1,059,735 | **10,434×** | **4,911×** | 1.1e-02 | 589.5 ms |
| `salty_mc_creedy.obj` | 995,677 | **10,362×** | **4,889×** | 9.5e-03 | 558.2 ms |
| `snakeman.obj` | 2,500,854 | **36,851×** | **25,072×** | 1.3e-02 | 1.02 s |
| `su_laegildah.obj` | 1,678,897 | **14,683×** | **7,056×** | 1.2e-02 | 841.2 ms |

<details>
<summary>Per-mesh breakdown (click to expand)</summary>

#### `Cesar.obj` (50% removed)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.45 ms | 31.09 s | **2,975×** | 3.8e-04 | 3.2e-03 |
| Payload forward (D=3) | 28.22 ms | 38.18 s | **1,353×** | 2.3e-04 | 3.9e-03 |
| Query grad (scalar) | 22.80 ms | 37.84 s | **1,660×** | 8.8e-03 | 4.4e-03 |
| Query grad (payload) | 65.62 ms | 55.13 s | **840×** | 9.0e-03 | 4.4e-03 |
| Geometry grad (mesh, scalar) | 56.47 ms | 4.45 s | **78.7×** | 8.0e-05 | 4.4e-04 |
| Geometry grad (mesh, payload) | 55.48 ms | 5.29 s | **95.4×** | 1.3e-04 | 6.8e-04 |

#### `benchy.obj` (50% removed)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 15.94 ms | 14.18 s | **889×** | 2.2e-04 | 2.0e-03 |
| Payload forward (D=3) | 47.69 ms | 17.32 s | **363×** | 1.3e-04 | 2.2e-03 |
| Query grad (scalar) | 40.70 ms | 17.20 s | **422×** | 6.6e-05 | 8.2e-04 |
| Query grad (payload) | 116.89 ms | 24.94 s | **213×** | 7.7e-05 | 8.1e-04 |
| Geometry grad (mesh, scalar) | 45.03 ms | 2.30 s | **51.0×** | 7.9e-06 | 8.7e-04 |
| Geometry grad (mesh, payload) | 39.25 ms | 2.85 s | **72.5×** | 1.1e-05 | 9.4e-04 |

#### `cheeky_monkey.obj` (50% removed)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 12.10 ms | 56.55 s | **4,672×** | 4.0e-04 | 3.1e-03 |
| Payload forward (D=3) | 34.96 ms | 69.36 s | **1,984×** | 2.6e-04 | 4.1e-03 |
| Query grad (scalar) | 29.62 ms | 68.69 s | **2,319×** | 1.5e-04 | 3.4e-03 |
| Query grad (payload) | 84.29 ms | 100.15 s | **1,188×** | 1.9e-04 | 4.7e-03 |
| Geometry grad (mesh, scalar) | 97.56 ms | 7.39 s | **75.7×** | 8.3e-07 | 6.4e-04 |
| Geometry grad (mesh, payload) | 94.48 ms | 8.89 s | **94.1×** | 1.1e-06 | 8.0e-04 |

#### `diaggihl_the_master.obj` (50% removed)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.87 ms | 318.72 s | **35,941×** | 6.6e-04 | 1.4e-02 |
| Payload forward (D=3) | 20.53 ms | 441.41 s | **21,502×** | 4.1e-04 | 1.6e-02 |
| Query grad (scalar) | 18.18 ms | 388.55 s | **21,374×** | 2.5e-04 | 2.2e-02 |
| Query grad (payload) | 47.36 ms | 617.23 s | **13,034×** | 2.8e-04 | 1.7e-02 |
| Geometry grad (mesh, scalar) | 501.59 ms | 41.18 s | **82.1×** | 2.0e-07 | 8.2e-04 |
| Geometry grad (mesh, payload) | 482.61 ms | 49.78 s | **103×** | 2.8e-07 | 1.1e-03 |

#### `ghost_benchy.obj` (50% removed)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.87 ms | 14.70 s | **1,353×** | 3.8e-04 | 3.7e-03 |
| Payload forward (D=3) | 31.63 ms | 17.99 s | **569×** | 2.2e-04 | 4.1e-03 |
| Query grad (scalar) | 28.11 ms | 17.84 s | **635×** | 6.3e-05 | 8.9e-04 |
| Query grad (payload) | 76.89 ms | 25.94 s | **337×** | 7.8e-05 | 1.1e-03 |
| Geometry grad (mesh, scalar) | 35.29 ms | 2.57 s | **72.9×** | 2.6e-06 | 5.8e-04 |
| Geometry grad (mesh, payload) | 32.73 ms | 2.84 s | **86.7×** | 3.7e-06 | 7.5e-04 |

#### `jaws_attack_benchy.obj` (50% removed)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 15.32 ms | 33.60 s | **2,193×** | 2.6e-04 | 3.3e-03 |
| Payload forward (D=3) | 39.26 ms | 41.11 s | **1,047×** | 1.9e-04 | 4.5e-03 |
| Query grad (scalar) | 35.54 ms | 40.80 s | **1,148×** | 6.5e-05 | 4.5e-03 |
| Query grad (payload) | 95.16 ms | 59.47 s | **625×** | 7.5e-05 | 3.4e-03 |
| Geometry grad (mesh, scalar) | 66.43 ms | 4.90 s | **73.7×** | 8.5e-07 | 7.6e-04 |
| Geometry grad (mesh, payload) | 61.92 ms | 6.02 s | **97.2×** | 1.7e-06 | 1.3e-03 |

#### `mack_rhukta.obj` (50% removed)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 14.31 ms | 171.56 s | **11,992×** | 4.1e-04 | 2.9e-03 |
| Payload forward (D=3) | 39.82 ms | 236.16 s | **5,930×** | 2.6e-04 | 3.7e-03 |
| Query grad (scalar) | 33.31 ms | 208.07 s | **6,247×** | 1.7e-04 | 7.0e-03 |
| Query grad (payload) | 91.09 ms | 330.25 s | **3,626×** | 1.8e-04 | 4.6e-03 |
| Geometry grad (mesh, scalar) | 266.94 ms | 22.92 s | **85.9×** | 3.8e-07 | 5.6e-04 |
| Geometry grad (mesh, payload) | 258.78 ms | 27.72 s | **107×** | 5.1e-07 | 7.5e-04 |

#### `orc_chief_nakhbruh.obj` (50% removed)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 12.63 ms | 131.80 s | **10,434×** | 5.5e-04 | 4.2e-03 |
| Payload forward (D=3) | 36.94 ms | 181.41 s | **4,911×** | 3.3e-04 | 5.0e-03 |
| Query grad (scalar) | 31.29 ms | 159.84 s | **5,108×** | 3.0e-04 | 9.6e-03 |
| Query grad (payload) | 86.25 ms | 253.75 s | **2,942×** | 2.7e-04 | 1.1e-02 |
| Geometry grad (mesh, scalar) | 214.79 ms | 17.58 s | **81.8×** | 4.4e-07 | 6.9e-04 |
| Geometry grad (mesh, payload) | 207.55 ms | 20.86 s | **100×** | 6.0e-07 | 9.6e-04 |

#### `salty_mc_creedy.obj` (50% removed)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 11.95 ms | 123.82 s | **10,362×** | 4.7e-04 | 4.1e-03 |
| Payload forward (D=3) | 34.86 ms | 170.44 s | **4,889×** | 3.1e-04 | 5.4e-03 |
| Query grad (scalar) | 30.48 ms | 150.19 s | **4,928×** | 2.1e-04 | 9.5e-03 |
| Query grad (payload) | 85.08 ms | 238.33 s | **2,801×** | 2.2e-04 | 5.7e-03 |
| Geometry grad (mesh, scalar) | 201.09 ms | 16.77 s | **83.4×** | 3.1e-07 | 5.7e-04 |
| Geometry grad (mesh, payload) | 194.73 ms | 19.83 s | **102×** | 5.5e-07 | 7.3e-04 |

#### `snakeman.obj` (50% removed)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.41 ms | 309.98 s | **36,851×** | 4.6e-04 | 1.0e-02 |
| Payload forward (D=3) | 17.11 ms | 429.01 s | **25,072×** | 2.7e-04 | 1.2e-02 |
| Query grad (scalar) | 15.24 ms | 377.78 s | **24,783×** | 2.1e-04 | 1.1e-02 |
| Query grad (payload) | 36.28 ms | 599.88 s | **16,534×** | 2.0e-04 | 1.3e-02 |
| Geometry grad (mesh, scalar) | 479.67 ms | 41.62 s | **86.8×** | 1.2e-07 | 5.2e-04 |
| Geometry grad (mesh, payload) | 462.40 ms | 49.56 s | **107×** | 2.7e-07 | 1.1e-03 |

#### `su_laegildah.obj` (50% removed)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 14.22 ms | 208.86 s | **14,683×** | 5.5e-04 | 4.4e-03 |
| Payload forward (D=3) | 40.76 ms | 287.65 s | **7,056×** | 3.7e-04 | 6.0e-03 |
| Query grad (scalar) | 34.69 ms | 253.44 s | **7,306×** | 2.2e-04 | 1.2e-02 |
| Query grad (payload) | 94.64 ms | 402.22 s | **4,250×** | 2.2e-04 | 1.2e-02 |
| Geometry grad (mesh, scalar) | 333.20 ms | 27.83 s | **83.5×** | 3.2e-07 | 7.7e-04 |
| Geometry grad (mesh, payload) | 323.66 ms | 33.41 s | **103×** | 4.5e-07 | 1.1e-03 |

</details>

</details>

<!-- D4_BROKEN_START -->
<details>
<summary>🔨 <b>Robustness: 50% of triangles removed</b> — D=4 (placeholder)</summary>

> _TODO: run_
> _`python bench/bench_meshes.py meshes/ --d-payload 4 --break -o bench/d4_broken.md`_
> _and replace this block with the resulting markdown._

</details>
<!-- D4_BROKEN_END -->

### What the numbers mean

- **The speedup grows with mesh size.** Brute force is O(N · M); `winder`
  is O(log N · M). On a 5M-triangle mesh the gap is ~10⁴–10⁵×; on a
  200k-triangle mesh it's "only" ~10³×. Larger meshes tilt further in favor
  of the fast path.
- **Accuracy is tunable.** The `beta` parameter is the Barnes–Hut opening
  criterion: lower β → more approximation (faster, higher error); higher
  β → closer to brute (slower, lower error). The numbers above use the engine
  default (β = 2.0 for triangles). See `bench/run_beta_sweep.sh` for the
  accuracy-vs-speed curve.
- **Geometry gradients are "only" 60–110× faster than brute.** They call
  `sum_i` over all leaves touched by any query (essentially a matmul
  `Jᵀ · g`), which has a larger constant than the forward pass. Still a
  meaningful speedup on million-triangle meshes.
- **Broken meshes are 2× cheaper** because the mesh has half the triangles,
  but the answer is qualitatively the same: the winding field degrades
  gracefully, the iso-surface reconstructs, and gradients remain smooth.

---

## Robustness: broken geometry

The winding number is harmonic away from the sources — holes, missing
triangles, and non-manifold edges don't break it. This is the reason to
prefer winding numbers over SDFs and ray casting for real-world scans.

The demo video above shows a bunny with 50% of its triangles removed (steps
4–6 and 10–12). The iso-surface reconstruction is qualitatively identical to
the intact mesh. See the "Robustness" benchmark sections above for the
numbers.

---

## Payload fields

`winder` generalizes the scalar winding number to a *vector-valued field* by
interpolating per-primitive payloads with the winding contributions as
weights:

$$
w_V(\mathbf{x}) = \sum_i \mathbf{v}_i \, w(\mathbf{x} \mid g_i, \epsilon)
$$

For D=1 and $\mathbf{v}_i = 1$, this is exactly the scalar winding number.
For general D, it's a smooth D-dimensional field that inherits the winding
number's robustness and its harmonicity away from the sources.

```python
import torch
import winder

device = torch.device("cuda:0")
stream = torch.cuda.current_stream().cuda_stream

# Same mesh; now we also have a per-triangle D-vector payload.
triangles = torch.randn(1_000, 3, 3, device=device)  # 1000 triangles
payload = torch.randn(1_000, 32, device=device)      # D=32 per-triangle

queries = torch.rand((1_000_000, 3), device=device)

engine = winder.PayloadField(triangles, payload, stream)

out = torch.empty(queries.shape[0], 32, dtype=torch.float32, device=device)
engine.compute(queries, out, stream=stream)
```

Any `1 ≤ D ≤ 128` is supported (internally padded to the nearest efficient
size). The demo video uses D=3 as RGB so the interpolation is directly
visible as color.

---

## Everything is differentiable

`winder` ships four families of gradient engines, all sharing the same BVH
that the forward pass built:

| Gradient w.r.t. | Engine | Method |
|---|---|---|
| Vertex positions (mesh) | `WindingFieldAdjoint` | `compute_mesh` |
| Triangle vertices (soup) | `WindingFieldAdjoint` | `compute_triangle_soup` |
| Point positions + normals | `WindingFieldAdjoint` | `compute_point_normal` |
| Query positions (scalar field) | `WindingNumberEngine` | `compute_query_gradients` |
| Query positions (payload field) | `PayloadField` | `compute_query_gradients` |
| Vertex/triangle/point (payload field) | `PayloadFieldGeometryGradient` | matching `compute_*` |
| Regularization ε (all of the above) | returned in `epsilon_gradient` | |
| Per-primitive payloads (brute force) | `brute_force_payload_field_grad_wrt_payload_*` | *(accelerated version in progress)* |

Forward + backward through a million-query winding field:

```python
import torch
import winder

device = torch.device("cuda:0")
stream = torch.cuda.current_stream().cuda_stream

queries = torch.rand(1_000_000, 3, device=device)
grad_output = torch.randn(1_000_000, device=device)
triangles = torch.randn(1_000, 3, 3, device=device)

# Winding numbers and query-position gradients
wn_engine = winder.WindingNumberEngine(triangles, stream)

w = torch.empty(queries.shape[0], device=device)
wn_engine.compute(queries, w, stream=stream)

grad_q = torch.empty_like(queries)
wn_engine.compute_query_gradients(grad_output, queries, grad_q, stream=stream)

# Geometry gradients: dL/d(vertex) and dL/d(epsilon)
geo_engine = winder.WindingFieldAdjoint(queries, grad_output, stream)
vertices = triangles.reshape(-1, 3)
tri_indices = torch.arange(len(vertices), dtype=torch.uint32, device=device).reshape(-1, 3)

out_vertex_grads = torch.empty_like(vertices)
epsilon_grad = torch.empty(1, dtype=torch.float32, device=device)
geo_engine.compute_mesh(
    vertices, tri_indices, out_vertex_grads, epsilon_grad, stream=stream,
)
```

All gradient engines hold the (queries, grad_output) pair for their lifetime
and reuse the query-side BVH across calls. The forward pass and the backward
pass share the source BVH.

---

## Interop

All public functions accept and return **DLPack-compatible** arrays. Works
out of the box with PyTorch, JAX, CuPy, and anything else that speaks
DLPack:

```python
import jax.numpy as jnp
import winder

w = jnp.empty((1_000_000,), dtype=jnp.float32)
engine.compute(queries, w, stream=...)
```

All operations are asynchronous and enqueue on the CUDA stream you pass in,
so you can interleave `winder` calls freely with your framework's compute.

---

## What's inside

- **BVH8** (8-ary BVH) with warp-cooperative shared-memory traversal.
- **Barnes–Hut opening criterion** (`beta`) that exposes an explicit
  accuracy-vs-speed knob, with defaults tuned per geometry type.
- **Taylor-coefficient approximation** at inner nodes and leaves, so
  distant subtrees are evaluated in one shot.
- **f16/bf16 coefficient storage** to keep the BVH resident in L2 even for
  multi-million-triangle scans.
- **Kahan summation** (opt-in) for numerical stability at high `D`.
- **Dimensionless regularization ε** so the API is scale-invariant across
  meshes of different units.
- **Payload fields** that turn any per-primitive D-vector into a smooth,
  robust field on the GPU.

See the [technical report](https://keyraphi.github.io/winder/) for the math
and the design.

---

## Reproducing the benchmarks

```bash
# All numbers above were generated with this command (D=3 intact):
python bench/bench_meshes.py meshes/ --grid 128 --brute-grid 16 \
    --d-payload 3 -o bench/d3.md

# Broken meshes:
python bench/bench_meshes.py meshes/ --grid 128 --brute-grid 16 \
    --d-payload 3 --break -o bench/d3_broken.md

# Accuracy-vs-speed curve:
python bench/bench_meshes.py meshes/ --beta-sweep 1.5 2.0 2.5 3.0 \
    -o bench/beta_sweep.md
```

The script writes a paste-ready markdown table. Add `--target-rel-rms 1e-3`
to stop the beta sweep once 0.1% relative RMS is reached.

---

## Documentation

- 📖 [API reference](https://keyraphi.github.io/winder/api) <!-- placeholder -->
- 📓 [`examples/`](./examples) — runnable scripts
- 📊 [`bench/`](./bench) — reproduce the numbers above
- 📄 [Technical report](https://keyraphi.github.io/winder/)

---

## Citation

If `winder` helps your research, please cite:

```bibtex
@software{winder2025,
  author = {Raphael Braun},
  title  = {winder: GPU-accelerated differentiable winding numbers},
  year   = {2025},
  url    = {https://github.com/keyraphi/winder},
}
```

## License

MIT. See [LICENSE](./LICENSE).
