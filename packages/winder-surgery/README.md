# `winder-surgery`

**Minimal-Invasive 3D Mesh Surgery via GPU Generalized Winding Numbers**

[![PyPI](https://img.shields.io/pypi/v/winder-surgery.svg?label=PyPI&color=blue)](https://pypi.org/project/winder-surgery/)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/platform-linux%20x86__64-lightgrey)](https://pypi.org/project/winder-surgery/)
[![License: MIT](https://img.shields.io/badge/license-MIT-brightgreen)](https://github.com/keyraphi/winder/blob/main/LICENSE)

> **Beta:** `winder-surgery` is usable and actively maintained; expect occasional API refinements on the way to `1.0`.

`winder-surgery` surgically cleans real-world artist, scanned, and AI-generated 3D triangle meshes (`.glb`, `.gltf`, `.obj`, `.ply`, `.stl`, `.off`, `.npz`) — removing hidden interior clutter, inverted floaters, stray AABB-bloating exterior debris, double-layered walls, flipped exterior faces, localized self-intersections, non-manifold pinch/T-seams, tiny accidental pinholes, and unwelded hovering attachment rims — **while leaving clean exterior triangles and artist UVs 100% bit-for-bit untouched** and keeping genuinely open meshes open.

Built on GPU [`winder`](https://pypi.org/project/winder/) + a bundled in-memory C++17 / CGAL 6 + Intel TBB shared library (`libcgal_surgery.so`, zero subprocesses or temporary files).

![Comparison of winder-surgery against state-of-the-art mesh repair methods](https://raw.githubusercontent.com/keyraphi/winder/main/packages/winder-surgery/assets/comparison.png)

---

## Comparison with State-of-the-Art Methods

### Controlled Ground-Truth Corruption Benchmark (`N = 15` Closed Meshes + Open Thin Shell)
*(Each closed mesh is corrupted with hidden interior clutter, intersecting geometry, flipped faces, and pinches; an open thin shell verifies open-mesh protection.)*

| Method | Zero-SI Rate | Edge-Manifold | Watertight Rate | Bit-Exact Faces & UVs | Signed Normal Consist. | Open Shell Preserved | Median Runtime |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **`winder-surgery` (`auto`)** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`99.15%`** | **`0.955`** | **Yes (`100%`)** | **`26.6 ms`** |
| `CGAL autorefine + W` | `100.0%` | `13.3%` | `0.0%` | `89.30%` | `0.755` | Yes | `15.5 ms` |
| `Cherchi SA'20/22 + W` | `100.0%` | `13.3%` | `0.0%` | `89.30%` | `0.755` | Yes | `30.2 ms` |
| `CGAL alpha_wrap_3` | `100.0%` | `100.0%` | `100.0%` | `0.00%` *(remeshed)* | `0.938` | No *(wraps)* | `341.2 ms` |
| `PyMeshFix` | `100.0%` | `100.0%` | `100.0%` | `0.00%` *(remeshed)* | `0.588` | No *(caps)* | `84.0 ms` |
| `ManifoldPlus` (`d=7`) | `0.0%` | `6.7%` | `6.7%` | `0.00%` *(remeshed)* | `0.955` | No *(wraps)* | `453.6 ms` |
| `Raycast 64-view` | `40.0%` | `100.0%` | `6.7%` | `90.00%` | `0.758` | Yes | `7.2 ms` |

### Real-World Broken Thingi10K Corpus (`N = 60` Stratified Broken Meshes)

| Method | Completed | Zero-SI Rate | Edge-Manifold | Watertight | Bit-Exact Pres. | Median BND | Median NME | Chamfer (% diag) | Median Runtime |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`winder-surgery` (`auto`)** | `60/60` | **`88.3%`** | **`45.0%`** | **`25.0%`** | **`98.68%`** | `28.5` | **`1.5`** | **`0.31%`** | `100.5 ms` |
| **`winder-surgery` (`preserve`)** | `60/60` | **`88.3%`** | `36.7%` | `20.0%` | **`99.08%`** | `22.5` | `7.0` | **`0.31%`** | **`64.8 ms`** |
| **`winder-surgery` (`solid`)** | `60/60` | **`88.3%`** | **`53.3%`** | **`33.3%`** | **`98.51%`** | **`14.0`** | **`0.0`** | **`0.31%`** | `96.7 ms` |
| `CGAL autorefine + W` | `60/60` | `80.0%` | `28.3%` | `6.7%` | `98.88%` | `69.0` | `14.0` | `0.30%` | `31.1 ms` |
| `Cherchi SA'20/22 + W` | `60/60` | `75.0%` | `28.3%` | `6.7%` | `98.88%` | `69.0` | `14.0` | `0.30%` | `76.7 ms` |
| `CGAL alpha_wrap_3` | `60/60` | `100.0%` | `100.0%` | `100.0%` | `0.00%` | `0.0` | `0.0` | `0.45%` | `380.1 ms` |
| `PyMeshFix` | `55/60` | `100.0%` | `100.0%` | `100.0%` | `40.60%` | `0.0` | `0.0` | `4.46%` | `290.2 ms` |
| `ManifoldPlus` (`d=7`) | `60/60` | `0.0%` | `6.7%` | `6.7%` | `0.00%` | `0.0` | `41.0` | `0.31%` | `974.7 ms` |

*Key takeaway:* Global remeshers (`CGAL alpha_wrap_3`, `ManifoldPlus`, `PyMeshFix`) destroy `60%–100%` of original artist topology/UVs and force open meshes closed; naive global arrangements (`CGAL autorefine + W`, `Cherchi + W`) leave broken seams (`69` BND, `14` NME on Thingi10K; `0%` watertight on GT). **`winder-surgery` is the only method that combines near-100% bit-exact face/UV preservation, high zero-SI & manifold reliability, open-mesh protection, and sub-100 ms speed.**

---

## Surgical Modes

| Mode | What It Does | Best For |
| :--- | :--- | :--- |
| **`auto`** *(default)* | Full Stages 1–3: core-AABB stray exterior floater filter + SI-first orientation repair & interior culling + localized exact CGAL arrangement + Stage 3C `winder` attachment-site rim welding + Stage 3A pinch/T-seam detachment (zero-SI rollback) + Stage 3B `winder` small-hole closing. | General-purpose cleanup of real assets (Objaverse, CAD, scans, sculpting): makes closed solids manifold/watertight while keeping genuinely open meshes open. |
| **`preserve`** | Stages 1–2 only (no pinch vertex moves, no hole caps, no exterior-floater drops). | Maximum bit-exact preservation, minimum boundary edges, fastest exact cut. |
| **`solid`** | Same as `auto` with `assume_closed=True`: also prunes stray open modeling fins (`<2%` area) and widens small-hole closing (`0.15 L`). | Solid-only pipelines (e.g., 3D printing, volumetric simulation, watertight solid asset preparation). |
| **`cull_only`** | Stage 1 GPU triage only (removes enclosed clutter & repairs flipped faces with zero local remeshing). | Ultra-fast preview / triage when zero face splitting is required. |

---

## Installation

### Prebuilt Wheel from PyPI (Recommended)

```bash
pip install --pre winder-surgery
```

Installing `winder-surgery` **automatically installs `winder>=0.1.0b7`** along with `torch`, `numpy`, `scipy`, and `trimesh`.

The prebuilt `manylinux_2_28` wheel (`py3-none-manylinux_2_28_x86_64`) bundles CGAL 6, GMP, MPFR, and oneTBB directly inside the wheel, and `winder` ships statically linked CUDA kernels — so **neither system CGAL libraries nor a local CUDA Toolkit installation are required**.

Optional interactive HTML viewer support (adds `open3d` for large-mesh decimation):

```bash
pip install --pre "winder-surgery[viewer]"
```

**Requirements:**
- **OS:** Linux `x86_64` (`manylinux_2_28`)
- **Python:** `>= 3.12` (universal ctypes ABI wheel: works on Python 3.12, 3.13, 3.14+ including free-threaded builds)
- **GPU & driver:** NVIDIA GPU (`sm_75` / Turing or newer) with Linux driver `>= 580` *(check with `nvidia-smi`; for older CUDA 12.x drivers, install `winder` from source with `pip install --pre --no-binary winder winder` first)*

### Building from Source

If building from the source tarball (`sdist`) or repository checkout, install CMake `>= 3.18`, a C++17 compiler, CGAL 6.x, and TBB (`sudo apt install libcgal-dev libtbb-dev` on Ubuntu/Debian):

```bash
pip install --pre --no-binary winder-surgery winder-surgery
# Or from a local checkout:
pip install --pre ./packages/winder-surgery
```

---

## Quickstart

### Python API (NumPy or PyTorch Tensors)

```python
import winder_surgery as ws

# 1. One-line file-to-file repair (.glb, .gltf, .obj, .ply, .stl, .off, .npz)
result = ws.repair_file("broken_asset.glb", "cleaned_asset.obj", mode="auto")
print(result.stats)
print(f"Finished in {result.timings_ms['total_ms']:.1f} ms")

# 2. In-memory repair on NumPy arrays or PyTorch tensors (preserves UVs!)
loaded = ws.load_mesh("broken_asset.glb")
res = ws.repair_mesh(
    loaded.vertices,
    loaded.faces,
    face_uvs=loaded.face_uvs,
    mode="auto",              # "auto" | "preserve" | "solid" | "cull_only"
    drop_ext_floaters="auto", # drop distant AABB-bloating debris, keep nearby details
    detach_pinches=True,      # Stage 3A: resolve pinch edges & T-seams (0-SI guard)
    close_holes="auto",       # Stage 3B: seal small pinholes, keep open meshes open
    weld_attachments=True,    # Stage 3C: fuse hovering open-base attachment rims
)

# 3. Exact in-memory CGAL 6 topological & self-intersection audit
before = ws.audit_mesh(loaded.vertices, loaded.faces)
after = ws.audit_mesh(res.vertices, res.faces)
pres = ws.compute_preservation(
    loaded.vertices, loaded.faces, res.vertices, res.faces,
    uvs_ref=loaded.face_uvs, uvs_out=res.face_uvs,
)
print(
    f"SI: {before.si_pairs} -> {after.si_pairs}, "
    f"NME: {before.nonmanifold_edges} -> {after.nonmanifold_edges}, "
    f"WT: {after.is_watertight}"
)
print(f"Bit-exact faces: {pres['untouched_exact_pct']:.2f}%, UVs: {pres['uv_preserved_pct']}")
```

### Command-Line Interface (`winder-surgery`)

```bash
# Single-file surgical repair with exact CGAL before/after audit
winder-surgery asset.glb -o cleaned.obj --mode auto --audit

# Compare all 4 modes (cull_only, preserve, auto, solid) + standalone 3D HTML viewer
winder-surgery asset.glb -o ./out_compare --compare --html-viewer --format ply

# Custom fine-grained stage overrides
winder-surgery scan.ply -o out.ply --mode auto --drop-ext-floaters off --no-detach-pinches
```

---

## Understanding `SurgeryResult`

- `result.vertices` (`float64[V_out, 3]`): Exact original coordinates on untouched vertices.
- `result.faces` (`int32[F_out, 3]`): Repaired triangle indices.
- `result.face_uvs` (`float32[F_out, 3, 2]` or `None`): Bit-exact corner UVs on untouched/flipped faces, barycentrically interpolated UVs on locally split/capped triangles.
- `result.face_tags` (`uint8[F_out]`): Per-face surgical provenance (`0 = untouched bit-exact`, `1 = flipped in-place`, `2 = locally repaired/split/capped`).
- `result.orig_dropped_mask`, `result.orig_flipped_mask`, `result.orig_split_mask`: Boolean masks indexed against the original input faces.
- `result.stats`, `result.timings_ms`: Detailed per-stage counts and wall-clock timings.

---

## Building Self-Contained `manylinux_2_28` Wheels

```bash
cd packages/winder-surgery
docker build -f Dockerfile.wheel -t winder_surgery_builder .
docker run --rm -v "$(pwd)":/io winder_surgery_builder /io/build_wheels.sh
twine check wheelhouse/*
```

## Running the Test Suite

```bash
pytest packages/winder-surgery/tests -v
```
