# `winder-surgery`

**Minimal-Invasive 3D Mesh Surgery via GPU Generalized Winding Numbers**

`winder-surgery` surgically cleans real-world artist and AI-generated 3D triangle meshes (`.glb`, `.obj`, `.ply`, `.stl`, `.off`, `.npz`) — removing hidden interior clutter, inverted floaters, stray AABB-bloating exterior debris, double-layered walls, flipped faces, localized self-intersections, non-manifold pinch seams, tiny accidental pinholes, and unwelded hovering attachment rims — **while preserving clean exterior triangles and artist UVs 100% bit-for-bit untouched** and keeping genuinely open meshes open.

Built on GPU [`winder>=0.1.0b7`](https://pypi.org/project/winder/) + an in-memory C++17 / CGAL 6.x + Intel TBB shared library (`libcgal_surgery.so`, zero subprocesses or temp files).

---

## Features & Surgical Modes

| Mode | What It Does | Best For |
| :--- | :--- | :--- |
| **`auto`** *(default)* | Full Stages 1–3: core-AABB stray exterior floater filter + SI-first orientation repair & interior culling + localized exact CGAL arrangement + Stage 3C `winder` attachment-site rim welding + Stage 3A pinch/T-seam detachment (zero-SI rollback) + Stage 3B `winder` small-hole closing. | General-purpose cleanup of real assets (Objaverse, Trellis, CAD, sculpting): closes pinholes & pinches on closed solids while leaving genuinely open meshes open. |
| **`preserve`** | Stages 1–2 only (no pinch vertex moves, no hole caps, no exterior-floater drops). | Maximum bit-exact preservation, minimum boundary edges, fastest exact cut. |
| **`solid`** | Same as `auto` with `assume_closed=True`: also prunes stray open modeling fins (`<2%` area) and widens small-hole closing (`0.15 L`). | Solid-only pipelines (e.g., 3D printing, volumetric simulation, `yggdrasil` solid patches). |
| **`cull_only`** | Stage 1 GPU triage only (removes enclosed clutter & repairs flipped faces with zero local remeshing). | Ultra-fast preview / triage when zero face splitting is required. |

---

## Installation

### Prerequisites
- Linux with an NVIDIA GPU (CUDA driver compatible with `winder>=0.1.0b7` and PyTorch)
- Python >= 3.12
- **If installing from source (before PyPI wheel upload):** CMake >= 3.18, C++17 compiler, CGAL 6.x (`sudo apt install libcgal-dev libtbb-dev` on Ubuntu/Debian)

### Install from Local Package Directory
```bash
# 1. Install the latest winder beta from PyPI
pip install --pre "winder>=0.1.0b7"

# 2. Install winder-surgery (compiles bundled libcgal_surgery.so automatically)
pip install ./packages/winder-surgery

# Optional: include Open3D for decimated standalone HTML cutaway viewer
pip install "./packages/winder-surgery[viewer]"
```

---

## Quickstart

### Python API (NumPy or PyTorch Tensors)
```python
import winder_surgery as ws

# 1. One-line file-to-file repair (.glb, .obj, .ply, .stl, .off, .npz)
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

# 3. Exact in-memory CGAL 6.x topological & self-intersection audit
before = ws.audit_mesh(loaded.vertices, loaded.faces)
after = ws.audit_mesh(res.vertices, res.faces)
pres = ws.compute_preservation(
    loaded.vertices, loaded.faces, res.vertices, res.faces,
    uvs_ref=loaded.face_uvs, uvs_out=res.face_uvs,
)
print(f"SI: {before.si_pairs} -> {after.si_pairs}, NME: {before.nonmanifold_edges} -> {after.nonmanifold_edges}, WT: {after.is_watertight}")
print(f"Bit-exact faces: {pres['untouched_exact_pct']:.2f}%, UVs: {pres['uv_preserved_pct']}")
```

### Command-Line Interface (`winder-surgery`)
```bash
# Single-file surgical repair with exact CGAL before/after audit
winder-surgery asset.glb -o cleaned.obj --mode auto --audit

# Compare all 4 modes (cull_only, preserve, auto, solid) + interactive 3D HTML viewer
winder-surgery bvh.npz -o ./out_compare --compare --html-viewer --format ply

# Custom fine-grained flags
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

## Preparing a PyPI Beta Release (Self-Contained `manylinux_2_28` Wheel)

`winder-surgery` ships `Dockerfile.wheel` and `build_wheels.sh` to build a self-contained universal wheel (`py3-none-manylinux_2_28_x86_64.whl` — works on Python 3.12, 3.13, 3.14+ including free-threaded builds, with GMP/MPFR/oneTBB bundled by `auditwheel` so end users need **zero system CGAL packages**):

```bash
cd packages/winder-surgery

# 1. Build the manylinux_2_28 + CGAL 6 + TBB builder image (once)
docker build -f Dockerfile.wheel -t winder_surgery_builder .

# 2. Build clean sdist + repaired universal wheel into ./wheelhouse/
docker run --rm -v "$(pwd)":/io winder_surgery_builder /io/build_wheels.sh

# 3. Validate metadata and wheel integrity
twine check wheelhouse/*

# 4. Upload to TestPyPI first (optional) or PyPI when ready
# twine upload --repository testpypi wheelhouse/*
# twine upload wheelhouse/*
```

---

## Running the Test Suite
```bash
pytest packages/winder-surgery/tests -v
```
