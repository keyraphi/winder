# winder benchmarks

## Using `bench_winder.py`

Run from the repository root. `MESH_DIR` can be one mesh file or a directory
(meshes are discovered recursively; `--max-depth` controls directory depth).
`CUDA_VISIBLE_DEVICES=1` selects GPU 1 on a multi-GPU machine; omit it to use
the process's normal CUDA selection.

### Minimal run

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python scripts/bench/bench_winder.py \
  MESH_DIR \
  --geometry mesh soup pn \
  --d-payload 4 \
  --warmup 1 --iters 3 --seed 42 \
  --charts \
  -o results/my-benchmark.md
```

With `-o`, SVG charts are written beside the Markdown in `<stem>_assets/`;
without `-o`, tables are printed to stdout. Charts require Matplotlib; numeric
tables never depend on it. Key options:

```text
--ops wn pf qg qgp gg pgg pg          subset of operations
--d-payload 3 4 8                     payload dimensions
--query-mode grid|near                N^3 bounding-box lattice (default) or near-surface queries
--grid 128 --brute-grid 16            grid sizes when --query-mode grid
--near-queries 400000                 query count when --query-mode near
--no-brute --no-setup                 omit reference / one-time setup timings
--beta -1.0                           one β value; -1 uses calibrated per-method defaults
--beta-sweep 2.0 3.0 4.0 5.0 6.0      per-variant β sweep (sorted, deduplicated)
--target-rel-rms 1e-4                 stop each sweep once worst Rel. RMS <= target
--report-mode full|focused-dlp        joint per-(D, kind) charts or focused dL/dp charts
--broken                              remove 50% of triangles
```

### Point-cloud adjoint API comparison

All adjoint variants call the public Python API directly (no environment
variables are used):

```bash
# Near-surface regime (400k queries, calibrated default beta=-1)
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python scripts/bench/bench_winder.py \
  MESH_DIR --max-depth 2 --geometry pn --d-payload 4 --ops gg pg \
  --query-mode near --near-queries 400000 --brute-near-queries 4096 \
  --adjoint-variants auto reversed twostage \
  --beta -1.0 --warmup 1 --iters 3 --seed 42 \
  --results-root scripts/bench/results \
  --run-name api-crossover-near \
  --checkpoint --charts

# Dense 128^3 grid regime (2.1M queries, calibrated default beta=-1)
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python scripts/bench/bench_winder.py \
  MESH_DIR --max-depth 2 --geometry pn --d-payload 4 --ops gg pg \
  --query-mode grid --grid 128 --brute-grid 16 \
  --adjoint-variants auto reversed twostage \
  --beta -1.0 --warmup 1 --iters 3 --seed 42 \
  --results-root scripts/bench/results \
  --run-name api-crossover-grid \
  --checkpoint --charts
```

| Variant | Public API exercised |
|:--|:--|
| `auto` | Default user API (`method="auto"`): reuses the forward `WindingField`/`PayloadField` BVH and selects `"reversed"` or `"twostage"` automatically based on `(N, M, D)` with calibrated default `β = -1`. |
| `reversed` | Explicit reversed query-BVH adjoint (`WindingFieldAdjoint` / `PayloadFieldAdjoint` with `method="reversed"`). |
| `twostage` | Explicit two-stage adjoint reusing the forward geometry BVH directly (`WindingField.geometry_gradients` / `PayloadField.payload_gradients`, harmonic rank-5 for both `dL/dn` and `dL/dp`, zero query-BVH build). |
| `twostage-cold` | Explicit two-stage via `WindingFieldAdjoint` / `PayloadFieldAdjoint` with `method="twostage", field=None` (rebuilds geometry BVH per call). |
| `twostage-exact` | Two-stage via `WindingField.geometry_gradients(..., exact_transpose=True)` (exact order-2 forward transpose, rank-3 `dL/dn`). |

For point clouds (`--geometry pn`), `gg` and `pgg` report **`dL/dn` (normals)**
and **`dL/dp` (positions)** relative RMS errors separately in addition to the
pooled tensor RMS, and `--target-rel-rms` checks both components.

### Checkpointing + versioned output

Checkpointed runs (`--checkpoint`, `--results-root`, or `--resume`) require
explicit `--adjoint-variants` and create a fresh directory
`<results-root>/<run-name>-v1`, `-v2`, … containing:

```text
checkpoint.jsonl    append + fsync after every fully successful per-β record
results.json        raw result records + configuration metadata
README.md           rendered summary charts + tables
assets/*.svg        generated SVG charts when --charts is used
```

To resume an interrupted run, repeat the exact command and add
`--resume <version-dir>`. To re-render Markdown/charts without a GPU:

```bash
python scripts/bench/bench_winder.py --from-json \
  scripts/bench/results/api-crossover-near-v1/results.json \
  --charts -o /tmp/bench-re-render.md
```

---

## Point-cloud adjoint API behavior (RTX 4090)

- **GPU:** NVIDIA GeForce RTX 4090 (sm_89, 128 SMs, 24 GB)
- **Software:** winder 0.1.0b6 · torch 2.13.0+cu132 (CUDA 13.2) · Python 3.12.6
- **Date:** 2026-12-14
- **Calibrated defaults (`β = -1`):** Reversed uses `β = 3.5`; two-stage uses
  `β = 5.0` for scalar geometry gradients (`gg`, harmonic rank-5 for both
  `dL/dn` and `dL/dp`) and `β = 6.5` for payload gradients (`pg`, `D ≤ 8`).

### Key takeaways

1. **Consistent accuracy out of the box (`β = -1`):** Across all 16 Stanford
   reconstructions (`N = 948` to `28.1M`) and both query regimes, `auto`,
   `reversed`, and `twostage` deliver matched accuracy without manual `β`
   tuning (`~10⁻⁵–10⁻⁴` for both `dL/dn` and `dL/dp`; `~10⁻⁵–3×10⁻⁴` for
   `dL/dv`).
2. **`method="auto"` tracks the lower runtime envelope:**
   - **Near-surface queries (`M = 400k`, typical of surface optimization):**
     `auto` stays on `reversed` for small/medium clouds (`N < 300k`), switches
     scalar `gg` to `twostage` from Armadillo (`346k`, **1.33×** faster) through
     Dragon (**2.08×**), Happy Buddha (**2.52×**), and Lucy (**20.2×** faster,
     `280 ms` vs `5.67 s`), and switches payload `pg` (`D = 4`) on Lucy
     (**4.41×** faster, `519 ms` vs `2.29 s`).
   - **Dense `128³` grid (`M = 2.1M`):** `auto` stays on `reversed` up through
     Happy Buddha (`1.09M`, where `reversed` is 2.5×–15× faster than `twostage`)
     and switches to `twostage` on Lucy (**5.92×** faster for `gg`, **2.18×**
     faster for `pg`).
   - **Zero extra adjoint setup when reusing `WindingField`:** On Armadillo
     near-surface queries, `WindingField.geometry_gradients` adds `0.00 ms`
     adjoint setup vs `~69 ms` query-BVH build + first call for
     `WindingFieldAdjoint`.
3. **Harmonic rank-5 `dL/dn` vs `exact_transpose=True`:** On `dragon_vrip.ply`
   (`871k` surfels, `400k` near-surface queries, `β = 5.0`), default `twostage`
   and `twostage-exact` run in the **same time** (`89.0 ms` vs `88.9 ms`),
   while default rank-5 improves `dL/dn` error by **31×** (`2.38e-5` vs
   `7.32e-4`) at identical `dL/dp` (`8.76e-5`).

### Near-surface regime (`M = 400,000`, `β = -1`, D = 4)

Full report: [`results/api-crossover-near-v1/README.md`](results/api-crossover-near-v1/README.md) ·
[raw JSON](results/api-crossover-near-v1/results.json) ·
[SVG assets](results/api-crossover-near-v1/assets/)

![Near-surface D=4 Point cloud — Fast time per call](results/api-crossover-near-v1/assets/joint-d4-pn-fast.svg)

| Mesh | N | `gg` `auto` choice | `gg` `auto` | `gg` `reversed` | `gg` `twostage` | `gg` `auto` vs `rev` | `auto` `dL/dn` | `auto` `dL/dp` | `pg` `auto` choice | `pg` `auto` | `pg` `reversed` | `pg` `twostage` |
|:--|--:|:--:|--:|--:|--:|--:|--:|--:|:--:|--:|--:|--:|
| `bun_zipper_res4.ply` | 948 | `reversed` | 4.85 ms | 4.86 ms | 3.18 ms | 1.00× | 6.8e-06 | 1.0e-05 | `reversed` | 7.96 ms | 7.93 ms | 2.21 ms |
| `bun_zipper.ply` | 69,451 | `reversed` | 17.78 ms | 16.53 ms | 28.98 ms | 0.93× | 1.1e-05 | 1.2e-05 | `reversed` | 10.55 ms | 10.06 ms | 50.10 ms |
| `dragon_vrip_res2.ply` | 202,520 | `reversed` | 49.31 ms | 49.31 ms | 51.85 ms | 1.00× | 1.6e-05 | 9.1e-06 | `reversed` | 22.28 ms | 23.00 ms | 102.28 ms |
| `Armadillo.ply` | 345,944 | `twostage` | 51.48 ms | 68.57 ms | 51.05 ms | 1.33× | 1.7e-05 | 3.9e-05 | `reversed` | 27.59 ms | 28.26 ms | 111.89 ms |
| `dragon_vrip.ply` | 871,414 | `twostage` | 88.65 ms | 184.38 ms | 88.64 ms | 2.08× | 2.4e-05 | 8.8e-05 | `reversed` | 74.75 ms | 74.23 ms | 195.51 ms |
| `happy_vrip.ply` | 1,087,716 | `twostage` | 89.58 ms | 226.01 ms | 89.61 ms | 2.52× | 2.5e-05 | 1.1e-04 | `reversed` | 90.35 ms | 90.66 ms | 200.90 ms |
| `lucy.ply` | 28,055,742 | `twostage` | 279.90 ms | 5.67 s | 279.97 ms | **20.2×** | 1.9e-05 | 1.1e-04 | `twostage` | 518.89 ms | 2.29 s | 518.45 ms |

### Dense `128³` grid regime (`M = 2,097,152`, `β = -1`, D = 4)

Full report: [`results/api-crossover-grid-v1/README.md`](results/api-crossover-grid-v1/README.md) ·
[raw JSON](results/api-crossover-grid-v1/results.json) ·
[SVG assets](results/api-crossover-grid-v1/assets/)

![Grid D=4 Point cloud — Fast time per call](results/api-crossover-grid-v1/assets/joint-d4-pn-fast.svg)

| Mesh | N | `gg` `auto` choice | `gg` `auto` | `gg` `reversed` | `gg` `twostage` | `gg` `auto` vs `rev` | `auto` `dL/dn` | `auto` `dL/dp` | `pg` `auto` choice | `pg` `auto` | `pg` `reversed` | `pg` `twostage` |
|:--|--:|:--:|--:|--:|--:|--:|--:|--:|:--:|--:|--:|--:|
| `bun_zipper_res4.ply` | 948 | `reversed` | 3.98 ms | 3.88 ms | 14.91 ms | 0.97× | 6.2e-06 | 7.4e-06 | `reversed` | 5.85 ms | 5.75 ms | 8.34 ms |
| `bun_zipper.ply` | 69,451 | `reversed` | 7.58 ms | 7.33 ms | 113.56 ms | 0.97× | 1.1e-04 | 1.2e-05 | `reversed` | 6.80 ms | 6.45 ms | 198.95 ms |
| `Armadillo.ply` | 345,944 | `reversed` | 18.64 ms | 18.91 ms | 129.46 ms | 1.01× | 1.0e-04 | 1.4e-05 | `reversed` | 15.68 ms | 15.66 ms | 307.49 ms |
| `dragon_vrip.ply` | 871,414 | `reversed` | 42.27 ms | 42.48 ms | 163.51 ms | 1.00× | 1.0e-04 | 1.4e-05 | `reversed` | 35.48 ms | 35.99 ms | 418.07 ms |
| `happy_vrip.ply` | 1,087,716 | `reversed` | 51.36 ms | 51.43 ms | 126.09 ms | 1.00× | 6.9e-05 | 1.8e-05 | `reversed` | 42.48 ms | 42.57 ms | 342.91 ms |
| `lucy.ply` | 28,055,742 | `twostage` | 206.99 ms | 1.22 s | 208.79 ms | **5.92×** | 2.4e-05 | 1.4e-04 | `twostage` | 474.08 ms | 1.03 s | 479.07 ms |

### Focused `dL/dp` & `dL/dn` β-sweep (`dragon_vrip.ply`, near-surface `400k`)

Full report: [`results/api-dlp-sweep-v1/README.md`](results/api-dlp-sweep-v1/README.md) ·
[raw JSON](results/api-dlp-sweep-v1/results.json) ·
[SVG assets](results/api-dlp-sweep-v1/assets/)

| Variant | β | Fast | `dL/dn` Rel. RMS | `dL/dp` Rel. RMS |
|:--|--:|--:|--:|--:|
| `reversed` | 2.0 | 93.74 ms | 8.8e-05 | 1.0e-05 |
| `twostage` (rank-5 default) | 3.0 | 41.69 ms | 3.1e-04 | 1.0e-03 |
| `twostage` (rank-5 default) | 4.0 | 64.81 ms | 7.6e-05 | 2.8e-04 |
| `twostage` (rank-5 default) | 5.0 | 89.04 ms | **2.4e-05** | **8.8e-05** |
| `twostage-exact` (`exact_transpose=True`) | 5.0 | 88.91 ms | 7.3e-04 | 8.8e-05 |
| `twostage-exact` (`exact_transpose=True`) | 6.0 | 114.98 ms | 3.7e-04 | 3.1e-05 |

### Committed checkpointed runs

1. **[Near-surface API crossover: `results/api-crossover-near-v1/README.md`](results/api-crossover-near-v1/README.md)** ·
   [raw JSON](results/api-crossover-near-v1/results.json) ·
   [checkpoint](results/api-crossover-near-v1/checkpoint.jsonl) ·
   [SVG assets](results/api-crossover-near-v1/assets/)
   — 16 Stanford meshes (`N = 948 .. 28.1M`), `pn`, `D = 4`, `gg` + `pg`,
   `400k` near-surface queries, `auto` / `reversed` / `twostage` at default
   `β = -1`.
2. **[Grid API crossover: `results/api-crossover-grid-v1/README.md`](results/api-crossover-grid-v1/README.md)** ·
   [raw JSON](results/api-crossover-grid-v1/results.json) ·
   [checkpoint](results/api-crossover-grid-v1/checkpoint.jsonl) ·
   [SVG assets](results/api-crossover-grid-v1/assets/)
   — Same 16 Stanford meshes on a `128³ = 2.1M` uniform grid at default
   `β = -1`.
3. **[Focused `dL/dp` β-sweep: `results/api-dlp-sweep-v1/README.md`](results/api-dlp-sweep-v1/README.md)** ·
   [raw JSON](results/api-dlp-sweep-v1/results.json) ·
   [checkpoint](results/api-dlp-sweep-v1/checkpoint.jsonl) ·
   [SVG assets](results/api-dlp-sweep-v1/assets/)
   — `dragon_vrip.ply` (`871k`), `400k` near-surface queries, `reversed` /
   `twostage` / `twostage-exact`, `β ∈ {2.0, 3.0, 3.5, 4.0, 5.0, 6.0}`,
   `target = 1e-4`.
4. Historical pre-cleanup runs (legacy environment-variable switches):
   [`results/adjoint-comparison-v1/README.md`](results/adjoint-comparison-v1/README.md),
   [`results/adjoint-comparison-v2/README.md`](results/adjoint-comparison-v2/README.md).
