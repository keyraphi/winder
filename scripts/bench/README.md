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
without `-o`, tables are printed to stdout. Charts require Matplotlib. Existing
numeric tables never depend on it. Related options:

```text
--ops wn pf qg qgp gg pgg pg       subset of operations
--d-payload 3 4 8                  payload dimensions
--grid 128 --brute-grid 16         query-grid sizes
--no-brute --no-setup              omit reference / one-time setup timings
--beta 2.0                         one β value; β=-1 uses per-geometry defaults
--beta-sweep 1.5 2.0 2.5 3.0      per-variant sweep (values are sorted, deduplicated)
--target-rel-rms 0.01              stop each sweep at Rel. RMS <= target
--broken                           remove 50% of triangles
```

### Adjoint-variant comparison

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python scripts/bench/bench_winder.py \
  MESH_DIR \
  --geometry mesh soup pn --d-payload 4 \
  --adjoint-variants reversed-split twostage-harmonic-5 twostage-cartesian-3 \
  --beta-sweep 1.5 2.0 2.5 3.0 4.0 5.0 \
  --target-rel-rms 0.01 \
  --warmup 1 --iters 3 --seed 42 \
  --results-root scripts/bench/results \
  --run-name adjoint-comparison \
  --checkpoint --charts \
  -o scripts/bench/README.md
```

Choose any nonempty subset of the three variants, but list them **explicitly**.
Only one run is performed per variant. They are not separate production APIs;
they temporarily set/clear process environment variables for each call.

| Variant | What is measured |
|:--|:--|
| `reversed-split` | Reversed adjoint; `WINDER_SPLIT` unset = automatic query splitting; two-stage settings cleared. |
| `twostage-harmonic-5` | `WINDER_ADJOINT=twostage`; `WINDER_TS_RANK=5`; Cartesian overrides cleared. |
| `twostage-cartesian-3` | `WINDER_ADJOINT=twostage`; `WINDER_TS_DP_ORDER=3`; `WINDER_TS_RANK` cleared. |

Relevant inherited `WINDER_*` values are restored afterward. In explicit
variant mode, unrelated algorithm/cache switches are cleared, including
`WINDER_TS_DN_RANK`, `WINDER_TS_PROFILE`, `WINDER_TS_NEARSPLIT`,
`WINDER_TS_LISTCAP`, `WINDER_TS_STATS`, `WINDER_TWOSTAGE_CACHE`, and
`WINDER_SPLIT`. `reversed-split` does **not** mean `WINDER_SPLIT=1`; it means
reversed adjoint + automatic split. Two-stage variants clear `WINDER_SPLIT`.
Which paths honor a switch depends on geometry kind, operation, problem size,
and payload dimension.

### Checkpointing + versioned output

Checkpointed runs require `--adjoint-variants`, a `--results-root`, or
`--resume`; `--checkpoint` is the checkpointing alias. They create
`results/<run-name>-v1`, `results/<run-name>-v2`, … under `--results-root`
(default `scripts/bench/results`, root-level `results/` for checkpoint-only),
never reuse an old version directory for a fresh run. With checkpointing but no
`-o`, output goes to `<version>/README.md`. Both caller `-o` output and version
output may be written.

Each version contains:

```text
checkpoint.jsonl    append + fsync after every fully successful per-β record
results.json        raw result records + configuration metadata emitted by run
README.md           rendered tables + links to SVGs
assets/*.svg        per-table + cross-variant charts, when --charts is used
```

`checkpoint.jsonl` has one header + one JSON record per completed result.
Failed / non-finite results are not checkpointed; failed operations are retried
on resume. Checkpoint keys include resolved mesh, kind, D, variant, β. Saved
results replay cached β sweeps + early stops. To continue an interrupted run,
repeat **all** original arguments, explicitly state the **same** variant list,
and add `--resume <version-dir>`:

```bash
# Add `--resume scripts/bench/results/adjoint-comparison-v1`
# to the same checkpointed command above; do not create a new version.
```

Resume verifies checkpoint format, exactly matching variants, and matching
configuration: `format`; `mesh_dir` + resolved `meshes`; `kinds`; `d_payload`;
`betas`; `ops`; `grid`; `brute_grid`; `no_brute`; `setup`; `warmup`;
`iters`; `seed`; `broken`; `target_rel_rms`. Use a **new version** for a new
variant or changed configuration; do not mix results. Other conditions such as
hardware, `use_kahan`, epsilon, payload/query contents, and software versions
are not encoded in checkpoint keys; keep them unchanged for fair resume.

To re-render saved output without GPU benchmarking:

```bash
python scripts/bench/bench_winder.py --from-json \
  scripts/bench/results/adjoint-comparison-v1/results.json \
  --charts -o /tmp/bench-re-render.md
```

The raw checkpoint + results layout is intentionally ignored by ordinary
`results/` gitignore rules for local runs; commit a selected version explicitly
(`git add -f <version-dir>`) when its outputs should ship. The checkpointed run
linked below was added and committed.

## Reading the results

### Latest checkpointed run

**[Full generated report: `results/adjoint-comparison-v1/README.md`](results/adjoint-comparison-v1/README.md)**
· [raw JSON](results/adjoint-comparison-v1/results.json)
· [checkpoint](results/adjoint-comparison-v1/checkpoint.jsonl)
· [SVG assets](results/adjoint-comparison-v1/assets/)

Scope: one mesh (`Armadillo.ply`); `mesh`, `soup`, `pn`; D=4; all seven
operations; three variants; per-variant β sweep `1.5 / 2.0 / 2.5 / 3.0 / 4.0 /
5.0`; target `Rel. RMS ≤ 0.01`; seed 42; FP32; 2.1M fast queries; `seed`
controls payload + query adjoints. Conditions and exact recorded stopping β are
in each table; recorded β values stop once target is reached.

### Per-operation tables

Operations are `wn` winding forward, `pf` payload forward, `qg` query-gradient
(scalar), `qgp` query-gradient (payload), `gg` geometry-gradient (scalar),
`pgg` geometry-gradient (payload), `pg` payload-gradient. `D` is payload
dimension; `mesh` shares vertices, `soup` explicit triangles, `pn` oriented
point cloud.

| Column | Meaning |
|:--|:--|
| **Fast** | Median end-to-end GPU time; one-time setup listed separately. |
| **Brute (extrap.)** | Exact brute-force time on a smaller grid, extrapolated to fast query count. |
| **Speedup** | Brute extrapolated / Fast at the **same β**, not equal accuracy. |
| **RMS err** | `||fast − brute||₂ / √M`. |
| **Rel. RMS** | `RMS err / RMS(brute)`, i.e. relative RMS error. |
| **β** | Barnes–Hut opening criterion. Lower β = more approximation; higher β = closer to brute force. `-1` = per-geometry default. |
| **One-time setup** | Field + adjoint construction / first-call + query-BVH build + query setup, when enabled. |

Fast grid, brute grid, extrapolation, query count, scene scale, hardware,
software, environment, and scope are stated in headers / `results.json`.
Accuracy and brute references are measured on the smaller brute grid unless
noted. Extrapolated timing is not full-grid accuracy.

### Charts

Generated image links are relative to the Markdown file; committing both keeps
GitHub rendering. Every numeric table remains available if a chart has no
renderable points.

- **Fast vs brute time**, **Speedup**, **Relative accuracy** per table.
- **Speed–accuracy** per operation + variant + recorded β; log axes omit only
  non-positive / failed rendering points, which remain visible in tables.
- **Cross-variant equal accuracy** per operation: which variant reaches target;
  fastest recorded run meeting accuracy; or closest achieved accuracy if no
  recorded β reaches it. Speed at equal accuracy is **not** speed at equal β.
- `Reached`, reported β, accuracy at reported point, best/closest accuracy,
  Fast / speedup at equal accuracy. `Fast at equal accuracy` appears only when
  target was reached. If target was not reached, accuracy shown is closest, not
  equal accuracy.
- Failed / missing / zero / non-finite entries are not silently converted into
  accuracy or speed; numeric tables retain status + em-dashes / failed.

### Fair comparison + interpretation

Compare variants only for identical mesh / kind / D / operation / β, scene,
queries, `grad_output`, `payload`, seed, grids, `use_kahan`, hardware, software,
and **equal accuracy**, not just equal β. This run reports per operation + kind,
not one aggregate winner. `reversed-split`, `twostage-harmonic-5`, and
`twostage-cartesian-3` can have different error at the same β; sweep β to equal
accuracy. `Rel RMS ≤ 0.01` is a practical target, not a universal correctness
bound. Brute-force references are independent of adjoint variant; repeated
measurements across variants can differ from run-to-run noise. One-time setup
is separate from per-call timing.

Some operations are not implemented on a two-stage path; `mesh`, `soup`,
point-normal, unaffected operations, and ineligible cases can remain unchanged
across variants. Two-stage selection for point-normal uses reversed / two-stage
point-normal paths; payload two-stage has production restrictions; verify which
path actually reads a switch before inferring speed. Actual result interpretation
and per-operation numbers follow below. Do not infer variant superiority from
unaffected or noise-level rows. The production runtime defaults are unchanged;
these are benchmark environment variants, not claims that production defaults
were switched.

- **GPU:** NVIDIA GeForce RTX 4090 (sm_89, 128 SMs, 24 GB)
- **Software:** winder 0.1.0b6 · torch 2.13.0+cu132 (CUDA 13.2) · Python 3.12.6
- **Date:** 2026-12-08
- **Scope:** Armadillo.ply; mesh + soup + point-normal; D=4; all seven operations; three adjoint variants; per-variant β sweep; equal accuracy target 0.01; seed 42.

**Reproduce / resume.**

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python scripts/bench/bench_winder.py \
  /graphics/scratch3/datasets/stanford_3d_scanning_repository/reconstructions/Armadillo.ply \
  --geometry mesh soup pn --d-payload 4 \
  --adjoint-variants reversed-split twostage-harmonic-5 twostage-cartesian-3 \
  --beta-sweep 1.5 2.0 2.5 3.0 4.0 5.0 --target-rel-rms 0.01 \
  --warmup 1 --iters 3 --seed 42 \
  --results-root scripts/bench/results --run-name adjoint-comparison \
  --checkpoint --charts \
  --resume scripts/bench/results/adjoint-comparison-v1 \
  -o scripts/bench/README.md
```

## Triangle mesh · D = 4

### Adjoint variant: `reversed-split`

Reversed adjoint; query splitting unset = automatic; no two-stage variables.

### β = 1.5

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 1.5
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.54 ms | 44.09 s | **6,738×** | 1.6e-03 | 7.6e-03 |
| Payload forward (D=4) | 18.43 ms | 54.62 s | **2,964×** | 1.3e-04 | 2.1e-02 |
| Query grad (scalar) | 9.33 ms | 53.46 s | **5,732×** | 2.8e-04 | 6.5e-03 |
| Query grad (payload) | 26.19 ms | 80.03 s | **3,056×** | 1.1e-04 | 6.2e-03 |
| Geometry grad (scalar) | 39.00 ms | 6.92 s | **177×** | 9.5e-07 | 3.7e-04 |
| Geometry grad (payload) | 36.93 ms | 8.76 s | **237×** | 1.7e-05 | 2.6e-03 |
| Payload grad | 16.09 ms | 4.17 s | **259×** | 1.8e-06 | 2.6e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.68 ms |
| `PayloadField` (BVH build) | 1.76 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 42.26 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 38.76 ms |

![Armadillo.ply · mesh · D=4 · reversed-split · β=1.5 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-reversed-split-beta-index-0-1.5-time.svg)

![Armadillo.ply · mesh · D=4 · reversed-split · β=1.5 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-reversed-split-beta-index-0-1.5-speedup.svg)

![Armadillo.ply · mesh · D=4 · reversed-split · β=1.5 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-reversed-split-beta-index-0-1.5-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **6,738×** | **2,964×** | **177×** | **259×** | 2.1e-02 | 152.51 ms |

### β = 2.0

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 2.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.60 ms | 44.09 s | **4,160×** | 4.8e-04 | 2.3e-03 |
| Payload forward (D=4) | 31.81 ms | 54.62 s | **1,717×** | 5.7e-05 | 9.7e-03 |
| Query grad (scalar) | 16.22 ms | 53.46 s | **3,295×** | 9.4e-05 | 2.2e-03 |
| Query grad (payload) | 45.76 ms | 80.03 s | **1,749×** | 6.3e-05 | 3.5e-03 |
| Geometry grad (scalar) | 60.58 ms | 6.92 s | **114×** | 4.1e-07 | 1.6e-04 |
| Geometry grad (payload) | 56.97 ms | 8.76 s | **154×** | 8.1e-06 | 1.2e-03 |
| Payload grad | 23.91 ms | 4.17 s | **175×** | 8.7e-07 | 1.3e-03 |

![Armadillo.ply · mesh · D=4 · reversed-split · β=2.0 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-reversed-split-beta-index-1-2.0-time.svg)

![Armadillo.ply · mesh · D=4 · reversed-split · β=2.0 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-reversed-split-beta-index-1-2.0-speedup.svg)

![Armadillo.ply · mesh · D=4 · reversed-split · β=2.0 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-reversed-split-beta-index-1-2.0-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **4,160×** | **1,717×** | **114×** | **175×** | 9.7e-03 | 245.85 ms |

## Triangle mesh · D = 4

### Adjoint variant: `twostage-harmonic-5`

Two-stage adjoint; harmonic far-field rows, rank 5; Cartesian overrides removed.

### β = 1.5

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 1.5
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.51 ms | 44.21 s | **6,787×** | 1.6e-03 | 7.6e-03 |
| Payload forward (D=4) | 18.40 ms | 54.62 s | **2,968×** | 1.3e-04 | 2.1e-02 |
| Query grad (scalar) | 9.36 ms | 53.63 s | **5,732×** | 2.8e-04 | 6.5e-03 |
| Query grad (payload) | 26.10 ms | 80.31 s | **3,077×** | 1.1e-04 | 6.2e-03 |
| Geometry grad (scalar) | 39.44 ms | 6.93 s | **176×** | 9.5e-07 | 3.7e-04 |
| Geometry grad (payload) | 37.65 ms | 8.76 s | **233×** | 1.7e-05 | 2.6e-03 |
| Payload grad | 15.82 ms | 4.20 s | **266×** | 1.8e-06 | 2.6e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.71 ms |
| `PayloadField` (BVH build) | 1.77 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 41.76 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 38.65 ms |

![Armadillo.ply · mesh · D=4 · twostage-harmonic-5 · β=1.5 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-twostage-harmonic-5-beta-index-0-1.5-time.svg)

![Armadillo.ply · mesh · D=4 · twostage-harmonic-5 · β=1.5 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-twostage-harmonic-5-beta-index-0-1.5-speedup.svg)

![Armadillo.ply · mesh · D=4 · twostage-harmonic-5 · β=1.5 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-twostage-harmonic-5-beta-index-0-1.5-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **6,787×** | **2,968×** | **176×** | **266×** | 2.1e-02 | 153.28 ms |

### β = 2.0

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 2.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.64 ms | 44.21 s | **4,154×** | 4.8e-04 | 2.3e-03 |
| Payload forward (D=4) | 32.03 ms | 54.62 s | **1,706×** | 5.7e-05 | 9.7e-03 |
| Query grad (scalar) | 15.82 ms | 53.63 s | **3,390×** | 9.4e-05 | 2.2e-03 |
| Query grad (payload) | 46.12 ms | 80.31 s | **1,741×** | 6.3e-05 | 3.5e-03 |
| Geometry grad (scalar) | 60.51 ms | 6.93 s | **115×** | 4.1e-07 | 1.6e-04 |
| Geometry grad (payload) | 56.02 ms | 8.76 s | **156×** | 8.1e-06 | 1.2e-03 |
| Payload grad | 24.01 ms | 4.20 s | **175×** | 8.7e-07 | 1.3e-03 |

![Armadillo.ply · mesh · D=4 · twostage-harmonic-5 · β=2.0 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-twostage-harmonic-5-beta-index-1-2.0-time.svg)

![Armadillo.ply · mesh · D=4 · twostage-harmonic-5 · β=2.0 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-twostage-harmonic-5-beta-index-1-2.0-speedup.svg)

![Armadillo.ply · mesh · D=4 · twostage-harmonic-5 · β=2.0 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-twostage-harmonic-5-beta-index-1-2.0-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **4,154×** | **1,706×** | **115×** | **175×** | 9.7e-03 | 245.16 ms |

## Triangle mesh · D = 4

### Adjoint variant: `twostage-cartesian-3`

Two-stage adjoint; Cartesian order-3 rows; harmonic-rank overrides removed.

### β = 1.5

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 1.5
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.57 ms | 44.22 s | **6,735×** | 1.6e-03 | 7.6e-03 |
| Payload forward (D=4) | 18.37 ms | 54.62 s | **2,973×** | 1.3e-04 | 2.1e-02 |
| Query grad (scalar) | 9.45 ms | 53.60 s | **5,674×** | 2.8e-04 | 6.5e-03 |
| Query grad (payload) | 26.38 ms | 80.29 s | **3,043×** | 1.1e-04 | 6.2e-03 |
| Geometry grad (scalar) | 39.74 ms | 6.98 s | **176×** | 9.5e-07 | 3.7e-04 |
| Geometry grad (payload) | 36.98 ms | 8.81 s | **238×** | 1.7e-05 | 2.6e-03 |
| Payload grad | 16.00 ms | 4.19 s | **262×** | 1.8e-06 | 2.6e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.65 ms |
| `PayloadField` (BVH build) | 1.72 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 41.05 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 38.50 ms |

![Armadillo.ply · mesh · D=4 · twostage-cartesian-3 · β=1.5 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-twostage-cartesian-3-beta-index-0-1.5-time.svg)

![Armadillo.ply · mesh · D=4 · twostage-cartesian-3 · β=1.5 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-twostage-cartesian-3-beta-index-0-1.5-speedup.svg)

![Armadillo.ply · mesh · D=4 · twostage-cartesian-3 · β=1.5 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-twostage-cartesian-3-beta-index-0-1.5-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **6,735×** | **2,973×** | **176×** | **262×** | 2.1e-02 | 153.49 ms |

### β = 2.0

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 2.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.62 ms | 44.22 s | **4,164×** | 4.8e-04 | 2.3e-03 |
| Payload forward (D=4) | 32.10 ms | 54.62 s | **1,701×** | 5.7e-05 | 9.7e-03 |
| Query grad (scalar) | 15.68 ms | 53.60 s | **3,419×** | 9.4e-05 | 2.2e-03 |
| Query grad (payload) | 46.12 ms | 80.29 s | **1,741×** | 6.3e-05 | 3.5e-03 |
| Geometry grad (scalar) | 61.03 ms | 6.98 s | **114×** | 4.1e-07 | 1.6e-04 |
| Geometry grad (payload) | 56.75 ms | 8.81 s | **155×** | 8.1e-06 | 1.2e-03 |
| Payload grad | 23.98 ms | 4.19 s | **175×** | 8.7e-07 | 1.3e-03 |

![Armadillo.ply · mesh · D=4 · twostage-cartesian-3 · β=2.0 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-twostage-cartesian-3-beta-index-1-2.0-time.svg)

![Armadillo.ply · mesh · D=4 · twostage-cartesian-3 · β=2.0 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-twostage-cartesian-3-beta-index-1-2.0-speedup.svg)

![Armadillo.ply · mesh · D=4 · twostage-cartesian-3 · β=2.0 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-twostage-cartesian-3-beta-index-1-2.0-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **4,164×** | **1,701×** | **114×** | **175×** | 9.7e-03 | 246.28 ms |

## Triangle soup · D = 4

### Adjoint variant: `reversed-split`

Reversed adjoint; query splitting unset = automatic; no two-stage variables.

### β = 1.5

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 1.5
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.47 ms | 44.10 s | **6,815×** | 1.6e-03 | 7.6e-03 |
| Payload forward (D=4) | 18.40 ms | 54.55 s | **2,964×** | 1.3e-04 | 2.1e-02 |
| Query grad (scalar) | 9.39 ms | 53.54 s | **5,702×** | 2.8e-04 | 6.5e-03 |
| Query grad (payload) | 26.13 ms | 79.97 s | **3,061×** | 1.1e-04 | 6.2e-03 |
| Geometry grad (scalar) | 39.25 ms | 6.64 s | **169×** | 2.2e-06 | 1.9e-03 |
| Geometry grad (payload) | 36.51 ms | 8.46 s | **232×** | 7.0e-06 | 2.6e-03 |
| Payload grad | 15.43 ms | 3.79 s | **246×** | 1.8e-06 | 2.6e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.87 ms |
| `PayloadField` (BVH build) | 1.90 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 41.81 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 38.02 ms |

![Armadillo.ply · soup · D=4 · reversed-split · β=1.5 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-reversed-split-beta-index-0-1.5-time.svg)

![Armadillo.ply · soup · D=4 · reversed-split · β=1.5 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-reversed-split-beta-index-0-1.5-speedup.svg)

![Armadillo.ply · soup · D=4 · reversed-split · β=1.5 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-reversed-split-beta-index-0-1.5-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **6,815×** | **2,964×** | **169×** | **246×** | 2.1e-02 | 151.58 ms |

### β = 2.0

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 2.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.51 ms | 44.10 s | **4,196×** | 4.8e-04 | 2.3e-03 |
| Payload forward (D=4) | 31.71 ms | 54.55 s | **1,720×** | 5.7e-05 | 9.7e-03 |
| Query grad (scalar) | 15.67 ms | 53.54 s | **3,416×** | 9.4e-05 | 2.2e-03 |
| Query grad (payload) | 45.81 ms | 79.97 s | **1,746×** | 6.3e-05 | 3.5e-03 |
| Geometry grad (scalar) | 60.35 ms | 6.64 s | **110×** | 1.0e-06 | 8.7e-04 |
| Geometry grad (payload) | 55.97 ms | 8.46 s | **151×** | 3.3e-06 | 1.2e-03 |
| Payload grad | 23.21 ms | 3.79 s | **163×** | 8.7e-07 | 1.3e-03 |

![Armadillo.ply · soup · D=4 · reversed-split · β=2.0 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-reversed-split-beta-index-1-2.0-time.svg)

![Armadillo.ply · soup · D=4 · reversed-split · β=2.0 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-reversed-split-beta-index-1-2.0-speedup.svg)

![Armadillo.ply · soup · D=4 · reversed-split · β=2.0 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-reversed-split-beta-index-1-2.0-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **4,196×** | **1,720×** | **110×** | **163×** | 9.7e-03 | 243.23 ms |

## Triangle soup · D = 4

### Adjoint variant: `twostage-harmonic-5`

Two-stage adjoint; harmonic far-field rows, rank 5; Cartesian overrides removed.

### β = 1.5

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 1.5
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.57 ms | 44.10 s | **6,709×** | 1.6e-03 | 7.6e-03 |
| Payload forward (D=4) | 18.45 ms | 54.66 s | **2,964×** | 1.3e-04 | 2.1e-02 |
| Query grad (scalar) | 9.56 ms | 53.52 s | **5,596×** | 2.8e-04 | 6.5e-03 |
| Query grad (payload) | 26.16 ms | 80.05 s | **3,060×** | 1.1e-04 | 6.2e-03 |
| Geometry grad (scalar) | 39.16 ms | 6.55 s | **167×** | 2.2e-06 | 1.9e-03 |
| Geometry grad (payload) | 36.31 ms | 8.36 s | **230×** | 7.0e-06 | 2.6e-03 |
| Payload grad | 15.34 ms | 3.80 s | **248×** | 1.8e-06 | 2.6e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.97 ms |
| `PayloadField` (BVH build) | 1.92 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 41.61 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 38.66 ms |

![Armadillo.ply · soup · D=4 · twostage-harmonic-5 · β=1.5 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-twostage-harmonic-5-beta-index-0-1.5-time.svg)

![Armadillo.ply · soup · D=4 · twostage-harmonic-5 · β=1.5 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-twostage-harmonic-5-beta-index-0-1.5-speedup.svg)

![Armadillo.ply · soup · D=4 · twostage-harmonic-5 · β=1.5 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-twostage-harmonic-5-beta-index-0-1.5-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **6,709×** | **2,964×** | **167×** | **248×** | 2.1e-02 | 151.56 ms |

### β = 2.0

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 2.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.51 ms | 44.10 s | **4,194×** | 4.8e-04 | 2.3e-03 |
| Payload forward (D=4) | 32.02 ms | 54.66 s | **1,707×** | 5.7e-05 | 9.7e-03 |
| Query grad (scalar) | 16.37 ms | 53.52 s | **3,269×** | 9.4e-05 | 2.2e-03 |
| Query grad (payload) | 46.13 ms | 80.05 s | **1,735×** | 6.3e-05 | 3.5e-03 |
| Geometry grad (scalar) | 60.59 ms | 6.55 s | **108×** | 1.0e-06 | 8.7e-04 |
| Geometry grad (payload) | 55.96 ms | 8.36 s | **149×** | 3.3e-06 | 1.2e-03 |
| Payload grad | 23.31 ms | 3.80 s | **163×** | 8.7e-07 | 1.3e-03 |

![Armadillo.ply · soup · D=4 · twostage-harmonic-5 · β=2.0 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-twostage-harmonic-5-beta-index-1-2.0-time.svg)

![Armadillo.ply · soup · D=4 · twostage-harmonic-5 · β=2.0 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-twostage-harmonic-5-beta-index-1-2.0-speedup.svg)

![Armadillo.ply · soup · D=4 · twostage-harmonic-5 · β=2.0 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-twostage-harmonic-5-beta-index-1-2.0-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **4,194×** | **1,707×** | **108×** | **163×** | 9.7e-03 | 244.89 ms |

## Triangle soup · D = 4

### Adjoint variant: `twostage-cartesian-3`

Two-stage adjoint; Cartesian order-3 rows; harmonic-rank overrides removed.

### β = 1.5

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 1.5
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.55 ms | 44.25 s | **6,754×** | 1.6e-03 | 7.6e-03 |
| Payload forward (D=4) | 18.45 ms | 54.52 s | **2,955×** | 1.3e-04 | 2.1e-02 |
| Query grad (scalar) | 9.34 ms | 53.50 s | **5,727×** | 2.8e-04 | 6.5e-03 |
| Query grad (payload) | 26.14 ms | 79.97 s | **3,060×** | 1.1e-04 | 6.2e-03 |
| Geometry grad (scalar) | 39.62 ms | 6.52 s | **165×** | 2.2e-06 | 1.9e-03 |
| Geometry grad (payload) | 36.34 ms | 8.34 s | **230×** | 7.0e-06 | 2.6e-03 |
| Payload grad | 15.31 ms | 3.79 s | **248×** | 1.8e-06 | 2.6e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.86 ms |
| `PayloadField` (BVH build) | 1.92 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 41.55 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 38.69 ms |

![Armadillo.ply · soup · D=4 · twostage-cartesian-3 · β=1.5 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-twostage-cartesian-3-beta-index-0-1.5-time.svg)

![Armadillo.ply · soup · D=4 · twostage-cartesian-3 · β=1.5 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-twostage-cartesian-3-beta-index-0-1.5-speedup.svg)

![Armadillo.ply · soup · D=4 · twostage-cartesian-3 · β=1.5 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-twostage-cartesian-3-beta-index-0-1.5-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **6,754×** | **2,955×** | **165×** | **248×** | 2.1e-02 | 151.74 ms |

### β = 2.0

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 2.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.54 ms | 44.25 s | **4,198×** | 4.8e-04 | 2.3e-03 |
| Payload forward (D=4) | 31.91 ms | 54.52 s | **1,708×** | 5.7e-05 | 9.7e-03 |
| Query grad (scalar) | 16.33 ms | 53.50 s | **3,276×** | 9.4e-05 | 2.2e-03 |
| Query grad (payload) | 45.99 ms | 79.97 s | **1,739×** | 6.3e-05 | 3.5e-03 |
| Geometry grad (scalar) | 60.53 ms | 6.52 s | **108×** | 1.0e-06 | 8.7e-04 |
| Geometry grad (payload) | 55.54 ms | 8.34 s | **150×** | 3.3e-06 | 1.2e-03 |
| Payload grad | 23.40 ms | 3.79 s | **162×** | 8.7e-07 | 1.3e-03 |

![Armadillo.ply · soup · D=4 · twostage-cartesian-3 · β=2.0 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-twostage-cartesian-3-beta-index-1-2.0-time.svg)

![Armadillo.ply · soup · D=4 · twostage-cartesian-3 · β=2.0 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-twostage-cartesian-3-beta-index-1-2.0-speedup.svg)

![Armadillo.ply · soup · D=4 · twostage-cartesian-3 · β=2.0 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-twostage-cartesian-3-beta-index-1-2.0-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **4,198×** | **1,708×** | **108×** | **162×** | 9.7e-03 | 244.24 ms |

## Point cloud · D = 4

### Adjoint variant: `reversed-split`

Reversed adjoint; query splitting unset = automatic; no two-stage variables.

### β = 1.5

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 1.5
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 4.54 ms | 8.50 s | **1,872×** | 1.7e-03 | 8.2e-03 |
| Payload forward (D=4) | 19.55 ms | 21.48 s | **1,099×** | 1.4e-04 | 2.8e-02 |
| Query grad (scalar) | 6.25 ms | 12.44 s | **1,990×** | 3.2e-04 | 8.5e-03 |
| Query grad (payload) | 23.55 ms | 40.86 s | **1,735×** | 1.5e-04 | 1.2e-02 |
| Geometry grad (scalar) | 5.03 ms | 1.46 s | **290×** | 7.3e-06 | 2.3e-03 |
| Geometry grad (payload) | 4.55 ms | 3.23 s | **711×** | 2.3e-05 | 3.1e-03 |
| Payload grad | 4.49 ms | 1.35 s | **301×** | 1.8e-06 | 3.0e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.90 ms |
| `PayloadField` (BVH build) | 1.07 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 7.36 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 7.16 ms |

![Armadillo.ply · pn · D=4 · reversed-split · β=1.5 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-reversed-split-beta-index-0-1.5-time.svg)

![Armadillo.ply · pn · D=4 · reversed-split · β=1.5 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-reversed-split-beta-index-0-1.5-speedup.svg)

![Armadillo.ply · pn · D=4 · reversed-split · β=1.5 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-reversed-split-beta-index-0-1.5-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **1,872×** | **1,099×** | **290×** | **301×** | 2.8e-02 | 67.95 ms |

### β = 2.0

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 2.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.61 ms | 8.50 s | **1,285×** | 5.3e-04 | 2.6e-03 |
| Payload forward (D=4) | 33.27 ms | 21.48 s | **646×** | 7.5e-05 | 1.5e-02 |
| Query grad (scalar) | 9.81 ms | 12.44 s | **1,268×** | 1.2e-04 | 3.3e-03 |
| Query grad (payload) | 41.01 ms | 40.86 s | **996×** | 8.8e-05 | 7.5e-03 |
| Geometry grad (scalar) | 7.45 ms | 1.46 s | **196×** | 3.3e-06 | 1.0e-03 |
| Geometry grad (payload) | 6.57 ms | 3.23 s | **492×** | 1.1e-05 | 1.4e-03 |
| Payload grad | 6.51 ms | 1.35 s | **208×** | 8.8e-07 | 1.5e-03 |

![Armadillo.ply · pn · D=4 · reversed-split · β=2.0 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-reversed-split-beta-index-1-2.0-time.svg)

![Armadillo.ply · pn · D=4 · reversed-split · β=2.0 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-reversed-split-beta-index-1-2.0-speedup.svg)

![Armadillo.ply · pn · D=4 · reversed-split · β=2.0 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-reversed-split-beta-index-1-2.0-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **1,285×** | **646×** | **196×** | **208×** | 1.5e-02 | 111.23 ms |

### β = 2.5

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 2.5
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.60 ms | 8.50 s | **885×** | 2.2e-04 | 1.1e-03 |
| Payload forward (D=4) | 51.87 ms | 21.48 s | **414×** | 3.8e-05 | 7.6e-03 |
| Query grad (scalar) | 14.62 ms | 12.44 s | **851×** | 5.2e-05 | 1.4e-03 |
| Query grad (payload) | 63.91 ms | 40.86 s | **639×** | 5.4e-05 | 4.6e-03 |
| Geometry grad (scalar) | 10.39 ms | 1.46 s | **140×** | 1.7e-06 | 5.3e-04 |
| Geometry grad (payload) | 9.22 ms | 3.23 s | **351×** | 5.7e-06 | 7.5e-04 |
| Payload grad | 9.23 ms | 1.35 s | **147×** | 4.5e-07 | 7.6e-04 |

![Armadillo.ply · pn · D=4 · reversed-split · β=2.5 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-reversed-split-beta-index-2-2.5-time.svg)

![Armadillo.ply · pn · D=4 · reversed-split · β=2.5 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-reversed-split-beta-index-2-2.5-speedup.svg)

![Armadillo.ply · pn · D=4 · reversed-split · β=2.5 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-reversed-split-beta-index-2-2.5-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **885×** | **414×** | **140×** | **147×** | 7.6e-03 | 168.83 ms |

## Point cloud · D = 4

### Adjoint variant: `twostage-harmonic-5`

Two-stage adjoint; harmonic far-field rows, rank 5; Cartesian overrides removed.

### β = 1.5

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 1.5
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 4.39 ms | 8.48 s | **1,930×** | 1.7e-03 | 8.2e-03 |
| Payload forward (D=4) | 19.47 ms | 21.49 s | **1,104×** | 1.4e-04 | 2.8e-02 |
| Query grad (scalar) | 6.22 ms | 12.45 s | **2,000×** | 3.2e-04 | 8.5e-03 |
| Query grad (payload) | 23.73 ms | 40.83 s | **1,721×** | 1.5e-04 | 1.2e-02 |
| Geometry grad (scalar) | 17.36 ms | 1.43 s | **82.4×** | 9.5e-05 | 3.0e-02 |
| Geometry grad (payload) | 4.90 ms | 3.24 s | **660×** | 2.3e-05 | 3.1e-03 |
| Payload grad | 28.01 ms | 1.34 s | **47.8×** | 1.6e-05 | 2.8e-02 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.89 ms |
| `PayloadField` (BVH build) | 1.07 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 18.51 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 7.01 ms |

![Armadillo.ply · pn · D=4 · twostage-harmonic-5 · β=1.5 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-harmonic-5-beta-index-0-1.5-time.svg)

![Armadillo.ply · pn · D=4 · twostage-harmonic-5 · β=1.5 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-harmonic-5-beta-index-0-1.5-speedup.svg)

![Armadillo.ply · pn · D=4 · twostage-harmonic-5 · β=1.5 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-harmonic-5-beta-index-0-1.5-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **1,930×** | **1,104×** | **82.4×** | **47.8×** | 3.0e-02 | 104.09 ms |

### β = 2.0

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 2.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.56 ms | 8.48 s | **1,291×** | 5.3e-04 | 2.6e-03 |
| Payload forward (D=4) | 33.36 ms | 21.49 s | **644×** | 7.5e-05 | 1.5e-02 |
| Query grad (scalar) | 9.79 ms | 12.45 s | **1,272×** | 1.2e-04 | 3.3e-03 |
| Query grad (payload) | 41.04 ms | 40.83 s | **995×** | 8.8e-05 | 7.5e-03 |
| Geometry grad (scalar) | 26.43 ms | 1.43 s | **54.2×** | 4.7e-05 | 1.5e-02 |
| Geometry grad (payload) | 6.65 ms | 3.24 s | **487×** | 1.1e-05 | 1.4e-03 |
| Payload grad | 44.91 ms | 1.34 s | **29.8×** | 8.1e-06 | 1.4e-02 |

![Armadillo.ply · pn · D=4 · twostage-harmonic-5 · β=2.0 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-harmonic-5-beta-index-1-2.0-time.svg)

![Armadillo.ply · pn · D=4 · twostage-harmonic-5 · β=2.0 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-harmonic-5-beta-index-1-2.0-speedup.svg)

![Armadillo.ply · pn · D=4 · twostage-harmonic-5 · β=2.0 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-harmonic-5-beta-index-1-2.0-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **1,291×** | **644×** | **54.2×** | **29.8×** | 1.5e-02 | 168.74 ms |

### β = 2.5

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 2.5
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.53 ms | 8.48 s | **889×** | 2.2e-04 | 1.1e-03 |
| Payload forward (D=4) | 51.89 ms | 21.49 s | **414×** | 3.8e-05 | 7.6e-03 |
| Query grad (scalar) | 15.09 ms | 12.45 s | **825×** | 5.2e-05 | 1.4e-03 |
| Query grad (payload) | 64.15 ms | 40.83 s | **637×** | 5.4e-05 | 4.6e-03 |
| Geometry grad (scalar) | 38.46 ms | 1.43 s | **37.2×** | 2.6e-05 | 8.2e-03 |
| Geometry grad (payload) | 9.35 ms | 3.24 s | **346×** | 5.7e-06 | 7.5e-04 |
| Payload grad | 66.83 ms | 1.34 s | **20.0×** | 4.3e-06 | 7.3e-03 |

![Armadillo.ply · pn · D=4 · twostage-harmonic-5 · β=2.5 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-harmonic-5-beta-index-2-2.5-time.svg)

![Armadillo.ply · pn · D=4 · twostage-harmonic-5 · β=2.5 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-harmonic-5-beta-index-2-2.5-speedup.svg)

![Armadillo.ply · pn · D=4 · twostage-harmonic-5 · β=2.5 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-harmonic-5-beta-index-2-2.5-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **889×** | **414×** | **37.2×** | **20.0×** | 8.2e-03 | 255.30 ms |

## Point cloud · D = 4

### Adjoint variant: `twostage-cartesian-3`

Two-stage adjoint; Cartesian order-3 rows; harmonic-rank overrides removed.

### β = 1.5

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 1.5
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 4.34 ms | 8.47 s | **1,950×** | 1.7e-03 | 8.2e-03 |
| Payload forward (D=4) | 19.47 ms | 21.47 s | **1,102×** | 1.4e-04 | 2.8e-02 |
| Query grad (scalar) | 6.18 ms | 12.44 s | **2,012×** | 3.2e-04 | 8.5e-03 |
| Query grad (payload) | 23.55 ms | 40.95 s | **1,739×** | 1.5e-04 | 1.2e-02 |
| Geometry grad (scalar) | 16.79 ms | 1.43 s | **85.3×** | 9.5e-05 | 3.0e-02 |
| Geometry grad (payload) | 4.49 ms | 3.20 s | **713×** | 2.3e-05 | 3.1e-03 |
| Payload grad | 27.65 ms | 1.32 s | **47.8×** | 1.6e-05 | 2.8e-02 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.89 ms |
| `PayloadField` (BVH build) | 0.99 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 18.44 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 7.02 ms |

![Armadillo.ply · pn · D=4 · twostage-cartesian-3 · β=1.5 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-cartesian-3-beta-index-0-1.5-time.svg)

![Armadillo.ply · pn · D=4 · twostage-cartesian-3 · β=1.5 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-cartesian-3-beta-index-0-1.5-speedup.svg)

![Armadillo.ply · pn · D=4 · twostage-cartesian-3 · β=1.5 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-cartesian-3-beta-index-0-1.5-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **1,950×** | **1,102×** | **85.3×** | **47.8×** | 3.0e-02 | 102.48 ms |

### β = 2.0

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 2.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.68 ms | 8.47 s | **1,268×** | 5.3e-04 | 2.6e-03 |
| Payload forward (D=4) | 33.40 ms | 21.47 s | **643×** | 7.5e-05 | 1.5e-02 |
| Query grad (scalar) | 9.92 ms | 12.44 s | **1,254×** | 1.2e-04 | 3.3e-03 |
| Query grad (payload) | 41.17 ms | 40.95 s | **995×** | 8.8e-05 | 7.5e-03 |
| Geometry grad (scalar) | 26.66 ms | 1.43 s | **53.7×** | 4.7e-05 | 1.5e-02 |
| Geometry grad (payload) | 6.81 ms | 3.20 s | **470×** | 1.1e-05 | 1.4e-03 |
| Payload grad | 45.11 ms | 1.32 s | **29.3×** | 8.1e-06 | 1.4e-02 |

![Armadillo.ply · pn · D=4 · twostage-cartesian-3 · β=2.0 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-cartesian-3-beta-index-1-2.0-time.svg)

![Armadillo.ply · pn · D=4 · twostage-cartesian-3 · β=2.0 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-cartesian-3-beta-index-1-2.0-speedup.svg)

![Armadillo.ply · pn · D=4 · twostage-cartesian-3 · β=2.0 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-cartesian-3-beta-index-1-2.0-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **1,268×** | **643×** | **53.7×** | **29.3×** | 1.5e-02 | 169.75 ms |

### β = 2.5

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = 2.5
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.59 ms | 8.47 s | **883×** | 2.2e-04 | 1.1e-03 |
| Payload forward (D=4) | 51.98 ms | 21.47 s | **413×** | 3.8e-05 | 7.6e-03 |
| Query grad (scalar) | 15.19 ms | 12.44 s | **819×** | 5.2e-05 | 1.4e-03 |
| Query grad (payload) | 64.07 ms | 40.95 s | **639×** | 5.4e-05 | 4.6e-03 |
| Geometry grad (scalar) | 39.74 ms | 1.43 s | **36.1×** | 2.6e-05 | 8.2e-03 |
| Geometry grad (payload) | 9.39 ms | 3.20 s | **341×** | 5.7e-06 | 7.5e-04 |
| Payload grad | 66.78 ms | 1.32 s | **19.8×** | 4.3e-06 | 7.3e-03 |

![Armadillo.ply · pn · D=4 · twostage-cartesian-3 · β=2.5 — Fast vs brute time](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-cartesian-3-beta-index-2-2.5-time.svg)

![Armadillo.ply · pn · D=4 · twostage-cartesian-3 · β=2.5 — Speedup vs brute force](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-cartesian-3-beta-index-2-2.5-speedup.svg)

![Armadillo.ply · pn · D=4 · twostage-cartesian-3 · β=2.5 — Relative accuracy](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-twostage-cartesian-3-beta-index-2-2.5-accuracy.svg)



### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **883×** | **413×** | **36.1×** | **19.8×** | 8.2e-03 | 256.75 ms |

# Cross-variant comparisons at equal accuracy

## Armadillo.ply · Triangle mesh · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 1.5 | 7.6e-03 | 2.3e-03 | 6.54 ms | **6,738×** |
| `twostage-cartesian-3` | yes | 1.5 | 7.6e-03 | 2.3e-03 | 6.57 ms | **6,735×** |
| `twostage-harmonic-5` | yes | 1.5 | 7.6e-03 | 2.3e-03 | 6.51 ms | **6,787×** |

![Armadillo.ply Winding number forward speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-cross-variant-wn-speed-accuracy.svg)

#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 2.0 | 9.7e-03 | 9.7e-03 | 31.81 ms | **1,717×** |
| `twostage-cartesian-3` | yes | 2.0 | 9.7e-03 | 9.7e-03 | 32.10 ms | **1,701×** |
| `twostage-harmonic-5` | yes | 2.0 | 9.7e-03 | 9.7e-03 | 32.03 ms | **1,706×** |

![Armadillo.ply Payload forward (D=4) speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-cross-variant-pf-speed-accuracy.svg)

#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 1.5 | 6.5e-03 | 2.2e-03 | 9.33 ms | **5,732×** |
| `twostage-cartesian-3` | yes | 1.5 | 6.5e-03 | 2.2e-03 | 9.45 ms | **5,674×** |
| `twostage-harmonic-5` | yes | 1.5 | 6.5e-03 | 2.2e-03 | 9.36 ms | **5,732×** |

![Armadillo.ply Query grad (scalar) speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-cross-variant-qg-speed-accuracy.svg)

#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 1.5 | 6.2e-03 | 3.5e-03 | 26.19 ms | **3,056×** |
| `twostage-cartesian-3` | yes | 1.5 | 6.2e-03 | 3.5e-03 | 26.38 ms | **3,043×** |
| `twostage-harmonic-5` | yes | 1.5 | 6.2e-03 | 3.5e-03 | 26.10 ms | **3,077×** |

![Armadillo.ply Query grad (payload) speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-cross-variant-qgp-speed-accuracy.svg)

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 1.5 | 3.7e-04 | 1.6e-04 | 39.00 ms | **177×** |
| `twostage-cartesian-3` | yes | 1.5 | 3.7e-04 | 1.6e-04 | 39.74 ms | **176×** |
| `twostage-harmonic-5` | yes | 1.5 | 3.7e-04 | 1.6e-04 | 39.44 ms | **176×** |

![Armadillo.ply Geometry grad (scalar) speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-cross-variant-gg-speed-accuracy.svg)

#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 1.5 | 2.6e-03 | 1.2e-03 | 36.93 ms | **237×** |
| `twostage-cartesian-3` | yes | 1.5 | 2.6e-03 | 1.2e-03 | 36.98 ms | **238×** |
| `twostage-harmonic-5` | yes | 1.5 | 2.6e-03 | 1.2e-03 | 37.65 ms | **233×** |

![Armadillo.ply Geometry grad (payload) speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-cross-variant-pgg-speed-accuracy.svg)

#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 1.5 | 2.6e-03 | 1.3e-03 | 16.09 ms | **259×** |
| `twostage-cartesian-3` | yes | 1.5 | 2.6e-03 | 1.3e-03 | 16.00 ms | **262×** |
| `twostage-harmonic-5` | yes | 1.5 | 2.6e-03 | 1.3e-03 | 15.82 ms | **266×** |

![Armadillo.ply Payload grad speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-mesh-d4-cross-variant-pg-speed-accuracy.svg)


## Armadillo.ply · Triangle soup · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 1.5 | 7.6e-03 | 2.3e-03 | 6.47 ms | **6,815×** |
| `twostage-cartesian-3` | yes | 1.5 | 7.6e-03 | 2.3e-03 | 6.55 ms | **6,754×** |
| `twostage-harmonic-5` | yes | 1.5 | 7.6e-03 | 2.3e-03 | 6.57 ms | **6,709×** |

![Armadillo.ply Winding number forward speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-cross-variant-wn-speed-accuracy.svg)

#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 2.0 | 9.7e-03 | 9.7e-03 | 31.71 ms | **1,720×** |
| `twostage-cartesian-3` | yes | 2.0 | 9.7e-03 | 9.7e-03 | 31.91 ms | **1,708×** |
| `twostage-harmonic-5` | yes | 2.0 | 9.7e-03 | 9.7e-03 | 32.02 ms | **1,707×** |

![Armadillo.ply Payload forward (D=4) speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-cross-variant-pf-speed-accuracy.svg)

#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 1.5 | 6.5e-03 | 2.2e-03 | 9.39 ms | **5,702×** |
| `twostage-cartesian-3` | yes | 1.5 | 6.5e-03 | 2.2e-03 | 9.34 ms | **5,727×** |
| `twostage-harmonic-5` | yes | 1.5 | 6.5e-03 | 2.2e-03 | 9.56 ms | **5,596×** |

![Armadillo.ply Query grad (scalar) speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-cross-variant-qg-speed-accuracy.svg)

#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 1.5 | 6.2e-03 | 3.5e-03 | 26.13 ms | **3,061×** |
| `twostage-cartesian-3` | yes | 1.5 | 6.2e-03 | 3.5e-03 | 26.14 ms | **3,060×** |
| `twostage-harmonic-5` | yes | 1.5 | 6.2e-03 | 3.5e-03 | 26.16 ms | **3,060×** |

![Armadillo.ply Query grad (payload) speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-cross-variant-qgp-speed-accuracy.svg)

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 1.5 | 1.9e-03 | 8.7e-04 | 39.25 ms | **169×** |
| `twostage-cartesian-3` | yes | 1.5 | 1.9e-03 | 8.7e-04 | 39.62 ms | **165×** |
| `twostage-harmonic-5` | yes | 1.5 | 1.9e-03 | 8.7e-04 | 39.16 ms | **167×** |

![Armadillo.ply Geometry grad (scalar) speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-cross-variant-gg-speed-accuracy.svg)

#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 1.5 | 2.6e-03 | 1.2e-03 | 36.51 ms | **232×** |
| `twostage-cartesian-3` | yes | 1.5 | 2.6e-03 | 1.2e-03 | 36.34 ms | **230×** |
| `twostage-harmonic-5` | yes | 1.5 | 2.6e-03 | 1.2e-03 | 36.31 ms | **230×** |

![Armadillo.ply Geometry grad (payload) speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-cross-variant-pgg-speed-accuracy.svg)

#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 1.5 | 2.6e-03 | 1.3e-03 | 15.43 ms | **246×** |
| `twostage-cartesian-3` | yes | 1.5 | 2.6e-03 | 1.3e-03 | 15.31 ms | **248×** |
| `twostage-harmonic-5` | yes | 1.5 | 2.6e-03 | 1.3e-03 | 15.34 ms | **248×** |

![Armadillo.ply Payload grad speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-soup-d4-cross-variant-pg-speed-accuracy.svg)


## Armadillo.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 1.5 | 8.2e-03 | 1.1e-03 | 4.54 ms | **1,872×** |
| `twostage-cartesian-3` | yes | 1.5 | 8.2e-03 | 1.1e-03 | 4.34 ms | **1,950×** |
| `twostage-harmonic-5` | yes | 1.5 | 8.2e-03 | 1.1e-03 | 4.39 ms | **1,930×** |

![Armadillo.ply Winding number forward speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-cross-variant-wn-speed-accuracy.svg)

#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 2.5 | 7.6e-03 | 7.6e-03 | 51.87 ms | **414×** |
| `twostage-cartesian-3` | yes | 2.5 | 7.6e-03 | 7.6e-03 | 51.98 ms | **413×** |
| `twostage-harmonic-5` | yes | 2.5 | 7.6e-03 | 7.6e-03 | 51.89 ms | **414×** |

![Armadillo.ply Payload forward (D=4) speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-cross-variant-pf-speed-accuracy.svg)

#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 1.5 | 8.5e-03 | 1.4e-03 | 6.25 ms | **1,990×** |
| `twostage-cartesian-3` | yes | 1.5 | 8.5e-03 | 1.4e-03 | 6.18 ms | **2,012×** |
| `twostage-harmonic-5` | yes | 1.5 | 8.5e-03 | 1.4e-03 | 6.22 ms | **2,000×** |

![Armadillo.ply Query grad (scalar) speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-cross-variant-qg-speed-accuracy.svg)

#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 2.0 | 7.5e-03 | 4.6e-03 | 41.01 ms | **996×** |
| `twostage-cartesian-3` | yes | 2.0 | 7.5e-03 | 4.6e-03 | 41.17 ms | **995×** |
| `twostage-harmonic-5` | yes | 2.0 | 7.5e-03 | 4.6e-03 | 41.04 ms | **995×** |

![Armadillo.ply Query grad (payload) speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-cross-variant-qgp-speed-accuracy.svg)

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 1.5 | 2.3e-03 | 5.3e-04 | 5.03 ms | **290×** |
| `twostage-cartesian-3` | yes | 2.5 | 8.2e-03 | 8.2e-03 | 39.74 ms | **36.1×** |
| `twostage-harmonic-5` | yes | 2.5 | 8.2e-03 | 8.2e-03 | 38.46 ms | **37.2×** |

![Armadillo.ply Geometry grad (scalar) speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-cross-variant-gg-speed-accuracy.svg)

#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 1.5 | 3.1e-03 | 7.5e-04 | 4.55 ms | **711×** |
| `twostage-cartesian-3` | yes | 1.5 | 3.1e-03 | 7.5e-04 | 4.49 ms | **713×** |
| `twostage-harmonic-5` | yes | 1.5 | 3.1e-03 | 7.5e-04 | 4.90 ms | **660×** |

![Armadillo.ply Geometry grad (payload) speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-cross-variant-pgg-speed-accuracy.svg)

#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | 1.5 | 3.0e-03 | 7.6e-04 | 4.49 ms | **301×** |
| `twostage-cartesian-3` | yes | 2.5 | 7.3e-03 | 7.3e-03 | 66.78 ms | **19.8×** |
| `twostage-harmonic-5` | yes | 2.5 | 7.3e-03 | 7.3e-03 | 66.83 ms | **20.0×** |

![Armadillo.ply Payload grad speed-accuracy](results/adjoint-comparison-v1/assets/Armadillo-pn-d4-cross-variant-pg-speed-accuracy.svg)



---

**Notes**

- *Brute* timings are measured on the small grid and extrapolated linearly in query count; brute force is exactly `O(N·M)`, so the extrapolation is exact up to constant overhead. Brute-force references are independent of the adjoint variant; shared references may be re-measured unless cached externally.
- *Fast* timings are the median end-to-end GPU time of one call, excluding the one-time setup listed under *One-time setup*.
- *RMS err* = `||fast − brute||₂ / √M`. *Rel. RMS* = `RMS err / RMS(brute)`, i.e. fraction of the reference magnitude.
- `β` is the Barnes–Hut opening criterion: lower β → more approximation (faster, less accurate), higher β → closer to brute force. `β = -1` selects the per-geometry default.
- Charts are supplemental SVG renderings of the numeric tables. Missing / failed values remain in tables but are omitted from log-scaled charts; equal-accuracy speed is not inferred at equal β.
- Variant comparisons are fair only at equal accuracy, mesh / kind / D / operation / seed / scene, with all unrelated `WINDER_*` settings cleared. `reversed-split` uses automatic query splitting; two-stage variants remove `WINDER_SPLIT`. `WINDER_TWOSTAGE_CACHE` is disabled.
