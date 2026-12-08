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
assets/*.svg        joint per-D + kind charts + focused dL/dp, when --charts is used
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

### Committed checkpointed runs

1. **[Complete single-mesh run: `results/adjoint-comparison-v1/README.md`](results/adjoint-comparison-v1/README.md)**
   · [raw JSON](results/adjoint-comparison-v1/results.json)
   · [checkpoint](results/adjoint-comparison-v1/checkpoint.jsonl)
   · [SVG assets](results/adjoint-comparison-v1/assets/)
   Scope: `Armadillo.ply`; `mesh`, `soup`, `pn`; D=4; all seven operations;
   three variants; per-variant β sweep `1.5 / 2.0 / 2.5 / 3.0 / 4.0 / 5.0`;
   target `Rel. RMS ≤ 0.01`; seed 42; FP32; 2.1M fast queries. Exact recorded
   stopping β is in each table; recorded β stops once target is reached.
2. **[Complete checkpointed all-mesh rendering: `results/adjoint-comparison-v2/README.md`](results/adjoint-comparison-v2/README.md)**
   · [raw JSON](results/adjoint-comparison-v2/results.json)
   · [checkpoint](results/adjoint-comparison-v2/checkpoint.jsonl)
   · [SVG assets](results/adjoint-comparison-v2/assets/)
   Scope: D=4; `mesh`, `soup`, `pn`; all operations; three variants; default
   β=-1; seed 42; `warmup=1`, `iters=3`; FP32; 128³ fast + 16³ brute grids.
   **All readable meshes complete.** Discovered **38** mesh files; **16** meshes
   have results; **22** files rejected (unreadable / no triangles); no meshes
   remain unfinished; **144** completed per-β records. Skipped files are listed
   in checkpoint `config.meshes` vs result paths + run logs + `results.json`.
   Rejected scene files are `bun000.ply`, `bun045.ply`, `bun090.ply`, `bun180.ply`, `bun270.ply`, `bun315.ply`, `chin.ply`, `drill_1.6mm_0_cyb.ply`, `drill_1.6mm_120_cyb.ply`, `drill_1.6mm_150_cyb.ply`, `drill_1.6mm_180_cyb.ply`, `drill_1.6mm_210_cyb.ply`, `drill_1.6mm_240_cyb.ply`, `drill_1.6mm_270_cyb.ply`, `drill_1.6mm_300_cyb.ply`, `drill_1.6mm_30_cyb.ply`, `drill_1.6mm_330_cyb.ply`, `drill_1.6mm_60_cyb.ply`, `drill_1.6mm_90_cyb.ply`, `ear_back.ply`, `top2.ply`, `top3.ply`.
   Rejection reasons (no triangles / unreadable PLY) are in
   `results.json:rejected_details`. Requested + actual scope match except
   rejected scene files. **The output rendered below corresponds to this
   `adjoint-comparison-v2` checkpointed run.**
   Rejected mesh scene files are not included in rendered statistics; no
   per-mesh failed tables are invented for files that could not be loaded.
   No per-mesh plots; joint outputs per D + kind; numeric per-mesh tables.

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
renderable points. Related CLI:
`--report-mode full|focused-dlp` (`focused-dlp` emits only the two focused
chart families per D, with tables below; `full` emits joint aggregate charts).

**Output structure:** all SVGs are shown in **Summary charts** at the top;
per-mesh + per-kind + per-D + per-variant + per-β numeric tables follow.
There are **no per-mesh or per-table plots**. The same `render_markdown`
restructure applies to new runs + `--from-json` re-rendering.

#### Full mode (`--report-mode full`, default)

Joint plots are **per payload dimension D + geometry type + operation +
variant**, with information from **all meshes**, not per mesh. One chart triplet
per `(D, kind)`, for `mesh`, `soup`, `pn`, + payload D:

1. **Fast time per call**, vertical grouped bars per operation + method.
2. **Speedup vs brute force**, at matching recorded conditions, not equal accuracy.
3. **Relative accuracy**, `Rel. RMS`.

Bars show the **median across meshes**. Select one recorded β per mesh +
variant + operation: first recorded β without target; with `target_rel_rms`,
use `_select_at_accuracy` = **equal accuracy** (`Rel. RMS ≤ target`) + fastest
recorded run meeting target, or **closest accuracy** if no recorded β reaches
it. Meshes without finite data for a statistic are omitted from rendering but
retained in tables + failure markers; they are not counted as zero. Log-scaled
rendering omits non-positive / failed points only; numeric values are unchanged.
Summary `Fast` + `Speedup` tables are retained per kind + D + variant + β
across meshes; per-mesh `Rel. RMS`, `RMS`, `Fast`, `Brute`, `Speedup`, setup,
and β tables remain. Failed / missing / zero / non-finite entries are not
silently converted into accuracy or speed.

#### Focused `dL/dp` mode (`--report-mode focused-dlp`)

Intended command adds `--geometry pn --ops gg --beta-sweep ... --target-rel-rms
0.01`. It emits **only** chart families + tables, not per-mesh plots. `gg`
means `WindingFieldAdjoint.point_normal_gradients`. **`dL/dp`** is output
`[i, 1]`; **`dL/dn`** is output `[i, 0]`. `dL/dp` cannot be timed separately
from `dL/dn` with current call-level instrumentation; `Fast` is per-call
`point_normal_gradients` runtime, not output-specific `dL/dp`-only time.

1. **One single plot per D:** Mesh-many **vertical sections** (one per mesh),
   **vertical bars per method / variant**, **only equal-error runtime** at
   `Rel. RMS ≤ target`. Time per call in **milliseconds**. Select per mesh +
   variant fastest recorded β meeting accuracy; methods / meshes not reached at
   any recorded β are absent from bars, not shown as zero; numeric tables show
   closest accuracy + `Reached=no`. "Single" is per D here because checkpointed
   runs may include several payload sizes; no per-mesh plots.
2. **β sweep per method:** one chart per variant + D; **Rel. RMS (relative
   error) on y**, **time per call on x** in ms; all meshes + recorded β;
   scatter points are grouped by mesh. No separate per-mesh version. β sweep
   includes operations recorded by `ops`; `dL/dp` chart uses `gg`. `Rel. RMS`
   vs per-call time tradeoff at equal accuracy means choose a β meeting target
   with lowest Fast per mesh + variant, not merely fastest at equal β.

#### Cross-variant numeric output + retained legacy analysis

When multiple variants are run, per-mesh **Equal accuracy** numeric tables per
operation + variant are appended. `Reached`, reported β, accuracy at reported
point, best/closest accuracy, Fast / speedup at equal accuracy. `Fast at equal
accuracy` + `Speedup at equal accuracy` appear only when target was reached.
`Rel. RMS` at reported point + `Best / closest Rel. RMS` distinguish equal
accuracy from closest accuracy. Speed at equal accuracy is **not** speed at
equal β; if target was not reached, accuracy shown is closest, not equal
accuracy. `render_operation_charts` + `render_focused_dlp_charts` helpers
remain available for embedding chart rendering, but `render_markdown` itself
never inserts per-mesh images.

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
- **Scope:** D=4; `mesh`, `soup`, `pn`; all operations; three variants; default β=-1; seed 42; `warmup=1`, `iters=3`; FP32; 128³ fast + 16³ brute grids; 38 discovered meshes; 16 meshes with results; 22 rejected files; 144 completed per-β records. All readable meshes complete; rejected unreadable / no-triangle scene files omitted.

## Summary charts

All charts are shown first; per-mesh + per-β numeric tables follow. **Joint plots are per payload dimension D + geometry kind, not per mesh.** Bars / aggregate values show the **median across meshes**, selecting one recorded β per mesh + variant + operation. When `target_rel_rms` is set, selection uses equal accuracy (`Rel. RMS ≤ target`) or closest accuracy; equal-accuracy bars require target actually reached. Meshes lacking finite data for a rendered statistic are omitted from that rendering, not counted as zero; tables retain missing / failed data. Select `--report-mode focused-dlp` for focused `dL/dp`-capable `point_normal_gradients`, equal-error + β-sweep charts.

### D = 4 · Triangle mesh

![D=4 · Triangle mesh — Fast time per call](results/adjoint-comparison-v2/assets/joint-d4-mesh-fast.svg)

![D=4 · Triangle mesh — Speedup vs brute force](results/adjoint-comparison-v2/assets/joint-d4-mesh-speedup.svg)

![D=4 · Triangle mesh — Relative accuracy](results/adjoint-comparison-v2/assets/joint-d4-mesh-accuracy.svg)

### D = 4 · Point cloud

![D=4 · Point cloud — Fast time per call](results/adjoint-comparison-v2/assets/joint-d4-pn-fast.svg)

![D=4 · Point cloud — Speedup vs brute force](results/adjoint-comparison-v2/assets/joint-d4-pn-speedup.svg)

![D=4 · Point cloud — Relative accuracy](results/adjoint-comparison-v2/assets/joint-d4-pn-accuracy.svg)

### D = 4 · Triangle soup

![D=4 · Triangle soup — Fast time per call](results/adjoint-comparison-v2/assets/joint-d4-soup-fast.svg)

![D=4 · Triangle soup — Speedup vs brute force](results/adjoint-comparison-v2/assets/joint-d4-soup-speedup.svg)

![D=4 · Triangle soup — Relative accuracy](results/adjoint-comparison-v2/assets/joint-d4-soup-accuracy.svg)

## Tables

### Triangle mesh · D = 4

#### Adjoint variant: `reversed-split`

Reversed adjoint; query splitting unset = automatic; no two-stage variables.

##### `Armadillo.ply`

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.59 ms | 44.25 s | **4,179×** | 4.8e-04 | 2.3e-03 |
| Payload forward (D=4) | 31.56 ms | 54.61 s | **1,730×** | 5.7e-05 | 9.7e-03 |
| Query grad (scalar) | 24.76 ms | 53.61 s | **2,165×** | 3.6e-05 | 8.4e-04 |
| Query grad (payload) | 72.40 ms | 80.04 s | **1,106×** | 3.2e-05 | 1.8e-03 |
| Geometry grad (scalar) | 75.58 ms | 6.91 s | **91.4×** | 2.6e-07 | 1.0e-04 |
| Geometry grad (payload) | 69.30 ms | 8.72 s | **126×** | 5.5e-06 | 8.4e-04 |
| Payload grad | 29.60 ms | 4.18 s | **141×** | 5.9e-07 | 8.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.68 ms |
| `PayloadField` (BVH build) | 1.76 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 76.10 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 72.15 ms |


##### `bun_zipper.ply`

#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 12.09 ms | 9.06 s | **749×** | 6.5e-04 | 1.9e-03 |
| Payload forward (D=4) | 37.00 ms | 11.15 s | **301×** | 1.2e-04 | 5.6e-03 |
| Query grad (scalar) | 29.23 ms | 10.94 s | **374×** | 2.4e-02 | 5.0e-04 |
| Query grad (payload) | 85.66 ms | 16.27 s | **190×** | 2.2e-02 | 3.3e-04 |
| Geometry grad (scalar) | 27.20 ms | 2.38 s | **87.4×** | 1.1e-03 | 1.0e-04 |
| Geometry grad (payload) | 24.75 ms | 2.95 s | **119×** | 1.4e-02 | 5.9e-04 |
| Payload grad | 11.13 ms | 1.31 s | **118×** | 3.8e-06 | 7.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.96 ms |
| `PayloadField` (BVH build) | 1.08 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 30.11 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 27.59 ms |


##### `bun_zipper_res2.ply`

#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.86 ms | 2.30 s | **211×** | 6.1e-04 | 1.8e-03 |
| Payload forward (D=4) | 32.47 ms | 2.79 s | **85.9×** | 1.7e-04 | 4.3e-03 |
| Query grad (scalar) | 26.27 ms | 2.73 s | **104×** | 1.7e-02 | 5.4e-04 |
| Query grad (payload) | 74.83 ms | 3.99 s | **53.3×** | 1.6e-02 | 2.1e-04 |
| Geometry grad (scalar) | 23.16 ms | 954.23 ms | **41.2×** | 2.9e-03 | 1.6e-04 |
| Geometry grad (payload) | 22.29 ms | 1.26 s | **56.7×** | 2.7e-02 | 5.8e-04 |
| Payload grad | 8.59 ms | 902.85 ms | **105×** | 1.6e-05 | 7.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.03 ms |
| `PayloadField` (BVH build) | 0.96 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 24.46 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 23.38 ms |


##### `bun_zipper_res3.ply`

#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.36 ms | 718.62 ms | **76.8×** | 5.3e-04 | 1.5e-03 |
| Payload forward (D=4) | 27.01 ms | 830.88 ms | **30.8×** | 2.0e-04 | 3.1e-03 |
| Query grad (scalar) | 20.60 ms | 822.06 ms | **39.9×** | 9.7e-03 | 1.1e-03 |
| Query grad (payload) | 58.93 ms | 1.12 s | **19.0×** | 1.0e-02 | 1.3e-04 |
| Geometry grad (scalar) | 30.02 ms | 952.69 ms | **31.7×** | 7.9e-03 | 7.5e-04 |
| Geometry grad (payload) | 25.75 ms | 1.26 s | **48.8×** | 5.4e-02 | 6.2e-04 |
| Payload grad | 6.98 ms | 906.44 ms | **130×** | 2.8e-07 | 3.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.99 ms |
| `PayloadField` (BVH build) | 0.98 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 31.74 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 31.62 ms |


##### `bun_zipper_res4.ply`

#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.40 ms | 353.64 ms | **55.3×** | 4.4e-04 | 1.2e-03 |
| Payload forward (D=4) | 17.38 ms | 386.29 ms | **22.2×** | 2.0e-04 | 2.1e-03 |
| Query grad (scalar) | 11.96 ms | 360.62 ms | **30.2×** | 5.0e-03 | 3.8e-04 |
| Query grad (payload) | 33.95 ms | 474.95 ms | **14.0×** | 5.7e-03 | 7.5e-05 |
| Geometry grad (scalar) | 43.11 ms | 951.06 ms | **22.1×** | 2.0e-02 | 5.7e-04 |
| Geometry grad (payload) | 43.28 ms | 1.26 s | **29.1×** | 1.1e-01 | 5.6e-04 |
| Payload grad | 8.96 ms | 903.76 ms | **101×** | 5.2e-07 | 2.5e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.82 ms |
| `PayloadField` (BVH build) | 0.86 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 56.57 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 44.15 ms |


##### `dragon_vrip.ply`

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 11.77 ms | 111.33 s | **9,459×** | 6.1e-04 | 3.2e-03 |
| Payload forward (D=4) | 33.19 ms | 137.58 s | **4,145×** | 5.0e-05 | 9.5e-03 |
| Query grad (scalar) | 26.70 ms | 134.96 s | **5,055×** | 2.8e-02 | 9.7e-04 |
| Query grad (payload) | 76.25 ms | 201.68 s | **2,645×** | 2.3e-02 | 2.6e-03 |
| Geometry grad (scalar) | 181.48 ms | 16.52 s | **91.1×** | 1.2e-04 | 1.3e-04 |
| Geometry grad (payload) | 167.71 ms | 21.05 s | **126×** | 3.0e-03 | 9.8e-04 |
| Payload grad | 67.45 ms | 9.45 s | **140×** | 3.7e-07 | 1.0e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.98 ms |
| `PayloadField` (BVH build) | 2.63 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 182.98 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 168.93 ms |


##### `dragon_vrip_res2.ply`

#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.33 ms | 26.06 s | **2,523×** | 5.8e-04 | 3.1e-03 |
| Payload forward (D=4) | 29.94 ms | 32.20 s | **1,075×** | 7.9e-05 | 9.2e-03 |
| Query grad (scalar) | 25.50 ms | 31.57 s | **1,238×** | 2.4e-02 | 8.0e-04 |
| Query grad (payload) | 70.50 ms | 47.15 s | **669×** | 2.2e-02 | 1.6e-03 |
| Geometry grad (scalar) | 51.44 ms | 4.36 s | **84.8×** | 3.1e-04 | 1.1e-04 |
| Geometry grad (payload) | 47.50 ms | 5.55 s | **117×** | 6.0e-03 | 9.2e-04 |
| Payload grad | 18.97 ms | 2.61 s | **137×** | 1.2e-06 | 9.8e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.15 ms |
| `PayloadField` (BVH build) | 1.14 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 52.69 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 48.51 ms |


##### `dragon_vrip_res3.ply`

#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.89 ms | 6.32 s | **711×** | 5.7e-04 | 3.0e-03 |
| Payload forward (D=4) | 25.50 ms | 7.78 s | **305×** | 1.2e-04 | 6.2e-03 |
| Query grad (scalar) | 20.42 ms | 7.65 s | **375×** | 1.9e-02 | 4.3e-04 |
| Query grad (payload) | 60.70 ms | 11.30 s | **186×** | 1.6e-02 | 3.2e-04 |
| Geometry grad (scalar) | 18.80 ms | 1.42 s | **75.7×** | 9.9e-04 | 8.2e-05 |
| Geometry grad (payload) | 17.34 ms | 1.72 s | **99.2×** | 1.2e-02 | 6.1e-04 |
| Payload grad | 8.00 ms | 1.01 s | **126×** | 4.8e-06 | 9.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.93 ms |
| `PayloadField` (BVH build) | 1.02 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 20.52 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 19.66 ms |


##### `dragon_vrip_res4.ply`

#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.88 ms | 1.65 s | **209×** | 5.3e-04 | 2.8e-03 |
| Payload forward (D=4) | 21.89 ms | 1.98 s | **90.5×** | 1.6e-04 | 4.1e-03 |
| Query grad (scalar) | 17.41 ms | 1.95 s | **112×** | 1.3e-02 | 3.1e-03 |
| Query grad (payload) | 51.20 ms | 2.80 s | **54.6×** | 1.2e-02 | 2.1e-04 |
| Geometry grad (scalar) | 24.47 ms | 967.46 ms | **39.5×** | 2.5e-03 | 7.8e-04 |
| Geometry grad (payload) | 21.95 ms | 1.28 s | **58.2×** | 2.5e-02 | 6.1e-04 |
| Payload grad | 6.59 ms | 910.11 ms | **138×** | 2.0e-05 | 8.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.88 ms |
| `PayloadField` (BVH build) | 0.95 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 28.38 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 25.32 ms |


##### `drill_shaft_vrip.ply`

#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.69 ms | 724.30 ms | **429×** | 2.0e-04 | 6.4e-02 |
| Payload forward (D=4) | 2.57 ms | 843.33 ms | **328×** | 4.7e-05 | 1.1e-02 |
| Query grad (scalar) | 2.21 ms | 824.67 ms | **374×** | 7.6e-02 | 1.6e-02 |
| Query grad (payload) | 3.99 ms | 1.12 s | **281×** | 4.8e-02 | 2.9e-03 |
| Geometry grad (scalar) | 14.98 ms | 951.97 ms | **63.5×** | 1.0e-02 | 1.5e-03 |
| Geometry grad (payload) | 13.33 ms | 1.26 s | **94.8×** | 1.2e-01 | 1.9e-03 |
| Payload grad | 2.02 ms | 915.82 ms | **452×** | 2.5e-08 | 5.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.85 ms |
| `PayloadField` (BVH build) | 0.89 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 17.10 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 14.60 ms |


##### `drill_shaft_zip.ply`

#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.75 ms | 392.98 ms | **224×** | 1.4e-04 | 3.9e-03 |
| Payload forward (D=4) | 2.90 ms | 435.47 ms | **150×** | 7.1e-05 | 4.4e-03 |
| Query grad (scalar) | 2.53 ms | 445.19 ms | **176×** | 3.2e-02 | 2.0e-03 |
| Query grad (payload) | 5.15 ms | 512.10 ms | **99.5×** | 3.6e-02 | 2.3e-04 |
| Geometry grad (scalar) | 17.04 ms | 949.89 ms | **55.7×** | 3.6e-02 | 1.1e-03 |
| Geometry grad (payload) | 17.98 ms | 1.25 s | **69.7×** | 2.1e-01 | 7.3e-04 |
| Payload grad | 5.17 ms | 900.45 ms | **174×** | 1.2e-07 | 4.0e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.83 ms |
| `PayloadField` (BVH build) | 0.85 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 22.31 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 17.12 ms |


##### `happy_vrip.ply`

#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.57 ms | 138.81 s | **16,198×** | 5.0e-04 | 3.0e-03 |
| Payload forward (D=4) | 22.63 ms | 184.82 s | **8,166×** | 4.7e-05 | 1.0e-02 |
| Query grad (scalar) | 19.10 ms | 168.33 s | **8,813×** | 2.7e-02 | 1.2e-03 |
| Query grad (payload) | 51.55 ms | 264.05 s | **5,122×** | 1.7e-02 | 2.9e-03 |
| Geometry grad (scalar) | 218.73 ms | 20.68 s | **94.6×** | 1.0e-04 | 2.5e-04 |
| Geometry grad (payload) | 201.45 ms | 26.31 s | **131×** | 2.6e-03 | 9.5e-04 |
| Payload grad | 79.87 ms | 11.67 s | **146×** | 3.2e-07 | 1.1e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 2.65 ms |
| `PayloadField` (BVH build) | 2.53 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 220.22 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 203.14 ms |


##### `happy_vrip_res2.ply`

#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.06 ms | 37.63 s | **5,332×** | 5.0e-04 | 3.1e-03 |
| Payload forward (D=4) | 18.68 ms | 46.53 s | **2,491×** | 6.1e-05 | 1.0e-02 |
| Query grad (scalar) | 16.01 ms | 45.61 s | **2,849×** | 2.7e-02 | 1.3e-03 |
| Query grad (payload) | 44.58 ms | 68.19 s | **1,530×** | 2.2e-02 | 2.3e-03 |
| Geometry grad (scalar) | 66.98 ms | 5.83 s | **87.1×** | 2.3e-04 | 2.0e-04 |
| Geometry grad (payload) | 61.93 ms | 7.35 s | **119×** | 4.9e-03 | 9.4e-04 |
| Payload grad | 25.26 ms | 3.57 s | **141×** | 7.4e-07 | 9.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.09 ms |
| `PayloadField` (BVH build) | 2.15 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 68.79 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 63.04 ms |


##### `happy_vrip_res3.ply`

#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.30 ms | 8.83 s | **1,401×** | 4.9e-04 | 3.0e-03 |
| Payload forward (D=4) | 16.63 ms | 10.88 s | **654×** | 9.4e-05 | 7.3e-03 |
| Query grad (scalar) | 14.97 ms | 10.67 s | **713×** | 2.1e-02 | 8.5e-04 |
| Query grad (payload) | 40.38 ms | 15.78 s | **391×** | 1.8e-02 | 5.8e-04 |
| Geometry grad (scalar) | 24.80 ms | 2.09 s | **84.1×** | 6.8e-04 | 1.3e-04 |
| Geometry grad (payload) | 21.64 ms | 2.67 s | **123×** | 1.0e-02 | 7.3e-04 |
| Payload grad | 9.43 ms | 1.32 s | **140×** | 2.8e-06 | 8.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.96 ms |
| `PayloadField` (BVH build) | 1.06 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 25.48 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 24.13 ms |


##### `happy_vrip_res4.ply`

#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 5.40 ms | 2.26 s | **419×** | 4.7e-04 | 2.9e-03 |
| Payload forward (D=4) | 13.93 ms | 2.72 s | **195×** | 1.4e-04 | 4.6e-03 |
| Query grad (scalar) | 11.84 ms | 2.66 s | **225×** | 1.4e-02 | 3.6e-04 |
| Query grad (payload) | 32.70 ms | 3.86 s | **118×** | 1.3e-02 | 1.3e-04 |
| Geometry grad (scalar) | 22.31 ms | 972.53 ms | **43.6×** | 1.9e-03 | 8.8e-05 |
| Geometry grad (payload) | 17.60 ms | 1.28 s | **72.7×** | 2.1e-02 | 3.5e-04 |
| Payload grad | 6.10 ms | 923.28 ms | **151×** | 1.2e-05 | 7.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.94 ms |
| `PayloadField` (BVH build) | 1.02 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 21.08 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 20.33 ms |


##### `lucy.ply`

#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 33.30 ms | 3579.75 s | **107,509×** | 4.1e-04 | 3.6e-03 |
| Payload forward (D=4) | 73.52 ms | 5181.75 s | **70,477×** | 1.9e-05 | 1.5e-02 |
| Query grad (scalar) | 44.69 ms | 4341.59 s | **97,154×** | 2.8e-06 | 1.4e-03 |
| Query grad (payload) | 114.67 ms | 7202.90 s | **62,816×** | 5.5e-07 | 3.9e-03 |
| Geometry grad (scalar) | 5.31 s | 524.26 s | **98.7×** | 1.1e-09 | 7.6e-04 |
| Geometry grad (payload) | 4.88 s | 669.30 s | **137×** | 5.4e-08 | 9.4e-04 |
| Payload grad | 1.87 s | 298.29 s | **159×** | 3.1e-08 | 1.5e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 59.64 ms |
| `PayloadField` (BVH build) | 68.54 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.32 s |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 4.89 s |


##### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **4,179×** | **1,730×** | **91.4×** | **141×** | 9.7e-03 | 313.79 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | **749×** | **301×** | **87.4×** | **118×** | 5.6e-03 | 227.07 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | **211×** | **85.9×** | **41.2×** | **105×** | 4.3e-03 | 198.47 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | **76.8×** | **30.8×** | **31.7×** | **130×** | 3.1e-03 | 178.65 ms |
| `bun_zipper_res4.ply` | 948 | 453 | **55.3×** | **22.2×** | **22.1×** | **101×** | 2.1e-03 | 165.03 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | **9,459×** | **4,145×** | **91.1×** | **140×** | 9.5e-03 | 564.55 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | **2,523×** | **1,075×** | **84.8×** | **137×** | 9.2e-03 | 254.19 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | **711×** | **305×** | **75.7×** | **126×** | 6.2e-03 | 159.67 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | **209×** | **90.5×** | **39.5×** | **138×** | 4.1e-03 | 151.39 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | **429×** | **328×** | **63.5×** | **452×** | 6.4e-02 | 40.79 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | **224×** | **150×** | **55.7×** | **174×** | 4.4e-03 | 52.52 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | **16,198×** | **8,166×** | **94.6×** | **146×** | 1.0e-02 | 601.90 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | **5,332×** | **2,491×** | **87.1×** | **141×** | 1.0e-02 | 240.50 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | **1,401×** | **654×** | **84.1×** | **140×** | 7.3e-03 | 134.16 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | **419×** | **195×** | **43.6×** | **151×** | 4.6e-03 | 109.88 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | **107,509×** | **70,477×** | **98.7×** | **159×** | 1.5e-02 | 12.33 s |

### Triangle mesh · D = 4

#### Adjoint variant: `twostage-harmonic-5`

Two-stage adjoint; harmonic far-field rows, rank 5; Cartesian overrides removed.

##### `Armadillo.ply`

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.55 ms | 44.31 s | **4,199×** | 4.8e-04 | 2.3e-03 |
| Payload forward (D=4) | 31.78 ms | 54.67 s | **1,720×** | 5.7e-05 | 9.7e-03 |
| Query grad (scalar) | 24.21 ms | 53.60 s | **2,214×** | 3.6e-05 | 8.4e-04 |
| Query grad (payload) | 72.23 ms | 80.09 s | **1,109×** | 3.2e-05 | 1.8e-03 |
| Geometry grad (scalar) | 75.56 ms | 6.91 s | **91.5×** | 2.6e-07 | 1.0e-04 |
| Geometry grad (payload) | 70.25 ms | 8.75 s | **125×** | 5.5e-06 | 8.4e-04 |
| Payload grad | 29.50 ms | 4.19 s | **142×** | 5.9e-07 | 8.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.73 ms |
| `PayloadField` (BVH build) | 1.76 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 78.04 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 72.75 ms |


##### `bun_zipper.ply`

#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 12.10 ms | 9.06 s | **749×** | 6.5e-04 | 1.9e-03 |
| Payload forward (D=4) | 37.10 ms | 11.15 s | **300×** | 1.2e-04 | 5.6e-03 |
| Query grad (scalar) | 29.35 ms | 10.93 s | **372×** | 2.4e-02 | 5.0e-04 |
| Query grad (payload) | 85.85 ms | 16.27 s | **189×** | 2.2e-02 | 3.3e-04 |
| Geometry grad (scalar) | 27.25 ms | 2.39 s | **87.7×** | 1.1e-03 | 1.0e-04 |
| Geometry grad (payload) | 24.79 ms | 2.99 s | **121×** | 1.4e-02 | 5.9e-04 |
| Payload grad | 11.29 ms | 1.32 s | **117×** | 3.8e-06 | 7.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.94 ms |
| `PayloadField` (BVH build) | 1.01 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 28.69 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 26.88 ms |


##### `bun_zipper_res2.ply`

#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 11.00 ms | 2.30 s | **209×** | 6.1e-04 | 1.8e-03 |
| Payload forward (D=4) | 32.50 ms | 2.80 s | **86.2×** | 1.7e-04 | 4.3e-03 |
| Query grad (scalar) | 24.97 ms | 2.74 s | **110×** | 1.7e-02 | 5.4e-04 |
| Query grad (payload) | 74.93 ms | 4.03 s | **53.8×** | 1.6e-02 | 2.1e-04 |
| Geometry grad (scalar) | 22.20 ms | 976.77 ms | **44.0×** | 2.9e-03 | 1.6e-04 |
| Geometry grad (payload) | 21.16 ms | 1.32 s | **62.4×** | 2.7e-02 | 5.8e-04 |
| Payload grad | 8.59 ms | 932.04 ms | **108×** | 1.6e-05 | 7.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.91 ms |
| `PayloadField` (BVH build) | 1.04 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 24.86 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 23.10 ms |


##### `bun_zipper_res3.ply`

#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.33 ms | 722.16 ms | **77.4×** | 5.3e-04 | 1.5e-03 |
| Payload forward (D=4) | 26.98 ms | 841.57 ms | **31.2×** | 2.0e-04 | 3.1e-03 |
| Query grad (scalar) | 20.10 ms | 822.73 ms | **40.9×** | 9.7e-03 | 1.1e-03 |
| Query grad (payload) | 58.95 ms | 1.12 s | **19.1×** | 1.0e-02 | 1.3e-04 |
| Geometry grad (scalar) | 31.02 ms | 952.49 ms | **30.7×** | 7.9e-03 | 7.5e-04 |
| Geometry grad (payload) | 27.15 ms | 1.26 s | **46.3×** | 5.4e-02 | 6.2e-04 |
| Payload grad | 7.16 ms | 903.72 ms | **126×** | 2.8e-07 | 3.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.88 ms |
| `PayloadField` (BVH build) | 0.89 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 33.37 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 29.75 ms |


##### `bun_zipper_res4.ply`

#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.44 ms | 396.92 ms | **61.7×** | 4.4e-04 | 1.2e-03 |
| Payload forward (D=4) | 17.43 ms | 406.57 ms | **23.3×** | 2.0e-04 | 2.1e-03 |
| Query grad (scalar) | 12.01 ms | 405.28 ms | **33.7×** | 5.0e-03 | 3.8e-04 |
| Query grad (payload) | 34.19 ms | 499.78 ms | **14.6×** | 5.7e-03 | 7.5e-05 |
| Geometry grad (scalar) | 42.88 ms | 982.23 ms | **22.9×** | 2.0e-02 | 5.7e-04 |
| Geometry grad (payload) | 42.77 ms | 1.30 s | **30.4×** | 1.1e-01 | 5.6e-04 |
| Payload grad | 8.99 ms | 930.25 ms | **103×** | 5.2e-07 | 2.5e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.88 ms |
| `PayloadField` (BVH build) | 0.92 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 53.61 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 39.49 ms |


##### `dragon_vrip.ply`

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 11.68 ms | 111.66 s | **9,558×** | 6.1e-04 | 3.2e-03 |
| Payload forward (D=4) | 33.29 ms | 138.07 s | **4,147×** | 5.0e-05 | 9.5e-03 |
| Query grad (scalar) | 27.66 ms | 135.35 s | **4,894×** | 2.8e-02 | 9.7e-04 |
| Query grad (payload) | 76.20 ms | 202.40 s | **2,656×** | 2.3e-02 | 2.6e-03 |
| Geometry grad (scalar) | 181.54 ms | 16.52 s | **91.0×** | 1.2e-04 | 1.3e-04 |
| Geometry grad (payload) | 167.61 ms | 21.19 s | **126×** | 3.0e-03 | 9.8e-04 |
| Payload grad | 67.35 ms | 9.49 s | **141×** | 3.7e-07 | 1.0e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 2.06 ms |
| `PayloadField` (BVH build) | 2.68 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 183.62 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 169.42 ms |


##### `dragon_vrip_res2.ply`

#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.39 ms | 26.10 s | **2,511×** | 5.8e-04 | 3.1e-03 |
| Payload forward (D=4) | 30.17 ms | 32.23 s | **1,068×** | 7.9e-05 | 9.2e-03 |
| Query grad (scalar) | 24.22 ms | 31.63 s | **1,306×** | 2.4e-02 | 8.0e-04 |
| Query grad (payload) | 70.47 ms | 47.17 s | **669×** | 2.2e-02 | 1.6e-03 |
| Geometry grad (scalar) | 51.56 ms | 4.35 s | **84.3×** | 3.1e-04 | 1.1e-04 |
| Geometry grad (payload) | 46.57 ms | 5.55 s | **119×** | 6.0e-03 | 9.2e-04 |
| Payload grad | 19.06 ms | 2.61 s | **137×** | 1.2e-06 | 9.8e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.02 ms |
| `PayloadField` (BVH build) | 1.23 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 52.67 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 49.85 ms |


##### `dragon_vrip_res3.ply`

#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.97 ms | 6.32 s | **705×** | 5.7e-04 | 3.0e-03 |
| Payload forward (D=4) | 25.56 ms | 7.78 s | **305×** | 1.2e-04 | 6.2e-03 |
| Query grad (scalar) | 21.32 ms | 7.65 s | **359×** | 1.9e-02 | 4.3e-04 |
| Query grad (payload) | 60.39 ms | 11.33 s | **188×** | 1.6e-02 | 3.2e-04 |
| Geometry grad (scalar) | 19.23 ms | 1.47 s | **76.4×** | 9.9e-04 | 8.2e-05 |
| Geometry grad (payload) | 17.34 ms | 1.77 s | **102×** | 1.2e-02 | 6.1e-04 |
| Payload grad | 8.18 ms | 1.04 s | **128×** | 4.8e-06 | 9.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.96 ms |
| `PayloadField` (BVH build) | 1.04 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 20.74 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 19.49 ms |


##### `dragon_vrip_res4.ply`

#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.81 ms | 1.64 s | **210×** | 5.3e-04 | 2.8e-03 |
| Payload forward (D=4) | 21.92 ms | 1.97 s | **90.0×** | 1.6e-04 | 4.1e-03 |
| Query grad (scalar) | 18.31 ms | 1.93 s | **105×** | 1.3e-02 | 3.1e-03 |
| Query grad (payload) | 51.20 ms | 2.79 s | **54.4×** | 1.2e-02 | 2.1e-04 |
| Geometry grad (scalar) | 24.02 ms | 957.34 ms | **39.8×** | 2.5e-03 | 7.8e-04 |
| Geometry grad (payload) | 22.86 ms | 1.27 s | **55.4×** | 2.5e-02 | 6.1e-04 |
| Payload grad | 6.82 ms | 917.52 ms | **135×** | 2.0e-05 | 8.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.91 ms |
| `PayloadField` (BVH build) | 0.95 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 26.64 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 24.87 ms |


##### `drill_shaft_vrip.ply`

#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.69 ms | 727.21 ms | **431×** | 2.0e-04 | 6.4e-02 |
| Payload forward (D=4) | 2.55 ms | 846.65 ms | **332×** | 4.7e-05 | 1.1e-02 |
| Query grad (scalar) | 2.22 ms | 827.56 ms | **373×** | 7.6e-02 | 1.6e-02 |
| Query grad (payload) | 3.99 ms | 1.13 s | **283×** | 4.8e-02 | 2.9e-03 |
| Geometry grad (scalar) | 14.97 ms | 972.26 ms | **65.0×** | 1.0e-02 | 1.5e-03 |
| Geometry grad (payload) | 12.83 ms | 1.27 s | **98.6×** | 1.2e-01 | 1.9e-03 |
| Payload grad | 2.02 ms | 907.69 ms | **450×** | 2.5e-08 | 5.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.87 ms |
| `PayloadField` (BVH build) | 0.90 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 17.88 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 15.51 ms |


##### `drill_shaft_zip.ply`

#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.74 ms | 389.99 ms | **224×** | 1.4e-04 | 3.9e-03 |
| Payload forward (D=4) | 2.89 ms | 425.57 ms | **147×** | 7.1e-05 | 4.4e-03 |
| Query grad (scalar) | 2.52 ms | 411.41 ms | **163×** | 3.2e-02 | 2.0e-03 |
| Query grad (payload) | 5.12 ms | 512.35 ms | **100×** | 3.6e-02 | 2.3e-04 |
| Geometry grad (scalar) | 17.10 ms | 950.84 ms | **55.6×** | 3.6e-02 | 1.1e-03 |
| Geometry grad (payload) | 18.61 ms | 1.25 s | **67.4×** | 2.1e-01 | 7.3e-04 |
| Payload grad | 4.99 ms | 898.95 ms | **180×** | 1.2e-07 | 3.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.83 ms |
| `PayloadField` (BVH build) | 0.81 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 22.95 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 17.87 ms |


##### `happy_vrip.ply`

#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.71 ms | 139.24 s | **15,978×** | 5.0e-04 | 3.0e-03 |
| Payload forward (D=4) | 22.39 ms | 184.26 s | **8,231×** | 4.7e-05 | 1.0e-02 |
| Query grad (scalar) | 19.09 ms | 168.33 s | **8,817×** | 2.7e-02 | 1.2e-03 |
| Query grad (payload) | 51.37 ms | 263.70 s | **5,133×** | 1.7e-02 | 2.9e-03 |
| Geometry grad (scalar) | 218.00 ms | 20.63 s | **94.7×** | 1.0e-04 | 2.5e-04 |
| Geometry grad (payload) | 201.60 ms | 26.22 s | **130×** | 2.6e-03 | 9.5e-04 |
| Payload grad | 79.96 ms | 11.77 s | **147×** | 3.2e-07 | 1.1e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 2.50 ms |
| `PayloadField` (BVH build) | 2.35 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 220.34 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 204.14 ms |


##### `happy_vrip_res2.ply`

#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.08 ms | 37.63 s | **5,313×** | 5.0e-04 | 3.1e-03 |
| Payload forward (D=4) | 18.66 ms | 46.51 s | **2,493×** | 6.1e-05 | 1.0e-02 |
| Query grad (scalar) | 16.44 ms | 45.48 s | **2,766×** | 2.7e-02 | 1.3e-03 |
| Query grad (payload) | 44.49 ms | 67.91 s | **1,526×** | 2.2e-02 | 2.3e-03 |
| Geometry grad (scalar) | 67.45 ms | 5.81 s | **86.2×** | 2.3e-04 | 2.0e-04 |
| Geometry grad (payload) | 63.21 ms | 7.35 s | **116×** | 4.9e-03 | 9.4e-04 |
| Payload grad | 25.23 ms | 3.59 s | **142×** | 7.4e-07 | 9.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.10 ms |
| `PayloadField` (BVH build) | 2.10 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 68.60 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 63.04 ms |


##### `happy_vrip_res3.ply`

#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.30 ms | 8.82 s | **1,400×** | 4.9e-04 | 3.0e-03 |
| Payload forward (D=4) | 16.67 ms | 10.86 s | **652×** | 9.4e-05 | 7.3e-03 |
| Query grad (scalar) | 14.28 ms | 10.67 s | **747×** | 2.1e-02 | 8.5e-04 |
| Query grad (payload) | 40.24 ms | 15.84 s | **394×** | 1.8e-02 | 5.8e-04 |
| Geometry grad (scalar) | 25.74 ms | 2.10 s | **81.4×** | 6.8e-04 | 1.3e-04 |
| Geometry grad (payload) | 22.30 ms | 2.68 s | **120×** | 1.0e-02 | 7.3e-04 |
| Payload grad | 9.41 ms | 1.33 s | **141×** | 2.8e-06 | 8.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.01 ms |
| `PayloadField` (BVH build) | 1.07 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 26.32 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 25.12 ms |


##### `happy_vrip_res4.ply`

#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 5.43 ms | 2.24 s | **413×** | 4.7e-04 | 2.9e-03 |
| Payload forward (D=4) | 13.94 ms | 2.71 s | **194×** | 1.4e-04 | 4.6e-03 |
| Query grad (scalar) | 11.75 ms | 2.65 s | **225×** | 1.4e-02 | 3.6e-04 |
| Query grad (payload) | 32.61 ms | 3.88 s | **119×** | 1.3e-02 | 1.3e-04 |
| Geometry grad (scalar) | 20.16 ms | 991.04 ms | **49.2×** | 1.9e-03 | 8.8e-05 |
| Geometry grad (payload) | 19.87 ms | 1.29 s | **64.9×** | 2.1e-02 | 3.5e-04 |
| Payload grad | 6.14 ms | 927.94 ms | **151×** | 1.2e-05 | 7.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.98 ms |
| `PayloadField` (BVH build) | 1.02 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 22.72 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 20.94 ms |


##### `lucy.ply`

#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 32.65 ms | 3579.10 s | **109,630×** | 4.1e-04 | 3.6e-03 |
| Payload forward (D=4) | 71.78 ms | 5181.42 s | **72,183×** | 1.9e-05 | 1.5e-02 |
| Query grad (scalar) | 47.02 ms | 4341.73 s | **92,344×** | 2.8e-06 | 1.4e-03 |
| Query grad (payload) | 113.30 ms | 7205.11 s | **63,594×** | 5.5e-07 | 3.9e-03 |
| Geometry grad (scalar) | 5.31 s | 522.60 s | **98.5×** | 1.1e-09 | 7.6e-04 |
| Geometry grad (payload) | 4.88 s | 668.69 s | **137×** | 5.4e-08 | 9.4e-04 |
| Payload grad | 1.87 s | 297.62 s | **159×** | 3.1e-08 | 1.5e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 55.75 ms |
| `PayloadField` (BVH build) | 68.49 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.28 s |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 4.87 s |


##### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **4,199×** | **1,720×** | **91.5×** | **142×** | 9.7e-03 | 314.08 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | **749×** | **300×** | **87.7×** | **117×** | 5.6e-03 | 227.73 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | **209×** | **86.2×** | **44.0×** | **108×** | 4.3e-03 | 195.36 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | **77.4×** | **31.2×** | **30.7×** | **126×** | 3.1e-03 | 180.70 ms |
| `bun_zipper_res4.ply` | 948 | 453 | **61.7×** | **23.3×** | **22.9×** | **103×** | 2.1e-03 | 164.72 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | **9,558×** | **4,147×** | **91.0×** | **141×** | 9.5e-03 | 565.32 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | **2,511×** | **1,068×** | **84.3×** | **137×** | 9.2e-03 | 252.45 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | **705×** | **305×** | **76.4×** | **128×** | 6.2e-03 | 160.98 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | **210×** | **90.0×** | **39.8×** | **135×** | 4.1e-03 | 152.93 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | **431×** | **332×** | **65.0×** | **450×** | 6.4e-02 | 40.26 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | **224×** | **147×** | **55.6×** | **180×** | 4.4e-03 | 52.98 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | **15,978×** | **8,231×** | **94.7×** | **147×** | 1.0e-02 | 601.13 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | **5,313×** | **2,493×** | **86.2×** | **142×** | 1.0e-02 | 242.56 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | **1,400×** | **652×** | **81.4×** | **141×** | 7.3e-03 | 134.94 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | **413×** | **194×** | **49.2×** | **151×** | 4.6e-03 | 109.89 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | **109,630×** | **72,183×** | **98.5×** | **159×** | 1.5e-02 | 12.33 s |

### Triangle mesh · D = 4

#### Adjoint variant: `twostage-cartesian-3`

Two-stage adjoint; Cartesian order-3 rows; harmonic-rank overrides removed.

##### `Armadillo.ply`

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.55 ms | 44.21 s | **4,191×** | 4.8e-04 | 2.3e-03 |
| Payload forward (D=4) | 31.59 ms | 54.61 s | **1,729×** | 5.7e-05 | 9.7e-03 |
| Query grad (scalar) | 25.40 ms | 53.61 s | **2,111×** | 3.6e-05 | 8.4e-04 |
| Query grad (payload) | 72.55 ms | 80.07 s | **1,104×** | 3.2e-05 | 1.8e-03 |
| Geometry grad (scalar) | 75.96 ms | 6.97 s | **91.8×** | 2.6e-07 | 1.0e-04 |
| Geometry grad (payload) | 69.48 ms | 8.80 s | **127×** | 5.5e-06 | 8.4e-04 |
| Payload grad | 29.43 ms | 4.23 s | **144×** | 5.9e-07 | 8.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.65 ms |
| `PayloadField` (BVH build) | 1.70 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 77.70 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 73.15 ms |


##### `bun_zipper.ply`

#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 12.36 ms | 9.06 s | **733×** | 6.5e-04 | 1.9e-03 |
| Payload forward (D=4) | 37.23 ms | 11.16 s | **300×** | 1.2e-04 | 5.6e-03 |
| Query grad (scalar) | 29.94 ms | 10.93 s | **365×** | 2.4e-02 | 5.0e-04 |
| Query grad (payload) | 85.70 ms | 16.29 s | **190×** | 2.2e-02 | 3.3e-04 |
| Geometry grad (scalar) | 25.79 ms | 2.40 s | **92.9×** | 1.1e-03 | 1.0e-04 |
| Geometry grad (payload) | 24.82 ms | 2.97 s | **120×** | 1.4e-02 | 5.9e-04 |
| Payload grad | 11.10 ms | 1.34 s | **121×** | 3.8e-06 | 7.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.04 ms |
| `PayloadField` (BVH build) | 1.11 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 28.43 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 26.76 ms |


##### `bun_zipper_res2.ply`

#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.93 ms | 2.35 s | **215×** | 6.1e-04 | 1.8e-03 |
| Payload forward (D=4) | 32.44 ms | 2.83 s | **87.3×** | 1.7e-04 | 4.3e-03 |
| Query grad (scalar) | 26.13 ms | 2.76 s | **106×** | 1.7e-02 | 5.4e-04 |
| Query grad (payload) | 74.76 ms | 4.01 s | **53.6×** | 1.6e-02 | 2.1e-04 |
| Geometry grad (scalar) | 22.30 ms | 992.61 ms | **44.5×** | 2.9e-03 | 1.6e-04 |
| Geometry grad (payload) | 21.35 ms | 1.30 s | **61.0×** | 2.7e-02 | 5.8e-04 |
| Payload grad | 8.62 ms | 963.81 ms | **112×** | 1.6e-05 | 7.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.94 ms |
| `PayloadField` (BVH build) | 0.95 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 25.15 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 24.24 ms |


##### `bun_zipper_res3.ply`

#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.35 ms | 720.46 ms | **77.0×** | 5.3e-04 | 1.5e-03 |
| Payload forward (D=4) | 27.01 ms | 839.55 ms | **31.1×** | 2.0e-04 | 3.1e-03 |
| Query grad (scalar) | 20.86 ms | 823.78 ms | **39.5×** | 9.7e-03 | 1.1e-03 |
| Query grad (payload) | 58.97 ms | 1.12 s | **19.0×** | 1.0e-02 | 1.3e-04 |
| Geometry grad (scalar) | 29.72 ms | 966.44 ms | **32.5×** | 7.9e-03 | 7.5e-04 |
| Geometry grad (payload) | 27.85 ms | 1.26 s | **45.2×** | 5.4e-02 | 6.2e-04 |
| Payload grad | 6.84 ms | 901.16 ms | **132×** | 2.8e-07 | 3.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.92 ms |
| `PayloadField` (BVH build) | 0.91 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 33.77 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 31.24 ms |


##### `bun_zipper_res4.ply`

#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.42 ms | 350.62 ms | **54.7×** | 4.4e-04 | 1.2e-03 |
| Payload forward (D=4) | 17.40 ms | 381.22 ms | **21.9×** | 2.0e-04 | 2.1e-03 |
| Query grad (scalar) | 11.97 ms | 368.08 ms | **30.7×** | 5.0e-03 | 3.8e-04 |
| Query grad (payload) | 33.97 ms | 438.49 ms | **12.9×** | 5.7e-03 | 7.5e-05 |
| Geometry grad (scalar) | 47.71 ms | 948.37 ms | **19.9×** | 2.0e-02 | 5.7e-04 |
| Geometry grad (payload) | 42.47 ms | 1.25 s | **29.5×** | 1.1e-01 | 5.6e-04 |
| Payload grad | 8.89 ms | 895.56 ms | **101×** | 5.2e-07 | 2.5e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.82 ms |
| `PayloadField` (BVH build) | 0.84 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 56.72 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 46.70 ms |


##### `dragon_vrip.ply`

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 11.70 ms | 111.90 s | **9,567×** | 6.1e-04 | 3.2e-03 |
| Payload forward (D=4) | 33.21 ms | 137.48 s | **4,140×** | 5.0e-05 | 9.5e-03 |
| Query grad (scalar) | 27.27 ms | 134.99 s | **4,950×** | 2.8e-02 | 9.7e-04 |
| Query grad (payload) | 76.16 ms | 201.65 s | **2,648×** | 2.3e-02 | 2.6e-03 |
| Geometry grad (scalar) | 182.12 ms | 16.63 s | **91.3×** | 1.2e-04 | 1.3e-04 |
| Geometry grad (payload) | 168.31 ms | 21.12 s | **125×** | 3.0e-03 | 9.8e-04 |
| Payload grad | 67.51 ms | 9.51 s | **141×** | 3.7e-07 | 1.0e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 2.01 ms |
| `PayloadField` (BVH build) | 2.59 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 183.10 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 169.37 ms |


##### `dragon_vrip_res2.ply`

#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.33 ms | 26.06 s | **2,523×** | 5.8e-04 | 3.1e-03 |
| Payload forward (D=4) | 29.89 ms | 32.20 s | **1,077×** | 7.9e-05 | 9.2e-03 |
| Query grad (scalar) | 24.75 ms | 31.57 s | **1,275×** | 2.4e-02 | 8.0e-04 |
| Query grad (payload) | 70.53 ms | 47.18 s | **669×** | 2.2e-02 | 1.6e-03 |
| Geometry grad (scalar) | 51.20 ms | 4.35 s | **84.9×** | 3.1e-04 | 1.1e-04 |
| Geometry grad (payload) | 47.51 ms | 5.57 s | **117×** | 6.0e-03 | 9.2e-04 |
| Payload grad | 19.78 ms | 2.63 s | **133×** | 1.2e-06 | 9.8e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.98 ms |
| `PayloadField` (BVH build) | 1.16 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 53.66 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 49.33 ms |


##### `dragon_vrip_res3.ply`

#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.02 ms | 6.36 s | **705×** | 5.7e-04 | 3.0e-03 |
| Payload forward (D=4) | 25.56 ms | 7.79 s | **305×** | 1.2e-04 | 6.2e-03 |
| Query grad (scalar) | 20.54 ms | 7.66 s | **373×** | 1.9e-02 | 4.3e-04 |
| Query grad (payload) | 60.71 ms | 11.33 s | **187×** | 1.6e-02 | 3.2e-04 |
| Geometry grad (scalar) | 19.06 ms | 1.44 s | **75.3×** | 9.9e-04 | 8.2e-05 |
| Geometry grad (payload) | 17.60 ms | 1.77 s | **100×** | 1.2e-02 | 6.1e-04 |
| Payload grad | 8.24 ms | 1.01 s | **123×** | 4.8e-06 | 9.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.04 ms |
| `PayloadField` (BVH build) | 1.29 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 21.32 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 19.41 ms |


##### `dragon_vrip_res4.ply`

#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.90 ms | 1.65 s | **208×** | 5.3e-04 | 2.8e-03 |
| Payload forward (D=4) | 21.92 ms | 1.98 s | **90.5×** | 1.6e-04 | 4.1e-03 |
| Query grad (scalar) | 18.22 ms | 1.93 s | **106×** | 1.3e-02 | 3.1e-03 |
| Query grad (payload) | 51.34 ms | 2.78 s | **54.2×** | 1.2e-02 | 2.1e-04 |
| Geometry grad (scalar) | 24.66 ms | 952.70 ms | **38.6×** | 2.5e-03 | 7.8e-04 |
| Geometry grad (payload) | 22.84 ms | 1.26 s | **55.1×** | 2.5e-02 | 6.1e-04 |
| Payload grad | 6.70 ms | 916.85 ms | **137×** | 2.0e-05 | 8.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.03 ms |
| `PayloadField` (BVH build) | 0.95 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 25.96 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 25.26 ms |


##### `drill_shaft_vrip.ply`

#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.69 ms | 727.38 ms | **429×** | 2.0e-04 | 6.4e-02 |
| Payload forward (D=4) | 2.54 ms | 844.01 ms | **332×** | 4.7e-05 | 1.1e-02 |
| Query grad (scalar) | 2.25 ms | 826.03 ms | **367×** | 7.6e-02 | 1.6e-02 |
| Query grad (payload) | 3.98 ms | 1.13 s | **284×** | 4.8e-02 | 2.9e-03 |
| Geometry grad (scalar) | 15.10 ms | 961.19 ms | **63.7×** | 1.0e-02 | 1.5e-03 |
| Geometry grad (payload) | 13.89 ms | 1.27 s | **91.8×** | 1.2e-01 | 1.9e-03 |
| Payload grad | 2.05 ms | 917.33 ms | **448×** | 2.5e-08 | 5.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.96 ms |
| `PayloadField` (BVH build) | 0.98 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 17.44 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 15.71 ms |


##### `drill_shaft_zip.ply`

#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.75 ms | 392.93 ms | **225×** | 1.4e-04 | 3.9e-03 |
| Payload forward (D=4) | 2.91 ms | 430.39 ms | **148×** | 7.1e-05 | 4.4e-03 |
| Query grad (scalar) | 2.53 ms | 426.94 ms | **169×** | 3.2e-02 | 2.0e-03 |
| Query grad (payload) | 5.14 ms | 548.79 ms | **107×** | 3.6e-02 | 2.3e-04 |
| Geometry grad (scalar) | 16.65 ms | 951.33 ms | **57.1×** | 3.6e-02 | 1.1e-03 |
| Geometry grad (payload) | 16.45 ms | 1.25 s | **76.2×** | 2.1e-01 | 7.3e-04 |
| Payload grad | 5.05 ms | 900.16 ms | **178×** | 1.2e-07 | 4.0e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.88 ms |
| `PayloadField` (BVH build) | 0.81 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 22.55 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 19.27 ms |


##### `happy_vrip.ply`

#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.57 ms | 139.26 s | **16,258×** | 5.0e-04 | 3.0e-03 |
| Payload forward (D=4) | 22.31 ms | 183.80 s | **8,240×** | 4.7e-05 | 1.0e-02 |
| Query grad (scalar) | 18.96 ms | 168.85 s | **8,904×** | 2.7e-02 | 1.2e-03 |
| Query grad (payload) | 51.44 ms | 264.20 s | **5,137×** | 1.7e-02 | 2.9e-03 |
| Geometry grad (scalar) | 219.07 ms | 20.71 s | **94.6×** | 1.0e-04 | 2.5e-04 |
| Geometry grad (payload) | 201.73 ms | 26.45 s | **131×** | 2.6e-03 | 9.5e-04 |
| Payload grad | 80.02 ms | 11.88 s | **148×** | 3.2e-07 | 1.1e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 2.53 ms |
| `PayloadField` (BVH build) | 2.47 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 219.89 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 203.50 ms |


##### `happy_vrip_res2.ply`

#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.00 ms | 37.62 s | **5,371×** | 5.0e-04 | 3.1e-03 |
| Payload forward (D=4) | 18.74 ms | 46.54 s | **2,483×** | 6.1e-05 | 1.0e-02 |
| Query grad (scalar) | 16.13 ms | 45.62 s | **2,828×** | 2.7e-02 | 1.3e-03 |
| Query grad (payload) | 44.86 ms | 68.17 s | **1,520×** | 2.2e-02 | 2.3e-03 |
| Geometry grad (scalar) | 67.11 ms | 5.83 s | **86.9×** | 2.3e-04 | 2.0e-04 |
| Geometry grad (payload) | 62.03 ms | 7.34 s | **118×** | 4.9e-03 | 9.4e-04 |
| Payload grad | 25.29 ms | 3.56 s | **141×** | 7.4e-07 | 9.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.15 ms |
| `PayloadField` (BVH build) | 2.13 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 69.32 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 63.91 ms |


##### `happy_vrip_res3.ply`

#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.29 ms | 8.82 s | **1,403×** | 4.9e-04 | 3.0e-03 |
| Payload forward (D=4) | 16.67 ms | 10.87 s | **652×** | 9.4e-05 | 7.3e-03 |
| Query grad (scalar) | 14.49 ms | 10.64 s | **734×** | 2.1e-02 | 8.5e-04 |
| Query grad (payload) | 40.10 ms | 15.82 s | **394×** | 1.8e-02 | 5.8e-04 |
| Geometry grad (scalar) | 24.18 ms | 2.10 s | **86.7×** | 6.8e-04 | 1.3e-04 |
| Geometry grad (payload) | 21.79 ms | 2.68 s | **123×** | 1.0e-02 | 7.3e-04 |
| Payload grad | 9.50 ms | 1.33 s | **140×** | 2.8e-06 | 8.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.97 ms |
| `PayloadField` (BVH build) | 1.04 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 25.42 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 23.85 ms |


##### `happy_vrip_res4.ply`

#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 5.42 ms | 2.24 s | **412×** | 4.7e-04 | 2.9e-03 |
| Payload forward (D=4) | 14.00 ms | 2.70 s | **193×** | 1.4e-04 | 4.6e-03 |
| Query grad (scalar) | 11.75 ms | 2.65 s | **226×** | 1.4e-02 | 3.6e-04 |
| Query grad (payload) | 32.52 ms | 3.85 s | **118×** | 1.3e-02 | 1.3e-04 |
| Geometry grad (scalar) | 18.41 ms | 969.67 ms | **52.7×** | 1.9e-03 | 8.8e-05 |
| Geometry grad (payload) | 17.71 ms | 1.28 s | **72.2×** | 2.1e-02 | 3.5e-04 |
| Payload grad | 6.14 ms | 920.73 ms | **150×** | 1.2e-05 | 7.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.96 ms |
| `PayloadField` (BVH build) | 1.01 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 22.94 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 21.29 ms |


##### `lucy.ply`

#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 32.25 ms | 3580.04 s | **110,997×** | 4.1e-04 | 3.6e-03 |
| Payload forward (D=4) | 72.77 ms | 5181.46 s | **71,203×** | 1.9e-05 | 1.5e-02 |
| Query grad (scalar) | 45.54 ms | 4341.29 s | **95,326×** | 2.8e-06 | 1.4e-03 |
| Query grad (payload) | 113.51 ms | 7204.94 s | **63,473×** | 5.5e-07 | 3.9e-03 |
| Geometry grad (scalar) | 5.31 s | 522.88 s | **98.4×** | 1.1e-09 | 7.6e-04 |
| Geometry grad (payload) | 4.89 s | 668.86 s | **137×** | 5.4e-08 | 9.4e-04 |
| Payload grad | 1.87 s | 297.33 s | **159×** | 3.1e-08 | 1.5e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 56.91 ms |
| `PayloadField` (BVH build) | 68.17 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.32 s |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 4.90 s |


##### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **4,191×** | **1,729×** | **91.8×** | **144×** | 9.7e-03 | 314.96 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | **733×** | **300×** | **92.9×** | **121×** | 5.6e-03 | 226.93 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | **215×** | **87.3×** | **44.5×** | **112×** | 4.3e-03 | 196.54 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | **77.0×** | **31.1×** | **32.5×** | **132×** | 3.1e-03 | 180.60 ms |
| `bun_zipper_res4.ply` | 948 | 453 | **54.7×** | **21.9×** | **19.9×** | **101×** | 2.1e-03 | 168.82 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | **9,567×** | **4,140×** | **91.3×** | **141×** | 9.5e-03 | 566.27 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | **2,523×** | **1,077×** | **84.9×** | **133×** | 9.2e-03 | 253.98 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | **705×** | **305×** | **75.3×** | **123×** | 6.2e-03 | 160.73 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | **208×** | **90.5×** | **38.6×** | **137×** | 4.1e-03 | 153.58 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | **429×** | **332×** | **63.7×** | **448×** | 6.4e-02 | 41.50 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | **225×** | **148×** | **57.1×** | **178×** | 4.4e-03 | 50.48 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | **16,258×** | **8,240×** | **94.6×** | **148×** | 1.0e-02 | 602.09 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | **5,371×** | **2,483×** | **86.9×** | **141×** | 1.0e-02 | 241.17 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | **1,403×** | **652×** | **86.7×** | **140×** | 7.3e-03 | 133.02 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | **412×** | **193×** | **52.7×** | **150×** | 4.6e-03 | 105.94 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | **110,997×** | **71,203×** | **98.4×** | **159×** | 1.5e-02 | 12.34 s |

### Triangle soup · D = 4

#### Adjoint variant: `reversed-split`

Reversed adjoint; query splitting unset = automatic; no two-stage variables.

##### `Armadillo.ply`

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.59 ms | 44.11 s | **4,164×** | 4.8e-04 | 2.3e-03 |
| Payload forward (D=4) | 31.79 ms | 54.51 s | **1,715×** | 5.7e-05 | 9.7e-03 |
| Query grad (scalar) | 25.45 ms | 53.50 s | **2,102×** | 3.6e-05 | 8.4e-04 |
| Query grad (payload) | 72.51 ms | 80.01 s | **1,104×** | 3.2e-05 | 1.8e-03 |
| Geometry grad (scalar) | 75.47 ms | 6.51 s | **86.2×** | 7.0e-07 | 5.9e-04 |
| Geometry grad (payload) | 69.10 ms | 8.34 s | **121×** | 2.2e-06 | 8.3e-04 |
| Payload grad | 28.89 ms | 3.79 s | **131×** | 5.9e-07 | 8.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.88 ms |
| `PayloadField` (BVH build) | 1.89 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 77.48 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 72.46 ms |


##### `bun_zipper.ply`

#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 12.07 ms | 8.96 s | **742×** | 6.5e-04 | 1.9e-03 |
| Payload forward (D=4) | 37.27 ms | 11.07 s | **297×** | 1.2e-04 | 5.6e-03 |
| Query grad (scalar) | 29.71 ms | 10.84 s | **365×** | 2.4e-02 | 5.0e-04 |
| Query grad (payload) | 85.89 ms | 16.16 s | **188×** | 2.2e-02 | 3.3e-04 |
| Geometry grad (scalar) | 25.56 ms | 1.97 s | **77.2×** | 1.7e-03 | 3.8e-04 |
| Geometry grad (payload) | 24.11 ms | 2.57 s | **107×** | 5.6e-03 | 5.9e-04 |
| Payload grad | 10.97 ms | 1.21 s | **111×** | 3.8e-06 | 7.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.86 ms |
| `PayloadField` (BVH build) | 0.82 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 28.64 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 26.76 ms |


##### `bun_zipper_res2.ply`

#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.90 ms | 2.21 s | **202×** | 6.1e-04 | 1.8e-03 |
| Payload forward (D=4) | 32.47 ms | 2.70 s | **83.1×** | 1.7e-04 | 4.3e-03 |
| Query grad (scalar) | 25.25 ms | 2.64 s | **105×** | 1.7e-02 | 5.4e-04 |
| Query grad (payload) | 74.89 ms | 3.89 s | **52.0×** | 1.6e-02 | 2.1e-04 |
| Geometry grad (scalar) | 22.03 ms | 855.25 ms | **38.8×** | 3.5e-03 | 3.6e-04 |
| Geometry grad (payload) | 21.53 ms | 1.16 s | **53.8×** | 1.1e-02 | 5.9e-04 |
| Payload grad | 8.44 ms | 807.82 ms | **95.7×** | 1.6e-05 | 7.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.75 ms |
| `PayloadField` (BVH build) | 0.78 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 25.29 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 23.19 ms |


##### `bun_zipper_res3.ply`

#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.39 ms | 643.66 ms | **68.5×** | 5.3e-04 | 1.5e-03 |
| Payload forward (D=4) | 27.00 ms | 742.62 ms | **27.5×** | 2.0e-04 | 3.1e-03 |
| Query grad (scalar) | 20.36 ms | 718.68 ms | **35.3×** | 9.7e-03 | 1.1e-03 |
| Query grad (payload) | 59.07 ms | 1.04 s | **17.6×** | 1.0e-02 | 1.3e-04 |
| Geometry grad (scalar) | 26.12 ms | 852.46 ms | **32.6×** | 6.8e-03 | 3.2e-04 |
| Geometry grad (payload) | 30.03 ms | 1.16 s | **38.5×** | 2.2e-02 | 5.9e-04 |
| Payload grad | 6.82 ms | 808.78 ms | **119×** | 2.8e-07 | 3.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.69 ms |
| `PayloadField` (BVH build) | 0.69 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 34.08 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 30.60 ms |


##### `bun_zipper_res4.ply`

#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.41 ms | 256.60 ms | **40.1×** | 4.4e-04 | 1.2e-03 |
| Payload forward (D=4) | 17.38 ms | 278.72 ms | **16.0×** | 2.0e-04 | 2.1e-03 |
| Query grad (scalar) | 11.95 ms | 270.04 ms | **22.6×** | 5.0e-03 | 3.8e-04 |
| Query grad (payload) | 33.94 ms | 345.98 ms | **10.2×** | 5.7e-03 | 7.5e-05 |
| Geometry grad (scalar) | 44.18 ms | 850.21 ms | **19.2×** | 1.3e-02 | 2.8e-04 |
| Geometry grad (payload) | 41.72 ms | 1.16 s | **27.7×** | 4.3e-02 | 5.7e-04 |
| Payload grad | 8.95 ms | 805.37 ms | **90.0×** | 5.2e-07 | 2.5e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.63 ms |
| `PayloadField` (BVH build) | 0.69 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 53.80 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 46.43 ms |


##### `dragon_vrip.ply`

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 11.85 ms | 111.06 s | **9,376×** | 6.1e-04 | 3.2e-03 |
| Payload forward (D=4) | 33.39 ms | 137.11 s | **4,107×** | 5.0e-05 | 9.5e-03 |
| Query grad (scalar) | 27.44 ms | 134.68 s | **4,909×** | 2.8e-02 | 9.7e-04 |
| Query grad (payload) | 76.10 ms | 201.34 s | **2,646×** | 2.3e-02 | 2.6e-03 |
| Geometry grad (scalar) | 179.11 ms | 15.78 s | **88.1×** | 3.6e-04 | 5.8e-04 |
| Geometry grad (payload) | 166.43 ms | 20.28 s | **122×** | 1.2e-03 | 9.7e-04 |
| Payload grad | 66.70 ms | 9.14 s | **137×** | 3.7e-07 | 1.0e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.60 ms |
| `PayloadField` (BVH build) | 2.21 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 182.50 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 168.31 ms |


##### `dragon_vrip_res2.ply`

#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.38 ms | 26.02 s | **2,508×** | 5.8e-04 | 3.1e-03 |
| Payload forward (D=4) | 30.17 ms | 32.10 s | **1,064×** | 7.9e-05 | 9.2e-03 |
| Query grad (scalar) | 24.69 ms | 31.46 s | **1,274×** | 2.4e-02 | 8.0e-04 |
| Query grad (payload) | 70.48 ms | 47.15 s | **669×** | 2.2e-02 | 1.6e-03 |
| Geometry grad (scalar) | 50.30 ms | 4.29 s | **85.4×** | 7.1e-04 | 5.7e-04 |
| Geometry grad (payload) | 46.66 ms | 5.44 s | **117×** | 2.4e-03 | 9.2e-04 |
| Payload grad | 19.51 ms | 2.53 s | **130×** | 1.2e-06 | 9.8e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.35 ms |
| `PayloadField` (BVH build) | 1.47 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 53.96 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 49.50 ms |


##### `dragon_vrip_res3.ply`

#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.87 ms | 6.24 s | **704×** | 5.7e-04 | 3.0e-03 |
| Payload forward (D=4) | 25.51 ms | 7.68 s | **301×** | 1.2e-04 | 6.2e-03 |
| Query grad (scalar) | 20.80 ms | 7.52 s | **362×** | 1.9e-02 | 4.3e-04 |
| Query grad (payload) | 60.31 ms | 11.21 s | **186×** | 1.6e-02 | 3.2e-04 |
| Geometry grad (scalar) | 18.56 ms | 1.31 s | **70.6×** | 1.4e-03 | 3.4e-04 |
| Geometry grad (payload) | 16.48 ms | 1.62 s | **98.4×** | 4.9e-03 | 6.1e-04 |
| Payload grad | 8.05 ms | 919.84 ms | **114×** | 4.8e-06 | 9.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.75 ms |
| `PayloadField` (BVH build) | 0.83 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 20.81 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 19.70 ms |


##### `dragon_vrip_res4.ply`

#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.84 ms | 1.55 s | **198×** | 5.3e-04 | 2.8e-03 |
| Payload forward (D=4) | 22.40 ms | 1.88 s | **83.7×** | 1.6e-04 | 4.1e-03 |
| Query grad (scalar) | 18.31 ms | 1.84 s | **100×** | 1.3e-02 | 3.1e-03 |
| Query grad (payload) | 51.33 ms | 2.69 s | **52.5×** | 1.2e-02 | 2.1e-04 |
| Geometry grad (scalar) | 25.12 ms | 853.50 ms | **34.0×** | 2.9e-03 | 3.8e-04 |
| Geometry grad (payload) | 22.27 ms | 1.16 s | **52.1×** | 1.0e-02 | 5.5e-04 |
| Payload grad | 6.73 ms | 810.95 ms | **120×** | 2.0e-05 | 8.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.71 ms |
| `PayloadField` (BVH build) | 0.75 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 28.10 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 25.11 ms |


##### `drill_shaft_vrip.ply`

#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.72 ms | 634.21 ms | **369×** | 2.0e-04 | 6.4e-02 |
| Payload forward (D=4) | 2.62 ms | 752.42 ms | **287×** | 4.7e-05 | 1.1e-02 |
| Query grad (scalar) | 2.22 ms | 730.76 ms | **329×** | 7.6e-02 | 1.6e-02 |
| Query grad (payload) | 4.03 ms | 1.03 s | **257×** | 4.8e-02 | 2.9e-03 |
| Geometry grad (scalar) | 12.14 ms | 868.08 ms | **71.5×** | 1.5e-02 | 1.1e-03 |
| Geometry grad (payload) | 13.94 ms | 1.18 s | **84.4×** | 5.1e-02 | 2.0e-03 |
| Payload grad | 2.03 ms | 824.24 ms | **406×** | 2.5e-08 | 5.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.80 ms |
| `PayloadField` (BVH build) | 0.78 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 17.94 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 15.90 ms |


##### `drill_shaft_zip.ply`

#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.76 ms | 293.76 ms | **167×** | 1.4e-04 | 3.9e-03 |
| Payload forward (D=4) | 2.89 ms | 334.90 ms | **116×** | 7.1e-05 | 4.4e-03 |
| Query grad (scalar) | 2.55 ms | 326.19 ms | **128×** | 3.2e-02 | 2.0e-03 |
| Query grad (payload) | 5.18 ms | 425.73 ms | **82.2×** | 3.6e-02 | 2.3e-04 |
| Geometry grad (scalar) | 16.65 ms | 853.55 ms | **51.3×** | 2.9e-02 | 3.5e-04 |
| Geometry grad (payload) | 15.40 ms | 1.16 s | **75.2×** | 1.0e-01 | 6.8e-04 |
| Payload grad | 5.07 ms | 806.20 ms | **159×** | 1.2e-07 | 4.0e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.63 ms |
| `PayloadField` (BVH build) | 0.65 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 21.51 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 18.65 ms |


##### `happy_vrip.ply`

#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.62 ms | 138.84 s | **16,111×** | 5.0e-04 | 3.0e-03 |
| Payload forward (D=4) | 22.59 ms | 171.77 s | **7,602×** | 4.7e-05 | 1.0e-02 |
| Query grad (scalar) | 19.03 ms | 168.02 s | **8,829×** | 2.7e-02 | 1.2e-03 |
| Query grad (payload) | 51.71 ms | 251.11 s | **4,856×** | 1.7e-02 | 2.9e-03 |
| Geometry grad (scalar) | 216.90 ms | 19.93 s | **91.9×** | 3.2e-04 | 5.0e-04 |
| Geometry grad (payload) | 199.54 ms | 25.40 s | **127×** | 1.1e-03 | 9.5e-04 |
| Payload grad | 79.29 ms | 11.43 s | **144×** | 3.2e-07 | 1.1e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.99 ms |
| `PayloadField` (BVH build) | 2.07 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 218.25 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 201.90 ms |


##### `happy_vrip_res2.ply`

#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.14 ms | 37.53 s | **5,255×** | 5.0e-04 | 3.1e-03 |
| Payload forward (D=4) | 18.82 ms | 46.42 s | **2,467×** | 6.1e-05 | 1.0e-02 |
| Query grad (scalar) | 16.21 ms | 45.36 s | **2,799×** | 2.7e-02 | 1.3e-03 |
| Query grad (payload) | 44.64 ms | 67.78 s | **1,518×** | 2.2e-02 | 2.3e-03 |
| Geometry grad (scalar) | 66.50 ms | 5.40 s | **81.2×** | 5.8e-04 | 5.0e-04 |
| Geometry grad (payload) | 61.00 ms | 6.93 s | **114×** | 2.0e-03 | 9.3e-04 |
| Payload grad | 25.18 ms | 3.19 s | **127×** | 7.4e-07 | 9.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.87 ms |
| `PayloadField` (BVH build) | 0.98 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 68.60 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 63.02 ms |


##### `happy_vrip_res3.ply`

#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.33 ms | 8.73 s | **1,380×** | 4.9e-04 | 3.0e-03 |
| Payload forward (D=4) | 16.68 ms | 10.75 s | **645×** | 9.4e-05 | 7.3e-03 |
| Query grad (scalar) | 14.89 ms | 10.54 s | **708×** | 2.1e-02 | 8.5e-04 |
| Query grad (payload) | 40.62 ms | 15.72 s | **387×** | 1.8e-02 | 5.8e-04 |
| Geometry grad (scalar) | 24.56 ms | 1.99 s | **80.9×** | 1.2e-03 | 4.3e-04 |
| Geometry grad (payload) | 22.08 ms | 2.56 s | **116×** | 4.0e-03 | 7.1e-04 |
| Payload grad | 9.29 ms | 1.23 s | **132×** | 2.8e-06 | 8.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.79 ms |
| `PayloadField` (BVH build) | 0.83 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 25.48 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 24.78 ms |


##### `happy_vrip_res4.ply`

#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 5.40 ms | 2.12 s | **393×** | 4.7e-04 | 2.9e-03 |
| Payload forward (D=4) | 14.02 ms | 2.59 s | **185×** | 1.4e-04 | 4.6e-03 |
| Query grad (scalar) | 11.76 ms | 2.55 s | **217×** | 1.4e-02 | 3.6e-04 |
| Query grad (payload) | 32.63 ms | 3.74 s | **115×** | 1.3e-02 | 1.3e-04 |
| Geometry grad (scalar) | 20.36 ms | 866.02 ms | **42.5×** | 2.4e-03 | 3.5e-04 |
| Geometry grad (payload) | 16.28 ms | 1.17 s | **71.9×** | 8.1e-03 | 3.7e-04 |
| Payload grad | 6.19 ms | 822.64 ms | **133×** | 1.2e-05 | 7.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.74 ms |
| `PayloadField` (BVH build) | 0.81 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 23.58 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 20.63 ms |


##### `lucy.ply`

#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 32.07 ms | 3566.50 s | **111,223×** | 4.1e-04 | 3.6e-03 |
| Payload forward (D=4) | 75.16 ms | 5168.87 s | **68,769×** | 1.9e-05 | 1.5e-02 |
| Query grad (scalar) | 43.04 ms | 4328.42 s | **100,561×** | 2.8e-06 | 1.4e-03 |
| Query grad (payload) | 113.24 ms | 7192.63 s | **63,516×** | 5.5e-07 | 3.9e-03 |
| Geometry grad (scalar) | 5.26 s | 498.24 s | **94.7×** | 6.1e-09 | 6.5e-04 |
| Geometry grad (payload) | 4.84 s | 644.18 s | **133×** | 2.2e-08 | 9.4e-04 |
| Payload grad | 1.84 s | 286.54 s | **155×** | 3.1e-08 | 1.5e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 31.88 ms |
| `PayloadField` (BVH build) | 45.28 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.28 s |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 4.84 s |


##### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **4,164×** | **1,715×** | **86.2×** | **131×** | 9.7e-03 | 313.79 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | **742×** | **297×** | **77.2×** | **111×** | 5.6e-03 | 225.58 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | **202×** | **83.1×** | **38.8×** | **95.7×** | 4.3e-03 | 195.52 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | **68.5×** | **27.5×** | **32.6×** | **119×** | 3.1e-03 | 178.79 ms |
| `bun_zipper_res4.ply` | 948 | 453 | **40.1×** | **16.0×** | **19.2×** | **90.0×** | 2.1e-03 | 164.53 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | **9,376×** | **4,107×** | **88.1×** | **137×** | 9.5e-03 | 561.01 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | **2,508×** | **1,064×** | **85.4×** | **130×** | 9.2e-03 | 252.18 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | **704×** | **301×** | **70.6×** | **114×** | 6.2e-03 | 158.57 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | **198×** | **83.7×** | **34.0×** | **120×** | 4.1e-03 | 154.00 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | **369×** | **287×** | **71.5×** | **406×** | 6.4e-02 | 38.70 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | **167×** | **116×** | **51.3×** | **159×** | 4.4e-03 | 49.49 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | **16,111×** | **7,602×** | **91.9×** | **144×** | 1.0e-02 | 597.69 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | **5,255×** | **2,467×** | **81.2×** | **127×** | 1.0e-02 | 239.48 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | **1,380×** | **645×** | **80.9×** | **132×** | 7.3e-03 | 134.45 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | **393×** | **185×** | **42.5×** | **133×** | 4.6e-03 | 106.64 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | **111,223×** | **68,769×** | **94.7×** | **155×** | 1.5e-02 | 12.21 s |

### Triangle soup · D = 4

#### Adjoint variant: `twostage-harmonic-5`

Two-stage adjoint; harmonic far-field rows, rank 5; Cartesian overrides removed.

##### `Armadillo.ply`

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.78 ms | 44.10 s | **4,092×** | 4.8e-04 | 2.3e-03 |
| Payload forward (D=4) | 32.15 ms | 54.52 s | **1,696×** | 5.7e-05 | 9.7e-03 |
| Query grad (scalar) | 24.59 ms | 53.52 s | **2,177×** | 3.6e-05 | 8.4e-04 |
| Query grad (payload) | 72.91 ms | 79.99 s | **1,097×** | 3.2e-05 | 1.8e-03 |
| Geometry grad (scalar) | 75.60 ms | 6.53 s | **86.4×** | 7.0e-07 | 5.9e-04 |
| Geometry grad (payload) | 68.99 ms | 8.36 s | **121×** | 2.2e-06 | 8.3e-04 |
| Payload grad | 28.93 ms | 3.81 s | **132×** | 5.9e-07 | 8.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.88 ms |
| `PayloadField` (BVH build) | 1.91 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 77.87 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 71.67 ms |


##### `bun_zipper.ply`

#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 12.42 ms | 8.96 s | **722×** | 6.5e-04 | 1.9e-03 |
| Payload forward (D=4) | 37.14 ms | 11.05 s | **298×** | 1.2e-04 | 5.6e-03 |
| Query grad (scalar) | 28.62 ms | 10.85 s | **379×** | 2.4e-02 | 5.0e-04 |
| Query grad (payload) | 85.97 ms | 16.16 s | **188×** | 2.2e-02 | 3.3e-04 |
| Geometry grad (scalar) | 26.52 ms | 1.98 s | **74.5×** | 1.7e-03 | 3.8e-04 |
| Geometry grad (payload) | 24.33 ms | 2.58 s | **106×** | 5.6e-03 | 5.9e-04 |
| Payload grad | 11.04 ms | 1.24 s | **112×** | 3.8e-06 | 7.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.74 ms |
| `PayloadField` (BVH build) | 0.79 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 28.60 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 27.38 ms |


##### `bun_zipper_res2.ply`

#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 11.00 ms | 2.20 s | **200×** | 6.1e-04 | 1.8e-03 |
| Payload forward (D=4) | 32.51 ms | 2.69 s | **82.8×** | 1.7e-04 | 4.3e-03 |
| Query grad (scalar) | 25.38 ms | 2.64 s | **104×** | 1.7e-02 | 5.4e-04 |
| Query grad (payload) | 74.87 ms | 3.89 s | **52.0×** | 1.6e-02 | 2.1e-04 |
| Geometry grad (scalar) | 23.67 ms | 858.83 ms | **36.3×** | 3.5e-03 | 3.6e-04 |
| Geometry grad (payload) | 22.68 ms | 1.16 s | **51.2×** | 1.1e-02 | 5.9e-04 |
| Payload grad | 8.54 ms | 810.00 ms | **94.9×** | 1.6e-05 | 7.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.72 ms |
| `PayloadField` (BVH build) | 0.75 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 24.98 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 23.28 ms |


##### `bun_zipper_res3.ply`

#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.37 ms | 634.86 ms | **67.8×** | 5.3e-04 | 1.5e-03 |
| Payload forward (D=4) | 27.11 ms | 750.02 ms | **27.7×** | 2.0e-04 | 3.1e-03 |
| Query grad (scalar) | 19.99 ms | 730.32 ms | **36.5×** | 9.7e-03 | 1.1e-03 |
| Query grad (payload) | 58.96 ms | 1.03 s | **17.5×** | 1.0e-02 | 1.3e-04 |
| Geometry grad (scalar) | 24.50 ms | 880.86 ms | **36.0×** | 6.8e-03 | 3.2e-04 |
| Geometry grad (payload) | 30.02 ms | 1.19 s | **39.5×** | 2.2e-02 | 5.9e-04 |
| Payload grad | 7.08 ms | 820.82 ms | **116×** | 2.8e-07 | 3.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.74 ms |
| `PayloadField` (BVH build) | 0.76 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 33.69 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 30.98 ms |


##### `bun_zipper_res4.ply`

#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.40 ms | 248.41 ms | **38.8×** | 4.4e-04 | 1.2e-03 |
| Payload forward (D=4) | 17.44 ms | 278.45 ms | **16.0×** | 2.0e-04 | 2.1e-03 |
| Query grad (scalar) | 12.03 ms | 267.57 ms | **22.2×** | 5.0e-03 | 3.8e-04 |
| Query grad (payload) | 33.94 ms | 346.68 ms | **10.2×** | 5.7e-03 | 7.5e-05 |
| Geometry grad (scalar) | 45.06 ms | 849.56 ms | **18.9×** | 1.3e-02 | 2.8e-04 |
| Geometry grad (payload) | 41.08 ms | 1.15 s | **28.1×** | 4.3e-02 | 5.7e-04 |
| Payload grad | 8.93 ms | 811.39 ms | **90.8×** | 5.2e-07 | 2.5e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.66 ms |
| `PayloadField` (BVH build) | 0.63 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 51.21 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 47.68 ms |


##### `dragon_vrip.ply`

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 11.79 ms | 111.27 s | **9,436×** | 6.1e-04 | 3.2e-03 |
| Payload forward (D=4) | 33.35 ms | 137.21 s | **4,114×** | 5.0e-05 | 9.5e-03 |
| Query grad (scalar) | 27.54 ms | 134.62 s | **4,889×** | 2.8e-02 | 9.7e-04 |
| Query grad (payload) | 75.95 ms | 201.20 s | **2,649×** | 2.3e-02 | 2.6e-03 |
| Geometry grad (scalar) | 179.79 ms | 15.72 s | **87.5×** | 3.6e-04 | 5.8e-04 |
| Geometry grad (payload) | 165.69 ms | 20.34 s | **123×** | 1.2e-03 | 9.7e-04 |
| Payload grad | 66.50 ms | 9.16 s | **138×** | 3.7e-07 | 1.0e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.60 ms |
| `PayloadField` (BVH build) | 2.20 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 181.56 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 169.50 ms |


##### `dragon_vrip_res2.ply`

#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.41 ms | 26.02 s | **2,498×** | 5.8e-04 | 3.1e-03 |
| Payload forward (D=4) | 30.37 ms | 32.13 s | **1,058×** | 7.9e-05 | 9.2e-03 |
| Query grad (scalar) | 25.17 ms | 31.37 s | **1,246×** | 2.4e-02 | 8.0e-04 |
| Query grad (payload) | 70.46 ms | 46.89 s | **665×** | 2.2e-02 | 1.6e-03 |
| Geometry grad (scalar) | 50.98 ms | 4.23 s | **82.9×** | 7.1e-04 | 5.7e-04 |
| Geometry grad (payload) | 47.86 ms | 5.43 s | **113×** | 2.4e-03 | 9.2e-04 |
| Payload grad | 19.03 ms | 2.50 s | **132×** | 1.2e-06 | 9.8e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.43 ms |
| `PayloadField` (BVH build) | 1.45 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 52.52 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 48.11 ms |


##### `dragon_vrip_res3.ply`

#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.89 ms | 6.23 s | **700×** | 5.7e-04 | 3.0e-03 |
| Payload forward (D=4) | 25.58 ms | 7.68 s | **300×** | 1.2e-04 | 6.2e-03 |
| Query grad (scalar) | 20.45 ms | 7.52 s | **368×** | 1.9e-02 | 4.3e-04 |
| Query grad (payload) | 60.43 ms | 11.21 s | **185×** | 1.6e-02 | 3.2e-04 |
| Geometry grad (scalar) | 18.19 ms | 1.31 s | **72.2×** | 1.4e-03 | 3.4e-04 |
| Geometry grad (payload) | 17.33 ms | 1.64 s | **94.9×** | 4.9e-03 | 6.1e-04 |
| Payload grad | 8.19 ms | 926.87 ms | **113×** | 4.8e-06 | 9.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.75 ms |
| `PayloadField` (BVH build) | 0.82 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 20.76 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 19.44 ms |


##### `dragon_vrip_res4.ply`

#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.94 ms | 1.56 s | **197×** | 5.3e-04 | 2.8e-03 |
| Payload forward (D=4) | 21.96 ms | 1.90 s | **86.7×** | 1.6e-04 | 4.1e-03 |
| Query grad (scalar) | 17.44 ms | 1.86 s | **107×** | 1.3e-02 | 3.1e-03 |
| Query grad (payload) | 51.25 ms | 2.73 s | **53.3×** | 1.2e-02 | 2.1e-04 |
| Geometry grad (scalar) | 23.30 ms | 887.99 ms | **38.1×** | 2.9e-03 | 3.8e-04 |
| Geometry grad (payload) | 21.14 ms | 1.18 s | **56.0×** | 1.0e-02 | 5.5e-04 |
| Payload grad | 6.56 ms | 821.57 ms | **125×** | 2.0e-05 | 8.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.75 ms |
| `PayloadField` (BVH build) | 0.81 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 26.89 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 24.83 ms |


##### `drill_shaft_vrip.ply`

#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.68 ms | 619.18 ms | **369×** | 2.0e-04 | 6.4e-02 |
| Payload forward (D=4) | 2.53 ms | 739.26 ms | **292×** | 4.7e-05 | 1.1e-02 |
| Query grad (scalar) | 2.23 ms | 722.80 ms | **324×** | 7.6e-02 | 1.6e-02 |
| Query grad (payload) | 3.99 ms | 1.02 s | **255×** | 4.8e-02 | 2.9e-03 |
| Geometry grad (scalar) | 11.96 ms | 860.63 ms | **72.0×** | 1.5e-02 | 1.1e-03 |
| Geometry grad (payload) | 14.39 ms | 1.17 s | **81.1×** | 5.1e-02 | 2.0e-03 |
| Payload grad | 1.99 ms | 813.35 ms | **410×** | 2.5e-08 | 5.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.72 ms |
| `PayloadField` (BVH build) | 0.70 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 17.23 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 16.37 ms |


##### `drill_shaft_zip.ply`

#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.80 ms | 326.53 ms | **181×** | 1.4e-04 | 3.9e-03 |
| Payload forward (D=4) | 2.97 ms | 364.83 ms | **123×** | 7.1e-05 | 4.4e-03 |
| Query grad (scalar) | 2.61 ms | 352.40 ms | **135×** | 3.2e-02 | 2.0e-03 |
| Query grad (payload) | 5.21 ms | 439.36 ms | **84.3×** | 3.6e-02 | 2.3e-04 |
| Geometry grad (scalar) | 16.28 ms | 880.54 ms | **54.1×** | 2.9e-02 | 3.5e-04 |
| Geometry grad (payload) | 14.51 ms | 1.19 s | **81.9×** | 1.0e-01 | 6.8e-04 |
| Payload grad | 5.07 ms | 827.84 ms | **163×** | 1.2e-07 | 4.0e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.65 ms |
| `PayloadField` (BVH build) | 0.74 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 21.71 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 17.67 ms |


##### `happy_vrip.ply`

#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.68 ms | 138.52 s | **15,956×** | 5.0e-04 | 3.0e-03 |
| Payload forward (D=4) | 22.55 ms | 171.15 s | **7,591×** | 4.7e-05 | 1.0e-02 |
| Query grad (scalar) | 19.01 ms | 167.92 s | **8,835×** | 2.7e-02 | 1.2e-03 |
| Query grad (payload) | 51.25 ms | 251.16 s | **4,900×** | 1.7e-02 | 2.9e-03 |
| Geometry grad (scalar) | 215.92 ms | 19.78 s | **91.6×** | 3.2e-04 | 5.0e-04 |
| Geometry grad (payload) | 200.09 ms | 25.48 s | **127×** | 1.1e-03 | 9.5e-04 |
| Payload grad | 79.63 ms | 11.38 s | **143×** | 3.2e-07 | 1.1e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 2.00 ms |
| `PayloadField` (BVH build) | 2.06 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 217.77 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 201.47 ms |


##### `happy_vrip_res2.ply`

#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.12 ms | 37.53 s | **5,274×** | 5.0e-04 | 3.1e-03 |
| Payload forward (D=4) | 18.82 ms | 46.24 s | **2,458×** | 6.1e-05 | 1.0e-02 |
| Query grad (scalar) | 16.27 ms | 45.38 s | **2,790×** | 2.7e-02 | 1.3e-03 |
| Query grad (payload) | 45.00 ms | 67.86 s | **1,508×** | 2.2e-02 | 2.3e-03 |
| Geometry grad (scalar) | 67.12 ms | 5.41 s | **80.7×** | 5.8e-04 | 5.0e-04 |
| Geometry grad (payload) | 62.37 ms | 6.92 s | **111×** | 2.0e-03 | 9.3e-04 |
| Payload grad | 25.31 ms | 3.17 s | **125×** | 7.4e-07 | 9.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.87 ms |
| `PayloadField` (BVH build) | 0.95 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 69.01 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 64.69 ms |


##### `happy_vrip_res3.ply`

#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.27 ms | 8.71 s | **1,388×** | 4.9e-04 | 3.0e-03 |
| Payload forward (D=4) | 16.73 ms | 10.75 s | **643×** | 9.4e-05 | 7.3e-03 |
| Query grad (scalar) | 14.40 ms | 10.53 s | **732×** | 2.1e-02 | 8.5e-04 |
| Query grad (payload) | 40.33 ms | 15.72 s | **390×** | 1.8e-02 | 5.8e-04 |
| Geometry grad (scalar) | 24.77 ms | 1.98 s | **80.1×** | 1.2e-03 | 4.3e-04 |
| Geometry grad (payload) | 21.71 ms | 2.58 s | **119×** | 4.0e-03 | 7.1e-04 |
| Payload grad | 9.48 ms | 1.22 s | **129×** | 2.8e-06 | 8.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.77 ms |
| `PayloadField` (BVH build) | 0.84 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 26.61 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 24.11 ms |


##### `happy_vrip_res4.ply`

#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 5.43 ms | 2.11 s | **389×** | 4.7e-04 | 2.9e-03 |
| Payload forward (D=4) | 13.95 ms | 2.60 s | **186×** | 1.4e-04 | 4.6e-03 |
| Query grad (scalar) | 11.79 ms | 2.53 s | **214×** | 1.4e-02 | 3.6e-04 |
| Query grad (payload) | 32.71 ms | 3.72 s | **114×** | 1.3e-02 | 1.3e-04 |
| Geometry grad (scalar) | 20.14 ms | 864.52 ms | **42.9×** | 2.4e-03 | 3.5e-04 |
| Geometry grad (payload) | 17.42 ms | 1.17 s | **67.0×** | 8.1e-03 | 3.7e-04 |
| Payload grad | 6.13 ms | 815.77 ms | **133×** | 1.2e-05 | 7.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.76 ms |
| `PayloadField` (BVH build) | 0.79 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 22.05 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 20.17 ms |


##### `lucy.ply`

#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 32.53 ms | 3566.52 s | **109,640×** | 4.1e-04 | 3.6e-03 |
| Payload forward (D=4) | 73.19 ms | 5168.87 s | **70,623×** | 1.9e-05 | 1.5e-02 |
| Query grad (scalar) | 44.36 ms | 4328.76 s | **97,587×** | 2.8e-06 | 1.4e-03 |
| Query grad (payload) | 114.66 ms | 7191.89 s | **62,724×** | 5.5e-07 | 3.9e-03 |
| Geometry grad (scalar) | 5.27 s | 498.27 s | **94.6×** | 6.1e-09 | 6.5e-04 |
| Geometry grad (payload) | 4.84 s | 644.29 s | **133×** | 2.2e-08 | 9.4e-04 |
| Payload grad | 1.85 s | 286.32 s | **155×** | 3.1e-08 | 1.5e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 31.63 ms |
| `PayloadField` (BVH build) | 44.47 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.27 s |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 4.84 s |


##### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **4,092×** | **1,696×** | **86.4×** | **132×** | 9.7e-03 | 313.95 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | **722×** | **298×** | **74.5×** | **112×** | 5.6e-03 | 226.04 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | **200×** | **82.8×** | **36.3×** | **94.9×** | 4.3e-03 | 198.63 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | **67.8×** | **27.7×** | **36.0×** | **116×** | 3.1e-03 | 177.03 ms |
| `bun_zipper_res4.ply` | 948 | 453 | **38.8×** | **16.0×** | **18.9×** | **90.8×** | 2.1e-03 | 164.88 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | **9,436×** | **4,114×** | **87.5×** | **138×** | 9.5e-03 | 560.61 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | **2,498×** | **1,058×** | **82.9×** | **132×** | 9.2e-03 | 254.29 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | **700×** | **300×** | **72.2×** | **113×** | 6.2e-03 | 159.07 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | **197×** | **86.7×** | **38.1×** | **125×** | 4.1e-03 | 149.59 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | **369×** | **292×** | **72.0×** | **410×** | 6.4e-02 | 38.77 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | **181×** | **123×** | **54.1×** | **163×** | 4.4e-03 | 48.46 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | **15,956×** | **7,591×** | **91.6×** | **143×** | 1.0e-02 | 597.12 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | **5,274×** | **2,458×** | **80.7×** | **125×** | 1.0e-02 | 242.00 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | **1,388×** | **643×** | **80.1×** | **129×** | 7.3e-03 | 133.70 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | **389×** | **186×** | **42.9×** | **133×** | 4.6e-03 | 107.58 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | **109,640×** | **70,623×** | **94.6×** | **155×** | 1.5e-02 | 12.22 s |

### Triangle soup · D = 4

#### Adjoint variant: `twostage-cartesian-3`

Two-stage adjoint; Cartesian order-3 rows; harmonic-rank overrides removed.

##### `Armadillo.ply`

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.70 ms | 44.10 s | **4,123×** | 4.8e-04 | 2.3e-03 |
| Payload forward (D=4) | 31.81 ms | 54.51 s | **1,714×** | 5.7e-05 | 9.7e-03 |
| Query grad (scalar) | 25.51 ms | 53.50 s | **2,097×** | 3.6e-05 | 8.4e-04 |
| Query grad (payload) | 72.60 ms | 79.96 s | **1,101×** | 3.2e-05 | 1.8e-03 |
| Geometry grad (scalar) | 75.35 ms | 6.52 s | **86.5×** | 7.0e-07 | 5.9e-04 |
| Geometry grad (payload) | 70.50 ms | 8.37 s | **119×** | 2.2e-06 | 8.3e-04 |
| Payload grad | 28.86 ms | 3.80 s | **132×** | 5.9e-07 | 8.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.95 ms |
| `PayloadField` (BVH build) | 1.98 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 77.53 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 71.90 ms |


##### `bun_zipper.ply`

#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 12.08 ms | 8.96 s | **742×** | 6.5e-04 | 1.9e-03 |
| Payload forward (D=4) | 37.32 ms | 11.05 s | **296×** | 1.2e-04 | 5.6e-03 |
| Query grad (scalar) | 29.66 ms | 10.84 s | **366×** | 2.4e-02 | 5.0e-04 |
| Query grad (payload) | 85.97 ms | 16.16 s | **188×** | 2.2e-02 | 3.3e-04 |
| Geometry grad (scalar) | 26.98 ms | 1.98 s | **73.3×** | 1.7e-03 | 3.8e-04 |
| Geometry grad (payload) | 24.39 ms | 2.56 s | **105×** | 5.6e-03 | 5.9e-04 |
| Payload grad | 11.00 ms | 1.21 s | **110×** | 3.8e-06 | 7.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.81 ms |
| `PayloadField` (BVH build) | 0.81 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 30.46 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 25.77 ms |


##### `bun_zipper_res2.ply`

#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.90 ms | 2.20 s | **202×** | 6.1e-04 | 1.8e-03 |
| Payload forward (D=4) | 32.53 ms | 2.73 s | **83.9×** | 1.7e-04 | 4.3e-03 |
| Query grad (scalar) | 26.34 ms | 2.66 s | **101×** | 1.7e-02 | 5.4e-04 |
| Query grad (payload) | 74.83 ms | 3.91 s | **52.3×** | 1.6e-02 | 2.1e-04 |
| Geometry grad (scalar) | 20.86 ms | 853.18 ms | **40.9×** | 3.5e-03 | 3.6e-04 |
| Geometry grad (payload) | 20.92 ms | 1.16 s | **55.4×** | 1.1e-02 | 5.9e-04 |
| Payload grad | 8.33 ms | 807.15 ms | **96.9×** | 1.6e-05 | 7.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.76 ms |
| `PayloadField` (BVH build) | 0.81 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 26.42 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 24.01 ms |


##### `bun_zipper_res3.ply`

#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.34 ms | 616.55 ms | **66.0×** | 5.3e-04 | 1.5e-03 |
| Payload forward (D=4) | 27.05 ms | 733.59 ms | **27.1×** | 2.0e-04 | 3.1e-03 |
| Query grad (scalar) | 20.04 ms | 723.33 ms | **36.1×** | 9.7e-03 | 1.1e-03 |
| Query grad (payload) | 59.02 ms | 1.02 s | **17.2×** | 1.0e-02 | 1.3e-04 |
| Geometry grad (scalar) | 25.82 ms | 853.98 ms | **33.1×** | 6.8e-03 | 3.2e-04 |
| Geometry grad (payload) | 30.63 ms | 1.16 s | **37.8×** | 2.2e-02 | 5.9e-04 |
| Payload grad | 6.85 ms | 810.37 ms | **118×** | 2.8e-07 | 3.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.69 ms |
| `PayloadField` (BVH build) | 0.70 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 33.59 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 31.00 ms |


##### `bun_zipper_res4.ply`

#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.39 ms | 255.13 ms | **39.9×** | 4.4e-04 | 1.2e-03 |
| Payload forward (D=4) | 17.40 ms | 281.12 ms | **16.2×** | 2.0e-04 | 2.1e-03 |
| Query grad (scalar) | 11.97 ms | 270.73 ms | **22.6×** | 5.0e-03 | 3.8e-04 |
| Query grad (payload) | 33.93 ms | 346.13 ms | **10.2×** | 5.7e-03 | 7.5e-05 |
| Geometry grad (scalar) | 44.53 ms | 854.61 ms | **19.2×** | 1.3e-02 | 2.8e-04 |
| Geometry grad (payload) | 41.27 ms | 1.16 s | **28.0×** | 4.3e-02 | 5.7e-04 |
| Payload grad | 8.90 ms | 803.57 ms | **90.3×** | 5.2e-07 | 2.5e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.63 ms |
| `PayloadField` (BVH build) | 0.65 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 54.18 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 47.70 ms |


##### `dragon_vrip.ply`

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 11.75 ms | 111.35 s | **9,479×** | 6.1e-04 | 3.2e-03 |
| Payload forward (D=4) | 33.19 ms | 137.74 s | **4,150×** | 5.0e-05 | 9.5e-03 |
| Query grad (scalar) | 27.43 ms | 135.00 s | **4,921×** | 2.8e-02 | 9.7e-04 |
| Query grad (payload) | 75.93 ms | 202.07 s | **2,661×** | 2.3e-02 | 2.6e-03 |
| Geometry grad (scalar) | 180.32 ms | 15.83 s | **87.8×** | 3.6e-04 | 5.8e-04 |
| Geometry grad (payload) | 166.33 ms | 20.33 s | **122×** | 1.2e-03 | 9.7e-04 |
| Payload grad | 66.81 ms | 9.16 s | **137×** | 3.7e-07 | 1.0e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.58 ms |
| `PayloadField` (BVH build) | 2.29 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 182.51 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 168.58 ms |


##### `dragon_vrip_res2.ply`

#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.39 ms | 26.01 s | **2,503×** | 5.8e-04 | 3.1e-03 |
| Payload forward (D=4) | 29.82 ms | 32.10 s | **1,077×** | 7.9e-05 | 9.2e-03 |
| Query grad (scalar) | 25.40 ms | 31.46 s | **1,239×** | 2.4e-02 | 8.0e-04 |
| Query grad (payload) | 70.38 ms | 47.05 s | **668×** | 2.2e-02 | 1.6e-03 |
| Geometry grad (scalar) | 51.62 ms | 4.23 s | **82.0×** | 7.1e-04 | 5.7e-04 |
| Geometry grad (payload) | 47.15 ms | 5.43 s | **115×** | 2.4e-03 | 9.2e-04 |
| Payload grad | 19.06 ms | 2.52 s | **132×** | 1.2e-06 | 9.8e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.36 ms |
| `PayloadField` (BVH build) | 1.42 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 52.56 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 49.48 ms |


##### `dragon_vrip_res3.ply`

#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.00 ms | 6.22 s | **692×** | 5.7e-04 | 3.0e-03 |
| Payload forward (D=4) | 25.64 ms | 7.70 s | **300×** | 1.2e-04 | 6.2e-03 |
| Query grad (scalar) | 20.63 ms | 7.55 s | **366×** | 1.9e-02 | 4.3e-04 |
| Query grad (payload) | 60.64 ms | 11.22 s | **185×** | 1.6e-02 | 3.2e-04 |
| Geometry grad (scalar) | 18.13 ms | 1.32 s | **72.9×** | 1.4e-03 | 3.4e-04 |
| Geometry grad (payload) | 16.85 ms | 1.64 s | **97.6×** | 4.9e-03 | 6.1e-04 |
| Payload grad | 8.02 ms | 917.27 ms | **114×** | 4.8e-06 | 9.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.79 ms |
| `PayloadField` (BVH build) | 0.80 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 21.33 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 19.82 ms |


##### `dragon_vrip_res4.ply`

#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.81 ms | 1.54 s | **198×** | 5.3e-04 | 2.8e-03 |
| Payload forward (D=4) | 21.90 ms | 1.89 s | **86.1×** | 1.6e-04 | 4.1e-03 |
| Query grad (scalar) | 17.83 ms | 1.84 s | **103×** | 1.3e-02 | 3.1e-03 |
| Query grad (payload) | 51.34 ms | 2.70 s | **52.5×** | 1.2e-02 | 2.1e-04 |
| Geometry grad (scalar) | 24.88 ms | 858.03 ms | **34.5×** | 2.9e-03 | 3.8e-04 |
| Geometry grad (payload) | 21.47 ms | 1.17 s | **54.3×** | 1.0e-02 | 5.5e-04 |
| Payload grad | 6.64 ms | 813.00 ms | **122×** | 2.0e-05 | 8.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.70 ms |
| `PayloadField` (BVH build) | 0.78 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 26.80 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 25.05 ms |


##### `drill_shaft_vrip.ply`

#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.74 ms | 614.94 ms | **354×** | 2.0e-04 | 6.4e-02 |
| Payload forward (D=4) | 2.57 ms | 732.08 ms | **285×** | 4.7e-05 | 1.1e-02 |
| Query grad (scalar) | 2.21 ms | 720.80 ms | **326×** | 7.6e-02 | 1.6e-02 |
| Query grad (payload) | 3.98 ms | 1.04 s | **262×** | 4.8e-02 | 2.9e-03 |
| Geometry grad (scalar) | 11.97 ms | 852.92 ms | **71.3×** | 1.5e-02 | 1.1e-03 |
| Geometry grad (payload) | 12.82 ms | 1.16 s | **90.1×** | 5.1e-02 | 2.0e-03 |
| Payload grad | 2.01 ms | 805.27 ms | **401×** | 2.5e-08 | 5.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.76 ms |
| `PayloadField` (BVH build) | 0.76 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 17.72 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 14.98 ms |


##### `drill_shaft_zip.ply`

#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.77 ms | 310.92 ms | **176×** | 1.4e-04 | 3.9e-03 |
| Payload forward (D=4) | 2.90 ms | 350.76 ms | **121×** | 7.1e-05 | 4.4e-03 |
| Query grad (scalar) | 2.52 ms | 332.09 ms | **132×** | 3.2e-02 | 2.0e-03 |
| Query grad (payload) | 5.13 ms | 440.43 ms | **85.8×** | 3.6e-02 | 2.3e-04 |
| Geometry grad (scalar) | 16.33 ms | 873.36 ms | **53.5×** | 2.9e-02 | 3.5e-04 |
| Geometry grad (payload) | 15.53 ms | 1.16 s | **74.5×** | 1.0e-01 | 6.8e-04 |
| Payload grad | 5.09 ms | 829.11 ms | **163×** | 1.2e-07 | 4.0e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.76 ms |
| `PayloadField` (BVH build) | 0.77 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 20.77 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 19.12 ms |


##### `happy_vrip.ply`

#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.64 ms | 138.45 s | **16,031×** | 5.0e-04 | 3.0e-03 |
| Payload forward (D=4) | 22.47 ms | 171.11 s | **7,615×** | 4.7e-05 | 1.0e-02 |
| Query grad (scalar) | 18.61 ms | 168.03 s | **9,028×** | 2.7e-02 | 1.2e-03 |
| Query grad (payload) | 51.33 ms | 251.27 s | **4,895×** | 1.7e-02 | 2.9e-03 |
| Geometry grad (scalar) | 215.81 ms | 19.70 s | **91.3×** | 3.2e-04 | 5.0e-04 |
| Geometry grad (payload) | 199.50 ms | 25.43 s | **127×** | 1.1e-03 | 9.5e-04 |
| Payload grad | 79.28 ms | 11.40 s | **144×** | 3.2e-07 | 1.1e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 2.06 ms |
| `PayloadField` (BVH build) | 2.12 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 216.75 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 201.36 ms |


##### `happy_vrip_res2.ply`

#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.21 ms | 37.54 s | **5,210×** | 5.0e-04 | 3.1e-03 |
| Payload forward (D=4) | 18.78 ms | 46.44 s | **2,472×** | 6.1e-05 | 1.0e-02 |
| Query grad (scalar) | 16.40 ms | 45.50 s | **2,775×** | 2.7e-02 | 1.3e-03 |
| Query grad (payload) | 44.95 ms | 68.07 s | **1,514×** | 2.2e-02 | 2.3e-03 |
| Geometry grad (scalar) | 67.22 ms | 5.41 s | **80.5×** | 5.8e-04 | 5.0e-04 |
| Geometry grad (payload) | 62.63 ms | 6.97 s | **111×** | 2.0e-03 | 9.3e-04 |
| Payload grad | 25.17 ms | 3.18 s | **126×** | 7.4e-07 | 9.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.87 ms |
| `PayloadField` (BVH build) | 0.95 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 69.27 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 64.34 ms |


##### `happy_vrip_res3.ply`

#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.31 ms | 8.71 s | **1,381×** | 4.9e-04 | 3.0e-03 |
| Payload forward (D=4) | 16.58 ms | 10.76 s | **649×** | 9.4e-05 | 7.3e-03 |
| Query grad (scalar) | 14.38 ms | 10.54 s | **733×** | 2.1e-02 | 8.5e-04 |
| Query grad (payload) | 40.20 ms | 15.73 s | **391×** | 1.8e-02 | 5.8e-04 |
| Geometry grad (scalar) | 23.36 ms | 1.98 s | **84.7×** | 1.2e-03 | 4.3e-04 |
| Geometry grad (payload) | 21.56 ms | 2.57 s | **119×** | 4.0e-03 | 7.1e-04 |
| Payload grad | 9.32 ms | 1.24 s | **133×** | 2.8e-06 | 8.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.76 ms |
| `PayloadField` (BVH build) | 0.84 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 26.40 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 25.39 ms |


##### `happy_vrip_res4.ply`

#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 5.43 ms | 2.12 s | **390×** | 4.7e-04 | 2.9e-03 |
| Payload forward (D=4) | 13.93 ms | 2.59 s | **186×** | 1.4e-04 | 4.6e-03 |
| Query grad (scalar) | 11.74 ms | 2.53 s | **216×** | 1.4e-02 | 3.6e-04 |
| Query grad (payload) | 32.62 ms | 3.73 s | **114×** | 1.3e-02 | 1.3e-04 |
| Geometry grad (scalar) | 21.65 ms | 863.17 ms | **39.9×** | 2.4e-03 | 3.5e-04 |
| Geometry grad (payload) | 17.08 ms | 1.17 s | **68.6×** | 8.1e-03 | 3.7e-04 |
| Payload grad | 6.06 ms | 820.55 ms | **135×** | 1.2e-05 | 7.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.73 ms |
| `PayloadField` (BVH build) | 0.81 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 22.54 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 21.36 ms |


##### `lucy.ply`

#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 31.62 ms | 3571.33 s | **112,938×** | 4.1e-04 | 3.6e-03 |
| Payload forward (D=4) | 73.23 ms | 5168.49 s | **70,575×** | 1.9e-05 | 1.5e-02 |
| Query grad (scalar) | 44.72 ms | 4328.57 s | **96,791×** | 2.8e-06 | 1.4e-03 |
| Query grad (payload) | 113.61 ms | 7192.11 s | **63,304×** | 5.5e-07 | 3.9e-03 |
| Geometry grad (scalar) | 5.27 s | 498.51 s | **94.7×** | 6.1e-09 | 6.5e-04 |
| Geometry grad (payload) | 4.84 s | 644.45 s | **133×** | 2.2e-08 | 9.4e-04 |
| Payload grad | 1.85 s | 286.42 s | **155×** | 3.1e-08 | 1.5e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 32.03 ms |
| `PayloadField` (BVH build) | 44.50 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.28 s |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 4.85 s |


##### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **4,123×** | **1,714×** | **86.5×** | **132×** | 9.7e-03 | 315.33 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | **742×** | **296×** | **73.3×** | **110×** | 5.6e-03 | 227.41 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | **202×** | **83.9×** | **40.9×** | **96.9×** | 4.3e-03 | 194.70 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | **66.0×** | **27.1×** | **33.1×** | **118×** | 3.1e-03 | 178.75 ms |
| `bun_zipper_res4.ply` | 948 | 453 | **39.9×** | **16.2×** | **19.2×** | **90.3×** | 2.1e-03 | 164.39 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | **9,479×** | **4,150×** | **87.8×** | **137×** | 9.5e-03 | 561.75 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | **2,503×** | **1,077×** | **82.0×** | **132×** | 9.2e-03 | 253.81 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | **692×** | **300×** | **72.9×** | **114×** | 6.2e-03 | 158.89 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | **198×** | **86.1×** | **34.5×** | **122×** | 4.1e-03 | 151.87 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | **354×** | **285×** | **71.3×** | **401×** | 6.4e-02 | 37.29 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | **176×** | **121×** | **53.5×** | **163×** | 4.4e-03 | 49.27 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | **16,031×** | **7,615×** | **91.3×** | **144×** | 1.0e-02 | 595.64 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | **5,210×** | **2,472×** | **80.5×** | **126×** | 1.0e-02 | 242.35 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | **1,381×** | **649×** | **84.7×** | **133×** | 7.3e-03 | 131.72 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | **390×** | **186×** | **39.9×** | **135×** | 4.6e-03 | 108.51 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | **112,938×** | **70,575×** | **94.7×** | **155×** | 1.5e-02 | 12.21 s |

### Point cloud · D = 4

#### Adjoint variant: `reversed-split`

Reversed adjoint; query splitting unset = automatic; no two-stage variables.

##### `Armadillo.ply`

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.23 ms | 8.47 s | **1,030×** | 3.1e-04 | 1.5e-03 |
| Payload forward (D=4) | 43.84 ms | 21.46 s | **490×** | 4.8e-05 | 9.5e-03 |
| Query grad (scalar) | 25.57 ms | 12.47 s | **488×** | 1.6e-05 | 4.2e-04 |
| Query grad (payload) | 110.07 ms | 40.86 s | **371×** | 1.9e-05 | 1.6e-03 |
| Geometry grad (scalar) | 19.13 ms | 1.44 s | **75.3×** | 3.2e-07 | 1.0e-04 |
| Geometry grad (payload) | 16.38 ms | 3.19 s | **195×** | 1.6e-06 | 2.1e-04 |
| Payload grad | 16.20 ms | 1.35 s | **83.3×** | 1.3e-07 | 2.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.88 ms |
| `PayloadField` (BVH build) | 1.00 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 21.20 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 18.48 ms |


##### `bun_zipper.ply`

#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.35 ms | 1.83 s | **219×** | 4.0e-04 | 1.2e-03 |
| Payload forward (D=4) | 47.85 ms | 4.44 s | **92.7×** | 1.0e-04 | 6.0e-03 |
| Query grad (scalar) | 23.85 ms | 2.61 s | **110×** | 1.1e-02 | 2.6e-04 |
| Query grad (payload) | 115.97 ms | 8.34 s | **71.9×** | 1.1e-02 | 3.9e-04 |
| Geometry grad (scalar) | 7.52 ms | 534.19 ms | **71.0×** | 3.8e-01 | 1.1e-04 |
| Geometry grad (payload) | 8.29 ms | 1.05 s | **127×** | 1.5e+00 | 2.2e-04 |
| Payload grad | 6.66 ms | 488.22 ms | **73.3×** | 9.7e-07 | 2.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.77 ms |
| `PayloadField` (BVH build) | 0.83 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 9.49 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.15 ms |


##### `bun_zipper_res2.ply`

#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.34 ms | 521.47 ms | **82.3×** | 4.4e-04 | 1.3e-03 |
| Payload forward (D=4) | 38.47 ms | 1.15 s | **29.9×** | 1.5e-04 | 4.4e-03 |
| Query grad (scalar) | 17.60 ms | 704.06 ms | **40.0×** | 8.0e-03 | 1.4e-04 |
| Query grad (payload) | 89.65 ms | 2.04 s | **22.8×** | 8.5e-03 | 1.3e-04 |
| Geometry grad (scalar) | 4.09 ms | 305.66 ms | **74.7×** | 3.2e-01 | 9.7e-05 |
| Geometry grad (payload) | 8.03 ms | 641.67 ms | **79.9×** | 1.5e+00 | 2.2e-04 |
| Payload grad | 4.27 ms | 397.71 ms | **93.1×** | 3.9e-06 | 2.1e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.71 ms |
| `PayloadField` (BVH build) | 0.78 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.37 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.55 ms |


##### `bun_zipper_res3.ply`

#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 4.73 ms | 218.95 ms | **46.3×** | 4.5e-04 | 1.3e-03 |
| Payload forward (D=4) | 28.91 ms | 365.32 ms | **12.6×** | 2.0e-04 | 2.6e-03 |
| Query grad (scalar) | 12.44 ms | 260.23 ms | **20.9×** | 4.8e-03 | 3.3e-05 |
| Query grad (payload) | 62.29 ms | 583.82 ms | 9.37× | 5.8e-03 | 2.9e-05 |
| Geometry grad (scalar) | 3.93 ms | 308.54 ms | **78.6×** | 3.4e-02 | 8.4e-06 |
| Geometry grad (payload) | 9.80 ms | 667.34 ms | **68.1×** | 1.6e+00 | 2.1e-04 |
| Payload grad | 5.04 ms | 406.29 ms | **80.6×** | 4.8e-07 | 6.0e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.70 ms |
| `PayloadField` (BVH build) | 0.73 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.11 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 12.07 ms |


##### `bun_zipper_res4.ply`

#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 3.40 ms | 155.89 ms | **45.8×** | 3.7e-04 | 1.0e-03 |
| Payload forward (D=4) | 19.62 ms | 188.03 ms | 9.58× | 2.0e-04 | 1.8e-03 |
| Query grad (scalar) | 7.28 ms | 166.14 ms | **22.8×** | 2.2e-03 | 1.5e-05 |
| Query grad (payload) | 32.99 ms | 250.05 ms | 7.58× | 4.3e-03 | 6.7e-06 |
| Geometry grad (scalar) | 3.89 ms | 333.69 ms | **85.7×** | 2.3e-02 | 6.2e-06 |
| Geometry grad (payload) | 14.11 ms | 678.46 ms | **48.1×** | 1.6e+00 | 1.3e-04 |
| Payload grad | 5.67 ms | 414.85 ms | **73.1×** | 2.4e-06 | 8.7e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.63 ms |
| `PayloadField` (BVH build) | 0.75 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.38 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 17.06 ms |


##### `dragon_vrip.ply`

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.38 ms | 21.46 s | **2,287×** | 3.8e-04 | 2.0e-03 |
| Payload forward (D=4) | 46.99 ms | 54.11 s | **1,151×** | 5.1e-05 | 1.1e-02 |
| Query grad (scalar) | 27.54 ms | 31.20 s | **1,133×** | 1.5e-02 | 5.9e-04 |
| Query grad (payload) | 121.00 ms | 102.69 s | **849×** | 1.5e-02 | 2.5e-03 |
| Geometry grad (scalar) | 42.04 ms | 3.27 s | **77.7×** | 1.8e-01 | 1.0e-04 |
| Geometry grad (payload) | 38.92 ms | 7.67 s | **197×** | 9.0e-01 | 2.4e-04 |
| Payload grad | 35.93 ms | 3.16 s | **88.0×** | 8.0e-08 | 2.4e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.66 ms |
| `PayloadField` (BVH build) | 2.23 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 43.33 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 41.70 ms |


##### `dragon_vrip_res2.ply`

#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.03 ms | 5.07 s | **720×** | 3.8e-04 | 2.0e-03 |
| Payload forward (D=4) | 38.60 ms | 12.70 s | **329×** | 7.0e-05 | 8.7e-03 |
| Query grad (scalar) | 22.59 ms | 7.38 s | **327×** | 1.1e-02 | 4.5e-04 |
| Query grad (payload) | 98.72 ms | 24.07 s | **244×** | 1.3e-02 | 1.2e-03 |
| Geometry grad (scalar) | 12.53 ms | 972.90 ms | **77.7×** | 1.8e-01 | 1.0e-04 |
| Geometry grad (payload) | 12.46 ms | 2.12 s | **170×** | 9.1e-01 | 2.3e-04 |
| Payload grad | 11.36 ms | 1.00 s | **88.3×** | 2.6e-07 | 2.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.82 ms |
| `PayloadField` (BVH build) | 1.45 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 14.95 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 13.35 ms |


##### `dragon_vrip_res3.ply`

#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.18 ms | 1.29 s | **209×** | 4.1e-04 | 2.2e-03 |
| Payload forward (D=4) | 33.47 ms | 3.10 s | **92.5×** | 1.0e-04 | 6.7e-03 |
| Query grad (scalar) | 17.78 ms | 1.84 s | **104×** | 8.6e-03 | 3.2e-04 |
| Query grad (payload) | 84.38 ms | 5.79 s | **68.6×** | 8.9e-03 | 4.0e-04 |
| Geometry grad (scalar) | 6.27 ms | 394.35 ms | **62.9×** | 1.9e-01 | 1.0e-04 |
| Geometry grad (payload) | 7.61 ms | 739.10 ms | **97.2×** | 9.2e-01 | 2.3e-04 |
| Payload grad | 6.44 ms | 432.67 ms | **67.2×** | 1.1e-06 | 2.4e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.75 ms |
| `PayloadField` (BVH build) | 0.83 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 8.73 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.76 ms |


##### `dragon_vrip_res4.ply`

#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 4.55 ms | 396.89 ms | **87.2×** | 4.1e-04 | 2.1e-03 |
| Payload forward (D=4) | 25.24 ms | 811.80 ms | **32.2×** | 1.5e-04 | 5.2e-03 |
| Query grad (scalar) | 12.47 ms | 518.88 ms | **41.6×** | 6.5e-03 | 2.0e-04 |
| Query grad (payload) | 61.00 ms | 1.43 s | **23.5×** | 6.6e-03 | 1.7e-04 |
| Geometry grad (scalar) | 3.66 ms | 305.81 ms | **83.6×** | 1.1e-01 | 5.9e-05 |
| Geometry grad (payload) | 7.80 ms | 641.53 ms | **82.2×** | 9.4e-01 | 2.4e-04 |
| Payload grad | 4.11 ms | 408.43 ms | **99.5×** | 2.8e-06 | 1.5e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.73 ms |
| `PayloadField` (BVH build) | 0.77 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.90 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.34 ms |


##### `drill_shaft_vrip.ply`

#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.55 ms | 226.23 ms | **146×** | 1.3e-04 | 4.2e-02 |
| Payload forward (D=4) | 2.90 ms | 377.95 ms | **130×** | 3.9e-05 | 9.1e-03 |
| Query grad (scalar) | 2.06 ms | 266.14 ms | **129×** | 3.3e-02 | 7.3e-03 |
| Query grad (payload) | 5.12 ms | 582.59 ms | **114×** | 2.5e-02 | 1.4e-03 |
| Geometry grad (scalar) | 1.65 ms | 312.89 ms | **190×** | 2.0e-01 | 2.7e-06 |
| Geometry grad (payload) | 4.95 ms | 641.70 ms | **130×** | 4.9e+01 | 3.5e-04 |
| Payload grad | 1.64 ms | 395.23 ms | **241×** | 8.8e-09 | 2.1e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.67 ms |
| `PayloadField` (BVH build) | 0.70 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 3.91 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 7.26 ms |


##### `drill_shaft_zip.ply`

#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.53 ms | 159.84 ms | **104×** | 1.4e-04 | 4.4e-03 |
| Payload forward (D=4) | 3.10 ms | 206.55 ms | **66.6×** | 7.0e-05 | 6.0e-03 |
| Query grad (scalar) | 2.14 ms | 167.92 ms | **78.6×** | 2.1e-02 | 2.5e-04 |
| Query grad (payload) | 6.18 ms | 277.90 ms | **44.9×** | 2.6e-02 | 1.2e-04 |
| Geometry grad (scalar) | 2.60 ms | 307.69 ms | **118×** | 7.7e-01 | 5.7e-06 |
| Geometry grad (payload) | 6.37 ms | 641.62 ms | **101×** | 4.7e+01 | 1.8e-04 |
| Payload grad | 3.58 ms | 395.78 ms | **110×** | 2.1e-07 | 1.1e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.69 ms |
| `PayloadField` (BVH build) | 0.64 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 4.92 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 8.96 ms |


##### `happy_vrip.ply`

#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.86 ms | 26.59 s | **3,383×** | 3.1e-04 | 1.9e-03 |
| Payload forward (D=4) | 33.46 ms | 67.36 s | **2,013×** | 4.6e-05 | 1.1e-02 |
| Query grad (scalar) | 21.63 ms | 39.12 s | **1,809×** | 1.8e-02 | 6.7e-04 |
| Query grad (payload) | 87.49 ms | 128.14 s | **1,465×** | 1.6e-02 | 3.4e-03 |
| Geometry grad (scalar) | 51.36 ms | 4.10 s | **79.8×** | 1.7e-01 | 6.9e-05 |
| Geometry grad (payload) | 48.26 ms | 10.03 s | **208×** | 9.3e-01 | 2.1e-04 |
| Payload grad | 42.64 ms | 3.85 s | **90.4×** | 6.3e-08 | 2.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.76 ms |
| `PayloadField` (BVH build) | 2.37 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 52.36 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 49.93 ms |


##### `happy_vrip_res2.ply`

#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 5.93 ms | 7.27 s | **1,226×** | 3.2e-04 | 1.9e-03 |
| Payload forward (D=4) | 26.55 ms | 18.30 s | **689×** | 5.7e-05 | 1.0e-02 |
| Query grad (scalar) | 17.42 ms | 10.64 s | **611×** | 1.3e-02 | 5.2e-04 |
| Query grad (payload) | 71.40 ms | 34.78 s | **487×** | 1.3e-02 | 2.0e-03 |
| Geometry grad (scalar) | 16.03 ms | 1.22 s | **75.9×** | 1.7e-01 | 7.0e-05 |
| Geometry grad (payload) | 14.96 ms | 2.67 s | **179×** | 9.3e-01 | 2.2e-04 |
| Payload grad | 13.77 ms | 1.13 s | **82.1×** | 1.5e-07 | 2.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.40 ms |
| `PayloadField` (BVH build) | 1.51 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 18.62 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 17.14 ms |


##### `happy_vrip_res3.ply`

#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 4.84 ms | 1.77 s | **366×** | 3.1e-04 | 1.9e-03 |
| Payload forward (D=4) | 22.74 ms | 4.31 s | **189×** | 8.0e-05 | 7.1e-03 |
| Query grad (scalar) | 13.63 ms | 2.54 s | **186×** | 1.0e-02 | 3.7e-04 |
| Query grad (payload) | 59.22 ms | 8.08 s | **136×** | 9.6e-03 | 6.4e-04 |
| Geometry grad (scalar) | 6.33 ms | 515.72 ms | **81.5×** | 1.7e-01 | 7.2e-05 |
| Geometry grad (payload) | 7.09 ms | 1.06 s | **150×** | 9.3e-01 | 2.2e-04 |
| Payload grad | 5.72 ms | 485.99 ms | **85.0×** | 5.9e-07 | 2.0e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.81 ms |
| `PayloadField` (BVH build) | 0.85 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 8.43 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.85 ms |


##### `happy_vrip_res4.ply`

#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 3.76 ms | 523.73 ms | **139×** | 3.5e-04 | 2.1e-03 |
| Payload forward (D=4) | 17.79 ms | 1.11 s | **62.3×** | 1.2e-04 | 5.1e-03 |
| Query grad (scalar) | 10.00 ms | 690.79 ms | **69.1×** | 7.4e-03 | 2.9e-04 |
| Query grad (payload) | 46.00 ms | 1.97 s | **42.8×** | 7.7e-03 | 1.9e-04 |
| Geometry grad (scalar) | 3.99 ms | 316.52 ms | **79.4×** | 1.5e-01 | 7.1e-05 |
| Geometry grad (payload) | 7.20 ms | 654.55 ms | **91.0×** | 9.4e-01 | 2.0e-04 |
| Payload grad | 4.23 ms | 408.54 ms | **96.5×** | 2.2e-06 | 1.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.76 ms |
| `PayloadField` (BVH build) | 0.79 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.20 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.44 ms |


##### `lucy.ply`

#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed-split`
- **Variant environment:** algorithm/cache `WINDER_*` variables unset; automatic split
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 22.97 ms | 686.20 s | **29,870×** | 2.4e-04 | 2.2e-03 |
| Payload forward (D=4) | 75.15 ms | 2486.96 s | **33,094×** | 2.2e-05 | 1.8e-02 |
| Query grad (scalar) | 38.98 ms | 1009.87 s | **25,907×** | 1.0e-06 | 5.7e-04 |
| Query grad (payload) | 136.13 ms | 4049.96 s | **29,750×** | 4.2e-07 | 4.4e-03 |
| Geometry grad (scalar) | 1.22 s | 108.92 s | **89.1×** | 3.0e-09 | 1.1e-04 |
| Geometry grad (payload) | 1.11 s | 247.06 s | **222×** | 1.3e-08 | 1.8e-04 |
| Payload grad | 1.03 s | 96.08 s | **93.3×** | 7.7e-09 | 3.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 29.35 ms |
| `PayloadField` (BVH build) | 42.03 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 1.22 s |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 1.11 s |


##### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **1,030×** | **490×** | **75.3×** | **83.3×** | 9.5e-03 | 239.43 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | **219×** | **92.7×** | **71.0×** | **73.3×** | 6.0e-03 | 218.48 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | **82.3×** | **29.9×** | **74.7×** | **93.1×** | 4.4e-03 | 168.45 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | **46.3×** | **12.6×** | **78.6×** | **80.6×** | 2.6e-03 | 127.13 ms |
| `bun_zipper_res4.ply` | 948 | 453 | **45.8×** | 9.58× | **85.7×** | **73.1×** | 1.8e-03 | 86.97 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | **2,287×** | **1,151×** | **77.7×** | **88.0×** | 1.1e-02 | 321.81 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | **720×** | **329×** | **77.7×** | **88.3×** | 8.7e-03 | 203.29 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | **209×** | **92.5×** | **62.9×** | **67.2×** | 6.7e-03 | 162.12 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | **87.2×** | **32.2×** | **83.6×** | **99.5×** | 5.2e-03 | 118.83 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | **146×** | **130×** | **190×** | **241×** | 4.2e-02 | 19.88 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | **104×** | **66.6×** | **118×** | **110×** | 6.0e-03 | 25.52 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | **3,383×** | **2,013×** | **79.8×** | **90.4×** | 1.1e-02 | 292.70 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | **1,226×** | **689×** | **75.9×** | **82.1×** | 1.0e-02 | 166.06 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | **366×** | **189×** | **81.5×** | **85.0×** | 7.1e-03 | 119.56 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | **139×** | **62.3×** | **79.4×** | **96.5×** | 5.1e-03 | 92.98 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | **29,870×** | **33,094×** | **89.1×** | **93.3×** | 1.8e-02 | 3.64 s |

### Point cloud · D = 4

#### Adjoint variant: `twostage-harmonic-5`

Two-stage adjoint; harmonic far-field rows, rank 5; Cartesian overrides removed.

##### `Armadillo.ply`

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.31 ms | 8.53 s | **1,026×** | 3.1e-04 | 1.5e-03 |
| Payload forward (D=4) | 43.87 ms | 21.46 s | **489×** | 4.8e-05 | 9.5e-03 |
| Query grad (scalar) | 23.86 ms | 12.44 s | **522×** | 1.6e-05 | 4.2e-04 |
| Query grad (payload) | 110.52 ms | 40.83 s | **369×** | 1.9e-05 | 1.6e-03 |
| Geometry grad (scalar) | 34.37 ms | 1.44 s | **41.9×** | 3.3e-05 | 1.0e-02 |
| Geometry grad (payload) | 16.47 ms | 3.19 s | **194×** | 1.6e-06 | 2.1e-04 |
| Payload grad | 57.86 ms | 1.34 s | **23.1×** | 5.5e-06 | 9.2e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.95 ms |
| `PayloadField` (BVH build) | 1.04 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 35.38 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 18.55 ms |


##### `bun_zipper.ply`

#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.29 ms | 1.83 s | **221×** | 4.0e-04 | 1.2e-03 |
| Payload forward (D=4) | 47.84 ms | 4.43 s | **92.7×** | 1.0e-04 | 6.0e-03 |
| Query grad (scalar) | 24.96 ms | 2.61 s | **105×** | 1.1e-02 | 2.6e-04 |
| Query grad (payload) | 115.83 ms | 8.34 s | **72.0×** | 1.1e-02 | 3.9e-04 |
| Geometry grad (scalar) | 45.64 ms | 506.57 ms | **11.1×** | 2.1e+01 | 6.4e-03 |
| Geometry grad (payload) | 7.66 ms | 1.05 s | **138×** | 1.5e+00 | 2.2e-04 |
| Payload grad | 52.95 ms | 480.03 ms | 9.06× | 2.5e-05 | 5.9e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.82 ms |
| `PayloadField` (BVH build) | 0.91 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 46.93 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.73 ms |


##### `bun_zipper_res2.ply`

#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.37 ms | 551.86 ms | **86.7×** | 4.4e-04 | 1.3e-03 |
| Payload forward (D=4) | 38.48 ms | 1.17 s | **30.4×** | 1.5e-04 | 4.4e-03 |
| Query grad (scalar) | 17.61 ms | 750.40 ms | **42.6×** | 8.0e-03 | 1.4e-04 |
| Query grad (payload) | 89.73 ms | 2.07 s | **23.1×** | 8.5e-03 | 1.3e-04 |
| Geometry grad (scalar) | 28.38 ms | 326.98 ms | **11.5×** | 1.5e+01 | 4.5e-03 |
| Geometry grad (payload) | 8.19 ms | 657.86 ms | **80.3×** | 1.5e+00 | 2.2e-04 |
| Payload grad | 30.09 ms | 410.74 ms | **13.6×** | 7.7e-05 | 4.1e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.73 ms |
| `PayloadField` (BVH build) | 0.76 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 29.57 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.45 ms |


##### `bun_zipper_res3.ply`

#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 4.69 ms | 220.12 ms | **46.9×** | 4.5e-04 | 1.3e-03 |
| Payload forward (D=4) | 28.85 ms | 372.03 ms | **12.9×** | 2.0e-04 | 2.6e-03 |
| Query grad (scalar) | 12.42 ms | 268.62 ms | **21.6×** | 4.8e-03 | 3.3e-05 |
| Query grad (payload) | 62.21 ms | 590.09 ms | 9.49× | 5.8e-03 | 2.9e-05 |
| Geometry grad (scalar) | 18.93 ms | 312.89 ms | **16.5×** | 9.7e+00 | 2.4e-03 |
| Geometry grad (payload) | 9.50 ms | 643.89 ms | **67.7×** | 1.6e+00 | 2.1e-04 |
| Payload grad | 15.41 ms | 394.73 ms | **25.6×** | 1.9e-04 | 2.4e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.73 ms |
| `PayloadField` (BVH build) | 0.71 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 20.95 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 12.32 ms |


##### `bun_zipper_res4.ply`

#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 3.39 ms | 161.99 ms | **47.8×** | 3.7e-04 | 1.0e-03 |
| Payload forward (D=4) | 19.60 ms | 206.18 ms | **10.5×** | 2.0e-04 | 1.8e-03 |
| Query grad (scalar) | 7.03 ms | 179.78 ms | **25.6×** | 2.2e-03 | 1.5e-05 |
| Query grad (payload) | 33.12 ms | 257.57 ms | 7.78× | 4.3e-03 | 6.7e-06 |
| Geometry grad (scalar) | 14.88 ms | 320.12 ms | **21.5×** | 4.8e+00 | 1.3e-03 |
| Geometry grad (payload) | 14.46 ms | 661.01 ms | **45.7×** | 1.6e+00 | 1.3e-04 |
| Payload grad | 6.47 ms | 423.94 ms | **65.6×** | 4.2e-04 | 1.5e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.72 ms |
| `PayloadField` (BVH build) | 0.72 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 16.88 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 17.15 ms |


##### `dragon_vrip.ply`

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.36 ms | 21.25 s | **2,271×** | 3.8e-04 | 2.0e-03 |
| Payload forward (D=4) | 46.96 ms | 54.08 s | **1,152×** | 5.1e-05 | 1.1e-02 |
| Query grad (scalar) | 28.69 ms | 31.31 s | **1,091×** | 1.5e-02 | 5.9e-04 |
| Query grad (payload) | 120.28 ms | 103.09 s | **857×** | 1.5e-02 | 2.5e-03 |
| Geometry grad (scalar) | 36.59 ms | 3.27 s | **89.3×** | 1.7e+01 | 9.3e-03 |
| Geometry grad (payload) | 38.36 ms | 7.93 s | **207×** | 9.0e-01 | 2.4e-04 |
| Payload grad | 66.75 ms | 3.13 s | **46.8×** | 3.5e-06 | 1.0e-02 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.57 ms |
| `PayloadField` (BVH build) | 2.18 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 38.19 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 39.80 ms |


##### `dragon_vrip_res2.ply`

#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.91 ms | 5.05 s | **730×** | 3.8e-04 | 2.0e-03 |
| Payload forward (D=4) | 38.61 ms | 12.68 s | **329×** | 7.0e-05 | 8.7e-03 |
| Query grad (scalar) | 21.58 ms | 7.38 s | **342×** | 1.1e-02 | 4.5e-04 |
| Query grad (payload) | 98.65 ms | 23.98 s | **243×** | 1.3e-02 | 1.2e-03 |
| Geometry grad (scalar) | 27.04 ms | 973.37 ms | **36.0×** | 1.8e+01 | 9.7e-03 |
| Geometry grad (payload) | 12.25 ms | 2.12 s | **173×** | 9.1e-01 | 2.3e-04 |
| Payload grad | 48.75 ms | 965.34 ms | **19.8×** | 1.0e-05 | 8.9e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.80 ms |
| `PayloadField` (BVH build) | 1.53 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 29.63 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 13.66 ms |


##### `dragon_vrip_res3.ply`

#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.24 ms | 1.33 s | **214×** | 4.1e-04 | 2.2e-03 |
| Payload forward (D=4) | 33.49 ms | 3.12 s | **93.1×** | 1.0e-04 | 6.7e-03 |
| Query grad (scalar) | 18.89 ms | 1.85 s | **98.0×** | 8.6e-03 | 3.2e-04 |
| Query grad (payload) | 84.45 ms | 5.82 s | **68.9×** | 8.9e-03 | 4.0e-04 |
| Geometry grad (scalar) | 33.92 ms | 423.89 ms | **12.5×** | 1.3e+01 | 7.3e-03 |
| Geometry grad (payload) | 7.39 ms | 783.37 ms | **106×** | 9.2e-01 | 2.3e-04 |
| Payload grad | 35.86 ms | 461.59 ms | **12.9×** | 3.1e-05 | 6.7e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.81 ms |
| `PayloadField` (BVH build) | 0.87 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 34.95 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.09 ms |


##### `dragon_vrip_res4.ply`

#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 4.55 ms | 397.26 ms | **87.3×** | 4.1e-04 | 2.1e-03 |
| Payload forward (D=4) | 25.11 ms | 818.66 ms | **32.6×** | 1.5e-04 | 5.2e-03 |
| Query grad (scalar) | 12.74 ms | 549.80 ms | **43.2×** | 6.5e-03 | 2.0e-04 |
| Query grad (payload) | 61.01 ms | 1.44 s | **23.6×** | 6.6e-03 | 1.7e-04 |
| Geometry grad (scalar) | 21.86 ms | 309.96 ms | **14.2×** | 9.7e+00 | 5.1e-03 |
| Geometry grad (payload) | 7.80 ms | 649.42 ms | **83.3×** | 9.4e-01 | 2.4e-04 |
| Payload grad | 20.37 ms | 399.84 ms | **19.6×** | 9.7e-05 | 5.2e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.70 ms |
| `PayloadField` (BVH build) | 0.77 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 24.08 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.22 ms |


##### `drill_shaft_vrip.ply`

#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.54 ms | 221.95 ms | **144×** | 1.3e-04 | 4.2e-02 |
| Payload forward (D=4) | 2.86 ms | 373.51 ms | **131×** | 3.9e-05 | 9.1e-03 |
| Query grad (scalar) | 2.04 ms | 268.03 ms | **132×** | 3.3e-02 | 7.3e-03 |
| Query grad (payload) | 5.06 ms | 584.10 ms | **115×** | 2.5e-02 | 1.4e-03 |
| Geometry grad (scalar) | 13.31 ms | 312.69 ms | **23.5×** | 7.5e+02 | 1.0e-02 |
| Geometry grad (payload) | 5.06 ms | 654.46 ms | **129×** | 4.9e+01 | 3.5e-04 |
| Payload grad | 6.05 ms | 406.82 ms | **67.2×** | 4.0e-05 | 9.5e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.71 ms |
| `PayloadField` (BVH build) | 0.71 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 15.37 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 7.36 ms |


##### `drill_shaft_zip.ply`

#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.56 ms | 162.34 ms | **104×** | 1.4e-04 | 4.4e-03 |
| Payload forward (D=4) | 3.12 ms | 214.07 ms | **68.6×** | 7.0e-05 | 6.0e-03 |
| Query grad (scalar) | 2.15 ms | 174.86 ms | **81.3×** | 2.1e-02 | 2.5e-04 |
| Query grad (payload) | 6.19 ms | 285.11 ms | **46.1×** | 2.6e-02 | 1.2e-04 |
| Geometry grad (scalar) | 12.17 ms | 335.73 ms | **27.6×** | 5.3e+02 | 3.9e-03 |
| Geometry grad (payload) | 6.33 ms | 639.65 ms | **101×** | 4.7e+01 | 1.8e-04 |
| Payload grad | 5.47 ms | 400.76 ms | **73.3×** | 1.4e-04 | 7.3e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.62 ms |
| `PayloadField` (BVH build) | 0.66 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 13.92 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 8.72 ms |


##### `happy_vrip.ply`

#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.85 ms | 26.71 s | **3,402×** | 3.1e-04 | 1.9e-03 |
| Payload forward (D=4) | 33.59 ms | 67.25 s | **2,002×** | 4.6e-05 | 1.1e-02 |
| Query grad (scalar) | 21.42 ms | 39.08 s | **1,824×** | 1.8e-02 | 6.7e-04 |
| Query grad (payload) | 87.93 ms | 128.10 s | **1,457×** | 1.6e-02 | 3.4e-03 |
| Geometry grad (scalar) | 29.70 ms | 4.07 s | **137×** | 1.8e+01 | 7.5e-03 |
| Geometry grad (payload) | 47.52 ms | 10.08 s | **212×** | 9.3e-01 | 2.1e-04 |
| Payload grad | 46.69 ms | 3.86 s | **82.6×** | 2.8e-06 | 1.0e-02 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.70 ms |
| `PayloadField` (BVH build) | 2.38 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 29.63 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 49.18 ms |


##### `happy_vrip_res2.ply`

#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.04 ms | 7.25 s | **1,202×** | 3.2e-04 | 1.9e-03 |
| Payload forward (D=4) | 26.57 ms | 18.22 s | **686×** | 5.7e-05 | 1.0e-02 |
| Query grad (scalar) | 17.20 ms | 10.61 s | **617×** | 1.3e-02 | 5.2e-04 |
| Query grad (payload) | 71.47 ms | 34.65 s | **485×** | 1.3e-02 | 2.0e-03 |
| Geometry grad (scalar) | 19.33 ms | 1.21 s | **62.7×** | 2.2e+01 | 8.9e-03 |
| Geometry grad (payload) | 14.79 ms | 2.67 s | **180×** | 9.3e-01 | 2.2e-04 |
| Payload grad | 34.10 ms | 1.15 s | **33.6×** | 6.8e-06 | 9.8e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.41 ms |
| `PayloadField` (BVH build) | 1.51 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 21.61 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 17.16 ms |


##### `happy_vrip_res3.ply`

#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 4.83 ms | 1.76 s | **365×** | 3.1e-04 | 1.9e-03 |
| Payload forward (D=4) | 22.70 ms | 4.29 s | **189×** | 8.0e-05 | 7.1e-03 |
| Query grad (scalar) | 13.52 ms | 2.53 s | **187×** | 1.0e-02 | 3.7e-04 |
| Query grad (payload) | 59.34 ms | 8.05 s | **136×** | 9.6e-03 | 6.4e-04 |
| Geometry grad (scalar) | 29.45 ms | 518.14 ms | **17.6×** | 1.7e+01 | 7.2e-03 |
| Geometry grad (payload) | 7.57 ms | 1.06 s | **140×** | 9.3e-01 | 2.2e-04 |
| Payload grad | 24.62 ms | 486.88 ms | **19.8×** | 2.1e-05 | 7.2e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.78 ms |
| `PayloadField` (BVH build) | 0.84 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 30.96 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.57 ms |


##### `happy_vrip_res4.ply`

#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 3.78 ms | 529.33 ms | **140×** | 3.5e-04 | 2.1e-03 |
| Payload forward (D=4) | 17.77 ms | 1.11 s | **62.3×** | 1.2e-04 | 5.1e-03 |
| Query grad (scalar) | 10.01 ms | 701.28 ms | **70.1×** | 7.4e-03 | 2.9e-04 |
| Query grad (payload) | 46.17 ms | 1.98 s | **42.8×** | 7.7e-03 | 1.9e-04 |
| Geometry grad (scalar) | 19.23 ms | 318.84 ms | **16.6×** | 1.2e+01 | 5.7e-03 |
| Geometry grad (payload) | 7.16 ms | 656.04 ms | **91.6×** | 9.4e-01 | 2.0e-04 |
| Payload grad | 16.43 ms | 407.33 ms | **24.8×** | 6.4e-05 | 5.5e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.75 ms |
| `PayloadField` (BVH build) | 0.80 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 21.36 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.82 ms |


##### `lucy.ply`

#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-harmonic-5`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_RANK=5`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 22.85 ms | 682.89 s | **29,885×** | 2.4e-04 | 2.2e-03 |
| Payload forward (D=4) | 75.84 ms | 2486.99 s | **32,793×** | 2.2e-05 | 1.8e-02 |
| Query grad (scalar) | 37.81 ms | 1009.85 s | **26,709×** | 1.0e-06 | 5.7e-04 |
| Query grad (payload) | 137.64 ms | 4049.85 s | **29,424×** | 4.2e-07 | 4.4e-03 |
| Geometry grad (scalar) | 137.18 ms | 109.10 s | **795×** | 2.5e-07 | 8.8e-03 |
| Geometry grad (payload) | 1.11 s | 246.85 s | **222×** | 1.3e-08 | 1.8e-04 |
| Payload grad | 151.16 ms | 96.15 s | **636×** | 2.7e-07 | 1.3e-02 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 29.86 ms |
| `PayloadField` (BVH build) | 42.98 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 142.85 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 1.11 s |


##### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **1,026×** | **489×** | **41.9×** | **23.1×** | 1.0e-02 | 295.27 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | **221×** | **92.7×** | **11.1×** | 9.06× | 6.4e-03 | 303.18 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | **86.7×** | **30.4×** | **11.5×** | **13.6×** | 4.5e-03 | 218.86 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | **46.9×** | **12.9×** | **16.5×** | **25.6×** | 2.6e-03 | 152.00 ms |
| `bun_zipper_res4.ply` | 948 | 453 | **47.8×** | **10.5×** | **21.5×** | **65.6×** | 1.8e-03 | 98.96 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | **2,271×** | **1,152×** | **89.3×** | **46.8×** | 1.1e-02 | 347.00 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | **730×** | **329×** | **36.0×** | **19.8×** | 9.7e-03 | 253.78 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | **214×** | **93.1×** | **12.5×** | **12.9×** | 7.3e-03 | 220.24 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | **87.3×** | **32.6×** | **14.2×** | **19.6×** | 5.2e-03 | 153.45 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | **144×** | **131×** | **23.5×** | **67.2×** | 4.2e-02 | 35.92 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | **104×** | **68.6×** | **27.6×** | **73.3×** | 7.3e-03 | 36.99 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | **3,402×** | **2,002×** | **137×** | **82.6×** | 1.1e-02 | 274.70 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | **1,202×** | **686×** | **62.7×** | **33.6×** | 1.0e-02 | 189.50 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | **365×** | **189×** | **17.6×** | **19.8×** | 7.2e-03 | 162.03 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | **140×** | **62.3×** | **16.6×** | **24.8×** | 5.7e-03 | 120.54 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | **29,885×** | **32,793×** | **795×** | **636×** | 1.8e-02 | 1.67 s |

### Point cloud · D = 4

#### Adjoint variant: `twostage-cartesian-3`

Two-stage adjoint; Cartesian order-3 rows; harmonic-rank overrides removed.

##### `Armadillo.ply`

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.26 ms | 8.48 s | **1,027×** | 3.1e-04 | 1.5e-03 |
| Payload forward (D=4) | 43.88 ms | 21.47 s | **489×** | 4.8e-05 | 9.5e-03 |
| Query grad (scalar) | 24.94 ms | 12.43 s | **498×** | 1.6e-05 | 4.2e-04 |
| Query grad (payload) | 109.86 ms | 40.83 s | **372×** | 1.9e-05 | 1.6e-03 |
| Geometry grad (scalar) | 34.24 ms | 1.43 s | **41.7×** | 3.3e-05 | 1.0e-02 |
| Geometry grad (payload) | 16.41 ms | 3.20 s | **195×** | 1.6e-06 | 2.1e-04 |
| Payload grad | 57.79 ms | 1.32 s | **22.9×** | 5.5e-06 | 9.2e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.89 ms |
| `PayloadField` (BVH build) | 1.00 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 36.33 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 18.55 ms |


##### `bun_zipper.ply`

#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.29 ms | 1.81 s | **218×** | 4.0e-04 | 1.2e-03 |
| Payload forward (D=4) | 47.79 ms | 4.42 s | **92.4×** | 1.0e-04 | 6.0e-03 |
| Query grad (scalar) | 24.93 ms | 2.60 s | **104×** | 1.1e-02 | 2.6e-04 |
| Query grad (payload) | 115.57 ms | 8.31 s | **71.9×** | 1.1e-02 | 3.9e-04 |
| Geometry grad (scalar) | 45.15 ms | 505.72 ms | **11.2×** | 2.1e+01 | 6.4e-03 |
| Geometry grad (payload) | 7.93 ms | 1.06 s | **134×** | 1.5e+00 | 2.2e-04 |
| Payload grad | 52.87 ms | 481.31 ms | 9.10× | 2.5e-05 | 5.9e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.76 ms |
| `PayloadField` (BVH build) | 0.83 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 46.77 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.58 ms |


##### `bun_zipper_res2.ply`

#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.38 ms | 543.76 ms | **85.3×** | 4.4e-04 | 1.3e-03 |
| Payload forward (D=4) | 38.44 ms | 1.16 s | **30.3×** | 1.5e-04 | 4.4e-03 |
| Query grad (scalar) | 18.12 ms | 725.41 ms | **40.0×** | 8.0e-03 | 1.4e-04 |
| Query grad (payload) | 89.54 ms | 2.06 s | **23.0×** | 8.5e-03 | 1.3e-04 |
| Geometry grad (scalar) | 27.83 ms | 321.72 ms | **11.6×** | 1.5e+01 | 4.5e-03 |
| Geometry grad (payload) | 8.21 ms | 659.76 ms | **80.4×** | 1.5e+00 | 2.2e-04 |
| Payload grad | 30.09 ms | 413.49 ms | **13.7×** | 7.7e-05 | 4.1e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.81 ms |
| `PayloadField` (BVH build) | 0.89 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 30.00 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.66 ms |


##### `bun_zipper_res3.ply`

#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 4.69 ms | 223.26 ms | **47.6×** | 4.5e-04 | 1.3e-03 |
| Payload forward (D=4) | 28.79 ms | 384.77 ms | **13.4×** | 2.0e-04 | 2.6e-03 |
| Query grad (scalar) | 12.38 ms | 261.78 ms | **21.1×** | 4.8e-03 | 3.3e-05 |
| Query grad (payload) | 62.22 ms | 587.58 ms | 9.44× | 5.8e-03 | 2.9e-05 |
| Geometry grad (scalar) | 18.89 ms | 307.33 ms | **16.3×** | 9.7e+00 | 2.4e-03 |
| Geometry grad (payload) | 9.99 ms | 641.50 ms | **64.2×** | 1.6e+00 | 2.1e-04 |
| Payload grad | 15.41 ms | 396.98 ms | **25.8×** | 1.9e-04 | 2.4e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.75 ms |
| `PayloadField` (BVH build) | 0.87 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 20.88 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 11.88 ms |


##### `bun_zipper_res4.ply`

#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 3.35 ms | 173.89 ms | **51.9×** | 3.7e-04 | 1.0e-03 |
| Payload forward (D=4) | 19.55 ms | 188.17 ms | 9.62× | 2.0e-04 | 1.8e-03 |
| Query grad (scalar) | 7.03 ms | 158.94 ms | **22.6×** | 2.2e-03 | 1.5e-05 |
| Query grad (payload) | 33.04 ms | 236.54 ms | 7.16× | 4.3e-03 | 6.7e-06 |
| Geometry grad (scalar) | 14.50 ms | 309.65 ms | **21.4×** | 4.8e+00 | 1.3e-03 |
| Geometry grad (payload) | 14.05 ms | 638.90 ms | **45.5×** | 1.6e+00 | 1.3e-04 |
| Payload grad | 6.38 ms | 401.09 ms | **62.9×** | 4.2e-04 | 1.5e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.68 ms |
| `PayloadField` (BVH build) | 0.64 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 16.40 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 16.90 ms |


##### `dragon_vrip.ply`

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.34 ms | 21.27 s | **2,276×** | 3.8e-04 | 2.0e-03 |
| Payload forward (D=4) | 46.74 ms | 54.10 s | **1,157×** | 5.1e-05 | 1.1e-02 |
| Query grad (scalar) | 28.88 ms | 31.34 s | **1,085×** | 1.5e-02 | 5.9e-04 |
| Query grad (payload) | 120.02 ms | 103.09 s | **859×** | 1.5e-02 | 2.5e-03 |
| Geometry grad (scalar) | 37.34 ms | 3.29 s | **88.2×** | 1.7e+01 | 9.3e-03 |
| Geometry grad (payload) | 38.65 ms | 7.52 s | **195×** | 9.0e-01 | 2.4e-04 |
| Payload grad | 66.85 ms | 3.13 s | **46.9×** | 3.5e-06 | 1.0e-02 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.65 ms |
| `PayloadField` (BVH build) | 2.22 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 38.17 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 39.83 ms |


##### `dragon_vrip_res2.ply`

#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.98 ms | 5.04 s | **723×** | 3.8e-04 | 2.0e-03 |
| Payload forward (D=4) | 38.64 ms | 12.67 s | **328×** | 7.0e-05 | 8.7e-03 |
| Query grad (scalar) | 22.40 ms | 7.37 s | **329×** | 1.1e-02 | 4.5e-04 |
| Query grad (payload) | 98.78 ms | 24.06 s | **244×** | 1.3e-02 | 1.2e-03 |
| Geometry grad (scalar) | 26.73 ms | 970.19 ms | **36.3×** | 1.8e+01 | 9.7e-03 |
| Geometry grad (payload) | 12.30 ms | 2.13 s | **173×** | 9.1e-01 | 2.3e-04 |
| Payload grad | 48.48 ms | 1.00 s | **20.7×** | 1.0e-05 | 8.9e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.82 ms |
| `PayloadField` (BVH build) | 1.42 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 30.98 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 13.49 ms |


##### `dragon_vrip_res3.ply`

#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.21 ms | 1.29 s | **208×** | 4.1e-04 | 2.2e-03 |
| Payload forward (D=4) | 33.57 ms | 3.10 s | **92.2×** | 1.0e-04 | 6.7e-03 |
| Query grad (scalar) | 17.76 ms | 1.83 s | **103×** | 8.6e-03 | 3.2e-04 |
| Query grad (payload) | 84.46 ms | 5.78 s | **68.4×** | 8.9e-03 | 4.0e-04 |
| Geometry grad (scalar) | 33.24 ms | 396.84 ms | **11.9×** | 1.3e+01 | 7.3e-03 |
| Geometry grad (payload) | 7.67 ms | 738.69 ms | **96.4×** | 9.2e-01 | 2.3e-04 |
| Payload grad | 35.85 ms | 427.94 ms | **11.9×** | 3.1e-05 | 6.7e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.78 ms |
| `PayloadField` (BVH build) | 0.83 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 35.18 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.49 ms |


##### `dragon_vrip_res4.ply`

#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 4.59 ms | 395.11 ms | **86.0×** | 4.1e-04 | 2.1e-03 |
| Payload forward (D=4) | 25.11 ms | 831.84 ms | **33.1×** | 1.5e-04 | 5.2e-03 |
| Query grad (scalar) | 12.50 ms | 521.79 ms | **41.8×** | 6.5e-03 | 2.0e-04 |
| Query grad (payload) | 60.99 ms | 1.44 s | **23.6×** | 6.6e-03 | 1.7e-04 |
| Geometry grad (scalar) | 21.82 ms | 310.17 ms | **14.2×** | 9.7e+00 | 5.1e-03 |
| Geometry grad (payload) | 7.67 ms | 646.04 ms | **84.2×** | 9.4e-01 | 2.4e-04 |
| Payload grad | 20.25 ms | 397.84 ms | **19.6×** | 9.7e-05 | 5.2e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.72 ms |
| `PayloadField` (BVH build) | 0.78 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 23.77 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.17 ms |


##### `drill_shaft_vrip.ply`

#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.55 ms | 218.44 ms | **141×** | 1.3e-04 | 4.2e-02 |
| Payload forward (D=4) | 2.87 ms | 366.26 ms | **128×** | 3.9e-05 | 9.1e-03 |
| Query grad (scalar) | 2.05 ms | 264.97 ms | **129×** | 3.3e-02 | 7.3e-03 |
| Query grad (payload) | 5.07 ms | 600.26 ms | **118×** | 2.5e-02 | 1.4e-03 |
| Geometry grad (scalar) | 13.32 ms | 310.69 ms | **23.3×** | 7.5e+02 | 1.0e-02 |
| Geometry grad (payload) | 5.00 ms | 649.40 ms | **130×** | 4.9e+01 | 3.5e-04 |
| Payload grad | 6.08 ms | 402.09 ms | **66.1×** | 4.0e-05 | 9.5e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.70 ms |
| `PayloadField` (BVH build) | 0.74 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 15.28 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 7.51 ms |


##### `drill_shaft_zip.ply`

#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.53 ms | 159.90 ms | **104×** | 1.4e-04 | 4.4e-03 |
| Payload forward (D=4) | 3.10 ms | 211.14 ms | **68.1×** | 7.0e-05 | 6.0e-03 |
| Query grad (scalar) | 2.32 ms | 169.47 ms | **73.1×** | 2.1e-02 | 2.5e-04 |
| Query grad (payload) | 6.22 ms | 292.74 ms | **47.1×** | 2.6e-02 | 1.2e-04 |
| Geometry grad (scalar) | 12.16 ms | 307.32 ms | **25.3×** | 5.3e+02 | 3.9e-03 |
| Geometry grad (payload) | 6.29 ms | 640.16 ms | **102×** | 4.7e+01 | 1.8e-04 |
| Payload grad | 5.39 ms | 396.07 ms | **73.5×** | 1.4e-04 | 7.3e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.67 ms |
| `PayloadField` (BVH build) | 0.77 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 13.91 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 8.73 ms |


##### `happy_vrip.ply`

#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.79 ms | 26.67 s | **3,425×** | 3.1e-04 | 1.9e-03 |
| Payload forward (D=4) | 33.37 ms | 67.25 s | **2,016×** | 4.6e-05 | 1.1e-02 |
| Query grad (scalar) | 22.29 ms | 39.11 s | **1,754×** | 1.8e-02 | 6.7e-04 |
| Query grad (payload) | 87.08 ms | 128.10 s | **1,471×** | 1.6e-02 | 3.4e-03 |
| Geometry grad (scalar) | 29.35 ms | 4.09 s | **139×** | 1.8e+01 | 7.5e-03 |
| Geometry grad (payload) | 46.03 ms | 10.03 s | **218×** | 9.3e-01 | 2.1e-04 |
| Payload grad | 46.39 ms | 3.85 s | **83.0×** | 2.8e-06 | 1.0e-02 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.69 ms |
| `PayloadField` (BVH build) | 2.32 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 29.89 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 48.88 ms |


##### `happy_vrip_res2.ply`

#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.05 ms | 7.27 s | **1,203×** | 3.2e-04 | 1.9e-03 |
| Payload forward (D=4) | 26.60 ms | 18.29 s | **688×** | 5.7e-05 | 1.0e-02 |
| Query grad (scalar) | 17.30 ms | 10.64 s | **615×** | 1.3e-02 | 5.2e-04 |
| Query grad (payload) | 71.33 ms | 34.80 s | **488×** | 1.3e-02 | 2.0e-03 |
| Geometry grad (scalar) | 19.33 ms | 1.22 s | **63.2×** | 2.2e+01 | 8.9e-03 |
| Geometry grad (payload) | 14.91 ms | 2.69 s | **180×** | 9.3e-01 | 2.2e-04 |
| Payload grad | 34.45 ms | 1.14 s | **33.1×** | 6.8e-06 | 9.8e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.41 ms |
| `PayloadField` (BVH build) | 1.56 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 21.65 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 17.01 ms |


##### `happy_vrip_res3.ply`

#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 4.85 ms | 1.78 s | **367×** | 3.1e-04 | 1.9e-03 |
| Payload forward (D=4) | 22.68 ms | 4.31 s | **190×** | 8.0e-05 | 7.1e-03 |
| Query grad (scalar) | 13.42 ms | 2.54 s | **189×** | 1.0e-02 | 3.7e-04 |
| Query grad (payload) | 59.30 ms | 8.08 s | **136×** | 9.6e-03 | 6.4e-04 |
| Geometry grad (scalar) | 29.35 ms | 513.83 ms | **17.5×** | 1.7e+01 | 7.2e-03 |
| Geometry grad (payload) | 7.34 ms | 1.07 s | **145×** | 9.3e-01 | 2.2e-04 |
| Payload grad | 24.42 ms | 491.57 ms | **20.1×** | 2.1e-05 | 7.2e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.78 ms |
| `PayloadField` (BVH build) | 0.86 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 31.90 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.77 ms |


##### `happy_vrip_res4.ply`

#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 3.80 ms | 530.55 ms | **139×** | 3.5e-04 | 2.1e-03 |
| Payload forward (D=4) | 17.84 ms | 1.13 s | **63.1×** | 1.2e-04 | 5.1e-03 |
| Query grad (scalar) | 10.02 ms | 708.94 ms | **70.7×** | 7.4e-03 | 2.9e-04 |
| Query grad (payload) | 46.06 ms | 2.00 s | **43.4×** | 7.7e-03 | 1.9e-04 |
| Geometry grad (scalar) | 19.36 ms | 341.21 ms | **17.6×** | 1.2e+01 | 5.7e-03 |
| Geometry grad (payload) | 7.16 ms | 662.52 ms | **92.5×** | 9.4e-01 | 2.0e-04 |
| Payload grad | 16.40 ms | 442.59 ms | **27.0×** | 6.4e-05 | 5.5e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.78 ms |
| `PayloadField` (BVH build) | 0.80 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 21.28 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.88 ms |


##### `lucy.ply`

#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage-cartesian-3`
- **Variant environment:** `WINDER_ADJOINT=twostage`, `WINDER_TS_DP_ORDER=3`
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 23.34 ms | 686.11 s | **29,402×** | 2.4e-04 | 2.2e-03 |
| Payload forward (D=4) | 74.48 ms | 2486.99 s | **33,392×** | 2.2e-05 | 1.8e-02 |
| Query grad (scalar) | 38.38 ms | 1009.82 s | **26,314×** | 1.0e-06 | 5.7e-04 |
| Query grad (payload) | 135.47 ms | 4050.13 s | **29,897×** | 4.2e-07 | 4.4e-03 |
| Geometry grad (scalar) | 139.44 ms | 108.96 s | **781×** | 2.5e-07 | 8.8e-03 |
| Geometry grad (payload) | 1.11 s | 246.59 s | **222×** | 1.3e-08 | 1.8e-04 |
| Payload grad | 152.92 ms | 95.86 s | **627×** | 2.7e-07 | 1.3e-02 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 29.21 ms |
| `PayloadField` (BVH build) | 42.12 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 143.74 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 1.11 s |


##### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **1,027×** | **489×** | **41.7×** | **22.9×** | 1.0e-02 | 295.38 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | **218×** | **92.4×** | **11.2×** | 9.10× | 6.4e-03 | 302.53 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | **85.3×** | **30.3×** | **11.6×** | **13.7×** | 4.5e-03 | 218.61 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | **47.6×** | **13.4×** | **16.3×** | **25.8×** | 2.6e-03 | 152.37 ms |
| `bun_zipper_res4.ply` | 948 | 453 | **51.9×** | 9.62× | **21.4×** | **62.9×** | 1.8e-03 | 97.91 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | **2,276×** | **1,157×** | **88.2×** | **46.9×** | 1.1e-02 | 347.83 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | **723×** | **328×** | **36.3×** | **20.7×** | 9.7e-03 | 254.31 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | **208×** | **92.2×** | **11.9×** | **11.9×** | 7.3e-03 | 218.76 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | **86.0×** | **33.1×** | **14.2×** | **19.6×** | 5.2e-03 | 152.93 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | **141×** | **128×** | **23.3×** | **66.1×** | 4.2e-02 | 35.94 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | **104×** | **68.1×** | **25.3×** | **73.5×** | 7.3e-03 | 37.02 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | **3,425×** | **2,016×** | **139×** | **83.0×** | 1.1e-02 | 272.29 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | **1,203×** | **688×** | **63.2×** | **33.1×** | 1.0e-02 | 189.98 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | **367×** | **190×** | **17.5×** | **20.1×** | 7.2e-03 | 161.35 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | **139×** | **63.1×** | **17.6×** | **27.0×** | 5.7e-03 | 120.65 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | **29,402×** | **33,392×** | **781×** | **627×** | 1.8e-02 | 1.67 s |

# Cross-variant comparisons at equal accuracy

### Armadillo.ply · Triangle mesh · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.3e-03 | 2.3e-03 | 10.59 ms | **4,179×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.3e-03 | 2.3e-03 | 10.55 ms | **4,191×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.3e-03 | 2.3e-03 | 10.55 ms | **4,199×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.7e-03 | 9.7e-03 | 31.56 ms | **1,730×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.7e-03 | 9.7e-03 | 31.59 ms | **1,729×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.7e-03 | 9.7e-03 | 31.78 ms | **1,720×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.4e-04 | 8.4e-04 | 24.76 ms | **2,165×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.4e-04 | 8.4e-04 | 25.40 ms | **2,111×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.4e-04 | 8.4e-04 | 24.21 ms | **2,214×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.8e-03 | 1.8e-03 | 72.40 ms | **1,106×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.8e-03 | 1.8e-03 | 72.55 ms | **1,104×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.8e-03 | 1.8e-03 | 72.23 ms | **1,109×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 75.58 ms | **91.4×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 75.96 ms | **91.8×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 75.56 ms | **91.5×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.4e-04 | 8.4e-04 | 69.30 ms | **126×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.4e-04 | 8.4e-04 | 69.48 ms | **127×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.4e-04 | 8.4e-04 | 70.25 ms | **125×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.6e-04 | 8.6e-04 | 29.60 ms | **141×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.6e-04 | 8.6e-04 | 29.43 ms | **144×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.6e-04 | 8.6e-04 | 29.50 ms | **142×** |

### Armadillo.ply · Triangle soup · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.3e-03 | 2.3e-03 | 10.59 ms | **4,164×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.3e-03 | 2.3e-03 | 10.70 ms | **4,123×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.3e-03 | 2.3e-03 | 10.78 ms | **4,092×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.7e-03 | 9.7e-03 | 31.79 ms | **1,715×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.7e-03 | 9.7e-03 | 31.81 ms | **1,714×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.7e-03 | 9.7e-03 | 32.15 ms | **1,696×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.4e-04 | 8.4e-04 | 25.45 ms | **2,102×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.4e-04 | 8.4e-04 | 25.51 ms | **2,097×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.4e-04 | 8.4e-04 | 24.59 ms | **2,177×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.8e-03 | 1.8e-03 | 72.51 ms | **1,104×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.8e-03 | 1.8e-03 | 72.60 ms | **1,101×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.8e-03 | 1.8e-03 | 72.91 ms | **1,097×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 75.47 ms | **86.2×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 75.35 ms | **86.5×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 75.60 ms | **86.4×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.3e-04 | 8.3e-04 | 69.10 ms | **121×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.3e-04 | 8.3e-04 | 70.50 ms | **119×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.3e-04 | 8.3e-04 | 68.99 ms | **121×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.6e-04 | 8.6e-04 | 28.89 ms | **131×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.6e-04 | 8.6e-04 | 28.86 ms | **132×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.6e-04 | 8.6e-04 | 28.93 ms | **132×** |

### Armadillo.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 8.23 ms | **1,030×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 8.26 ms | **1,027×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 8.31 ms | **1,026×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.5e-03 | 9.5e-03 | 43.84 ms | **490×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.5e-03 | 9.5e-03 | 43.88 ms | **489×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.5e-03 | 9.5e-03 | 43.87 ms | **489×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.2e-04 | 4.2e-04 | 25.57 ms | **488×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.2e-04 | 4.2e-04 | 24.94 ms | **498×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.2e-04 | 4.2e-04 | 23.86 ms | **522×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.6e-03 | 1.6e-03 | 110.07 ms | **371×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.6e-03 | 1.6e-03 | 109.86 ms | **372×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.6e-03 | 1.6e-03 | 110.52 ms | **369×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 19.13 ms | **75.3×** |
| `twostage-cartesian-3` | no | -1.0 | 1.0e-02 | 1.0e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 1.0e-02 | 1.0e-02 | — | — |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 16.38 ms | **195×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 16.41 ms | **195×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 16.47 ms | **194×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 16.20 ms | **83.3×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.2e-03 | 9.2e-03 | 57.79 ms | **22.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.2e-03 | 9.2e-03 | 57.86 ms | **23.1×** |

### bun_zipper.ply · Triangle mesh · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 12.09 ms | **749×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 12.36 ms | **733×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 12.10 ms | **749×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.6e-03 | 5.6e-03 | 37.00 ms | **301×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.6e-03 | 5.6e-03 | 37.23 ms | **300×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.6e-03 | 5.6e-03 | 37.10 ms | **300×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.0e-04 | 5.0e-04 | 29.23 ms | **374×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.0e-04 | 5.0e-04 | 29.94 ms | **365×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.0e-04 | 5.0e-04 | 29.35 ms | **372×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.3e-04 | 3.3e-04 | 85.66 ms | **190×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.3e-04 | 3.3e-04 | 85.70 ms | **190×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.3e-04 | 3.3e-04 | 85.85 ms | **189×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 27.20 ms | **87.4×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 25.79 ms | **92.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 27.25 ms | **87.7×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 24.75 ms | **119×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 24.82 ms | **120×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 24.79 ms | **121×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.2e-04 | 7.2e-04 | 11.13 ms | **118×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.2e-04 | 7.2e-04 | 11.10 ms | **121×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.2e-04 | 7.2e-04 | 11.29 ms | **117×** |

### bun_zipper.ply · Triangle soup · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 12.07 ms | **742×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 12.08 ms | **742×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 12.42 ms | **722×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.6e-03 | 5.6e-03 | 37.27 ms | **297×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.6e-03 | 5.6e-03 | 37.32 ms | **296×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.6e-03 | 5.6e-03 | 37.14 ms | **298×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.0e-04 | 5.0e-04 | 29.71 ms | **365×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.0e-04 | 5.0e-04 | 29.66 ms | **366×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.0e-04 | 5.0e-04 | 28.62 ms | **379×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.3e-04 | 3.3e-04 | 85.89 ms | **188×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.3e-04 | 3.3e-04 | 85.97 ms | **188×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.3e-04 | 3.3e-04 | 85.97 ms | **188×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.8e-04 | 3.8e-04 | 25.56 ms | **77.2×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.8e-04 | 3.8e-04 | 26.98 ms | **73.3×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.8e-04 | 3.8e-04 | 26.52 ms | **74.5×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 24.11 ms | **107×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 24.39 ms | **105×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 24.33 ms | **106×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.2e-04 | 7.2e-04 | 10.97 ms | **111×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.2e-04 | 7.2e-04 | 11.00 ms | **110×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.2e-04 | 7.2e-04 | 11.04 ms | **112×** |

### bun_zipper.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 8.35 ms | **219×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 8.29 ms | **218×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 8.29 ms | **221×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 6.0e-03 | 6.0e-03 | 47.85 ms | **92.7×** |
| `twostage-cartesian-3` | yes | -1.0 | 6.0e-03 | 6.0e-03 | 47.79 ms | **92.4×** |
| `twostage-harmonic-5` | yes | -1.0 | 6.0e-03 | 6.0e-03 | 47.84 ms | **92.7×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.6e-04 | 2.6e-04 | 23.85 ms | **110×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.6e-04 | 2.6e-04 | 24.93 ms | **104×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.6e-04 | 2.6e-04 | 24.96 ms | **105×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.9e-04 | 3.9e-04 | 115.97 ms | **71.9×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.9e-04 | 3.9e-04 | 115.57 ms | **71.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.9e-04 | 3.9e-04 | 115.83 ms | **72.0×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.1e-04 | 1.1e-04 | 7.52 ms | **71.0×** |
| `twostage-cartesian-3` | yes | -1.0 | 6.4e-03 | 6.4e-03 | 45.15 ms | **11.2×** |
| `twostage-harmonic-5` | yes | -1.0 | 6.4e-03 | 6.4e-03 | 45.64 ms | **11.1×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 8.29 ms | **127×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 7.93 ms | **134×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 7.66 ms | **138×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 6.66 ms | **73.3×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.9e-03 | 5.9e-03 | 52.87 ms | 9.10× |
| `twostage-harmonic-5` | yes | -1.0 | 5.9e-03 | 5.9e-03 | 52.95 ms | 9.06× |

### bun_zipper_res2.ply · Triangle mesh · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.8e-03 | 1.8e-03 | 10.86 ms | **211×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.8e-03 | 1.8e-03 | 10.93 ms | **215×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.8e-03 | 1.8e-03 | 11.00 ms | **209×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.3e-03 | 4.3e-03 | 32.47 ms | **85.9×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.3e-03 | 4.3e-03 | 32.44 ms | **87.3×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.3e-03 | 4.3e-03 | 32.50 ms | **86.2×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.4e-04 | 5.4e-04 | 26.27 ms | **104×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.4e-04 | 5.4e-04 | 26.13 ms | **106×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.4e-04 | 5.4e-04 | 24.97 ms | **110×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 74.83 ms | **53.3×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 74.76 ms | **53.6×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 74.93 ms | **53.8×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.6e-04 | 1.6e-04 | 23.16 ms | **41.2×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.6e-04 | 1.6e-04 | 22.30 ms | **44.5×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.6e-04 | 1.6e-04 | 22.20 ms | **44.0×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.8e-04 | 5.8e-04 | 22.29 ms | **56.7×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.8e-04 | 5.8e-04 | 21.35 ms | **61.0×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.8e-04 | 5.8e-04 | 21.16 ms | **62.4×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.6e-04 | 7.6e-04 | 8.59 ms | **105×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.6e-04 | 7.6e-04 | 8.62 ms | **112×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.6e-04 | 7.6e-04 | 8.59 ms | **108×** |

### bun_zipper_res2.ply · Triangle soup · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.8e-03 | 1.8e-03 | 10.90 ms | **202×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.8e-03 | 1.8e-03 | 10.90 ms | **202×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.8e-03 | 1.8e-03 | 11.00 ms | **200×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.3e-03 | 4.3e-03 | 32.47 ms | **83.1×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.3e-03 | 4.3e-03 | 32.53 ms | **83.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.3e-03 | 4.3e-03 | 32.51 ms | **82.8×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.4e-04 | 5.4e-04 | 25.25 ms | **105×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.4e-04 | 5.4e-04 | 26.34 ms | **101×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.4e-04 | 5.4e-04 | 25.38 ms | **104×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 74.89 ms | **52.0×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 74.83 ms | **52.3×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 74.87 ms | **52.0×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.6e-04 | 3.6e-04 | 22.03 ms | **38.8×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.6e-04 | 3.6e-04 | 20.86 ms | **40.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.6e-04 | 3.6e-04 | 23.67 ms | **36.3×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 21.53 ms | **53.8×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 20.92 ms | **55.4×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 22.68 ms | **51.2×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.6e-04 | 7.6e-04 | 8.44 ms | **95.7×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.6e-04 | 7.6e-04 | 8.33 ms | **96.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.6e-04 | 7.6e-04 | 8.54 ms | **94.9×** |

### bun_zipper_res2.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.3e-03 | 1.3e-03 | 6.34 ms | **82.3×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.3e-03 | 1.3e-03 | 6.38 ms | **85.3×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.3e-03 | 1.3e-03 | 6.37 ms | **86.7×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.4e-03 | 4.4e-03 | 38.47 ms | **29.9×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.4e-03 | 4.4e-03 | 38.44 ms | **30.3×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.4e-03 | 4.4e-03 | 38.48 ms | **30.4×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.4e-04 | 1.4e-04 | 17.60 ms | **40.0×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.4e-04 | 1.4e-04 | 18.12 ms | **40.0×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.4e-04 | 1.4e-04 | 17.61 ms | **42.6×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 89.65 ms | **22.8×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 89.54 ms | **23.0×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 89.73 ms | **23.1×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.7e-05 | 9.7e-05 | 4.09 ms | **74.7×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.5e-03 | 4.5e-03 | 27.83 ms | **11.6×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.5e-03 | 4.5e-03 | 28.38 ms | **11.5×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 8.03 ms | **79.9×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 8.21 ms | **80.4×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 8.19 ms | **80.3×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 4.27 ms | **93.1×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.1e-03 | 4.1e-03 | 30.09 ms | **13.7×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.1e-03 | 4.1e-03 | 30.09 ms | **13.6×** |

### bun_zipper_res3.ply · Triangle mesh · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 9.36 ms | **76.8×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 9.35 ms | **77.0×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 9.33 ms | **77.4×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 27.01 ms | **30.8×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 27.01 ms | **31.1×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 26.98 ms | **31.2×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 20.60 ms | **39.9×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 20.86 ms | **39.5×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 20.10 ms | **40.9×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 58.93 ms | **19.0×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 58.97 ms | **19.0×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 58.95 ms | **19.1×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.5e-04 | 7.5e-04 | 30.02 ms | **31.7×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.5e-04 | 7.5e-04 | 29.72 ms | **32.5×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.5e-04 | 7.5e-04 | 31.02 ms | **30.7×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 6.2e-04 | 6.2e-04 | 25.75 ms | **48.8×** |
| `twostage-cartesian-3` | yes | -1.0 | 6.2e-04 | 6.2e-04 | 27.85 ms | **45.2×** |
| `twostage-harmonic-5` | yes | -1.0 | 6.2e-04 | 6.2e-04 | 27.15 ms | **46.3×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.9e-06 | 3.9e-06 | 6.98 ms | **130×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.9e-06 | 3.9e-06 | 6.84 ms | **132×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.9e-06 | 3.9e-06 | 7.16 ms | **126×** |

### bun_zipper_res3.ply · Triangle soup · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 9.39 ms | **68.5×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 9.34 ms | **66.0×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 9.37 ms | **67.8×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 27.00 ms | **27.5×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 27.05 ms | **27.1×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 27.11 ms | **27.7×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 20.36 ms | **35.3×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 20.04 ms | **36.1×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 19.99 ms | **36.5×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 59.07 ms | **17.6×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 59.02 ms | **17.2×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 58.96 ms | **17.5×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.2e-04 | 3.2e-04 | 26.12 ms | **32.6×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.2e-04 | 3.2e-04 | 25.82 ms | **33.1×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.2e-04 | 3.2e-04 | 24.50 ms | **36.0×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 30.03 ms | **38.5×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 30.63 ms | **37.8×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 30.02 ms | **39.5×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.9e-06 | 3.9e-06 | 6.82 ms | **119×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.9e-06 | 3.9e-06 | 6.85 ms | **118×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.9e-06 | 3.9e-06 | 7.08 ms | **116×** |

### bun_zipper_res3.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.3e-03 | 1.3e-03 | 4.73 ms | **46.3×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.3e-03 | 1.3e-03 | 4.69 ms | **47.6×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.3e-03 | 1.3e-03 | 4.69 ms | **46.9×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.6e-03 | 2.6e-03 | 28.91 ms | **12.6×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.6e-03 | 2.6e-03 | 28.79 ms | **13.4×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.6e-03 | 2.6e-03 | 28.85 ms | **12.9×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.3e-05 | 3.3e-05 | 12.44 ms | **20.9×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.3e-05 | 3.3e-05 | 12.38 ms | **21.1×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.3e-05 | 3.3e-05 | 12.42 ms | **21.6×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.9e-05 | 2.9e-05 | 62.29 ms | 9.37× |
| `twostage-cartesian-3` | yes | -1.0 | 2.9e-05 | 2.9e-05 | 62.22 ms | 9.44× |
| `twostage-harmonic-5` | yes | -1.0 | 2.9e-05 | 2.9e-05 | 62.21 ms | 9.49× |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.4e-06 | 8.4e-06 | 3.93 ms | **78.6×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.4e-03 | 2.4e-03 | 18.89 ms | **16.3×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.4e-03 | 2.4e-03 | 18.93 ms | **16.5×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 9.80 ms | **68.1×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 9.99 ms | **64.2×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 9.50 ms | **67.7×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 6.0e-06 | 6.0e-06 | 5.04 ms | **80.6×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.4e-03 | 2.4e-03 | 15.41 ms | **25.8×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.4e-03 | 2.4e-03 | 15.41 ms | **25.6×** |

### bun_zipper_res4.ply · Triangle mesh · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 6.40 ms | **55.3×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 6.42 ms | **54.7×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 6.44 ms | **61.7×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.1e-03 | 2.1e-03 | 17.38 ms | **22.2×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.1e-03 | 2.1e-03 | 17.40 ms | **21.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.1e-03 | 2.1e-03 | 17.43 ms | **23.3×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.8e-04 | 3.8e-04 | 11.96 ms | **30.2×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.8e-04 | 3.8e-04 | 11.97 ms | **30.7×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.8e-04 | 3.8e-04 | 12.01 ms | **33.7×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.5e-05 | 7.5e-05 | 33.95 ms | **14.0×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.5e-05 | 7.5e-05 | 33.97 ms | **12.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.5e-05 | 7.5e-05 | 34.19 ms | **14.6×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.7e-04 | 5.7e-04 | 43.11 ms | **22.1×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.7e-04 | 5.7e-04 | 47.71 ms | **19.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.7e-04 | 5.7e-04 | 42.88 ms | **22.9×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.6e-04 | 5.6e-04 | 43.28 ms | **29.1×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.6e-04 | 5.6e-04 | 42.47 ms | **29.5×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.6e-04 | 5.6e-04 | 42.77 ms | **30.4×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.5e-06 | 2.5e-06 | 8.96 ms | **101×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.5e-06 | 2.5e-06 | 8.89 ms | **101×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.5e-06 | 2.5e-06 | 8.99 ms | **103×** |

### bun_zipper_res4.ply · Triangle soup · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 6.41 ms | **40.1×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 6.39 ms | **39.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 6.40 ms | **38.8×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.1e-03 | 2.1e-03 | 17.38 ms | **16.0×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.1e-03 | 2.1e-03 | 17.40 ms | **16.2×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.1e-03 | 2.1e-03 | 17.44 ms | **16.0×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.8e-04 | 3.8e-04 | 11.95 ms | **22.6×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.8e-04 | 3.8e-04 | 11.97 ms | **22.6×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.8e-04 | 3.8e-04 | 12.03 ms | **22.2×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.5e-05 | 7.5e-05 | 33.94 ms | **10.2×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.5e-05 | 7.5e-05 | 33.93 ms | **10.2×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.5e-05 | 7.5e-05 | 33.94 ms | **10.2×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.8e-04 | 2.8e-04 | 44.18 ms | **19.2×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.8e-04 | 2.8e-04 | 44.53 ms | **19.2×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.8e-04 | 2.8e-04 | 45.06 ms | **18.9×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.7e-04 | 5.7e-04 | 41.72 ms | **27.7×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.7e-04 | 5.7e-04 | 41.27 ms | **28.0×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.7e-04 | 5.7e-04 | 41.08 ms | **28.1×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.5e-06 | 2.5e-06 | 8.95 ms | **90.0×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.5e-06 | 2.5e-06 | 8.90 ms | **90.3×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.5e-06 | 2.5e-06 | 8.93 ms | **90.8×** |

### bun_zipper_res4.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.0e-03 | 1.0e-03 | 3.40 ms | **45.8×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.0e-03 | 1.0e-03 | 3.35 ms | **51.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.0e-03 | 1.0e-03 | 3.39 ms | **47.8×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.8e-03 | 1.8e-03 | 19.62 ms | 9.58× |
| `twostage-cartesian-3` | yes | -1.0 | 1.8e-03 | 1.8e-03 | 19.55 ms | 9.62× |
| `twostage-harmonic-5` | yes | -1.0 | 1.8e-03 | 1.8e-03 | 19.60 ms | **10.5×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.5e-05 | 1.5e-05 | 7.28 ms | **22.8×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.5e-05 | 1.5e-05 | 7.03 ms | **22.6×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.5e-05 | 1.5e-05 | 7.03 ms | **25.6×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 6.7e-06 | 6.7e-06 | 32.99 ms | 7.58× |
| `twostage-cartesian-3` | yes | -1.0 | 6.7e-06 | 6.7e-06 | 33.04 ms | 7.16× |
| `twostage-harmonic-5` | yes | -1.0 | 6.7e-06 | 6.7e-06 | 33.12 ms | 7.78× |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 6.2e-06 | 6.2e-06 | 3.89 ms | **85.7×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.3e-03 | 1.3e-03 | 14.50 ms | **21.4×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.3e-03 | 1.3e-03 | 14.88 ms | **21.5×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 14.11 ms | **48.1×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 14.05 ms | **45.5×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 14.46 ms | **45.7×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.7e-06 | 8.7e-06 | 5.67 ms | **73.1×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 6.38 ms | **62.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 6.47 ms | **65.6×** |

### dragon_vrip.ply · Triangle mesh · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.2e-03 | 3.2e-03 | 11.77 ms | **9,459×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.2e-03 | 3.2e-03 | 11.70 ms | **9,567×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.2e-03 | 3.2e-03 | 11.68 ms | **9,558×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.5e-03 | 9.5e-03 | 33.19 ms | **4,145×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.5e-03 | 9.5e-03 | 33.21 ms | **4,140×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.5e-03 | 9.5e-03 | 33.29 ms | **4,147×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.7e-04 | 9.7e-04 | 26.70 ms | **5,055×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.7e-04 | 9.7e-04 | 27.27 ms | **4,950×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.7e-04 | 9.7e-04 | 27.66 ms | **4,894×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.6e-03 | 2.6e-03 | 76.25 ms | **2,645×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.6e-03 | 2.6e-03 | 76.16 ms | **2,648×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.6e-03 | 2.6e-03 | 76.20 ms | **2,656×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 181.48 ms | **91.1×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 182.12 ms | **91.3×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 181.54 ms | **91.0×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.8e-04 | 9.8e-04 | 167.71 ms | **126×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.8e-04 | 9.8e-04 | 168.31 ms | **125×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.8e-04 | 9.8e-04 | 167.61 ms | **126×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.0e-03 | 1.0e-03 | 67.45 ms | **140×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.0e-03 | 1.0e-03 | 67.51 ms | **141×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.0e-03 | 1.0e-03 | 67.35 ms | **141×** |

### dragon_vrip.ply · Triangle soup · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.2e-03 | 3.2e-03 | 11.85 ms | **9,376×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.2e-03 | 3.2e-03 | 11.75 ms | **9,479×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.2e-03 | 3.2e-03 | 11.79 ms | **9,436×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.5e-03 | 9.5e-03 | 33.39 ms | **4,107×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.5e-03 | 9.5e-03 | 33.19 ms | **4,150×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.5e-03 | 9.5e-03 | 33.35 ms | **4,114×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.7e-04 | 9.7e-04 | 27.44 ms | **4,909×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.7e-04 | 9.7e-04 | 27.43 ms | **4,921×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.7e-04 | 9.7e-04 | 27.54 ms | **4,889×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.6e-03 | 2.6e-03 | 76.10 ms | **2,646×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.6e-03 | 2.6e-03 | 75.93 ms | **2,661×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.6e-03 | 2.6e-03 | 75.95 ms | **2,649×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.8e-04 | 5.8e-04 | 179.11 ms | **88.1×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.8e-04 | 5.8e-04 | 180.32 ms | **87.8×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.8e-04 | 5.8e-04 | 179.79 ms | **87.5×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.7e-04 | 9.7e-04 | 166.43 ms | **122×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.7e-04 | 9.7e-04 | 166.33 ms | **122×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.7e-04 | 9.7e-04 | 165.69 ms | **123×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.0e-03 | 1.0e-03 | 66.70 ms | **137×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.0e-03 | 1.0e-03 | 66.81 ms | **137×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.0e-03 | 1.0e-03 | 66.50 ms | **138×** |

### dragon_vrip.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 9.38 ms | **2,287×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 9.34 ms | **2,276×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 9.36 ms | **2,271×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | no | -1.0 | 1.1e-02 | 1.1e-02 | — | — |
| `twostage-cartesian-3` | no | -1.0 | 1.1e-02 | 1.1e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 1.1e-02 | 1.1e-02 | — | — |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 27.54 ms | **1,133×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 28.88 ms | **1,085×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.9e-04 | 5.9e-04 | 28.69 ms | **1,091×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.5e-03 | 2.5e-03 | 121.00 ms | **849×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.5e-03 | 2.5e-03 | 120.02 ms | **859×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.5e-03 | 2.5e-03 | 120.28 ms | **857×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 42.04 ms | **77.7×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.3e-03 | 9.3e-03 | 37.34 ms | **88.2×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.3e-03 | 9.3e-03 | 36.59 ms | **89.3×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.4e-04 | 2.4e-04 | 38.92 ms | **197×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.4e-04 | 2.4e-04 | 38.65 ms | **195×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.4e-04 | 2.4e-04 | 38.36 ms | **207×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.4e-04 | 2.4e-04 | 35.93 ms | **88.0×** |
| `twostage-cartesian-3` | no | -1.0 | 1.0e-02 | 1.0e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 1.0e-02 | 1.0e-02 | — | — |

### dragon_vrip_res2.ply · Triangle mesh · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 10.33 ms | **2,523×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 10.33 ms | **2,523×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 10.39 ms | **2,511×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.2e-03 | 9.2e-03 | 29.94 ms | **1,075×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.2e-03 | 9.2e-03 | 29.89 ms | **1,077×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.2e-03 | 9.2e-03 | 30.17 ms | **1,068×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.0e-04 | 8.0e-04 | 25.50 ms | **1,238×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.0e-04 | 8.0e-04 | 24.75 ms | **1,275×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.0e-04 | 8.0e-04 | 24.22 ms | **1,306×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.6e-03 | 1.6e-03 | 70.50 ms | **669×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.6e-03 | 1.6e-03 | 70.53 ms | **669×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.6e-03 | 1.6e-03 | 70.47 ms | **669×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.1e-04 | 1.1e-04 | 51.44 ms | **84.8×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.1e-04 | 1.1e-04 | 51.20 ms | **84.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.1e-04 | 1.1e-04 | 51.56 ms | **84.3×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.2e-04 | 9.2e-04 | 47.50 ms | **117×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.2e-04 | 9.2e-04 | 47.51 ms | **117×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.2e-04 | 9.2e-04 | 46.57 ms | **119×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.8e-04 | 9.8e-04 | 18.97 ms | **137×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.8e-04 | 9.8e-04 | 19.78 ms | **133×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.8e-04 | 9.8e-04 | 19.06 ms | **137×** |

### dragon_vrip_res2.ply · Triangle soup · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 10.38 ms | **2,508×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 10.39 ms | **2,503×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 10.41 ms | **2,498×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.2e-03 | 9.2e-03 | 30.17 ms | **1,064×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.2e-03 | 9.2e-03 | 29.82 ms | **1,077×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.2e-03 | 9.2e-03 | 30.37 ms | **1,058×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.0e-04 | 8.0e-04 | 24.69 ms | **1,274×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.0e-04 | 8.0e-04 | 25.40 ms | **1,239×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.0e-04 | 8.0e-04 | 25.17 ms | **1,246×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.6e-03 | 1.6e-03 | 70.48 ms | **669×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.6e-03 | 1.6e-03 | 70.38 ms | **668×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.6e-03 | 1.6e-03 | 70.46 ms | **665×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.7e-04 | 5.7e-04 | 50.30 ms | **85.4×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.7e-04 | 5.7e-04 | 51.62 ms | **82.0×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.7e-04 | 5.7e-04 | 50.98 ms | **82.9×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.2e-04 | 9.2e-04 | 46.66 ms | **117×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.2e-04 | 9.2e-04 | 47.15 ms | **115×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.2e-04 | 9.2e-04 | 47.86 ms | **113×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.8e-04 | 9.8e-04 | 19.51 ms | **130×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.8e-04 | 9.8e-04 | 19.06 ms | **132×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.8e-04 | 9.8e-04 | 19.03 ms | **132×** |

### dragon_vrip_res2.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 7.03 ms | **720×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 6.98 ms | **723×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 6.91 ms | **730×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.7e-03 | 8.7e-03 | 38.60 ms | **329×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.7e-03 | 8.7e-03 | 38.64 ms | **328×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.7e-03 | 8.7e-03 | 38.61 ms | **329×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.5e-04 | 4.5e-04 | 22.59 ms | **327×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.5e-04 | 4.5e-04 | 22.40 ms | **329×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.5e-04 | 4.5e-04 | 21.58 ms | **342×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 98.72 ms | **244×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 98.78 ms | **244×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 98.65 ms | **243×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 12.53 ms | **77.7×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.7e-03 | 9.7e-03 | 26.73 ms | **36.3×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.7e-03 | 9.7e-03 | 27.04 ms | **36.0×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 12.46 ms | **170×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 12.30 ms | **173×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 12.25 ms | **173×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 11.36 ms | **88.3×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.9e-03 | 8.9e-03 | 48.48 ms | **20.7×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.9e-03 | 8.9e-03 | 48.75 ms | **19.8×** |

### dragon_vrip_res3.ply · Triangle mesh · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 8.89 ms | **711×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 9.02 ms | **705×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 8.97 ms | **705×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 6.2e-03 | 6.2e-03 | 25.50 ms | **305×** |
| `twostage-cartesian-3` | yes | -1.0 | 6.2e-03 | 6.2e-03 | 25.56 ms | **305×** |
| `twostage-harmonic-5` | yes | -1.0 | 6.2e-03 | 6.2e-03 | 25.56 ms | **305×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.3e-04 | 4.3e-04 | 20.42 ms | **375×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.3e-04 | 4.3e-04 | 20.54 ms | **373×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.3e-04 | 4.3e-04 | 21.32 ms | **359×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.2e-04 | 3.2e-04 | 60.70 ms | **186×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.2e-04 | 3.2e-04 | 60.71 ms | **187×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.2e-04 | 3.2e-04 | 60.39 ms | **188×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.2e-05 | 8.2e-05 | 18.80 ms | **75.7×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.2e-05 | 8.2e-05 | 19.06 ms | **75.3×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.2e-05 | 8.2e-05 | 19.23 ms | **76.4×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 6.1e-04 | 6.1e-04 | 17.34 ms | **99.2×** |
| `twostage-cartesian-3` | yes | -1.0 | 6.1e-04 | 6.1e-04 | 17.60 ms | **100×** |
| `twostage-harmonic-5` | yes | -1.0 | 6.1e-04 | 6.1e-04 | 17.34 ms | **102×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.3e-04 | 9.3e-04 | 8.00 ms | **126×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.3e-04 | 9.3e-04 | 8.24 ms | **123×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.3e-04 | 9.3e-04 | 8.18 ms | **128×** |

### dragon_vrip_res3.ply · Triangle soup · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 8.87 ms | **704×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 9.00 ms | **692×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 8.89 ms | **700×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 6.2e-03 | 6.2e-03 | 25.51 ms | **301×** |
| `twostage-cartesian-3` | yes | -1.0 | 6.2e-03 | 6.2e-03 | 25.64 ms | **300×** |
| `twostage-harmonic-5` | yes | -1.0 | 6.2e-03 | 6.2e-03 | 25.58 ms | **300×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.3e-04 | 4.3e-04 | 20.80 ms | **362×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.3e-04 | 4.3e-04 | 20.63 ms | **366×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.3e-04 | 4.3e-04 | 20.45 ms | **368×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.2e-04 | 3.2e-04 | 60.31 ms | **186×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.2e-04 | 3.2e-04 | 60.64 ms | **185×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.2e-04 | 3.2e-04 | 60.43 ms | **185×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.4e-04 | 3.4e-04 | 18.56 ms | **70.6×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.4e-04 | 3.4e-04 | 18.13 ms | **72.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.4e-04 | 3.4e-04 | 18.19 ms | **72.2×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 6.1e-04 | 6.1e-04 | 16.48 ms | **98.4×** |
| `twostage-cartesian-3` | yes | -1.0 | 6.1e-04 | 6.1e-04 | 16.85 ms | **97.6×** |
| `twostage-harmonic-5` | yes | -1.0 | 6.1e-04 | 6.1e-04 | 17.33 ms | **94.9×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.3e-04 | 9.3e-04 | 8.05 ms | **114×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.3e-04 | 9.3e-04 | 8.02 ms | **114×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.3e-04 | 9.3e-04 | 8.19 ms | **113×** |

### dragon_vrip_res3.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.2e-03 | 2.2e-03 | 6.18 ms | **209×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.2e-03 | 2.2e-03 | 6.21 ms | **208×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.2e-03 | 2.2e-03 | 6.24 ms | **214×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 6.7e-03 | 6.7e-03 | 33.47 ms | **92.5×** |
| `twostage-cartesian-3` | yes | -1.0 | 6.7e-03 | 6.7e-03 | 33.57 ms | **92.2×** |
| `twostage-harmonic-5` | yes | -1.0 | 6.7e-03 | 6.7e-03 | 33.49 ms | **93.1×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.2e-04 | 3.2e-04 | 17.78 ms | **104×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.2e-04 | 3.2e-04 | 17.76 ms | **103×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.2e-04 | 3.2e-04 | 18.89 ms | **98.0×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.0e-04 | 4.0e-04 | 84.38 ms | **68.6×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.0e-04 | 4.0e-04 | 84.46 ms | **68.4×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.0e-04 | 4.0e-04 | 84.45 ms | **68.9×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 6.27 ms | **62.9×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.3e-03 | 7.3e-03 | 33.24 ms | **11.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.3e-03 | 7.3e-03 | 33.92 ms | **12.5×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 7.61 ms | **97.2×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 7.67 ms | **96.4×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 7.39 ms | **106×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.4e-04 | 2.4e-04 | 6.44 ms | **67.2×** |
| `twostage-cartesian-3` | yes | -1.0 | 6.7e-03 | 6.7e-03 | 35.85 ms | **11.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 6.7e-03 | 6.7e-03 | 35.86 ms | **12.9×** |

### dragon_vrip_res4.ply · Triangle mesh · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.8e-03 | 2.8e-03 | 7.88 ms | **209×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.8e-03 | 2.8e-03 | 7.90 ms | **208×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.8e-03 | 2.8e-03 | 7.81 ms | **210×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.1e-03 | 4.1e-03 | 21.89 ms | **90.5×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.1e-03 | 4.1e-03 | 21.92 ms | **90.5×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.1e-03 | 4.1e-03 | 21.92 ms | **90.0×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 17.41 ms | **112×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 18.22 ms | **106×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 18.31 ms | **105×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 51.20 ms | **54.6×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 51.34 ms | **54.2×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 51.20 ms | **54.4×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.8e-04 | 7.8e-04 | 24.47 ms | **39.5×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.8e-04 | 7.8e-04 | 24.66 ms | **38.6×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.8e-04 | 7.8e-04 | 24.02 ms | **39.8×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 6.1e-04 | 6.1e-04 | 21.95 ms | **58.2×** |
| `twostage-cartesian-3` | yes | -1.0 | 6.1e-04 | 6.1e-04 | 22.84 ms | **55.1×** |
| `twostage-harmonic-5` | yes | -1.0 | 6.1e-04 | 6.1e-04 | 22.86 ms | **55.4×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.9e-04 | 8.9e-04 | 6.59 ms | **138×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.9e-04 | 8.9e-04 | 6.70 ms | **137×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.9e-04 | 8.9e-04 | 6.82 ms | **135×** |

### dragon_vrip_res4.ply · Triangle soup · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.8e-03 | 2.8e-03 | 7.84 ms | **198×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.8e-03 | 2.8e-03 | 7.81 ms | **198×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.8e-03 | 2.8e-03 | 7.94 ms | **197×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.1e-03 | 4.1e-03 | 22.40 ms | **83.7×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.1e-03 | 4.1e-03 | 21.90 ms | **86.1×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.1e-03 | 4.1e-03 | 21.96 ms | **86.7×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 18.31 ms | **100×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 17.83 ms | **103×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 17.44 ms | **107×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 51.33 ms | **52.5×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 51.34 ms | **52.5×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 51.25 ms | **53.3×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.8e-04 | 3.8e-04 | 25.12 ms | **34.0×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.8e-04 | 3.8e-04 | 24.88 ms | **34.5×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.8e-04 | 3.8e-04 | 23.30 ms | **38.1×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.5e-04 | 5.5e-04 | 22.27 ms | **52.1×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.5e-04 | 5.5e-04 | 21.47 ms | **54.3×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.5e-04 | 5.5e-04 | 21.14 ms | **56.0×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.9e-04 | 8.9e-04 | 6.73 ms | **120×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.9e-04 | 8.9e-04 | 6.64 ms | **122×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.9e-04 | 8.9e-04 | 6.56 ms | **125×** |

### dragon_vrip_res4.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.1e-03 | 2.1e-03 | 4.55 ms | **87.2×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.1e-03 | 2.1e-03 | 4.59 ms | **86.0×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.1e-03 | 2.1e-03 | 4.55 ms | **87.3×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.2e-03 | 5.2e-03 | 25.24 ms | **32.2×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.2e-03 | 5.2e-03 | 25.11 ms | **33.1×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.2e-03 | 5.2e-03 | 25.11 ms | **32.6×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.0e-04 | 2.0e-04 | 12.47 ms | **41.6×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.0e-04 | 2.0e-04 | 12.50 ms | **41.8×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.0e-04 | 2.0e-04 | 12.74 ms | **43.2×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.7e-04 | 1.7e-04 | 61.00 ms | **23.5×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.7e-04 | 1.7e-04 | 60.99 ms | **23.6×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.7e-04 | 1.7e-04 | 61.01 ms | **23.6×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.9e-05 | 5.9e-05 | 3.66 ms | **83.6×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.1e-03 | 5.1e-03 | 21.82 ms | **14.2×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.1e-03 | 5.1e-03 | 21.86 ms | **14.2×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.4e-04 | 2.4e-04 | 7.80 ms | **82.2×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.4e-04 | 2.4e-04 | 7.67 ms | **84.2×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.4e-04 | 2.4e-04 | 7.80 ms | **83.3×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.5e-04 | 1.5e-04 | 4.11 ms | **99.5×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.2e-03 | 5.2e-03 | 20.25 ms | **19.6×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.2e-03 | 5.2e-03 | 20.37 ms | **19.6×** |

### drill_shaft_vrip.ply · Triangle mesh · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | no | -1.0 | 6.4e-02 | 6.4e-02 | — | — |
| `twostage-cartesian-3` | no | -1.0 | 6.4e-02 | 6.4e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 6.4e-02 | 6.4e-02 | — | — |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | no | -1.0 | 1.1e-02 | 1.1e-02 | — | — |
| `twostage-cartesian-3` | no | -1.0 | 1.1e-02 | 1.1e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 1.1e-02 | 1.1e-02 | — | — |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | no | -1.0 | 1.6e-02 | 1.6e-02 | — | — |
| `twostage-cartesian-3` | no | -1.0 | 1.6e-02 | 1.6e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 1.6e-02 | 1.6e-02 | — | — |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 3.99 ms | **281×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 3.98 ms | **284×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 3.99 ms | **283×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 14.98 ms | **63.5×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 15.10 ms | **63.7×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 14.97 ms | **65.0×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 13.33 ms | **94.8×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 13.89 ms | **91.8×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 12.83 ms | **98.6×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.9e-06 | 5.9e-06 | 2.02 ms | **452×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.9e-06 | 5.9e-06 | 2.05 ms | **448×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.9e-06 | 5.9e-06 | 2.02 ms | **450×** |

### drill_shaft_vrip.ply · Triangle soup · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | no | -1.0 | 6.4e-02 | 6.4e-02 | — | — |
| `twostage-cartesian-3` | no | -1.0 | 6.4e-02 | 6.4e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 6.4e-02 | 6.4e-02 | — | — |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | no | -1.0 | 1.1e-02 | 1.1e-02 | — | — |
| `twostage-cartesian-3` | no | -1.0 | 1.1e-02 | 1.1e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 1.1e-02 | 1.1e-02 | — | — |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | no | -1.0 | 1.6e-02 | 1.6e-02 | — | — |
| `twostage-cartesian-3` | no | -1.0 | 1.6e-02 | 1.6e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 1.6e-02 | 1.6e-02 | — | — |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 4.03 ms | **257×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 3.98 ms | **262×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 3.99 ms | **255×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 12.14 ms | **71.5×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 11.97 ms | **71.3×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 11.96 ms | **72.0×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 13.94 ms | **84.4×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 12.82 ms | **90.1×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 14.39 ms | **81.1×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.9e-06 | 5.9e-06 | 2.03 ms | **406×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.9e-06 | 5.9e-06 | 2.01 ms | **401×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.9e-06 | 5.9e-06 | 1.99 ms | **410×** |

### drill_shaft_vrip.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | no | -1.0 | 4.2e-02 | 4.2e-02 | — | — |
| `twostage-cartesian-3` | no | -1.0 | 4.2e-02 | 4.2e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 4.2e-02 | 4.2e-02 | — | — |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.1e-03 | 9.1e-03 | 2.90 ms | **130×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.1e-03 | 9.1e-03 | 2.87 ms | **128×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.1e-03 | 9.1e-03 | 2.86 ms | **131×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.3e-03 | 7.3e-03 | 2.06 ms | **129×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.3e-03 | 7.3e-03 | 2.05 ms | **129×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.3e-03 | 7.3e-03 | 2.04 ms | **132×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.4e-03 | 1.4e-03 | 5.12 ms | **114×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.4e-03 | 1.4e-03 | 5.07 ms | **118×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.4e-03 | 1.4e-03 | 5.06 ms | **115×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.7e-06 | 2.7e-06 | 1.65 ms | **190×** |
| `twostage-cartesian-3` | no | -1.0 | 1.0e-02 | 1.0e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 1.0e-02 | 1.0e-02 | — | — |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.5e-04 | 3.5e-04 | 4.95 ms | **130×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.5e-04 | 3.5e-04 | 5.00 ms | **130×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.5e-04 | 3.5e-04 | 5.06 ms | **129×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.1e-06 | 2.1e-06 | 1.64 ms | **241×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.5e-03 | 9.5e-03 | 6.08 ms | **66.1×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.5e-03 | 9.5e-03 | 6.05 ms | **67.2×** |

### drill_shaft_zip.ply · Triangle mesh · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.9e-03 | 3.9e-03 | 1.75 ms | **224×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.9e-03 | 3.9e-03 | 1.75 ms | **225×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.9e-03 | 3.9e-03 | 1.74 ms | **224×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.4e-03 | 4.4e-03 | 2.90 ms | **150×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.4e-03 | 4.4e-03 | 2.91 ms | **148×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.4e-03 | 4.4e-03 | 2.89 ms | **147×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 2.53 ms | **176×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 2.53 ms | **169×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 2.52 ms | **163×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 5.15 ms | **99.5×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 5.14 ms | **107×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 5.12 ms | **100×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 17.04 ms | **55.7×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 16.65 ms | **57.1×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 17.10 ms | **55.6×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.3e-04 | 7.3e-04 | 17.98 ms | **69.7×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.3e-04 | 7.3e-04 | 16.45 ms | **76.2×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.3e-04 | 7.3e-04 | 18.61 ms | **67.4×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.0e-06 | 4.0e-06 | 5.17 ms | **174×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.0e-06 | 4.0e-06 | 5.05 ms | **178×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.9e-06 | 3.9e-06 | 4.99 ms | **180×** |

### drill_shaft_zip.ply · Triangle soup · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.9e-03 | 3.9e-03 | 1.76 ms | **167×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.9e-03 | 3.9e-03 | 1.77 ms | **176×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.9e-03 | 3.9e-03 | 1.80 ms | **181×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.4e-03 | 4.4e-03 | 2.89 ms | **116×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.4e-03 | 4.4e-03 | 2.90 ms | **121×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.4e-03 | 4.4e-03 | 2.97 ms | **123×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 2.55 ms | **128×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 2.52 ms | **132×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 2.61 ms | **135×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 5.18 ms | **82.2×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 5.13 ms | **85.8×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 5.21 ms | **84.3×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.5e-04 | 3.5e-04 | 16.65 ms | **51.3×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.5e-04 | 3.5e-04 | 16.33 ms | **53.5×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.5e-04 | 3.5e-04 | 16.28 ms | **54.1×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 6.8e-04 | 6.8e-04 | 15.40 ms | **75.2×** |
| `twostage-cartesian-3` | yes | -1.0 | 6.8e-04 | 6.8e-04 | 15.53 ms | **74.5×** |
| `twostage-harmonic-5` | yes | -1.0 | 6.8e-04 | 6.8e-04 | 14.51 ms | **81.9×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.0e-06 | 4.0e-06 | 5.07 ms | **159×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.0e-06 | 4.0e-06 | 5.09 ms | **163×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.0e-06 | 4.0e-06 | 5.07 ms | **163×** |

### drill_shaft_zip.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.4e-03 | 4.4e-03 | 1.53 ms | **104×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.4e-03 | 4.4e-03 | 1.53 ms | **104×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.4e-03 | 4.4e-03 | 1.56 ms | **104×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 6.0e-03 | 6.0e-03 | 3.10 ms | **66.6×** |
| `twostage-cartesian-3` | yes | -1.0 | 6.0e-03 | 6.0e-03 | 3.10 ms | **68.1×** |
| `twostage-harmonic-5` | yes | -1.0 | 6.0e-03 | 6.0e-03 | 3.12 ms | **68.6×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.5e-04 | 2.5e-04 | 2.14 ms | **78.6×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.5e-04 | 2.5e-04 | 2.32 ms | **73.1×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.5e-04 | 2.5e-04 | 2.15 ms | **81.3×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.2e-04 | 1.2e-04 | 6.18 ms | **44.9×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.2e-04 | 1.2e-04 | 6.22 ms | **47.1×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.2e-04 | 1.2e-04 | 6.19 ms | **46.1×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.7e-06 | 5.7e-06 | 2.60 ms | **118×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.9e-03 | 3.9e-03 | 12.16 ms | **25.3×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.9e-03 | 3.9e-03 | 12.17 ms | **27.6×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.8e-04 | 1.8e-04 | 6.37 ms | **101×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.8e-04 | 1.8e-04 | 6.29 ms | **102×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.8e-04 | 1.8e-04 | 6.33 ms | **101×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.1e-05 | 1.1e-05 | 3.58 ms | **110×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.3e-03 | 7.3e-03 | 5.39 ms | **73.5×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.3e-03 | 7.3e-03 | 5.47 ms | **73.3×** |

### happy_vrip.ply · Triangle mesh · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 8.57 ms | **16,198×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 8.57 ms | **16,258×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 8.71 ms | **15,978×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.0e-02 | 1.0e-02 | 22.63 ms | **8,166×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.0e-02 | 1.0e-02 | 22.31 ms | **8,240×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.0e-02 | 1.0e-02 | 22.39 ms | **8,231×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 19.10 ms | **8,813×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 18.96 ms | **8,904×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 19.09 ms | **8,817×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 51.55 ms | **5,122×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 51.44 ms | **5,137×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 51.37 ms | **5,133×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.5e-04 | 2.5e-04 | 218.73 ms | **94.6×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.5e-04 | 2.5e-04 | 219.07 ms | **94.6×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.5e-04 | 2.5e-04 | 218.00 ms | **94.7×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.5e-04 | 9.5e-04 | 201.45 ms | **131×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.5e-04 | 9.5e-04 | 201.73 ms | **131×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.5e-04 | 9.5e-04 | 201.60 ms | **130×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 79.87 ms | **146×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 80.02 ms | **148×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 79.96 ms | **147×** |

### happy_vrip.ply · Triangle soup · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 8.62 ms | **16,111×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 8.64 ms | **16,031×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 8.68 ms | **15,956×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.0e-02 | 1.0e-02 | 22.59 ms | **7,602×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.0e-02 | 1.0e-02 | 22.47 ms | **7,615×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.0e-02 | 1.0e-02 | 22.55 ms | **7,591×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 19.03 ms | **8,829×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 18.61 ms | **9,028×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.2e-03 | 1.2e-03 | 19.01 ms | **8,835×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 51.71 ms | **4,856×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 51.33 ms | **4,895×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 51.25 ms | **4,900×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.0e-04 | 5.0e-04 | 216.90 ms | **91.9×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.0e-04 | 5.0e-04 | 215.81 ms | **91.3×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.0e-04 | 5.0e-04 | 215.92 ms | **91.6×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.5e-04 | 9.5e-04 | 199.54 ms | **127×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.5e-04 | 9.5e-04 | 199.50 ms | **127×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.5e-04 | 9.5e-04 | 200.09 ms | **127×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 79.29 ms | **144×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 79.28 ms | **144×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.1e-03 | 1.1e-03 | 79.63 ms | **143×** |

### happy_vrip.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 7.86 ms | **3,383×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 7.79 ms | **3,425×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 7.85 ms | **3,402×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | no | -1.0 | 1.1e-02 | 1.1e-02 | — | — |
| `twostage-cartesian-3` | no | -1.0 | 1.1e-02 | 1.1e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 1.1e-02 | 1.1e-02 | — | — |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 6.7e-04 | 6.7e-04 | 21.63 ms | **1,809×** |
| `twostage-cartesian-3` | yes | -1.0 | 6.7e-04 | 6.7e-04 | 22.29 ms | **1,754×** |
| `twostage-harmonic-5` | yes | -1.0 | 6.7e-04 | 6.7e-04 | 21.42 ms | **1,824×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.4e-03 | 3.4e-03 | 87.49 ms | **1,465×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.4e-03 | 3.4e-03 | 87.08 ms | **1,471×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.4e-03 | 3.4e-03 | 87.93 ms | **1,457×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 6.9e-05 | 6.9e-05 | 51.36 ms | **79.8×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.5e-03 | 7.5e-03 | 29.35 ms | **139×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.5e-03 | 7.5e-03 | 29.70 ms | **137×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 48.26 ms | **208×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 46.03 ms | **218×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 47.52 ms | **212×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 42.64 ms | **90.4×** |
| `twostage-cartesian-3` | no | -1.0 | 1.0e-02 | 1.0e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 1.0e-02 | 1.0e-02 | — | — |

### happy_vrip_res2.ply · Triangle mesh · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 7.06 ms | **5,332×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 7.00 ms | **5,371×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 7.08 ms | **5,313×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | no | -1.0 | 1.0e-02 | 1.0e-02 | — | — |
| `twostage-cartesian-3` | no | -1.0 | 1.0e-02 | 1.0e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 1.0e-02 | 1.0e-02 | — | — |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.3e-03 | 1.3e-03 | 16.01 ms | **2,849×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.3e-03 | 1.3e-03 | 16.13 ms | **2,828×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.3e-03 | 1.3e-03 | 16.44 ms | **2,766×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.3e-03 | 2.3e-03 | 44.58 ms | **1,530×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.3e-03 | 2.3e-03 | 44.86 ms | **1,520×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.3e-03 | 2.3e-03 | 44.49 ms | **1,526×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.0e-04 | 2.0e-04 | 66.98 ms | **87.1×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.0e-04 | 2.0e-04 | 67.11 ms | **86.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.0e-04 | 2.0e-04 | 67.45 ms | **86.2×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.4e-04 | 9.4e-04 | 61.93 ms | **119×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.4e-04 | 9.4e-04 | 62.03 ms | **118×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.4e-04 | 9.4e-04 | 63.21 ms | **116×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.9e-04 | 9.9e-04 | 25.26 ms | **141×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.9e-04 | 9.9e-04 | 25.29 ms | **141×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.9e-04 | 9.9e-04 | 25.23 ms | **142×** |

### happy_vrip_res2.ply · Triangle soup · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 7.14 ms | **5,255×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 7.21 ms | **5,210×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.1e-03 | 3.1e-03 | 7.12 ms | **5,274×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | no | -1.0 | 1.0e-02 | 1.0e-02 | — | — |
| `twostage-cartesian-3` | no | -1.0 | 1.0e-02 | 1.0e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 1.0e-02 | 1.0e-02 | — | — |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.3e-03 | 1.3e-03 | 16.21 ms | **2,799×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.3e-03 | 1.3e-03 | 16.40 ms | **2,775×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.3e-03 | 1.3e-03 | 16.27 ms | **2,790×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.3e-03 | 2.3e-03 | 44.64 ms | **1,518×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.3e-03 | 2.3e-03 | 44.95 ms | **1,514×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.3e-03 | 2.3e-03 | 45.00 ms | **1,508×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.0e-04 | 5.0e-04 | 66.50 ms | **81.2×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.0e-04 | 5.0e-04 | 67.22 ms | **80.5×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.0e-04 | 5.0e-04 | 67.12 ms | **80.7×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.3e-04 | 9.3e-04 | 61.00 ms | **114×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.3e-04 | 9.3e-04 | 62.63 ms | **111×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.3e-04 | 9.3e-04 | 62.37 ms | **111×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.9e-04 | 9.9e-04 | 25.18 ms | **127×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.9e-04 | 9.9e-04 | 25.17 ms | **126×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.9e-04 | 9.9e-04 | 25.31 ms | **125×** |

### happy_vrip_res2.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 5.93 ms | **1,226×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 6.05 ms | **1,203×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 6.04 ms | **1,202×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | no | -1.0 | 1.0e-02 | 1.0e-02 | — | — |
| `twostage-cartesian-3` | no | -1.0 | 1.0e-02 | 1.0e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 1.0e-02 | 1.0e-02 | — | — |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.2e-04 | 5.2e-04 | 17.42 ms | **611×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.2e-04 | 5.2e-04 | 17.30 ms | **615×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.2e-04 | 5.2e-04 | 17.20 ms | **617×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 71.40 ms | **487×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 71.33 ms | **488×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.0e-03 | 2.0e-03 | 71.47 ms | **485×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.0e-05 | 7.0e-05 | 16.03 ms | **75.9×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.9e-03 | 8.9e-03 | 19.33 ms | **63.2×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.9e-03 | 8.9e-03 | 19.33 ms | **62.7×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 14.96 ms | **179×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 14.91 ms | **180×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 14.79 ms | **180×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 13.77 ms | **82.1×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.8e-03 | 9.8e-03 | 34.45 ms | **33.1×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.8e-03 | 9.8e-03 | 34.10 ms | **33.6×** |

### happy_vrip_res3.ply · Triangle mesh · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 6.30 ms | **1,401×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 6.29 ms | **1,403×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 6.30 ms | **1,400×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.3e-03 | 7.3e-03 | 16.63 ms | **654×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.3e-03 | 7.3e-03 | 16.67 ms | **652×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.3e-03 | 7.3e-03 | 16.67 ms | **652×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.5e-04 | 8.5e-04 | 14.97 ms | **713×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.5e-04 | 8.5e-04 | 14.49 ms | **734×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.5e-04 | 8.5e-04 | 14.28 ms | **747×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.8e-04 | 5.8e-04 | 40.38 ms | **391×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.8e-04 | 5.8e-04 | 40.10 ms | **394×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.8e-04 | 5.8e-04 | 40.24 ms | **394×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 24.80 ms | **84.1×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 24.18 ms | **86.7×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 25.74 ms | **81.4×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.3e-04 | 7.3e-04 | 21.64 ms | **123×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.3e-04 | 7.3e-04 | 21.79 ms | **123×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.3e-04 | 7.3e-04 | 22.30 ms | **120×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.7e-04 | 8.7e-04 | 9.43 ms | **140×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.7e-04 | 8.7e-04 | 9.50 ms | **140×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.7e-04 | 8.7e-04 | 9.41 ms | **141×** |

### happy_vrip_res3.ply · Triangle soup · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 6.33 ms | **1,380×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 6.31 ms | **1,381×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.0e-03 | 3.0e-03 | 6.27 ms | **1,388×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.3e-03 | 7.3e-03 | 16.68 ms | **645×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.3e-03 | 7.3e-03 | 16.58 ms | **649×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.3e-03 | 7.3e-03 | 16.73 ms | **643×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.5e-04 | 8.5e-04 | 14.89 ms | **708×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.5e-04 | 8.5e-04 | 14.38 ms | **733×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.5e-04 | 8.5e-04 | 14.40 ms | **732×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.8e-04 | 5.8e-04 | 40.62 ms | **387×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.8e-04 | 5.8e-04 | 40.20 ms | **391×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.8e-04 | 5.8e-04 | 40.33 ms | **390×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.3e-04 | 4.3e-04 | 24.56 ms | **80.9×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.3e-04 | 4.3e-04 | 23.36 ms | **84.7×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.3e-04 | 4.3e-04 | 24.77 ms | **80.1×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.1e-04 | 7.1e-04 | 22.08 ms | **116×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.1e-04 | 7.1e-04 | 21.56 ms | **119×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.1e-04 | 7.1e-04 | 21.71 ms | **119×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.7e-04 | 8.7e-04 | 9.29 ms | **132×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.7e-04 | 8.7e-04 | 9.32 ms | **133×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.7e-04 | 8.7e-04 | 9.48 ms | **129×** |

### happy_vrip_res3.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 4.84 ms | **366×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 4.85 ms | **367×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.9e-03 | 1.9e-03 | 4.83 ms | **365×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.1e-03 | 7.1e-03 | 22.74 ms | **189×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.1e-03 | 7.1e-03 | 22.68 ms | **190×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.1e-03 | 7.1e-03 | 22.70 ms | **189×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.7e-04 | 3.7e-04 | 13.63 ms | **186×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.7e-04 | 3.7e-04 | 13.42 ms | **189×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.7e-04 | 3.7e-04 | 13.52 ms | **187×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 6.4e-04 | 6.4e-04 | 59.22 ms | **136×** |
| `twostage-cartesian-3` | yes | -1.0 | 6.4e-04 | 6.4e-04 | 59.30 ms | **136×** |
| `twostage-harmonic-5` | yes | -1.0 | 6.4e-04 | 6.4e-04 | 59.34 ms | **136×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.2e-05 | 7.2e-05 | 6.33 ms | **81.5×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.2e-03 | 7.2e-03 | 29.35 ms | **17.5×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.2e-03 | 7.2e-03 | 29.45 ms | **17.6×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 7.09 ms | **150×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 7.34 ms | **145×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 7.57 ms | **140×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.0e-04 | 2.0e-04 | 5.72 ms | **85.0×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.2e-03 | 7.2e-03 | 24.42 ms | **20.1×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.2e-03 | 7.2e-03 | 24.62 ms | **19.8×** |

### happy_vrip_res4.ply · Triangle mesh · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 5.40 ms | **419×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 5.42 ms | **412×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 5.43 ms | **413×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.6e-03 | 4.6e-03 | 13.93 ms | **195×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.6e-03 | 4.6e-03 | 14.00 ms | **193×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.6e-03 | 4.6e-03 | 13.94 ms | **194×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.6e-04 | 3.6e-04 | 11.84 ms | **225×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.6e-04 | 3.6e-04 | 11.75 ms | **226×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.6e-04 | 3.6e-04 | 11.75 ms | **225×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 32.70 ms | **118×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 32.52 ms | **118×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 32.61 ms | **119×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 8.8e-05 | 8.8e-05 | 22.31 ms | **43.6×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.8e-05 | 8.8e-05 | 18.41 ms | **52.7×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.8e-05 | 8.8e-05 | 20.16 ms | **49.2×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.5e-04 | 3.5e-04 | 17.60 ms | **72.7×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.5e-04 | 3.5e-04 | 17.71 ms | **72.2×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.5e-04 | 3.5e-04 | 19.87 ms | **64.9×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.7e-04 | 7.7e-04 | 6.10 ms | **151×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.7e-04 | 7.7e-04 | 6.14 ms | **150×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.7e-04 | 7.7e-04 | 6.14 ms | **151×** |

### happy_vrip_res4.ply · Triangle soup · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 5.40 ms | **393×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 5.43 ms | **390×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.9e-03 | 2.9e-03 | 5.43 ms | **389×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.6e-03 | 4.6e-03 | 14.02 ms | **185×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.6e-03 | 4.6e-03 | 13.93 ms | **186×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.6e-03 | 4.6e-03 | 13.95 ms | **186×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.6e-04 | 3.6e-04 | 11.76 ms | **217×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.6e-04 | 3.6e-04 | 11.74 ms | **216×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.6e-04 | 3.6e-04 | 11.79 ms | **214×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 32.63 ms | **115×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 32.62 ms | **114×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 32.71 ms | **114×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.5e-04 | 3.5e-04 | 20.36 ms | **42.5×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.5e-04 | 3.5e-04 | 21.65 ms | **39.9×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.5e-04 | 3.5e-04 | 20.14 ms | **42.9×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.7e-04 | 3.7e-04 | 16.28 ms | **71.9×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.7e-04 | 3.7e-04 | 17.08 ms | **68.6×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.7e-04 | 3.7e-04 | 17.42 ms | **67.0×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.7e-04 | 7.7e-04 | 6.19 ms | **133×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.7e-04 | 7.7e-04 | 6.06 ms | **135×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.7e-04 | 7.7e-04 | 6.13 ms | **133×** |

### happy_vrip_res4.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.1e-03 | 2.1e-03 | 3.76 ms | **139×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.1e-03 | 2.1e-03 | 3.80 ms | **139×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.1e-03 | 2.1e-03 | 3.78 ms | **140×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.1e-03 | 5.1e-03 | 17.79 ms | **62.3×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.1e-03 | 5.1e-03 | 17.84 ms | **63.1×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.1e-03 | 5.1e-03 | 17.77 ms | **62.3×** |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.9e-04 | 2.9e-04 | 10.00 ms | **69.1×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.9e-04 | 2.9e-04 | 10.02 ms | **70.7×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.9e-04 | 2.9e-04 | 10.01 ms | **70.1×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.9e-04 | 1.9e-04 | 46.00 ms | **42.8×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.9e-04 | 1.9e-04 | 46.06 ms | **43.4×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.9e-04 | 1.9e-04 | 46.17 ms | **42.8×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.1e-05 | 7.1e-05 | 3.99 ms | **79.4×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.7e-03 | 5.7e-03 | 19.36 ms | **17.6×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.7e-03 | 5.7e-03 | 19.23 ms | **16.6×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.0e-04 | 2.0e-04 | 7.20 ms | **91.0×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.0e-04 | 2.0e-04 | 7.16 ms | **92.5×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.0e-04 | 2.0e-04 | 7.16 ms | **91.6×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.9e-04 | 1.9e-04 | 4.23 ms | **96.5×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.5e-03 | 5.5e-03 | 16.40 ms | **27.0×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.5e-03 | 5.5e-03 | 16.43 ms | **24.8×** |

### lucy.ply · Triangle mesh · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.6e-03 | 3.6e-03 | 33.30 ms | **107,509×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.6e-03 | 3.6e-03 | 32.25 ms | **110,997×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.6e-03 | 3.6e-03 | 32.65 ms | **109,630×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | no | -1.0 | 1.5e-02 | 1.5e-02 | — | — |
| `twostage-cartesian-3` | no | -1.0 | 1.5e-02 | 1.5e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 1.5e-02 | 1.5e-02 | — | — |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.4e-03 | 1.4e-03 | 44.69 ms | **97,154×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.4e-03 | 1.4e-03 | 45.54 ms | **95,326×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.4e-03 | 1.4e-03 | 47.02 ms | **92,344×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.9e-03 | 3.9e-03 | 114.67 ms | **62,816×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.9e-03 | 3.9e-03 | 113.51 ms | **63,473×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.9e-03 | 3.9e-03 | 113.30 ms | **63,594×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 7.6e-04 | 7.6e-04 | 5.31 s | **98.7×** |
| `twostage-cartesian-3` | yes | -1.0 | 7.6e-04 | 7.6e-04 | 5.31 s | **98.4×** |
| `twostage-harmonic-5` | yes | -1.0 | 7.6e-04 | 7.6e-04 | 5.31 s | **98.5×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.4e-04 | 9.4e-04 | 4.88 s | **137×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.4e-04 | 9.4e-04 | 4.89 s | **137×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.4e-04 | 9.4e-04 | 4.88 s | **137×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 1.87 s | **159×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 1.87 s | **159×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 1.87 s | **159×** |

### lucy.ply · Triangle soup · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.6e-03 | 3.6e-03 | 32.07 ms | **111,223×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.6e-03 | 3.6e-03 | 31.62 ms | **112,938×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.6e-03 | 3.6e-03 | 32.53 ms | **109,640×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | no | -1.0 | 1.5e-02 | 1.5e-02 | — | — |
| `twostage-cartesian-3` | no | -1.0 | 1.5e-02 | 1.5e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 1.5e-02 | 1.5e-02 | — | — |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.4e-03 | 1.4e-03 | 43.04 ms | **100,561×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.4e-03 | 1.4e-03 | 44.72 ms | **96,791×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.4e-03 | 1.4e-03 | 44.36 ms | **97,587×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.9e-03 | 3.9e-03 | 113.24 ms | **63,516×** |
| `twostage-cartesian-3` | yes | -1.0 | 3.9e-03 | 3.9e-03 | 113.61 ms | **63,304×** |
| `twostage-harmonic-5` | yes | -1.0 | 3.9e-03 | 3.9e-03 | 114.66 ms | **62,724×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 6.5e-04 | 6.5e-04 | 5.26 s | **94.7×** |
| `twostage-cartesian-3` | yes | -1.0 | 6.5e-04 | 6.5e-04 | 5.27 s | **94.7×** |
| `twostage-harmonic-5` | yes | -1.0 | 6.5e-04 | 6.5e-04 | 5.27 s | **94.6×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 9.4e-04 | 9.4e-04 | 4.84 s | **133×** |
| `twostage-cartesian-3` | yes | -1.0 | 9.4e-04 | 9.4e-04 | 4.84 s | **133×** |
| `twostage-harmonic-5` | yes | -1.0 | 9.4e-04 | 9.4e-04 | 4.84 s | **133×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 1.84 s | **155×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 1.85 s | **155×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.5e-03 | 1.5e-03 | 1.85 s | **155×** |

### lucy.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Winding number forward

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 2.2e-03 | 2.2e-03 | 22.97 ms | **29,870×** |
| `twostage-cartesian-3` | yes | -1.0 | 2.2e-03 | 2.2e-03 | 23.34 ms | **29,402×** |
| `twostage-harmonic-5` | yes | -1.0 | 2.2e-03 | 2.2e-03 | 22.85 ms | **29,885×** |
#### Payload forward (D=4)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | no | -1.0 | 1.8e-02 | 1.8e-02 | — | — |
| `twostage-cartesian-3` | no | -1.0 | 1.8e-02 | 1.8e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 1.8e-02 | 1.8e-02 | — | — |
#### Query grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 5.7e-04 | 5.7e-04 | 38.98 ms | **25,907×** |
| `twostage-cartesian-3` | yes | -1.0 | 5.7e-04 | 5.7e-04 | 38.38 ms | **26,314×** |
| `twostage-harmonic-5` | yes | -1.0 | 5.7e-04 | 5.7e-04 | 37.81 ms | **26,709×** |
#### Query grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 4.4e-03 | 4.4e-03 | 136.13 ms | **29,750×** |
| `twostage-cartesian-3` | yes | -1.0 | 4.4e-03 | 4.4e-03 | 135.47 ms | **29,897×** |
| `twostage-harmonic-5` | yes | -1.0 | 4.4e-03 | 4.4e-03 | 137.64 ms | **29,424×** |
#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.1e-04 | 1.1e-04 | 1.22 s | **89.1×** |
| `twostage-cartesian-3` | yes | -1.0 | 8.8e-03 | 8.8e-03 | 139.44 ms | **781×** |
| `twostage-harmonic-5` | yes | -1.0 | 8.8e-03 | 8.8e-03 | 137.18 ms | **795×** |
#### Geometry grad (payload)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 1.8e-04 | 1.8e-04 | 1.11 s | **222×** |
| `twostage-cartesian-3` | yes | -1.0 | 1.8e-04 | 1.8e-04 | 1.11 s | **222×** |
| `twostage-harmonic-5` | yes | -1.0 | 1.8e-04 | 1.8e-04 | 1.11 s | **222×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed-split` | yes | -1.0 | 3.7e-04 | 3.7e-04 | 1.03 s | **93.3×** |
| `twostage-cartesian-3` | no | -1.0 | 1.3e-02 | 1.3e-02 | — | — |
| `twostage-harmonic-5` | no | -1.0 | 1.3e-02 | 1.3e-02 | — | — |


---

**Notes**

- *Brute* timings are measured on the small grid and extrapolated linearly in query count; brute force is exactly `O(N·M)`, so the extrapolation is exact up to constant overhead. Brute-force references are independent of the adjoint variant; shared references may be re-measured unless cached externally.
- *Fast* timings are the median end-to-end GPU time of one call, excluding the one-time setup listed under *One-time setup*.
- *RMS err* = `||fast − brute||₂ / √M`. *Rel. RMS* = `RMS err / RMS(brute)`, i.e. fraction of the reference magnitude.
- `β` is the Barnes–Hut opening criterion: lower β → more approximation (faster, less accurate), higher β → closer to brute force. `β = -1` selects the per-geometry default.
- Charts are supplemental SVG renderings of numeric tables. Cross-variant + joint aggregate charts are shown once per D + kind, not per mesh. Missing / failed values remain in tables but are omitted from log-scaled charts; equal-accuracy speed is not inferred at equal β.
- Variant comparisons are fair only at equal accuracy, mesh / kind / D / operation / seed / scene, with all unrelated `WINDER_*` settings cleared. `reversed-split` uses automatic query splitting; two-stage variants remove `WINDER_SPLIT`. `WINDER_TWOSTAGE_CACHE` is disabled.
