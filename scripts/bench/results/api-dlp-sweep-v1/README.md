# winder benchmarks

- **GPU:** NVIDIA GeForce RTX 4090 (sm_89, 128 SMs, 24 GB)
- **Software:** winder 0.1.0b6 · torch 2.13.0+cu132 (CUDA 13.2) · Python 3.12.6
- **Date:** 2026-12-14

## Summary charts

Focused **`dL/dp`** report; only summary charts, per-mesh + per-β tables follow. **Single equal-error mesh-many bar chart** per D: one vertical bar per method per mesh at `Rel. RMS ≤ target` (closest / no bar is not counted); runtime in ms; equal-error uses `_select_at_accuracy`. **β sweep per method**, one chart per method per D; `Rel. RMS` y vs per-call time x; all meshes + β; scatter points grouped by mesh. `dL/dp` output `[i,1]` belongs to point-normal `WindingFieldAdjoint.point_normal_gradients`, which computes `dL/dn` + `dL/dp`; no output-specific `dL/dp`-only kernel timing is claimed.

### D = 4 · Point cloud

![D=4 · Point cloud — `dL/dp` equal-error runtime per mesh + method](assets/focused-dlp-d4-pn-dlp-equal-accuracy-mesh.svg)

![D=4 · Point cloud `reversed` — `dL/dp` β sweep](assets/focused-dlp-d4-pn-reversed-dlp-beta-sweep.svg)

![D=4 · Point cloud `twostage` — `dL/dp` β sweep](assets/focused-dlp-d4-pn-twostage-dlp-beta-sweep.svg)

![D=4 · Point cloud `twostage-exact` — `dL/dp` β sweep](assets/focused-dlp-d4-pn-twostage-exact-dlp-beta-sweep.svg)

## Tables

### Point cloud · D = 4

#### Adjoint variant: `reversed`

Explicit reversed query-BVH adjoint (`method='reversed'`).

##### `dragon_vrip.ply`

Per-β records; `Summary` across meshes follows per kind + D + variant + β.

###### β = 2.0

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = 2.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 93.74 ms | 629.95 ms | 6.72× | 7.8e-01 | 8.8e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.1e+00 | 8.8e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.1e-05 | 1.0e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 94.29 ms |


##### Summary at β = 2.0

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | 6.72× | — | 8.8e-05 | 93.74 ms |


### Point cloud · D = 4

#### Adjoint variant: `twostage`

Explicit two-stage adjoint reusing the forward geometry BVH (`WindingField.geometry_gradients` / `PayloadField.payload_gradients`, harmonic rank-5).

##### `dragon_vrip.ply`

Per-β records; `Summary` across meshes follows per kind + D + variant + β.

###### β = 2.0

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = 2.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 23.87 ms | 629.26 ms | **26.4×** | 1.6e+01 | 1.8e-03 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.3e+01 | 1.8e-03 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.9e-03 | 3.7e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.73 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |


###### β = 3.0

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = 3.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 41.69 ms | 629.26 ms | **15.1×** | 2.8e+00 | 3.1e-04 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 3.9e+00 | 3.1e-04 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.1e-03 | 1.0e-03 |


###### β = 3.5

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = 3.5
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 53.01 ms | 629.26 ms | **11.9×** | 1.3e+00 | 1.5e-04 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.8e+00 | 1.5e-04 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 5.3e-04 | 5.1e-04 |


###### β = 4.0

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = 4.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 64.81 ms | 629.26 ms | 9.71× | 6.8e-01 | 7.6e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 9.6e-01 | 7.6e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 2.9e-04 | 2.8e-04 |


###### β = 5.0

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = 5.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 89.04 ms | 629.26 ms | 7.07× | 2.1e-01 | 2.4e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 3.0e-01 | 2.4e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 9.2e-05 | 8.8e-05 |


##### Summary at β = 2.0

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | **26.4×** | — | 3.7e-03 | 23.87 ms |


##### Summary at β = 3.0

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | **15.1×** | — | 1.0e-03 | 41.69 ms |


##### Summary at β = 3.5

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | **11.9×** | — | 5.1e-04 | 53.01 ms |


##### Summary at β = 4.0

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | 9.71× | — | 2.8e-04 | 64.81 ms |


##### Summary at β = 5.0

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | 7.07× | — | 8.8e-05 | 89.04 ms |


### Point cloud · D = 4

#### Adjoint variant: `twostage-exact`

Two-stage adjoint reusing the forward geometry BVH with `exact_transpose=True` (exact order-2 forward transpose, rank-3 `dL/dn`).

##### `dragon_vrip.ply`

Per-β records; `Summary` across meshes follows per kind + D + variant + β.

###### β = 2.0

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = 2.0
- **Adjoint variant:** `twostage-exact`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=True`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 23.80 ms | 630.10 ms | **26.5×** | 9.3e+01 | 1.0e-02 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.3e+02 | 1.0e-02 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.9e-03 | 3.7e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.67 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |


###### β = 3.0

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = 3.0
- **Adjoint variant:** `twostage-exact`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=True`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 41.71 ms | 630.10 ms | **15.1×** | 3.3e+01 | 3.7e-03 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 4.6e+01 | 3.7e-03 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.1e-03 | 1.0e-03 |


###### β = 3.5

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = 3.5
- **Adjoint variant:** `twostage-exact`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=True`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 53.21 ms | 630.10 ms | **11.8×** | 2.1e+01 | 2.3e-03 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 3.0e+01 | 2.3e-03 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 5.3e-04 | 5.1e-04 |


###### β = 4.0

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = 4.0
- **Adjoint variant:** `twostage-exact`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=True`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 63.91 ms | 630.10 ms | 9.86× | 1.4e+01 | 1.6e-03 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.0e+01 | 1.6e-03 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 2.9e-04 | 2.8e-04 |


###### β = 5.0

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = 5.0
- **Adjoint variant:** `twostage-exact`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=True`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 88.91 ms | 630.10 ms | 7.09× | 6.5e+00 | 7.3e-04 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 9.2e+00 | 7.3e-04 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 9.2e-05 | 8.8e-05 |


###### β = 6.0

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = 6.0
- **Adjoint variant:** `twostage-exact`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=True`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 114.98 ms | 630.10 ms | 5.48× | 3.3e+00 | 3.7e-04 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 4.6e+00 | 3.7e-04 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.3e-05 | 3.1e-05 |


##### Summary at β = 2.0

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | **26.5×** | — | 1.0e-02 | 23.80 ms |


##### Summary at β = 3.0

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | **15.1×** | — | 3.7e-03 | 41.71 ms |


##### Summary at β = 3.5

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | **11.8×** | — | 2.3e-03 | 53.21 ms |


##### Summary at β = 4.0

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | 9.86× | — | 1.6e-03 | 63.91 ms |


##### Summary at β = 5.0

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | 7.09× | — | 7.3e-04 | 88.91 ms |


##### Summary at β = 6.0

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | 5.48× | — | 3.7e-04 | 114.98 ms |


# Cross-variant comparisons at equal accuracy

### dragon_vrip.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.0001); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `reversed` | yes | 2.0 | 8.8e-05 | 8.8e-05 | 93.74 ms | 6.72× |
| `twostage` | yes | 4.0 | 7.6e-05 | 2.4e-05 | 64.81 ms | 9.71× |
| `twostage-exact` | no | 6.0 | 3.7e-04 | 3.7e-04 | — | — |


---

**Notes**

- *Brute* timings are measured on the small query set and extrapolated linearly in query count; brute force is exactly `O(N·M)`, so the extrapolation is exact up to constant overhead. Brute-force references are independent of the adjoint variant.
- *Fast* timings are the median end-to-end GPU time of one call, excluding the one-time setup listed under *One-time setup*.
- *RMS err* = `||fast − brute||₂ / √M`. *Rel. RMS* = `RMS err / RMS(brute)`, i.e. fraction of the reference magnitude. For point clouds, `dL/dn` (normals) and `dL/dp` (positions) are also reported separately.
- `β` is the Barnes–Hut opening criterion: lower β → more approximation (faster, less accurate), higher β → closer to brute force. `β = -1` selects calibrated defaults matched across reversed and two-stage adjoints.
- Charts are supplemental SVG renderings of numeric tables. Cross-variant + joint aggregate charts are shown once per D + kind, not per mesh. Missing / failed values remain in tables but are omitted from log-scaled charts; equal-accuracy speed is not inferred at equal β.
- Adjoint variants exercise the public Python API (`method='auto'`, `'reversed'`, `'twostage'`, `WindingField.geometry_gradients`, `PayloadField.payload_gradients`, `exact_transpose=True`) without environment variables.
