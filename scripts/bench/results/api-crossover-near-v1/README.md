# winder benchmarks

- **GPU:** NVIDIA GeForce RTX 4090 (sm_89, 128 SMs, 24 GB)
- **Software:** winder 0.1.0b6 · torch 2.13.0+cu132 (CUDA 13.2) · Python 3.12.6
- **Date:** 2026-12-14

## Summary charts

All charts are shown first; per-mesh + per-β numeric tables follow. **Joint plots are per payload dimension D + geometry kind, not per mesh.** Bars / aggregate values show the **median across meshes**, selecting one recorded β per mesh + variant + operation. When `target_rel_rms` is set, selection uses equal accuracy (`Rel. RMS ≤ target`) or closest accuracy; equal-accuracy bars require target actually reached. Meshes lacking finite data for a rendered statistic are omitted from that rendering, not counted as zero; tables retain missing / failed data. Select `--report-mode focused-dlp` for focused `dL/dp`-capable `point_normal_gradients`, equal-error + β-sweep charts.

### D = 4 · Point cloud

![D=4 · Point cloud — Fast time per call](assets/joint-d4-pn-fast.svg)

![D=4 · Point cloud — Speedup vs brute force](assets/joint-d4-pn-speedup.svg)

![D=4 · Point cloud — Relative accuracy](assets/joint-d4-pn-accuracy.svg)

## Tables

## Point-cloud adjoint API summary (β = -1)

### Scalar geometry gradients (`gg`, D = 4)

| Mesh | N | M | `auto` choice | `auto` | `reversed` | `twostage` | `auto` vs `rev` | `auto` `dL/dn` | `auto` `dL/dp` |
|:--|--:|--:|:--:|--:|--:|--:|--:|--:|--:|
| `bun_zipper_res4.ply` | 948 | 400,000 | `reversed` | 4.85 ms | 4.86 ms | 3.18 ms | 1.00× | 6.8e-06 | 1.0e-05 |
| `drill_shaft_zip.ply` | 1,288 | 400,000 | `reversed` | 5.79 ms | 5.59 ms | 3.69 ms | 0.97× | 3.1e-06 | 4.0e-06 |
| `bun_zipper_res3.ply` | 3,851 | 400,000 | `reversed` | 4.78 ms | 4.83 ms | 5.39 ms | 1.01× | 6.4e-06 | 1.2e-05 |
| `drill_shaft_vrip.ply` | 3,855 | 400,000 | `reversed` | 5.07 ms | 5.24 ms | 4.46 ms | 1.03× | 3.5e-06 | 4.4e-06 |
| `dragon_vrip_res4.ply` | 11,102 | 400,000 | `reversed` | 6.99 ms | 6.66 ms | 10.33 ms | 0.95× | 1.8e-05 | 7.8e-06 |
| `happy_vrip_res4.ply` | 15,536 | 400,000 | `reversed` | 6.51 ms | 6.89 ms | 12.22 ms | 1.06× | 1.5e-05 | 6.8e-06 |
| `bun_zipper_res2.ply` | 16,301 | 400,000 | `reversed` | 7.40 ms | 7.01 ms | 12.70 ms | 0.95× | 1.1e-05 | 1.2e-05 |
| `dragon_vrip_res3.ply` | 47,794 | 400,000 | `reversed` | 14.71 ms | 15.00 ms | 25.46 ms | 1.02× | 2.0e-05 | 9.0e-06 |
| `happy_vrip_res3.ply` | 67,240 | 400,000 | `reversed` | 19.89 ms | 19.63 ms | 29.09 ms | 0.99× | 1.9e-05 | 9.8e-06 |
| `bun_zipper.ply` | 69,451 | 400,000 | `reversed` | 17.78 ms | 16.53 ms | 28.98 ms | 0.93× | 1.1e-05 | 1.2e-05 |
| `dragon_vrip_res2.ply` | 202,520 | 400,000 | `reversed` | 49.31 ms | 49.31 ms | 51.85 ms | 1.00× | 1.6e-05 | 9.1e-06 |
| `happy_vrip_res2.ply` | 293,232 | 400,000 | `reversed` | 65.62 ms | 65.38 ms | 57.31 ms | 1.00× | 2.2e-05 | 6.4e-06 |
| `Armadillo.ply` | 345,944 | 400,000 | `twostage` | 51.48 ms | 68.57 ms | 51.05 ms | 1.33× | 1.7e-05 | 3.9e-05 |
| `dragon_vrip.ply` | 871,414 | 400,000 | `twostage` | 88.65 ms | 184.38 ms | 88.64 ms | 2.08× | 2.4e-05 | 8.8e-05 |
| `happy_vrip.ply` | 1,087,716 | 400,000 | `twostage` | 89.58 ms | 226.01 ms | 89.61 ms | 2.52× | 2.5e-05 | 1.1e-04 |
| `lucy.ply` | 28,055,742 | 400,000 | `twostage` | 279.90 ms | 5.67 s | 279.97 ms | **20.2×** | 1.9e-05 | 1.1e-04 |

### Payload gradients (`pg`, D = 4)

| Mesh | N | M | `auto` choice | `auto` | `reversed` | `twostage` | `auto` vs `rev` | `auto` Rel. RMS |
|:--|--:|--:|:--:|--:|--:|--:|--:|--:|
| `bun_zipper_res4.ply` | 948 | 400,000 | `reversed` | 7.96 ms | 7.93 ms | 2.21 ms | 1.00× | 7.8e-06 |
| `drill_shaft_zip.ply` | 1,288 | 400,000 | `reversed` | 8.61 ms | 8.54 ms | 2.39 ms | 0.99× | 2.8e-06 |
| `bun_zipper_res3.ply` | 3,851 | 400,000 | `reversed` | 6.05 ms | 5.95 ms | 5.00 ms | 0.98× | 6.6e-06 |
| `drill_shaft_vrip.ply` | 3,855 | 400,000 | `reversed` | 6.50 ms | 6.52 ms | 4.12 ms | 1.00× | 2.8e-06 |
| `dragon_vrip_res4.ply` | 11,102 | 400,000 | `reversed` | 6.93 ms | 6.81 ms | 12.27 ms | 0.98× | 3.4e-05 |
| `happy_vrip_res4.ply` | 15,536 | 400,000 | `reversed` | 6.26 ms | 6.38 ms | 15.73 ms | 1.02× | 4.9e-05 |
| `bun_zipper_res2.ply` | 16,301 | 400,000 | `reversed` | 7.39 ms | 7.31 ms | 16.73 ms | 0.99× | 4.3e-05 |
| `dragon_vrip_res3.ply` | 47,794 | 400,000 | `reversed` | 9.75 ms | 9.59 ms | 40.75 ms | 0.98× | 6.1e-05 |
| `happy_vrip_res3.ply` | 67,240 | 400,000 | `reversed` | 10.49 ms | 10.53 ms | 50.15 ms | 1.00× | 4.9e-05 |
| `bun_zipper.ply` | 69,451 | 400,000 | `reversed` | 10.55 ms | 10.06 ms | 50.10 ms | 0.95× | 4.1e-05 |
| `dragon_vrip_res2.ply` | 202,520 | 400,000 | `reversed` | 22.28 ms | 23.00 ms | 102.28 ms | 1.03× | 6.0e-05 |
| `happy_vrip_res2.ply` | 293,232 | 400,000 | `reversed` | 28.17 ms | 27.72 ms | 119.12 ms | 0.98× | 7.1e-05 |
| `Armadillo.ply` | 345,944 | 400,000 | `reversed` | 27.59 ms | 28.26 ms | 111.89 ms | 1.02× | 6.5e-05 |
| `dragon_vrip.ply` | 871,414 | 400,000 | `reversed` | 74.75 ms | 74.23 ms | 195.51 ms | 0.99× | 5.8e-05 |
| `happy_vrip.ply` | 1,087,716 | 400,000 | `reversed` | 90.35 ms | 90.66 ms | 200.90 ms | 1.00× | 6.6e-05 |
| `lucy.ply` | 28,055,742 | 400,000 | `twostage` | 518.89 ms | 2.29 s | 518.45 ms | 4.41× | 3.2e-04 |


### Point cloud · D = 4

#### Adjoint variant: `auto`

Default user API (`method='auto'`): reuses the forward BVH and picks reversed or two-stage automatically with calibrated defaults.

##### `Armadillo.ply`

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `twostage`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 51.48 ms | 280.79 ms | 5.45× | 2.7e-07 | 1.7e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 3.6e-07 | 1.7e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.0e-07 | 3.9e-05 |
| Payload grad | 27.59 ms | 258.16 ms | 9.36× | 1.6e-07 | 6.5e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.21 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 35.99 ms |


##### `bun_zipper.ply`

#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 17.78 ms | 106.85 ms | 6.01× | 1.3e-01 | 1.1e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.8e-01 | 1.1e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.6e-04 | 1.2e-05 |
| Payload grad | 10.55 ms | 101.36 ms | 9.61× | 5.5e-07 | 4.1e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 18.06 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 13.90 ms |


##### `bun_zipper_res2.ply`

#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 7.40 ms | 67.10 ms | 9.07× | 1.3e-01 | 1.1e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.8e-01 | 1.1e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 7.4e-04 | 1.2e-05 |
| Payload grad | 7.39 ms | 83.53 ms | **11.3×** | 2.5e-06 | 4.3e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 8.39 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 12.75 ms |


##### `bun_zipper_res3.ply`

#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 4.78 ms | 65.56 ms | **13.7×** | 8.0e-02 | 6.4e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.1e-01 | 6.4e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 2.9e-03 | 1.2e-05 |
| Payload grad | 6.05 ms | 82.64 ms | **13.7×** | 1.7e-06 | 6.6e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.68 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 13.79 ms |


##### `bun_zipper_res4.ply`

#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 4.85 ms | 65.25 ms | **13.5×** | 1.0e-01 | 6.8e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.4e-01 | 6.8e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.4e-02 | 1.0e-05 |
| Payload grad | 7.96 ms | 82.26 ms | **10.3×** | 1.0e-05 | 7.8e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.80 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 16.94 ms |


##### `dragon_vrip.ply`

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `twostage`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 88.65 ms | 629.84 ms | 7.10× | 2.1e-01 | 2.4e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 3.0e-01 | 2.4e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 9.2e-05 | 8.8e-05 |
| Payload grad | 74.75 ms | 573.83 ms | 7.68× | 8.0e-08 | 5.8e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.72 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 94.18 ms |


##### `dragon_vrip_res2.ply`

#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 49.31 ms | 190.80 ms | 3.87× | 1.3e-01 | 1.6e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.9e-01 | 1.6e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.3e-05 | 9.1e-06 |
| Payload grad | 22.28 ms | 178.45 ms | 8.01× | 2.8e-07 | 6.0e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 50.38 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 26.54 ms |


##### `dragon_vrip_res3.ply`

#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 14.71 ms | 79.70 ms | 5.42× | 1.7e-01 | 2.0e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.4e-01 | 2.0e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.3e-04 | 9.0e-06 |
| Payload grad | 9.75 ms | 86.25 ms | 8.85× | 1.2e-06 | 6.1e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 15.98 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 14.81 ms |


##### `dragon_vrip_res4.ply`

#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 6.99 ms | 64.14 ms | 9.18× | 1.6e-01 | 1.8e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.3e-01 | 1.8e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 5.2e-04 | 7.8e-06 |
| Payload grad | 6.93 ms | 81.45 ms | **11.8×** | 2.8e-06 | 3.4e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 7.66 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 16.55 ms |


##### `drill_shaft_vrip.ply`

#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 5.07 ms | 65.77 ms | **13.0×** | 5.0e+00 | 3.5e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 7.0e+00 | 3.5e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.9e-03 | 4.4e-06 |
| Payload grad | 6.50 ms | 83.74 ms | **12.9×** | 2.0e-07 | 2.8e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.95 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 16.07 ms |


##### `drill_shaft_zip.ply`

#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 5.79 ms | 63.36 ms | **10.9×** | 4.5e+00 | 3.1e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 6.3e+00 | 3.1e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 8.1e-03 | 4.0e-06 |
| Payload grad | 8.61 ms | 80.82 ms | 9.39× | 8.4e-07 | 2.8e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.80 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 17.04 ms |


##### `happy_vrip.ply`

#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `twostage`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 89.58 ms | 779.09 ms | 8.70× | 2.9e-01 | 2.5e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 4.0e-01 | 2.5e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.0e-04 | 1.1e-04 |
| Payload grad | 90.35 ms | 711.92 ms | 7.88× | 7.9e-08 | 6.6e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.75 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 110.38 ms |


##### `happy_vrip_res2.ply`

#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 65.62 ms | 236.23 ms | 3.60× | 2.5e-01 | 2.2e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 3.5e-01 | 2.2e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.6e-05 | 6.4e-06 |
| Payload grad | 28.17 ms | 217.34 ms | 7.71× | 2.2e-07 | 7.1e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 66.48 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 35.92 ms |


##### `happy_vrip_res3.ply`

#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 19.89 ms | 104.08 ms | 5.23× | 2.0e-01 | 1.9e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.8e-01 | 1.9e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.0e-04 | 9.8e-06 |
| Payload grad | 10.49 ms | 97.85 ms | 9.33× | 6.5e-07 | 4.9e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 20.53 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 15.84 ms |


##### `happy_vrip_res4.ply`

#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 6.51 ms | 66.83 ms | **10.3×** | 1.6e-01 | 1.5e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.3e-01 | 1.5e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.1e-04 | 6.8e-06 |
| Payload grad | 6.26 ms | 83.31 ms | **13.3×** | 2.7e-06 | 4.9e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 7.32 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 15.63 ms |


##### `lucy.ply`

#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 279.90 ms | 20.76 s | **74.2×** | 4.1e-09 | 1.9e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 5.8e-09 | 1.9e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 4.1e-10 | 1.1e-04 |
| Payload grad | 518.89 ms | 18.30 s | **35.3×** | 1.5e-08 | 3.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 30.39 ms |
| `PayloadField` (BVH build) | 42.58 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | — | — | 5.45× | 9.36× | 6.5e-05 | 79.07 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | — | — | 6.01× | 9.61× | 4.1e-05 | 28.32 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | — | — | 9.07× | **11.3×** | 4.3e-05 | 14.78 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | — | — | **13.7×** | **13.7×** | 1.2e-05 | 10.83 ms |
| `bun_zipper_res4.ply` | 948 | 453 | — | — | **13.5×** | **10.3×** | 1.0e-05 | 12.81 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | 7.10× | 7.68× | 8.8e-05 | 163.40 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | — | — | 3.87× | 8.01× | 6.0e-05 | 71.59 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | — | — | 5.42× | 8.85× | 6.1e-05 | 24.46 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | — | — | 9.18× | **11.8×** | 3.4e-05 | 13.92 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | — | — | **13.0×** | **12.9×** | 4.4e-06 | 11.57 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | — | — | **10.9×** | 9.39× | 4.0e-06 | 14.40 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | — | — | 8.70× | 7.88× | 1.1e-04 | 179.93 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | — | — | 3.60× | 7.71× | 7.1e-05 | 93.79 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | — | — | 5.23× | 9.33× | 4.9e-05 | 30.38 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | — | — | **10.3×** | **13.3×** | 4.9e-05 | 12.77 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | — | — | **74.2×** | **35.3×** | 3.2e-04 | 798.78 ms |

### Point cloud · D = 4

#### Adjoint variant: `reversed`

Explicit reversed query-BVH adjoint (`method='reversed'`).

##### `Armadillo.ply`

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 68.57 ms | 282.00 ms | 4.11× | 2.5e-07 | 1.6e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 3.5e-07 | 1.6e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.3e-08 | 1.3e-05 |
| Payload grad | 28.26 ms | 260.86 ms | 9.23× | 1.6e-07 | 6.5e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 70.07 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 33.69 ms |


##### `bun_zipper.ply`

#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 16.53 ms | 104.00 ms | 6.29× | 1.3e-01 | 1.1e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.8e-01 | 1.1e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.6e-04 | 1.2e-05 |
| Payload grad | 10.06 ms | 97.32 ms | 9.67× | 5.5e-07 | 4.1e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 17.95 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 12.95 ms |


##### `bun_zipper_res2.ply`

#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 7.01 ms | 67.55 ms | 9.64× | 1.3e-01 | 1.1e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.8e-01 | 1.1e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 7.4e-04 | 1.2e-05 |
| Payload grad | 7.31 ms | 83.53 ms | **11.4×** | 2.5e-06 | 4.3e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 8.42 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 12.98 ms |


##### `bun_zipper_res3.ply`

#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 4.83 ms | 67.64 ms | **14.0×** | 8.0e-02 | 6.4e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.1e-01 | 6.4e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 2.9e-03 | 1.2e-05 |
| Payload grad | 5.95 ms | 82.82 ms | **13.9×** | 1.7e-06 | 6.6e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.90 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 13.80 ms |


##### `bun_zipper_res4.ply`

#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 4.86 ms | 69.89 ms | **14.4×** | 1.0e-01 | 6.8e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.4e-01 | 6.8e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.4e-02 | 1.0e-05 |
| Payload grad | 7.93 ms | 87.39 ms | **11.0×** | 1.0e-05 | 7.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.76 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 16.79 ms |


##### `dragon_vrip.ply`

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 184.38 ms | 626.80 ms | 3.40× | 1.1e-01 | 1.2e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.5e-01 | 1.2e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 9.1e-06 | 8.7e-06 |
| Payload grad | 74.23 ms | 570.43 ms | 7.68× | 8.0e-08 | 5.8e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 185.61 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 94.36 ms |


##### `dragon_vrip_res2.ply`

#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 49.31 ms | 190.80 ms | 3.87× | 1.3e-01 | 1.6e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.9e-01 | 1.6e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.3e-05 | 9.1e-06 |
| Payload grad | 23.00 ms | 178.45 ms | 7.76× | 2.8e-07 | 6.0e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 49.08 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 26.61 ms |


##### `dragon_vrip_res3.ply`

#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 15.00 ms | 80.77 ms | 5.38× | 1.7e-01 | 2.0e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.4e-01 | 2.0e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.3e-04 | 9.0e-06 |
| Payload grad | 9.59 ms | 87.99 ms | 9.18× | 1.2e-06 | 6.1e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 16.24 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 15.14 ms |


##### `dragon_vrip_res4.ply`

#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 6.66 ms | 63.48 ms | 9.53× | 1.6e-01 | 1.8e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.3e-01 | 1.8e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 5.2e-04 | 7.8e-06 |
| Payload grad | 6.81 ms | 79.66 ms | **11.7×** | 2.8e-06 | 3.4e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 7.61 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 16.63 ms |


##### `drill_shaft_vrip.ply`

#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 5.24 ms | 63.94 ms | **12.2×** | 5.0e+00 | 3.5e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 7.0e+00 | 3.5e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.9e-03 | 4.4e-06 |
| Payload grad | 6.52 ms | 80.90 ms | **12.4×** | 2.0e-07 | 2.8e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.77 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 15.21 ms |


##### `drill_shaft_zip.ply`

#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 5.59 ms | 63.65 ms | **11.4×** | 4.5e+00 | 3.1e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 6.3e+00 | 3.1e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 8.1e-03 | 4.0e-06 |
| Payload grad | 8.54 ms | 79.67 ms | 9.33× | 8.5e-07 | 2.8e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.72 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 18.47 ms |


##### `happy_vrip.ply`

#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 226.01 ms | 799.10 ms | 3.54× | 2.7e-01 | 2.4e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 3.8e-01 | 2.4e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 6.2e-06 | 6.5e-06 |
| Payload grad | 90.66 ms | 741.60 ms | 8.18× | 7.9e-08 | 6.6e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 225.80 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 111.56 ms |


##### `happy_vrip_res2.ply`

#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 65.38 ms | 234.86 ms | 3.59× | 2.5e-01 | 2.2e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 3.5e-01 | 2.2e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.6e-05 | 6.4e-06 |
| Payload grad | 27.72 ms | 218.20 ms | 7.87× | 2.2e-07 | 7.1e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 67.19 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 34.38 ms |


##### `happy_vrip_res3.ply`

#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 19.63 ms | 104.68 ms | 5.33× | 2.0e-01 | 1.9e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.8e-01 | 1.9e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.0e-04 | 9.8e-06 |
| Payload grad | 10.53 ms | 99.41 ms | 9.44× | 6.5e-07 | 4.9e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 21.14 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 16.25 ms |


##### `happy_vrip_res4.ply`

#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 6.89 ms | 73.48 ms | **10.7×** | 1.6e-01 | 1.5e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.3e-01 | 1.5e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.1e-04 | 6.8e-06 |
| Payload grad | 6.38 ms | 84.48 ms | **13.2×** | 2.7e-06 | 4.9e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 8.09 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 15.55 ms |


##### `lucy.ply`

#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 5.67 s | 20.91 s | 3.69× | 3.6e-09 | 1.7e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 5.1e-09 | 1.7e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.0e-11 | 7.8e-06 |
| Payload grad | 2.29 s | 18.40 s | 8.04× | 8.3e-09 | 1.8e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.66 s |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 2.68 s |


##### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | — | — | 4.11× | 9.23× | 6.5e-05 | 96.83 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | — | — | 6.29× | 9.67× | 4.1e-05 | 26.59 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | — | — | 9.64× | **11.4×** | 4.3e-05 | 14.32 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | — | — | **14.0×** | **13.9×** | 1.2e-05 | 10.79 ms |
| `bun_zipper_res4.ply` | 948 | 453 | — | — | **14.4×** | **11.0×** | 1.0e-05 | 12.79 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | 3.40× | 7.68× | 5.8e-05 | 258.62 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | — | — | 3.87× | 7.76× | 6.0e-05 | 72.31 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | — | — | 5.38× | 9.18× | 6.1e-05 | 24.59 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | — | — | 9.53× | **11.7×** | 3.4e-05 | 13.47 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | — | — | **12.2×** | **12.4×** | 4.4e-06 | 11.76 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | — | — | **11.4×** | 9.33× | 4.0e-06 | 14.13 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | — | — | 3.54× | 8.18× | 6.6e-05 | 316.67 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | — | — | 3.59× | 7.87× | 7.1e-05 | 93.10 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | — | — | 5.33× | 9.44× | 4.9e-05 | 30.16 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | — | — | **10.7×** | **13.2×** | 4.9e-05 | 13.26 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | — | — | 3.69× | 8.04× | 1.8e-04 | 7.96 s |

### Point cloud · D = 4

#### Adjoint variant: `twostage`

Explicit two-stage adjoint reusing the forward geometry BVH (`WindingField.geometry_gradients` / `PayloadField.payload_gradients`, harmonic rank-5).

##### `Armadillo.ply`

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 51.05 ms | 281.10 ms | 5.51× | 2.7e-07 | 1.7e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 3.6e-07 | 1.7e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.0e-07 | 3.9e-05 |
| Payload grad | 111.89 ms | 260.16 ms | 2.33× | 3.6e-07 | 1.5e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.03 ms |
| `PayloadField` (BVH build) | 1.13 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `bun_zipper.ply`

#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 28.98 ms | 104.58 ms | 3.61× | 1.0e-01 | 8.9e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.5e-01 | 8.9e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.5e-04 | 1.1e-05 |
| Payload grad | 50.10 ms | 97.09 ms | 1.94× | 7.4e-07 | 5.5e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.89 ms |
| `PayloadField` (BVH build) | 0.98 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `bun_zipper_res2.ply`

#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 12.70 ms | 66.88 ms | 5.27× | 8.7e-02 | 7.2e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.2e-01 | 7.2e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 6.7e-04 | 1.1e-05 |
| Payload grad | 16.73 ms | 83.53 ms | 4.99× | 1.8e-06 | 3.0e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.89 ms |
| `PayloadField` (BVH build) | 0.95 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `bun_zipper_res3.ply`

#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 5.39 ms | 66.89 ms | **12.4×** | 7.8e-02 | 6.2e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.1e-01 | 6.2e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 2.5e-03 | 1.0e-05 |
| Payload grad | 5.00 ms | 83.44 ms | **16.7×** | 2.5e-06 | 9.5e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.88 ms |
| `PayloadField` (BVH build) | 0.89 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `bun_zipper_res4.ply`

#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 3.18 ms | 66.38 ms | **20.9×** | 9.2e-02 | 6.2e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.3e-01 | 6.2e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.2e-02 | 8.7e-06 |
| Payload grad | 2.21 ms | 84.16 ms | **38.0×** | 8.3e-06 | 6.4e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.78 ms |
| `PayloadField` (BVH build) | 0.83 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `dragon_vrip.ply`

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 88.64 ms | 626.81 ms | 7.07× | 2.1e-01 | 2.4e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 3.0e-01 | 2.4e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 9.2e-05 | 8.8e-05 |
| Payload grad | 195.51 ms | 585.49 ms | 2.99× | 3.2e-07 | 2.4e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.66 ms |
| `PayloadField` (BVH build) | 2.24 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `dragon_vrip_res2.ply`

#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 51.85 ms | 189.70 ms | 3.66× | 1.1e-01 | 1.3e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.6e-01 | 1.3e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 9.0e-05 | 2.5e-05 |
| Payload grad | 102.28 ms | 177.50 ms | 1.74× | 6.1e-07 | 1.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.92 ms |
| `PayloadField` (BVH build) | 1.50 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `dragon_vrip_res3.ply`

#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 25.46 ms | 80.24 ms | 3.15× | 6.9e-02 | 8.1e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 9.7e-02 | 8.1e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.6e-04 | 1.1e-05 |
| Payload grad | 40.75 ms | 87.45 ms | 2.15× | 1.4e-06 | 7.2e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.86 ms |
| `PayloadField` (BVH build) | 0.92 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `dragon_vrip_res4.ply`

#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 10.33 ms | 64.36 ms | 6.23× | 5.0e-02 | 5.7e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 7.1e-02 | 5.7e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 5.3e-04 | 7.9e-06 |
| Payload grad | 12.27 ms | 81.76 ms | 6.66× | 2.3e-06 | 2.8e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.83 ms |
| `PayloadField` (BVH build) | 0.86 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `drill_shaft_vrip.ply`

#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 4.46 ms | 65.23 ms | **14.6×** | 5.3e+00 | 3.7e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 7.4e+00 | 3.7e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.8e-03 | 4.0e-06 |
| Payload grad | 4.12 ms | 79.92 ms | **19.4×** | 1.1e-06 | 1.5e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.87 ms |
| `PayloadField` (BVH build) | 0.86 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `drill_shaft_zip.ply`

#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 3.69 ms | 71.53 ms | **19.4×** | 4.0e+00 | 2.8e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 5.6e+00 | 2.8e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 6.5e-03 | 3.2e-06 |
| Payload grad | 2.39 ms | 86.35 ms | **36.1×** | 2.5e-06 | 8.1e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.74 ms |
| `PayloadField` (BVH build) | 0.82 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `happy_vrip.ply`

#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 89.61 ms | 779.72 ms | 8.70× | 2.9e-01 | 2.5e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 4.0e-01 | 2.5e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.0e-04 | 1.1e-04 |
| Payload grad | 200.90 ms | 707.40 ms | 3.52× | 3.3e-07 | 2.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.70 ms |
| `PayloadField` (BVH build) | 2.34 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `happy_vrip_res2.ply`

#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 57.31 ms | 234.31 ms | 4.09× | 1.8e-01 | 1.6e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.5e-01 | 1.6e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.1e-04 | 4.1e-05 |
| Payload grad | 119.12 ms | 216.86 ms | 1.82× | 5.3e-07 | 1.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.47 ms |
| `PayloadField` (BVH build) | 1.55 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `happy_vrip_res3.ply`

#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 29.09 ms | 105.57 ms | 3.63× | 9.8e-02 | 9.4e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.4e-01 | 9.4e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.3e-04 | 1.3e-05 |
| Payload grad | 50.15 ms | 97.16 ms | 1.94× | 1.1e-06 | 8.5e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.89 ms |
| `PayloadField` (BVH build) | 0.97 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `happy_vrip_res4.ply`

#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 12.22 ms | 66.42 ms | 5.43× | 6.1e-02 | 5.6e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 8.6e-02 | 5.6e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.1e-04 | 6.6e-06 |
| Payload grad | 15.73 ms | 82.32 ms | 5.23× | 2.3e-06 | 4.1e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.88 ms |
| `PayloadField` (BVH build) | 0.93 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `lucy.ply`

#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast queries:** near-surface (400,000 queries)  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** near-surface (4,096 queries) (timings extrapolated ×97.7)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 279.97 ms | 20.89 s | **74.6×** | 4.1e-09 | 1.9e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 5.8e-09 | 1.9e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 4.1e-10 | 1.1e-04 |
| Payload grad | 518.45 ms | 18.38 s | **35.5×** | 1.5e-08 | 3.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 33.80 ms |
| `PayloadField` (BVH build) | 42.88 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | — | — | 5.51× | 2.33× | 1.5e-04 | 162.94 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | — | — | 3.61× | 1.94× | 5.5e-05 | 79.09 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | — | — | 5.27× | 4.99× | 3.0e-05 | 29.43 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | — | — | **12.4×** | **16.7×** | 1.0e-05 | 10.39 ms |
| `bun_zipper_res4.ply` | 948 | 453 | — | — | **20.9×** | **38.0×** | 8.7e-06 | 5.39 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | 7.07× | 2.99× | 2.4e-04 | 284.15 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | — | — | 3.66× | 1.74× | 1.3e-04 | 154.13 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | — | — | 3.15× | 2.15× | 7.2e-05 | 66.21 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | — | — | 6.23× | 6.66× | 2.8e-05 | 22.60 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | — | — | **14.6×** | **19.4×** | 1.5e-05 | 8.58 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | — | — | **19.4×** | **36.1×** | 8.1e-06 | 6.09 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | — | — | 8.70× | 3.52× | 2.7e-04 | 290.51 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | — | — | 4.09× | 1.82× | 1.7e-04 | 176.43 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | — | — | 3.63× | 1.94× | 8.5e-05 | 79.23 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | — | — | 5.43× | 5.23× | 4.1e-05 | 27.95 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | — | — | **74.6×** | **35.5×** | 3.2e-04 | 798.42 ms |

# Cross-variant comparisons at equal accuracy

### Armadillo.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 1.7e-05 | 1.7e-05 | 51.48 ms | 5.45× |
| `reversed` | yes | -1.0 | 1.6e-05 | 1.6e-05 | 68.57 ms | 4.11× |
| `twostage` | yes | -1.0 | 1.7e-05 | 1.7e-05 | 51.05 ms | 5.51× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 6.5e-05 | 6.5e-05 | 27.59 ms | 9.36× |
| `reversed` | yes | -1.0 | 6.5e-05 | 6.5e-05 | 28.26 ms | 9.23× |
| `twostage` | yes | -1.0 | 1.5e-04 | 1.5e-04 | 111.89 ms | 2.33× |

### bun_zipper.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 1.1e-05 | 1.1e-05 | 17.78 ms | 6.01× |
| `reversed` | yes | -1.0 | 1.1e-05 | 1.1e-05 | 16.53 ms | 6.29× |
| `twostage` | yes | -1.0 | 8.9e-06 | 8.9e-06 | 28.98 ms | 3.61× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 4.1e-05 | 4.1e-05 | 10.55 ms | 9.61× |
| `reversed` | yes | -1.0 | 4.1e-05 | 4.1e-05 | 10.06 ms | 9.67× |
| `twostage` | yes | -1.0 | 5.5e-05 | 5.5e-05 | 50.10 ms | 1.94× |

### bun_zipper_res2.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 1.1e-05 | 1.1e-05 | 7.40 ms | 9.07× |
| `reversed` | yes | -1.0 | 1.1e-05 | 1.1e-05 | 7.01 ms | 9.64× |
| `twostage` | yes | -1.0 | 7.2e-06 | 7.2e-06 | 12.70 ms | 5.27× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 4.3e-05 | 4.3e-05 | 7.39 ms | **11.3×** |
| `reversed` | yes | -1.0 | 4.3e-05 | 4.3e-05 | 7.31 ms | **11.4×** |
| `twostage` | yes | -1.0 | 3.0e-05 | 3.0e-05 | 16.73 ms | 4.99× |

### bun_zipper_res3.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 6.4e-06 | 6.4e-06 | 4.78 ms | **13.7×** |
| `reversed` | yes | -1.0 | 6.4e-06 | 6.4e-06 | 4.83 ms | **14.0×** |
| `twostage` | yes | -1.0 | 6.2e-06 | 6.2e-06 | 5.39 ms | **12.4×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 6.6e-06 | 6.6e-06 | 6.05 ms | **13.7×** |
| `reversed` | yes | -1.0 | 6.6e-06 | 6.6e-06 | 5.95 ms | **13.9×** |
| `twostage` | yes | -1.0 | 9.5e-06 | 9.5e-06 | 5.00 ms | **16.7×** |

### bun_zipper_res4.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 6.8e-06 | 6.8e-06 | 4.85 ms | **13.5×** |
| `reversed` | yes | -1.0 | 6.8e-06 | 6.8e-06 | 4.86 ms | **14.4×** |
| `twostage` | yes | -1.0 | 6.2e-06 | 6.2e-06 | 3.18 ms | **20.9×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 7.8e-06 | 7.8e-06 | 7.96 ms | **10.3×** |
| `reversed` | yes | -1.0 | 7.9e-06 | 7.9e-06 | 7.93 ms | **11.0×** |
| `twostage` | yes | -1.0 | 6.4e-06 | 6.4e-06 | 2.21 ms | **38.0×** |

### dragon_vrip.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.4e-05 | 2.4e-05 | 88.65 ms | 7.10× |
| `reversed` | yes | -1.0 | 1.2e-05 | 1.2e-05 | 184.38 ms | 3.40× |
| `twostage` | yes | -1.0 | 2.4e-05 | 2.4e-05 | 88.64 ms | 7.07× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 5.8e-05 | 5.8e-05 | 74.75 ms | 7.68× |
| `reversed` | yes | -1.0 | 5.8e-05 | 5.8e-05 | 74.23 ms | 7.68× |
| `twostage` | yes | -1.0 | 2.4e-04 | 2.4e-04 | 195.51 ms | 2.99× |

### dragon_vrip_res2.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 1.6e-05 | 1.6e-05 | 49.31 ms | 3.87× |
| `reversed` | yes | -1.0 | 1.6e-05 | 1.6e-05 | 49.31 ms | 3.87× |
| `twostage` | yes | -1.0 | 1.3e-05 | 1.3e-05 | 51.85 ms | 3.66× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 6.0e-05 | 6.0e-05 | 22.28 ms | 8.01× |
| `reversed` | yes | -1.0 | 6.0e-05 | 6.0e-05 | 23.00 ms | 7.76× |
| `twostage` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 102.28 ms | 1.74× |

### dragon_vrip_res3.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.0e-05 | 2.0e-05 | 14.71 ms | 5.42× |
| `reversed` | yes | -1.0 | 2.0e-05 | 2.0e-05 | 15.00 ms | 5.38× |
| `twostage` | yes | -1.0 | 8.1e-06 | 8.1e-06 | 25.46 ms | 3.15× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 6.1e-05 | 6.1e-05 | 9.75 ms | 8.85× |
| `reversed` | yes | -1.0 | 6.1e-05 | 6.1e-05 | 9.59 ms | 9.18× |
| `twostage` | yes | -1.0 | 7.2e-05 | 7.2e-05 | 40.75 ms | 2.15× |

### dragon_vrip_res4.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 1.8e-05 | 1.8e-05 | 6.99 ms | 9.18× |
| `reversed` | yes | -1.0 | 1.8e-05 | 1.8e-05 | 6.66 ms | 9.53× |
| `twostage` | yes | -1.0 | 5.7e-06 | 5.7e-06 | 10.33 ms | 6.23× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 3.4e-05 | 3.4e-05 | 6.93 ms | **11.8×** |
| `reversed` | yes | -1.0 | 3.4e-05 | 3.4e-05 | 6.81 ms | **11.7×** |
| `twostage` | yes | -1.0 | 2.8e-05 | 2.8e-05 | 12.27 ms | 6.66× |

### drill_shaft_vrip.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 3.5e-06 | 3.5e-06 | 5.07 ms | **13.0×** |
| `reversed` | yes | -1.0 | 3.5e-06 | 3.5e-06 | 5.24 ms | **12.2×** |
| `twostage` | yes | -1.0 | 3.7e-06 | 3.7e-06 | 4.46 ms | **14.6×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.8e-06 | 2.8e-06 | 6.50 ms | **12.9×** |
| `reversed` | yes | -1.0 | 2.8e-06 | 2.8e-06 | 6.52 ms | **12.4×** |
| `twostage` | yes | -1.0 | 1.5e-05 | 1.5e-05 | 4.12 ms | **19.4×** |

### drill_shaft_zip.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 3.1e-06 | 3.1e-06 | 5.79 ms | **10.9×** |
| `reversed` | yes | -1.0 | 3.1e-06 | 3.1e-06 | 5.59 ms | **11.4×** |
| `twostage` | yes | -1.0 | 2.8e-06 | 2.8e-06 | 3.69 ms | **19.4×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.8e-06 | 2.8e-06 | 8.61 ms | 9.39× |
| `reversed` | yes | -1.0 | 2.8e-06 | 2.8e-06 | 8.54 ms | 9.33× |
| `twostage` | yes | -1.0 | 8.1e-06 | 8.1e-06 | 2.39 ms | **36.1×** |

### happy_vrip.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.5e-05 | 2.5e-05 | 89.58 ms | 8.70× |
| `reversed` | yes | -1.0 | 2.4e-05 | 2.4e-05 | 226.01 ms | 3.54× |
| `twostage` | yes | -1.0 | 2.5e-05 | 2.5e-05 | 89.61 ms | 8.70× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 6.6e-05 | 6.6e-05 | 90.35 ms | 7.88× |
| `reversed` | yes | -1.0 | 6.6e-05 | 6.6e-05 | 90.66 ms | 8.18× |
| `twostage` | yes | -1.0 | 2.7e-04 | 2.7e-04 | 200.90 ms | 3.52× |

### happy_vrip_res2.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.2e-05 | 2.2e-05 | 65.62 ms | 3.60× |
| `reversed` | yes | -1.0 | 2.2e-05 | 2.2e-05 | 65.38 ms | 3.59× |
| `twostage` | yes | -1.0 | 1.6e-05 | 1.6e-05 | 57.31 ms | 4.09× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 7.1e-05 | 7.1e-05 | 28.17 ms | 7.71× |
| `reversed` | yes | -1.0 | 7.1e-05 | 7.1e-05 | 27.72 ms | 7.87× |
| `twostage` | yes | -1.0 | 1.7e-04 | 1.7e-04 | 119.12 ms | 1.82× |

### happy_vrip_res3.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 1.9e-05 | 1.9e-05 | 19.89 ms | 5.23× |
| `reversed` | yes | -1.0 | 1.9e-05 | 1.9e-05 | 19.63 ms | 5.33× |
| `twostage` | yes | -1.0 | 9.4e-06 | 9.4e-06 | 29.09 ms | 3.63× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 4.9e-05 | 4.9e-05 | 10.49 ms | 9.33× |
| `reversed` | yes | -1.0 | 4.9e-05 | 4.9e-05 | 10.53 ms | 9.44× |
| `twostage` | yes | -1.0 | 8.5e-05 | 8.5e-05 | 50.15 ms | 1.94× |

### happy_vrip_res4.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 1.5e-05 | 1.5e-05 | 6.51 ms | **10.3×** |
| `reversed` | yes | -1.0 | 1.5e-05 | 1.5e-05 | 6.89 ms | **10.7×** |
| `twostage` | yes | -1.0 | 5.6e-06 | 5.6e-06 | 12.22 ms | 5.43× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 4.9e-05 | 4.9e-05 | 6.26 ms | **13.3×** |
| `reversed` | yes | -1.0 | 4.9e-05 | 4.9e-05 | 6.38 ms | **13.2×** |
| `twostage` | yes | -1.0 | 4.1e-05 | 4.1e-05 | 15.73 ms | 5.23× |

### lucy.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 1.9e-05 | 1.9e-05 | 279.90 ms | **74.2×** |
| `reversed` | yes | -1.0 | 1.7e-05 | 1.7e-05 | 5.67 s | 3.69× |
| `twostage` | yes | -1.0 | 1.9e-05 | 1.9e-05 | 279.97 ms | **74.6×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 3.2e-04 | 3.2e-04 | 518.89 ms | **35.3×** |
| `reversed` | yes | -1.0 | 1.8e-04 | 1.8e-04 | 2.29 s | 8.04× |
| `twostage` | yes | -1.0 | 3.2e-04 | 3.2e-04 | 518.45 ms | **35.5×** |


---

**Notes**

- *Brute* timings are measured on the small query set and extrapolated linearly in query count; brute force is exactly `O(N·M)`, so the extrapolation is exact up to constant overhead. Brute-force references are independent of the adjoint variant.
- *Fast* timings are the median end-to-end GPU time of one call, excluding the one-time setup listed under *One-time setup*.
- *RMS err* = `||fast − brute||₂ / √M`. *Rel. RMS* = `RMS err / RMS(brute)`, i.e. fraction of the reference magnitude. For point clouds, `dL/dn` (normals) and `dL/dp` (positions) are also reported separately.
- `β` is the Barnes–Hut opening criterion: lower β → more approximation (faster, less accurate), higher β → closer to brute force. `β = -1` selects calibrated defaults matched across reversed and two-stage adjoints.
- Charts are supplemental SVG renderings of numeric tables. Cross-variant + joint aggregate charts are shown once per D + kind, not per mesh. Missing / failed values remain in tables but are omitted from log-scaled charts; equal-accuracy speed is not inferred at equal β.
- Adjoint variants exercise the public Python API (`method='auto'`, `'reversed'`, `'twostage'`, `WindingField.geometry_gradients`, `PayloadField.payload_gradients`, `exact_transpose=True`) without environment variables.
