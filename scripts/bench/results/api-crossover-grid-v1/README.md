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
| `bun_zipper_res4.ply` | 948 | 2,097,152 | `reversed` | 3.98 ms | 3.88 ms | 14.91 ms | 0.97× | 6.2e-06 | 7.4e-06 |
| `drill_shaft_zip.ply` | 1,288 | 2,097,152 | `reversed` | 2.66 ms | 2.71 ms | 14.77 ms | 1.02× | 5.7e-06 | 1.0e-05 |
| `bun_zipper_res3.ply` | 3,851 | 2,097,152 | `reversed` | 3.75 ms | 3.81 ms | 26.54 ms | 1.02× | 8.5e-06 | 9.7e-06 |
| `drill_shaft_vrip.ply` | 3,855 | 2,097,152 | `reversed` | 1.65 ms | 1.65 ms | 15.65 ms | 1.00× | 2.7e-06 | 5.6e-06 |
| `dragon_vrip_res4.ply` | 11,102 | 2,097,152 | `reversed` | 3.68 ms | 3.94 ms | 44.64 ms | 1.07× | 5.9e-05 | 1.8e-05 |
| `happy_vrip_res4.ply` | 15,536 | 2,097,152 | `reversed` | 3.98 ms | 4.16 ms | 43.34 ms | 1.05× | 7.1e-05 | 1.5e-05 |
| `bun_zipper_res2.ply` | 16,301 | 2,097,152 | `reversed` | 4.02 ms | 4.02 ms | 55.79 ms | 1.00× | 9.7e-05 | 1.7e-05 |
| `dragon_vrip_res3.ply` | 47,794 | 2,097,152 | `reversed` | 6.50 ms | 6.57 ms | 83.94 ms | 1.01× | 1.0e-04 | 1.1e-05 |
| `happy_vrip_res3.ply` | 67,240 | 2,097,152 | `reversed` | 6.24 ms | 6.36 ms | 76.61 ms | 1.02× | 7.2e-05 | 9.9e-06 |
| `bun_zipper.ply` | 69,451 | 2,097,152 | `reversed` | 7.58 ms | 7.33 ms | 113.56 ms | 0.97× | 1.1e-04 | 1.2e-05 |
| `dragon_vrip_res2.ply` | 202,520 | 2,097,152 | `reversed` | 12.67 ms | 12.55 ms | 113.64 ms | 0.99× | 1.0e-04 | 1.1e-05 |
| `happy_vrip_res2.ply` | 293,232 | 2,097,152 | `reversed` | 16.62 ms | 16.02 ms | 95.26 ms | 0.96× | 7.0e-05 | 1.3e-05 |
| `Armadillo.ply` | 345,944 | 2,097,152 | `reversed` | 18.64 ms | 18.91 ms | 129.46 ms | 1.01× | 1.0e-04 | 1.4e-05 |
| `dragon_vrip.ply` | 871,414 | 2,097,152 | `reversed` | 42.27 ms | 42.48 ms | 163.51 ms | 1.00× | 1.0e-04 | 1.4e-05 |
| `happy_vrip.ply` | 1,087,716 | 2,097,152 | `reversed` | 51.36 ms | 51.43 ms | 126.09 ms | 1.00× | 6.9e-05 | 1.8e-05 |
| `lucy.ply` | 28,055,742 | 2,097,152 | `twostage` | 206.99 ms | 1.22 s | 208.79 ms | 5.92× | 2.4e-05 | 1.4e-04 |

### Payload gradients (`pg`, D = 4)

| Mesh | N | M | `auto` choice | `auto` | `reversed` | `twostage` | `auto` vs `rev` | `auto` Rel. RMS |
|:--|--:|--:|:--:|--:|--:|--:|--:|--:|
| `bun_zipper_res4.ply` | 948 | 2,097,152 | `reversed` | 5.85 ms | 5.75 ms | 8.34 ms | 0.98× | 8.6e-06 |
| `drill_shaft_zip.ply` | 1,288 | 2,097,152 | `reversed` | 3.57 ms | 3.67 ms | 9.98 ms | 1.03× | 1.1e-05 |
| `bun_zipper_res3.ply` | 3,851 | 2,097,152 | `reversed` | 5.14 ms | 5.05 ms | 21.46 ms | 0.98× | 6.0e-06 |
| `drill_shaft_vrip.ply` | 3,855 | 2,097,152 | `reversed` | 1.69 ms | 1.73 ms | 12.39 ms | 1.03× | 2.1e-06 |
| `dragon_vrip_res4.ply` | 11,102 | 2,097,152 | `reversed` | 4.13 ms | 4.07 ms | 52.20 ms | 0.99× | 1.5e-04 |
| `happy_vrip_res4.ply` | 15,536 | 2,097,152 | `reversed` | 4.33 ms | 4.31 ms | 62.80 ms | 1.00× | 1.9e-04 |
| `bun_zipper_res2.ply` | 16,301 | 2,097,152 | `reversed` | 4.34 ms | 4.39 ms | 74.89 ms | 1.01× | 2.1e-04 |
| `dragon_vrip_res3.ply` | 47,794 | 2,097,152 | `reversed` | 6.37 ms | 6.49 ms | 146.18 ms | 1.02× | 2.4e-04 |
| `happy_vrip_res3.ply` | 67,240 | 2,097,152 | `reversed` | 5.75 ms | 5.80 ms | 141.58 ms | 1.01× | 2.0e-04 |
| `bun_zipper.ply` | 69,451 | 2,097,152 | `reversed` | 6.80 ms | 6.45 ms | 198.95 ms | 0.95× | 2.3e-04 |
| `dragon_vrip_res2.ply` | 202,520 | 2,097,152 | `reversed` | 11.31 ms | 11.32 ms | 268.05 ms | 1.00× | 2.3e-04 |
| `happy_vrip_res2.ply` | 293,232 | 2,097,152 | `reversed` | 13.63 ms | 13.97 ms | 248.01 ms | 1.02× | 2.2e-04 |
| `Armadillo.ply` | 345,944 | 2,097,152 | `reversed` | 15.68 ms | 15.66 ms | 307.49 ms | 1.00× | 2.2e-04 |
| `dragon_vrip.ply` | 871,414 | 2,097,152 | `reversed` | 35.48 ms | 35.99 ms | 418.07 ms | 1.01× | 2.4e-04 |
| `happy_vrip.ply` | 1,087,716 | 2,097,152 | `reversed` | 42.48 ms | 42.57 ms | 342.91 ms | 1.00× | 2.3e-04 |
| `lucy.ply` | 28,055,742 | 2,097,152 | `twostage` | 474.08 ms | 1.03 s | 479.07 ms | 2.18× | 2.6e-04 |


### Point cloud · D = 4

#### Adjoint variant: `auto`

Default user API (`method='auto'`): reuses the forward BVH and picks reversed or two-stage automatically with calibrated defaults.

##### `Armadillo.ply`

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 18.64 ms | 1.44 s | **77.3×** | 3.2e-07 | 1.0e-04 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 4.6e-07 | 1.0e-04 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 7.6e-09 | 1.4e-05 |
| Payload grad | 15.68 ms | 1.34 s | **85.2×** | 1.3e-07 | 2.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 21.53 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 18.80 ms |


##### `bun_zipper.ply`

#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 7.58 ms | 536.82 ms | **70.8×** | 3.8e-01 | 1.1e-04 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 5.4e-01 | 1.1e-04 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 4.3e-05 | 1.2e-05 |
| Payload grad | 6.80 ms | 505.04 ms | **74.3×** | 9.7e-07 | 2.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 10.13 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.33 ms |


##### `bun_zipper_res2.ply`

#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 4.02 ms | 323.97 ms | **80.5×** | 3.2e-01 | 9.7e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 4.6e-01 | 9.7e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.7e-04 | 1.7e-05 |
| Payload grad | 4.34 ms | 414.22 ms | **95.5×** | 3.9e-06 | 2.1e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.17 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.24 ms |


##### `bun_zipper_res3.ply`

#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 3.75 ms | 357.14 ms | **95.2×** | 3.4e-02 | 8.5e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 4.8e-02 | 8.5e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.3e-03 | 9.7e-06 |
| Payload grad | 5.14 ms | 431.15 ms | **83.9×** | 4.8e-07 | 6.0e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.04 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 11.88 ms |


##### `bun_zipper_res4.ply`

#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 3.98 ms | 323.82 ms | **81.3×** | 2.3e-02 | 6.2e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 3.2e-02 | 6.2e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 2.2e-03 | 7.4e-06 |
| Payload grad | 5.85 ms | 434.81 ms | **74.3×** | 2.4e-06 | 8.6e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.35 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 17.60 ms |


##### `dragon_vrip.ply`

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 42.27 ms | 3.57 s | **84.4×** | 1.8e-01 | 1.0e-04 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.6e-01 | 1.0e-04 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.0e-06 | 1.4e-05 |
| Payload grad | 35.48 ms | 3.00 s | **84.6×** | 8.0e-08 | 2.4e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 43.99 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 40.72 ms |


##### `dragon_vrip_res2.ply`

#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 12.67 ms | 985.29 ms | **77.8×** | 1.8e-01 | 1.0e-04 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.6e-01 | 1.0e-04 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 7.4e-06 | 1.1e-05 |
| Payload grad | 11.31 ms | 1.01 s | **89.7×** | 2.6e-07 | 2.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 15.06 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 13.73 ms |


##### `dragon_vrip_res3.ply`

#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 6.50 ms | 437.72 ms | **67.4×** | 1.9e-01 | 1.0e-04 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.6e-01 | 1.0e-04 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.2e-05 | 1.1e-05 |
| Payload grad | 6.37 ms | 477.48 ms | **75.0×** | 1.1e-06 | 2.4e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 8.31 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.48 ms |


##### `dragon_vrip_res4.ply`

#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 3.68 ms | 322.64 ms | **87.7×** | 1.1e-01 | 5.9e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.6e-01 | 5.9e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 2.5e-04 | 1.8e-05 |
| Payload grad | 4.13 ms | 416.80 ms | **101×** | 2.8e-06 | 1.5e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.05 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.33 ms |


##### `drill_shaft_vrip.ply`

#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 1.65 ms | 325.55 ms | **197×** | 2.0e-01 | 2.7e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.8e-01 | 2.7e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 5.7e-05 | 5.6e-06 |
| Payload grad | 1.69 ms | 414.35 ms | **245×** | 8.8e-09 | 2.1e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 4.05 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 7.46 ms |


##### `drill_shaft_zip.ply`

#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 2.66 ms | 328.83 ms | **124×** | 7.8e-01 | 5.7e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.1e+00 | 5.7e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.1e-03 | 1.0e-05 |
| Payload grad | 3.57 ms | 417.06 ms | **117×** | 2.1e-07 | 1.1e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.00 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 8.78 ms |


##### `happy_vrip.ply`

#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 51.36 ms | 4.08 s | **79.5×** | 1.7e-01 | 6.9e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.4e-01 | 6.9e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.0e-06 | 1.8e-05 |
| Payload grad | 42.48 ms | 3.88 s | **91.3×** | 6.3e-08 | 2.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 53.30 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 48.14 ms |


##### `happy_vrip_res2.ply`

#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 16.62 ms | 1.24 s | **74.4×** | 1.7e-01 | 7.0e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.4e-01 | 7.0e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 5.9e-06 | 1.3e-05 |
| Payload grad | 13.63 ms | 1.15 s | **84.3×** | 1.5e-07 | 2.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 18.35 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 17.07 ms |


##### `happy_vrip_res3.ply`

#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 6.24 ms | 522.03 ms | **83.6×** | 1.7e-01 | 7.2e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.4e-01 | 7.2e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 2.0e-05 | 9.9e-06 |
| Payload grad | 5.75 ms | 494.49 ms | **86.0×** | 5.9e-07 | 2.0e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 8.82 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.93 ms |


##### `happy_vrip_res4.ply`

#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 3.98 ms | 332.01 ms | **83.5×** | 1.5e-01 | 7.1e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.2e-01 | 7.1e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.2e-04 | 1.5e-05 |
| Payload grad | 4.33 ms | 414.25 ms | **95.7×** | 2.2e-06 | 1.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.10 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.72 ms |


##### `lucy.ply`

#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `auto`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='auto'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 206.99 ms | 109.11 s | **527×** | 6.7e-10 | 2.4e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 9.4e-10 | 2.4e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 9.8e-11 | 1.4e-04 |
| Payload grad | 474.08 ms | 96.09 s | **203×** | 5.4e-09 | 2.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 30.10 ms |
| `PayloadField` (BVH build) | 44.99 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | — | — | **77.3×** | **85.2×** | 2.2e-04 | 34.32 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | — | — | **70.8×** | **74.3×** | 2.3e-04 | 14.39 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | — | — | **80.5×** | **95.5×** | 2.1e-04 | 8.36 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | — | — | **95.2×** | **83.9×** | 9.7e-06 | 8.89 ms |
| `bun_zipper_res4.ply` | 948 | 453 | — | — | **81.3×** | **74.3×** | 8.6e-06 | 9.83 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | **84.4×** | **84.6×** | 2.4e-04 | 77.75 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | — | — | **77.8×** | **89.7×** | 2.3e-04 | 23.98 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | — | — | **67.4×** | **75.0×** | 2.4e-04 | 12.87 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | — | — | **87.7×** | **101×** | 1.5e-04 | 7.80 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | — | — | **197×** | **245×** | 5.6e-06 | 3.34 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | — | — | **124×** | **117×** | 1.1e-05 | 6.23 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | — | — | **79.5×** | **91.3×** | 2.3e-04 | 93.84 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | — | — | **74.4×** | **84.3×** | 2.2e-04 | 30.25 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | — | — | **83.6×** | **86.0×** | 2.0e-04 | 11.99 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | — | — | **83.5×** | **95.7×** | 1.9e-04 | 8.31 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | — | — | **527×** | **203×** | 2.6e-04 | 681.07 ms |

### Point cloud · D = 4

#### Adjoint variant: `reversed`

Explicit reversed query-BVH adjoint (`method='reversed'`).

##### `Armadillo.ply`

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 18.91 ms | 1.45 s | **76.6×** | 3.2e-07 | 1.0e-04 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 4.6e-07 | 1.0e-04 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 7.6e-09 | 1.4e-05 |
| Payload grad | 15.66 ms | 1.34 s | **85.7×** | 1.3e-07 | 2.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 20.97 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 18.76 ms |


##### `bun_zipper.ply`

#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 7.33 ms | 531.36 ms | **72.5×** | 3.8e-01 | 1.1e-04 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 5.4e-01 | 1.1e-04 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 4.3e-05 | 1.2e-05 |
| Payload grad | 6.45 ms | 496.20 ms | **76.9×** | 9.7e-07 | 2.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 9.84 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.04 ms |


##### `bun_zipper_res2.ply`

#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 4.02 ms | 328.73 ms | **81.7×** | 3.2e-01 | 9.7e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 4.6e-01 | 9.7e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.7e-04 | 1.7e-05 |
| Payload grad | 4.39 ms | 416.80 ms | **95.0×** | 3.9e-06 | 2.1e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.56 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.83 ms |


##### `bun_zipper_res3.ply`

#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 3.81 ms | 355.25 ms | **93.2×** | 3.4e-02 | 8.4e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 4.8e-02 | 8.4e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.3e-03 | 9.7e-06 |
| Payload grad | 5.05 ms | 437.94 ms | **86.8×** | 4.8e-07 | 6.0e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.22 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 12.16 ms |


##### `bun_zipper_res4.ply`

#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 3.88 ms | 323.65 ms | **83.5×** | 2.3e-02 | 6.2e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 3.2e-02 | 6.2e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 2.2e-03 | 7.3e-06 |
| Payload grad | 5.75 ms | 413.66 ms | **71.9×** | 2.4e-06 | 8.6e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.21 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 16.83 ms |


##### `dragon_vrip.ply`

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 42.48 ms | 3.58 s | **84.2×** | 1.8e-01 | 1.0e-04 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.6e-01 | 1.0e-04 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.0e-06 | 1.4e-05 |
| Payload grad | 35.99 ms | 3.00 s | **83.4×** | 8.0e-08 | 2.4e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 43.69 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 39.36 ms |


##### `dragon_vrip_res2.ply`

#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 12.55 ms | 986.70 ms | **78.6×** | 1.8e-01 | 1.0e-04 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.6e-01 | 1.0e-04 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 7.4e-06 | 1.1e-05 |
| Payload grad | 11.32 ms | 927.29 ms | **81.9×** | 2.6e-07 | 2.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 15.02 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 13.90 ms |


##### `dragon_vrip_res3.ply`

#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 6.57 ms | 434.08 ms | **66.0×** | 1.9e-01 | 1.0e-04 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.6e-01 | 1.0e-04 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.2e-05 | 1.1e-05 |
| Payload grad | 6.49 ms | 475.88 ms | **73.4×** | 1.1e-06 | 2.4e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 8.89 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.93 ms |


##### `dragon_vrip_res4.ply`

#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 3.94 ms | 346.37 ms | **87.8×** | 1.1e-01 | 5.9e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.6e-01 | 5.9e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 2.5e-04 | 1.8e-05 |
| Payload grad | 4.07 ms | 424.91 ms | **104×** | 2.8e-06 | 1.5e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.80 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.40 ms |


##### `drill_shaft_vrip.ply`

#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 1.65 ms | 326.40 ms | **198×** | 2.0e-01 | 2.7e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.8e-01 | 2.7e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 5.6e-05 | 5.6e-06 |
| Payload grad | 1.73 ms | 411.76 ms | **238×** | 8.8e-09 | 2.1e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 3.94 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 7.44 ms |


##### `drill_shaft_zip.ply`

#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 2.71 ms | 339.66 ms | **125×** | 7.8e-01 | 5.7e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.1e+00 | 5.7e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.1e-03 | 1.0e-05 |
| Payload grad | 3.67 ms | 425.87 ms | **116×** | 2.1e-07 | 1.1e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.17 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.03 ms |


##### `happy_vrip.ply`

#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 51.43 ms | 4.09 s | **79.5×** | 1.7e-01 | 6.9e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.4e-01 | 6.9e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.0e-06 | 1.8e-05 |
| Payload grad | 42.57 ms | 3.88 s | **91.1×** | 6.3e-08 | 2.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 52.90 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 48.16 ms |


##### `happy_vrip_res2.ply`

#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 16.02 ms | 1.22 s | **76.3×** | 1.7e-01 | 7.0e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.4e-01 | 7.0e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 5.9e-06 | 1.3e-05 |
| Payload grad | 13.97 ms | 1.15 s | **82.4×** | 1.5e-07 | 2.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 18.60 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 17.74 ms |


##### `happy_vrip_res3.ply`

#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 6.36 ms | 526.90 ms | **82.8×** | 1.7e-01 | 7.2e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.4e-01 | 7.2e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 2.0e-05 | 9.9e-06 |
| Payload grad | 5.80 ms | 504.36 ms | **87.0×** | 5.9e-07 | 2.0e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 8.44 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.88 ms |


##### `happy_vrip_res4.ply`

#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 4.16 ms | 331.03 ms | **79.6×** | 1.5e-01 | 7.1e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.2e-01 | 7.1e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.2e-04 | 1.5e-05 |
| Payload grad | 4.31 ms | 419.99 ms | **97.5×** | 2.2e-06 | 1.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.15 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.72 ms |


##### `lucy.ply`

#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `reversed`  (`gg` → `reversed`, `pg` → `reversed`)
- **API settings:** `method='reversed'`, `reuse_field=False`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 1.22 s | 109.59 s | **89.5×** | 3.0e-09 | 1.1e-04 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 4.3e-09 | 1.1e-04 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.4e-11 | 2.1e-05 |
| Payload grad | 1.03 s | 96.44 s | **93.5×** | 7.7e-09 | 3.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingFieldAdjoint` (query-BVH build + first call) | 1.22 s |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 1.12 s |


##### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | — | — | **76.6×** | **85.7×** | 2.2e-04 | 34.56 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | — | — | **72.5×** | **76.9×** | 2.3e-04 | 13.79 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | — | — | **81.7×** | **95.0×** | 2.1e-04 | 8.41 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | — | — | **93.2×** | **86.8×** | 9.7e-06 | 8.86 ms |
| `bun_zipper_res4.ply` | 948 | 453 | — | — | **83.5×** | **71.9×** | 8.6e-06 | 9.63 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | **84.2×** | **83.4×** | 2.4e-04 | 78.47 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | — | — | **78.6×** | **81.9×** | 2.3e-04 | 23.87 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | — | — | **66.0×** | **73.4×** | 2.4e-04 | 13.06 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | — | — | **87.8×** | **104×** | 1.5e-04 | 8.01 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | — | — | **198×** | **238×** | 5.6e-06 | 3.38 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | — | — | **125×** | **116×** | 1.1e-05 | 6.38 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | — | — | **79.5×** | **91.1×** | 2.3e-04 | 94.00 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | — | — | **76.3×** | **82.4×** | 2.2e-04 | 29.99 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | — | — | **82.8×** | **87.0×** | 2.0e-04 | 12.16 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | — | — | **79.6×** | **97.5×** | 1.9e-04 | 8.47 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | — | — | **89.5×** | **93.5×** | 3.7e-04 | 2.26 s |

### Point cloud · D = 4

#### Adjoint variant: `twostage`

Explicit two-stage adjoint reusing the forward geometry BVH (`WindingField.geometry_gradients` / `PayloadField.payload_gradients`, harmonic rank-5).

##### `Armadillo.ply`

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 129.46 ms | 1.46 s | **11.3×** | 8.1e-08 | 2.5e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.1e-07 | 2.4e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.0e-08 | 5.8e-05 |
| Payload grad | 307.49 ms | 1.37 s | 4.47× | 1.5e-07 | 2.5e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.95 ms |
| `PayloadField` (BVH build) | 1.06 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `bun_zipper.ply`

#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 113.56 ms | 778.94 ms | 6.86× | 4.4e-02 | 1.3e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 6.2e-02 | 1.3e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 5.7e-05 | 1.6e-05 |
| Payload grad | 198.95 ms | 492.67 ms | 2.48× | 5.4e-07 | 1.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.83 ms |
| `PayloadField` (BVH build) | 0.94 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `bun_zipper_res2.ply`

#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 55.79 ms | 323.52 ms | 5.80× | 3.4e-02 | 1.0e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 4.8e-02 | 1.0e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 2.2e-04 | 1.0e-05 |
| Payload grad | 74.89 ms | 415.61 ms | 5.55× | 1.3e-06 | 6.8e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.80 ms |
| `PayloadField` (BVH build) | 0.86 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `bun_zipper_res3.ply`

#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 26.54 ms | 347.14 ms | **13.1×** | 3.3e-02 | 8.2e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 4.6e-02 | 8.2e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.6e-03 | 1.2e-05 |
| Payload grad | 21.46 ms | 431.39 ms | **20.1×** | 2.1e-06 | 2.7e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.87 ms |
| `PayloadField` (BVH build) | 0.91 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `bun_zipper_res4.ply`

#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 14.91 ms | 323.81 ms | **21.7×** | 1.7e-02 | 4.7e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.4e-02 | 4.7e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 2.0e-03 | 6.8e-06 |
| Payload grad | 8.34 ms | 417.14 ms | **50.0×** | 2.2e-06 | 7.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.71 ms |
| `PayloadField` (BVH build) | 0.74 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `dragon_vrip.ply`

#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 163.51 ms | 3.28 s | **20.1×** | 5.1e-02 | 2.8e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 7.2e-02 | 2.8e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 2.4e-05 | 1.1e-04 |
| Payload grad | 418.07 ms | 3.14 s | 7.51× | 1.1e-07 | 3.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.65 ms |
| `PayloadField` (BVH build) | 2.20 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `dragon_vrip_res2.ply`

#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 113.64 ms | 988.39 ms | 8.70× | 3.6e-02 | 2.0e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 5.1e-02 | 2.0e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 2.7e-05 | 3.9e-05 |
| Payload grad | 268.05 ms | 987.94 ms | 3.69× | 2.5e-07 | 2.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.89 ms |
| `PayloadField` (BVH build) | 1.47 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `dragon_vrip_res3.ply`

#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 83.94 ms | 437.51 ms | 5.21× | 2.6e-02 | 1.5e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 3.7e-02 | 1.5e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 4.6e-05 | 1.5e-05 |
| Payload grad | 146.18 ms | 472.33 ms | 3.23× | 6.8e-07 | 1.5e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.95 ms |
| `PayloadField` (BVH build) | 0.95 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `dragon_vrip_res4.ply`

#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 44.64 ms | 327.44 ms | 7.33× | 1.8e-02 | 9.5e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.5e-02 | 9.5e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 1.1e-04 | 8.1e-06 |
| Payload grad | 52.20 ms | 414.28 ms | 7.94× | 1.7e-06 | 9.0e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.89 ms |
| `PayloadField` (BVH build) | 0.85 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `drill_shaft_vrip.ply`

#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 15.65 ms | 325.30 ms | **20.8×** | 1.4e+00 | 1.9e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 2.0e+00 | 1.9e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 3.5e-04 | 3.5e-05 |
| Payload grad | 12.39 ms | 412.86 ms | **33.3×** | 9.5e-07 | 2.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.76 ms |
| `PayloadField` (BVH build) | 0.87 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `drill_shaft_zip.ply`

#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 14.77 ms | 327.84 ms | **22.2×** | 1.0e+00 | 7.7e-06 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 1.5e+00 | 7.7e-06 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 8.4e-04 | 7.7e-06 |
| Payload grad | 9.98 ms | 423.05 ms | **42.4×** | 2.9e-06 | 1.5e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.71 ms |
| `PayloadField` (BVH build) | 0.74 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `happy_vrip.ply`

#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 126.09 ms | 4.08 s | **32.3×** | 6.4e-02 | 2.6e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 9.1e-02 | 2.6e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 2.2e-05 | 1.3e-04 |
| Payload grad | 342.91 ms | 3.71 s | **10.8×** | 9.5e-08 | 3.4e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.69 ms |
| `PayloadField` (BVH build) | 2.31 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `happy_vrip_res2.ply`

#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 95.26 ms | 1.22 s | **12.9×** | 4.6e-02 | 1.9e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 6.5e-02 | 1.9e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 2.6e-05 | 5.6e-05 |
| Payload grad | 248.01 ms | 1.14 s | 4.61× | 1.8e-07 | 2.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.43 ms |
| `PayloadField` (BVH build) | 1.52 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `happy_vrip_res3.ply`

#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 76.61 ms | 522.67 ms | 6.82× | 3.4e-02 | 1.4e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 4.8e-02 | 1.4e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 4.6e-05 | 2.3e-05 |
| Payload grad | 141.58 ms | 493.60 ms | 3.49× | 4.9e-07 | 1.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.82 ms |
| `PayloadField` (BVH build) | 0.89 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `happy_vrip_res4.ply`

#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 43.34 ms | 347.75 ms | 8.02× | 2.3e-02 | 1.1e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 3.2e-02 | 1.1e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 7.7e-05 | 9.5e-06 |
| Payload grad | 62.80 ms | 434.51 ms | 6.92× | 1.3e-06 | 1.1e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.81 ms |
| `PayloadField` (BVH build) | 0.92 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### `lucy.ply`

#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast queries:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Adjoint variant:** `twostage`  (`gg` → `twostage`, `pg` → `twostage`)
- **API settings:** `method='twostage'`, `reuse_field=True`, `exact_transpose=False`
- **Brute queries:** 16³ = 4,096 queries (timings extrapolated ×512.0)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Geometry grad (scalar) | 208.79 ms | 109.22 s | **523×** | 6.7e-10 | 2.4e-05 |
| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | 9.4e-10 | 2.4e-05 |
| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | 9.8e-11 | 1.4e-04 |
| Payload grad | 479.07 ms | 96.30 s | **201×** | 5.4e-09 | 2.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 30.64 ms |
| `PayloadField` (BVH build) | 42.33 ms |
| `WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH) | 0.00 ms |
| `PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH) | 0.00 ms |


##### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | — | — | **11.3×** | 4.47× | 2.5e-04 | 436.95 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | — | — | 6.86× | 2.48× | 1.3e-04 | 312.51 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | — | — | 5.80× | 5.55× | 6.8e-05 | 130.67 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | — | — | **13.1×** | **20.1×** | 2.7e-05 | 48.00 ms |
| `bun_zipper_res4.ply` | 948 | 453 | — | — | **21.7×** | **50.0×** | 7.9e-06 | 23.25 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | — | — | **20.1×** | 7.51× | 3.3e-04 | 581.58 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | — | — | 8.70× | 3.69× | 2.2e-04 | 381.69 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | — | — | 5.21× | 3.23× | 1.5e-04 | 230.12 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | — | — | 7.33× | 7.94× | 9.0e-05 | 96.85 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | — | — | **20.8×** | **33.3×** | 2.3e-04 | 28.04 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | — | — | **22.2×** | **42.4×** | 1.5e-04 | 24.76 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | — | — | **32.3×** | **10.8×** | 3.4e-04 | 469.00 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | — | — | **12.9×** | 4.61× | 2.6e-04 | 343.27 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | — | — | 6.82× | 3.49× | 1.7e-04 | 218.18 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | — | — | 8.02× | 6.92× | 1.1e-04 | 106.13 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | — | — | **523×** | **201×** | 2.6e-04 | 687.87 ms |

# Cross-variant comparisons at equal accuracy

### Armadillo.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 18.64 ms | **77.3×** |
| `reversed` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 18.91 ms | **76.6×** |
| `twostage` | yes | -1.0 | 2.5e-05 | 2.5e-05 | 129.46 ms | **11.3×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 15.68 ms | **85.2×** |
| `reversed` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 15.66 ms | **85.7×** |
| `twostage` | yes | -1.0 | 2.5e-04 | 2.5e-04 | 307.49 ms | 4.47× |

### bun_zipper.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 1.1e-04 | 1.1e-04 | 7.58 ms | **70.8×** |
| `reversed` | yes | -1.0 | 1.1e-04 | 1.1e-04 | 7.33 ms | **72.5×** |
| `twostage` | yes | -1.0 | 1.3e-05 | 1.3e-05 | 113.56 ms | 6.86× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 6.80 ms | **74.3×** |
| `reversed` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 6.45 ms | **76.9×** |
| `twostage` | yes | -1.0 | 1.3e-04 | 1.3e-04 | 198.95 ms | 2.48× |

### bun_zipper_res2.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 9.7e-05 | 9.7e-05 | 4.02 ms | **80.5×** |
| `reversed` | yes | -1.0 | 9.7e-05 | 9.7e-05 | 4.02 ms | **81.7×** |
| `twostage` | yes | -1.0 | 1.0e-05 | 1.0e-05 | 55.79 ms | 5.80× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 4.34 ms | **95.5×** |
| `reversed` | yes | -1.0 | 2.1e-04 | 2.1e-04 | 4.39 ms | **95.0×** |
| `twostage` | yes | -1.0 | 6.8e-05 | 6.8e-05 | 74.89 ms | 5.55× |

### bun_zipper_res3.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 8.5e-06 | 8.5e-06 | 3.75 ms | **95.2×** |
| `reversed` | yes | -1.0 | 8.4e-06 | 8.4e-06 | 3.81 ms | **93.2×** |
| `twostage` | yes | -1.0 | 8.2e-06 | 8.2e-06 | 26.54 ms | **13.1×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 6.0e-06 | 6.0e-06 | 5.14 ms | **83.9×** |
| `reversed` | yes | -1.0 | 6.0e-06 | 6.0e-06 | 5.05 ms | **86.8×** |
| `twostage` | yes | -1.0 | 2.7e-05 | 2.7e-05 | 21.46 ms | **20.1×** |

### bun_zipper_res4.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 6.2e-06 | 6.2e-06 | 3.98 ms | **81.3×** |
| `reversed` | yes | -1.0 | 6.2e-06 | 6.2e-06 | 3.88 ms | **83.5×** |
| `twostage` | yes | -1.0 | 4.7e-06 | 4.7e-06 | 14.91 ms | **21.7×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 8.6e-06 | 8.6e-06 | 5.85 ms | **74.3×** |
| `reversed` | yes | -1.0 | 8.6e-06 | 8.6e-06 | 5.75 ms | **71.9×** |
| `twostage` | yes | -1.0 | 7.9e-06 | 7.9e-06 | 8.34 ms | **50.0×** |

### dragon_vrip.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 42.27 ms | **84.4×** |
| `reversed` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 42.48 ms | **84.2×** |
| `twostage` | yes | -1.0 | 2.8e-05 | 2.8e-05 | 163.51 ms | **20.1×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.4e-04 | 2.4e-04 | 35.48 ms | **84.6×** |
| `reversed` | yes | -1.0 | 2.4e-04 | 2.4e-04 | 35.99 ms | **83.4×** |
| `twostage` | yes | -1.0 | 3.3e-04 | 3.3e-04 | 418.07 ms | 7.51× |

### dragon_vrip_res2.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 12.67 ms | **77.8×** |
| `reversed` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 12.55 ms | **78.6×** |
| `twostage` | yes | -1.0 | 2.0e-05 | 2.0e-05 | 113.64 ms | 8.70× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 11.31 ms | **89.7×** |
| `reversed` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 11.32 ms | **81.9×** |
| `twostage` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 268.05 ms | 3.69× |

### dragon_vrip_res3.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 6.50 ms | **67.4×** |
| `reversed` | yes | -1.0 | 1.0e-04 | 1.0e-04 | 6.57 ms | **66.0×** |
| `twostage` | yes | -1.0 | 1.5e-05 | 1.5e-05 | 83.94 ms | 5.21× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.4e-04 | 2.4e-04 | 6.37 ms | **75.0×** |
| `reversed` | yes | -1.0 | 2.4e-04 | 2.4e-04 | 6.49 ms | **73.4×** |
| `twostage` | yes | -1.0 | 1.5e-04 | 1.5e-04 | 146.18 ms | 3.23× |

### dragon_vrip_res4.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 5.9e-05 | 5.9e-05 | 3.68 ms | **87.7×** |
| `reversed` | yes | -1.0 | 5.9e-05 | 5.9e-05 | 3.94 ms | **87.8×** |
| `twostage` | yes | -1.0 | 9.5e-06 | 9.5e-06 | 44.64 ms | 7.33× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 1.5e-04 | 1.5e-04 | 4.13 ms | **101×** |
| `reversed` | yes | -1.0 | 1.5e-04 | 1.5e-04 | 4.07 ms | **104×** |
| `twostage` | yes | -1.0 | 9.0e-05 | 9.0e-05 | 52.20 ms | 7.94× |

### drill_shaft_vrip.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.7e-06 | 2.7e-06 | 1.65 ms | **197×** |
| `reversed` | yes | -1.0 | 2.7e-06 | 2.7e-06 | 1.65 ms | **198×** |
| `twostage` | yes | -1.0 | 1.9e-05 | 1.9e-05 | 15.65 ms | **20.8×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.1e-06 | 2.1e-06 | 1.69 ms | **245×** |
| `reversed` | yes | -1.0 | 2.1e-06 | 2.1e-06 | 1.73 ms | **238×** |
| `twostage` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 12.39 ms | **33.3×** |

### drill_shaft_zip.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 5.7e-06 | 5.7e-06 | 2.66 ms | **124×** |
| `reversed` | yes | -1.0 | 5.7e-06 | 5.7e-06 | 2.71 ms | **125×** |
| `twostage` | yes | -1.0 | 7.7e-06 | 7.7e-06 | 14.77 ms | **22.2×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 1.1e-05 | 1.1e-05 | 3.57 ms | **117×** |
| `reversed` | yes | -1.0 | 1.1e-05 | 1.1e-05 | 3.67 ms | **116×** |
| `twostage` | yes | -1.0 | 1.5e-04 | 1.5e-04 | 9.98 ms | **42.4×** |

### happy_vrip.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 6.9e-05 | 6.9e-05 | 51.36 ms | **79.5×** |
| `reversed` | yes | -1.0 | 6.9e-05 | 6.9e-05 | 51.43 ms | **79.5×** |
| `twostage` | yes | -1.0 | 2.6e-05 | 2.6e-05 | 126.09 ms | **32.3×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 42.48 ms | **91.3×** |
| `reversed` | yes | -1.0 | 2.3e-04 | 2.3e-04 | 42.57 ms | **91.1×** |
| `twostage` | yes | -1.0 | 3.4e-04 | 3.4e-04 | 342.91 ms | **10.8×** |

### happy_vrip_res2.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 7.0e-05 | 7.0e-05 | 16.62 ms | **74.4×** |
| `reversed` | yes | -1.0 | 7.0e-05 | 7.0e-05 | 16.02 ms | **76.3×** |
| `twostage` | yes | -1.0 | 1.9e-05 | 1.9e-05 | 95.26 ms | **12.9×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 13.63 ms | **84.3×** |
| `reversed` | yes | -1.0 | 2.2e-04 | 2.2e-04 | 13.97 ms | **82.4×** |
| `twostage` | yes | -1.0 | 2.6e-04 | 2.6e-04 | 248.01 ms | 4.61× |

### happy_vrip_res3.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 7.2e-05 | 7.2e-05 | 6.24 ms | **83.6×** |
| `reversed` | yes | -1.0 | 7.2e-05 | 7.2e-05 | 6.36 ms | **82.8×** |
| `twostage` | yes | -1.0 | 1.4e-05 | 1.4e-05 | 76.61 ms | 6.82× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.0e-04 | 2.0e-04 | 5.75 ms | **86.0×** |
| `reversed` | yes | -1.0 | 2.0e-04 | 2.0e-04 | 5.80 ms | **87.0×** |
| `twostage` | yes | -1.0 | 1.7e-04 | 1.7e-04 | 141.58 ms | 3.49× |

### happy_vrip_res4.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 7.1e-05 | 7.1e-05 | 3.98 ms | **83.5×** |
| `reversed` | yes | -1.0 | 7.1e-05 | 7.1e-05 | 4.16 ms | **79.6×** |
| `twostage` | yes | -1.0 | 1.1e-05 | 1.1e-05 | 43.34 ms | 8.02× |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 1.9e-04 | 1.9e-04 | 4.33 ms | **95.7×** |
| `reversed` | yes | -1.0 | 1.9e-04 | 1.9e-04 | 4.31 ms | **97.5×** |
| `twostage` | yes | -1.0 | 1.1e-04 | 1.1e-04 | 62.80 ms | 6.92× |

### lucy.ply · Point cloud · D = 4

### Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise

Speed comparison uses the recorded run with **lowest Fast time among runs meeting the accuracy target**, or separately reports the run with **closest accuracy** when no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.

#### Geometry grad (scalar)

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.4e-05 | 2.4e-05 | 206.99 ms | **527×** |
| `reversed` | yes | -1.0 | 1.1e-04 | 1.1e-04 | 1.22 s | **89.5×** |
| `twostage` | yes | -1.0 | 2.4e-05 | 2.4e-05 | 208.79 ms | **523×** |
#### Payload grad

| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |
|:--|:-:|--:|--:|--:|--:|--:|
| `auto` | yes | -1.0 | 2.6e-04 | 2.6e-04 | 474.08 ms | **203×** |
| `reversed` | yes | -1.0 | 3.7e-04 | 3.7e-04 | 1.03 s | **93.5×** |
| `twostage` | yes | -1.0 | 2.6e-04 | 2.6e-04 | 479.07 ms | **201×** |


---

**Notes**

- *Brute* timings are measured on the small query set and extrapolated linearly in query count; brute force is exactly `O(N·M)`, so the extrapolation is exact up to constant overhead. Brute-force references are independent of the adjoint variant.
- *Fast* timings are the median end-to-end GPU time of one call, excluding the one-time setup listed under *One-time setup*.
- *RMS err* = `||fast − brute||₂ / √M`. *Rel. RMS* = `RMS err / RMS(brute)`, i.e. fraction of the reference magnitude. For point clouds, `dL/dn` (normals) and `dL/dp` (positions) are also reported separately.
- `β` is the Barnes–Hut opening criterion: lower β → more approximation (faster, less accurate), higher β → closer to brute force. `β = -1` selects calibrated defaults matched across reversed and two-stage adjoints.
- Charts are supplemental SVG renderings of numeric tables. Cross-variant + joint aggregate charts are shown once per D + kind, not per mesh. Missing / failed values remain in tables but are omitted from log-scaled charts; equal-accuracy speed is not inferred at equal β.
- Adjoint variants exercise the public Python API (`method='auto'`, `'reversed'`, `'twostage'`, `WindingField.geometry_gradients`, `PayloadField.payload_gradients`, `exact_transpose=True`) without environment variables.
