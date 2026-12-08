# winder benchmarks

- **GPU:** NVIDIA GeForce RTX 4090 (sm_89, 128 SMs, 24 GB)
- **Software:** winder 0.1.0b6 · torch 2.13.0+cu132 (CUDA 13.2) · Python 3.12.6
- **Date:** 2026-12-08

## Triangle mesh · D = 4

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.66 ms | 43.36 s | **4,068×** | 4.8e-04 | 2.3e-03 |
| Payload forward (D=4) | 31.07 ms | 53.45 s | **1,720×** | 5.7e-05 | 9.7e-03 |
| Query grad (scalar) | 24.69 ms | 52.44 s | **2,124×** | 3.6e-05 | 8.4e-04 |
| Query grad (payload) | 71.53 ms | 78.24 s | **1,094×** | 3.2e-05 | 1.8e-03 |
| Geometry grad (scalar) | 74.65 ms | 6.87 s | **92.0×** | 2.6e-07 | 1.0e-04 |
| Geometry grad (payload) | 69.71 ms | 8.69 s | **125×** | 5.5e-06 | 8.4e-04 |
| Payload grad | 29.02 ms | 4.16 s | **143×** | 5.9e-07 | 8.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.73 ms |
| `PayloadField` (BVH build) | 1.79 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 76.02 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 71.77 ms |


#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 12.15 ms | 9.01 s | **742×** | 6.5e-04 | 1.9e-03 |
| Payload forward (D=4) | 36.61 ms | 11.04 s | **302×** | 1.2e-04 | 5.6e-03 |
| Query grad (scalar) | 29.48 ms | 10.86 s | **368×** | 2.4e-02 | 5.0e-04 |
| Query grad (payload) | 84.65 ms | 16.01 s | **189×** | 2.2e-02 | 3.3e-04 |
| Geometry grad (scalar) | 26.05 ms | 2.34 s | **89.8×** | 1.1e-03 | 1.0e-04 |
| Geometry grad (payload) | 24.35 ms | 2.90 s | **119×** | 1.4e-02 | 5.9e-04 |
| Payload grad | 11.00 ms | 1.30 s | **118×** | 3.8e-06 | 7.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.98 ms |
| `PayloadField` (BVH build) | 1.07 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 29.83 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 25.68 ms |


#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.83 ms | 2.33 s | **215×** | 6.1e-04 | 1.8e-03 |
| Payload forward (D=4) | 32.20 ms | 2.83 s | **87.8×** | 1.7e-04 | 4.3e-03 |
| Query grad (scalar) | 25.62 ms | 2.76 s | **108×** | 1.7e-02 | 5.4e-04 |
| Query grad (payload) | 73.60 ms | 4.08 s | **55.4×** | 1.6e-02 | 2.1e-04 |
| Geometry grad (scalar) | 23.77 ms | 965.81 ms | **40.6×** | 2.9e-03 | 1.6e-04 |
| Geometry grad (payload) | 21.17 ms | 1.27 s | **60.0×** | 2.7e-02 | 5.8e-04 |
| Payload grad | 8.59 ms | 925.21 ms | **108×** | 1.6e-05 | 7.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.95 ms |
| `PayloadField` (BVH build) | 1.03 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 23.75 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 23.12 ms |


#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.31 ms | 727.03 ms | **78.1×** | 5.3e-04 | 1.5e-03 |
| Payload forward (D=4) | 26.81 ms | 839.08 ms | **31.3×** | 2.0e-04 | 3.1e-03 |
| Query grad (scalar) | 20.77 ms | 818.21 ms | **39.4×** | 9.7e-03 | 1.1e-03 |
| Query grad (payload) | 57.75 ms | 1.11 s | **19.3×** | 1.0e-02 | 1.3e-04 |
| Geometry grad (scalar) | 26.91 ms | 957.80 ms | **35.6×** | 7.9e-03 | 7.5e-04 |
| Geometry grad (payload) | 27.11 ms | 1.27 s | **46.8×** | 5.4e-02 | 6.2e-04 |
| Payload grad | 7.25 ms | 909.96 ms | **126×** | 2.8e-07 | 3.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.00 ms |
| `PayloadField` (BVH build) | 0.97 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 32.30 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 28.58 ms |


#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.34 ms | 350.87 ms | **55.3×** | 4.4e-04 | 1.2e-03 |
| Payload forward (D=4) | 17.10 ms | 372.21 ms | **21.8×** | 2.0e-04 | 2.1e-03 |
| Query grad (scalar) | 11.90 ms | 362.57 ms | **30.5×** | 5.0e-03 | 3.8e-04 |
| Query grad (payload) | 33.29 ms | 444.29 ms | **13.3×** | 5.7e-03 | 7.5e-05 |
| Geometry grad (scalar) | 42.50 ms | 957.08 ms | **22.5×** | 2.0e-02 | 5.7e-04 |
| Geometry grad (payload) | 45.27 ms | 1.25 s | **27.5×** | 1.1e-01 | 5.6e-04 |
| Payload grad | 9.09 ms | 890.49 ms | **98.0×** | 5.2e-07 | 2.5e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.83 ms |
| `PayloadField` (BVH build) | 0.83 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 45.95 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 48.10 ms |


#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 11.80 ms | 108.69 s | **9,214×** | 6.1e-04 | 3.2e-03 |
| Payload forward (D=4) | 32.91 ms | 134.36 s | **4,083×** | 5.0e-05 | 9.5e-03 |
| Query grad (scalar) | 26.46 ms | 131.76 s | **4,979×** | 2.8e-02 | 9.7e-04 |
| Query grad (payload) | 74.69 ms | 196.92 s | **2,636×** | 2.3e-02 | 2.6e-03 |
| Geometry grad (scalar) | 179.32 ms | 16.42 s | **91.5×** | 1.2e-04 | 1.3e-04 |
| Geometry grad (payload) | 166.27 ms | 20.87 s | **125×** | 3.0e-03 | 9.8e-04 |
| Payload grad | 66.68 ms | 9.34 s | **140×** | 3.7e-07 | 1.0e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 2.07 ms |
| `PayloadField` (BVH build) | 2.65 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 181.16 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 166.33 ms |


#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.43 ms | 25.62 s | **2,456×** | 5.8e-04 | 3.1e-03 |
| Payload forward (D=4) | 30.16 ms | 31.59 s | **1,047×** | 7.9e-05 | 9.2e-03 |
| Query grad (scalar) | 25.34 ms | 31.00 s | **1,223×** | 2.4e-02 | 8.0e-04 |
| Query grad (payload) | 69.44 ms | 46.17 s | **665×** | 2.2e-02 | 1.6e-03 |
| Geometry grad (scalar) | 50.51 ms | 4.40 s | **87.2×** | 3.1e-04 | 1.1e-04 |
| Geometry grad (payload) | 49.53 ms | 5.57 s | **113×** | 6.0e-03 | 9.2e-04 |
| Payload grad | 19.25 ms | 2.62 s | **136×** | 1.2e-06 | 9.8e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.02 ms |
| `PayloadField` (BVH build) | 1.08 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 51.96 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 47.11 ms |


#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.82 ms | 6.35 s | **720×** | 5.7e-04 | 3.0e-03 |
| Payload forward (D=4) | 25.20 ms | 7.76 s | **308×** | 1.2e-04 | 6.2e-03 |
| Query grad (scalar) | 21.12 ms | 7.66 s | **363×** | 1.9e-02 | 4.3e-04 |
| Query grad (payload) | 59.58 ms | 11.20 s | **188×** | 1.6e-02 | 3.2e-04 |
| Geometry grad (scalar) | 18.13 ms | 1.41 s | **77.7×** | 9.9e-04 | 8.2e-05 |
| Geometry grad (payload) | 17.07 ms | 1.71 s | **100.0×** | 1.2e-02 | 6.1e-04 |
| Payload grad | 8.29 ms | 989.00 ms | **119×** | 4.8e-06 | 9.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.05 ms |
| `PayloadField` (BVH build) | 1.01 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 20.08 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 19.37 ms |


#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.86 ms | 1.64 s | **209×** | 5.3e-04 | 2.8e-03 |
| Payload forward (D=4) | 21.59 ms | 1.98 s | **91.5×** | 1.6e-04 | 4.1e-03 |
| Query grad (scalar) | 17.89 ms | 1.93 s | **108×** | 1.3e-02 | 3.1e-03 |
| Query grad (payload) | 50.56 ms | 2.80 s | **55.5×** | 1.2e-02 | 2.1e-04 |
| Geometry grad (scalar) | 25.24 ms | 951.48 ms | **37.7×** | 2.5e-03 | 7.8e-04 |
| Geometry grad (payload) | 21.72 ms | 1.25 s | **57.7×** | 2.5e-02 | 6.1e-04 |
| Payload grad | 6.70 ms | 900.85 ms | **135×** | 2.0e-05 | 8.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.92 ms |
| `PayloadField` (BVH build) | 0.98 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 25.62 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 25.62 ms |


#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.66 ms | 728.02 ms | **437×** | 2.0e-04 | 6.4e-02 |
| Payload forward (D=4) | 2.54 ms | 842.01 ms | **331×** | 4.7e-05 | 1.1e-02 |
| Query grad (scalar) | 2.14 ms | 826.25 ms | **385×** | 7.6e-02 | 1.6e-02 |
| Query grad (payload) | 3.98 ms | 1.15 s | **288×** | 4.8e-02 | 2.9e-03 |
| Geometry grad (scalar) | 14.49 ms | 947.53 ms | **65.4×** | 1.0e-02 | 1.5e-03 |
| Geometry grad (payload) | 11.90 ms | 1.34 s | **113×** | 1.2e-01 | 1.9e-03 |
| Payload grad | 1.98 ms | 903.02 ms | **456×** | 2.5e-08 | 5.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.89 ms |
| `PayloadField` (BVH build) | 0.86 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 17.10 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 15.88 ms |


#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.74 ms | 392.12 ms | **225×** | 1.4e-04 | 3.9e-03 |
| Payload forward (D=4) | 2.87 ms | 424.18 ms | **148×** | 7.1e-05 | 4.4e-03 |
| Query grad (scalar) | 2.50 ms | 424.73 ms | **170×** | 3.2e-02 | 2.0e-03 |
| Query grad (payload) | 5.08 ms | 517.70 ms | **102×** | 3.6e-02 | 2.3e-04 |
| Geometry grad (scalar) | 15.65 ms | 940.78 ms | **60.1×** | 3.6e-02 | 1.1e-03 |
| Geometry grad (payload) | 15.83 ms | 1.23 s | **77.6×** | 2.1e-01 | 7.3e-04 |
| Payload grad | 5.08 ms | 890.04 ms | **175×** | 1.2e-07 | 4.0e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.81 ms |
| `PayloadField` (BVH build) | 0.92 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 18.09 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 20.45 ms |


#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.56 ms | 136.22 s | **15,907×** | 5.0e-04 | 3.0e-03 |
| Payload forward (D=4) | 22.05 ms | 182.25 s | **8,265×** | 4.7e-05 | 1.0e-02 |
| Query grad (scalar) | 19.01 ms | 165.13 s | **8,685×** | 2.7e-02 | 1.2e-03 |
| Query grad (payload) | 51.01 ms | 259.91 s | **5,095×** | 1.7e-02 | 2.9e-03 |
| Geometry grad (scalar) | 215.35 ms | 20.49 s | **95.1×** | 1.0e-04 | 2.5e-04 |
| Geometry grad (payload) | 198.80 ms | 26.06 s | **131×** | 2.6e-03 | 9.5e-04 |
| Payload grad | 79.03 ms | 11.72 s | **148×** | 3.2e-07 | 1.1e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 2.60 ms |
| `PayloadField` (BVH build) | 2.49 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 216.48 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 200.45 ms |


#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.06 ms | 36.92 s | **5,229×** | 5.0e-04 | 3.1e-03 |
| Payload forward (D=4) | 18.50 ms | 45.56 s | **2,463×** | 6.1e-05 | 1.0e-02 |
| Query grad (scalar) | 16.39 ms | 44.73 s | **2,730×** | 2.7e-02 | 1.3e-03 |
| Query grad (payload) | 44.24 ms | 66.68 s | **1,507×** | 2.2e-02 | 2.3e-03 |
| Geometry grad (scalar) | 65.89 ms | 5.74 s | **87.1×** | 2.3e-04 | 2.0e-04 |
| Geometry grad (payload) | 61.25 ms | 7.30 s | **119×** | 4.9e-03 | 9.4e-04 |
| Payload grad | 25.10 ms | 3.60 s | **143×** | 7.4e-07 | 9.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.01 ms |
| `PayloadField` (BVH build) | 2.00 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 67.96 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 63.18 ms |


#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.28 ms | 8.80 s | **1,402×** | 4.9e-04 | 3.0e-03 |
| Payload forward (D=4) | 16.54 ms | 10.78 s | **652×** | 9.4e-05 | 7.3e-03 |
| Query grad (scalar) | 14.41 ms | 10.57 s | **734×** | 2.1e-02 | 8.5e-04 |
| Query grad (payload) | 40.06 ms | 15.62 s | **390×** | 1.8e-02 | 5.8e-04 |
| Geometry grad (scalar) | 23.36 ms | 2.08 s | **89.1×** | 6.8e-04 | 1.3e-04 |
| Geometry grad (payload) | 22.26 ms | 2.71 s | **122×** | 1.0e-02 | 7.3e-04 |
| Payload grad | 9.69 ms | 1.33 s | **137×** | 2.8e-06 | 8.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.00 ms |
| `PayloadField` (BVH build) | 1.06 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 25.56 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 24.63 ms |


#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 5.38 ms | 2.20 s | **410×** | 4.7e-04 | 2.9e-03 |
| Payload forward (D=4) | 13.87 ms | 2.68 s | **193×** | 1.4e-04 | 4.6e-03 |
| Query grad (scalar) | 11.71 ms | 2.62 s | **224×** | 1.4e-02 | 3.6e-04 |
| Query grad (payload) | 32.34 ms | 3.85 s | **119×** | 1.3e-02 | 1.3e-04 |
| Geometry grad (scalar) | 20.52 ms | 936.41 ms | **45.6×** | 1.9e-03 | 8.8e-05 |
| Geometry grad (payload) | 17.21 ms | 1.25 s | **72.6×** | 2.1e-02 | 3.5e-04 |
| Payload grad | 6.22 ms | 910.63 ms | **146×** | 1.2e-05 | 7.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.92 ms |
| `PayloadField` (BVH build) | 1.01 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 21.19 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 21.64 ms |


#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 33.07 ms | 3496.24 s | **105,708×** | 4.1e-04 | 3.6e-03 |
| Payload forward (D=4) | 72.07 ms | 5075.63 s | **70,424×** | 1.9e-05 | 1.5e-02 |
| Query grad (scalar) | 45.65 ms | 4237.42 s | **92,822×** | 2.8e-06 | 1.4e-03 |
| Query grad (payload) | 112.98 ms | 7053.51 s | **62,429×** | 5.5e-07 | 3.9e-03 |
| Geometry grad (scalar) | 5.29 s | 517.26 s | **97.9×** | 1.1e-09 | 7.6e-04 |
| Geometry grad (payload) | 4.83 s | 661.53 s | **137×** | 5.4e-08 | 9.4e-04 |
| Payload grad | 1.85 s | 293.99 s | **159×** | 3.1e-08 | 1.5e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 56.56 ms |
| `PayloadField` (BVH build) | 68.99 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.25 s |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 4.83 s |


### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **4,068×** | **1,720×** | **92.0×** | **143×** | 9.7e-03 | 311.34 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | **742×** | **302×** | **89.8×** | **118×** | 5.6e-03 | 224.28 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | **215×** | **87.8×** | **40.6×** | **108×** | 4.3e-03 | 195.77 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | **78.1×** | **31.3×** | **35.6×** | **126×** | 3.1e-03 | 175.91 ms |
| `bun_zipper_res4.ply` | 948 | 453 | **55.3×** | **21.8×** | **22.5×** | **98.0×** | 2.1e-03 | 165.50 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | **9,214×** | **4,083×** | **91.5×** | **140×** | 9.5e-03 | 558.15 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | **2,456×** | **1,047×** | **87.2×** | **136×** | 9.2e-03 | 254.66 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | **720×** | **308×** | **77.7×** | **119×** | 6.2e-03 | 158.21 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | **209×** | **91.5×** | **37.7×** | **135×** | 4.1e-03 | 151.55 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | **437×** | **331×** | **65.4×** | **456×** | 6.4e-02 | 38.70 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | **225×** | **148×** | **60.1×** | **175×** | 4.4e-03 | 48.75 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | **15,907×** | **8,265×** | **95.1×** | **148×** | 1.0e-02 | 593.81 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | **5,229×** | **2,463×** | **87.1×** | **143×** | 1.0e-02 | 238.42 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | **1,402×** | **652×** | **89.1×** | **137×** | 7.3e-03 | 132.60 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | **410×** | **193×** | **45.6×** | **146×** | 4.6e-03 | 107.24 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | **105,708×** | **70,424×** | **97.9×** | **159×** | 1.5e-02 | 12.23 s |

## Triangle mesh · D = 8

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.01 ms | 43.32 s | **4,329×** | 4.8e-04 | 2.3e-03 |
| Payload forward (D=8) | 43.92 ms | 62.75 s | **1,429×** | 5.7e-05 | 8.6e-03 |
| Query grad (scalar) | 24.42 ms | 52.47 s | **2,149×** | 3.6e-05 | 8.4e-04 |
| Query grad (payload) | 101.51 ms | 104.63 s | **1,031×** | 4.4e-05 | 1.9e-03 |
| Geometry grad (scalar) | 73.65 ms | 6.64 s | **90.2×** | 2.6e-07 | 1.0e-04 |
| Geometry grad (payload) | 70.89 ms | 10.23 s | **144×** | 7.4e-06 | 8.4e-04 |
| Payload grad | 33.13 ms | 4.47 s | **135×** | 5.5e-07 | 8.4e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.07 ms |
| `PayloadField` (BVH build) | 1.87 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 75.58 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 73.11 ms |


#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 12.04 ms | 9.06 s | **752×** | 6.5e-04 | 1.9e-03 |
| Payload forward (D=8) | 49.13 ms | 12.89 s | **262×** | 1.2e-04 | 5.6e-03 |
| Query grad (scalar) | 29.25 ms | 10.84 s | **371×** | 2.4e-02 | 5.0e-04 |
| Query grad (payload) | 115.13 ms | 21.31 s | **185×** | 3.0e-02 | 3.7e-04 |
| Geometry grad (scalar) | 26.86 ms | 2.33 s | **86.8×** | 1.1e-03 | 1.0e-04 |
| Geometry grad (payload) | 24.58 ms | 3.52 s | **143×** | 1.8e-02 | 5.9e-04 |
| Payload grad | 13.02 ms | 1.46 s | **113×** | 3.6e-06 | 7.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.97 ms |
| `PayloadField` (BVH build) | 1.10 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 28.24 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 27.23 ms |


#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.81 ms | 2.29 s | **212×** | 6.1e-04 | 1.8e-03 |
| Payload forward (D=8) | 39.28 ms | 3.28 s | **83.4×** | 1.7e-04 | 4.2e-03 |
| Query grad (scalar) | 25.12 ms | 2.74 s | **109×** | 1.7e-02 | 5.4e-04 |
| Query grad (payload) | 92.57 ms | 5.29 s | **57.1×** | 2.2e-02 | 1.8e-04 |
| Geometry grad (scalar) | 24.84 ms | 955.60 ms | **38.5×** | 2.9e-03 | 1.6e-04 |
| Geometry grad (payload) | 20.93 ms | 1.56 s | **74.6×** | 3.8e-02 | 5.4e-04 |
| Payload grad | 10.56 ms | 1.01 s | **95.5×** | 1.5e-05 | 7.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.04 ms |
| `PayloadField` (BVH build) | 1.14 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 24.45 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 25.57 ms |


#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.22 ms | 716.43 ms | **77.7×** | 5.3e-04 | 1.5e-03 |
| Payload forward (D=8) | 30.46 ms | 933.26 ms | **30.6×** | 2.0e-04 | 2.9e-03 |
| Query grad (scalar) | 21.22 ms | 804.31 ms | **37.9×** | 9.7e-03 | 1.1e-03 |
| Query grad (payload) | 67.37 ms | 1.40 s | **20.8×** | 1.4e-02 | 1.2e-04 |
| Geometry grad (scalar) | 27.63 ms | 944.98 ms | **34.2×** | 7.9e-03 | 7.5e-04 |
| Geometry grad (payload) | 23.93 ms | 1.57 s | **65.7×** | 7.5e-02 | 5.7e-04 |
| Payload grad | 8.78 ms | 1.02 s | **116×** | 3.0e-07 | 4.4e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.88 ms |
| `PayloadField` (BVH build) | 0.99 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 32.00 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 28.04 ms |


#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.33 ms | 350.07 ms | **55.3×** | 4.4e-04 | 1.2e-03 |
| Payload forward (D=8) | 18.07 ms | 414.04 ms | **22.9×** | 2.2e-04 | 2.3e-03 |
| Query grad (scalar) | 12.03 ms | 367.20 ms | **30.5×** | 5.0e-03 | 3.8e-04 |
| Query grad (payload) | 36.12 ms | 516.95 ms | **14.3×** | 9.0e-03 | 9.4e-05 |
| Geometry grad (scalar) | 44.66 ms | 941.36 ms | **21.1×** | 2.0e-02 | 5.7e-04 |
| Geometry grad (payload) | 41.45 ms | 1.56 s | **37.6×** | 1.5e-01 | 6.0e-04 |
| Payload grad | 11.35 ms | 1.01 s | **88.9×** | 5.2e-07 | 2.7e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.87 ms |
| `PayloadField` (BVH build) | 0.83 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 48.35 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 50.69 ms |


#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 11.77 ms | 109.18 s | **9,277×** | 6.1e-04 | 3.2e-03 |
| Payload forward (D=8) | 44.83 ms | 168.72 s | **3,764×** | 5.0e-05 | 9.6e-03 |
| Query grad (scalar) | 27.27 ms | 131.76 s | **4,832×** | 2.8e-02 | 9.7e-04 |
| Query grad (payload) | 108.80 ms | 277.72 s | **2,552×** | 3.1e-02 | 3.1e-03 |
| Geometry grad (scalar) | 179.18 ms | 16.49 s | **92.0×** | 1.2e-04 | 1.3e-04 |
| Geometry grad (payload) | 169.58 ms | 25.13 s | **148×** | 4.1e-03 | 9.0e-04 |
| Payload grad | 76.34 ms | 10.62 s | **139×** | 3.5e-07 | 9.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 2.10 ms |
| `PayloadField` (BVH build) | 3.35 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 179.39 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 171.30 ms |


#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.33 ms | 25.63 s | **2,480×** | 5.8e-04 | 3.1e-03 |
| Payload forward (D=8) | 39.63 ms | 37.06 s | **935×** | 8.1e-05 | 9.1e-03 |
| Query grad (scalar) | 24.63 ms | 31.01 s | **1,259×** | 2.4e-02 | 8.0e-04 |
| Query grad (payload) | 97.28 ms | 61.67 s | **634×** | 2.9e-02 | 1.4e-03 |
| Geometry grad (scalar) | 49.86 ms | 4.39 s | **88.1×** | 3.1e-04 | 1.1e-04 |
| Geometry grad (payload) | 48.35 ms | 6.64 s | **137×** | 8.2e-03 | 9.0e-04 |
| Payload grad | 22.74 ms | 2.93 s | **129×** | 1.2e-06 | 9.1e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.01 ms |
| `PayloadField` (BVH build) | 1.18 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 51.74 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 48.82 ms |


#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.89 ms | 6.36 s | **715×** | 5.7e-04 | 3.0e-03 |
| Payload forward (D=8) | 32.76 ms | 9.05 s | **276×** | 1.2e-04 | 6.3e-03 |
| Query grad (scalar) | 21.07 ms | 7.63 s | **362×** | 1.9e-02 | 4.3e-04 |
| Query grad (payload) | 80.43 ms | 14.86 s | **185×** | 2.3e-02 | 3.7e-04 |
| Geometry grad (scalar) | 18.55 ms | 1.41 s | **76.1×** | 9.9e-04 | 8.2e-05 |
| Geometry grad (payload) | 17.69 ms | 1.97 s | **111×** | 1.7e-02 | 6.3e-04 |
| Payload grad | 9.86 ms | 1.16 s | **118×** | 4.7e-06 | 8.0e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.01 ms |
| `PayloadField` (BVH build) | 1.14 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 20.32 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 19.76 ms |


#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.84 ms | 1.67 s | **213×** | 5.3e-04 | 2.8e-03 |
| Payload forward (D=8) | 26.81 ms | 2.31 s | **86.3×** | 1.6e-04 | 4.2e-03 |
| Query grad (scalar) | 17.76 ms | 1.95 s | **110×** | 1.3e-02 | 3.1e-03 |
| Query grad (payload) | 63.57 ms | 3.70 s | **58.2×** | 1.7e-02 | 1.9e-04 |
| Geometry grad (scalar) | 22.04 ms | 950.12 ms | **43.1×** | 2.5e-03 | 7.8e-04 |
| Geometry grad (payload) | 22.53 ms | 1.58 s | **70.3×** | 3.4e-02 | 5.6e-04 |
| Payload grad | 8.33 ms | 1.04 s | **125×** | 1.9e-05 | 7.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.93 ms |
| `PayloadField` (BVH build) | 1.04 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 25.78 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 25.90 ms |


#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.73 ms | 715.54 ms | **413×** | 2.0e-04 | 6.4e-02 |
| Payload forward (D=8) | 2.91 ms | 927.06 ms | **319×** | 4.5e-05 | 1.2e-02 |
| Query grad (scalar) | 2.21 ms | 809.59 ms | **366×** | 7.6e-02 | 1.6e-02 |
| Query grad (payload) | 4.61 ms | 1.39 s | **303×** | 6.4e-02 | 2.0e-03 |
| Geometry grad (scalar) | 14.48 ms | 940.27 ms | **64.9×** | 1.0e-02 | 1.5e-03 |
| Geometry grad (payload) | 11.59 ms | 1.55 s | **133×** | 1.5e-01 | 1.5e-03 |
| Payload grad | 2.32 ms | 1.03 s | **444×** | 2.8e-08 | 6.8e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.88 ms |
| `PayloadField` (BVH build) | 0.90 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 16.70 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 14.39 ms |


#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.79 ms | 423.32 ms | **236×** | 1.4e-04 | 3.9e-03 |
| Payload forward (D=8) | 3.38 ms | 484.01 ms | **143×** | 6.9e-05 | 4.3e-03 |
| Query grad (scalar) | 2.50 ms | 447.67 ms | **179×** | 3.2e-02 | 2.0e-03 |
| Query grad (payload) | 6.10 ms | 634.02 ms | **104×** | 5.0e-02 | 2.4e-04 |
| Geometry grad (scalar) | 16.60 ms | 948.22 ms | **57.1×** | 3.6e-02 | 1.1e-03 |
| Geometry grad (payload) | 16.98 ms | 1.59 s | **93.4×** | 2.7e-01 | 6.8e-04 |
| Payload grad | 6.47 ms | 1.03 s | **160×** | 1.4e-07 | 4.1e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.82 ms |
| `PayloadField` (BVH build) | 0.85 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 22.58 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 17.78 ms |


#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.42 ms | 136.18 s | **16,181×** | 5.0e-04 | 3.0e-03 |
| Payload forward (D=8) | 30.22 ms | 255.33 s | **8,450×** | 4.7e-05 | 9.9e-03 |
| Query grad (scalar) | 18.88 ms | 165.09 s | **8,744×** | 2.7e-02 | 1.2e-03 |
| Query grad (payload) | 70.37 ms | 386.29 s | **5,490×** | 2.7e-02 | 3.0e-03 |
| Geometry grad (scalar) | 216.07 ms | 20.63 s | **95.5×** | 1.0e-04 | 2.5e-04 |
| Geometry grad (payload) | 205.44 ms | 31.71 s | **154×** | 3.5e-03 | 8.9e-04 |
| Payload grad | 91.79 ms | 13.49 s | **147×** | 2.9e-07 | 9.8e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 2.74 ms |
| `PayloadField` (BVH build) | 4.39 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 217.65 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 203.78 ms |


#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.05 ms | 37.00 s | **5,244×** | 5.0e-04 | 3.1e-03 |
| Payload forward (D=8) | 24.69 ms | 53.48 s | **2,166×** | 6.2e-05 | 1.0e-02 |
| Query grad (scalar) | 16.42 ms | 44.76 s | **2,727×** | 2.7e-02 | 1.3e-03 |
| Query grad (payload) | 60.98 ms | 89.14 s | **1,462×** | 3.2e-02 | 2.2e-03 |
| Geometry grad (scalar) | 66.49 ms | 5.75 s | **86.6×** | 2.3e-04 | 2.0e-04 |
| Geometry grad (payload) | 63.49 ms | 8.72 s | **137×** | 6.6e-03 | 8.9e-04 |
| Payload grad | 28.95 ms | 3.98 s | **137×** | 6.8e-07 | 9.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.58 ms |
| `PayloadField` (BVH build) | 1.75 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 67.92 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 63.96 ms |


#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.35 ms | 8.78 s | **1,383×** | 4.9e-04 | 3.0e-03 |
| Payload forward (D=8) | 21.25 ms | 12.58 s | **592×** | 9.5e-05 | 7.5e-03 |
| Query grad (scalar) | 14.74 ms | 10.55 s | **716×** | 2.1e-02 | 8.5e-04 |
| Query grad (payload) | 53.14 ms | 20.74 s | **390×** | 2.5e-02 | 9.7e-04 |
| Geometry grad (scalar) | 24.15 ms | 2.36 s | **97.8×** | 6.8e-04 | 1.3e-04 |
| Geometry grad (payload) | 22.13 ms | 3.54 s | **160×** | 1.3e-02 | 8.3e-04 |
| Payload grad | 11.23 ms | 1.43 s | **127×** | 2.7e-06 | 8.4e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.93 ms |
| `PayloadField` (BVH build) | 1.08 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 25.95 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 24.02 ms |


#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 5.31 ms | 2.19 s | **412×** | 4.7e-04 | 2.9e-03 |
| Payload forward (D=8) | 16.72 ms | 3.14 s | **188×** | 1.4e-04 | 5.1e-03 |
| Query grad (scalar) | 11.95 ms | 2.60 s | **218×** | 1.4e-02 | 3.6e-04 |
| Query grad (payload) | 41.33 ms | 5.06 s | **122×** | 1.7e-02 | 2.5e-04 |
| Geometry grad (scalar) | 19.91 ms | 958.06 ms | **48.1×** | 1.9e-03 | 8.8e-05 |
| Geometry grad (payload) | 18.16 ms | 1.57 s | **86.3×** | 2.8e-02 | 6.0e-04 |
| Payload grad | 7.44 ms | 1.04 s | **139×** | 1.1e-05 | 7.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.90 ms |
| `PayloadField` (BVH build) | 1.02 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 21.88 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 21.61 ms |


#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 31.97 ms | 3507.32 s | **109,721×** | 4.1e-04 | 3.6e-03 |
| Payload forward (D=8) | 101.73 ms | 6577.63 s | **64,658×** | 1.8e-05 | 1.1e-02 |
| Query grad (scalar) | 44.17 ms | 4237.31 s | **95,931×** | 2.8e-06 | 1.4e-03 |
| Query grad (payload) | 140.89 ms | 9948.84 s | **70,613×** | 6.9e-07 | 3.9e-03 |
| Geometry grad (scalar) | 5.24 s | 517.62 s | **98.7×** | 1.1e-09 | 7.6e-04 |
| Geometry grad (payload) | 4.96 s | 802.59 s | **162×** | 7.5e-08 | 1.1e-03 |
| Payload grad | 2.10 s | 334.00 s | **159×** | 2.7e-08 | 1.5e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 57.10 ms |
| `PayloadField` (BVH build) | 87.07 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.24 s |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 4.97 s |


### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **4,329×** | **1,429×** | **90.2×** | **135×** | 8.6e-03 | 357.52 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | **752×** | **262×** | **86.8×** | **113×** | 5.6e-03 | 270.02 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | **212×** | **83.4×** | **38.5×** | **95.5×** | 4.2e-03 | 224.10 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | **77.7×** | **30.6×** | **34.2×** | **116×** | 2.9e-03 | 188.62 ms |
| `bun_zipper_res4.ply` | 948 | 453 | **55.3×** | **22.9×** | **21.1×** | **88.9×** | 2.3e-03 | 170.01 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | **9,277×** | **3,764×** | **92.0×** | **139×** | 9.6e-03 | 617.77 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | **2,480×** | **935×** | **88.1×** | **129×** | 9.1e-03 | 292.82 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | **715×** | **276×** | **76.1×** | **118×** | 6.3e-03 | 189.26 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | **213×** | **86.3×** | **43.1×** | **125×** | 4.2e-03 | 168.87 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | **413×** | **319×** | **64.9×** | **444×** | 6.4e-02 | 39.84 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | **236×** | **143×** | **57.1×** | **160×** | 4.3e-03 | 53.83 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | **16,181×** | **8,450×** | **95.5×** | **147×** | 9.9e-03 | 641.18 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | **5,244×** | **2,166×** | **86.6×** | **137×** | 1.0e-02 | 268.07 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | **1,383×** | **592×** | **97.8×** | **127×** | 7.5e-03 | 152.98 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | **412×** | **188×** | **48.1×** | **139×** | 5.1e-03 | 120.82 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | **109,721×** | **64,658×** | **98.7×** | **159×** | 1.1e-02 | 12.62 s |

## Triangle soup · D = 4

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.57 ms | 43.23 s | **4,090×** | 4.8e-04 | 2.3e-03 |
| Payload forward (D=4) | 31.81 ms | 53.42 s | **1,679×** | 5.7e-05 | 9.7e-03 |
| Query grad (scalar) | 23.96 ms | 52.42 s | **2,187×** | 3.6e-05 | 8.4e-04 |
| Query grad (payload) | 71.43 ms | 78.15 s | **1,094×** | 3.2e-05 | 1.8e-03 |
| Geometry grad (scalar) | 74.29 ms | 6.55 s | **88.1×** | 7.0e-07 | 5.9e-04 |
| Geometry grad (payload) | 69.23 ms | 8.30 s | **120×** | 2.2e-06 | 8.3e-04 |
| Payload grad | 28.47 ms | 3.87 s | **136×** | 5.9e-07 | 8.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.89 ms |
| `PayloadField` (BVH build) | 1.86 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 75.15 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 69.99 ms |


#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 12.14 ms | 8.91 s | **735×** | 6.5e-04 | 1.9e-03 |
| Payload forward (D=4) | 36.59 ms | 10.94 s | **299×** | 1.2e-04 | 5.6e-03 |
| Query grad (scalar) | 29.45 ms | 10.74 s | **365×** | 2.4e-02 | 5.0e-04 |
| Query grad (payload) | 84.71 ms | 15.91 s | **188×** | 2.2e-02 | 3.3e-04 |
| Geometry grad (scalar) | 27.36 ms | 1.98 s | **72.4×** | 1.7e-03 | 3.8e-04 |
| Geometry grad (payload) | 24.16 ms | 2.59 s | **107×** | 5.6e-03 | 5.9e-04 |
| Payload grad | 11.07 ms | 1.23 s | **111×** | 3.8e-06 | 7.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.81 ms |
| `PayloadField` (BVH build) | 0.83 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 27.83 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 25.91 ms |


#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.88 ms | 2.23 s | **205×** | 6.1e-04 | 1.8e-03 |
| Payload forward (D=4) | 32.06 ms | 2.72 s | **84.7×** | 1.7e-04 | 4.3e-03 |
| Query grad (scalar) | 25.41 ms | 2.65 s | **104×** | 1.7e-02 | 5.4e-04 |
| Query grad (payload) | 73.55 ms | 3.92 s | **53.3×** | 1.6e-02 | 2.1e-04 |
| Geometry grad (scalar) | 22.51 ms | 837.51 ms | **37.2×** | 3.5e-03 | 3.6e-04 |
| Geometry grad (payload) | 20.76 ms | 1.13 s | **54.6×** | 1.1e-02 | 5.9e-04 |
| Payload grad | 8.81 ms | 789.00 ms | **89.5×** | 1.6e-05 | 7.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.74 ms |
| `PayloadField` (BVH build) | 0.76 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 24.37 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 23.06 ms |


#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.27 ms | 611.81 ms | **66.0×** | 5.3e-04 | 1.5e-03 |
| Payload forward (D=4) | 26.70 ms | 727.44 ms | **27.2×** | 2.0e-04 | 3.1e-03 |
| Query grad (scalar) | 20.37 ms | 709.12 ms | **34.8×** | 9.7e-03 | 1.1e-03 |
| Query grad (payload) | 57.67 ms | 1.00 s | **17.4×** | 1.0e-02 | 1.3e-04 |
| Geometry grad (scalar) | 25.57 ms | 837.78 ms | **32.8×** | 6.8e-03 | 3.2e-04 |
| Geometry grad (payload) | 27.50 ms | 1.14 s | **41.5×** | 2.2e-02 | 5.9e-04 |
| Payload grad | 7.08 ms | 796.00 ms | **112×** | 2.8e-07 | 3.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.71 ms |
| `PayloadField` (BVH build) | 0.78 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 31.06 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 30.33 ms |


#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.32 ms | 253.04 ms | **40.0×** | 4.4e-04 | 1.2e-03 |
| Payload forward (D=4) | 17.11 ms | 275.66 ms | **16.1×** | 2.0e-04 | 2.1e-03 |
| Query grad (scalar) | 11.90 ms | 273.40 ms | **23.0×** | 5.0e-03 | 3.8e-04 |
| Query grad (payload) | 33.54 ms | 341.34 ms | **10.2×** | 5.7e-03 | 7.5e-05 |
| Geometry grad (scalar) | 44.56 ms | 836.85 ms | **18.8×** | 1.3e-02 | 2.8e-04 |
| Geometry grad (payload) | 41.32 ms | 1.15 s | **27.8×** | 4.3e-02 | 5.7e-04 |
| Payload grad | 8.98 ms | 801.88 ms | **89.3×** | 5.2e-07 | 2.5e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.63 ms |
| `PayloadField` (BVH build) | 0.62 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 48.16 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 47.42 ms |


#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 11.82 ms | 108.89 s | **9,209×** | 6.1e-04 | 3.2e-03 |
| Payload forward (D=4) | 32.96 ms | 134.08 s | **4,068×** | 5.0e-05 | 9.5e-03 |
| Query grad (scalar) | 27.42 ms | 131.50 s | **4,796×** | 2.8e-02 | 9.7e-04 |
| Query grad (payload) | 75.31 ms | 196.64 s | **2,611×** | 2.3e-02 | 2.6e-03 |
| Geometry grad (scalar) | 177.86 ms | 15.69 s | **88.2×** | 3.6e-04 | 5.8e-04 |
| Geometry grad (payload) | 163.98 ms | 20.42 s | **125×** | 1.2e-03 | 9.7e-04 |
| Payload grad | 65.73 ms | 9.17 s | **139×** | 3.7e-07 | 1.0e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.57 ms |
| `PayloadField` (BVH build) | 2.20 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 179.38 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 165.49 ms |


#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.46 ms | 25.53 s | **2,441×** | 5.8e-04 | 3.1e-03 |
| Payload forward (D=4) | 29.77 ms | 31.49 s | **1,058×** | 7.9e-05 | 9.2e-03 |
| Query grad (scalar) | 24.83 ms | 31.11 s | **1,253×** | 2.4e-02 | 8.0e-04 |
| Query grad (payload) | 69.70 ms | 46.06 s | **661×** | 2.2e-02 | 1.6e-03 |
| Geometry grad (scalar) | 50.32 ms | 4.27 s | **84.9×** | 7.1e-04 | 5.7e-04 |
| Geometry grad (payload) | 47.64 ms | 5.45 s | **114×** | 2.4e-03 | 9.2e-04 |
| Payload grad | 19.00 ms | 2.53 s | **133×** | 1.2e-06 | 9.8e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.44 ms |
| `PayloadField` (BVH build) | 1.44 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 52.10 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 47.47 ms |


#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.97 ms | 6.27 s | **699×** | 5.7e-04 | 3.0e-03 |
| Payload forward (D=4) | 25.46 ms | 7.67 s | **301×** | 1.2e-04 | 6.2e-03 |
| Query grad (scalar) | 20.52 ms | 7.53 s | **367×** | 1.9e-02 | 4.3e-04 |
| Query grad (payload) | 59.86 ms | 11.09 s | **185×** | 1.6e-02 | 3.2e-04 |
| Geometry grad (scalar) | 18.77 ms | 1.31 s | **69.7×** | 1.4e-03 | 3.4e-04 |
| Geometry grad (payload) | 17.33 ms | 1.62 s | **93.5×** | 4.9e-03 | 6.1e-04 |
| Payload grad | 8.08 ms | 903.86 ms | **112×** | 4.8e-06 | 9.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.78 ms |
| `PayloadField` (BVH build) | 0.82 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 20.59 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 19.31 ms |


#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.90 ms | 1.57 s | **199×** | 5.3e-04 | 2.8e-03 |
| Payload forward (D=4) | 21.69 ms | 1.89 s | **87.2×** | 1.6e-04 | 4.1e-03 |
| Query grad (scalar) | 17.67 ms | 1.84 s | **104×** | 1.3e-02 | 3.1e-03 |
| Query grad (payload) | 50.21 ms | 2.71 s | **53.9×** | 1.2e-02 | 2.1e-04 |
| Geometry grad (scalar) | 24.17 ms | 861.72 ms | **35.6×** | 2.9e-03 | 3.8e-04 |
| Geometry grad (payload) | 22.11 ms | 1.15 s | **52.1×** | 1.0e-02 | 5.5e-04 |
| Payload grad | 6.74 ms | 808.78 ms | **120×** | 2.0e-05 | 8.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.79 ms |
| `PayloadField` (BVH build) | 0.79 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 25.86 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 24.90 ms |


#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.71 ms | 628.27 ms | **367×** | 2.0e-04 | 6.4e-02 |
| Payload forward (D=4) | 2.59 ms | 751.19 ms | **291×** | 4.7e-05 | 1.1e-02 |
| Query grad (scalar) | 2.23 ms | 720.10 ms | **322×** | 7.6e-02 | 1.6e-02 |
| Query grad (payload) | 4.01 ms | 1.01 s | **252×** | 4.8e-02 | 2.9e-03 |
| Geometry grad (scalar) | 12.32 ms | 857.21 ms | **69.6×** | 1.5e-02 | 1.1e-03 |
| Geometry grad (payload) | 11.76 ms | 1.15 s | **98.1×** | 5.1e-02 | 2.0e-03 |
| Payload grad | 1.93 ms | 812.43 ms | **421×** | 2.5e-08 | 5.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.71 ms |
| `PayloadField` (BVH build) | 0.73 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 17.16 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 15.32 ms |


#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.76 ms | 298.81 ms | **170×** | 1.4e-04 | 3.9e-03 |
| Payload forward (D=4) | 2.88 ms | 323.55 ms | **112×** | 7.1e-05 | 4.4e-03 |
| Query grad (scalar) | 2.51 ms | 314.60 ms | **125×** | 3.2e-02 | 2.0e-03 |
| Query grad (payload) | 5.07 ms | 424.34 ms | **83.6×** | 3.6e-02 | 2.3e-04 |
| Geometry grad (scalar) | 16.32 ms | 865.87 ms | **53.1×** | 2.9e-02 | 3.5e-04 |
| Geometry grad (payload) | 15.24 ms | 1.16 s | **76.2×** | 1.0e-01 | 6.8e-04 |
| Payload grad | 5.01 ms | 814.71 ms | **163×** | 1.2e-07 | 4.0e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.65 ms |
| `PayloadField` (BVH build) | 0.70 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 20.21 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 19.72 ms |


#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.68 ms | 135.84 s | **15,642×** | 5.0e-04 | 3.0e-03 |
| Payload forward (D=4) | 22.25 ms | 167.78 s | **7,542×** | 4.7e-05 | 1.0e-02 |
| Query grad (scalar) | 19.19 ms | 164.01 s | **8,548×** | 2.7e-02 | 1.2e-03 |
| Query grad (payload) | 51.19 ms | 245.33 s | **4,793×** | 1.7e-02 | 2.9e-03 |
| Geometry grad (scalar) | 213.76 ms | 19.75 s | **92.4×** | 3.2e-04 | 5.0e-04 |
| Geometry grad (payload) | 196.73 ms | 25.27 s | **128×** | 1.1e-03 | 9.5e-04 |
| Payload grad | 78.47 ms | 11.36 s | **145×** | 3.2e-07 | 1.1e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.94 ms |
| `PayloadField` (BVH build) | 2.02 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 215.29 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 199.11 ms |


#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.14 ms | 36.86 s | **5,162×** | 5.0e-04 | 3.1e-03 |
| Payload forward (D=4) | 18.51 ms | 45.45 s | **2,456×** | 6.1e-05 | 1.0e-02 |
| Query grad (scalar) | 16.13 ms | 44.83 s | **2,780×** | 2.7e-02 | 1.3e-03 |
| Query grad (payload) | 44.38 ms | 66.57 s | **1,500×** | 2.2e-02 | 2.3e-03 |
| Geometry grad (scalar) | 65.81 ms | 5.44 s | **82.6×** | 5.8e-04 | 5.0e-04 |
| Geometry grad (payload) | 60.78 ms | 6.93 s | **114×** | 2.0e-03 | 9.3e-04 |
| Payload grad | 25.16 ms | 3.24 s | **129×** | 7.4e-07 | 9.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.82 ms |
| `PayloadField` (BVH build) | 0.93 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 67.86 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 62.31 ms |


#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.25 ms | 8.65 s | **1,385×** | 4.9e-04 | 3.0e-03 |
| Payload forward (D=4) | 16.42 ms | 10.65 s | **649×** | 9.4e-05 | 7.3e-03 |
| Query grad (scalar) | 14.83 ms | 10.45 s | **705×** | 2.1e-02 | 8.5e-04 |
| Query grad (payload) | 39.64 ms | 15.49 s | **391×** | 1.8e-02 | 5.8e-04 |
| Geometry grad (scalar) | 23.51 ms | 1.96 s | **83.3×** | 1.2e-03 | 4.3e-04 |
| Geometry grad (payload) | 21.86 ms | 2.56 s | **117×** | 4.0e-03 | 7.1e-04 |
| Payload grad | 9.54 ms | 1.19 s | **125×** | 2.8e-06 | 8.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.76 ms |
| `PayloadField` (BVH build) | 0.80 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 25.82 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 23.78 ms |


#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 5.31 ms | 2.11 s | **398×** | 4.7e-04 | 2.9e-03 |
| Payload forward (D=4) | 13.81 ms | 2.58 s | **187×** | 1.4e-04 | 4.6e-03 |
| Query grad (scalar) | 11.79 ms | 2.53 s | **214×** | 1.4e-02 | 3.6e-04 |
| Query grad (payload) | 32.33 ms | 3.77 s | **117×** | 1.3e-02 | 1.3e-04 |
| Geometry grad (scalar) | 18.56 ms | 848.39 ms | **45.7×** | 2.4e-03 | 3.5e-04 |
| Geometry grad (payload) | 16.88 ms | 1.15 s | **67.8×** | 8.1e-03 | 3.7e-04 |
| Payload grad | 6.05 ms | 804.72 ms | **133×** | 1.2e-05 | 7.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.72 ms |
| `PayloadField` (BVH build) | 0.76 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 23.24 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 20.65 ms |


#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 31.44 ms | 3495.37 s | **111,176×** | 4.1e-04 | 3.6e-03 |
| Payload forward (D=4) | 73.20 ms | 5063.25 s | **69,169×** | 1.9e-05 | 1.5e-02 |
| Query grad (scalar) | 44.93 ms | 4225.00 s | **94,034×** | 2.8e-06 | 1.4e-03 |
| Query grad (payload) | 113.07 ms | 7041.61 s | **62,279×** | 5.5e-07 | 3.9e-03 |
| Geometry grad (scalar) | 5.20 s | 495.21 s | **95.3×** | 6.1e-09 | 6.5e-04 |
| Geometry grad (payload) | 4.86 s | 638.34 s | **131×** | 2.2e-08 | 9.4e-04 |
| Payload grad | 1.85 s | 283.86 s | **153×** | 3.1e-08 | 1.5e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 32.12 ms |
| `PayloadField` (BVH build) | 44.87 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.20 s |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 4.79 s |


### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **4,090×** | **1,679×** | **88.1×** | **136×** | 9.7e-03 | 309.76 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | **735×** | **299×** | **72.4×** | **111×** | 5.6e-03 | 225.49 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | **205×** | **84.7×** | **37.2×** | **89.5×** | 4.3e-03 | 193.97 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | **66.0×** | **27.2×** | **32.8×** | **112×** | 3.1e-03 | 174.15 ms |
| `bun_zipper_res4.ply` | 948 | 453 | **40.0×** | **16.1×** | **18.8×** | **89.3×** | 2.1e-03 | 163.72 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | **9,209×** | **4,068×** | **88.2×** | **139×** | 9.5e-03 | 555.08 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | **2,441×** | **1,058×** | **84.9×** | **133×** | 9.2e-03 | 251.71 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | **699×** | **301×** | **69.7×** | **112×** | 6.2e-03 | 158.98 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | **199×** | **87.2×** | **35.6×** | **120×** | 4.1e-03 | 150.48 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | **367×** | **291×** | **69.6×** | **421×** | 6.4e-02 | 36.56 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | **170×** | **112×** | **53.1×** | **163×** | 4.4e-03 | 48.79 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | **15,642×** | **7,542×** | **92.4×** | **145×** | 1.0e-02 | 590.26 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | **5,162×** | **2,456×** | **82.6×** | **129×** | 1.0e-02 | 237.90 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | **1,385×** | **649×** | **83.3×** | **125×** | 7.3e-03 | 132.05 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | **398×** | **187×** | **45.7×** | **133×** | 4.6e-03 | 104.74 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | **111,176×** | **69,169×** | **95.3×** | **153×** | 1.5e-02 | 12.18 s |

## Triangle soup · D = 8

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.39 ms | 43.19 s | **4,157×** | 4.8e-04 | 2.3e-03 |
| Payload forward (D=8) | 44.09 ms | 62.61 s | **1,420×** | 5.7e-05 | 8.6e-03 |
| Query grad (scalar) | 24.52 ms | 52.37 s | **2,136×** | 3.6e-05 | 8.4e-04 |
| Query grad (payload) | 101.58 ms | 104.48 s | **1,029×** | 4.4e-05 | 1.9e-03 |
| Geometry grad (scalar) | 74.77 ms | 6.61 s | **88.4×** | 7.0e-07 | 5.9e-04 |
| Geometry grad (payload) | 70.79 ms | 10.00 s | **141×** | 3.0e-06 | 8.2e-04 |
| Payload grad | 33.14 ms | 4.36 s | **132×** | 5.5e-07 | 8.4e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.41 ms |
| `PayloadField` (BVH build) | 1.71 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 76.37 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 73.10 ms |


#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 12.13 ms | 8.93 s | **736×** | 6.5e-04 | 1.9e-03 |
| Payload forward (D=8) | 49.03 ms | 12.81 s | **261×** | 1.2e-04 | 5.6e-03 |
| Query grad (scalar) | 29.42 ms | 10.73 s | **365×** | 2.4e-02 | 5.0e-04 |
| Query grad (payload) | 115.54 ms | 21.22 s | **184×** | 3.0e-02 | 3.7e-04 |
| Geometry grad (scalar) | 25.65 ms | 1.95 s | **76.2×** | 1.7e-03 | 3.8e-04 |
| Geometry grad (payload) | 24.44 ms | 3.15 s | **129×** | 7.5e-03 | 5.7e-04 |
| Payload grad | 13.08 ms | 1.34 s | **103×** | 3.6e-06 | 7.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.21 ms |
| `PayloadField` (BVH build) | 0.97 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 27.47 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 25.82 ms |


#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.81 ms | 2.22 s | **205×** | 6.1e-04 | 1.8e-03 |
| Payload forward (D=8) | 39.90 ms | 3.17 s | **79.4×** | 1.7e-04 | 4.2e-03 |
| Query grad (scalar) | 26.31 ms | 2.66 s | **101×** | 1.7e-02 | 5.4e-04 |
| Query grad (payload) | 92.32 ms | 5.18 s | **56.1×** | 2.2e-02 | 1.8e-04 |
| Geometry grad (scalar) | 21.32 ms | 839.37 ms | **39.4×** | 3.5e-03 | 3.6e-04 |
| Geometry grad (payload) | 21.51 ms | 1.46 s | **67.8×** | 1.5e-02 | 5.5e-04 |
| Payload grad | 10.52 ms | 928.93 ms | **88.3×** | 1.5e-05 | 7.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.78 ms |
| `PayloadField` (BVH build) | 0.92 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 24.11 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 23.70 ms |


#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.27 ms | 602.82 ms | **65.0×** | 5.3e-04 | 1.5e-03 |
| Payload forward (D=8) | 30.76 ms | 827.48 ms | **26.9×** | 2.0e-04 | 2.9e-03 |
| Query grad (scalar) | 20.32 ms | 715.70 ms | **35.2×** | 9.7e-03 | 1.1e-03 |
| Query grad (payload) | 67.44 ms | 1.30 s | **19.2×** | 1.4e-02 | 1.2e-04 |
| Geometry grad (scalar) | 25.75 ms | 847.72 ms | **32.9×** | 6.8e-03 | 3.2e-04 |
| Geometry grad (payload) | 25.21 ms | 1.46 s | **58.0×** | 3.0e-02 | 4.8e-04 |
| Payload grad | 8.72 ms | 920.77 ms | **106×** | 3.0e-07 | 4.4e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.68 ms |
| `PayloadField` (BVH build) | 0.76 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 32.90 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 28.24 ms |


#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.34 ms | 255.87 ms | **40.4×** | 4.4e-04 | 1.2e-03 |
| Payload forward (D=8) | 18.15 ms | 310.54 ms | **17.1×** | 2.2e-04 | 2.3e-03 |
| Query grad (scalar) | 12.27 ms | 269.39 ms | **22.0×** | 5.0e-03 | 3.8e-04 |
| Query grad (payload) | 36.01 ms | 426.27 ms | **11.8×** | 9.0e-03 | 9.4e-05 |
| Geometry grad (scalar) | 42.43 ms | 836.03 ms | **19.7×** | 1.3e-02 | 2.8e-04 |
| Geometry grad (payload) | 42.79 ms | 1.46 s | **34.2×** | 5.6e-02 | 5.6e-04 |
| Payload grad | 11.72 ms | 915.52 ms | **78.1×** | 5.2e-07 | 2.7e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.61 ms |
| `PayloadField` (BVH build) | 0.66 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 52.03 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 42.52 ms |


#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 11.91 ms | 108.87 s | **9,140×** | 6.1e-04 | 3.2e-03 |
| Payload forward (D=8) | 44.69 ms | 157.98 s | **3,535×** | 5.0e-05 | 9.6e-03 |
| Query grad (scalar) | 26.83 ms | 132.04 s | **4,922×** | 2.8e-02 | 9.7e-04 |
| Query grad (payload) | 108.81 ms | 263.97 s | **2,426×** | 3.1e-02 | 3.1e-03 |
| Geometry grad (scalar) | 177.54 ms | 15.87 s | **89.4×** | 3.6e-04 | 5.8e-04 |
| Geometry grad (payload) | 169.11 ms | 24.52 s | **145×** | 1.7e-03 | 9.1e-04 |
| Payload grad | 76.17 ms | 10.37 s | **136×** | 3.5e-07 | 9.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.66 ms |
| `PayloadField` (BVH build) | 2.48 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 180.26 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 170.40 ms |


#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 10.51 ms | 25.53 s | **2,430×** | 5.8e-04 | 3.1e-03 |
| Payload forward (D=8) | 39.72 ms | 36.94 s | **930×** | 8.1e-05 | 9.1e-03 |
| Query grad (scalar) | 24.89 ms | 30.91 s | **1,242×** | 2.4e-02 | 8.0e-04 |
| Query grad (payload) | 97.42 ms | 61.57 s | **632×** | 2.9e-02 | 1.4e-03 |
| Geometry grad (scalar) | 51.27 ms | 4.28 s | **83.5×** | 7.1e-04 | 5.7e-04 |
| Geometry grad (payload) | 49.90 ms | 6.57 s | **132×** | 3.4e-03 | 8.9e-04 |
| Payload grad | 21.93 ms | 2.85 s | **130×** | 1.2e-06 | 9.1e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.81 ms |
| `PayloadField` (BVH build) | 1.00 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 52.66 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 50.19 ms |


#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.06 ms | 6.26 s | **691×** | 5.7e-04 | 3.0e-03 |
| Payload forward (D=8) | 32.72 ms | 8.94 s | **273×** | 1.2e-04 | 6.3e-03 |
| Query grad (scalar) | 21.30 ms | 7.51 s | **352×** | 1.9e-02 | 4.3e-04 |
| Query grad (payload) | 80.37 ms | 14.75 s | **184×** | 2.3e-02 | 3.7e-04 |
| Geometry grad (scalar) | 18.39 ms | 1.31 s | **71.3×** | 1.4e-03 | 3.4e-04 |
| Geometry grad (payload) | 18.41 ms | 1.88 s | **102×** | 6.8e-03 | 6.3e-04 |
| Payload grad | 9.81 ms | 1.05 s | **107×** | 4.7e-06 | 8.0e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.84 ms |
| `PayloadField` (BVH build) | 0.92 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 20.59 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 19.46 ms |


#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.85 ms | 1.55 s | **198×** | 5.3e-04 | 2.8e-03 |
| Payload forward (D=8) | 26.47 ms | 2.21 s | **83.5×** | 1.6e-04 | 4.2e-03 |
| Query grad (scalar) | 18.03 ms | 1.85 s | **103×** | 1.3e-02 | 3.1e-03 |
| Query grad (payload) | 63.36 ms | 3.62 s | **57.1×** | 1.7e-02 | 1.9e-04 |
| Geometry grad (scalar) | 23.70 ms | 859.20 ms | **36.3×** | 2.9e-03 | 3.8e-04 |
| Geometry grad (payload) | 19.96 ms | 1.47 s | **73.6×** | 1.4e-02 | 5.5e-04 |
| Payload grad | 8.22 ms | 928.00 ms | **113×** | 1.9e-05 | 7.6e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.71 ms |
| `PayloadField` (BVH build) | 0.82 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 26.57 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 25.65 ms |


#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.69 ms | 612.58 ms | **363×** | 2.0e-04 | 6.4e-02 |
| Payload forward (D=8) | 2.96 ms | 836.06 ms | **282×** | 4.5e-05 | 1.2e-02 |
| Query grad (scalar) | 2.20 ms | 704.60 ms | **321×** | 7.6e-02 | 1.6e-02 |
| Query grad (payload) | 4.63 ms | 1.31 s | **283×** | 6.4e-02 | 2.0e-03 |
| Geometry grad (scalar) | 12.19 ms | 845.24 ms | **69.3×** | 1.5e-02 | 1.1e-03 |
| Geometry grad (payload) | 12.20 ms | 1.47 s | **120×** | 6.3e-02 | 1.5e-03 |
| Payload grad | 2.32 ms | 931.66 ms | **401×** | 2.8e-08 | 6.8e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.71 ms |
| `PayloadField` (BVH build) | 0.79 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 17.20 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 13.96 ms |


#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.77 ms | 290.69 ms | **164×** | 1.4e-04 | 3.9e-03 |
| Payload forward (D=8) | 3.37 ms | 357.92 ms | **106×** | 6.9e-05 | 4.3e-03 |
| Query grad (scalar) | 2.50 ms | 321.94 ms | **129×** | 3.2e-02 | 2.0e-03 |
| Query grad (payload) | 6.09 ms | 513.58 ms | **84.4×** | 5.0e-02 | 2.4e-04 |
| Geometry grad (scalar) | 16.08 ms | 848.10 ms | **52.7×** | 2.9e-02 | 3.5e-04 |
| Geometry grad (payload) | 14.75 ms | 1.50 s | **101×** | 1.3e-01 | 4.9e-04 |
| Payload grad | 6.24 ms | 939.69 ms | **150×** | 1.4e-07 | 4.1e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.62 ms |
| `PayloadField` (BVH build) | 0.66 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 20.86 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 17.34 ms |


#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.33 ms | 135.84 s | **16,301×** | 5.0e-04 | 3.0e-03 |
| Payload forward (D=8) | 28.68 ms | 203.79 s | **7,104×** | 4.7e-05 | 9.9e-03 |
| Query grad (scalar) | 18.37 ms | 164.78 s | **8,971×** | 2.7e-02 | 1.2e-03 |
| Query grad (payload) | 70.82 ms | 341.99 s | **4,829×** | 2.7e-02 | 3.0e-03 |
| Geometry grad (scalar) | 213.69 ms | 19.68 s | **92.1×** | 3.2e-04 | 5.0e-04 |
| Geometry grad (payload) | 202.14 ms | 30.50 s | **151×** | 1.4e-03 | 9.0e-04 |
| Payload grad | 90.49 ms | 12.85 s | **142×** | 2.9e-07 | 9.8e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.72 ms |
| `PayloadField` (BVH build) | 2.79 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 214.90 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 204.22 ms |


#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.16 ms | 36.84 s | **5,148×** | 5.0e-04 | 3.1e-03 |
| Payload forward (D=8) | 24.70 ms | 53.37 s | **2,161×** | 6.2e-05 | 1.0e-02 |
| Query grad (scalar) | 16.36 ms | 44.66 s | **2,729×** | 2.7e-02 | 1.3e-03 |
| Query grad (payload) | 61.19 ms | 89.03 s | **1,455×** | 3.2e-02 | 2.2e-03 |
| Geometry grad (scalar) | 65.63 ms | 5.42 s | **82.5×** | 5.8e-04 | 5.0e-04 |
| Geometry grad (payload) | 63.27 ms | 8.30 s | **131×** | 2.7e-03 | 8.8e-04 |
| Payload grad | 29.02 ms | 3.66 s | **126×** | 6.8e-07 | 9.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.90 ms |
| `PayloadField` (BVH build) | 1.58 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 68.26 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 64.44 ms |


#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.27 ms | 8.69 s | **1,385×** | 4.9e-04 | 3.0e-03 |
| Payload forward (D=8) | 21.37 ms | 12.47 s | **583×** | 9.5e-05 | 7.5e-03 |
| Query grad (scalar) | 14.73 ms | 10.46 s | **710×** | 2.1e-02 | 8.5e-04 |
| Query grad (payload) | 53.17 ms | 20.66 s | **389×** | 2.5e-02 | 9.7e-04 |
| Geometry grad (scalar) | 25.07 ms | 1.97 s | **78.6×** | 1.2e-03 | 4.3e-04 |
| Geometry grad (payload) | 22.95 ms | 3.17 s | **138×** | 5.4e-03 | 8.6e-04 |
| Payload grad | 11.40 ms | 1.31 s | **115×** | 2.7e-06 | 8.4e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.74 ms |
| `PayloadField` (BVH build) | 0.88 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 26.83 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 24.16 ms |


#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 5.38 ms | 2.10 s | **390×** | 4.7e-04 | 2.9e-03 |
| Payload forward (D=8) | 16.87 ms | 3.04 s | **180×** | 1.4e-04 | 5.1e-03 |
| Query grad (scalar) | 11.89 ms | 2.54 s | **213×** | 1.4e-02 | 3.6e-04 |
| Query grad (payload) | 41.45 ms | 4.99 s | **120×** | 1.7e-02 | 2.5e-04 |
| Geometry grad (scalar) | 18.34 ms | 848.44 ms | **46.3×** | 2.4e-03 | 3.5e-04 |
| Geometry grad (payload) | 17.36 ms | 1.47 s | **84.8×** | 1.1e-02 | 6.2e-04 |
| Payload grad | 7.58 ms | 918.33 ms | **121×** | 1.1e-05 | 7.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.69 ms |
| `PayloadField` (BVH build) | 0.81 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 22.17 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 20.84 ms |


#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 32.27 ms | 3506.66 s | **108,663×** | 4.1e-04 | 3.6e-03 |
| Payload forward (D=8) | 101.71 ms | 6565.07 s | **64,548×** | 1.8e-05 | 1.1e-02 |
| Query grad (scalar) | 44.68 ms | 4225.03 s | **94,558×** | 2.8e-06 | 1.4e-03 |
| Query grad (payload) | 141.65 ms | 9935.93 s | **70,145×** | 6.9e-07 | 3.9e-03 |
| Geometry grad (scalar) | 5.19 s | 494.36 s | **95.2×** | 6.1e-09 | 6.5e-04 |
| Geometry grad (payload) | 4.91 s | 779.85 s | **159×** | 3.1e-08 | 1.1e-03 |
| Payload grad | 2.07 s | 321.42 s | **155×** | 2.7e-08 | 1.5e-03 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 33.11 ms |
| `PayloadField` (BVH build) | 60.84 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.29 s |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 4.96 s |


### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **4,157×** | **1,420×** | **88.4×** | **132×** | 8.6e-03 | 359.29 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | **736×** | **261×** | **76.2×** | **103×** | 5.6e-03 | 269.29 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | **205×** | **79.4×** | **39.4×** | **88.3×** | 4.2e-03 | 222.70 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | **65.0×** | **26.9×** | **32.9×** | **106×** | 2.9e-03 | 187.46 ms |
| `bun_zipper_res4.ply` | 948 | 453 | **40.4×** | **17.1×** | **19.7×** | **78.1×** | 2.3e-03 | 169.71 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | **9,140×** | **3,535×** | **89.4×** | **136×** | 9.6e-03 | 615.05 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | **2,430×** | **930×** | **83.5×** | **130×** | 9.1e-03 | 295.63 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | **691×** | **273×** | **71.3×** | **107×** | 6.3e-03 | 190.06 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | **198×** | **83.5×** | **36.3×** | **113×** | 4.2e-03 | 167.58 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | **363×** | **282×** | **69.3×** | **401×** | 6.4e-02 | 38.20 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | **164×** | **106×** | **52.7×** | **150×** | 4.3e-03 | 50.81 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | **16,301×** | **7,104×** | **92.1×** | **142×** | 9.9e-03 | 632.52 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | **5,148×** | **2,161×** | **82.5×** | **126×** | 1.0e-02 | 267.32 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | **1,385×** | **583×** | **78.6×** | **115×** | 7.5e-03 | 154.97 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | **390×** | **180×** | **46.3×** | **121×** | 5.1e-03 | 118.87 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | **108,663×** | **64,548×** | **95.2×** | **155×** | 1.1e-02 | 12.50 s |

## Point cloud · D = 4

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.37 ms | 8.46 s | **1,011×** | 3.1e-04 | 1.5e-03 |
| Payload forward (D=4) | 42.88 ms | 21.10 s | **492×** | 4.8e-05 | 9.5e-03 |
| Query grad (scalar) | 25.15 ms | 12.34 s | **491×** | 1.6e-05 | 4.2e-04 |
| Query grad (payload) | 108.06 ms | 39.99 s | **370×** | 1.9e-05 | 1.6e-03 |
| Geometry grad (scalar) | 18.88 ms | 1.44 s | **76.3×** | 3.2e-07 | 1.0e-04 |
| Geometry grad (payload) | 16.40 ms | 3.26 s | **199×** | 1.6e-06 | 2.1e-04 |
| Payload grad | 16.14 ms | 1.33 s | **82.7×** | 1.3e-07 | 2.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.95 ms |
| `PayloadField` (BVH build) | 1.12 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 20.52 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 18.81 ms |


#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.33 ms | 1.83 s | **219×** | 4.0e-04 | 1.2e-03 |
| Payload forward (D=4) | 46.70 ms | 4.45 s | **95.2×** | 1.0e-04 | 6.0e-03 |
| Query grad (scalar) | 23.51 ms | 2.61 s | **111×** | 1.1e-02 | 2.6e-04 |
| Query grad (payload) | 113.85 ms | 8.25 s | **72.4×** | 1.1e-02 | 3.9e-04 |
| Geometry grad (scalar) | 7.53 ms | 498.30 ms | **66.2×** | 3.8e-01 | 1.1e-04 |
| Geometry grad (payload) | 7.89 ms | 1.03 s | **130×** | 1.5e+00 | 2.2e-04 |
| Payload grad | 6.85 ms | 474.59 ms | **69.3×** | 9.7e-07 | 2.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.75 ms |
| `PayloadField` (BVH build) | 0.82 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 9.62 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.20 ms |


#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.34 ms | 509.07 ms | **80.3×** | 4.4e-04 | 1.3e-03 |
| Payload forward (D=4) | 37.59 ms | 1.12 s | **29.9×** | 1.5e-04 | 4.4e-03 |
| Query grad (scalar) | 18.05 ms | 704.37 ms | **39.0×** | 8.0e-03 | 1.4e-04 |
| Query grad (payload) | 87.43 ms | 2.03 s | **23.2×** | 8.5e-03 | 1.3e-04 |
| Geometry grad (scalar) | 4.37 ms | 310.80 ms | **71.1×** | 3.2e-01 | 9.7e-05 |
| Geometry grad (payload) | 8.34 ms | 638.67 ms | **76.6×** | 1.5e+00 | 2.2e-04 |
| Payload grad | 4.31 ms | 393.31 ms | **91.2×** | 3.9e-06 | 2.1e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.75 ms |
| `PayloadField` (BVH build) | 0.78 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.21 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.13 ms |


#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 4.68 ms | 219.85 ms | **46.9×** | 4.5e-04 | 1.3e-03 |
| Payload forward (D=4) | 28.24 ms | 370.47 ms | **13.1×** | 2.0e-04 | 2.6e-03 |
| Query grad (scalar) | 12.44 ms | 282.00 ms | **22.7×** | 4.8e-03 | 3.3e-05 |
| Query grad (payload) | 60.88 ms | 585.62 ms | 9.62× | 5.8e-03 | 2.9e-05 |
| Geometry grad (scalar) | 3.86 ms | 308.68 ms | **80.0×** | 3.4e-02 | 8.5e-06 |
| Geometry grad (payload) | 10.13 ms | 640.21 ms | **63.2×** | 1.6e+00 | 2.1e-04 |
| Payload grad | 4.99 ms | 417.01 ms | **83.6×** | 4.8e-07 | 6.0e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.71 ms |
| `PayloadField` (BVH build) | 0.73 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.04 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 11.74 ms |


#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 3.37 ms | 168.86 ms | **50.2×** | 3.7e-04 | 1.0e-03 |
| Payload forward (D=4) | 19.29 ms | 202.35 ms | **10.5×** | 2.0e-04 | 1.8e-03 |
| Query grad (scalar) | 6.99 ms | 163.79 ms | **23.4×** | 2.2e-03 | 1.5e-05 |
| Query grad (payload) | 32.36 ms | 258.04 ms | 7.97× | 4.3e-03 | 6.7e-06 |
| Geometry grad (scalar) | 3.89 ms | 327.02 ms | **84.0×** | 2.3e-02 | 6.2e-06 |
| Geometry grad (payload) | 14.04 ms | 654.20 ms | **46.6×** | 1.6e+00 | 1.3e-04 |
| Payload grad | 5.90 ms | 406.13 ms | **68.8×** | 2.4e-06 | 8.7e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.66 ms |
| `PayloadField` (BVH build) | 0.66 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.30 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 16.99 ms |


#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.47 ms | 20.90 s | **2,207×** | 3.8e-04 | 2.0e-03 |
| Payload forward (D=4) | 46.22 ms | 52.92 s | **1,145×** | 5.1e-05 | 1.1e-02 |
| Query grad (scalar) | 29.20 ms | 30.73 s | **1,052×** | 1.5e-02 | 5.9e-04 |
| Query grad (payload) | 118.70 ms | 100.78 s | **849×** | 1.5e-02 | 2.5e-03 |
| Geometry grad (scalar) | 41.51 ms | 3.24 s | **77.9×** | 1.8e-01 | 1.0e-04 |
| Geometry grad (payload) | 38.90 ms | 7.45 s | **192×** | 9.0e-01 | 2.4e-04 |
| Payload grad | 35.33 ms | 3.16 s | **89.5×** | 8.0e-08 | 2.4e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.60 ms |
| `PayloadField` (BVH build) | 2.13 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 42.78 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 39.91 ms |


#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.03 ms | 5.06 s | **720×** | 3.8e-04 | 2.0e-03 |
| Payload forward (D=4) | 38.16 ms | 12.52 s | **328×** | 7.0e-05 | 8.7e-03 |
| Query grad (scalar) | 21.49 ms | 7.47 s | **348×** | 1.1e-02 | 4.5e-04 |
| Query grad (payload) | 97.34 ms | 23.66 s | **243×** | 1.3e-02 | 1.2e-03 |
| Geometry grad (scalar) | 12.80 ms | 988.10 ms | **77.2×** | 1.8e-01 | 1.0e-04 |
| Geometry grad (payload) | 12.27 ms | 2.13 s | **174×** | 9.1e-01 | 2.3e-04 |
| Payload grad | 11.49 ms | 962.87 ms | **83.8×** | 2.6e-07 | 2.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.90 ms |
| `PayloadField` (BVH build) | 1.40 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 14.89 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 13.44 ms |


#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.17 ms | 1.27 s | **206×** | 4.1e-04 | 2.2e-03 |
| Payload forward (D=4) | 32.74 ms | 3.11 s | **94.9×** | 1.0e-04 | 6.7e-03 |
| Query grad (scalar) | 18.47 ms | 1.82 s | **98.7×** | 8.6e-03 | 3.2e-04 |
| Query grad (payload) | 82.98 ms | 5.78 s | **69.7×** | 8.9e-03 | 4.0e-04 |
| Geometry grad (scalar) | 6.38 ms | 398.42 ms | **62.5×** | 1.9e-01 | 1.0e-04 |
| Geometry grad (payload) | 7.25 ms | 738.08 ms | **102×** | 9.2e-01 | 2.3e-04 |
| Payload grad | 6.72 ms | 433.08 ms | **64.5×** | 1.1e-06 | 2.4e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.74 ms |
| `PayloadField` (BVH build) | 0.82 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 8.53 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.65 ms |


#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 4.53 ms | 386.95 ms | **85.4×** | 4.1e-04 | 2.1e-03 |
| Payload forward (D=4) | 24.66 ms | 804.31 ms | **32.6×** | 1.5e-04 | 5.2e-03 |
| Query grad (scalar) | 12.50 ms | 508.05 ms | **40.6×** | 6.5e-03 | 2.0e-04 |
| Query grad (payload) | 59.53 ms | 1.42 s | **23.9×** | 6.6e-03 | 1.7e-04 |
| Geometry grad (scalar) | 3.65 ms | 307.11 ms | **84.1×** | 1.1e-01 | 5.9e-05 |
| Geometry grad (payload) | 7.95 ms | 658.80 ms | **82.8×** | 9.4e-01 | 2.4e-04 |
| Payload grad | 4.01 ms | 395.35 ms | **98.5×** | 2.8e-06 | 1.5e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.74 ms |
| `PayloadField` (BVH build) | 0.78 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.93 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.09 ms |


#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.55 ms | 238.55 ms | **154×** | 1.3e-04 | 4.2e-02 |
| Payload forward (D=4) | 2.85 ms | 373.35 ms | **131×** | 3.9e-05 | 9.1e-03 |
| Query grad (scalar) | 2.06 ms | 286.69 ms | **139×** | 3.3e-02 | 7.3e-03 |
| Query grad (payload) | 5.09 ms | 599.36 ms | **118×** | 2.5e-02 | 1.4e-03 |
| Geometry grad (scalar) | 1.63 ms | 351.17 ms | **215×** | 2.0e-01 | 2.7e-06 |
| Geometry grad (payload) | 5.12 ms | 664.43 ms | **130×** | 4.9e+01 | 3.5e-04 |
| Payload grad | 1.65 ms | 409.48 ms | **249×** | 8.8e-09 | 2.1e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.69 ms |
| `PayloadField` (BVH build) | 0.77 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 3.89 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 7.35 ms |


#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.53 ms | 168.61 ms | **110×** | 1.4e-04 | 4.4e-03 |
| Payload forward (D=4) | 3.07 ms | 203.72 ms | **66.3×** | 7.0e-05 | 6.0e-03 |
| Query grad (scalar) | 2.14 ms | 165.01 ms | **77.2×** | 2.1e-02 | 2.5e-04 |
| Query grad (payload) | 6.25 ms | 280.96 ms | **45.0×** | 2.6e-02 | 1.2e-04 |
| Geometry grad (scalar) | 2.66 ms | 306.66 ms | **115×** | 7.8e-01 | 5.7e-06 |
| Geometry grad (payload) | 6.61 ms | 628.10 ms | **95.0×** | 4.7e+01 | 1.8e-04 |
| Payload grad | 3.61 ms | 400.24 ms | **111×** | 2.1e-07 | 1.1e-05 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.62 ms |
| `PayloadField` (BVH build) | 0.66 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 4.83 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 8.70 ms |


#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.61 ms | 26.24 s | **3,446×** | 3.1e-04 | 1.9e-03 |
| Payload forward (D=4) | 32.87 ms | 65.97 s | **2,007×** | 4.6e-05 | 1.1e-02 |
| Query grad (scalar) | 22.20 ms | 38.49 s | **1,734×** | 1.8e-02 | 6.7e-04 |
| Query grad (payload) | 86.28 ms | 125.63 s | **1,456×** | 1.6e-02 | 3.4e-03 |
| Geometry grad (scalar) | 50.60 ms | 4.15 s | **82.0×** | 1.7e-01 | 6.9e-05 |
| Geometry grad (payload) | 46.59 ms | 9.91 s | **213×** | 9.3e-01 | 2.1e-04 |
| Payload grad | 42.58 ms | 3.94 s | **92.6×** | 6.3e-08 | 2.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.60 ms |
| `PayloadField` (BVH build) | 2.25 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 52.26 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 46.18 ms |


#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 5.85 ms | 7.26 s | **1,240×** | 3.2e-04 | 1.9e-03 |
| Payload forward (D=4) | 26.04 ms | 17.99 s | **691×** | 5.7e-05 | 1.0e-02 |
| Query grad (scalar) | 17.93 ms | 10.56 s | **589×** | 1.3e-02 | 5.2e-04 |
| Query grad (payload) | 70.44 ms | 34.09 s | **484×** | 1.3e-02 | 2.0e-03 |
| Geometry grad (scalar) | 16.03 ms | 1.20 s | **74.8×** | 1.7e-01 | 7.0e-05 |
| Geometry grad (payload) | 15.00 ms | 2.70 s | **180×** | 9.3e-01 | 2.2e-04 |
| Payload grad | 13.89 ms | 1.12 s | **80.4×** | 1.5e-07 | 2.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.34 ms |
| `PayloadField` (BVH build) | 1.42 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 18.03 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 16.80 ms |


#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 5.08 ms | 1.75 s | **345×** | 3.1e-04 | 1.9e-03 |
| Payload forward (D=4) | 22.42 ms | 4.35 s | **194×** | 8.0e-05 | 7.1e-03 |
| Query grad (scalar) | 13.96 ms | 2.52 s | **181×** | 1.0e-02 | 3.7e-04 |
| Query grad (payload) | 58.12 ms | 8.08 s | **139×** | 9.6e-03 | 6.4e-04 |
| Geometry grad (scalar) | 6.65 ms | 620.02 ms | **93.3×** | 1.7e-01 | 7.2e-05 |
| Geometry grad (payload) | 7.74 ms | 1.16 s | **150×** | 9.3e-01 | 2.2e-04 |
| Payload grad | 5.87 ms | 581.59 ms | **99.0×** | 5.9e-07 | 2.0e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.74 ms |
| `PayloadField` (BVH build) | 0.84 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 9.02 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.41 ms |


#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 3.76 ms | 504.97 ms | **134×** | 3.5e-04 | 2.1e-03 |
| Payload forward (D=4) | 17.52 ms | 1.09 s | **62.3×** | 1.2e-04 | 5.1e-03 |
| Query grad (scalar) | 10.14 ms | 676.72 ms | **66.7×** | 7.4e-03 | 2.9e-04 |
| Query grad (payload) | 45.10 ms | 1.95 s | **43.2×** | 7.7e-03 | 1.9e-04 |
| Geometry grad (scalar) | 3.81 ms | 316.45 ms | **83.0×** | 1.5e-01 | 7.1e-05 |
| Geometry grad (payload) | 7.32 ms | 648.15 ms | **88.5×** | 9.4e-01 | 2.0e-04 |
| Payload grad | 4.32 ms | 398.51 ms | **92.3×** | 2.2e-06 | 1.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.72 ms |
| `PayloadField` (BVH build) | 0.76 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.09 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 9.24 ms |


#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 4  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 22.51 ms | 669.47 s | **29,742×** | 2.4e-04 | 2.2e-03 |
| Payload forward (D=4) | 74.41 ms | 2446.63 s | **32,880×** | 2.2e-05 | 1.8e-02 |
| Query grad (scalar) | 37.54 ms | 987.42 s | **26,304×** | 1.0e-06 | 5.7e-04 |
| Query grad (payload) | 134.86 ms | 3975.71 s | **29,481×** | 4.2e-07 | 4.4e-03 |
| Geometry grad (scalar) | 1.21 s | 107.30 s | **88.8×** | 3.0e-09 | 1.1e-04 |
| Geometry grad (payload) | 1.10 s | 244.61 s | **223×** | 1.3e-08 | 1.8e-04 |
| Payload grad | 1.02 s | 95.31 s | **93.5×** | 7.7e-09 | 3.7e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 29.64 ms |
| `PayloadField` (BVH build) | 42.64 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 1.21 s |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 1.10 s |


### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **1,011×** | **492×** | **76.3×** | **82.7×** | 9.5e-03 | 235.87 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | **219×** | **95.2×** | **66.2×** | **69.3×** | 6.0e-03 | 214.66 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | **80.3×** | **29.9×** | **71.1×** | **91.2×** | 4.4e-03 | 166.43 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | **46.9×** | **13.1×** | **80.0×** | **83.6×** | 2.6e-03 | 125.23 ms |
| `bun_zipper_res4.ply` | 948 | 453 | **50.2×** | **10.5×** | **84.0×** | **68.8×** | 1.8e-03 | 85.84 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | **2,207×** | **1,145×** | **77.9×** | **89.5×** | 1.1e-02 | 319.33 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | **720×** | **328×** | **77.2×** | **83.8×** | 8.7e-03 | 200.59 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | **206×** | **94.9×** | **62.5×** | **64.5×** | 6.7e-03 | 160.70 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | **85.4×** | **32.6×** | **84.1×** | **98.5×** | 5.2e-03 | 116.84 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | **154×** | **131×** | **215×** | **249×** | 4.2e-02 | 19.94 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | **110×** | **66.3×** | **115×** | **111×** | 6.0e-03 | 25.87 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | **3,446×** | **2,007×** | **82.0×** | **92.6×** | 1.1e-02 | 288.73 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | **1,240×** | **691×** | **74.8×** | **80.4×** | 1.0e-02 | 165.17 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | **345×** | **194×** | **93.3×** | **99.0×** | 7.1e-03 | 119.83 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | **134×** | **62.3×** | **83.0×** | **92.3×** | 5.1e-03 | 91.97 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | **29,742×** | **32,880×** | **88.8×** | **93.5×** | 1.8e-02 | 3.59 s |

## Point cloud · D = 8

#### `Armadillo.ply`

- **Triangles:** 345,944  ·  **Vertices:** 172,974
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.33 ms | 8.43 s | **1,012×** | 3.1e-04 | 1.5e-03 |
| Payload forward (D=8) | 60.29 ms | 32.46 s | **538×** | 4.8e-05 | 8.5e-03 |
| Query grad (scalar) | 24.75 ms | 12.30 s | **497×** | 1.6e-05 | 4.2e-04 |
| Query grad (payload) | 155.24 ms | 64.79 s | **417×** | 2.5e-05 | 1.5e-03 |
| Geometry grad (scalar) | 18.51 ms | 1.42 s | **76.9×** | 3.2e-07 | 1.0e-04 |
| Geometry grad (payload) | 21.06 ms | 5.47 s | **260×** | 2.1e-06 | 2.1e-04 |
| Payload grad | 22.01 ms | 1.93 s | **87.7×** | 1.2e-07 | 2.1e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.88 ms |
| `PayloadField` (BVH build) | 1.60 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 20.63 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 23.32 ms |


#### `bun_zipper.ply`

- **Triangles:** 69,451  ·  **Vertices:** 35,947
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 8.33 ms | 1.83 s | **219×** | 4.0e-04 | 1.2e-03 |
| Payload forward (D=8) | 62.96 ms | 6.76 s | **107×** | 1.0e-04 | 5.9e-03 |
| Query grad (scalar) | 24.51 ms | 2.64 s | **108×** | 1.1e-02 | 2.6e-04 |
| Query grad (payload) | 157.00 ms | 13.24 s | **84.3×** | 1.6e-02 | 4.1e-04 |
| Geometry grad (scalar) | 7.49 ms | 504.17 ms | **67.4×** | 3.8e-01 | 1.1e-04 |
| Geometry grad (payload) | 9.84 ms | 1.66 s | **169×** | 2.0e+00 | 2.2e-04 |
| Payload grad | 9.84 ms | 644.22 ms | **65.5×** | 8.9e-07 | 2.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.77 ms |
| `PayloadField` (BVH build) | 0.90 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 9.67 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 11.34 ms |


#### `bun_zipper_res2.ply`

- **Triangles:** 16,301  ·  **Vertices:** 8,171
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.34 ms | 512.94 ms | **80.9×** | 4.4e-04 | 1.3e-03 |
| Payload forward (D=8) | 46.96 ms | 1.66 s | **35.4×** | 1.5e-04 | 4.2e-03 |
| Query grad (scalar) | 17.56 ms | 709.52 ms | **40.4×** | 8.0e-03 | 1.4e-04 |
| Query grad (payload) | 109.19 ms | 3.26 s | **29.9×** | 1.2e-02 | 1.4e-04 |
| Geometry grad (scalar) | 4.04 ms | 333.39 ms | **82.6×** | 3.2e-01 | 9.7e-05 |
| Geometry grad (payload) | 9.21 ms | 967.47 ms | **105×** | 2.0e+00 | 2.1e-04 |
| Payload grad | 6.25 ms | 544.02 ms | **87.1×** | 3.6e-06 | 2.0e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.75 ms |
| `PayloadField` (BVH build) | 0.84 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.17 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 12.40 ms |


#### `bun_zipper_res3.ply`

- **Triangles:** 3,851  ·  **Vertices:** 1,889
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 4.66 ms | 237.59 ms | **51.0×** | 4.5e-04 | 1.3e-03 |
| Payload forward (D=8) | 31.70 ms | 505.19 ms | **15.9×** | 2.0e-04 | 2.5e-03 |
| Query grad (scalar) | 12.34 ms | 260.85 ms | **21.1×** | 4.8e-03 | 3.3e-05 |
| Query grad (payload) | 68.71 ms | 858.58 ms | **12.5×** | 8.5e-03 | 4.4e-05 |
| Geometry grad (scalar) | 3.81 ms | 315.86 ms | **83.0×** | 3.4e-02 | 8.4e-06 |
| Geometry grad (payload) | 11.70 ms | 960.51 ms | **82.1×** | 2.1e+00 | 2.0e-04 |
| Payload grad | 7.38 ms | 541.82 ms | **73.4×** | 5.5e-07 | 7.1e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.83 ms |
| `PayloadField` (BVH build) | 0.80 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.00 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 14.26 ms |


#### `bun_zipper_res4.ply`

- **Triangles:** 948  ·  **Vertices:** 453
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 3.35 ms | 152.61 ms | **45.5×** | 3.7e-04 | 1.0e-03 |
| Payload forward (D=8) | 20.16 ms | 225.76 ms | **11.2×** | 2.0e-04 | 1.8e-03 |
| Query grad (scalar) | 6.96 ms | 183.40 ms | **26.4×** | 2.2e-03 | 1.5e-05 |
| Query grad (payload) | 34.09 ms | 306.19 ms | 8.98× | 4.3e-03 | 1.2e-05 |
| Geometry grad (scalar) | 3.82 ms | 311.11 ms | **81.4×** | 2.3e-02 | 6.2e-06 |
| Geometry grad (payload) | 16.80 ms | 948.85 ms | **56.5×** | 2.2e+00 | 2.4e-04 |
| Payload grad | 8.60 ms | 547.43 ms | **63.7×** | 2.2e-06 | 8.6e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.71 ms |
| `PayloadField` (BVH build) | 0.69 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.20 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 21.19 ms |


#### `dragon_vrip.ply`

- **Triangles:** 871,414  ·  **Vertices:** 437,645
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 9.86 ms | 20.92 s | **2,122×** | 3.8e-04 | 2.0e-03 |
| Payload forward (D=8) | 64.66 ms | 81.73 s | **1,264×** | 5.1e-05 | 1.0e-02 |
| Query grad (scalar) | 29.65 ms | 30.73 s | **1,036×** | 1.5e-02 | 5.9e-04 |
| Query grad (payload) | 175.67 ms | 163.49 s | **931×** | 2.2e-02 | 2.6e-03 |
| Geometry grad (scalar) | 41.84 ms | 3.36 s | **80.2×** | 1.8e-01 | 1.0e-04 |
| Geometry grad (payload) | 50.19 ms | 13.37 s | **266×** | 1.2e+00 | 2.1e-04 |
| Payload grad | 48.46 ms | 4.45 s | **91.8×** | 7.3e-08 | 2.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.54 ms |
| `PayloadField` (BVH build) | 2.20 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 43.27 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 50.31 ms |


#### `dragon_vrip_res2.ply`

- **Triangles:** 202,520  ·  **Vertices:** 100,250
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.57 ms | 5.07 s | **670×** | 3.8e-04 | 2.0e-03 |
| Payload forward (D=8) | 51.73 ms | 19.24 s | **372×** | 7.1e-05 | 8.7e-03 |
| Query grad (scalar) | 21.80 ms | 7.36 s | **338×** | 1.1e-02 | 4.5e-04 |
| Query grad (payload) | 139.01 ms | 38.22 s | **275×** | 1.7e-02 | 1.2e-03 |
| Geometry grad (scalar) | 12.84 ms | 987.50 ms | **76.9×** | 1.8e-01 | 1.0e-04 |
| Geometry grad (payload) | 14.39 ms | 3.58 s | **249×** | 1.2e+00 | 2.2e-04 |
| Payload grad | 15.16 ms | 1.35 s | **89.1×** | 2.4e-07 | 2.1e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.11 ms |
| `PayloadField` (BVH build) | 1.54 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 14.95 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 16.78 ms |


#### `dragon_vrip_res3.ply`

- **Triangles:** 47,794  ·  **Vertices:** 22,998
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 6.19 ms | 1.27 s | **206×** | 4.1e-04 | 2.2e-03 |
| Payload forward (D=8) | 42.38 ms | 4.74 s | **112×** | 1.0e-04 | 6.6e-03 |
| Query grad (scalar) | 18.58 ms | 1.81 s | **97.7×** | 8.6e-03 | 3.2e-04 |
| Query grad (payload) | 112.67 ms | 9.25 s | **82.1×** | 1.2e-02 | 4.3e-04 |
| Geometry grad (scalar) | 6.28 ms | 388.40 ms | **61.8×** | 1.9e-01 | 1.0e-04 |
| Geometry grad (payload) | 8.30 ms | 1.12 s | **135×** | 1.2e+00 | 2.2e-04 |
| Payload grad | 9.63 ms | 580.77 ms | **60.3×** | 9.9e-07 | 2.1e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.76 ms |
| `PayloadField` (BVH build) | 0.91 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 8.60 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.75 ms |


#### `dragon_vrip_res4.ply`

- **Triangles:** 11,102  ·  **Vertices:** 5,205
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 4.54 ms | 402.11 ms | **88.7×** | 4.1e-04 | 2.1e-03 |
| Payload forward (D=8) | 29.87 ms | 1.18 s | **39.5×** | 1.5e-04 | 5.0e-03 |
| Query grad (scalar) | 12.50 ms | 515.64 ms | **41.2×** | 6.5e-03 | 2.0e-04 |
| Query grad (payload) | 74.93 ms | 2.26 s | **30.1×** | 9.3e-03 | 1.3e-04 |
| Geometry grad (scalar) | 3.56 ms | 313.23 ms | **88.0×** | 1.1e-01 | 5.9e-05 |
| Geometry grad (payload) | 9.56 ms | 939.44 ms | **98.3×** | 1.2e+00 | 2.0e-04 |
| Payload grad | 5.99 ms | 532.14 ms | **88.9×** | 2.6e-06 | 1.3e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.77 ms |
| `PayloadField` (BVH build) | 0.92 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.77 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 11.67 ms |


#### `drill_shaft_vrip.ply`

- **Triangles:** 3,855  ·  **Vertices:** 1,961
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.54 ms | 225.42 ms | **147×** | 1.3e-04 | 4.2e-02 |
| Payload forward (D=8) | 3.45 ms | 499.77 ms | **145×** | 3.6e-05 | 9.8e-03 |
| Query grad (scalar) | 2.07 ms | 272.48 ms | **132×** | 3.3e-02 | 7.3e-03 |
| Query grad (payload) | 6.10 ms | 852.89 ms | **140×** | 3.1e-02 | 1.0e-03 |
| Geometry grad (scalar) | 1.57 ms | 310.44 ms | **197×** | 2.0e-01 | 2.7e-06 |
| Geometry grad (payload) | 6.09 ms | 941.78 ms | **155×** | 6.6e+01 | 2.9e-04 |
| Payload grad | 2.23 ms | 533.02 ms | **239×** | 1.0e-08 | 2.5e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.70 ms |
| `PayloadField` (BVH build) | 0.76 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 3.81 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 8.36 ms |


#### `drill_shaft_zip.ply`

- **Triangles:** 1,288  ·  **Vertices:** 881
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 1.53 ms | 165.47 ms | **108×** | 1.4e-04 | 4.4e-03 |
| Payload forward (D=8) | 3.59 ms | 264.86 ms | **73.7×** | 7.4e-05 | 6.3e-03 |
| Query grad (scalar) | 2.11 ms | 177.97 ms | **84.3×** | 2.1e-02 | 2.5e-04 |
| Query grad (payload) | 7.16 ms | 371.45 ms | **51.9×** | 4.2e-02 | 1.3e-04 |
| Geometry grad (scalar) | 2.56 ms | 310.54 ms | **121×** | 7.8e-01 | 5.7e-06 |
| Geometry grad (payload) | 7.78 ms | 965.15 ms | **124×** | 6.7e+01 | 1.8e-04 |
| Payload grad | 5.41 ms | 541.20 ms | **100×** | 2.1e-07 | 8.9e-06 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.68 ms |
| `PayloadField` (BVH build) | 0.67 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 5.01 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.45 ms |


#### `happy_vrip.ply`

- **Triangles:** 1,087,716  ·  **Vertices:** 543,652
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 7.58 ms | 26.22 s | **3,458×** | 3.1e-04 | 1.9e-03 |
| Payload forward (D=8) | 43.78 ms | 101.91 s | **2,328×** | 4.6e-05 | 1.1e-02 |
| Query grad (scalar) | 21.78 ms | 38.44 s | **1,765×** | 1.8e-02 | 6.7e-04 |
| Query grad (payload) | 123.27 ms | 203.94 s | **1,654×** | 2.2e-02 | 3.2e-03 |
| Geometry grad (scalar) | 50.72 ms | 4.17 s | **82.3×** | 1.7e-01 | 6.9e-05 |
| Geometry grad (payload) | 60.10 ms | 16.77 s | **279×** | 1.2e+00 | 1.9e-04 |
| Payload grad | 58.71 ms | 5.51 s | **93.9×** | 5.9e-08 | 2.2e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 1.59 ms |
| `PayloadField` (BVH build) | 2.62 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 52.84 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 60.50 ms |


#### `happy_vrip_res2.ply`

- **Triangles:** 293,232  ·  **Vertices:** 144,647
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 5.98 ms | 7.27 s | **1,215×** | 3.2e-04 | 1.9e-03 |
| Payload forward (D=8) | 34.75 ms | 27.69 s | **797×** | 5.8e-05 | 1.0e-02 |
| Query grad (scalar) | 17.17 ms | 10.55 s | **614×** | 1.3e-02 | 5.2e-04 |
| Query grad (payload) | 99.54 ms | 55.20 s | **555×** | 1.9e-02 | 1.8e-03 |
| Geometry grad (scalar) | 16.32 ms | 1.20 s | **73.8×** | 1.7e-01 | 7.0e-05 |
| Geometry grad (payload) | 18.99 ms | 4.62 s | **243×** | 1.2e+00 | 1.9e-04 |
| Payload grad | 19.14 ms | 1.64 s | **85.5×** | 1.4e-07 | 2.0e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.86 ms |
| `PayloadField` (BVH build) | 1.54 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 18.06 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 20.99 ms |


#### `happy_vrip_res3.ply`

- **Triangles:** 67,240  ·  **Vertices:** 32,328
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 4.86 ms | 1.75 s | **360×** | 3.1e-04 | 1.9e-03 |
| Payload forward (D=8) | 28.35 ms | 6.58 s | **232×** | 8.3e-05 | 7.8e-03 |
| Query grad (scalar) | 13.92 ms | 2.55 s | **183×** | 1.0e-02 | 3.7e-04 |
| Query grad (payload) | 79.73 ms | 12.90 s | **162×** | 1.4e-02 | 7.5e-04 |
| Geometry grad (scalar) | 6.88 ms | 518.37 ms | **75.3×** | 1.7e-01 | 7.2e-05 |
| Geometry grad (payload) | 8.62 ms | 1.67 s | **194×** | 1.2e+00 | 2.0e-04 |
| Payload grad | 8.49 ms | 642.80 ms | **75.7×** | 5.4e-07 | 1.9e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.89 ms |
| `PayloadField` (BVH build) | 0.92 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 8.76 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.86 ms |


#### `happy_vrip_res4.ply`

- **Triangles:** 15,536  ·  **Vertices:** 7,108
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 3.74 ms | 497.14 ms | **133×** | 3.5e-04 | 2.1e-03 |
| Payload forward (D=8) | 21.32 ms | 1.61 s | **75.6×** | 1.2e-04 | 5.1e-03 |
| Query grad (scalar) | 10.10 ms | 668.85 ms | **66.2×** | 7.4e-03 | 2.9e-04 |
| Query grad (payload) | 58.35 ms | 3.13 s | **53.7×** | 1.1e-02 | 2.6e-04 |
| Geometry grad (scalar) | 3.98 ms | 311.60 ms | **78.3×** | 1.5e-01 | 7.1e-05 |
| Geometry grad (payload) | 8.88 ms | 956.32 ms | **108×** | 1.2e+00 | 1.9e-04 |
| Payload grad | 6.25 ms | 532.24 ms | **85.2×** | 2.1e-06 | 1.8e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 0.72 ms |
| `PayloadField` (BVH build) | 0.93 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 6.21 ms |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 10.77 ms |


#### `lucy.ply`

- **Triangles:** 28,055,742  ·  **Vertices:** 14,027,872
- **Fast grid:** 128³ = 2,097,152 queries  ·  **Payload:** D = 8  ·  **β** = -1.0
- **Brute grid:** 16³ = 4,096 queries (timings extrapolated ×512)

| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |
|:--|--:|--:|--:|--:|--:|
| Winding number forward | 23.53 ms | 669.24 s | **28,445×** | 2.4e-04 | 2.2e-03 |
| Payload forward (D=8) | 98.22 ms | 4109.98 s | **41,844×** | 2.1e-05 | 1.3e-02 |
| Query grad (scalar) | 39.59 ms | 987.52 s | **24,941×** | 1.0e-06 | 5.7e-04 |
| Query grad (payload) | 178.05 ms | 6726.86 s | **37,780×** | 6.1e-07 | 3.8e-03 |
| Geometry grad (scalar) | 1.21 s | 107.50 s | **89.1×** | 3.0e-09 | 1.1e-04 |
| Geometry grad (payload) | 1.43 s | 415.26 s | **290×** | 1.8e-08 | 2.0e-04 |
| Payload grad | 1.40 s | 139.79 s | **99.9×** | 5.4e-09 | 3.0e-04 |

| One-time setup | Time |
|:--|--:|
| `WindingField` (BVH build) | 30.49 ms |
| `PayloadField` (BVH build) | 58.75 ms |
| `WindingFieldAdjoint` (query-BVH build + first call) | 1.21 s |
| `PayloadFieldAdjoint` (query-BVH build + first call) | 1.44 s |


### Summary

| Mesh | Triangles | Vertices | WN speedup | Payload speedup | Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `Armadillo.ply` | 345,944 | 172,974 | **1,012×** | **538×** | **76.9×** | **87.7×** | 8.5e-03 | 310.19 ms |
| `bun_zipper.ply` | 69,451 | 35,947 | **219×** | **107×** | **67.4×** | **65.5×** | 5.9e-03 | 279.97 ms |
| `bun_zipper_res2.ply` | 16,301 | 8,171 | **80.9×** | **35.4×** | **82.6×** | **87.1×** | 4.2e-03 | 199.55 ms |
| `bun_zipper_res3.ply` | 3,851 | 1,889 | **51.0×** | **15.9×** | **83.0×** | **73.4×** | 2.5e-03 | 140.29 ms |
| `bun_zipper_res4.ply` | 948 | 453 | **45.5×** | **11.2×** | **81.4×** | **63.7×** | 1.8e-03 | 93.78 ms |
| `dragon_vrip.ply` | 871,414 | 437,645 | **2,122×** | **1,264×** | **80.2×** | **91.8×** | 1.0e-02 | 420.34 ms |
| `dragon_vrip_res2.ply` | 202,520 | 100,250 | **670×** | **372×** | **76.9×** | **89.1×** | 8.7e-03 | 262.50 ms |
| `dragon_vrip_res3.ply` | 47,794 | 22,998 | **206×** | **112×** | **61.8×** | **60.3×** | 6.6e-03 | 204.03 ms |
| `dragon_vrip_res4.ply` | 11,102 | 5,205 | **88.7×** | **39.5×** | **88.0×** | **88.9×** | 5.0e-03 | 140.95 ms |
| `drill_shaft_vrip.ply` | 3,855 | 1,961 | **147×** | **145×** | **197×** | **239×** | 4.2e-02 | 23.06 ms |
| `drill_shaft_zip.ply` | 1,288 | 881 | **108×** | **73.7×** | **121×** | **100×** | 6.3e-03 | 30.13 ms |
| `happy_vrip.ply` | 1,087,716 | 543,652 | **3,458×** | **2,328×** | **82.3×** | **93.9×** | 1.1e-02 | 365.93 ms |
| `happy_vrip_res2.ply` | 293,232 | 144,647 | **1,215×** | **797×** | **73.8×** | **85.5×** | 1.0e-02 | 211.90 ms |
| `happy_vrip_res3.ply` | 67,240 | 32,328 | **360×** | **232×** | **75.3×** | **75.7×** | 7.8e-03 | 150.86 ms |
| `happy_vrip_res4.ply` | 15,536 | 7,108 | **133×** | **75.6×** | **78.3×** | **85.2×** | 5.1e-03 | 112.62 ms |
| `lucy.ply` | 28,055,742 | 14,027,872 | **28,445×** | **41,844×** | **89.1×** | **99.9×** | 1.3e-02 | 4.38 s |


---

**Notes**

- *Brute* timings are measured on the small grid and extrapolated linearly in query count; brute force is exactly `O(N·M)`, so the extrapolation is exact up to constant overhead.
- *Fast* timings are the median end-to-end GPU time of one call, excluding the one-time setup listed under *One-time setup*.
- *RMS err* = `||fast − brute||₂ / √M`. *Rel. RMS* = `RMS err / RMS(brute)`, i.e. fraction of the reference magnitude.
- `β` is the Barnes–Hut opening criterion: lower β → more approximation (faster, less accurate), higher β → closer to brute force. `β = -1` selects the per-geometry default.

