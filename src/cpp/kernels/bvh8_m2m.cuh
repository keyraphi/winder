#pragma once
#include "aabb.h"
#include "bvh8.h"
#include "geometry.h"
#include "soa.h"
#include "taylor_coefficients.h"
#include "utils.h"
#include <cstdint>
#include <cuda_runtime_api.h>
#include <driver_types.h>

void compute_internal_tailor_coefficients_m2m(
    BVH8Node *nodes, const uint32_t *internal_parent_map,
    const AABB *leaf_aabbs, const TaylorCoefficientsF16 *leaf_coefficients,
    const uint32_t *leaf_parents, const LeafPointers *leaf_pointers,
    TaylorCoefficientsF16 *node_tailor_coefficients,
    TaylorCoefficients *m2m_f32_coefficients, const uint32_t *nodes_child_count,
    uint32_t leaf_count, uint32_t *atomic_counters,
    const cudaStream_t &stream = 0);

void compute_internal_tailor_coefficients_m2m_backward(
    BVH8Node *nodes, const uint32_t *internal_parent_map,
    const AABB *leaf_aabbs, const BackwardTaylorCoefficients *leaf_coefficients,
    const uint32_t *leaf_parents, const LeafPointers *leaf_pointers,
    BackwardTaylorCoefficients *node_tailor_coefficients,
    const uint32_t *nodes_child_count, uint32_t leaf_count,
    uint32_t *atomic_counters, const cudaStream_t &stream = 0);

// Build optional per-leaf and per-node max regularization opening band side
// arrays (keeping BVH8Node strictly 32 bytes). Populates `sorted_eps` when
// `per_prim_eps != nullptr`, otherwise computes area-derived bands from
// `sorted_geometry` using `area_scale`.
template <IsGeometry Geometry>
void build_bvh8_max_reg_band(
    const BVH8Node *nodes, const uint32_t *internal_parent_map,
    const uint32_t *leaf_parents, const LeafPointers *leaf_pointers,
    const uint32_t *nodes_child_count, SoAView<Geometry> sorted_geometry,
    const uint32_t *to_internal, uint32_t geometry_count, uint32_t leaf_count,
    uint32_t max_bvh8_nodes, float norm_scale, const float *per_prim_eps,
    float area_scale, float *sorted_eps, float *leaf_max_band,
    float *node_max_band, uint32_t *atomic_counters, cudaStream_t stream = 0,
    DipoleKernel dipole_kernel = DipoleKernel::Gaussian);

template <uint32_t D>
void compute_internal_tailor_coefficients_m2m_payload(
    BVH8Node *nodes, const uint32_t *internal_parent_map,
    const AABB *leaf_aabbs,
    const PayloadTaylorCoefficientsF16<D> *leaf_coefficients,
    const uint32_t *leaf_parents, const LeafPointers *leaf_pointers,
    PayloadTaylorCoefficientsF16<D> *node_tailor_coefficients,
    PayloadTaylorCoefficients<D> *m2m_f32_coefficients,
    const uint32_t *nodes_child_count, uint32_t leaf_count,
    uint32_t *atomic_counters, cudaStream_t stream = 0);

template <uint32_t D>
void compute_internal_tailor_coefficients_m2m_backward_payload(
    BVH8Node *nodes, const uint32_t *internal_parent_map,
    const AABB *leaf_aabbs,
    const BackwardPayloadTaylorCoefficients<D> *leaf_coefficients,
    const uint32_t *leaf_parents, const LeafPointers *leaf_pointers,
    BackwardPayloadTaylorCoefficients<D> *node_tailor_coefficients,
    const uint32_t *nodes_child_count, uint32_t leaf_count,
    uint32_t *atomic_counters, const cudaStream_t &stream = 0);

// RAII stream-ordered side-array builder for per-primitive / area-derived
// epsilon. Performs zero allocations and launches zero kernels on the scalar
// epsilon path (`per_prim_eps == nullptr && area_scale <= 0.F`).
template <IsGeometry Geometry> struct ScopedPerPrimEps {
  PerPrimEpsConfig config{};
  float *sorted_eps = nullptr;
  float *leaf_max_band = nullptr;
  float *node_max_band = nullptr;
  uint32_t *atomic_counters = nullptr;
  cudaStream_t stream = nullptr;

  ScopedPerPrimEps(const BVH8Node *nodes, const uint32_t *internal_parent_map,
                   const uint32_t *leaf_parents,
                   const LeafPointers *leaf_pointers,
                   const uint32_t *nodes_child_count,
                   SoAView<Geometry> sorted_geometry,
                   const uint32_t *to_internal, uint32_t geometry_count,
                   uint32_t leaf_count, uint32_t max_bvh8_nodes,
                   float norm_scale, const float *per_prim_eps,
                   float area_scale, cudaStream_t compute_stream,
                   DipoleKernel dipole_kernel = DipoleKernel::Gaussian)
      : stream(compute_stream) {
    const float clamped_scale = area_scale > 0.F ? area_scale : 0.F;
    if (geometry_count == 0 ||
        (per_prim_eps == nullptr && clamped_scale <= 0.F)) {
      return;
    }
    config.area_scale = (per_prim_eps == nullptr) ? clamped_scale : 0.F;
    const bool need_tree_bands = leaf_count > 1 && max_bvh8_nodes > 0;
    if (per_prim_eps != nullptr) {
      CUDA_CHECK(cudaMallocAsync(&sorted_eps,
                                 static_cast<size_t>(geometry_count) *
                                     sizeof(float),
                                 stream));
    }
    if (per_prim_eps != nullptr || need_tree_bands) {
      CUDA_CHECK(cudaMallocAsync(
          &leaf_max_band, static_cast<size_t>(leaf_count) * sizeof(float),
          stream));
      if (need_tree_bands) {
        CUDA_CHECK(cudaMallocAsync(
            &node_max_band, static_cast<size_t>(max_bvh8_nodes) * sizeof(float),
            stream));
        CUDA_CHECK(cudaMallocAsync(
            &atomic_counters,
            static_cast<size_t>(max_bvh8_nodes) * sizeof(uint32_t), stream));
      }
      build_bvh8_max_reg_band<Geometry>(
          nodes, internal_parent_map, leaf_parents, leaf_pointers,
          nodes_child_count, sorted_geometry, to_internal, geometry_count,
          leaf_count, max_bvh8_nodes, norm_scale, per_prim_eps,
          config.area_scale, sorted_eps, leaf_max_band, node_max_band,
          atomic_counters, stream, dipole_kernel);
      if (atomic_counters != nullptr) {
        CUDA_CHECK(cudaFreeAsync(atomic_counters, stream));
        atomic_counters = nullptr;
      }
      config.prim_eps = sorted_eps;
      config.leaf_max_band = leaf_max_band;
      config.node_max_band = node_max_band;
    }
  }

  ~ScopedPerPrimEps() {
    if (sorted_eps != nullptr) {
      cudaFreeAsync(sorted_eps, stream);
    }
    if (leaf_max_band != nullptr) {
      cudaFreeAsync(leaf_max_band, stream);
    }
    if (node_max_band != nullptr) {
      cudaFreeAsync(node_max_band, stream);
    }
    if (atomic_counters != nullptr) {
      cudaFreeAsync(atomic_counters, stream);
    }
  }

  ScopedPerPrimEps(const ScopedPerPrimEps &) = delete;
  auto operator=(const ScopedPerPrimEps &) -> ScopedPerPrimEps & = delete;
};
