#pragma once
#include "aabb.h"
#include "bvh8.h"
#include "geometry.h"
#include "kernels/traversal.cuh"
#include "scene_normalization.h"
#include "taylor_coefficients.h"
#include "utils.h"
#include "vec3.h"
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <memory>
#include <string>
#include <thrust/detail/raw_pointer_cast.h>
#include <thrust/execution_policy.h>
#include <vector_types.h>

// one warp per leaf
#define LEAF_SIZE 32
#define L2_ALIGN 128

template <IsGeometry Geometry> class WindingFieldImpl {

public:
  ~WindingFieldImpl();

  static auto CreateFromTriangles(const float *triangles, size_t triangle_count,
                                  int device_id, uint64_t stream)
      -> std::unique_ptr<WindingFieldImpl<Triangle>>;

  static auto CreateFromMesh(const float *vertices, size_t vertex_count,
                             const uint32_t *triangle_indices,
                             size_t triangle_count, int device_id,
                             uint64_t stream)
      -> std::unique_ptr<WindingFieldImpl<Triangle>>;

  static auto CreateFromPoints(const float *points, const float *scaled_normals,
                               size_t point_count, int device_id,
                               uint64_t stream)
      -> std::unique_ptr<WindingFieldImpl<PointNormal>>;

  auto evaluate(const float *queries, size_t query_count,
                float *winding_numbers, float beta = -1.F,
                float epsilon = 0.F, size_t stream = 0,
                const float *per_prim_eps = nullptr,
                float eps_area_scale = 0.F,
                DipoleKernel dipole_kernel = DipoleKernel::Gaussian) const
      -> void;

  auto query_gradients(const float *grad_output, const float *queries,
                       size_t query_count, float *out_query_gradients,
                       float beta = -1, float epsilon = 0.F,
                       size_t stream = 0, const float *per_prim_eps = nullptr,
                       float eps_area_scale = 0.F,
                       DipoleKernel dipole_kernel = DipoleKernel::Gaussian)
      const -> void;

  // Two-stage geometry gradient (point-normal only): reuses this field's
  // geometry BVH without building a query BVH.
  auto geometry_gradients(const float *grad_output, const float *queries,
                          size_t query_count, float *out_gradients,
                          float *epsilon_gradient, float beta = -1.F,
                          float epsilon = 0.F, size_t stream = 0,
                          bool exact_transpose = false,
                          const float *per_prim_eps = nullptr,
                          float eps_area_scale = 0.F,
                          DipoleKernel dipole_kernel = DipoleKernel::Gaussian)
      const -> void
    requires std::is_same_v<Geometry, PointNormal>;

  [[nodiscard]] auto point_count() const -> size_t { return m_count; }
  [[nodiscard]] auto device_id() const -> int { return m_device; }

  [[nodiscard]] auto dump() const -> std::string;

  // Raw view of the forward tree for the two-stage adjoint (point-normal).
  [[nodiscard]] auto twostage_view() const -> TwoStageGeometryView {
    const uint32_t leaf_count = (m_count + LEAF_SIZE - 1) / LEAF_SIZE;
    return TwoStageGeometryView{m_bvh8_nodes,
                                m_bvh8_leaf_pointers,
                                m_binary_aabbs + leaf_count - 1,
                                m_node_parents,
                                m_leaf_parents,
                                m_nodes_child_count,
                                m_sorted_geometry,
                                m_to_internal,
                                m_node_count_host,
                                m_max_bvh8_nodes,
                                m_count,
                                m_norm,
                                m_tree_construction_finished_event};
  }

  // Used in factories
  void initialize_triangle_data(const float *triangles);
  void initialize_point_data(const float *points, const float *normals);

private:
  int m_device;
  cudaStream_t m_build_stream;
  cudaEvent_t m_start_tree_construction_event;
  cudaEvent_t m_tree_construction_finished_event;
  thrust::cuda_cub::execute_on_stream m_build_stream_policy;

  // Private constructor used in factories. Allocates vectors but doesn't fill
  // them yet
  WindingFieldImpl(size_t size, int device_id, uint64_t stream);

  SceneParams m_scene_params;
  SceneNormalization m_norm = SceneNormalization::identity();

  const size_t m_count;

  // kept for two-stage adjoint and per-primitive epsilon subtree max-band build
  uint32_t *m_node_parents = nullptr;
  uint32_t *m_leaf_parents = nullptr;
  uint32_t *m_nodes_child_count = nullptr;
  uint32_t m_node_count_host = 0;
  uint32_t m_max_bvh8_nodes = 0;

  // --- Geometric Data & Permutation Maps ---
  uint32_t *m_to_internal;  // [N] Map: Original index -> Morton sorted index
  float *m_sorted_geometry; // [N] Interleaved P and N (or Triangles)

  AABB *m_binary_aabbs; // [2L-1] AABBs for all binary nodes/leaves
  uint32_t
      *m_bvh8_node_count; // [1] number of bvh8 nodes created during conversion

  // --- BVH8 Tree Structure (Final Output) ---
  BVH8Node *m_bvh8_nodes; // [~0.2L] The 8-way wide-tree nodes (Quantized AABBs
                          // + Topology)
  TaylorCoefficientsF16
      *m_taylor_coefficients; // Tailor expansion terms for nodes
  TaylorCoefficientsF16 *m_leaf_coefficients; // [L] Taylor expansion terms for
                                              // leaf clusters (half)

  // --- BVH8 Construction & M2M Support ---
  LeafPointers *m_bvh8_leaf_pointers; // [0.2L] Map: BVH8Node slot -> Leaf index
                                      // (for traversal)
};
