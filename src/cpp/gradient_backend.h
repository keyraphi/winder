#pragma once

#include "aabb.h"
#include "bvh8.h"
#include "kernels/traversal.cuh"
#include "scene_normalization.h"
#include "taylor_coefficients.h"
#include "utils.h"
#include <cstddef>
#include <cstdint>
#include <driver_types.h>
#include <string>

class WindingFieldAdjointImpl {
public:
  WindingFieldAdjointImpl(size_t query_count, int device_id, uint64_t stream);
  ~WindingFieldAdjointImpl();

  void init(const float *queries, const float *grad_output);

  auto point_normal_gradients(
      const float *points, const float *scaled_normals, size_t geometry_count,
      float *output_grdients, float *epsilon_gradient, float beta = -1,
      float epsilon = 0.F, uint64_t stream = 0, bool compute_geometry = true,
      AdjointMethod method = AdjointMethod::Auto, bool exact_transpose = false,
      const TwoStageGeometryView *geometry_view = nullptr,
      const float *per_prim_eps = nullptr, float eps_area_scale = 0.F,
      DipoleKernel dipole_kernel = DipoleKernel::Gaussian) -> void;
  auto mesh_gradients(const float *vertices, const uint32_t *triangle_indices,
                      size_t vertex_count, size_t geometry_count,
                      float *output_grdients, float *epsilon_gradient,
                      float beta = -1, float epsilon = 0.F,
                      uint64_t stream = 0, bool compute_geometry = true,
                      const float *per_prim_eps = nullptr,
                      float eps_area_scale = 0.F) -> void;
  auto triangle_gradients(const float *triangles, size_t geometry_count,
                          float *output_grdients, float *epsilon_gradient,
                          float beta = -1, float epsilon = 0.F,
                          uint64_t stream = 0, bool compute_geometry = true,
                          const float *per_prim_eps = nullptr,
                          float eps_area_scale = 0.F) -> void;
  [[nodiscard]] auto dump() const -> std::string;

private:
  const int m_device;
  const size_t m_query_count;

  cudaStream_t m_build_stream;

  SceneNormalization m_norm = SceneNormalization::identity();

  uint32_t *m_to_internal;
  float *m_sorted_queries;
  float *m_sorted_grad_outputs;

  AABB *m_binary_aabbs;
  uint32_t *m_bvh8_node_count;
  BVH8Node *m_bvh8_nodes;
  BackwardTaylorCoefficients *m_taylor_coefficients;
  LeafPointers *m_bvh8_leaf_pointers;

  cudaEvent_t m_tree_construction_finished_event;
};
