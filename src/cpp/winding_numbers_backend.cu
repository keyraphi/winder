#include <algorithm>
#include <cmath>
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cub/block/block_scan.cuh>
#include <cub/util_type.cuh>
#include <cuda.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <device_atomic_functions.h>
#include <driver_types.h>
#include <format>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <sys/types.h>
#include <thrust/copy.h>
#include <thrust/detail/raw_pointer_cast.h>
#include <thrust/detail/vector_base.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/gather.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/scan.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/detail/execution_policy.h>
#include <thrust/transform.h>
#include <vector>
#include <vector_functions.h>
#include <vector_types.h>

#include "aabb.h"
#include "binary_node.h"
#include "bvh8.h"
#include "cuda/__functional/maximum.h"
#include "geometry.h"
#include "kernels/binary2bvh8.cuh"
#include "kernels/build_binary_tree.cuh"
#include "kernels/bvh8_m2m.cuh"
#include "kernels/common.cuh"
#include "kernels/mesh.cuh"
#include "kernels/traversal.cuh"
#include "scene_normalization.h"
#include "soa.h"
#include "taylor_coefficients.h"
#include "tensor3.h"
#include "thrust/detail/copy.inl"
#include "thrust/detail/fill.inl"
#include "thrust/detail/reduce.inl"
#include "thrust/detail/sequence.inl"
#include "thrust/detail/sort.inl"
#include "thrust/execution_policy.h"
#include "thrust/functional.h"
#include "utils.h"
#include "vec3.h"
#include "winding_numbers_backend.h"

namespace cg = cooperative_groups;

template <IsGeometry Geometry> WindingFieldImpl<Geometry>::~WindingFieldImpl() {
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    // Context is already destroyed or invalid
    return;
  }
  ScopedCudaDevice device_scope(m_device);

  CUDA_CHECK(cudaStreamSynchronize(m_build_stream));
  cudaGetLastError();

  if (m_start_tree_construction_event != nullptr) {
    CUDA_CHECK(cudaEventDestroy(m_start_tree_construction_event));
    m_start_tree_construction_event = nullptr;
  }
  if (m_tree_construction_finished_event != nullptr) {
    CUDA_CHECK(cudaEventDestroy(m_tree_construction_finished_event));
    m_tree_construction_finished_event = nullptr;
  }

  if (m_to_internal != nullptr) {
    CUDA_CHECK(cudaFreeAsync(m_to_internal, m_build_stream));
    m_to_internal = nullptr;
  }
  if (m_sorted_geometry != nullptr) {
    CUDA_CHECK(cudaFreeAsync(m_sorted_geometry, m_build_stream));
    m_sorted_geometry = nullptr;
  }
  if (m_binary_aabbs != nullptr) {
    CUDA_CHECK(cudaFreeAsync(m_binary_aabbs, m_build_stream));
    m_binary_aabbs = nullptr;
  }
  if (m_bvh8_node_count != nullptr) {
    CUDA_CHECK(cudaFreeAsync(m_bvh8_node_count, m_build_stream));
    m_bvh8_node_count = nullptr;
  }
  if (m_bvh8_nodes != nullptr) {
    CUDA_CHECK(cudaFreeAsync(m_bvh8_nodes, m_build_stream));
    m_bvh8_nodes = nullptr;
  }
  if (m_taylor_coefficients != nullptr) {
    CUDA_CHECK(cudaFreeAsync(m_taylor_coefficients, m_build_stream));
    m_taylor_coefficients = nullptr;
  }
  if (m_leaf_coefficients != nullptr) {
    CUDA_CHECK(cudaFreeAsync(m_leaf_coefficients, m_build_stream));
    m_leaf_coefficients = nullptr;
  }
  if (m_bvh8_leaf_pointers != nullptr) {
    CUDA_CHECK(cudaFreeAsync(m_bvh8_leaf_pointers, m_build_stream));
    m_bvh8_leaf_pointers = nullptr;
  }
  if (m_node_parents != nullptr) {
    CUDA_CHECK(cudaFreeAsync(m_node_parents, m_build_stream));
    m_node_parents = nullptr;
  }
  if (m_leaf_parents != nullptr) {
    CUDA_CHECK(cudaFreeAsync(m_leaf_parents, m_build_stream));
    m_leaf_parents = nullptr;
  }
  if (m_nodes_child_count != nullptr) {
    CUDA_CHECK(cudaFreeAsync(m_nodes_child_count, m_build_stream));
    m_nodes_child_count = nullptr;
  }
}

template <IsGeometry Geometry>
WindingFieldImpl<Geometry>::WindingFieldImpl(size_t size, int device_id,
                                             uint64_t stream)
    : m_device{device_id}, m_count{size} {

  // Setup streams
  m_build_stream = reinterpret_cast<cudaStream_t>(stream);
  // Policies for thrust to run async on streams
  m_build_stream_policy = thrust::cuda::par.on(m_build_stream);

  CUDA_CHECK(cudaEventCreate(&m_start_tree_construction_event));
  CUDA_CHECK(cudaEventCreate(&m_tree_construction_finished_event));

  size_t leaf_count = (size + LEAF_SIZE - 1) / LEAF_SIZE;

  uint32_t max_bvh8_nodes = leaf_count - 1; // TODO worst case scenario!!

  CUDA_CHECK(
      cudaMallocAsync(&m_to_internal, size * sizeof(uint32_t), m_build_stream));
  CUDA_CHECK(cudaMallocAsync(&m_sorted_geometry, size * sizeof(Geometry),
                             m_build_stream));
  CUDA_CHECK(cudaMallocAsync(
      &m_binary_aabbs, (2 * leaf_count - 1) * sizeof(AABB), m_build_stream));
  CUDA_CHECK(cudaMallocAsync(&m_bvh8_node_count, 1 * sizeof(uint32_t),
                             m_build_stream));
  CUDA_CHECK(cudaMallocAsync(&m_bvh8_nodes, max_bvh8_nodes * sizeof(BVH8Node),
                             m_build_stream));
  CUDA_CHECK(cudaMallocAsync(&m_leaf_coefficients,
                             leaf_count * sizeof(TaylorCoefficientsF16),
                             m_build_stream));
  CUDA_CHECK(cudaMallocAsync(&m_bvh8_leaf_pointers,
                             max_bvh8_nodes * sizeof(LeafPointers),
                             m_build_stream));
}

template <>
void WindingFieldImpl<Triangle>::initialize_triangle_data(
    const float *triangles) {
  const auto *triangles_tri = reinterpret_cast<const Triangle *>(triangles);

  CUDA_CHECK(cudaEventRecord(m_start_tree_construction_event, m_build_stream));

  uint64_t *geometry_morton_codes;
  CUDA_CHECK(cudaMallocAsync(&geometry_morton_codes, m_count * sizeof(uint64_t),
                             m_build_stream));
  SceneBounds scene_bounds;
  initializeMortonCodes(triangles_tri, geometry_morton_codes, m_count,
                        m_build_stream, &scene_bounds);
  m_norm = SceneNormalization::from_scene_bounds(scene_bounds);

  // sort by morton codes
  thrust::sequence(m_build_stream_policy, m_to_internal,
                   m_to_internal + m_count);
  // sorts both morton_codes and m_to_internal
  thrust::stable_sort_by_key(m_build_stream_policy, geometry_morton_codes,
                             geometry_morton_codes + m_count, m_to_internal);
  // sort triangles using m_to_internal
  gather_triangles_soa(triangles, m_to_internal, m_sorted_geometry, m_count,
                       m_norm, m_build_stream);

  // each leaf contains 32 (LEAF_SIZE) elements
  uint32_t leaf_count = (m_count + LEAF_SIZE - 1) / LEAF_SIZE;
  uint32_t max_bvh8_nodes = leaf_count - 1; // DEBUG worst case scenario!!

  auto morton_leaf_stride_idx = thrust::make_transform_iterator(
      thrust::make_counting_iterator<uint64_t>(0),
      [] __host__ __device__(uint64_t i) -> uint64_t { return i * LEAF_SIZE; });
  // thrust::make_strided_iterator<LEAF_SIZE>(geometry_morton_codes.begin());
  // // requires cuda 13
  auto morton_leaf_stride = thrust::make_permutation_iterator(
      geometry_morton_codes, morton_leaf_stride_idx);

  uint64_t *leaf_morton_codes;
  CUDA_CHECK(cudaMallocAsync(&leaf_morton_codes, m_count * sizeof(uint64_t),
                             m_build_stream));
  thrust::copy(m_build_stream_policy, morton_leaf_stride,
               morton_leaf_stride + leaf_count, leaf_morton_codes);
  CUDA_CHECK(cudaFreeAsync(geometry_morton_codes, m_build_stream));
  // build binary radix tree
  BinaryNode *binary_nodes;
  uint32_t *binary_parents;
  CUDA_CHECK(cudaMallocAsync(
      &binary_nodes, (leaf_count - 1) * sizeof(BinaryNode), m_build_stream));
  CUDA_CHECK(cudaMallocAsync(&binary_parents,
                             (2 * leaf_count - 1) * sizeof(uint32_t),
                             m_build_stream));
  build_binary_topology(leaf_morton_codes, binary_nodes, binary_parents,
                        leaf_count, m_build_stream);
  CUDA_CHECK(cudaFreeAsync(leaf_morton_codes, m_build_stream));

  // initialize the atomic weights to 0
  float *atomic_weights;
  CUDA_CHECK(cudaMallocAsync(&atomic_weights, (leaf_count - 1) * sizeof(float),
                             m_build_stream));
  thrust::fill_n(m_build_stream_policy, atomic_weights, leaf_count - 1, 0.F);
  populate_binary_tree_aabb_and_leaf_coefficients<Triangle>(
      m_sorted_geometry, m_leaf_coefficients, leaf_count, binary_nodes,
      m_binary_aabbs, binary_parents, atomic_weights, m_count, m_build_stream);
  CUDA_CHECK(cudaFreeAsync(binary_parents, m_build_stream));
  CUDA_CHECK(cudaFreeAsync(atomic_weights, m_build_stream));

  // Convert binary LBVH tree into BVH8 tree
  uint32_t *bvh8_work_queue_A;
  uint32_t *bvh8_work_queue_B;
  uint32_t *bvh8_internal_parent_map;
  uint32_t *global_counter;
  uint32_t *bvh8_leaf_parents;
  uint32_t *bvh8_nodes_child_count;
  CUDA_CHECK(cudaMallocAsync(
      &bvh8_work_queue_A, (leaf_count - 1) * sizeof(uint32_t), m_build_stream));
  CUDA_CHECK(cudaMallocAsync(
      &bvh8_work_queue_B, (leaf_count - 1) * sizeof(uint32_t), m_build_stream));
  CUDA_CHECK(cudaMallocAsync(&bvh8_internal_parent_map,
                             max_bvh8_nodes * sizeof(uint32_t),
                             m_build_stream));
  CUDA_CHECK(
      cudaMallocAsync(&global_counter, 1 * sizeof(uint32_t), m_build_stream));
  CUDA_CHECK(cudaMallocAsync(&bvh8_leaf_parents, leaf_count * sizeof(uint32_t),
                             m_build_stream));
  CUDA_CHECK(cudaMallocAsync(&bvh8_nodes_child_count,
                             max_bvh8_nodes * sizeof(uint32_t),
                             m_build_stream));

  ConvertBinary2BVH8Params params{bvh8_work_queue_A,
                                  bvh8_work_queue_B,
                                  bvh8_internal_parent_map,
                                  global_counter,
                                  leaf_count,
                                  m_binary_aabbs,
                                  binary_nodes,
                                  bvh8_nodes_child_count,
                                  bvh8_leaf_parents,
                                  m_bvh8_nodes,
                                  m_bvh8_leaf_pointers,
                                  m_bvh8_node_count};
  convert_binary_tree_to_bvh8(params, m_device, m_build_stream);

  CUDA_CHECK(cudaFreeAsync(bvh8_work_queue_A, m_build_stream));
  CUDA_CHECK(cudaFreeAsync(bvh8_work_queue_B, m_build_stream));
  CUDA_CHECK(cudaFreeAsync(global_counter, m_build_stream));
  CUDA_CHECK(cudaFreeAsync(binary_nodes, m_build_stream));

  // Compute the max distances of geometry from the center of mass for the nodes
  uint32_t bvh8_node_count;
  CUDA_CHECK(cudaMemcpyAsync(&bvh8_node_count, m_bvh8_node_count,
                             sizeof(uint32_t), cudaMemcpyDeviceToHost,
                             m_build_stream));
  float *tmp_max_distances;
  CUDA_CHECK(cudaMallocAsync(&tmp_max_distances,
                             bvh8_node_count * sizeof(float), m_build_stream));
  thrust::fill_n(m_build_stream_policy, tmp_max_distances, bvh8_node_count,
                 0.F);
  compute_max_distances<Triangle>(
      m_bvh8_nodes, m_sorted_geometry, bvh8_leaf_parents,
      bvh8_internal_parent_map, tmp_max_distances,
      static_cast<uint32_t>(m_count), bvh8_node_count, m_build_stream);
  CUDA_CHECK(cudaFreeAsync(tmp_max_distances, m_build_stream));

  // populate BVH8 nodes with tailor coefficients using m2m
  // initialize atomic counters to 0
  uint32_t *atomic_counters;
  CUDA_CHECK(cudaMallocAsync(
      &atomic_counters, (leaf_count - 1) * sizeof(uint32_t), m_build_stream));
  thrust::fill_n(m_build_stream_policy, atomic_counters, leaf_count - 1, 0);
  TaylorCoefficients *m2m_f32_coefficients;
  CUDA_CHECK(cudaMallocAsync(&m2m_f32_coefficients,
                             max_bvh8_nodes * sizeof(TaylorCoefficients),
                             m_build_stream));

  CUDA_CHECK(cudaMallocAsync(&m_taylor_coefficients,
                             bvh8_node_count * sizeof(TaylorCoefficientsF16),
                             m_build_stream));

  compute_internal_tailor_coefficients_m2m(
      m_bvh8_nodes, bvh8_internal_parent_map, m_binary_aabbs + leaf_count - 1,
      m_leaf_coefficients, bvh8_leaf_parents, m_bvh8_leaf_pointers,
      m_taylor_coefficients, m2m_f32_coefficients, bvh8_nodes_child_count,
      leaf_count, atomic_counters, m_build_stream);

  CUDA_CHECK(cudaFreeAsync(m2m_f32_coefficients, m_build_stream));
  CUDA_CHECK(cudaFreeAsync(atomic_counters, m_build_stream));
  m_node_parents = bvh8_internal_parent_map;
  m_leaf_parents = bvh8_leaf_parents;
  m_nodes_child_count = bvh8_nodes_child_count;
  m_node_count_host = bvh8_node_count;
  m_max_bvh8_nodes = max_bvh8_nodes;

  CUDA_CHECK(
      cudaEventRecord(m_tree_construction_finished_event, m_build_stream));
}

template <>
void WindingFieldImpl<PointNormal>::initialize_point_data(
    const float *points, const float *normals) {
  const auto *points_v3 = reinterpret_cast<const Vec3 *>(points);

  CUDA_CHECK(cudaEventRecord(m_start_tree_construction_event, m_build_stream));

  uint64_t *geometry_morton_codes;
  CUDA_CHECK(cudaMallocAsync(&geometry_morton_codes, m_count * sizeof(uint64_t),
                             m_build_stream));
  SceneBounds scene_bounds;
  initializeMortonCodes(points_v3, geometry_morton_codes, m_count,
                        m_build_stream, &scene_bounds);
  m_norm = SceneNormalization::from_scene_bounds(scene_bounds);

  // sort by morton codes
  thrust::sequence(m_build_stream_policy, m_to_internal,
                   m_to_internal + m_count);
  // sorts both morton_codes and m_to_internal
  thrust::stable_sort_by_key(m_build_stream_policy, geometry_morton_codes,
                             geometry_morton_codes + m_count, m_to_internal);

  gather_point_normals_soa(points, normals, m_to_internal, m_sorted_geometry,
                           m_count, m_norm, m_build_stream);

  // each leaf contains 32 (LEAF_SIZE) elements
  uint32_t leaf_count = (m_count + LEAF_SIZE - 1) / LEAF_SIZE;
  uint32_t max_bvh8_nodes =
      leaf_count - 1; // DEBUG worst case scenario - very pesimistic!!

  auto morton_leaf_stride_idx = thrust::make_transform_iterator(
      thrust::make_counting_iterator<uint64_t>(0),
      [] __host__ __device__(uint32_t i) -> uint64_t { return i * LEAF_SIZE; });
  // thrust::make_strided_iterator<LEAF_SIZE>(geometry_morton_codes.begin());
  auto morton_leaf_stride = thrust::make_permutation_iterator(
      geometry_morton_codes, morton_leaf_stride_idx);
  uint64_t *leaf_morton_codes;
  CUDA_CHECK(cudaMallocAsync(&leaf_morton_codes, m_count * sizeof(uint64_t),
                             m_build_stream));
  thrust::copy(m_build_stream_policy, morton_leaf_stride,
               morton_leaf_stride + leaf_count, leaf_morton_codes);
  // build binary radix tree
  CUDA_CHECK(cudaFreeAsync(geometry_morton_codes, m_build_stream));
  // build binary radix tree
  BinaryNode *binary_nodes;
  uint32_t *binary_parents;
  CUDA_CHECK(cudaMallocAsync(
      &binary_nodes, (leaf_count - 1) * sizeof(BinaryNode), m_build_stream));
  CUDA_CHECK(cudaMallocAsync(&binary_parents,
                             (2 * leaf_count - 1) * sizeof(uint32_t),
                             m_build_stream));
  build_binary_topology(leaf_morton_codes, binary_nodes, binary_parents,
                        leaf_count, m_build_stream);
  CUDA_CHECK(cudaFreeAsync(leaf_morton_codes, m_build_stream));

  // initialize the atomic weights to 0
  float *atomic_weights;
  CUDA_CHECK(cudaMallocAsync(&atomic_weights, (leaf_count - 1) * sizeof(float),
                             m_build_stream));
  thrust::fill_n(m_build_stream_policy, atomic_weights, leaf_count - 1, 0.F);
  populate_binary_tree_aabb_and_leaf_coefficients<PointNormal>(
      m_sorted_geometry, m_leaf_coefficients, leaf_count, binary_nodes,
      m_binary_aabbs, binary_parents, atomic_weights, m_count, m_build_stream);
  CUDA_CHECK(cudaFreeAsync(binary_parents, m_build_stream));
  CUDA_CHECK(cudaFreeAsync(atomic_weights, m_build_stream));

  // Convert binary LBVH tree into BVH8 tree
  uint32_t *bvh8_work_queue_A;
  uint32_t *bvh8_work_queue_B;
  uint32_t *bvh8_internal_parent_map;
  uint32_t *global_counter;
  uint32_t *bvh8_leaf_parents;
  uint32_t *bvh8_nodes_child_count;
  CUDA_CHECK(cudaMallocAsync(
      &bvh8_work_queue_A, (leaf_count - 1) * sizeof(uint32_t), m_build_stream));
  CUDA_CHECK(cudaMallocAsync(
      &bvh8_work_queue_B, (leaf_count - 1) * sizeof(uint32_t), m_build_stream));
  CUDA_CHECK(cudaMallocAsync(&bvh8_internal_parent_map,
                             max_bvh8_nodes * sizeof(uint32_t),
                             m_build_stream));
  CUDA_CHECK(
      cudaMallocAsync(&global_counter, 1 * sizeof(uint32_t), m_build_stream));
  CUDA_CHECK(cudaMallocAsync(&bvh8_leaf_parents, leaf_count * sizeof(uint32_t),
                             m_build_stream));
  CUDA_CHECK(cudaMallocAsync(&bvh8_nodes_child_count,
                             max_bvh8_nodes * sizeof(uint32_t),
                             m_build_stream));

  ConvertBinary2BVH8Params params{bvh8_work_queue_A,
                                  bvh8_work_queue_B,
                                  bvh8_internal_parent_map,
                                  global_counter,
                                  leaf_count,
                                  m_binary_aabbs,
                                  binary_nodes,
                                  bvh8_nodes_child_count,
                                  bvh8_leaf_parents,
                                  m_bvh8_nodes,
                                  m_bvh8_leaf_pointers,
                                  m_bvh8_node_count};
  convert_binary_tree_to_bvh8(params, m_device, m_build_stream);

  CUDA_CHECK(cudaFreeAsync(bvh8_work_queue_A, m_build_stream));
  CUDA_CHECK(cudaFreeAsync(bvh8_work_queue_B, m_build_stream));
  CUDA_CHECK(cudaFreeAsync(global_counter, m_build_stream));
  CUDA_CHECK(cudaFreeAsync(binary_nodes, m_build_stream));

  // Compute the max distances of geometry from the center of mass for the nodes
  uint32_t bvh8_node_count;
  CUDA_CHECK(cudaMemcpyAsync(&bvh8_node_count, m_bvh8_node_count,
                             sizeof(uint32_t), cudaMemcpyDeviceToHost,
                             m_build_stream));
  float *tmp_max_distances;
  CUDA_CHECK(cudaMallocAsync(&tmp_max_distances,
                             bvh8_node_count * sizeof(float), m_build_stream));
  thrust::fill_n(m_build_stream_policy, tmp_max_distances, bvh8_node_count,
                 0.F);
  compute_max_distances<PointNormal>(
      m_bvh8_nodes, m_sorted_geometry, bvh8_leaf_parents,
      bvh8_internal_parent_map, tmp_max_distances,
      static_cast<uint32_t>(m_count), bvh8_node_count, m_build_stream);
  CUDA_CHECK(cudaFreeAsync(tmp_max_distances, m_build_stream));

  // populate BVH8 nodes with tailor coefficients using m2m
  // initialize atomic counters to 0
  uint32_t *atomic_counters;
  CUDA_CHECK(cudaMallocAsync(
      &atomic_counters, (leaf_count - 1) * sizeof(uint32_t), m_build_stream));
  thrust::fill_n(m_build_stream_policy, atomic_counters, leaf_count - 1, 0);
  TaylorCoefficients *m2m_f32_coefficients;
  CUDA_CHECK(cudaMallocAsync(&m2m_f32_coefficients,
                             max_bvh8_nodes * sizeof(TaylorCoefficients),
                             m_build_stream));

  CUDA_CHECK(cudaMallocAsync(&m_taylor_coefficients,
                             bvh8_node_count * sizeof(TaylorCoefficientsF16),
                             m_build_stream));

  compute_internal_tailor_coefficients_m2m(
      m_bvh8_nodes, bvh8_internal_parent_map, m_binary_aabbs + leaf_count - 1,
      m_leaf_coefficients, bvh8_leaf_parents, m_bvh8_leaf_pointers,
      m_taylor_coefficients, m2m_f32_coefficients, bvh8_nodes_child_count,
      leaf_count, atomic_counters, m_build_stream);

  CUDA_CHECK(cudaFreeAsync(m2m_f32_coefficients, m_build_stream));
  CUDA_CHECK(cudaFreeAsync(atomic_counters, m_build_stream));
  m_node_parents = bvh8_internal_parent_map;
  m_leaf_parents = bvh8_leaf_parents;
  m_nodes_child_count = bvh8_nodes_child_count;
  m_node_count_host = bvh8_node_count;
  m_max_bvh8_nodes = max_bvh8_nodes;

  CUDA_CHECK(
      cudaEventRecord(m_tree_construction_finished_event, m_build_stream));
}

template <IsGeometry Geometry>
auto WindingFieldImpl<Geometry>::evaluate(const float *queries,
                                          size_t query_count,
                                          float *winding_numbers, float beta,
                                          float epsilon, size_t stream,
                                          const float *per_prim_eps,
                                          float eps_area_scale,
                                          DipoleKernel dipole_kernel) const
    -> void {
  if (m_count == 0) {
    return;
  }
  cudaEvent_t start, finish;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&finish));

  ScopedCudaDevice device_scope{m_device};
  const Vec3 *queries_vec3 = reinterpret_cast<const Vec3 *>(queries);

  // convert stream to cuda stream
  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);
  auto compute_stream_policy = thrust::cuda::par.on(compute_stream);
  CUDA_CHECK(cudaEventRecord(start, compute_stream));

  uint32_t *queries_to_internal;
  uint64_t *queries_morton;
  CUDA_CHECK(cudaMallocAsync(&queries_to_internal,
                             query_count * sizeof(uint32_t), compute_stream));
  CUDA_CHECK(cudaMallocAsync(&queries_morton, query_count * sizeof(uint64_t),
                             compute_stream));

  // sort queries by morton code, scaled with bvh8s aabb
  thrust::transform(compute_stream_policy, queries_vec3,
                    queries_vec3 + query_count, queries_morton,
                    GeometryToMorton<Vec3>{
                        .scale = m_norm.scale,
                        .min_p = m_norm.min_p,
                    });

  thrust::sequence(compute_stream_policy, queries_to_internal,
                   queries_to_internal + query_count);
  thrust::stable_sort_by_key(compute_stream_policy, queries_morton,
                             queries_morton + query_count, queries_to_internal);

  // free morton code memory
  CUDA_CHECK(cudaFreeAsync(queries_morton, compute_stream));

  // make sure stream 0 has finished building the tree
  CUDA_CHECK(
      cudaStreamWaitEvent(compute_stream, m_tree_construction_finished_event));

  if (beta < 0.F) {
    // defaults from Fast Winding Numbers paper
    beta = GeometryTraits<Geometry>::default_beta;
  }
  epsilon = std::max(0.F, epsilon);
  float scene_scale = m_norm.scale;
  uint32_t leaf_count = (m_count + LEAF_SIZE - 1) / LEAF_SIZE;
  ScopedPerPrimEps<Geometry> eps_buffers(
      m_bvh8_nodes, m_node_parents, m_leaf_parents, m_bvh8_leaf_pointers,
      m_nodes_child_count, SoAView<Geometry>{m_sorted_geometry, m_count},
      m_to_internal, static_cast<uint32_t>(m_count), leaf_count,
      m_max_bvh8_nodes, scene_scale, per_prim_eps, eps_area_scale,
      compute_stream, dipole_kernel);
  uint32_t *global_counter;
  CUDA_CHECK(
      cudaMallocAsync(&global_counter, sizeof(uint32_t), compute_stream));
  WindingFieldParams<Geometry> params{
      queries_vec3,
      queries_to_internal,
      m_bvh8_nodes,
      m_bvh8_leaf_pointers,
      m_taylor_coefficients,
      m_leaf_coefficients,
      m_binary_aabbs + leaf_count - 1,
      SoAView<Geometry>{m_sorted_geometry, m_count},
      (uint32_t)query_count,
      (uint32_t)m_count,
      winding_numbers,
      global_counter,
      beta,
      epsilon,
      scene_scale,
      m_norm,
      eps_buffers.config,
      dipole_kernel};
  winding_field<Geometry>(params, m_device, compute_stream);
  // free temporary memory
  CUDA_CHECK(cudaFreeAsync(queries_to_internal, compute_stream));
  CUDA_CHECK(cudaFreeAsync(global_counter, compute_stream));

  CUDA_CHECK(cudaEventRecord(finish, compute_stream));
  // free events
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(finish));
}

template <IsGeometry Geometry>
auto WindingFieldImpl<Geometry>::query_gradients(
    const float *grad_output, const float *queries, size_t query_count,
    float *out_query_gradients, float beta, float epsilon, size_t stream,
    const float *per_prim_eps, float eps_area_scale,
    DipoleKernel dipole_kernel) const -> void {
  if (m_count == 0) {
    return;
  }
  cudaEvent_t start, finish;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&finish));

  ScopedCudaDevice device_scope{m_device};
  const Vec3 *queries_vec3 = reinterpret_cast<const Vec3 *>(queries);

  // convert stream to cuda stream
  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);
  auto compute_stream_policy = thrust::cuda::par.on(compute_stream);
  CUDA_CHECK(cudaEventRecord(start, compute_stream));

  uint32_t *queries_to_internal;
  uint64_t *queries_morton;
  CUDA_CHECK(cudaMallocAsync(&queries_to_internal,
                             query_count * sizeof(uint32_t), compute_stream));
  CUDA_CHECK(cudaMallocAsync(&queries_morton, query_count * sizeof(uint64_t),
                             compute_stream));

  // sort queries by morton code, scaled with bvh8s aabb
  thrust::transform(
      compute_stream_policy, queries_vec3, queries_vec3 + query_count,
      queries_morton,
      GeometryToMorton<Vec3>{.scale = m_norm.scale, .min_p = m_norm.min_p});

  thrust::sequence(compute_stream_policy, queries_to_internal,
                   queries_to_internal + query_count);
  thrust::stable_sort_by_key(compute_stream_policy, queries_morton,
                             queries_morton + query_count, queries_to_internal);

  // free morton code memory
  CUDA_CHECK(cudaFreeAsync(queries_morton, compute_stream));

  // make sure stream 0 has finished building the tree
  CUDA_CHECK(
      cudaStreamWaitEvent(compute_stream, m_tree_construction_finished_event));

  if (beta < 0.F) {
    // defaults from Fast Winding Numbers paper
    beta = GeometryTraits<Geometry>::default_query_beta;
  }
  epsilon = std::max(0.F, epsilon);
  float scene_scale = m_norm.scale;
  uint32_t leaf_count = (m_count + LEAF_SIZE - 1) / LEAF_SIZE;
  ScopedPerPrimEps<Geometry> eps_buffers(
      m_bvh8_nodes, m_node_parents, m_leaf_parents, m_bvh8_leaf_pointers,
      m_nodes_child_count, SoAView<Geometry>{m_sorted_geometry, m_count},
      m_to_internal, static_cast<uint32_t>(m_count), leaf_count,
      m_max_bvh8_nodes, scene_scale, per_prim_eps, eps_area_scale,
      compute_stream, dipole_kernel);
  uint32_t *global_counter;
  CUDA_CHECK(
      cudaMallocAsync(&global_counter, sizeof(uint32_t), compute_stream));
  WindingFieldGradWRTQueryParams<Geometry> params{
      .queries = queries_vec3,
      .sort_indirections = queries_to_internal,
      .bvh8_nodes = m_bvh8_nodes,
      .bvh8_leaf_pointers = m_bvh8_leaf_pointers,
      .node_coefficients = m_taylor_coefficients,
      .leaf_coefficients = m_leaf_coefficients,
      .leaf_aabbs = m_binary_aabbs + leaf_count - 1,
      .sorted_geometry = SoAView<Geometry>{m_sorted_geometry, m_count},
      .query_count = (uint32_t)query_count,
      .geometry_count = (uint32_t)m_count,
      .grad_output = grad_output,
      .out_query_gradients = out_query_gradients,
      .global_device_counter = global_counter,
      .beta = beta,
      .epsilon = epsilon,
      .scene_scale = scene_scale,
      .norm = m_norm,
      .per_prim_eps = eps_buffers.config,
      .dipole_kernel = dipole_kernel};
  winding_field_grad_wrt_queries(params, m_device, compute_stream);
  // free temporary memory
  CUDA_CHECK(cudaFreeAsync(queries_to_internal, compute_stream));
  CUDA_CHECK(cudaFreeAsync(global_counter, compute_stream));

  CUDA_CHECK(cudaEventRecord(finish, compute_stream));
  // free events
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(finish));
}

template <>
auto WindingFieldImpl<PointNormal>::CreateFromPoints(const float *points,
                                                     const float *normals,
                                                     size_t point_count,
                                                     int device_id,
                                                     uint64_t stream)
    -> std::unique_ptr<WindingFieldImpl<PointNormal>> {
  ScopedCudaDevice device_scope(device_id);

  auto self = std::unique_ptr<WindingFieldImpl<PointNormal>>{
      new WindingFieldImpl<PointNormal>(point_count, device_id, stream)};
  self->initialize_point_data(points, normals);
  return self;
}

template <>
auto WindingFieldImpl<Triangle>::CreateFromTriangles(const float *triangles,
                                                     size_t triangle_count,
                                                     int device_id,
                                                     uint64_t stream)
    -> std::unique_ptr<WindingFieldImpl<Triangle>> {
  ScopedCudaDevice device_scope(device_id);
  auto self = std::unique_ptr<WindingFieldImpl>{
      new WindingFieldImpl<Triangle>(triangle_count, device_id, stream)};

  self->initialize_triangle_data(triangles);
  return self;
}

template <>
auto WindingFieldImpl<Triangle>::CreateFromMesh(
    const float *vertices, size_t vertex_count,
    const uint32_t *triangle_indices, size_t triangle_count, int device_id,
    uint64_t stream) -> std::unique_ptr<WindingFieldImpl<Triangle>> {
  ScopedCudaDevice device_scope(device_id);
  auto self = std::unique_ptr<WindingFieldImpl>{
      new WindingFieldImpl<Triangle>(triangle_count, device_id, stream)};

  if (triangle_count == 0) {
    return self;
  }

  // Verify that index range does not exceed vertex size
  uint32_t max_index = thrust::reduce(thrust::device, triangle_indices,
                                      triangle_indices + 3 * triangle_count, 0,
                                      cuda::maximum<uint32_t>());
  if (max_index >= vertex_count) {
    throw std::runtime_error(
        std::format("The triangle indices are not allowed to exceed the number "
                    "of vertices. Vertex count is {}, max index is {}.",
                    vertex_count, max_index));
  }

  // Create temporary triangles from indices
  float *triangles;
  CUDA_CHECK(cudaMallocAsync(&triangles, triangle_count * sizeof(Triangle),
                             self->m_build_stream));

  gather_triangles(vertices, triangle_indices,
                   static_cast<uint32_t>(triangle_count), triangles,
                   self->m_build_stream);

  self->initialize_triangle_data(triangles);

  CUDA_CHECK(cudaFreeAsync(triangles, self->m_build_stream));
  return self;
}

template <IsGeometry Geometry>
auto WindingFieldImpl<Geometry>::dump() const -> std::string {
  // Edge Case 1: No geometry at all
  if (m_count == 0) {
    return "digraph BVH8 {\n}\n";
  }

  std::string result = "digraph BVH8 {\n";
  result += "  node [fontname=\"Arial\", fontsize=10];\n";
  result += "  rankdir=TB;\n\n";

  // Edge Case 2: Only a single leaf exists (No internal nodes)
  if (m_count <= LEAF_SIZE) {
    std::vector<AABB> leaf_aabbs(1);
    CUDA_CHECK(cudaMemcpy(leaf_aabbs.data(), m_binary_aabbs, sizeof(AABB),
                          cudaMemcpyDeviceToHost));

    std::vector<Geometry> geometry(m_count);
    CUDA_CHECK(cudaMemcpy(geometry.data(), m_sorted_geometry,
                          m_count * sizeof(Geometry), cudaMemcpyDeviceToHost));
    SoAView<Geometry> geometry_view{reinterpret_cast<float *>(geometry.data()),
                                    m_count};

    AABB leaf_aabb = leaf_aabbs[0];
    Vec3 leaf_com = leaf_aabb.center_of_mass;

    result += "  L0 [shape=none, label=<\n";
    result += "    <TABLE BORDER=\"0\" CELLBORDER=\"1\" CELLSPACING=\"0\" "
              "CELLPADDING=\"4\" BGCOLOR=\"#eaffea\">\n";
    result += "      <TR><TD COLSPAN=\"4\" BGCOLOR=\"#4CAF50\"><B><FONT "
              "COLOR=\"white\">LEAF 0 (Root Leaf)</FONT></B></TD></TR>\n";
    result +=
        std::format("      <TR><TD COLSPAN=\"4\" BGCOLOR=\"#c8e6c9\"><I>CoM: "
                    "({:.4f}, {:.4f}, {:.4f})</I></TD></TR>\n",
                    leaf_com.x, leaf_com.y, leaf_com.z);
    result += std::format(
        "      <TR><TD COLSPAN=\"4\"><FONT POINT-SIZE=\"9\">AABB "
        "Min: ({:.3f}, {:.3f}, {:.3f})<BR/>AABB Max: ({:.3f}, "
        "{:.3f}, {:.3f})</FONT></TD></TR>\n",
        __half2float(leaf_aabb.min.x), __half2float(leaf_aabb.min.y),
        __half2float(leaf_aabb.min.z), __half2float(leaf_aabb.max.x),
        __half2float(leaf_aabb.max.y), __half2float(leaf_aabb.max.z));

    // Append child geometry primitives using SoA view
    for (size_t g_id = 0; g_id < m_count; g_id++) {
      const Geometry &g = Geometry::load(geometry_view, g_id, m_count);
      result += std::format(
          "      <TR><TD>P{}</TD><TD COLSPAN=\"3\" ALIGN=\"LEFT\"><FONT "
          "POINT-SIZE=\"9\">{}</FONT></TD></TR>\n",
          g_id, g.dump());
    }
    result += "    </TABLE>>];\n}\n";
    return result;
  }

  // --- Standard BVH8 Multi-Node Multi-Leaf Gathering ---
  uint32_t node_count = 0;
  CUDA_CHECK(cudaMemcpy(&node_count, m_bvh8_node_count, sizeof(uint32_t),
                        cudaMemcpyDeviceToHost));

  std::vector<BVH8Node> bvh8_nodes(node_count);
  CUDA_CHECK(cudaMemcpy(bvh8_nodes.data(), m_bvh8_nodes,
                        sizeof(BVH8Node) * node_count, cudaMemcpyDeviceToHost));

  uint32_t leaf_count = (m_count + LEAF_SIZE - 1) / LEAF_SIZE;
  std::vector<AABB> leaf_aabbs(leaf_count);
  CUDA_CHECK(cudaMemcpy(leaf_aabbs.data(), m_binary_aabbs + leaf_count - 1,
                        sizeof(AABB) * leaf_count, cudaMemcpyDeviceToHost));

  std::vector<Geometry> geometry(m_count);
  CUDA_CHECK(cudaMemcpy(geometry.data(), m_sorted_geometry,
                        m_count * sizeof(Geometry), cudaMemcpyDeviceToHost));
  SoAView<Geometry> geometry_view{reinterpret_cast<float *>(geometry.data()),
                                  m_count};

  std::vector<LeafPointers> leaf_pointers(node_count);
  CUDA_CHECK(cudaMemcpy(leaf_pointers.data(), m_bvh8_leaf_pointers,
                        node_count * sizeof(LeafPointers),
                        cudaMemcpyDeviceToHost));

  std::vector<TaylorCoefficientsF16> leaf_coefficients(leaf_count);
  CUDA_CHECK(cudaMemcpy(leaf_coefficients.data(), m_leaf_coefficients,
                        leaf_count * sizeof(TaylorCoefficientsF16),
                        cudaMemcpyDeviceToHost));

  // Pull unpacked values into your local host stack tracking vector
  std::vector<TaylorCoefficientsF16> node_coefficients(node_count);
  CUDA_CHECK(cudaMemcpy(node_coefficients.data(), m_taylor_coefficients,
                        sizeof(TaylorCoefficientsF16) * node_count,
                        cudaMemcpyDeviceToHost));

  // Breadth-First Search (BFS) matching your visualization layout
  std::queue<uint32_t> queue;
  queue.push(0); // Start at Root Internal Node
  int empty_counter = 0;

  while (!queue.empty()) {
    uint32_t current_id = queue.front();
    queue.pop();

    const BVH8Node &current_node = bvh8_nodes[current_id];
    TaylorCoefficients node_coeff =
        TaylorCoefficients::from_f16(node_coefficients[current_id]);
    AABB aabb = current_node.getAABB();
    Vec3 node_com = aabb.center_of_mass;

    // 1. Render Internal Node Layout Block
    result += std::format("  N{} [shape=none, label=<\n", current_id);
    result += "    <TABLE BORDER=\"0\" CELLBORDER=\"1\" CELLSPACING=\"0\" "
              "CELLPADDING=\"4\" BGCOLOR=\"#f0faff\">\n";
    result +=
        std::format("      <TR><TD COLSPAN=\"4\" BGCOLOR=\"#2196F3\"><B><FONT "
                    "COLOR=\"white\">NODE {}</FONT></B></TD></TR>\n",
                    current_id);
    result +=
        std::format("      <TR><TD COLSPAN=\"4\" BGCOLOR=\"#bbdefb\"><I>CoM: "
                    "({:.4f}, {:.4f}, {:.4f})</I></TD></TR>\n",
                    node_com.x, node_com.y, node_com.z);
    result += std::format(
        "      <TR><TD COLSPAN=\"4\"><FONT POINT-SIZE=\"9\">AABB Min: ({:.3f}, "
        "{:.3f}, {:.3f})<BR/>AABB Max: ({:.3f}, {:.3f}, "
        "{:.3f})</FONT></TD></TR>\n",
        __half2float(aabb.min.x), __half2float(aabb.min.y),
        __half2float(aabb.min.z), __half2float(aabb.max.x),
        __half2float(aabb.max.y), __half2float(aabb.max.z));

    // Render Internal Node Taylor Expansion Blocks
    result += std::format(
        "      <TR><TD BGCOLOR=\"#bbdefb\"><B>Zero "
        "Order</B></TD><TD>{:.4f}</TD><TD>{:.4f}</TD><TD>{:.4f}</TD></TR>\n",
        node_coeff.zero_order.x, node_coeff.zero_order.y,
        node_coeff.zero_order.z);

    result += "      <TR><TD ROWSPAN=\"3\" BGCOLOR=\"#bbdefb\"><B>1st "
              "Order</B></TD>\n";
    for (int r = 0; r < 3; ++r) {
      if (r > 0) {
        result += "      <TR>\n";
      }
      result += std::format(
          "        <TD>{:.4f}</TD><TD>{:.4f}</TD><TD>{:.4f}</TD></TR>\n",
          node_coeff.first_order.data[r * 3 + 0],
          node_coeff.first_order.data[r * 3 + 1],
          node_coeff.first_order.data[r * 3 + 2]);
    }

    const Tensor3 node_second_order = node_coeff.second_order.uncompress();
    result += "      <TR><TD COLSPAN=\"4\" BGCOLOR=\"#bbdefb\"><B>2nd "
              "Order</B></TD></TR>\n";
    for (int s = 0; s < 3; ++s) {
      result += std::format("      <TR><TD ROWSPAN=\"3\">Slice {}</TD>\n", s);
      for (int r = 0; r < 3; ++r) {
        if (r > 0) {
          result += "      <TR>\n";
        }
        int b = (s * 9) + (r * 3);
        result += std::format(
            "        <TD>{:.4f}</TD><TD>{:.4f}</TD><TD>{:.4f}</TD></TR>\n",
            node_second_order.data[b + 0], node_second_order.data[b + 1],
            node_second_order.data[b + 2]);
      }
    }
    result += "    </TABLE>>];\n";

    // 2. Parse Child Pointers Sequentially
    uint32_t child_base = current_node.child_base;
    uint32_t child_offset = 0;
    LeafPointers current_leaf_pointers = leaf_pointers[current_id];

    for (size_t child_id = 0; child_id < 8; child_id++) {
      ChildType child_type = current_node.getChildMeta(child_id);
      switch (child_type) {
      case ChildType::INTERNAL: {
        uint32_t next_idx = child_offset++ + child_base;
        queue.push(next_idx);
        result += std::format("  N{} -> N{} [label=\"{}\", weight=3];\n",
                              current_id, next_idx, child_id);
        break;
      }
      case ChildType::LEAF: {
        uint32_t l_id = current_leaf_pointers.indices[child_id];
        AABB leaf_aabb = leaf_aabbs[l_id];

        TaylorCoefficients coeff =
            TaylorCoefficients::from_f16(leaf_coefficients[l_id]);
        Vec3 leaf_com = leaf_aabb.center_of_mass;

        // Render Leaf Block
        result += std::format("  L{} [shape=none, label=<\n", l_id);
        result += "    <TABLE BORDER=\"0\" CELLBORDER=\"1\" CELLSPACING=\"0\" "
                  "CELLPADDING=\"4\" BGCOLOR=\"#eaffea\">\n";
        result += std::format(
            "      <TR><TD COLSPAN=\"4\" BGCOLOR=\"#4CAF50\"><B><FONT "
            "COLOR=\"white\">LEAF {}</FONT></B></TD></TR>\n",
            l_id);
        result += std::format(
            "      <TR><TD COLSPAN=\"4\" BGCOLOR=\"#c8e6c9\"><I>CoM: ({:.4f}, "
            "{:.4f}, {:.4f})</I></TD></TR>\n",
            leaf_com.x, leaf_com.y, leaf_com.z);

        // Box Dimension Comparison (Reconstructed Compression vs True Bounds)
        result += std::format(
            "      <TR><TD COLSPAN=\"4\"><FONT POINT-SIZE=\"9\" "
            "COLOR=\"#333333\">"
            "AABB Min: ({:.2f}, {:.2f}, {:.2f}) Max: ({:.2f}, {:.2f}, {:.2f})"
            "</FONT></TD></TR>\n",
            __half2float(leaf_aabb.min.x), __half2float(leaf_aabb.min.y),
            __half2float(leaf_aabb.min.z), __half2float(leaf_aabb.max.x),
            __half2float(leaf_aabb.max.y), __half2float(leaf_aabb.max.z));

        // Taylor Expansion Matrix
        result += std::format("      <TR><TD BGCOLOR=\"#c8e6c9\"><B>Zero "
                              "Order</B></TD><TD>{:.4f}</TD><TD>{:.4f}</"
                              "TD><TD>{:.4f}</TD></TR>\n",
                              coeff.zero_order.x, coeff.zero_order.y,
                              coeff.zero_order.z);
        result += "      <TR><TD ROWSPAN=\"3\" BGCOLOR=\"#c8e6c9\"><B>1st "
                  "Order</B></TD>\n";
        for (int r = 0; r < 3; ++r) {
          if (r > 0) {
            result += "      <TR>\n";
          }
          result += std::format(
              "        <TD>{:.4f}</TD><TD>{:.4f}</TD><TD>{:.4f}</TD></TR>\n",
              coeff.first_order.data[r * 3 + 0],
              coeff.first_order.data[r * 3 + 1],
              coeff.first_order.data[r * 3 + 2]);
        }

        // Extract and render local SoA points bounded by the leaf
        result += std::format(
            "      <TR><TD COLSPAN=\"4\" BGCOLOR=\"#c8e6c9\"><I>Geometry (Max "
            "{} Packets)</I></TD></TR>\n",
            LEAF_SIZE);
        size_t g_off = l_id * LEAF_SIZE;
        for (size_t g_id = 0; g_id < LEAF_SIZE; g_id++) {
          size_t global_idx = g_off + g_id;
          if (global_idx >= m_count) {
            break;
          }

          const Geometry &g =
              Geometry::load(geometry_view, global_idx, m_count);
          result += std::format(
              "      <TR><TD>P{}</TD><TD COLSPAN=\"3\" ALIGN=\"LEFT\"><FONT "
              "POINT-SIZE=\"8\">{}</FONT></TD></TR>\n",
              g_id, g.dump());
        }

        result += "    </TABLE>>];\n";
        result += std::format(
            "  N{} -> L{} [label=\"{}\", color=\"#4CAF50\", penwidth=2];\n",
            current_id, l_id, child_id);
        break;
      }
      case ChildType::EMPTY: {
        int e_id = empty_counter++;
        result +=
            std::format("  E{} [label=\"\", shape=point, color=gray];\n", e_id);
        result += std::format(
            "  N{} -> E{} [style=dotted, color=gray, arrowhead=none];\n",
            current_id, e_id);
        break;
      }
      }
    }
  }

  result += "}\n";
  return result;
}

template <IsGeometry Geometry>
auto WindingFieldImpl<Geometry>::geometry_gradients(
    const float *grad_output, const float *queries, size_t query_count,
    float *out_gradients, float *epsilon_gradient, float beta, float epsilon,
    size_t stream, bool exact_transpose, const float *per_prim_eps,
    float eps_area_scale, DipoleKernel dipole_kernel) const -> void
  requires std::is_same_v<Geometry, PointNormal>
{
  ScopedCudaDevice device_scope{m_device};
  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);
  if (m_count == 0) {
    if (epsilon_gradient != nullptr && per_prim_eps == nullptr) {
      CUDA_CHECK(
          cudaMemsetAsync(epsilon_gradient, 0, sizeof(float), compute_stream));
    }
    return;
  }
  if (query_count == 0) {
    CUDA_CHECK(cudaMemsetAsync(out_gradients, 0, m_count * 6 * sizeof(float),
                               compute_stream));
    const size_t eps_out_count = per_prim_eps != nullptr ? m_count : 1;
    CUDA_CHECK(cudaMemsetAsync(
        epsilon_gradient, 0, eps_out_count * sizeof(float), compute_stream));
    return;
  }

  auto compute_stream_policy = thrust::cuda::par.on(compute_stream);
  const Vec3 *queries_vec3 = reinterpret_cast<const Vec3 *>(queries);

  uint64_t *queries_morton;
  uint32_t *queries_to_internal;
  float *sorted_queries;
  float *sorted_grad_outputs;
  CUDA_CHECK(cudaMallocAsync(&queries_morton, query_count * sizeof(uint64_t),
                             compute_stream));
  CUDA_CHECK(cudaMallocAsync(&queries_to_internal,
                             query_count * sizeof(uint32_t), compute_stream));
  CUDA_CHECK(cudaMallocAsync(&sorted_queries, query_count * 3 * sizeof(float),
                             compute_stream));
  CUDA_CHECK(cudaMallocAsync(&sorted_grad_outputs, query_count * sizeof(float),
                             compute_stream));

  SceneBounds query_bounds;
  initializeMortonCodes(queries_vec3, queries_morton, query_count,
                        compute_stream, &query_bounds);
  thrust::sequence(compute_stream_policy, queries_to_internal,
                   queries_to_internal + query_count);
  thrust::stable_sort_by_key(compute_stream_policy, queries_morton,
                             queries_morton + query_count, queries_to_internal);
  CUDA_CHECK(cudaFreeAsync(queries_morton, compute_stream));

  CUDA_CHECK(
      cudaStreamWaitEvent(compute_stream, m_tree_construction_finished_event));
  gather_queries_and_grad_outputs_soa(queries, grad_output, queries_to_internal,
                                      sorted_queries, sorted_grad_outputs,
                                      static_cast<uint32_t>(query_count),
                                      compute_stream, m_norm);
  CUDA_CHECK(cudaFreeAsync(queries_to_internal, compute_stream));

  if (beta < 0.F) {
    beta = GeometryTraits<PointNormal>::default_twostage_gradient_beta;
  }
  epsilon = std::max(0.F, epsilon);

  const uint32_t leaf_count = (m_count + LEAF_SIZE - 1) / LEAF_SIZE;
  const auto view = twostage_view();
  ScopedPerPrimEps<PointNormal> eps_buffers(
      view.bvh8_nodes, view.node_parents, view.leaf_parents,
      view.bvh8_leaf_pointers, view.nodes_child_count,
      SoAView<PointNormal>{view.sorted_geometry, view.count}, view.to_internal,
      static_cast<uint32_t>(m_count), leaf_count, view.max_bvh8_nodes,
      view.norm.scale, per_prim_eps, eps_area_scale, compute_stream,
      dipole_kernel);

  float *epsilon_gradients = epsilon_gradient;
  if (per_prim_eps == nullptr) {
    CUDA_CHECK(cudaMallocAsync(&epsilon_gradients, m_count * sizeof(float),
                               compute_stream));
  }
  TwoStageAdjointParams ts{
      .sorted_queries =
          SoAView<Vec3>{.base_ptr = sorted_queries, .stride = query_count},
      .sorted_grad_outputs = sorted_grad_outputs,
      .query_norm = m_norm,
      .query_count = static_cast<uint32_t>(query_count),
      .bvh8_nodes = view.bvh8_nodes,
      .bvh8_leaf_pointers = view.bvh8_leaf_pointers,
      .leaf_aabbs = view.leaf_aabbs,
      .node_parents = view.node_parents,
      .leaf_parents = view.leaf_parents,
      .sorted_geometry = SoAView<PointNormal>{view.sorted_geometry, view.count},
      .sort_indirections = view.to_internal,
      .node_count = view.node_count,
      .geometry_count = static_cast<uint32_t>(m_count),
      .norm = view.norm,
      .gradients = out_gradients,
      .epsilon_gradients = epsilon_gradients,
      .beta = beta,
      .epsilon = epsilon,
      .harm_rank = 5U,
      .harm_rank_n = exact_transpose ? 3U : 5U,
      .per_prim_eps = eps_buffers.config,
      .dipole_kernel = dipole_kernel};
  winding_field_adjoint_twostage_point_normal(ts, m_device, compute_stream);
  if (per_prim_eps == nullptr) {
    reduce_async(epsilon_gradients, epsilon_gradient,
                 static_cast<uint32_t>(m_count), compute_stream);
    CUDA_CHECK(cudaFreeAsync(epsilon_gradients, compute_stream));
  }
  CUDA_CHECK(cudaFreeAsync(sorted_queries, compute_stream));
  CUDA_CHECK(cudaFreeAsync(sorted_grad_outputs, compute_stream));
}

template class WindingFieldImpl<PointNormal>;
template class WindingFieldImpl<Triangle>;
