#include "cuda/__functional/maximum.h"
#include "cuda/std/__functional/operations.h"
#include "geometry.h"
#include "kernels/brute_force.cuh"
#include "kernels/common.cuh"
#include "kernels/mesh.cuh"
#include "scene_normalization.h"
#include "thrust/detail/reduce.inl"
#include "thrust/system/cuda/detail/execution_policy.h"
#include "utils.h"
#include "vec3.h"
#include "winder_brute_force.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <format>
#include <ostream>
#include <stdexcept>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>

auto brute_force_point_normal_impl(const float *points,
                                   const float *scaled_normals,
                                   const float *queries, size_t geometry_count,
                                   const size_t query_count,
                                   float *winding_numbers, float epsilon,
                                   const int device_id, const uint64_t stream,
                                   const bool use_kahan,
                                   const float *per_prim_eps,
                                   float eps_area_scale,
                                   DipoleKernel dipole_kernel) -> void {
  ScopedCudaDevice device_scope{device_id};
  const auto *queries_vec3 = reinterpret_cast<const Vec3 *>(queries);
  const auto *points_vec3 = reinterpret_cast<const Vec3 *>(points);
  const auto *normals_vec3 = reinterpret_cast<const Vec3 *>(scaled_normals);

  cudaEvent_t start, finish;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&finish));

  // convert stream to cuda stream
  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);

  CUDA_CHECK(cudaEventRecord(start, compute_stream));

  epsilon = std::max(0.F, epsilon);
  constexpr float max_dim = 1.F;
  const PerPrimEpsConfig eps_cfg{.prim_eps = per_prim_eps,
                                 .area_scale = std::max(0.F, eps_area_scale)};

  compute_brute_force_point_normal(
      queries_vec3, points_vec3, normals_vec3,
      static_cast<uint32_t>(query_count), static_cast<uint32_t>(geometry_count),
      winding_numbers, epsilon, max_dim, compute_stream, use_kahan, eps_cfg,
      dipole_kernel);

  CUDA_CHECK(cudaEventRecord(finish, compute_stream));
  // free events
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(finish));
}

auto brute_force_mesh_impl(const float *vertices,
                           const uint32_t *triangle_indices,
                           const float *queries, const size_t geometry_count,
                           const size_t vertex_count, const size_t query_count,
                           float *winding_numbers, float epsilon,
                           const int device_id, const uint64_t stream,
                           const bool use_kahan, const float *per_prim_eps,
                           float eps_area_scale) -> void {
  if (geometry_count == 0) {
    return;
  }
  ScopedCudaDevice device_scope{device_id};

  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);
  auto compute_stream_policy = thrust::cuda::par.on(compute_stream);

  // Verify that index range does not exceed vertex size
  uint32_t max_index = thrust::reduce(compute_stream_policy, triangle_indices,
                                      triangle_indices + 3 * geometry_count, 0,
                                      cuda::maximum<uint32_t>());
  if (max_index >= vertex_count) {
    throw std::runtime_error(
        std::format("The triangle indices are not allowed to exceed the number "
                    "of vertices. Vertex count is {}, max index is {}.",
                    vertex_count, max_index));
  }
  // Create temporary triangles from indices
  float *triangles;
  CUDA_CHECK(cudaMallocAsync(&triangles, geometry_count * sizeof(Triangle),
                             compute_stream));

  gather_triangles(vertices, triangle_indices,
                   static_cast<uint32_t>(geometry_count), triangles,
                   compute_stream);

  // use regular triangle computation
  brute_force_triangle_impl(triangles, queries, geometry_count, query_count,
                            winding_numbers, epsilon, device_id, stream,
                            use_kahan, per_prim_eps, eps_area_scale);
  // release temporary triangle array
  CUDA_CHECK(cudaFreeAsync(triangles, compute_stream));
}

auto brute_force_triangle_impl(const float *triangles_float,
                               const float *queries, size_t geometry_count,
                               size_t query_count, float *winding_numbers,
                               float epsilon, int device_id, uint64_t stream,
                               const bool use_kahan, const float *per_prim_eps,
                               float eps_area_scale) -> void {
  ScopedCudaDevice device_scope{device_id};
  const auto *queries_vec3 = reinterpret_cast<const Vec3 *>(queries);
  const auto *triangles = reinterpret_cast<const Triangle *>(triangles_float);

  cudaEvent_t start, finish;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&finish));

  // convert stream to cuda stream
  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);

  CUDA_CHECK(cudaEventRecord(start, compute_stream));
  epsilon = std::max(0.F, epsilon);
  constexpr float max_dim = 1.F;
  const PerPrimEpsConfig eps_cfg{.prim_eps = per_prim_eps,
                                 .area_scale = std::max(0.F, eps_area_scale)};

  compute_brute_force_triangle(
      queries_vec3, triangles, static_cast<uint32_t>(query_count),
      static_cast<uint32_t>(geometry_count), winding_numbers, epsilon, max_dim,
      compute_stream, use_kahan, eps_cfg);

  CUDA_CHECK(cudaEventRecord(finish, compute_stream));
  // free events
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(finish));
}

////////////////////////////////// FORWARD WITH PAYLOAD //////////////
auto brute_force_point_normal_payload_impl(
    const float *points, const float *scaled_normals, const float *payload,
    const float *queries, size_t geometry_count, size_t query_count,
    size_t payload_size, float *out_payload, float epsilon, int device_id,
    uint64_t stream, const bool use_kahan, const float *per_prim_eps,
    float eps_area_scale, DipoleKernel dipole_kernel) -> void {
  ScopedCudaDevice device_scope{device_id};
  const auto *queries_vec3 = reinterpret_cast<const Vec3 *>(queries);
  const auto *points_vec3 = reinterpret_cast<const Vec3 *>(points);
  const auto *normals_vec3 = reinterpret_cast<const Vec3 *>(scaled_normals);

  cudaEvent_t start, finish;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&finish));

  // convert stream to cuda stream
  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);

  CUDA_CHECK(cudaEventRecord(start, compute_stream));

  epsilon = std::max(0.F, epsilon);
  constexpr float max_dim = 1.F;
  const PerPrimEpsConfig eps_cfg{.prim_eps = per_prim_eps,
                                 .area_scale = std::max(0.F, eps_area_scale)};

  compute_brute_force_point_normal_with_payload(
      queries_vec3, points_vec3, normals_vec3, payload,
      static_cast<uint32_t>(query_count), static_cast<uint32_t>(geometry_count),
      static_cast<uint32_t>(payload_size), out_payload, epsilon, max_dim,
      compute_stream, use_kahan, /*use_vectorized_loads=*/false, eps_cfg,
      dipole_kernel);

  CUDA_CHECK(cudaEventRecord(finish, compute_stream));
  // free events
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(finish));
}

auto brute_force_mesh_payload_impl(const float *vertices,
                                   const uint32_t *triangle_indices,
                                   const float *payload, const float *queries,
                                   size_t geometry_count, size_t vertex_count,
                                   size_t query_count, size_t payload_size,
                                   float *out_payload, float epsilon,
                                   int device_id, uint64_t stream,
                                   const bool use_kahan,
                                   const float *per_prim_eps,
                                   float eps_area_scale) -> void {
  if (geometry_count == 0) {
    return;
  }
  ScopedCudaDevice device_scope{device_id};

  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);
  auto compute_stream_policy = thrust::cuda::par.on(compute_stream);

  // Verify that index range does not exceed vertex size
  uint32_t max_index = thrust::reduce(compute_stream_policy, triangle_indices,
                                      triangle_indices + 3 * geometry_count, 0,
                                      cuda::maximum<uint32_t>());
  if (max_index >= vertex_count) {
    throw std::runtime_error(
        std::format("The triangle indices are not allowed to exceed the number "
                    "of vertices. Vertex count is {}, max index is {}.",
                    vertex_count, max_index));
  }
  // Create temporary triangles from indices
  float *triangles;
  CUDA_CHECK(cudaMallocAsync(&triangles, geometry_count * sizeof(Triangle),
                             compute_stream));

  gather_triangles(vertices, triangle_indices,
                   static_cast<uint32_t>(geometry_count), triangles,
                   compute_stream);

  // use regular triangle computation
  brute_force_payload_field_triangle_impl(
      triangles, payload, queries, geometry_count, query_count, payload_size,
      out_payload, epsilon, device_id, stream, use_kahan, per_prim_eps,
      eps_area_scale);
  // release temporary triangle array
  CUDA_CHECK(cudaFreeAsync(triangles, compute_stream));
}

auto brute_force_payload_field_triangle_impl(
    const float *triangles_float, const float *payload, const float *queries,
    size_t geometry_count, size_t query_count, size_t payload_size,
    float *out_payload, float epsilon, int device_id, uint64_t stream,
    const bool use_kahan, const float *per_prim_eps, float eps_area_scale)
    -> void {
  ScopedCudaDevice device_scope{device_id};
  const auto *queries_vec3 = reinterpret_cast<const Vec3 *>(queries);
  const auto *triangles = reinterpret_cast<const Triangle *>(triangles_float);

  cudaEvent_t start, finish;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&finish));

  // convert stream to cuda stream
  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);

  CUDA_CHECK(cudaEventRecord(start, compute_stream));
  epsilon = std::max(0.F, epsilon);
  constexpr float max_dim = 1.F;
  const PerPrimEpsConfig eps_cfg{.prim_eps = per_prim_eps,
                                 .area_scale = std::max(0.F, eps_area_scale)};

  compute_brute_force_triangle_with_payload(
      queries_vec3, triangles, payload, static_cast<uint32_t>(query_count),
      static_cast<uint32_t>(geometry_count),
      static_cast<uint32_t>(payload_size), out_payload, epsilon, max_dim,
      compute_stream, use_kahan, /*use_vectorized_loads=*/false, eps_cfg);

  CUDA_CHECK(cudaEventRecord(finish, compute_stream));
  // free events
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(finish));
}

auto brute_force_winding_number_gradients_wrt_point_normal_impl(
    const float *grad_output, const float *points, const float *scaled_normals,
    const float *queries, const size_t geometry_count, const size_t query_count,
    float *gradients, float *epsilon_gradient, float epsilon,
    const int device_id, const uint64_t stream, const bool use_kahan,
    const bool compute_geometry, const float *per_prim_eps,
    float eps_area_scale, DipoleKernel dipole_kernel) -> void {
  ScopedCudaDevice device_scope{device_id};

  const Vec3 *points_vec3 = reinterpret_cast<const Vec3 *>(points);
  const Vec3 *scaled_normals_vec3 =
      reinterpret_cast<const Vec3 *>(scaled_normals);
  const Vec3 *queries_vec3 = reinterpret_cast<const Vec3 *>(queries);

  cudaEvent_t start, finish;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&finish));

  // convert stream to cuda stream
  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);

  epsilon = std::max(0.F, epsilon);
  constexpr float max_dim = 1.F;
  const PerPrimEpsConfig eps_cfg{.prim_eps = per_prim_eps,
                                 .area_scale = std::max(0.F, eps_area_scale)};

  CUDA_CHECK(cudaEventRecord(start, compute_stream));

  if (per_prim_eps != nullptr) {
    compute_brute_force_winding_number_grad_wrt_geometry_point_normals(
        grad_output, points_vec3, scaled_normals_vec3, queries_vec3,
        (uint32_t)geometry_count, (uint32_t)query_count, gradients,
        epsilon_gradient, epsilon, max_dim, compute_stream, use_kahan,
        compute_geometry, eps_cfg, dipole_kernel);
  } else {
    float *epsilon_gradients;
    CUDA_CHECK(cudaMallocAsync(&epsilon_gradients,
                               geometry_count * sizeof(float), compute_stream));

    compute_brute_force_winding_number_grad_wrt_geometry_point_normals(
        grad_output, points_vec3, scaled_normals_vec3, queries_vec3,
        (uint32_t)geometry_count, (uint32_t)query_count, gradients,
        epsilon_gradients, epsilon, max_dim, compute_stream, use_kahan,
        compute_geometry, eps_cfg, dipole_kernel);
    // reduce epsilon gradients
    reduce_async(epsilon_gradients, epsilon_gradient, geometry_count,
                 compute_stream);
    CUDA_CHECK(cudaFreeAsync(epsilon_gradients, compute_stream));
  }

  CUDA_CHECK(cudaEventRecord(finish, compute_stream));
  // free events
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(finish));
}

auto brute_force_winding_number_gradients_wrt_queries_point_normal_impl(
    const float *grad_output, const float *points, const float *scaled_normals,
    const float *queries, const size_t geometry_count, const size_t query_count,
    float *query_gradients, float epsilon, const int device_id,
    const uint64_t stream, const bool use_kahan, const float *per_prim_eps,
    float eps_area_scale, DipoleKernel dipole_kernel) -> void {

  ScopedCudaDevice device_scope{device_id};

  const Vec3 *points_vec3 = reinterpret_cast<const Vec3 *>(points);
  const Vec3 *scaled_normals_vec3 =
      reinterpret_cast<const Vec3 *>(scaled_normals);
  const Vec3 *queries_vec3 = reinterpret_cast<const Vec3 *>(queries);

  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);

  epsilon = std::max(0.F, epsilon);
  constexpr float max_dim = 1.F;
  const PerPrimEpsConfig eps_cfg{.prim_eps = per_prim_eps,
                                 .area_scale = std::max(0.F, eps_area_scale)};

  compute_brute_force_winding_number_grad_wrt_queries_point_normals(
      grad_output, points_vec3, scaled_normals_vec3, queries_vec3,
      (uint32_t)geometry_count, (uint32_t)query_count, query_gradients, epsilon,
      max_dim, compute_stream, use_kahan, eps_cfg, dipole_kernel);
}

auto brute_force_winding_number_gradients_wrt_triangle_impl(
    const float *grad_output, const float *triangles_float,
    const float *queries, const size_t geometry_count, const size_t query_count,
    float *gradients, float *epsilon_gradient, float epsilon,
    const int device_id, const uint64_t stream, const bool use_kahan,
    const bool compute_geometry, const float *per_prim_eps,
    float eps_area_scale) -> void {

  const Vec3 *queries_vec3 = reinterpret_cast<const Vec3 *>(queries);
  const auto *triangles = reinterpret_cast<const Triangle *>(triangles_float);
  ScopedCudaDevice device_scope{device_id};

  cudaEvent_t start, finish;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&finish));

  // convert stream to cuda stream
  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);

  CUDA_CHECK(cudaEventRecord(start, compute_stream));

  epsilon = std::max(0.F, epsilon);
  constexpr float max_dim = 1.F;
  const PerPrimEpsConfig eps_cfg{.prim_eps = per_prim_eps,
                                 .area_scale = std::max(0.F, eps_area_scale)};

  if (per_prim_eps != nullptr) {
    compute_brute_force_winding_number_grad_wrt_geometry_triangles(
        grad_output, triangles, queries_vec3, (uint32_t)geometry_count,
        (uint32_t)query_count, gradients, epsilon_gradient, epsilon, max_dim,
        compute_stream, use_kahan, compute_geometry, eps_cfg);
  } else {
    float *epsilon_gradients;
    CUDA_CHECK(cudaMallocAsync(&epsilon_gradients,
                               geometry_count * sizeof(float), compute_stream));
    compute_brute_force_winding_number_grad_wrt_geometry_triangles(
        grad_output, triangles, queries_vec3, (uint32_t)geometry_count,
        (uint32_t)query_count, gradients, epsilon_gradients, epsilon, max_dim,
        compute_stream, use_kahan, compute_geometry, eps_cfg);
    // reduce epsilon gradients
    reduce_async(epsilon_gradients, epsilon_gradient, geometry_count,
                 compute_stream);
    CUDA_CHECK(cudaFreeAsync(epsilon_gradients, compute_stream));
  }

  CUDA_CHECK(cudaEventRecord(finish, compute_stream));
  // free events
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(finish));
}

auto brute_force_winding_number_gradients_wrt_queries_triangle_impl(
    const float *grad_output, const float *triangles_float,
    const float *queries, const size_t geometry_count, const size_t query_count,
    float *query_gradients, float epsilon, const int device_id,
    const uint64_t stream, const bool use_kahan, const float *per_prim_eps,
    float eps_area_scale) -> void {

  ScopedCudaDevice device_scope{device_id};

  const Vec3 *queries_vec3 = reinterpret_cast<const Vec3 *>(queries);
  const auto *triangles = reinterpret_cast<const Triangle *>(triangles_float);

  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);

  epsilon = std::max(0.F, epsilon);
  constexpr float max_dim = 1.F;
  const PerPrimEpsConfig eps_cfg{.prim_eps = per_prim_eps,
                                 .area_scale = std::max(0.F, eps_area_scale)};

  compute_brute_force_winding_number_grad_wrt_queries_triangles(
      grad_output, triangles, queries_vec3,
      static_cast<uint32_t>(geometry_count), static_cast<uint32_t>(query_count),
      query_gradients, epsilon, max_dim, compute_stream, use_kahan, eps_cfg);
}

auto brute_force_winding_number_gradients_wrt_mesh_impl(
    const float *grad_output, const float *vertices,
    const uint32_t *triangle_indices, const float *queries,
    const size_t geometry_count, const size_t query_count,
    const size_t vertex_count, float *vertice_grads, float *epsilon_gradient,
    float epsilon, const int device_id, const uint64_t stream,
    const bool use_kahan, const bool compute_geometry,
    const float *per_prim_eps, float eps_area_scale) -> void {

  if (geometry_count == 0) {
    return;
  }

  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);
  auto compute_stream_policy = thrust::cuda::par.on(compute_stream);

  // Verify that index range does not exceed vertex size
  uint32_t max_index = thrust::reduce(compute_stream_policy, triangle_indices,
                                      triangle_indices + 3 * geometry_count, 0,
                                      cuda::maximum<uint32_t>());
  if (max_index >= vertex_count) {
    throw std::runtime_error(
        std::format("The triangle indices are not allowed to exceed the number "
                    "of vertices. Vertex count is {}, max index is {}.",
                    vertex_count, max_index));
  }
  // Create temporary triangles from indices
  float *triangles;
  CUDA_CHECK(cudaMallocAsync(&triangles, geometry_count * sizeof(Triangle),
                             compute_stream));

  gather_triangles(vertices, triangle_indices,
                   static_cast<uint32_t>(geometry_count), triangles,
                   compute_stream);

  if (compute_geometry) {
    float *triangle_gradients;
    CUDA_CHECK(cudaMallocAsync(&triangle_gradients,
                               geometry_count * sizeof(Triangle),
                               compute_stream));

    // use regular triangle computation
    brute_force_winding_number_gradients_wrt_triangle_impl(
        grad_output, triangles, queries, geometry_count, query_count,
        triangle_gradients, epsilon_gradient, epsilon, device_id, stream,
        use_kahan, true, per_prim_eps, eps_area_scale);
    // release temporary triangle array
    CUDA_CHECK(cudaFreeAsync(triangles, compute_stream));

    CUDA_CHECK(cudaMemsetAsync(
        vertice_grads, 0, vertex_count * 3 * sizeof(float), compute_stream));
    accumulate_vertice_gradients(triangle_gradients, triangle_indices,
                                 static_cast<uint32_t>(geometry_count),
                                 vertice_grads, compute_stream);
    CUDA_CHECK(cudaFreeAsync(triangle_gradients, compute_stream));
  } else {
    brute_force_winding_number_gradients_wrt_triangle_impl(
        grad_output, triangles, queries, geometry_count, query_count, nullptr,
        epsilon_gradient, epsilon, device_id, stream, use_kahan, false,
        per_prim_eps, eps_area_scale);
    CUDA_CHECK(cudaFreeAsync(triangles, compute_stream));
  }
}

auto brute_force_winding_number_gradients_wrt_queries_mesh_impl(
    const float *grad_output, const float *vertices,
    const uint32_t *triangle_indices, const float *queries,
    const size_t geometry_count, const size_t query_count,
    const size_t vertex_count, float *query_gradients, float epsilon,
    const int device_id, const uint64_t stream, const bool use_kahan,
    const float *per_prim_eps, float eps_area_scale) -> void {
  if (geometry_count == 0) {
    return;
  }

  ScopedCudaDevice device_scope{device_id};
  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);

  // Index bounds check (same as the primitive-gradient mesh path).
  auto compute_stream_policy = thrust::cuda::par.on(compute_stream);
  uint32_t max_index = thrust::reduce(compute_stream_policy, triangle_indices,
                                      triangle_indices + 3 * geometry_count, 0,
                                      cuda::maximum<uint32_t>());
  if (max_index >= vertex_count) {
    throw std::runtime_error(std::format(
        "The triangle indices are not allowed to exceed the number of "
        "vertices. Vertex count is {}, max index is {}.",
        vertex_count, max_index));
  }

  // Gather triangles
  float *triangles;
  CUDA_CHECK(cudaMallocAsync(&triangles, geometry_count * sizeof(Triangle),
                             compute_stream));
  gather_triangles(vertices, triangle_indices,
                   static_cast<uint32_t>(geometry_count), triangles,
                   compute_stream);

  // Delegate to the triangle-soup query gradient
  brute_force_winding_number_gradients_wrt_queries_triangle_impl(
      grad_output, triangles, queries, geometry_count, query_count,
      query_gradients, epsilon, device_id, stream, use_kahan, per_prim_eps,
      eps_area_scale);

  CUDA_CHECK(cudaFreeAsync(triangles, compute_stream));
}

////////////////////////////////// PAYLOAD GRADIENT //////////////

auto brute_force_payload_field_grad_wrt_payload_point_normal_impl(
    const float *grad_output, const float *points, const float *scaled_normals,
    const float *queries, const size_t geometry_count, const size_t query_count,
    const size_t payload_size, float *out_grad, float epsilon,
    const int device_id, const uint64_t stream, const bool use_kahan,
    const float *per_prim_eps, float eps_area_scale,
    DipoleKernel dipole_kernel) -> void {
  ScopedCudaDevice device_scope{device_id};
  const auto *queries_vec3 = reinterpret_cast<const Vec3 *>(queries);
  const auto *points_vec3 = reinterpret_cast<const Vec3 *>(points);
  const auto *normals_vec3 = reinterpret_cast<const Vec3 *>(scaled_normals);

  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);

  epsilon = std::max(0.F, epsilon);
  constexpr float max_dim = 1.F;
  const PerPrimEpsConfig eps_cfg{.prim_eps = per_prim_eps,
                                 .area_scale = std::max(0.F, eps_area_scale)};

  compute_brute_force_payload_field_grad_wrt_payload_point_normal(
      queries_vec3, points_vec3, normals_vec3, grad_output,
      static_cast<uint32_t>(query_count), static_cast<uint32_t>(geometry_count),
      static_cast<uint32_t>(payload_size), out_grad, epsilon, max_dim,
      compute_stream, use_kahan,
      /*use_vectorized_loads=*/false, eps_cfg, dipole_kernel);
}

auto brute_force_payload_field_grad_wrt_payload_mesh_impl(
    const float *grad_output, const float *vertices,
    const uint32_t *triangle_indices, const float *queries,
    const size_t geometry_count, const size_t vertex_count,
    const size_t query_count, const size_t payload_size, float *out_grad,
    float epsilon, const int device_id, const uint64_t stream,
    const bool use_kahan, const float *per_prim_eps, float eps_area_scale)
    -> void {
  if (geometry_count == 0) {
    return;
  }
  ScopedCudaDevice device_scope{device_id};

  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);
  auto compute_stream_policy = thrust::cuda::par.on(compute_stream);

  uint32_t max_index = thrust::reduce(compute_stream_policy, triangle_indices,
                                      triangle_indices + 3 * geometry_count, 0,
                                      cuda::maximum<uint32_t>());
  if (max_index >= vertex_count) {
    throw std::runtime_error(
        std::format("The triangle indices are not allowed to exceed the number "
                    "of vertices. Vertex count is {}, max index is {}.",
                    vertex_count, max_index));
  }

  float *triangles;
  CUDA_CHECK(cudaMallocAsync(&triangles, geometry_count * sizeof(Triangle),
                             compute_stream));
  gather_triangles(vertices, triangle_indices,
                   static_cast<uint32_t>(geometry_count), triangles,
                   compute_stream);

  brute_force_payload_field_grad_wrt_payload_triangle_impl(
      grad_output, triangles, queries, geometry_count, query_count,
      payload_size, out_grad, epsilon, device_id, stream, use_kahan,
      per_prim_eps, eps_area_scale);

  CUDA_CHECK(cudaFreeAsync(triangles, compute_stream));
}

auto brute_force_payload_field_grad_wrt_payload_triangle_impl(
    const float *grad_output, const float *triangles_float,
    const float *queries, const size_t geometry_count, const size_t query_count,
    const size_t payload_size, float *out_grad, float epsilon,
    const int device_id, const uint64_t stream, const bool use_kahan,
    const float *per_prim_eps, float eps_area_scale) -> void {
  ScopedCudaDevice device_scope{device_id};
  const auto *queries_vec3 = reinterpret_cast<const Vec3 *>(queries);
  const auto *triangles = reinterpret_cast<const Triangle *>(triangles_float);

  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);

  epsilon = std::max(0.F, epsilon);
  constexpr float max_dim = 1.F;
  const PerPrimEpsConfig eps_cfg{.prim_eps = per_prim_eps,
                                 .area_scale = std::max(0.F, eps_area_scale)};

  compute_brute_force_payload_field_grad_wrt_payload_triangle(
      queries_vec3, triangles, grad_output, static_cast<uint32_t>(query_count),
      static_cast<uint32_t>(geometry_count),
      static_cast<uint32_t>(payload_size), out_grad, epsilon, max_dim,
      compute_stream, use_kahan,
      /*use_vectorized_loads=*/false, eps_cfg);
}

////////////////////////////////// GEOMETRY GRADIENT WITH PAYLOAD //////////

auto brute_force_payload_field_grad_wrt_point_normal_impl(
    const float *grad_output, const float *points, const float *scaled_normals,
    const float *payload, const float *queries, const size_t geometry_count,
    const size_t query_count, const size_t payload_size, float *gradients,
    float *epsilon_gradient, float epsilon, const int device_id,
    const uint64_t stream, const bool use_kahan, const float *per_prim_eps,
    float eps_area_scale, DipoleKernel dipole_kernel) -> void {
  ScopedCudaDevice device_scope{device_id};

  const Vec3 *points_vec3 = reinterpret_cast<const Vec3 *>(points);
  const Vec3 *normals_vec3 = reinterpret_cast<const Vec3 *>(scaled_normals);
  const Vec3 *queries_vec3 = reinterpret_cast<const Vec3 *>(queries);

  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);

  epsilon = std::max(0.F, epsilon);
  constexpr float max_dim = 1.F;
  const PerPrimEpsConfig eps_cfg{.prim_eps = per_prim_eps,
                                 .area_scale = std::max(0.F, eps_area_scale)};

  if (per_prim_eps != nullptr) {
    compute_brute_force_geometry_gradients_with_payload_point_normal(
        grad_output, points_vec3, normals_vec3, payload, queries_vec3,
        static_cast<uint32_t>(geometry_count),
        static_cast<uint32_t>(query_count), static_cast<uint32_t>(payload_size),
        gradients, epsilon_gradient, epsilon, max_dim, compute_stream,
        use_kahan, eps_cfg, dipole_kernel);
  } else {
    float *epsilon_gradients;
    CUDA_CHECK(cudaMallocAsync(&epsilon_gradients,
                               geometry_count * sizeof(float), compute_stream));

    compute_brute_force_geometry_gradients_with_payload_point_normal(
        grad_output, points_vec3, normals_vec3, payload, queries_vec3,
        static_cast<uint32_t>(geometry_count),
        static_cast<uint32_t>(query_count), static_cast<uint32_t>(payload_size),
        gradients, epsilon_gradients, epsilon, max_dim, compute_stream,
        use_kahan, eps_cfg, dipole_kernel);

    reduce_async(epsilon_gradients, epsilon_gradient, geometry_count,
                 compute_stream);
    CUDA_CHECK(cudaFreeAsync(epsilon_gradients, compute_stream));
  }
}

auto brute_force_payload_field_grad_wrt_mesh_impl(
    const float *grad_output, const float *vertices,
    const uint32_t *triangle_indices, const float *payload,
    const float *queries, const size_t geometry_count, const size_t query_count,
    const size_t vertex_count, const size_t payload_size, float *vertice_grads,
    float *epsilon_gradient, float epsilon, const int device_id,
    const uint64_t stream, const bool use_kahan, const float *per_prim_eps,
    float eps_area_scale) -> void {
  if (geometry_count == 0) {
    return;
  }
  ScopedCudaDevice device_scope{device_id};

  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);
  auto compute_stream_policy = thrust::cuda::par.on(compute_stream);

  uint32_t max_index = thrust::reduce(compute_stream_policy, triangle_indices,
                                      triangle_indices + 3 * geometry_count, 0,
                                      cuda::maximum<uint32_t>());
  if (max_index >= vertex_count) {
    throw std::runtime_error(
        std::format("The triangle indices are not allowed to exceed the number "
                    "of vertices. Vertex count is {}, max index is {}.",
                    vertex_count, max_index));
  }

  float *triangles;
  CUDA_CHECK(cudaMallocAsync(&triangles, geometry_count * sizeof(Triangle),
                             compute_stream));
  gather_triangles(vertices, triangle_indices,
                   static_cast<uint32_t>(geometry_count), triangles,
                   compute_stream);

  if (vertice_grads == nullptr) {
    // Epsilon-only: skip per-primitive accumulation + output scatter.
    brute_force_payload_field_grad_wrt_triangle_impl(
        grad_output, triangles, payload, queries, geometry_count, query_count,
        payload_size, /*gradients=*/nullptr, epsilon_gradient, epsilon,
        device_id, stream, use_kahan, per_prim_eps, eps_area_scale);
    CUDA_CHECK(cudaFreeAsync(triangles, compute_stream));
    return;
  }

  float *triangle_gradients;
  CUDA_CHECK(cudaMallocAsync(
      &triangle_gradients, geometry_count * sizeof(Triangle), compute_stream));

  brute_force_payload_field_grad_wrt_triangle_impl(
      grad_output, triangles, payload, queries, geometry_count, query_count,
      payload_size, triangle_gradients, epsilon_gradient, epsilon, device_id,
      stream, use_kahan, per_prim_eps, eps_area_scale);

  CUDA_CHECK(cudaFreeAsync(triangles, compute_stream));

  CUDA_CHECK(cudaMemsetAsync(vertice_grads, 0, vertex_count * 3 * sizeof(float),
                             compute_stream));
  accumulate_vertice_gradients(triangle_gradients, triangle_indices,
                               static_cast<uint32_t>(geometry_count),
                               vertice_grads, compute_stream);
  CUDA_CHECK(cudaFreeAsync(triangle_gradients, compute_stream));
}

auto brute_force_payload_field_grad_wrt_triangle_impl(
    const float *grad_output, const float *triangles_float,
    const float *payload, const float *queries, const size_t geometry_count,
    const size_t query_count, const size_t payload_size, float *gradients,
    float *epsilon_gradient, float epsilon, const int device_id,
    const uint64_t stream, const bool use_kahan, const float *per_prim_eps,
    float eps_area_scale) -> void {
  ScopedCudaDevice device_scope{device_id};

  const Vec3 *queries_vec3 = reinterpret_cast<const Vec3 *>(queries);
  const auto *triangles = reinterpret_cast<const Triangle *>(triangles_float);

  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);

  epsilon = std::max(0.F, epsilon);
  constexpr float max_dim = 1.F;
  const PerPrimEpsConfig eps_cfg{.prim_eps = per_prim_eps,
                                 .area_scale = std::max(0.F, eps_area_scale)};

  if (per_prim_eps != nullptr) {
    compute_brute_force_geometry_gradients_with_payload_triangle(
        grad_output, triangles, payload, queries_vec3,
        static_cast<uint32_t>(geometry_count),
        static_cast<uint32_t>(query_count), static_cast<uint32_t>(payload_size),
        gradients, epsilon_gradient, epsilon, max_dim, compute_stream,
        use_kahan, eps_cfg);
  } else {
    float *epsilon_gradients;
    CUDA_CHECK(cudaMallocAsync(&epsilon_gradients,
                               geometry_count * sizeof(float), compute_stream));

    compute_brute_force_geometry_gradients_with_payload_triangle(
        grad_output, triangles, payload, queries_vec3,
        static_cast<uint32_t>(geometry_count),
        static_cast<uint32_t>(query_count), static_cast<uint32_t>(payload_size),
        gradients, epsilon_gradients, epsilon, max_dim, compute_stream,
        use_kahan, eps_cfg);

    reduce_async(epsilon_gradients, epsilon_gradient, geometry_count,
                 compute_stream);
    CUDA_CHECK(cudaFreeAsync(epsilon_gradients, compute_stream));
  }
}

////////////////////////////////// QUERY GRADIENT WITH PAYLOAD //////////////

auto brute_force_payload_field_grad_wrt_queries_point_normal_impl(
    const float *grad_output, const float *points, const float *scaled_normals,
    const float *payload, const float *queries, const size_t geometry_count,
    const size_t query_count, const size_t payload_size, float *query_gradients,
    float epsilon, const int device_id, const uint64_t stream,
    const bool use_kahan, const float *per_prim_eps, float eps_area_scale,
    DipoleKernel dipole_kernel)
    -> void {
  ScopedCudaDevice device_scope{device_id};

  const Vec3 *points_vec3 = reinterpret_cast<const Vec3 *>(points);
  const Vec3 *normals_vec3 = reinterpret_cast<const Vec3 *>(scaled_normals);
  const Vec3 *queries_vec3 = reinterpret_cast<const Vec3 *>(queries);

  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);

  epsilon = std::max(0.F, epsilon);
  constexpr float max_dim = 1.F;
  const PerPrimEpsConfig eps_cfg{.prim_eps = per_prim_eps,
                                 .area_scale = std::max(0.F, eps_area_scale)};

  compute_brute_force_payload_field_grad_wrt_queries_point_normal(
      grad_output, points_vec3, normals_vec3, payload, queries_vec3,
      static_cast<uint32_t>(geometry_count), static_cast<uint32_t>(query_count),
      static_cast<uint32_t>(payload_size), query_gradients, epsilon, max_dim,
      compute_stream, use_kahan, eps_cfg, dipole_kernel);
}

auto brute_force_payload_field_grad_wrt_queries_mesh_impl(
    const float *grad_output, const float *vertices,
    const uint32_t *triangle_indices, const float *payload,
    const float *queries, const size_t geometry_count, const size_t query_count,
    const size_t vertex_count, const size_t payload_size,
    float *query_gradients, float epsilon, const int device_id,
    const uint64_t stream, const bool use_kahan, const float *per_prim_eps,
    float eps_area_scale) -> void {
  if (geometry_count == 0) {
    return;
  }
  ScopedCudaDevice device_scope{device_id};
  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);

  auto compute_stream_policy = thrust::cuda::par.on(compute_stream);
  uint32_t max_index = thrust::reduce(compute_stream_policy, triangle_indices,
                                      triangle_indices + 3 * geometry_count, 0,
                                      cuda::maximum<uint32_t>());
  if (max_index >= vertex_count) {
    throw std::runtime_error(std::format(
        "The triangle indices are not allowed to exceed the number of "
        "vertices. Vertex count is {}, max index is {}.",
        vertex_count, max_index));
  }

  float *triangles;
  CUDA_CHECK(cudaMallocAsync(&triangles, geometry_count * sizeof(Triangle),
                             compute_stream));
  gather_triangles(vertices, triangle_indices,
                   static_cast<uint32_t>(geometry_count), triangles,
                   compute_stream);

  brute_force_payload_field_grad_wrt_queries_triangle_impl(
      grad_output, triangles, payload, queries, geometry_count, query_count,
      payload_size, query_gradients, epsilon, device_id, stream, use_kahan,
      per_prim_eps, eps_area_scale);

  CUDA_CHECK(cudaFreeAsync(triangles, compute_stream));
}

auto brute_force_payload_field_grad_wrt_queries_triangle_impl(
    const float *grad_output, const float *triangles_float,
    const float *payload, const float *queries, const size_t geometry_count,
    const size_t query_count, const size_t payload_size, float *query_gradients,
    float epsilon, const int device_id, const uint64_t stream,
    const bool use_kahan, const float *per_prim_eps, float eps_area_scale)
    -> void {
  ScopedCudaDevice device_scope{device_id};

  const Vec3 *queries_vec3 = reinterpret_cast<const Vec3 *>(queries);
  const auto *triangles = reinterpret_cast<const Triangle *>(triangles_float);

  cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(stream);

  epsilon = std::max(0.F, epsilon);
  constexpr float max_dim = 1.F;
  const PerPrimEpsConfig eps_cfg{.prim_eps = per_prim_eps,
                                 .area_scale = std::max(0.F, eps_area_scale)};

  compute_brute_force_payload_field_grad_wrt_queries_triangle(
      grad_output, triangles, payload, queries_vec3,
      static_cast<uint32_t>(geometry_count), static_cast<uint32_t>(query_count),
      static_cast<uint32_t>(payload_size), query_gradients, epsilon, max_dim,
      compute_stream, use_kahan, eps_cfg);
}
