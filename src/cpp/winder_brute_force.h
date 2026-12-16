#pragma once

#include "geometry.h"
#include <cstddef>
#include <cstdint>

auto brute_force_point_normal_impl(const float *points,
                                   const float *scaled_normals,
                                   const float *queries, size_t geometry_count,
                                   size_t query_count,
                                   float *out_winding_numbers, float epsilon,
                                   int device_id, uint64_t stream = 0,
                                   bool use_kahan = true,
                                   const float *per_prim_eps = nullptr,
                                   float eps_area_scale = 0.F,
                                   DipoleKernel dipole_kernel =
                                       DipoleKernel::Gaussian) -> void;

auto brute_force_mesh_impl(const float *vertices,
                           const uint32_t *triangle_indices,
                           const float *queries, size_t geometry_count,
                           size_t vertex_count, size_t query_count,
                           float *out_winding_numbers, float epsilon,
                           int device_id, uint64_t stream = 0,
                           bool use_kahan = true,
                           const float *per_prim_eps = nullptr,
                           float eps_area_scale = 0.F) -> void;

auto brute_force_triangle_impl(const float *triangles, const float *queries,
                               size_t geometry_count, size_t query_count,
                               float *out_winding_numbers, float epsilon,
                               int device_id, uint64_t stream = 0,
                               bool use_kahan = true,
                               const float *per_prim_eps = nullptr,
                               float eps_area_scale = 0.F) -> void;

auto brute_force_point_normal_payload_impl(
    const float *points, const float *scaled_normals, const float *payload,
    const float *queries, size_t geometry_count, size_t query_count,
    size_t payload_size, float *out_payload, float epsilon, int device_id,
    uint64_t stream = 0, bool use_kahan = false,
    const float *per_prim_eps = nullptr, float eps_area_scale = 0.F,
    DipoleKernel dipole_kernel = DipoleKernel::Gaussian) -> void;

auto brute_force_mesh_payload_impl(const float *vertices,
                                   const uint32_t *triangle_indices,
                                   const float *payload, const float *queries,
                                   size_t geometry_count, size_t vertex_count,
                                   size_t query_count, size_t payload_size,
                                   float *out_payload, float epsilon,
                                   int device_id, uint64_t stream = 0,
                                   bool use_kahan = false,
                                   const float *per_prim_eps = nullptr,
                                   float eps_area_scale = 0.F) -> void;

auto brute_force_payload_field_triangle_impl(
    const float *triangles, const float *payload, const float *queries,
    size_t geometry_count, size_t query_count, size_t payload_size,
    float *out_payload, float epsilon, int device_id, uint64_t stream = 0,
    bool use_kahan = false, const float *per_prim_eps = nullptr,
    float eps_area_scale = 0.F) -> void;

auto brute_force_winding_number_gradients_wrt_point_normal_impl(
    const float *grad_output, const float *points, const float *scaled_normals,
    const float *queries, size_t geometry_count, size_t query_count,
    float *output_gradients, float *epsilon_gradient, float epsilon,
    int device_id, uint64_t stream = 0, bool use_kahan = false,
    bool compute_geometry = true, const float *per_prim_eps = nullptr,
    float eps_area_scale = 0.F,
    DipoleKernel dipole_kernel = DipoleKernel::Gaussian) -> void;

auto brute_force_winding_number_gradients_wrt_queries_point_normal_impl(
    const float *grad_output, const float *points, const float *scaled_normals,
    const float *queries, size_t geometry_count, size_t query_count,
    float *query_gradients, float epsilon, int device_id, uint64_t stream,
    bool use_kahan = true, const float *per_prim_eps = nullptr,
    float eps_area_scale = 0.F,
    DipoleKernel dipole_kernel = DipoleKernel::Gaussian) -> void;

auto brute_force_winding_number_gradients_wrt_mesh_impl(
    const float *grad_output, const float *vertices,
    const uint32_t *triangle_indices, const float *queries,
    size_t geometry_count, size_t query_count, size_t vertex_count,
    float *output_gradients, float *epsilon_gradient, float epsilon,
    int device_id, uint64_t stream = 0, bool use_kahan = false,
    bool compute_geometry = true, const float *per_prim_eps = nullptr,
    float eps_area_scale = 0.F) -> void;
auto brute_force_winding_number_gradients_wrt_queries_mesh_impl(
    const float *grad_output, const float *vertices,
    const uint32_t *triangle_indices, const float *queries,
    size_t geometry_count, size_t query_count, size_t vertex_count,
    float *query_gradients, float epsilon, int device_id, uint64_t stream,
    bool use_kahan = true, const float *per_prim_eps = nullptr,
    float eps_area_scale = 0.F) -> void;

auto brute_force_winding_number_gradients_wrt_triangle_impl(
    const float *grad_output, const float *triangles, const float *queries,
    size_t geometry_count, size_t query_count, float *output_gradients,
    float *epsilon_gradient, float epsilon, int device_id, uint64_t stream = 0,
    bool use_kahan = false, bool compute_geometry = true,
    const float *per_prim_eps = nullptr, float eps_area_scale = 0.F) -> void;

auto brute_force_winding_number_gradients_wrt_queries_triangle_impl(
    const float *grad_output, const float *triangles_float,
    const float *queries, size_t geometry_count, size_t query_count,
    float *query_gradients, float epsilon, int device_id, uint64_t stream,
    bool use_kahan = true, const float *per_prim_eps = nullptr,
    float eps_area_scale = 0.F) -> void;

// Payload gradients ∂L/∂v_i
auto brute_force_payload_field_grad_wrt_payload_point_normal_impl(
    const float *grad_output, const float *points, const float *scaled_normals,
    const float *queries, size_t geometry_count, size_t query_count,
    size_t payload_size, float *out_grad, float epsilon, int device_id,
    uint64_t stream, bool use_kahan, const float *per_prim_eps = nullptr,
    float eps_area_scale = 0.F,
    DipoleKernel dipole_kernel = DipoleKernel::Gaussian) -> void;

auto brute_force_payload_field_grad_wrt_payload_mesh_impl(
    const float *grad_output, const float *vertices,
    const uint32_t *triangle_indices, const float *queries,
    size_t geometry_count, size_t vertex_count, size_t query_count,
    size_t payload_size, float *out_grad, float epsilon, int device_id,
    uint64_t stream, bool use_kahan, const float *per_prim_eps = nullptr,
    float eps_area_scale = 0.F) -> void;

auto brute_force_payload_field_grad_wrt_payload_triangle_impl(
    const float *grad_output, const float *triangles, const float *queries,
    size_t geometry_count, size_t query_count, size_t payload_size,
    float *out_grad, float epsilon, int device_id, uint64_t stream,
    bool use_kahan, const float *per_prim_eps = nullptr,
    float eps_area_scale = 0.F) -> void;

// Geometry gradients with payload
auto brute_force_payload_field_grad_wrt_point_normal_impl(
    const float *grad_output, const float *points, const float *scaled_normals,
    const float *payload, const float *queries, size_t geometry_count,
    size_t query_count, size_t payload_size, float *gradients,
    float *epsilon_gradient, float epsilon, int device_id, uint64_t stream,
    bool use_kahan, const float *per_prim_eps = nullptr,
    float eps_area_scale = 0.F,
    DipoleKernel dipole_kernel = DipoleKernel::Gaussian) -> void;

auto brute_force_payload_field_grad_wrt_mesh_impl(
    const float *grad_output, const float *vertices,
    const uint32_t *triangle_indices, const float *payload,
    const float *queries, size_t geometry_count, size_t query_count,
    size_t vertex_count, size_t payload_size, float *vertice_grads,
    float *epsilon_gradient, float epsilon, int device_id, uint64_t stream,
    bool use_kahan, const float *per_prim_eps = nullptr,
    float eps_area_scale = 0.F) -> void;

auto brute_force_payload_field_grad_wrt_triangle_impl(
    const float *grad_output, const float *triangles, const float *payload,
    const float *queries, size_t geometry_count, size_t query_count,
    size_t payload_size, float *gradients, float *epsilon_gradient,
    float epsilon, int device_id, uint64_t stream, bool use_kahan,
    const float *per_prim_eps = nullptr, float eps_area_scale = 0.F) -> void;

// Query gradients with payload
auto brute_force_payload_field_grad_wrt_queries_point_normal_impl(
    const float *grad_output, const float *points, const float *scaled_normals,
    const float *payload, const float *queries, size_t geometry_count,
    size_t query_count, size_t payload_size, float *query_gradients,
    float epsilon, int device_id, uint64_t stream, bool use_kahan,
    const float *per_prim_eps = nullptr, float eps_area_scale = 0.F,
    DipoleKernel dipole_kernel = DipoleKernel::Gaussian) -> void;

auto brute_force_payload_field_grad_wrt_queries_mesh_impl(
    const float *grad_output, const float *vertices,
    const uint32_t *triangle_indices, const float *payload,
    const float *queries, size_t geometry_count, size_t query_count,
    size_t vertex_count, size_t payload_size, float *query_gradients,
    float epsilon, int device_id, uint64_t stream, bool use_kahan,
    const float *per_prim_eps = nullptr, float eps_area_scale = 0.F) -> void;

auto brute_force_payload_field_grad_wrt_queries_triangle_impl(
    const float *grad_output, const float *triangles, const float *payload,
    const float *queries, size_t geometry_count, size_t query_count,
    size_t payload_size, float *query_gradients, float epsilon, int device_id,
    uint64_t stream, bool use_kahan, const float *per_prim_eps = nullptr,
    float eps_area_scale = 0.F) -> void;
