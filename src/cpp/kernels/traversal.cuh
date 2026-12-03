#pragma once
#include "bvh8.h"
#include "geometry.h"
#include "scene_normalization.h"
#include "soa.h"
#include "taylor_coefficients.h"
#include "vec3.h"
#include <cstdint>
#include <driver_types.h>

template <IsGeometry Geometry> struct ComputeWindingNumbersParams {
  const Vec3 *queries;
  const uint32_t *sort_indirections;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const TaylorCoefficientsF16 *node_coefficients;
  const TaylorCoefficientsF16 *leaf_coefficients;
  const AABB *leaf_aabbs;
  const SoAView<Geometry> sorted_geometry;
  uint32_t query_count;
  uint32_t geometry_count;
  float *winding_numbers;
  uint32_t *global_device_counter;
  const float beta;
  const float epsilon;
  const float scene_scale;
  const SceneNormalization norm;
};

template <IsGeometry Geometry> struct ComputeQueryGradientParams {
  const Vec3 *queries;
  const uint32_t *sort_indirections;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const TaylorCoefficientsF16 *node_coefficients;
  const TaylorCoefficientsF16 *leaf_coefficients;
  const AABB *leaf_aabbs;
  const SoAView<Geometry> sorted_geometry;
  uint32_t query_count;
  uint32_t geometry_count;
  const float *grad_output;
  float *out_query_gradients;
  uint32_t *global_device_counter;
  const float beta;
  const float epsilon;
  const float scene_scale;
  const SceneNormalization norm;
};

template <IsGeometry Geometry>
void compute_winding_numbers(
    const ComputeWindingNumbersParams<Geometry> &params, int device_id,
    const cudaStream_t &stream);

template <IsGeometry Geometry>
void query_gradient_traversal(
    const ComputeQueryGradientParams<Geometry> &params, int device_id,
    const cudaStream_t &stream);

struct ComputeGradientsPointNormalParams {
  const Vec3 *points;
  const Vec3 *normals;
  const uint32_t *sort_indirections;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const BackwardTaylorCoefficients *node_coefficients;
  const AABB *leaf_aabbs;
  const SoAView<Vec3> sorted_queries;
  const float *sorted_grad_outputs;
  uint32_t query_count;
  uint32_t geometry_count;
  float *gradients;
  float *epsilon_gradients;
  uint32_t *global_device_counter;
  const float beta;
  const float epsilon;
  const float scene_scale;
  const SceneNormalization norm;
};

void compute_point_normal_gradients(
    const ComputeGradientsPointNormalParams &params, int device_id,
    const cudaStream_t &stream);

struct ComputeGradientsTriangleParams {
  const Triangle *triangles;
  const uint32_t *sort_indirections;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const BackwardTaylorCoefficients *node_coefficients;
  const AABB *leaf_aabbs;
  const SoAView<Vec3> sorted_queries;
  const float *sorted_grad_outputs;
  uint32_t query_count;
  uint32_t geometry_count;
  float *gradients;
  float *epsilon_gradients;
  uint32_t *global_device_counter;
  const float beta;
  const float epsilon;
  const float scene_scale;
  const SceneNormalization norm;
};

void compute_triangle_gradients(const ComputeGradientsTriangleParams &params,
                                int device_id, const cudaStream_t &stream);

template <IsGeometry Geometry, uint32_t D>
struct ComputePayloadWindingNumbersParams {
  const Vec3 *queries;
  const uint32_t *sort_indirections;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const PayloadTaylorCoefficientsF16<D> *node_coefficients;
  const PayloadTaylorCoefficientsF16<D> *leaf_coefficients;
  const AABB *leaf_aabbs;
  SoAView<Geometry> sorted_geometry;
  const float *sorted_payload;
  uint32_t query_count;
  uint32_t geometry_count;
  uint32_t payload_dim_user;
  float *out_payload;
  uint32_t *global_device_counter;
  float beta;
  float epsilon;
  float scene_scale;
  SceneNormalization norm;
};

template <IsGeometry Geometry, uint32_t D>
struct ComputePayloadQueryGradientParams {
  const Vec3 *queries;
  const uint32_t *sort_indirections;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const PayloadTaylorCoefficientsF16<D> *node_coefficients;
  const PayloadTaylorCoefficientsF16<D> *leaf_coefficients;
  const AABB *leaf_aabbs;
  SoAView<Geometry> sorted_geometry;
  const float *sorted_payload;
  uint32_t query_count;
  uint32_t geometry_count;
  uint32_t payload_dim_user;
  const float *grad_output;   // (M, D) adjoint
  float *out_query_gradients; // (M, 3)
  uint32_t *global_device_counter;
  float beta;
  float epsilon;
  float scene_scale;
  SceneNormalization norm;
};

// ===========================================================================
// Backward (gradient) engine for the payload field.
// ===========================================================================

template <uint32_t D> struct ComputePayloadGradientsPointNormalParams {
  const Vec3 *points;
  const Vec3 *normals;
  const uint32_t *sort_indirections;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const BackwardPayloadTaylorCoefficients<D> *leaf_coefficients;
  const BackwardPayloadTaylorCoefficients<D> *node_coefficients;
  const AABB *leaf_aabbs;
  const SoAView<Vec3> sorted_queries;
  const float *sorted_grad_outputs; // (M, D) bucket-strided, sorted
  const float *sorted_payload;      // (N, D) bucket-strided, sorted
  uint32_t query_count;
  uint32_t geometry_count;
  uint32_t payload_dim_user;
  float *gradients;         // (N, 2, 3)
  float *epsilon_gradients; // (N,)
  uint32_t *global_device_counter;
  float beta;
  float epsilon;
  float scene_scale;
  SceneNormalization norm;
};

template <uint32_t D> struct ComputePayloadGradientsTriangleParams {
  const Triangle *triangles;
  const uint32_t *sort_indirections;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const BackwardPayloadTaylorCoefficients<D> *leaf_coefficients;
  const BackwardPayloadTaylorCoefficients<D> *node_coefficients;
  const AABB *leaf_aabbs;
  const SoAView<Vec3> sorted_queries;
  const float *sorted_grad_outputs;
  const float *sorted_payload;
  uint32_t query_count;
  uint32_t geometry_count;
  uint32_t payload_dim_user;
  float *gradients;         // (N, 3, 3)
  float *epsilon_gradients; // (N,)
  uint32_t *global_device_counter;
  float beta;
  float epsilon;
  float scene_scale;
  SceneNormalization norm;
};

template <IsGeometry Geometry, uint32_t D>
void compute_payload_winding_numbers(
    const ComputePayloadWindingNumbersParams<Geometry, D> &params,
    int device_id, cudaStream_t stream, bool use_kahan = false);

template <IsGeometry Geometry, uint32_t D>
void query_gradient_traversal_payload(
    const ComputePayloadQueryGradientParams<Geometry, D> &params, int device_id,
    cudaStream_t stream, bool use_kahan = false);

template <uint32_t D>
void compute_payload_point_normal_gradients(
    const ComputePayloadGradientsPointNormalParams<D> &params, int device_id,
    const cudaStream_t &stream, bool use_kahan);

template <uint32_t D>
void compute_payload_triangle_gradients(
    const ComputePayloadGradientsTriangleParams<D> &params, int device_id,
    const cudaStream_t &stream, bool use_kahan);

// ===========================================================================
// Gradient w.r.t. the payload:  dL/dv_i^d = sum_j w_i(q_j) g_j^d
// ===========================================================================
template <uint32_t D> struct ComputeGradWRTPayloadPointNormalParams {
  const Vec3 *points;
  const Vec3 *normals;
  const uint32_t *sort_indirections;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const BackwardPayloadTaylorCoefficients<D> *leaf_coefficients;
  const BackwardPayloadTaylorCoefficients<D> *node_coefficients;
  const AABB *leaf_aabbs;
  const SoAView<Vec3> sorted_queries;
  const float *sorted_grad_outputs; // (M, D) bucket-strided, sorted
  uint32_t query_count;
  uint32_t geometry_count;
  uint32_t payload_dim_user;
  float *payload_gradients; // (N, payload_dim_user), original geometry order
  uint32_t *global_device_counter;
  float beta;
  float epsilon;
  float scene_scale;
  SceneNormalization norm;
};

template <uint32_t D> struct ComputeGradWRTPayloadTriangleParams {
  const Triangle *triangles;
  const uint32_t *sort_indirections;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const BackwardPayloadTaylorCoefficients<D> *leaf_coefficients;
  const BackwardPayloadTaylorCoefficients<D> *node_coefficients;
  const AABB *leaf_aabbs;
  const SoAView<Vec3> sorted_queries;
  const float *sorted_grad_outputs; // (M, D) bucket-strided, sorted
  uint32_t query_count;
  uint32_t geometry_count;
  uint32_t payload_dim_user;
  float *payload_gradients; // (N, payload_dim_user), original geometry order
  uint32_t *global_device_counter;
  float beta;
  float epsilon;
  float scene_scale;
  SceneNormalization norm;
};


template <uint32_t D>
void compute_gradient_wrt_payload_point_normal(
    const ComputeGradWRTPayloadPointNormalParams<D> &params, int device_id,
    const cudaStream_t &stream, bool use_kahan);
 
template <uint32_t D>
void compute_gradient_wrt_payload_triangle(
    const ComputeGradWRTPayloadTriangleParams<D> &params, int device_id,
    const cudaStream_t &stream, bool use_kahan);

extern template void compute_winding_numbers<PointNormal>(
    const ComputeWindingNumbersParams<PointNormal> &params, int device_id,
    const cudaStream_t &stream);
extern template void compute_winding_numbers<Triangle>(
    const ComputeWindingNumbersParams<Triangle> &params, int device_id,
    const cudaStream_t &stream);
