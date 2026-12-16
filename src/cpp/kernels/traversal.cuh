#pragma once
#include "bvh8.h"
#include "geometry.h"
#include "scene_normalization.h"
#include "soa.h"
#include "taylor_coefficients.h"
#include "vec3.h"
#include <cstdint>
#include <driver_types.h>

template <IsGeometry Geometry> struct WindingFieldParams {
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
  PerPrimEpsConfig per_prim_eps{};
  DipoleKernel dipole_kernel = DipoleKernel::Gaussian;
};

template <IsGeometry Geometry> struct WindingFieldGradWRTQueryParams {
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
  PerPrimEpsConfig per_prim_eps{};
  DipoleKernel dipole_kernel = DipoleKernel::Gaussian;
};

template <IsGeometry Geometry>
void winding_field(const WindingFieldParams<Geometry> &params, int device_id,
                   const cudaStream_t &stream);

template <IsGeometry Geometry>
void winding_field_grad_wrt_queries(
    const WindingFieldGradWRTQueryParams<Geometry> &params, int device_id,
    const cudaStream_t &stream);

struct WindingFieldGradWRTPointNormalParams {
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
  bool compute_geometry;
  PerPrimEpsConfig per_prim_eps{};
  DipoleKernel dipole_kernel = DipoleKernel::Gaussian;
};

void winding_field_grad_wrt_point_normal(
    const WindingFieldGradWRTPointNormalParams &params, int device_id,
    const cudaStream_t &stream);

struct WindingFieldGradWRTTriangleParams {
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
  bool compute_geometry;
  PerPrimEpsConfig per_prim_eps{};
};

void winding_field_grad_wrt_triangle(
    const WindingFieldGradWRTTriangleParams &params, int device_id,
    const cudaStream_t &stream);

template <IsGeometry Geometry, uint32_t D> struct PayloadFieldParams {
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
  PerPrimEpsConfig per_prim_eps{};
  DipoleKernel dipole_kernel = DipoleKernel::Gaussian;
};

template <IsGeometry Geometry, uint32_t D>
struct PayloadFieldGradWRTQueryParams {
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
  PerPrimEpsConfig per_prim_eps{};
  DipoleKernel dipole_kernel = DipoleKernel::Gaussian;
};

// ===========================================================================
// Backward (gradient) engine for the payload field.
// ===========================================================================

template <uint32_t D> struct PayloadFieldGradWRTPointNormalParams {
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
  PerPrimEpsConfig per_prim_eps{};
  DipoleKernel dipole_kernel = DipoleKernel::Gaussian;
};

template <uint32_t D> struct PayloadFieldGradWRTTriangleParams {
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
  PerPrimEpsConfig per_prim_eps{};
};

template <IsGeometry Geometry, uint32_t D>
void payload_field(const PayloadFieldParams<Geometry, D> &params, int device_id,
                   cudaStream_t stream, bool use_kahan = false);

template <IsGeometry Geometry, uint32_t D>
void payload_field_grad_wrt_queries(
    const PayloadFieldGradWRTQueryParams<Geometry, D> &params, int device_id,
    cudaStream_t stream, bool use_kahan = false);

template <uint32_t D>
void payload_field_grad_wrt_geometry_point_normal(
    const PayloadFieldGradWRTPointNormalParams<D> &params, int device_id,
    const cudaStream_t &stream, bool use_kahan);

template <uint32_t D>
void payload_field_grad_wrt_geometry_triangle(
    const PayloadFieldGradWRTTriangleParams<D> &params, int device_id,
    const cudaStream_t &stream, bool use_kahan);

// ===========================================================================
// Gradient w.r.t. the payload:  dL/dv_i^d = sum_j w_i(q_j) g_j^d
// ===========================================================================
template <uint32_t D> struct PayloadFieldGradWRTPayloadPointNormalParams {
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
  PerPrimEpsConfig per_prim_eps{};
  DipoleKernel dipole_kernel = DipoleKernel::Gaussian;
};

template <uint32_t D> struct PayloadFieldGradWRTPayloadTriangleParams {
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
  PerPrimEpsConfig per_prim_eps{};
};

template <uint32_t D>
void payload_field_grad_wrt_payload_point_normal(
    const PayloadFieldGradWRTPayloadPointNormalParams<D> &params, int device_id,
    const cudaStream_t &stream, bool use_kahan);

template <uint32_t D>
void payload_field_grad_wrt_payload_triangle(
    const PayloadFieldGradWRTPayloadTriangleParams<D> &params, int device_id,
    const cudaStream_t &stream, bool use_kahan);

// ===========================================================================
// Two-stage (FDS-style) adjoint of the point-normal winding field.
// Stage 1: query-parallel traversal of the GEOMETRY tree with the forward
//          opening criterion; accumulates harmonic local-expansion rows per
//          accepted node / leaf and exact pair gradients per primitive.
// Stage 2: every primitive gathers from its leaf and its ancestor nodes.
// ===========================================================================
struct TwoStageGeometryView {
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const AABB *leaf_aabbs;
  const uint32_t *node_parents;
  const uint32_t *leaf_parents;
  const uint32_t *nodes_child_count;
  const float *sorted_geometry;
  const uint32_t *to_internal;
  uint32_t node_count;
  uint32_t max_bvh8_nodes;
  size_t count;
  SceneNormalization norm;
  cudaEvent_t built;
};

struct TwoStageAdjointParams {
  // queries, Morton sorted, SoA, normalised with query_norm
  SoAView<Vec3> sorted_queries;
  const float *sorted_grad_outputs;
  SceneNormalization query_norm;
  uint32_t query_count;
  // geometry tree (forward structures)
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const AABB *leaf_aabbs;
  const uint32_t *node_parents;
  const uint32_t *leaf_parents;
  SoAView<PointNormal> sorted_geometry;
  const uint32_t *sort_indirections; // sorted -> original
  uint32_t node_count;
  uint32_t geometry_count;
  SceneNormalization norm; // geometry normalisation
  // outputs
  float *gradients;         // (N, 2, 3), original order
  float *epsilon_gradients; // (N,), original order
  float beta;
  float epsilon;
  // Harmonic tensor ranks (3..5). Default: rank 5 for both dL/dp and dL/dn;
  // set harm_rank_n = 3 to keep dL/dn the exact transpose of order-2 forward.
  uint32_t harm_rank = 5;
  uint32_t harm_rank_n = 5;
  PerPrimEpsConfig per_prim_eps{};
  DipoleKernel dipole_kernel = DipoleKernel::Gaussian;
};

void winding_field_adjoint_twostage_point_normal(
    const TwoStageAdjointParams &params, int device_id,
    const cudaStream_t &stream);

// Two-stage adjoint of the point-normal PAYLOAD field w.r.t. the payload:
// dL/dv_i^c = sum_j w_i(q_j) g_j^c. Same stage 1 / stage 2 structure with one
// accumulator row per node and payload channel. payload_dim_user <= 8.
struct TwoStagePayloadParams {
  SoAView<Vec3> sorted_queries;
  const float *sorted_grad_outputs; // (M, bucket), sorted
  uint32_t bucket;
  uint32_t payload_dim_user;
  SceneNormalization query_norm;
  uint32_t query_count;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const AABB *leaf_aabbs;
  const uint32_t *node_parents;
  const uint32_t *leaf_parents;
  SoAView<PointNormal> sorted_geometry;
  const uint32_t *sort_indirections;
  uint32_t node_count;
  uint32_t geometry_count;
  SceneNormalization norm;
  float *payload_gradients; // (N, payload_dim_user), original order
  float beta;
  float epsilon;
  PerPrimEpsConfig per_prim_eps{};
  DipoleKernel dipole_kernel = DipoleKernel::Gaussian;
};
constexpr uint32_t kTwoStagePayloadMaxDim = 8;

void payload_field_adjoint_twostage_point_normal(
    const TwoStagePayloadParams &params, int device_id,
    const cudaStream_t &stream);
