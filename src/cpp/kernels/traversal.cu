#include "aabb.h"
#include "bvh8.h"
#include "common.cuh"
#include "geometry.h"
#include "mat3x3.h"
#include "node_approx.cuh"
#include "scene_normalization.h"
#include "soa.h"
#include "taylor_coefficients.h"
#include "tensor3.h"
#include "traversal.cuh"
#include "vec3.h"
#include "winding_numbers_backend.h"
#include <algorithm>
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cub/block/block_scan.cuh>
#include <cub/util_type.cuh>
#include <cuda_device_runtime_api.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <device_atomic_functions.h>
#include <driver_types.h>
#include <limits>
#include <type_traits>
#include <vector_functions.h>
#include <vector_types.h>

// ===========================================================================
// Query-tree frontier: the adjoint kernels parallelise over geometry tiles.
// For small geometry counts that leaves most of a large GPU idle, so each
// geometry tile is additionally split over a frontier of disjoint query
// subtrees and the partial gradients are combined with atomics.
// Frontier entries: BVH8 inner-node index, or leaf index | kFrontierLeafFlag.
// ===========================================================================
namespace {
constexpr uint32_t kFrontierCap = 1024;
constexpr uint32_t kFrontierLeafFlag = 0x80000000U;

__global__ void build_query_frontier_kernel(
    const BVH8Node *__restrict__ nodes,
    const LeafPointers *__restrict__ leaf_ptrs, const uint32_t target,
    uint32_t *__restrict__ frontier, uint32_t *__restrict__ frontier_count) {
  if (blockIdx.x != 0 || threadIdx.x != 0) {
    return;
  }
  uint32_t count = 1;
  frontier[0] = 0;
  bool expanded = true;
  while (count < target && expanded) {
    expanded = false;
    const uint32_t pass_end = count;
    for (uint32_t i = 0; i < pass_end && count < target; ++i) {
      const uint32_t e = frontier[i];
      if ((e & kFrontierLeafFlag) != 0U) {
        continue;
      }
      const BVH8Node node = nodes[e];
      uint32_t kids[8];
      uint32_t nk = 0;
      uint32_t inner = 0;
      for (uint32_t c = 0; c < 8; ++c) {
        const ChildType t = node.getChildMeta(c);
        if (t == ChildType::EMPTY) {
          continue;
        }
        if (t == ChildType::LEAF) {
          kids[nk++] = leaf_ptrs[e].indices[c] | kFrontierLeafFlag;
        } else {
          kids[nk++] = node.child_base + inner++;
        }
      }
      if (nk == 0 || count + nk - 1 > kFrontierCap) {
        continue;
      }
      frontier[i] = kids[0];
      for (uint32_t k = 1; k < nk; ++k) {
        frontier[count++] = kids[k];
      }
      expanded = true;
    }
  }
  *frontier_count = count;
}

// Number of query subtrees to aim for (automatic occupancy split).
auto choose_query_split(uint32_t geometry_count, int blocks) -> uint32_t {
  const uint64_t tiles = (static_cast<uint64_t>(geometry_count) + 31) / 32;
  const uint64_t want = 8ULL * static_cast<uint64_t>(std::max(blocks, 1)) * 4;
  if (tiles >= want) {
    return 1;
  }
  return static_cast<uint32_t>(
      std::min<uint64_t>(kFrontierCap / 8, (want + tiles - 1) / tiles));
}

// Allocates and fills the frontier on `stream`; returns device buffer of
// kFrontierCap + 1 entries (count stored last). Caller frees it.
auto make_query_frontier(const BVH8Node *nodes, const LeafPointers *leaf_ptrs,
                         uint32_t target, cudaStream_t stream) -> uint32_t * {
  uint32_t *buf = nullptr;
  CUDA_CHECK(
      cudaMallocAsync(&buf, (kFrontierCap + 1) * sizeof(uint32_t), stream));
  build_query_frontier_kernel<<<1, 1, 0, stream>>>(nodes, leaf_ptrs, target,
                                                   buf, buf + kFrontierCap);
  CUDA_CHECK(cudaGetLastError());
  return buf;
}
} // namespace

__device__ __forceinline__ auto warp_reduce_add_xor(float val) -> float {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    val += __shfl_xor_sync(0xFFFFFFFF, val, offset);
  }
  return val;
}

template <bool UseKahan>
__device__ __forceinline__ void payload_accum_scalar(float &acc, float &comp,
                                                     float v) {
  if constexpr (UseKahan) {
    kahan_add(acc, v, comp);
  } else {
    (void)comp;
    acc += v;
  }
}

template <bool UseKahan>
__device__ __forceinline__ void payload_accum_fma(float &acc, float &comp,
                                                  float w, float v) {
  if constexpr (UseKahan) {
    const float y = __fmaf_rn(w, v, -comp);
    const float t = ieee_add(acc, y);
    comp = ieee_sub(ieee_sub(t, acc), y);
    acc = t;
  } else {
    (void)comp;
    acc = __fmaf_rn(w, v, acc);
  }
}

template <uint32_t N>
__device__ __forceinline__ float
payload_partial_dot(const float (&g_block)[N], const float *__restrict__ v,
                    uint32_t d_count) {
  float dot = 0.F;
  if constexpr (N == 4) {
    if (d_count == 4) {
      const float4 p = __ldg(reinterpret_cast<const float4 *>(v));
      dot = __fmaf_rn(g_block[0], p.x, 0.F);
      dot = __fmaf_rn(g_block[1], p.y, dot);
      dot = __fmaf_rn(g_block[2], p.z, dot);
      dot = __fmaf_rn(g_block[3], p.w, dot);
      return dot;
    }
  }
#pragma unroll
  for (uint32_t c = 0; c < N; ++c) {
    if (c >= d_count)
      break;
    dot = __fmaf_rn(g_block[c], v[c], dot);
  }
  return dot;
}

template <bool UseKahan>
__device__ __forceinline__ void accum_float(float &acc, float v, float &comp) {
  if constexpr (UseKahan) {
    kahan_add(acc, v, comp);
  } else {
    (void)comp;
    acc += v;
  }
}

template <bool UseKahan>
__device__ __forceinline__ void
accum_point_normal(PointNormal &acc, const PointNormal &v, PointNormal &comp) {
  if constexpr (UseKahan) {
    kahan_add(acc, v, comp);
  } else {
    (void)comp;
    acc += v;
  }
}

template <bool UseKahan>
__device__ __forceinline__ void accum_triangle(Triangle &acc, const Triangle &v,
                                               Triangle &comp) {
  if constexpr (UseKahan) {
    kahan_add(acc, v, comp);
  } else {
    (void)comp;
    acc += v;
  }
}

template <typename T>
__device__ __forceinline__ void
load_shared_cooperative(T *shared_dst, const T *global_src, uint32_t lane_id) {
  static_assert(sizeof(T) % 4 == 0, "Structure must be 4-byte aligned size");
  constexpr uint32_t words = sizeof(T) / 4;

  auto *dst_u32 = reinterpret_cast<uint32_t *>(shared_dst);
  const auto *src_u32 = reinterpret_cast<const uint32_t *>(global_src);

  if constexpr (words == 16) { // TaylorCoefficientsF16 (64 bytes)
    if (lane_id < 16) {
      dst_u32[lane_id] = src_u32[lane_id];
    }
  } else if constexpr (words == 8) { // BVH8Node / LeafPointers /
                                     // BackwardTaylorCoefficientsF16 (32 bytes)
    if (lane_id < 8) {
      dst_u32[lane_id] = src_u32[lane_id];
    }
  } else if constexpr (words % 4 == 0) {
    // 16-byte vectorised copy – requires 16-byte alignment
    constexpr uint32_t quads = words / 4;
    auto *dst_u4 = reinterpret_cast<uint4 *>(shared_dst);
    const auto *src_u4 = reinterpret_cast<const uint4 *>(global_src);
    for (uint32_t i = lane_id; i < quads; i += 32) {
      dst_u4[i] = src_u4[i];
    }
  } else { // Generic fallback
    for (uint32_t i = lane_id; i < words; i += 32) {
      dst_u32[i] = src_u32[i];
    }
  }
}

// Forward traversal kernel for computation of winding numbers is almost
// identical to the traversal kernel for the computation of the query gradients.
// We merged them into one kernel to make maintenance simpler.
// The differences are guarded with constexpr checks on the TraversalOutput type
enum class TraversalOutput { WindingNumbersField, QueryGradient };

template <IsGeometry Geometry, TraversalOutput Out, bool PerPrimEps = false>
__global__ void __launch_bounds__(128) traverse_geometry_tree_kernel(
    const Vec3 *__restrict__ queries,
    const uint32_t *__restrict__ sort_indirections,
    const BVH8Node *__restrict__ bvh8_nodes,
    const LeafPointers *__restrict__ bvh8_leaf_pointers,
    const TaylorCoefficientsF16 *__restrict__ node_coefficients,
    const TaylorCoefficientsF16 *__restrict__ leaf_coefficients,
    const AABB *__restrict__ leaf_aabbs,
    const SoAView<Geometry> sorted_geometry,
    const float *__restrict__ grad_output, // null for WindingNumbersField
    const uint32_t query_count, const uint32_t geometry_count,
    float *__restrict__ out_winding_numbers_field, // nullptr for QueryGradient
    float *__restrict__ out_query_gradients, // null for WindingNumbersField
    uint32_t *__restrict__ global_device_counter, const float beta_2,
    const typename Geometry::Context ctx, const SceneNormalization norm,
    const PerPrimEpsConfig per_prim_eps) {

  using Accum = std::conditional_t<Out == TraversalOutput::WindingNumbersField,
                                   float, Vec3>;

  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t lane_id = threadIdx.x % 32;

  // We split the queries into tiles of 32 threads.
  // Each warp of 32 threads works on one tile at a time.
  // 4 warps per block
  // Each warp has its own shared traversal stack.
  __shared__ uint32_t shared_stack[4][64];
  __shared__ BVH8Node current_node_cache[4];
  __shared__ TaylorCoefficientsF16 current_taylor_coefficients_cache[4];
  __shared__ LeafPointers shared_leaf_ptrs[4];
  uint32_t warp_tile_base;

  while (true) {
    // Claim a tile
    // Dynamic work balancing. Not all blocks will need the same amount of time
    // for their queries
    if (lane_id == 0) {
      warp_tile_base = atomicAdd(global_device_counter, 32);
    }
    warp_tile_base = __shfl_sync(0xFFFFFFFF, warp_tile_base, 0);

    if (warp_tile_base >= query_count) {
      // No more work for this warp
      break;
    }

    // keep track of what subtrees have been approximated for this query
    int my_required_stack_depth = std::numeric_limits<int>::max();

    uint32_t my_query_idx = warp_tile_base + lane_id;
    Vec3 my_query{0.F, 0.F, 0.F};
    uint32_t original_query_idx = 0xFFFFFFFF;
    if (my_query_idx >= query_count) {
      // This thread has no query, but still needs to help the others in the
      // warp with their computations
      my_required_stack_depth = -1;
    } else {
      // load query with sort indirections
      original_query_idx = sort_indirections[my_query_idx];
      my_query = norm.to_normalized(queries[original_query_idx]);
    }
    Accum my_result;
    Accum my_comp; // for kahan add
    if constexpr (Out == TraversalOutput::WindingNumbersField) {
      my_result = 0.F;
      my_comp = 0.F;
    } else {
      my_result = Vec3::zero();
      my_comp = Vec3::zero();
    }

    // Always start traversal on root
    int stack_ptr = 0;
    if (lane_id == 0) {
      shared_stack[warp_id][stack_ptr] = 0;
    }
    stack_ptr++; // increment stack pointer for all lanes

    const float two_eps = ctx.reg_band();
    // Do traversal as full warps
    while (true) {
      // Check if stack is empty
      uint32_t stack_not_empty_mask = __ballot_sync(0xFFFFFFFF, stack_ptr > 0);
      // stop if all warps are done
      if (stack_not_empty_mask == 0) {
        break; // this tile is done
      }
      // warp leader pops next node into cache
      uint32_t current_node_idx;
      --stack_ptr; // decrement stack pointer for all lanes
      if (lane_id == 0) {
        current_node_idx = shared_stack[warp_id][stack_ptr];
      }
      // share current_node_idx with the rest
      current_node_idx = __shfl_sync(0xFFFFFFFF, current_node_idx, 0);
      // load current node to shared cache
      load_shared_cooperative<BVH8Node>(&current_node_cache[warp_id],
                                        bvh8_nodes + current_node_idx, lane_id);
      __syncwarp();

      const BVH8Node &current_node = current_node_cache[warp_id];

      // Check if this thread needs to process the current node
      bool is_active = stack_ptr < my_required_stack_depth;
      if (is_active) {
        // this node is interested in the current subtree and will also have to
        // look at everything that will be put onto the stack to traverse this
        // subtree.
        my_required_stack_depth = std::numeric_limits<int>::max();
      }

      // process current node
      // Check the nodes parent_aabb. If it is too far away approximate using
      // taylor coefficients
      const float node_reg_band =
          PerPrimEps ? per_prim_eps.node_max_band[current_node_idx] : two_eps;
      bool need_taylor_coefficients =
          is_active &&
          should_node_be_approximated(my_query, current_node.getAABB(), beta_2,
                                      node_reg_band);

      uint32_t load_taylor_coefficients_mask =
          __ballot_sync(0xFFFFFFFF, need_taylor_coefficients);
      if (load_taylor_coefficients_mask > 0) {
        load_shared_cooperative<TaylorCoefficientsF16>(
            &current_taylor_coefficients_cache[warp_id],
            node_coefficients + current_node_idx, lane_id);
        __syncwarp();
      }
      if (need_taylor_coefficients) {
        // taylor_coefficients dequantization
        TaylorCoefficientsF16 &current_node_coefficients =
            current_taylor_coefficients_cache[warp_id];
        // Zero Order
        Vec3_f16 zero_order_coeff = current_node_coefficients.zero_order;
        // First Order
        Mat3x3_f16 first_order_coeff = current_node_coefficients.first_order;
        // Second order
        Tensor3_bf16_compressed second_order_coeff =
            current_node_coefficients.second_order;

        AABB parent_aabb = current_node.getAABB();

        const float scale_zero = winder_fp16_detail::exp2_from_i8(
            current_node_coefficients.exp_zero);
        const float scale_first = winder_fp16_detail::exp2_from_i8(
            current_node_coefficients.exp_first);

        // Do approximation
        if constexpr (Out == TraversalOutput::WindingNumbersField) {
          float approx_contribution = compute_node_approximation(
              my_query, parent_aabb.center_of_mass, zero_order_coeff,
              first_order_coeff, second_order_coeff, scale_zero, scale_first);
          kahan_add(my_result, approx_contribution, my_comp);
        } else {
          Vec3 approx_grad = compute_node_query_grad_approximation(
              my_query, parent_aabb.center_of_mass,
              current_node_coefficients.zero_order,
              current_node_coefficients.first_order,
              current_node_coefficients.second_order, scale_zero, scale_first);
          kahan_add(my_result, approx_grad, my_comp);
        }

        // Remember that I have the full contribution of this node already.
        my_required_stack_depth = stack_ptr;
      }
      bool is_still_active = my_required_stack_depth > stack_ptr;
      uint32_t interest_mask = __ballot_sync(0xFFFFFFFF, is_still_active);
      if (interest_mask == 0) {
        // This subtree is done for all threads in the warp.
        continue;
      }
      // load leaf ptrs to shared memory
      bool is_leaf = lane_id < 8
                         ? current_node.getChildMeta(lane_id) == ChildType::LEAF
                         : false;
      uint32_t leaf_mask = __ballot_sync(0xFFFFFFFF, is_leaf);
      if (leaf_mask > 0) {
        load_shared_cooperative(&shared_leaf_ptrs[warp_id],
                                &bvh8_leaf_pointers[current_node_idx], lane_id);
        __syncwarp();
      }

      // Go through all childs together
      uint32_t added_inner_node_counter = 0;
      for (uint32_t child_idx = 0; child_idx < 8; ++child_idx) {
        ChildType child_type = current_node.getChildMeta(child_idx);
        if (child_type == ChildType::EMPTY) {
          continue;
        }
        if (child_type == ChildType::LEAF) {
          uint32_t leaf_idx = shared_leaf_ptrs[warp_id].indices[child_idx];
          AABB child_aabb = leaf_aabbs[leaf_idx];

          const float leaf_reg_band =
              PerPrimEps ? per_prim_eps.leaf_max_band[leaf_idx] : two_eps;
          bool need_taylor_coefficients =
              is_still_active &&
              should_node_be_approximated(my_query, child_aabb, beta_2,
                                          leaf_reg_band);
          uint32_t load_taylor_coefficients_mask =
              __ballot_sync(0xFFFFFFFF, need_taylor_coefficients);
          if (load_taylor_coefficients_mask > 0) {
            load_shared_cooperative<TaylorCoefficientsF16>(
                &current_taylor_coefficients_cache[warp_id],
                leaf_coefficients + leaf_idx, lane_id);
            __syncwarp();
          }
          bool is_detail_eval_needed = is_still_active;
          if (need_taylor_coefficients) {
            const TaylorCoefficientsF16 &current_leaf_coefficients =
                current_taylor_coefficients_cache[warp_id];
            const Vec3 leaf_center_of_mass = child_aabb.center_of_mass;
            const float scale_zero = winder_fp16_detail::exp2_from_i8(
                current_leaf_coefficients.exp_zero);
            const float scale_first = winder_fp16_detail::exp2_from_i8(
                current_leaf_coefficients.exp_first);
            if constexpr (Out == TraversalOutput::WindingNumbersField) {
              float approx_contribution = compute_node_approximation(
                  my_query, leaf_center_of_mass,
                  current_leaf_coefficients.zero_order,
                  current_leaf_coefficients.first_order,
                  current_leaf_coefficients.second_order, scale_zero,
                  scale_first);
              kahan_add(my_result, approx_contribution, my_comp);
            } else {
              Vec3 approx_gradient = compute_node_query_grad_approximation(
                  my_query, leaf_center_of_mass,
                  current_leaf_coefficients.zero_order,
                  current_leaf_coefficients.first_order,
                  current_leaf_coefficients.second_order, scale_zero,
                  scale_first);
              kahan_add(my_result, approx_gradient, my_comp);
            }
            is_detail_eval_needed = false;
          }
          uint32_t detailed_leaf_evaluation_mask = __ballot_sync(
              0xFFFFFFFF, is_detail_eval_needed && is_still_active);

          if (detailed_leaf_evaluation_mask == 0) {
            // leaf contribution was approximated by all interested threads.
            // Continue with next child.
            continue;
          }
          // Detailed evaluation of leaf is needed for some threads.
          uint32_t my_geometry_idx = leaf_idx * 32 + lane_id;
          bool is_my_geometry_in_bounds = my_geometry_idx < geometry_count;
          Geometry my_geometry;
          my_geometry =
              Geometry::load(sorted_geometry, my_geometry_idx, geometry_count);
          typename Geometry::Context my_ctx = ctx;
          if constexpr (PerPrimEps) {
            if (is_my_geometry_in_bounds) {
              my_ctx = my_geometry.resolve_context(my_geometry_idx, ctx,
                                                   per_prim_eps);
            }
          }
          // Use full warp to compute contributions of interested queries one
          // by one
          Vec3 shared_query;
          while (detailed_leaf_evaluation_mask > 0) {
            int current_leader = __ffs(detailed_leaf_evaluation_mask) - 1;
            // set current leader bit to 0
            detailed_leaf_evaluation_mask =
                detailed_leaf_evaluation_mask & (~(1u << current_leader));
            // Get the query from leader
            shared_query.x =
                __shfl_sync(0xFFFFFFFF, my_query.x, current_leader);
            shared_query.y =
                __shfl_sync(0xFFFFFFFF, my_query.y, current_leader);
            shared_query.z =
                __shfl_sync(0xFFFFFFFF, my_query.z, current_leader);

            if constexpr (Out == TraversalOutput::WindingNumbersField) {
              // compute the winding number contribution from my geometry
              float my_contribution = 0.F;
              if (is_my_geometry_in_bounds) {
                my_contribution =
                    my_geometry.contributionToQuery(shared_query, my_ctx);
              }
              // sum up all contributions in warp
              float total_contribution = warp_reduce_add_xor(my_contribution);
              // only leader adds that contribution
              if ((int)lane_id == current_leader) {
                kahan_add(my_result, total_contribution, my_comp);
              }
            } else {
              Vec3 my_grad = Vec3::zero();
              if (is_my_geometry_in_bounds) {
                my_grad =
                    my_geometry.queryGradContribution(shared_query, 1.F, my_ctx);
              }
              Vec3 total_grad{.x = warp_reduce_add_xor(my_grad.x),
                              .y = warp_reduce_add_xor(my_grad.y),
                              .z = warp_reduce_add_xor(my_grad.z)};
              if ((int)lane_id == current_leader) {
                kahan_add(my_result, total_grad, my_comp);
              }
            }
          }
        } else {
          // Child is inner node
          uint32_t child_node_idx =
              current_node.child_base + added_inner_node_counter;
          added_inner_node_counter++;
          if (lane_id == 0) {
            shared_stack[warp_id][stack_ptr] = child_node_idx;
          }
          stack_ptr++; // increment stack pointer for all lanes
        }
      } // child for
    } // traversal while
    // winding number computation is complete
    if (my_required_stack_depth >= 0) {
      if constexpr (Out == TraversalOutput::WindingNumbersField) {
        out_winding_numbers_field[original_query_idx] = my_result;
      } else {
        const float g_j_scaled = grad_output[original_query_idx] * norm.scale;
        size_t out_idx = static_cast<size_t>(original_query_idx) * 3;
        out_query_gradients[out_idx] = my_result.x * g_j_scaled;
        out_query_gradients[out_idx + 1] = my_result.y * g_j_scaled;
        out_query_gradients[out_idx + 2] = my_result.z * g_j_scaled;
      }
    }
  } // grid while
}

// Single-leaf traversal. Used when geometry_count <= 32, i.e. there is no
// BVH8 tree and every query thread simply iterates over the whole geometry
// set. Shares the TraversalOutput template with the main traversal kernel
// so both output kinds live in the same code path.
template <IsGeometry Geometry, TraversalOutput Out, bool PerPrimEps = false>
__global__ void traverse_single_leaf_kernel(
    const Vec3 *__restrict__ queries,
    const uint32_t *__restrict__ sort_indirections,
    const SoAView<Geometry> sorted_geometry,
    const float *__restrict__ grad_output, // nullptr for WindingNumbersField
    const uint32_t query_count, const uint32_t geometry_count,
    float *__restrict__ out_winding_numbers_field, // nullptr for QueryGradient
    float *__restrict__ out_query_gradients, // nullptr for WindingNumbersField
    const typename Geometry::Context ctx, const SceneNormalization norm,
    const PerPrimEpsConfig per_prim_eps) {

  const uint32_t my_query_idx = blockIdx.x * blockDim.x + threadIdx.x;

  __shared__ Geometry shared_geometry[32];
  if (threadIdx.x < geometry_count) {
    shared_geometry[threadIdx.x] =
        Geometry::load(sorted_geometry, threadIdx.x, geometry_count);
  }
  __syncthreads();

  if (my_query_idx >= query_count)
    return;

  const uint32_t original_idx = sort_indirections[my_query_idx];
  const Vec3 my_query = norm.to_normalized(queries[original_idx]);

  if constexpr (Out == TraversalOutput::WindingNumbersField) {
    float my_winding_number = 0.0F;
    for (uint32_t i = 0; i < geometry_count; ++i) {
      const auto p_ctx = PerPrimEps
                             ? shared_geometry[i].resolve_context(
                                   i, ctx, per_prim_eps)
                             : ctx;
      my_winding_number +=
          shared_geometry[i].contributionToQuery(my_query, p_ctx);
    }
    out_winding_numbers_field[original_idx] = my_winding_number;
  } else {
    Vec3 my_grad = Vec3::zero();
    for (uint32_t i = 0; i < geometry_count; ++i) {
      const auto p_ctx = PerPrimEps
                             ? shared_geometry[i].resolve_context(
                                   i, ctx, per_prim_eps)
                             : ctx;
      const Vec3 contrib =
          shared_geometry[i].queryGradContribution(my_query, 1.F, p_ctx);
      my_grad += contrib;
    }
    const float g_j_scaled = grad_output[original_idx] * norm.scale;
    const size_t out_idx = static_cast<size_t>(original_idx) * 3;
    out_query_gradients[out_idx] = my_grad.x * g_j_scaled;
    out_query_gradients[out_idx + 1] = my_grad.y * g_j_scaled;
    out_query_gradients[out_idx + 2] = my_grad.z * g_j_scaled;
  }
}

template <IsGeometry Geometry>
void winding_field(const WindingFieldParams<Geometry> &params, int device_id,
                   const cudaStream_t &stream) {
  if (params.query_count == 0) {
    return;
  }

  auto ctx = Geometry::Context::make(params.epsilon, params.scene_scale,
                                     params.dipole_kernel);
  const bool per_prim = params.per_prim_eps.is_active();
  if (params.geometry_count <= 32) {
    uint32_t threads = 256;
    uint32_t blocks = (params.query_count + threads - 1) / threads;
    if (per_prim) {
      traverse_single_leaf_kernel<Geometry,
                                  TraversalOutput::WindingNumbersField, true>
          <<<blocks, threads, 0, stream>>>(
              params.queries, params.sort_indirections, params.sorted_geometry,
              /*grad_output=*/nullptr, params.query_count,
              params.geometry_count, params.winding_numbers,
              /*out_query_gradients=*/nullptr, ctx, params.norm,
              params.per_prim_eps);
    } else {
      traverse_single_leaf_kernel<Geometry,
                                  TraversalOutput::WindingNumbersField, false>
          <<<blocks, threads, 0, stream>>>(
              params.queries, params.sort_indirections, params.sorted_geometry,
              /*grad_output=*/nullptr, params.query_count,
              params.geometry_count, params.winding_numbers,
              /*out_query_gradients=*/nullptr, ctx, params.norm,
              params.per_prim_eps);
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  float beta_2 = params.beta * params.beta;
  int threads = 128;
  int blocks_per_sm = 0;

  uint32_t global_device_counter_reset = 0;
  CUDA_CHECK(cudaMemcpyAsync(params.global_device_counter,
                             &global_device_counter_reset, sizeof(uint32_t),
                             cudaMemcpyHostToDevice, stream));

  if (per_prim) {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm,
        traverse_geometry_tree_kernel<
            Geometry, TraversalOutput::WindingNumbersField, true>,
        threads, 0);
  } else {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm,
        traverse_geometry_tree_kernel<
            Geometry, TraversalOutput::WindingNumbersField, false>,
        threads, 0);
  }

  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, device_id);
  int blocks = blocks_per_sm * deviceProp.multiProcessorCount;

  if (per_prim) {
    traverse_geometry_tree_kernel<Geometry,
                                  TraversalOutput::WindingNumbersField, true>
        <<<blocks, threads, 0, stream>>>(
            params.queries, params.sort_indirections, params.bvh8_nodes,
            params.bvh8_leaf_pointers, params.node_coefficients,
            params.leaf_coefficients, params.leaf_aabbs, params.sorted_geometry,
            /*grad_output=*/nullptr, params.query_count, params.geometry_count,
            params.winding_numbers, /*out_query_gradients=*/nullptr,
            params.global_device_counter, beta_2, ctx, params.norm,
            params.per_prim_eps);
  } else {
    traverse_geometry_tree_kernel<Geometry,
                                  TraversalOutput::WindingNumbersField, false>
        <<<blocks, threads, 0, stream>>>(
            params.queries, params.sort_indirections, params.bvh8_nodes,
            params.bvh8_leaf_pointers, params.node_coefficients,
            params.leaf_coefficients, params.leaf_aabbs, params.sorted_geometry,
            /*grad_output=*/nullptr, params.query_count, params.geometry_count,
            params.winding_numbers, /*out_query_gradients=*/nullptr,
            params.global_device_counter, beta_2, ctx, params.norm,
            params.per_prim_eps);
  }
  CUDA_CHECK(cudaGetLastError());
}

template <IsGeometry Geometry>
void winding_field_grad_wrt_queries(
    const WindingFieldGradWRTQueryParams<Geometry> &params, int device_id,
    const cudaStream_t &stream) {
  if (params.query_count == 0) {
    return;
  }

  auto ctx = Geometry::Context::make(params.epsilon, params.scene_scale,
                                     params.dipole_kernel);
  const bool per_prim = params.per_prim_eps.is_active();
  if (params.geometry_count <= 32) {
    uint32_t threads = 256;
    uint32_t blocks = (params.query_count + threads - 1) / threads;
    if (per_prim) {
      traverse_single_leaf_kernel<Geometry, TraversalOutput::QueryGradient,
                                  true><<<blocks, threads, 0, stream>>>(
          params.queries, params.sort_indirections, params.sorted_geometry,
          params.grad_output, params.query_count, params.geometry_count,
          /*winding_numbers=*/nullptr, params.out_query_gradients, ctx,
          params.norm, params.per_prim_eps);
    } else {
      traverse_single_leaf_kernel<Geometry, TraversalOutput::QueryGradient,
                                  false><<<blocks, threads, 0, stream>>>(
          params.queries, params.sort_indirections, params.sorted_geometry,
          params.grad_output, params.query_count, params.geometry_count,
          /*winding_numbers=*/nullptr, params.out_query_gradients, ctx,
          params.norm, params.per_prim_eps);
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  float beta_2 = params.beta * params.beta;
  int threads = 128;
  int blocks_per_sm = 0;

  uint32_t global_device_counter_reset = 0;
  CUDA_CHECK(cudaMemcpyAsync(params.global_device_counter,
                             &global_device_counter_reset, sizeof(uint32_t),
                             cudaMemcpyHostToDevice, stream));

  if (per_prim) {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm,
        traverse_geometry_tree_kernel<Geometry, TraversalOutput::QueryGradient,
                                      true>,
        threads, 0);
  } else {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm,
        traverse_geometry_tree_kernel<Geometry, TraversalOutput::QueryGradient,
                                      false>,
        threads, 0);
  }

  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, device_id);
  int blocks = blocks_per_sm * deviceProp.multiProcessorCount;

  if (per_prim) {
    traverse_geometry_tree_kernel<Geometry, TraversalOutput::QueryGradient,
                                  true><<<blocks, threads, 0, stream>>>(
        params.queries, params.sort_indirections, params.bvh8_nodes,
        params.bvh8_leaf_pointers, params.node_coefficients,
        params.leaf_coefficients, params.leaf_aabbs, params.sorted_geometry,
        params.grad_output, params.query_count, params.geometry_count,
        /*winding_numbers=*/nullptr, params.out_query_gradients,
        params.global_device_counter, beta_2, ctx, params.norm,
        params.per_prim_eps);
  } else {
    traverse_geometry_tree_kernel<Geometry, TraversalOutput::QueryGradient,
                                  false><<<blocks, threads, 0, stream>>>(
        params.queries, params.sort_indirections, params.bvh8_nodes,
        params.bvh8_leaf_pointers, params.node_coefficients,
        params.leaf_coefficients, params.leaf_aabbs, params.sorted_geometry,
        params.grad_output, params.query_count, params.geometry_count,
        /*winding_numbers=*/nullptr, params.out_query_gradients,
        params.global_device_counter, beta_2, ctx, params.norm,
        params.per_prim_eps);
  }
  CUDA_CHECK(cudaGetLastError());
}

template <bool ComputeGeometry, bool PerPrimEps = false>
__global__ void winding_field_grad_wrt_geometry_point_normal_single_leaf_kernel(
    const Vec3 *__restrict__ points, const Vec3 *__restrict__ normals,
    const uint32_t *__restrict__ sort_indirections,
    const SoAView<Vec3> sorted_queries,
    const float *__restrict__ sorted_grad_outputs, const uint32_t query_count,
    const uint32_t geometry_count, float *__restrict__ gradients,
    float *__restrict__ epsilon_gradients, const PointNormalContext ctx,
    const SceneNormalization norm, const PerPrimEpsConfig per_prim_eps) {
  uint32_t my_geometry_idx = blockIdx.x * blockDim.x + threadIdx.x;

  __shared__ Vec3 shared_query[32];
  __shared__ float shared_grad_output[32];
  if (threadIdx.x < query_count) {
    shared_query[threadIdx.x] =
        Vec3::load(sorted_queries, threadIdx.x, query_count);
    shared_grad_output[threadIdx.x] = sorted_grad_outputs[threadIdx.x];
  }
  __syncthreads();

  if (my_geometry_idx >= geometry_count) {
    return;
  }

  uint32_t original_idx = sort_indirections[my_geometry_idx];
  const auto my_geometry = norm.to_normalized(
      PointNormal{.p = points[original_idx], .n = normals[original_idx]});
  const PointNormalContext my_ctx =
      PerPrimEps
          ? my_geometry.resolve_context(original_idx, ctx, per_prim_eps)
          : ctx;
  PointNormal my_grad{.p = Vec3::zero(), .n = Vec3::zero()};
  float my_epsilon = 0.F;

  for (uint32_t i = 0; i < query_count; ++i) {
    GeometryGradient<PointNormal> contrib = my_geometry.gradContributionOfQuery(
        shared_query[i], shared_grad_output[i], my_ctx);
    if constexpr (ComputeGeometry) {
      my_grad += contrib.geometry;
    }
    my_epsilon += contrib.epsilon;
  }

  if constexpr (PerPrimEps) {
    if (per_prim_eps.is_area_derived()) {
      my_geometry.apply_area_scale_chain_rule(
          my_grad, my_epsilon, per_prim_eps.area_scale, norm.scale);
    }
  }

  if constexpr (ComputeGeometry) {
    gradients[original_idx * 6] = my_grad.n.x * norm.scale2;
    gradients[original_idx * 6 + 1] = my_grad.n.y * norm.scale2;
    gradients[original_idx * 6 + 2] = my_grad.n.z * norm.scale2;
    gradients[original_idx * 6 + 3] = my_grad.p.x * norm.scale;
    gradients[original_idx * 6 + 4] = my_grad.p.y * norm.scale;
    gradients[original_idx * 6 + 5] = my_grad.p.z * norm.scale;
  }
  epsilon_gradients[original_idx] = my_epsilon;
}

// Parameter struct to save registers
struct WindingFieldGradWrtPointNormalKernelParams {
  const Vec3 *points;
  const Vec3 *normals;
  const uint32_t *sort_indirections;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const BackwardTaylorCoefficients *node_coefficients;
  const AABB *leaf_aabbs;
  const float *sorted_grad_outputs;
  float *gradients;
  float *epsilon_gradients;
  uint32_t *global_device_counter;
  SoAView<Vec3> sorted_queries;
  uint32_t query_count;
  uint32_t geometry_count;
  float beta;
  PointNormalContext reg_context;
  SceneNormalization norm;
  bool compute_geometry;
  const uint32_t *frontier;       // query subtree roots
  const uint32_t *frontier_count; // device scalar
  uint32_t geometry_tiles;
  bool atomic_out;
  PerPrimEpsConfig per_prim_eps{};
};

template <bool ComputeGeometry, bool PerPrimEps = false>
__global__ void
__launch_bounds__(128) winding_field_grad_wrt_geometry_point_normal_kernel(
    __grid_constant__ const WindingFieldGradWrtPointNormalKernelParams params) {
  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t lane_id = threadIdx.x % 32;

  // We split the geometry into tiles of 32 threads.
  // Each warp of 32 threads works on one tile at a time.
  // 4 warps per block
  // Each warp has its own shared traversal stack.
  __shared__ uint32_t shared_stack[4][64];
  __shared__ BVH8Node current_node_cache[4];
  __shared__ BackwardTaylorCoefficients current_taylor_coefficients_cache[4];
  __shared__ LeafPointers shared_leaf_ptrs[4];
  uint32_t warp_tile_base;
  const uint32_t n_sub = *params.frontier_count;
  const uint32_t total_work = params.geometry_tiles * n_sub;

  while (true) {
    // Claim a (query subtree, geometry tile) work item
    uint32_t work;
    if (lane_id == 0) {
      work = atomicAdd(params.global_device_counter, 1);
    }
    work = __shfl_sync(0xFFFFFFFF, work, 0);

    if (work >= total_work) {
      // No more work for this warp
      break;
    }
    const uint32_t root_entry = params.frontier[work / params.geometry_tiles];
    warp_tile_base = (work % params.geometry_tiles) * 32;

    // keep track of what subtrees have been approximated for this geometry item
    int my_required_stack_depth = std::numeric_limits<int>::max();

    uint32_t my_geometry_idx = warp_tile_base + lane_id;

    PointNormal my_geometry{Vec3::zero(), Vec3::zero()};
    uint32_t original_geometry_idx = 0xFFFFFFFF;
    PointNormalContext my_ctx = params.reg_context;
    if (my_geometry_idx >= params.geometry_count) {
      // This thread has no geometry, but still needs to help the others in the
      // warp with their computations
      my_required_stack_depth = -1;
    } else {
      // load geometry with sort indirections
      original_geometry_idx = params.sort_indirections[my_geometry_idx];
      my_geometry = params.norm.to_normalized(
          PointNormal{.p = params.points[original_geometry_idx],
                      .n = params.normals[original_geometry_idx]});
      if constexpr (PerPrimEps) {
        my_ctx = my_geometry.resolve_context(
            original_geometry_idx, params.reg_context, params.per_prim_eps);
      }
    }
    PointNormal my_gradient{.p = Vec3::zero(), .n = Vec3::zero()};
    float my_epsilon = 0.F;
    PointNormal geo_compensation{.p = Vec3::zero(),
                                 .n = Vec3::zero()}; // for Kahn summation
    float eps_compensation = 0.F;                    // for Kahan summation

    // Start traversal at this work item's query subtree root
    int stack_ptr = 0;
    if ((root_entry & kFrontierLeafFlag) == 0U) {
      if (lane_id == 0) {
        shared_stack[warp_id][stack_ptr] = root_entry;
      }
      stack_ptr++; // increment stack pointer for all lanes
    } else if (my_required_stack_depth >= 0) {
      // subtree is a single leaf: evaluate exactly
      const uint32_t leaf_idx = root_entry & ~kFrontierLeafFlag;
      for (uint32_t query_counter = 0; query_counter < LEAF_SIZE;
           ++query_counter) {
        uint32_t query_idx = query_counter + leaf_idx * LEAF_SIZE;
        if (query_idx >= params.query_count) {
          break;
        }
        Vec3 query =
            Vec3::load(params.sorted_queries, query_idx, params.query_count);
        float grad_output = params.sorted_grad_outputs[query_idx];
        GeometryGradient<PointNormal> grad_contribution =
            my_geometry.gradContributionOfQuery(query, grad_output, my_ctx);
        if constexpr (ComputeGeometry) {
          kahan_add(my_gradient, grad_contribution.geometry, geo_compensation);
        }
        kahan_add(my_epsilon, grad_contribution.epsilon, eps_compensation);
      }
    }

    // Do traversal as full warps
    while (true) {
      // Check if stack is empty
      uint32_t stack_not_empty_mask = __ballot_sync(0xFFFFFFFF, stack_ptr > 0);
      // stop if all warps are done
      if (stack_not_empty_mask == 0) {
        break; // this tile is done
      }
      // warp leader pops next node into cache
      uint32_t current_node_idx;
      --stack_ptr; // decrement stack pointer for all lanes
      if (lane_id == 0) {
        current_node_idx = shared_stack[warp_id][stack_ptr];
      }
      // share current_node_idx with the rest
      current_node_idx = __shfl_sync(0xFFFFFFFF, current_node_idx, 0);
      // load current node to shared cache
      load_shared_cooperative<BVH8Node>(&current_node_cache[warp_id],
                                        params.bvh8_nodes + current_node_idx,
                                        lane_id);
      __syncwarp();

      const BVH8Node &current_node = current_node_cache[warp_id];

      // Check if this thread needs to process the current node
      bool is_active = stack_ptr < my_required_stack_depth;
      if (is_active) {
        // this node is interested in the current subtree and will also have to
        // look at everything that will be put onto the stack to traverse this
        // subtree.
        my_required_stack_depth = std::numeric_limits<int>::max();
      }

      // process current node
      // Check the nodes parent_aabb. If it is too far away approximate using
      // taylor coefficients
      bool need_taylor_coefficients =
          is_active &&
          should_node_be_approximated(my_geometry, current_node.getAABB(),
                                      params.beta, my_ctx);

      uint32_t load_taylor_coefficients_mask =
          __ballot_sync(0xFFFFFFFF, need_taylor_coefficients);
      if (load_taylor_coefficients_mask > 0) {
        load_shared_cooperative<BackwardTaylorCoefficients>(
            &current_taylor_coefficients_cache[warp_id],
            params.node_coefficients + current_node_idx, lane_id);
        __syncwarp();
      }
      if (need_taylor_coefficients) {
        BackwardTaylorCoefficients &current_node_coefficients =
            current_taylor_coefficients_cache[warp_id];
        AABB parent_aabb = current_node.getAABB();
        // Do approximation
        PointNormal approx_grad_contribution =
            compute_node_gradient_approximation(
                my_geometry, parent_aabb.center_of_mass,
                current_node_coefficients.zero_order,
                current_node_coefficients.first_order,
                current_node_coefficients.second_order);
        if constexpr (ComputeGeometry) {
          kahan_add(my_gradient, approx_grad_contribution, geo_compensation);
        }

        // Remember that I have the full contribution of this node already.
        my_required_stack_depth = stack_ptr;
      }
      bool is_still_active = my_required_stack_depth > stack_ptr;
      uint32_t interest_mask = __ballot_sync(0xFFFFFFFF, is_still_active);
      if (interest_mask == 0) {
        // This subtree is done for all threads in the warp.
        continue;
      }
      // load leaf ptrs to shared memory
      bool is_leaf = lane_id < 8
                         ? current_node.getChildMeta(lane_id) == ChildType::LEAF
                         : false;
      uint32_t leaf_mask = __ballot_sync(0xFFFFFFFF, is_leaf);
      if (leaf_mask > 0) {
        load_shared_cooperative(&shared_leaf_ptrs[warp_id],
                                &params.bvh8_leaf_pointers[current_node_idx],
                                lane_id);
        __syncwarp();
      }

      // Go through all childs together
      uint32_t added_inner_node_counter = 0;
      for (uint32_t child_idx = 0; child_idx < 8; ++child_idx) {
        ChildType child_type = current_node.getChildMeta(child_idx);
        if (child_type == ChildType::EMPTY) {
          continue;
        }
        if (child_type == ChildType::LEAF) {
          uint32_t leaf_idx = shared_leaf_ptrs[warp_id].indices[child_idx];

          if (is_still_active) {
            for (uint32_t query_counter = 0; query_counter < LEAF_SIZE;
                 ++query_counter) {
              uint32_t query_idx = query_counter + leaf_idx * LEAF_SIZE;
              if (query_idx >= params.query_count) {
                break;
              }
              Vec3 query = Vec3::load(params.sorted_queries, query_idx,
                                      params.query_count);
              float grad_output = params.sorted_grad_outputs[query_idx];
              GeometryGradient<PointNormal> grad_contribution =
                  my_geometry.gradContributionOfQuery(query, grad_output,
                                                      my_ctx);

              if constexpr (ComputeGeometry) {
                kahan_add(my_gradient, grad_contribution.geometry,
                          geo_compensation);
              }
              kahan_add(my_epsilon, grad_contribution.epsilon,
                        eps_compensation);
            }
          }
        }

        else {
          // Child is inner node
          uint32_t child_node_idx =
              current_node.child_base + added_inner_node_counter;
          added_inner_node_counter++;
          if (lane_id == 0) {
            shared_stack[warp_id][stack_ptr] = child_node_idx;
          }
          stack_ptr++; // increment stack pointer for all lanes
        }
      } // child for
    } // traversal while
    // winding number computation is complete
    if (my_required_stack_depth >= 0) {
      if constexpr (PerPrimEps) {
        if (params.per_prim_eps.is_area_derived()) {
          my_geometry.apply_area_scale_chain_rule(
              my_gradient, my_epsilon, params.per_prim_eps.area_scale,
              params.norm.scale);
        }
      }
      // With a query split (atomic_out) several work items contribute to the
      // same geometry item, so partial results are accumulated atomically
      // into zero-initialised outputs.
      if constexpr (ComputeGeometry) {
        const float vals[6] = {my_gradient.n.x * params.norm.scale2,
                               my_gradient.n.y * params.norm.scale2,
                               my_gradient.n.z * params.norm.scale2,
                               my_gradient.p.x * params.norm.scale,
                               my_gradient.p.y * params.norm.scale,
                               my_gradient.p.z * params.norm.scale};
        float *g = params.gradients + original_geometry_idx * 6;
        if (params.atomic_out) {
#pragma unroll
          for (int k = 0; k < 6; ++k) {
            atomicAdd(g + k, vals[k]);
          }
        } else {
#pragma unroll
          for (int k = 0; k < 6; ++k) {
            g[k] = vals[k];
          }
        }
      }
      if (params.atomic_out) {
        atomicAdd(params.epsilon_gradients + original_geometry_idx, my_epsilon);
      } else {
        params.epsilon_gradients[original_geometry_idx] = my_epsilon;
      }
    }
  } // grid while
}

void winding_field_grad_wrt_point_normal(
    const WindingFieldGradWRTPointNormalParams &params, int device_id,
    const cudaStream_t &stream) {
  if (params.geometry_count == 0) {
    return;
  }

  const auto ctx = PointNormalContext::make(params.epsilon, params.scene_scale,
                                            params.dipole_kernel);
  const bool per_prim = params.per_prim_eps.is_active();
  if (params.query_count <= 32) {
    uint32_t threads = 256;
    uint32_t blocks = (params.geometry_count + threads - 1) / threads;
    auto launch_sl = [&]<bool CG, bool PP>() {
      winding_field_grad_wrt_geometry_point_normal_single_leaf_kernel<CG, PP>
          <<<blocks, threads, 0, stream>>>(
              params.points, params.normals, params.sort_indirections,
              params.sorted_queries, params.sorted_grad_outputs,
              params.query_count, params.geometry_count, params.gradients,
              params.epsilon_gradients, ctx, params.norm, params.per_prim_eps);
    };
    if (params.compute_geometry) {
      if (per_prim) {
        launch_sl.template operator()<true, true>();
      } else {
        launch_sl.template operator()<true, false>();
      }
    } else {
      if (per_prim) {
        launch_sl.template operator()<false, true>();
      } else {
        launch_sl.template operator()<false, false>();
      }
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  int threads = 128;
  int blocks_per_sm = 0;

  uint32_t global_device_counter_reset = 0;
  CUDA_CHECK(cudaMemcpyAsync(params.global_device_counter,
                             &global_device_counter_reset, sizeof(uint32_t),
                             cudaMemcpyHostToDevice, stream));

  auto query_occ = [&]<bool CG, bool PP>() {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm,
        winding_field_grad_wrt_geometry_point_normal_kernel<CG, PP>, threads,
        0);
  };
  if (params.compute_geometry) {
    if (per_prim) {
      query_occ.template operator()<true, true>();
    } else {
      query_occ.template operator()<true, false>();
    }
  } else {
    if (per_prim) {
      query_occ.template operator()<false, true>();
    } else {
      query_occ.template operator()<false, false>();
    }
  }

  int sm_count = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                                    device_id));
  int blocks = std::max(blocks_per_sm, 1) * sm_count;

  const uint32_t split = choose_query_split(params.geometry_count, blocks);
  uint32_t *frontier = make_query_frontier(
      params.bvh8_nodes, params.bvh8_leaf_pointers, split, stream);
  const bool atomic_out = split > 1;
  if (atomic_out) {
    if (params.compute_geometry) {
      CUDA_CHECK(cudaMemsetAsync(
          params.gradients, 0,
          size_t(params.geometry_count) * 6 * sizeof(float), stream));
    }
    CUDA_CHECK(cudaMemsetAsync(params.epsilon_gradients, 0,
                               size_t(params.geometry_count) * sizeof(float),
                               stream));
  }

  WindingFieldGradWrtPointNormalKernelParams kernel_params{
      .points = params.points,
      .normals = params.normals,
      .sort_indirections = params.sort_indirections,
      .bvh8_nodes = params.bvh8_nodes,
      .bvh8_leaf_pointers = params.bvh8_leaf_pointers,
      .node_coefficients = params.node_coefficients,
      .leaf_aabbs = params.leaf_aabbs,
      .sorted_grad_outputs = params.sorted_grad_outputs,
      .gradients = params.gradients,
      .epsilon_gradients = params.epsilon_gradients,
      .global_device_counter = params.global_device_counter,
      .sorted_queries = params.sorted_queries,
      .query_count = params.query_count,
      .geometry_count = params.geometry_count,
      .beta = params.beta,
      .reg_context = ctx,
      .norm = params.norm,
      .compute_geometry = params.compute_geometry,
      .frontier = frontier,
      .frontier_count = frontier + kFrontierCap,
      .geometry_tiles = (params.geometry_count + 31) / 32,
      .atomic_out = atomic_out,
      .per_prim_eps = params.per_prim_eps};
  auto launch = [&]<bool CG, bool PP>() {
    winding_field_grad_wrt_geometry_point_normal_kernel<CG, PP>
        <<<blocks, threads, 0, stream>>>(kernel_params);
  };
  if (params.compute_geometry) {
    if (per_prim) {
      launch.template operator()<true, true>();
    } else {
      launch.template operator()<true, false>();
    }
  } else {
    if (per_prim) {
      launch.template operator()<false, true>();
    } else {
      launch.template operator()<false, false>();
    }
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaFreeAsync(frontier, stream));
}

template <bool ComputeGeometry, bool PerPrimEps = false>
__global__ void winding_field_grad_wrt_geometry_triangle_single_leaf_kernel(
    const Triangle *__restrict__ triangles,
    const uint32_t *__restrict__ sort_indirections,
    const SoAView<Vec3> sorted_queries,
    const float *__restrict__ sorted_grad_outputs, const uint32_t query_count,
    const uint32_t geometry_count, float *__restrict__ gradients,
    float *__restrict__ epsilon_gradients, const typename Triangle::Context ctx,
    const SceneNormalization norm, const PerPrimEpsConfig per_prim_eps) {
  uint32_t my_geometry_idx = blockIdx.x * blockDim.x + threadIdx.x;

  __shared__ Vec3 shared_query[32];
  __shared__ float shared_grad_output[32];
  if (threadIdx.x < query_count) {
    shared_query[threadIdx.x] =
        Vec3::load(sorted_queries, threadIdx.x, query_count);
    shared_grad_output[threadIdx.x] = sorted_grad_outputs[threadIdx.x];
  }
  __syncthreads();

  if (my_geometry_idx >= geometry_count) {
    return;
  }

  uint32_t original_idx = sort_indirections[my_geometry_idx];
  const Triangle my_geometry = norm.to_normalized(triangles[original_idx]);
  const typename Triangle::Context my_ctx =
      PerPrimEps
          ? my_geometry.resolve_context(original_idx, ctx, per_prim_eps)
          : ctx;

  Triangle my_grad{.v0 = Vec3::zero(), .v1 = Vec3::zero(), .v2 = Vec3::zero()};
  float my_epsilon = 0.F;

  for (uint32_t i = 0; i < query_count; ++i) {
    GeometryGradient<Triangle> contrib = my_geometry.gradContributionOfQuery(
        shared_query[i], shared_grad_output[i], my_ctx);
    if constexpr (ComputeGeometry) {
      my_grad += contrib.geometry;
    }
    my_epsilon += contrib.epsilon;
  }

  if constexpr (PerPrimEps) {
    if (per_prim_eps.is_area_derived()) {
      my_geometry.apply_area_scale_chain_rule(
          my_grad, my_epsilon, per_prim_eps.area_scale, norm.scale);
    }
  }

  if constexpr (ComputeGeometry) {
    gradients[original_idx * 9] = my_grad.v0.x * norm.scale;
    gradients[original_idx * 9 + 1] = my_grad.v0.y * norm.scale;
    gradients[original_idx * 9 + 2] = my_grad.v0.z * norm.scale;
    gradients[original_idx * 9 + 3] = my_grad.v1.x * norm.scale;
    gradients[original_idx * 9 + 4] = my_grad.v1.y * norm.scale;
    gradients[original_idx * 9 + 5] = my_grad.v1.z * norm.scale;
    gradients[original_idx * 9 + 6] = my_grad.v2.x * norm.scale;
    gradients[original_idx * 9 + 7] = my_grad.v2.y * norm.scale;
    gradients[original_idx * 9 + 8] = my_grad.v2.z * norm.scale;
  }
  epsilon_gradients[original_idx] = my_epsilon;
}

// Parameter struct to save registers
struct WindingFieldGradWRTTriangleKernelParams {
  const Triangle *triangles;
  const uint32_t *sort_indirections;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const BackwardTaylorCoefficients *node_coefficients;
  const AABB *leaf_aabbs;
  const float *sorted_grad_outputs;
  float *gradients;
  float *epsilon_gradients;
  uint32_t *global_device_counter;
  SoAView<Vec3> sorted_queries;
  uint32_t query_count;
  uint32_t geometry_count;
  float beta;
  typename Triangle::Context reg_context;
  SceneNormalization norm;
  bool compute_geometry;
  PerPrimEpsConfig per_prim_eps{};
};

// Kernel signature using __grid_constant__
template <bool ComputeGeometry, bool PerPrimEps = false>
__global__ void
__launch_bounds__(128) winding_field_grad_wrt_geometry_triangle_kernel(
    __grid_constant__ const WindingFieldGradWRTTriangleKernelParams params) {
  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t lane_id = threadIdx.x % 32;

  // We split the geometry into tiles of 32 threads.
  // Each warp of 32 threads works on one tile at a time.
  // 4 warps per block
  // Each warp has its own shared traversal stack.
  __shared__ uint32_t shared_stack[4][64];
  __shared__ BVH8Node current_node_cache[4];
  __shared__ BackwardTaylorCoefficients current_taylor_coefficients_cache[4];
  __shared__ LeafPointers shared_leaf_ptrs[4];
  __shared__ Triangle shared_warp_geometry[4][32]; // Here not as registers
  uint32_t warp_tile_base;

  while (true) {
    // Claim a tile
    // Dynamic work balancing. Not all blocks will need the same amount of time
    // for their queries
    if (lane_id == 0) {
      warp_tile_base = atomicAdd(params.global_device_counter, 32);
    }
    warp_tile_base = __shfl_sync(0xFFFFFFFF, warp_tile_base, 0);

    if (warp_tile_base >= params.geometry_count) {
      // No more work for this warp
      break;
    }

    // keep track of what subtrees have been approximated for this geometry item
    int my_required_stack_depth = std::numeric_limits<int>::max();

    uint32_t my_geometry_idx = warp_tile_base + lane_id;

    typename Triangle::Context my_ctx = params.reg_context;
    if (my_geometry_idx >= params.geometry_count) {
      // This thread has no geometry, but still needs to help the others in the
      // warp with their computations
      my_required_stack_depth = -1;
      shared_warp_geometry[warp_id][lane_id] =
          Triangle{.v0 = Vec3::zero(), .v1 = Vec3::zero(), .v2 = Vec3::zero()};
    } else {
      // load geometry with sort indirections
      uint32_t original_geometry_idx =
          params.sort_indirections[my_geometry_idx];
      shared_warp_geometry[warp_id][lane_id] =
          params.norm.to_normalized(params.triangles[original_geometry_idx]);
      if constexpr (PerPrimEps) {
        my_ctx = shared_warp_geometry[warp_id][lane_id].resolve_context(
            original_geometry_idx, params.reg_context, params.per_prim_eps);
      }
    }
    Triangle my_gradient{
        .v0 = Vec3::zero(), .v1 = Vec3::zero(), .v2 = Vec3::zero()};
    Triangle geo_compensation{
        .v0 = Vec3::zero(), .v1 = Vec3::zero(), .v2 = Vec3::zero()};
    float my_epsilon = 0.F;
    float eps_compensation = 0.F;

    __syncwarp();

    // Always start traversal on root
    int stack_ptr = 0;
    if (lane_id == 0) {
      shared_stack[warp_id][stack_ptr] = 0;
    }
    stack_ptr++; // increment stack pointer for all lanes

    // Do traversal as full warps
    while (true) {
      // Check if stack is empty
      uint32_t stack_not_empty_mask = __ballot_sync(0xFFFFFFFF, stack_ptr > 0);
      // stop if all warps are done
      if (stack_not_empty_mask == 0) {
        break; // this tile is done
      }
      // warp leader pops next node into cache
      uint32_t current_node_idx;
      --stack_ptr; // decrement stack pointer for all lanes
      if (lane_id == 0) {
        current_node_idx = shared_stack[warp_id][stack_ptr];
      }
      // share current_node_idx with the rest
      current_node_idx = __shfl_sync(0xFFFFFFFF, current_node_idx, 0);
      // load current node to shared cache
      load_shared_cooperative<BVH8Node>(&current_node_cache[warp_id],
                                        params.bvh8_nodes + current_node_idx,
                                        lane_id);
      __syncwarp();

      const BVH8Node &current_node = current_node_cache[warp_id];

      // Check if this thread needs to process the current node
      bool is_active = stack_ptr < my_required_stack_depth;
      if (is_active) {
        // this node is interested in the current subtree and will also have to
        // look at everything that will be put onto the stack to traverse this
        // subtree.
        my_required_stack_depth = std::numeric_limits<int>::max();
      }

      // process current node
      // Check the nodes parent_aabb. If it is too far away approximate using
      // taylor coefficients
      bool need_taylor_coefficients =
          is_active &&
          should_node_be_approximated(shared_warp_geometry[warp_id][lane_id],
                                      current_node.getAABB(), params.beta,
                                      my_ctx);

      uint32_t load_taylor_coefficients_mask =
          __ballot_sync(0xFFFFFFFF, need_taylor_coefficients);
      if (load_taylor_coefficients_mask > 0) {
        load_shared_cooperative<BackwardTaylorCoefficients>(
            &current_taylor_coefficients_cache[warp_id],
            params.node_coefficients + current_node_idx, lane_id);
        __syncwarp();
      }
      if (need_taylor_coefficients) {
        BackwardTaylorCoefficients &current_node_coefficients =
            current_taylor_coefficients_cache[warp_id];
        AABB parent_aabb = current_node.getAABB();
        // Do approximation
        Triangle approx_grad_contribution = compute_node_gradient_approximation(
            shared_warp_geometry[warp_id][lane_id], parent_aabb.center_of_mass,
            current_node_coefficients.zero_order,
            current_node_coefficients.first_order,
            current_node_coefficients.second_order);
        if constexpr (ComputeGeometry) {
          kahan_add(my_gradient, approx_grad_contribution, geo_compensation);
        }

        // Remember that I have the full contribution of this node already.
        my_required_stack_depth = stack_ptr;
      }
      bool is_still_active = my_required_stack_depth > stack_ptr;
      uint32_t interest_mask = __ballot_sync(0xFFFFFFFF, is_still_active);
      if (interest_mask == 0) {
        // This subtree is done for all threads in the warp.
        continue;
      }
      // load leaf ptrs to shared memory
      bool is_leaf = lane_id < 8
                         ? current_node.getChildMeta(lane_id) == ChildType::LEAF
                         : false;
      uint32_t leaf_mask = __ballot_sync(0xFFFFFFFF, is_leaf);
      if (leaf_mask > 0) {
        load_shared_cooperative(&shared_leaf_ptrs[warp_id],
                                &params.bvh8_leaf_pointers[current_node_idx],
                                lane_id);
        __syncwarp();
      }

      // Go through all childs together
      uint32_t added_inner_node_counter = 0;
      for (uint32_t child_idx = 0; child_idx < 8; ++child_idx) {
        ChildType child_type = current_node.getChildMeta(child_idx);
        if (child_type == ChildType::EMPTY) {
          continue;
        }
        if (child_type == ChildType::LEAF) {
          uint32_t leaf_idx = shared_leaf_ptrs[warp_id].indices[child_idx];

          if (is_still_active) {
            for (uint32_t query_counter = 0; query_counter < LEAF_SIZE;
                 ++query_counter) {
              uint32_t query_idx = query_counter + leaf_idx * LEAF_SIZE;
              if (query_idx >= params.query_count) {
                break;
              }
              Vec3 query = Vec3::load(params.sorted_queries, query_idx,
                                      params.query_count);
              float grad_output = params.sorted_grad_outputs[query_idx];
              const GeometryGradient<Triangle> grad_contribution =
                  shared_warp_geometry[warp_id][lane_id]
                      .gradContributionOfQuery(query, grad_output, my_ctx);
              if constexpr (ComputeGeometry) {
                kahan_add(my_gradient, grad_contribution.geometry,
                          geo_compensation);
              }
              kahan_add(my_epsilon, grad_contribution.epsilon,
                        eps_compensation);
            }
          }
        } else {
          // Child is inner node
          uint32_t child_node_idx =
              current_node.child_base + added_inner_node_counter;
          added_inner_node_counter++;
          if (lane_id == 0) {
            shared_stack[warp_id][stack_ptr] = child_node_idx;
          }
          stack_ptr++; // increment stack pointer for all lanes
        }
      } // child for
    } // traversal while
    // winding number computation is complete
    if (my_required_stack_depth >= 0) {
      uint32_t original_geometry_idx =
          params.sort_indirections[my_geometry_idx];
      if constexpr (PerPrimEps) {
        if (params.per_prim_eps.is_area_derived()) {
          shared_warp_geometry[warp_id][lane_id].apply_area_scale_chain_rule(
              my_gradient, my_epsilon, params.per_prim_eps.area_scale,
              params.norm.scale);
        }
      }
      if constexpr (ComputeGeometry) {
        float *out_ptr = params.gradients + original_geometry_idx * 9;
        const auto *grad_ptr = reinterpret_cast<const float *>(&my_gradient);
#pragma unroll
        for (int i = 0; i < 9; ++i) {
          out_ptr[i] = grad_ptr[i] * params.norm.scale;
        }
      }
      params.epsilon_gradients[original_geometry_idx] = my_epsilon;
    }
  } // grid while
}

void winding_field_grad_wrt_triangle(
    const WindingFieldGradWRTTriangleParams &params, int device_id,
    const cudaStream_t &stream) {
  if (params.geometry_count == 0) {
    return;
  }

  const auto ctx = Triangle::Context::make(params.epsilon, params.scene_scale);
  const bool per_prim = params.per_prim_eps.is_active();

  if (params.query_count <= 32) {
    uint32_t threads = 256;
    uint32_t blocks = (params.geometry_count + threads - 1) / threads;
    auto launch_sl = [&]<bool CG, bool PP>() {
      winding_field_grad_wrt_geometry_triangle_single_leaf_kernel<CG, PP>
          <<<blocks, threads, 0, stream>>>(
              params.triangles, params.sort_indirections, params.sorted_queries,
              params.sorted_grad_outputs, params.query_count,
              params.geometry_count, params.gradients, params.epsilon_gradients,
              ctx, params.norm, params.per_prim_eps);
    };
    if (params.compute_geometry) {
      if (per_prim) {
        launch_sl.template operator()<true, true>();
      } else {
        launch_sl.template operator()<true, false>();
      }
    } else {
      if (per_prim) {
        launch_sl.template operator()<false, true>();
      } else {
        launch_sl.template operator()<false, false>();
      }
    }
    return;
  }

  int threads = 128;
  int blocks_per_sm = 0;

  uint32_t global_device_counter_reset = 0;
  CUDA_CHECK(cudaMemcpyAsync(params.global_device_counter,
                             &global_device_counter_reset, sizeof(uint32_t),
                             cudaMemcpyHostToDevice, stream));

  auto query_occ = [&]<bool CG, bool PP>() {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm,
        winding_field_grad_wrt_geometry_triangle_kernel<CG, PP>, threads, 0);
  };
  if (params.compute_geometry) {
    if (per_prim) {
      query_occ.template operator()<true, true>();
    } else {
      query_occ.template operator()<true, false>();
    }
  } else {
    if (per_prim) {
      query_occ.template operator()<false, true>();
    } else {
      query_occ.template operator()<false, false>();
    }
  }

  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, device_id);
  int blocks = blocks_per_sm * deviceProp.multiProcessorCount;

  WindingFieldGradWRTTriangleKernelParams kernel_params{
      .triangles = params.triangles,
      .sort_indirections = params.sort_indirections,
      .bvh8_nodes = params.bvh8_nodes,
      .bvh8_leaf_pointers = params.bvh8_leaf_pointers,
      .node_coefficients = params.node_coefficients,
      .leaf_aabbs = params.leaf_aabbs,
      .sorted_grad_outputs = params.sorted_grad_outputs,
      .gradients = params.gradients,
      .epsilon_gradients = params.epsilon_gradients,
      .global_device_counter = params.global_device_counter,
      .sorted_queries = params.sorted_queries,
      .query_count = params.query_count,
      .geometry_count = params.geometry_count,
      .beta = params.beta,
      .reg_context = ctx,
      .norm = params.norm,
      .compute_geometry = params.compute_geometry,
      .per_prim_eps = params.per_prim_eps};
  auto launch = [&]<bool CG, bool PP>() {
    winding_field_grad_wrt_geometry_triangle_kernel<CG, PP>
        <<<blocks, threads, 0, stream>>>(kernel_params);
  };
  if (params.compute_geometry) {
    if (per_prim) {
      launch.template operator()<true, true>();
    } else {
      launch.template operator()<true, false>();
    }
  } else {
    if (per_prim) {
      launch.template operator()<false, true>();
    } else {
      launch.template operator()<false, false>();
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

template void
winding_field<PointNormal>(const WindingFieldParams<PointNormal> &params,
                           int device_id, const cudaStream_t &stream);
template void
winding_field<Triangle>(const WindingFieldParams<Triangle> &params,
                        int device_id, const cudaStream_t &stream);
template void winding_field_grad_wrt_queries<PointNormal>(
    const WindingFieldGradWRTQueryParams<PointNormal> &params, int device_id,
    const cudaStream_t &stream);
template void winding_field_grad_wrt_queries<Triangle>(
    const WindingFieldGradWRTQueryParams<Triangle> &params, int device_id,
    const cudaStream_t &stream);

template <uint32_t D>
constexpr uint32_t components_per_thread = (D > 32U) ? 4U : (D < 2U ? D : 2U);

template <uint32_t D>
constexpr uint32_t threads_per_query =
    (D + components_per_thread<D> - 1U) / components_per_thread<D>;

template <uint32_t D>
constexpr uint32_t queries_per_warp = 32U / threads_per_query<D>;

static_assert(threads_per_query<128> <= 32,
              "D too large for warp-cooperative traversal");

//
// Forward: payload winding field
template <IsGeometry Geometry, uint32_t D, bool UseKahan>
__global__ void __launch_bounds__(128) payload_field_kernel(
    const Vec3 *__restrict__ queries,
    const uint32_t *__restrict__ sort_indirections,
    const BVH8Node *__restrict__ bvh8_nodes,
    const LeafPointers *__restrict__ bvh8_leaf_pointers,
    const PayloadTaylorCoefficientsF16<D> *__restrict__ node_coefficients,
    const PayloadTaylorCoefficientsF16<D> *__restrict__ leaf_coefficients,
    const AABB *__restrict__ leaf_aabbs,
    const SoAView<Geometry> sorted_geometry,
    const float *__restrict__ sorted_payload, const uint32_t payload_dim_user,
    const uint32_t query_count, const uint32_t geometry_count,
    float *__restrict__ out_payload,
    uint32_t *__restrict__ global_device_counter, const float beta_2,
    const typename Geometry::Context ctx, const SceneNormalization norm,
    const PerPrimEpsConfig per_prim_eps) {

  constexpr uint32_t COMPONENTS_PER_THREAD = components_per_thread<D>;
  constexpr uint32_t THREADS_PER_QUERY = threads_per_query<D>;
  constexpr uint32_t QUERIES_PER_WARP = queries_per_warp<D>;

  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t lane_id = threadIdx.x % 32;
  const uint32_t my_query_slot = lane_id / THREADS_PER_QUERY;
  const uint32_t my_dblock = lane_id % THREADS_PER_QUERY;

  const uint32_t my_d0 = my_dblock * COMPONENTS_PER_THREAD;
  const uint32_t my_d_count =
      (my_d0 >= payload_dim_user)
          ? 0U
          : min(COMPONENTS_PER_THREAD, payload_dim_user - my_d0);

  __shared__ uint32_t shared_stack[4][64];
  __shared__ BVH8Node current_node_cache[4];
  __shared__ PayloadTaylorCoefficientsF16<D> current_coeff_cache[4];
  __shared__ LeafPointers shared_leaf_ptrs[4];
  __shared__ float w_leaf_values[4][32];

  uint32_t warp_tile_base;

  while (true) {
    if (lane_id == 0) {
      warp_tile_base = atomicAdd(global_device_counter, QUERIES_PER_WARP);
    }
    warp_tile_base = __shfl_sync(0xFFFFFFFF, warp_tile_base, 0);
    if (warp_tile_base >= query_count)
      break;

    int my_required_stack_depth = std::numeric_limits<int>::max();
    const uint32_t my_query_idx = warp_tile_base + my_query_slot;
    Vec3 my_query{.x = 0.F, .y = 0.F, .z = 0.F};
    uint32_t original_query_idx = 0xFFFFFFFF;
    if (my_query_idx >= query_count) {
      my_required_stack_depth = -1;
    } else {
      original_query_idx = sort_indirections[my_query_idx];
      my_query = norm.to_normalized(queries[original_query_idx]);
    }

    float acc[COMPONENTS_PER_THREAD];
    float acc_comp[COMPONENTS_PER_THREAD];
#pragma unroll
    for (uint32_t c = 0; c < COMPONENTS_PER_THREAD; ++c) {
      acc[c] = 0.F;
      acc_comp[c] = 0.F;
    }

    int stack_ptr = 0;
    if (lane_id == 0)
      shared_stack[warp_id][stack_ptr] = 0;
    stack_ptr++;
    const float two_eps = ctx.reg_band();
    while (true) {
      uint32_t stack_not_empty_mask = __ballot_sync(0xFFFFFFFF, stack_ptr > 0);
      if (stack_not_empty_mask == 0)
        break;

      uint32_t current_node_idx;
      --stack_ptr;
      if (lane_id == 0)
        current_node_idx = shared_stack[warp_id][stack_ptr];
      current_node_idx = __shfl_sync(0xFFFFFFFF, current_node_idx, 0);
      load_shared_cooperative<BVH8Node>(&current_node_cache[warp_id],
                                        bvh8_nodes + current_node_idx, lane_id);
      __syncwarp();

      const BVH8Node &current_node = current_node_cache[warp_id];

      bool is_active = stack_ptr < my_required_stack_depth;
      if (is_active)
        my_required_stack_depth = std::numeric_limits<int>::max();

      const float node_reg_band =
          per_prim_eps.node_max_band != nullptr
              ? per_prim_eps.node_max_band[current_node_idx]
              : two_eps;
      bool need_coeffs =
          is_active &&
          should_node_be_approximated(my_query, current_node.getAABB(), beta_2,
                                      node_reg_band);

      uint32_t load_mask = __ballot_sync(0xFFFFFFFF, need_coeffs);
      if (load_mask > 0) {
        load_shared_cooperative<PayloadTaylorCoefficientsF16<D>>(
            &current_coeff_cache[warp_id], node_coefficients + current_node_idx,
            lane_id);
        __syncwarp();
      }

      if (need_coeffs) {
        const AABB node_aabb = current_node.getAABB();
        const Vec3 com = node_aabb.center_of_mass;
        const Vec3 r = com - my_query;
        const float inv_R = r.inv_length();
        const Vec3_f16 r_hat = Vec3_f16::from_float(r * inv_R);
        const float inv_R2 = inv_R * inv_R;
        const float inv_R3 = inv_R2 * inv_R;
        const float inv_R4 = inv_R3 * inv_R;
        constexpr float INV_4PI = 0.07957747154F;
        const float f0 = INV_4PI * inv_R2;
        const float f1 = INV_4PI * inv_R3;
        const float f2 = INV_4PI * inv_R4;

#pragma unroll
        for (uint32_t c = 0; c < COMPONENTS_PER_THREAD; ++c) {
          if (c >= my_d_count) {
            break;
          }
          const uint32_t d = my_d0 + c;
          const auto &coeffs = current_coeff_cache[warp_id];
          float v =
              computeZeroOrderContribution(coeffs.getZeroOrder(d), r_hat) *
              (f0 * coeffs.getZeroScale(d));
          v += computeFirstOrderContribution(coeffs.getFirstOrder(d), r_hat) *
               (f1 * coeffs.getFirstScale(d));
          v += computeSecondOrderContribution(coeffs.getSecondOrder(d), r_hat) *
               f2;
          payload_accum_scalar<UseKahan>(acc[c], acc_comp[c], v);
        }
        my_required_stack_depth = stack_ptr;
      }

      bool is_still_active = my_required_stack_depth > stack_ptr;
      uint32_t interest_mask = __ballot_sync(0xFFFFFFFF, is_still_active);
      if (interest_mask == 0)
        continue;

      bool is_leaf = lane_id < 8
                         ? current_node.getChildMeta(lane_id) == ChildType::LEAF
                         : false;
      uint32_t leaf_mask = __ballot_sync(0xFFFFFFFF, is_leaf);
      if (leaf_mask > 0) {
        load_shared_cooperative(&shared_leaf_ptrs[warp_id],
                                &bvh8_leaf_pointers[current_node_idx], lane_id);
        __syncwarp();
      }

      uint32_t added_inner_node_counter = 0;
      for (uint32_t child_idx = 0; child_idx < 8; ++child_idx) {
        ChildType child_type = current_node.getChildMeta(child_idx);
        if (child_type == ChildType::EMPTY)
          continue;

        if (child_type == ChildType::LEAF) {
          const uint32_t leaf_idx =
              shared_leaf_ptrs[warp_id].indices[child_idx];
          const AABB child_aabb = leaf_aabbs[leaf_idx];

          const float leaf_reg_band =
              per_prim_eps.leaf_max_band != nullptr
                  ? per_prim_eps.leaf_max_band[leaf_idx]
                  : two_eps;
          bool need_leaf_coeffs =
              is_still_active &&
              should_node_be_approximated(my_query, child_aabb, beta_2,
                                          leaf_reg_band);
          uint32_t load_mask_l = __ballot_sync(0xFFFFFFFF, need_leaf_coeffs);
          if (load_mask_l > 0) {
            load_shared_cooperative<PayloadTaylorCoefficientsF16<D>>(
                &current_coeff_cache[warp_id], leaf_coefficients + leaf_idx,
                lane_id);
            __syncwarp();
          }

          bool detail_needed = true;
          if (need_leaf_coeffs) {
            const Vec3 com = child_aabb.center_of_mass;
            const Vec3 r = com - my_query;
            const float inv_R = r.inv_length();
            const Vec3_f16 r_hat = Vec3_f16::from_float(r * inv_R);
            const float inv_R2 = inv_R * inv_R;
            const float inv_R3 = inv_R2 * inv_R;
            const float inv_R4 = inv_R3 * inv_R;
            constexpr float INV_4PI = 0.07957747154F;
            const float f0 = INV_4PI * inv_R2;
            const float f1 = INV_4PI * inv_R3;
            const float f2 = INV_4PI * inv_R4;
#pragma unroll
            for (uint32_t c = 0; c < COMPONENTS_PER_THREAD; ++c) {
              if (c >= my_d_count) {
                break;
              }
              const uint32_t d = my_d0 + c;
              const auto &coeffs = current_coeff_cache[warp_id];
              float v =
                  computeZeroOrderContribution(coeffs.getZeroOrder(d), r_hat) *
                  (f0 * coeffs.getZeroScale(d));
              v += computeFirstOrderContribution(coeffs.getFirstOrder(d),
                                                 r_hat) *
                   (f1 * coeffs.getFirstScale(d));
              v += computeSecondOrderContribution(coeffs.getSecondOrder(d),
                                                  r_hat) *
                   f2;
              payload_accum_scalar<UseKahan>(acc[c], acc_comp[c], v);
            }
            detail_needed = false;
          }

          uint32_t detail_mask =
              __ballot_sync(0xFFFFFFFF, detail_needed && is_still_active);
          if (detail_mask == 0) {
            continue;
          }

          const uint32_t my_geom_idx = leaf_idx * 32 + lane_id;
          const bool my_geom_in_bounds = my_geom_idx < geometry_count;
          Geometry my_geometry =
              Geometry::load(sorted_geometry, my_geom_idx, geometry_count);

          while (detail_mask > 0) {
            const int leader_lane = __ffs(detail_mask) - 1;
            const uint32_t leader_slot = leader_lane / THREADS_PER_QUERY;
            const uint32_t group_clear =
                ((THREADS_PER_QUERY == 32U)
                     ? 0xFFFFFFFFU
                     : (((1U << THREADS_PER_QUERY) - 1U)
                        << (leader_slot * THREADS_PER_QUERY)));
            detail_mask &= ~group_clear;

            const Vec3 shared_query{
                .x = __shfl_sync(0xFFFFFFFF, my_query.x, leader_lane),
                .y = __shfl_sync(0xFFFFFFFF, my_query.y, leader_lane),
                .z = __shfl_sync(0xFFFFFFFF, my_query.z, leader_lane),
            };

            const auto my_ctx =
                (my_geom_in_bounds && per_prim_eps.is_active())
                    ? my_geometry.resolve_context(my_geom_idx, ctx,
                                                  per_prim_eps)
                    : ctx;
            float my_w = 0.F;
            if (my_geom_in_bounds) {
              my_w = my_geometry.contributionToQuery(shared_query, my_ctx);
            }
            w_leaf_values[warp_id][lane_id] = my_w;
            __syncwarp();

            // CHANGED — v_j reads bucket-stride zero-padded sorted_payload,
            //           inner loop bounded by my_d_count
            if (my_query_slot == leader_slot) {
              const float *my_v_base = sorted_payload + my_d0;
              for (uint32_t j = 0; j < LEAF_SIZE; ++j) {
                if (leaf_idx * LEAF_SIZE + j >= geometry_count) {
                  break;
                }
                const float w_j = w_leaf_values[warp_id][j];
                const float *v_j =
                    my_v_base +
                    (static_cast<size_t>(leaf_idx * LEAF_SIZE + j) * D);

                for (uint32_t c = 0; c < COMPONENTS_PER_THREAD; ++c) {

                  if (c < my_d_count) {
                    payload_accum_fma<UseKahan>(acc[c], acc_comp[c], w_j,
                                                v_j[c]);
                  }
                }
              }
            }
            __syncwarp();
          }
        } else {
          const uint32_t child_node_idx =
              current_node.child_base + added_inner_node_counter;
          added_inner_node_counter++;
          if (lane_id == 0) {
            shared_stack[warp_id][stack_ptr] = child_node_idx;
          }
          stack_ptr++;
        }
      }
    }

    if (my_required_stack_depth >= 0 && my_d_count > 0) {
      float *out = out_payload +
                   static_cast<size_t>(original_query_idx) * payload_dim_user +
                   my_d0;
#pragma unroll
      for (uint32_t c = 0; c < COMPONENTS_PER_THREAD; ++c) {
        if (c >= my_d_count) {
          break;
        }
        out[c] = acc[c];
      }
    }
  }
}

// ===========================================================================
// Single-leaf fallback (geometry_count <= 32)
// ===========================================================================
template <IsGeometry Geometry, uint32_t D, bool UseKahan>
__global__ void payload_field_single_leaf_kernel(
    const Vec3 *__restrict__ queries,
    const uint32_t *__restrict__ sort_indirections,
    const SoAView<Geometry> sorted_geometry,
    const float *__restrict__ sorted_payload, const uint32_t payload_dim_user,
    const uint32_t query_count, const uint32_t geometry_count,
    float *__restrict__ out_payload, const typename Geometry::Context ctx,
    const SceneNormalization norm, const PerPrimEpsConfig per_prim_eps) {

  constexpr uint32_t COMPONENTS_PER_THREAD = components_per_thread<D>;
  constexpr uint32_t THREADS_PER_QUERY = threads_per_query<D>;
  constexpr uint32_t QUERIES_PER_WARP = 32U / THREADS_PER_QUERY;

  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t lane_id = threadIdx.x % 32;
  const uint32_t my_query_slot = lane_id / THREADS_PER_QUERY;
  const uint32_t my_d0 = (lane_id % THREADS_PER_QUERY) * COMPONENTS_PER_THREAD;
  const uint32_t my_d_count =
      (my_d0 >= payload_dim_user)
          ? 0U
          : min(COMPONENTS_PER_THREAD, payload_dim_user - my_d0);

  __shared__ Geometry shared_geometry[32];
  __shared__ float w_leaf_values[8][32];

  if (threadIdx.x < geometry_count) {
    shared_geometry[threadIdx.x] =
        Geometry::load(sorted_geometry, threadIdx.x, geometry_count);
  }
  __syncthreads();

  const uint32_t warps_per_block = blockDim.x / 32;
  const uint32_t warp_tile_base =
      blockIdx.x * warps_per_block * QUERIES_PER_WARP +
      warp_id * QUERIES_PER_WARP;
  const uint32_t my_query_idx = warp_tile_base + my_query_slot;

  // Keep thread alive for __shfl_sync even when it has no query.
  const bool my_active = my_query_idx < query_count;
  Vec3 my_query{.x = 0.F, .y = 0.F, .z = 0.F};
  uint32_t original_idx = 0xFFFFFFFF;
  if (my_active) {
    original_idx = sort_indirections[my_query_idx];
    my_query = norm.to_normalized(queries[original_idx]);
  }

  float acc[COMPONENTS_PER_THREAD];
  float acc_comp[COMPONENTS_PER_THREAD];
#pragma unroll
  for (uint32_t c = 0; c < COMPONENTS_PER_THREAD; ++c) {
    acc[c] = 0.F;
    acc_comp[c] = 0.F;
  }

  for (uint32_t leader_slot = 0; leader_slot < QUERIES_PER_WARP;
       ++leader_slot) {
    const uint32_t leader_lane = leader_slot * THREADS_PER_QUERY;
    if ((warp_tile_base + leader_slot) >= query_count) {
      continue;
    }

    const Vec3 shared_query{
        .x = __shfl_sync(0xFFFFFFFF, my_query.x, leader_lane),
        .y = __shfl_sync(0xFFFFFFFF, my_query.y, leader_lane),
        .z = __shfl_sync(0xFFFFFFFF, my_query.z, leader_lane),
    };

    float my_w = 0.F;
    if (lane_id < geometry_count) {
      const auto p_ctx =
          per_prim_eps.is_active()
              ? shared_geometry[lane_id].resolve_context(lane_id, ctx,
                                                         per_prim_eps)
              : ctx;
      my_w = shared_geometry[lane_id].contributionToQuery(shared_query, p_ctx);
    }
    w_leaf_values[warp_id][lane_id] = my_w;
    __syncwarp();

    if (my_query_slot == leader_slot) {
      for (uint32_t j = 0; j < geometry_count; ++j) {
        const float w_j = w_leaf_values[warp_id][j];
        const float *v_j = sorted_payload + my_d0 + static_cast<size_t>(j) * D;
#pragma unroll
        for (uint32_t c = 0; c < COMPONENTS_PER_THREAD; ++c) {
          if (c >= my_d_count) {
            break;
          }
          payload_accum_fma<UseKahan>(acc[c], acc_comp[c], w_j, v_j[c]);
        }
      }
    }
    __syncwarp();
  }

  if (my_active && my_d_count > 0) {
    float *out = out_payload +
                 static_cast<size_t>(original_idx) * payload_dim_user + my_d0;
#pragma unroll
    for (uint32_t c = 0; c < COMPONENTS_PER_THREAD; ++c) {
      if (c >= my_d_count) {
        break;
      }
      out[c] = acc[c];
    }
  }
}

template <IsGeometry Geometry, uint32_t D>
void payload_field(const PayloadFieldParams<Geometry, D> &params, int device_id,
                   cudaStream_t stream, bool use_kahan) {
  if (params.query_count == 0) {
    return;
  }

  const auto ctx = Geometry::Context::make(params.epsilon, params.scene_scale,
                                           params.dipole_kernel);

  if (params.geometry_count <= 32) {
    constexpr uint32_t threads = 256;
    constexpr uint32_t Q = queries_per_warp<D>;
    const uint32_t warps_per_block = threads / 32;
    const uint32_t queries_per_block = warps_per_block * Q;
    const uint32_t blocks =
        (params.query_count + queries_per_block - 1) / queries_per_block;
    if (use_kahan) {
      payload_field_single_leaf_kernel<Geometry, D, true>
          <<<blocks, threads, 0, stream>>>(
              params.queries, params.sort_indirections, params.sorted_geometry,
              params.sorted_payload, params.payload_dim_user,
              params.query_count, params.geometry_count, params.out_payload,
              ctx, params.norm, params.per_prim_eps);
    } else {
      payload_field_single_leaf_kernel<Geometry, D, false>
          <<<blocks, threads, 0, stream>>>(
              params.queries, params.sort_indirections, params.sorted_geometry,
              params.sorted_payload, params.payload_dim_user,
              params.query_count, params.geometry_count, params.out_payload,
              ctx, params.norm, params.per_prim_eps);
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  const float beta_2 = params.beta * params.beta;
  constexpr int threads = 128;

  uint32_t global_device_counter_reset = 0;
  CUDA_CHECK(cudaMemcpyAsync(params.global_device_counter,
                             &global_device_counter_reset, sizeof(uint32_t),
                             cudaMemcpyHostToDevice, stream));

  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, device_id);

  int blocks_per_sm = 0;
  if (use_kahan) {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, payload_field_kernel<Geometry, D, true>, threads, 0);
    int blocks = blocks_per_sm * deviceProp.multiProcessorCount;
    payload_field_kernel<Geometry, D, true><<<blocks, threads, 0, stream>>>(
        params.queries, params.sort_indirections, params.bvh8_nodes,
        params.bvh8_leaf_pointers, params.node_coefficients,
        params.leaf_coefficients, params.leaf_aabbs, params.sorted_geometry,
        params.sorted_payload, params.payload_dim_user, params.query_count,
        params.geometry_count, params.out_payload, params.global_device_counter,
        beta_2, ctx, params.norm, params.per_prim_eps);
  } else {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, payload_field_kernel<Geometry, D, false>, threads, 0);
    int blocks = blocks_per_sm * deviceProp.multiProcessorCount;
    payload_field_kernel<Geometry, D, false><<<blocks, threads, 0, stream>>>(
        params.queries, params.sort_indirections, params.bvh8_nodes,
        params.bvh8_leaf_pointers, params.node_coefficients,
        params.leaf_coefficients, params.leaf_aabbs, params.sorted_geometry,
        params.sorted_payload, params.payload_dim_user, params.query_count,
        params.geometry_count, params.out_payload, params.global_device_counter,
        beta_2, ctx, params.norm, params.per_prim_eps);
  }
  CUDA_CHECK(cudaGetLastError());
}

template <IsGeometry Geometry, uint32_t D, bool UseKahan>
__global__ void __launch_bounds__(128) payload_field_grad_wrt_query_kernel(
    const Vec3 *__restrict__ queries,
    const uint32_t *__restrict__ sort_indirections,
    const BVH8Node *__restrict__ bvh8_nodes,
    const LeafPointers *__restrict__ bvh8_leaf_pointers,
    const PayloadTaylorCoefficientsF16<D> *__restrict__ node_coefficients,
    const PayloadTaylorCoefficientsF16<D> *__restrict__ leaf_coefficients,
    const AABB *__restrict__ leaf_aabbs,
    const SoAView<Geometry> sorted_geometry,
    const float *__restrict__ sorted_payload,
    const uint32_t payload_dim_user, // NEW
    const float *__restrict__ grad_output, const uint32_t query_count,
    const uint32_t geometry_count, float *__restrict__ out_query_gradients,
    uint32_t *__restrict__ global_device_counter, const float beta_2,
    const typename Geometry::Context ctx, const SceneNormalization norm,
    const PerPrimEpsConfig per_prim_eps) {

  constexpr uint32_t COMPONENTS_PER_THREAD = components_per_thread<D>;
  constexpr uint32_t THREADS_PER_QUERY = threads_per_query<D>;
  constexpr uint32_t QUERIES_PER_WARP = queries_per_warp<D>;

  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t lane_id = threadIdx.x % 32;
  const uint32_t my_query_slot = lane_id / THREADS_PER_QUERY;
  const uint32_t my_dblock = lane_id % THREADS_PER_QUERY;
  const uint32_t my_d0 = my_dblock * COMPONENTS_PER_THREAD;
  const uint32_t my_d_count =
      (my_d0 >= payload_dim_user)
          ? 0U
          : min(COMPONENTS_PER_THREAD, payload_dim_user - my_d0);

  __shared__ uint32_t shared_stack[4][64];
  __shared__ BVH8Node current_node_cache[4];
  __shared__ PayloadTaylorCoefficientsF16<D> current_coeff_cache[4];
  __shared__ LeafPointers shared_leaf_ptrs[4];
  __shared__ float4 grad_leaf_values[4][32];

  uint32_t warp_tile_base;

  while (true) { // warp tiles
    if (lane_id == 0) {
      warp_tile_base = atomicAdd(global_device_counter, QUERIES_PER_WARP);
    }
    warp_tile_base = __shfl_sync(0xFFFFFFFF, warp_tile_base, 0);
    if (warp_tile_base >= query_count) {
      break;
    }

    int my_required_stack_depth = std::numeric_limits<int>::max();
    const uint32_t my_query_idx = warp_tile_base + my_query_slot;
    Vec3 my_query{.x = 0.F, .y = 0.F, .z = 0.F};
    uint32_t original_query_idx = 0xFFFFFFFF;
    float g_block[COMPONENTS_PER_THREAD];
#pragma unroll
    for (uint32_t c = 0; c < COMPONENTS_PER_THREAD; ++c)
      g_block[c] = 0.F;

    if (my_query_idx >= query_count) {
      my_required_stack_depth = -1;
    } else {
      original_query_idx = sort_indirections[my_query_idx];
      my_query = norm.to_normalized(queries[original_query_idx]);
      const float *g_full =
          grad_output +
          static_cast<size_t>(original_query_idx) * payload_dim_user + my_d0;
#pragma unroll
      for (uint32_t c = 0; c < COMPONENTS_PER_THREAD; ++c) {
        if (c < my_d_count) {
          g_block[c] = g_full[c];
        }
      }
    }

    Vec3 acc_grad = Vec3::zero();
    Vec3 acc_grad_comp = Vec3::zero();

    int stack_ptr = 0;
    if (lane_id == 0)
      shared_stack[warp_id][stack_ptr] = 0;
    stack_ptr++;
    const float two_eps = ctx.reg_band();

    while (true) { // traversal
      uint32_t stack_not_empty_mask = __ballot_sync(0xFFFFFFFF, stack_ptr > 0);
      if (stack_not_empty_mask == 0) {
        break;
      }

      uint32_t current_node_idx;
      --stack_ptr;
      if (lane_id == 0) {
        current_node_idx = shared_stack[warp_id][stack_ptr];
      }
      current_node_idx = __shfl_sync(0xFFFFFFFF, current_node_idx, 0);
      load_shared_cooperative<BVH8Node>(&current_node_cache[warp_id],
                                        bvh8_nodes + current_node_idx, lane_id);
      __syncwarp();
      const BVH8Node &current_node = current_node_cache[warp_id];

      bool is_active = stack_ptr < my_required_stack_depth;
      if (is_active) {
        my_required_stack_depth = std::numeric_limits<int>::max();
      }

      const float node_reg_band =
          per_prim_eps.node_max_band != nullptr
              ? per_prim_eps.node_max_band[current_node_idx]
              : two_eps;
      bool need_coeffs =
          is_active &&
          should_node_be_approximated(my_query, current_node.getAABB(), beta_2,
                                      node_reg_band);
      uint32_t load_mask = __ballot_sync(0xFFFFFFFF, need_coeffs);
      if (load_mask > 0) {
        load_shared_cooperative<PayloadTaylorCoefficientsF16<D>>(
            &current_coeff_cache[warp_id], node_coefficients + current_node_idx,
            lane_id);
        __syncwarp();
      }

      if (need_coeffs) {
        const auto &coeffs = current_coeff_cache[warp_id];
        Vec3 tilde_0 = Vec3::zero();
        Mat3x3 tilde_1 = Mat3x3::zero();
        Tensor3_compressed tilde_2 = Tensor3_compressed::zero();

#pragma unroll
        for (uint32_t c = 0; c < COMPONENTS_PER_THREAD; ++c) {
          if (c >= my_d_count) {
            break;
          }
          const float g = g_block[c];
          const uint32_t d = my_d0 + c;
          tilde_0 += (g * coeffs.getZeroScale(d)) *
                     Vec3::from_f16(coeffs.getZeroOrder(d));
          tilde_1 += (g * coeffs.getFirstScale(d)) *
                     Mat3x3::from_f16(coeffs.getFirstOrder(d));
          tilde_2 +=
              g * Tensor3_compressed::from_bf16(coeffs.getSecondOrder(d));
        }
        int8_t e0 = 0;
        int8_t e1 = 0;
        const Vec3_f16 t0_h =
            winder_fp16_detail::quantize_vec3_f16(tilde_0, e0);
        const Mat3x3_f16 t1_h =
            winder_fp16_detail::quantize_mat3x3_f16(tilde_1, e1);
        Vec3 approx_grad = compute_node_query_grad_approximation(
            my_query, current_node.getAABB().center_of_mass, t0_h, t1_h,
            Tensor3_bf16_compressed::from_float(tilde_2),
            winder_fp16_detail::exp2_from_i8(e0),
            winder_fp16_detail::exp2_from_i8(e1));
        if constexpr (UseKahan) {
          kahan_add(acc_grad, approx_grad, acc_grad_comp);
        } else {
          acc_grad += approx_grad;
        }
        my_required_stack_depth = stack_ptr;
      }

      bool is_still_active = my_required_stack_depth > stack_ptr;
      uint32_t interest_mask = __ballot_sync(0xFFFFFFFF, is_still_active);
      if (interest_mask == 0) {
        continue;
      }

      bool is_leaf = lane_id < 8
                         ? current_node.getChildMeta(lane_id) == ChildType::LEAF
                         : false;
      uint32_t leaf_mask = __ballot_sync(0xFFFFFFFF, is_leaf);
      if (leaf_mask > 0) {
        load_shared_cooperative(&shared_leaf_ptrs[warp_id],
                                &bvh8_leaf_pointers[current_node_idx], lane_id);
        __syncwarp();
      }

      uint32_t added_inner_node_counter = 0;
      for (uint32_t child_idx = 0; child_idx < 8; ++child_idx) {
        ChildType child_type = current_node.getChildMeta(child_idx);
        if (child_type == ChildType::EMPTY) {
          continue;
        }

        if (child_type == ChildType::LEAF) {
          const uint32_t leaf_idx =
              shared_leaf_ptrs[warp_id].indices[child_idx];
          const AABB child_aabb = leaf_aabbs[leaf_idx];

          const float leaf_reg_band =
              per_prim_eps.leaf_max_band != nullptr
                  ? per_prim_eps.leaf_max_band[leaf_idx]
                  : two_eps;
          bool need_leaf_coeffs =
              is_still_active &&
              should_node_be_approximated(my_query, child_aabb, beta_2,
                                          leaf_reg_band);
          uint32_t load_mask_l = __ballot_sync(0xFFFFFFFF, need_leaf_coeffs);
          if (load_mask_l > 0) {
            load_shared_cooperative<PayloadTaylorCoefficientsF16<D>>(
                &current_coeff_cache[warp_id], leaf_coefficients + leaf_idx,
                lane_id);
            __syncwarp();
          }

          bool detail_needed = true;
          if (need_leaf_coeffs) {
            const auto &coeffs = current_coeff_cache[warp_id];
            Vec3 tilde_0 = Vec3::zero();
            Mat3x3 tilde_1 = Mat3x3::zero();
            Tensor3_compressed tilde_2 = Tensor3_compressed::zero();
            // #pragma unroll
            for (uint32_t c = 0; c < COMPONENTS_PER_THREAD; ++c) {
              if (c >= my_d_count) {
                break;
              }
              const float g = g_block[c];
              const uint32_t d = my_d0 + c;
              tilde_0 += (g * coeffs.getZeroScale(d)) *
                         Vec3::from_f16(coeffs.getZeroOrder(d));
              tilde_1 += (g * coeffs.getFirstScale(d)) *
                         Mat3x3::from_f16(coeffs.getFirstOrder(d));
              tilde_2 +=
                  g * Tensor3_compressed::from_bf16(coeffs.getSecondOrder(d));
            }
            int8_t e0 = 0;
            int8_t e1 = 0;
            const Vec3_f16 t0_h =
                winder_fp16_detail::quantize_vec3_f16(tilde_0, e0);
            const Mat3x3_f16 t1_h =
                winder_fp16_detail::quantize_mat3x3_f16(tilde_1, e1);
            Vec3 approx_grad = compute_node_query_grad_approximation(
                my_query, child_aabb.center_of_mass, t0_h, t1_h,
                Tensor3_bf16_compressed::from_float(tilde_2),
                winder_fp16_detail::exp2_from_i8(e0),
                winder_fp16_detail::exp2_from_i8(e1));

            if constexpr (UseKahan) {
              kahan_add(acc_grad, approx_grad, acc_grad_comp);
            } else {
              acc_grad += approx_grad;
            }
            detail_needed = false;
          }

          uint32_t detail_mask =
              __ballot_sync(0xFFFFFFFF, detail_needed && is_still_active);
          if (detail_mask == 0) {
            continue;
          }

          const uint32_t my_geom_idx = leaf_idx * 32 + lane_id;
          const bool my_geom_in_bounds = my_geom_idx < geometry_count;
          Geometry my_geometry =
              Geometry::load(sorted_geometry, my_geom_idx, geometry_count);

          while (detail_mask > 0) {
            const int leader_lane = __ffs(detail_mask) - 1;
            const uint32_t leader_slot = leader_lane / THREADS_PER_QUERY;
            const uint32_t group_mask =
                ((THREADS_PER_QUERY >= 32U)
                     ? 0xFFFFFFFFU
                     : (((1U << THREADS_PER_QUERY) - 1U)
                        << (leader_slot * THREADS_PER_QUERY)));
            detail_mask &= ~group_mask;

            const Vec3 shared_query{
                .x = __shfl_sync(0xFFFFFFFF, my_query.x, leader_lane),
                .y = __shfl_sync(0xFFFFFFFF, my_query.y, leader_lane),
                .z = __shfl_sync(0xFFFFFFFF, my_query.z, leader_lane),
            };

            const auto my_ctx =
                (my_geom_in_bounds && per_prim_eps.is_active())
                    ? my_geometry.resolve_context(my_geom_idx, ctx,
                                                  per_prim_eps)
                    : ctx;
            Vec3 my_grad = Vec3::zero();
            if (my_geom_in_bounds) {
              my_grad =
                  my_geometry.queryGradContribution(shared_query, 1.F, my_ctx);
            }
            grad_leaf_values[warp_id][lane_id] =
                make_float4(my_grad.x, my_grad.y, my_grad.z, 0.F);
            __syncwarp();

            if (my_query_slot == leader_slot) {
              for (uint32_t j = 0; j < LEAF_SIZE; ++j) {
                const uint32_t geom_j = leaf_idx * LEAF_SIZE + j;
                if (geom_j >= geometry_count) {
                  break;
                }
                const float *v_j =
                    sorted_payload + static_cast<size_t>(geom_j) * D;

                float partial_dot = payload_partial_dot<COMPONENTS_PER_THREAD>(
                    g_block, v_j + my_d0, my_d_count);

                const float4 w_f4 = grad_leaf_values[warp_id][j];
                const Vec3 w_grad{.x = w_f4.x, .y = w_f4.y, .z = w_f4.z};

                const Vec3 delta = w_grad * partial_dot;
                if constexpr (UseKahan) {
                  kahan_add(acc_grad, delta, acc_grad_comp);
                } else {
                  acc_grad += delta;
                }
              }
            }
            __syncwarp();
          }
        } else {
          const uint32_t child_node_idx =
              current_node.child_base + added_inner_node_counter;
          added_inner_node_counter++;
          if (lane_id == 0) {
            shared_stack[warp_id][stack_ptr] = child_node_idx;
          }
          stack_ptr++;
        }
      }
    }

    // Cross-dblock reduction (unchanged — output is 3D per query).
    if constexpr (THREADS_PER_QUERY > 1) {
      for (uint32_t offset = 1; offset < THREADS_PER_QUERY; offset *= 2) {
        acc_grad.x += __shfl_xor_sync(0xFFFFFFFF, acc_grad.x, offset);
        acc_grad.y += __shfl_xor_sync(0xFFFFFFFF, acc_grad.y, offset);
        acc_grad.z += __shfl_xor_sync(0xFFFFFFFF, acc_grad.z, offset);
      }
    }

    if (my_required_stack_depth >= 0 && my_dblock == 0) {
      const size_t out_idx = static_cast<size_t>(original_query_idx) * 3;
      out_query_gradients[out_idx] = acc_grad.x * norm.scale;
      out_query_gradients[out_idx + 1] = acc_grad.y * norm.scale;
      out_query_gradients[out_idx + 2] = acc_grad.z * norm.scale;
    }
  }
}

template <IsGeometry Geometry, uint32_t D, bool UseKahan>
__global__ void payload_field_grad_wrt_query_single_leaf_kernel(
    const Vec3 *__restrict__ queries,
    const uint32_t *__restrict__ sort_indirections,
    const SoAView<Geometry> sorted_geometry,
    const float *__restrict__ sorted_payload, const uint32_t payload_dim_user,
    const float *__restrict__ grad_output, const uint32_t query_count,
    const uint32_t geometry_count, float *__restrict__ out_query_gradients,
    const typename Geometry::Context ctx, const SceneNormalization norm,
    const PerPrimEpsConfig per_prim_eps) {

  constexpr uint32_t COMPONENTS_PER_THREAD = components_per_thread<D>;
  constexpr uint32_t THREADS_PER_QUERY = threads_per_query<D>;
  constexpr uint32_t QUERIES_PER_WARP = queries_per_warp<D>;

  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t lane_id = threadIdx.x % 32;
  const uint32_t my_query_slot = lane_id / THREADS_PER_QUERY;
  const uint32_t my_dblock = lane_id % THREADS_PER_QUERY;
  const uint32_t my_d0 = my_dblock * COMPONENTS_PER_THREAD;
  const uint32_t my_d_count =
      (my_d0 >= payload_dim_user)
          ? 0U
          : min(COMPONENTS_PER_THREAD, payload_dim_user - my_d0);

  __shared__ Geometry shared_geometry[32];
  __shared__ Vec3 grad_values[8][32];

  if (threadIdx.x < geometry_count) {
    shared_geometry[threadIdx.x] =
        Geometry::load(sorted_geometry, threadIdx.x, geometry_count);
  }
  __syncthreads();

  const uint32_t warps_per_block = blockDim.x / 32;
  const uint32_t warp_tile_base =
      blockIdx.x * warps_per_block * QUERIES_PER_WARP +
      warp_id * QUERIES_PER_WARP;
  const uint32_t my_query_idx = warp_tile_base + my_query_slot;

  const bool my_active = my_query_idx < query_count;
  Vec3 my_query{.x = 0.F, .y = 0.F, .z = 0.F};
  uint32_t original_idx = 0xFFFFFFFF;
  float g_block[COMPONENTS_PER_THREAD];
#pragma unroll
  for (uint32_t c = 0; c < COMPONENTS_PER_THREAD; ++c)
    g_block[c] = 0.F;

  if (my_active) {
    original_idx = sort_indirections[my_query_idx];
    my_query = norm.to_normalized(queries[original_idx]);
    const float *g_full = grad_output +
                          static_cast<size_t>(original_idx) * payload_dim_user +
                          my_d0;
#pragma unroll
    for (uint32_t c = 0; c < COMPONENTS_PER_THREAD; ++c) {
      if (c < my_d_count) {
        g_block[c] = g_full[c];
      }
    }
  }

  Vec3 acc_grad = Vec3::zero();
  Vec3 acc_grad_comp = Vec3::zero();

  for (uint32_t leader_slot = 0; leader_slot < QUERIES_PER_WARP;
       ++leader_slot) {
    const uint32_t leader_lane = leader_slot * THREADS_PER_QUERY;
    const bool is_leader_active = (warp_tile_base + leader_slot) < query_count;
    if (!is_leader_active)
      continue;

    const Vec3 shared_query{
        .x = __shfl_sync(0xFFFFFFFF, my_query.x, leader_lane),
        .y = __shfl_sync(0xFFFFFFFF, my_query.y, leader_lane),
        .z = __shfl_sync(0xFFFFFFFF, my_query.z, leader_lane),
    };

    for (uint32_t p_base = 0; p_base < geometry_count; p_base += LEAF_SIZE) {
      Vec3 my_grad = Vec3::zero();
      if (p_base + lane_id < geometry_count) {
        const uint32_t g_idx = p_base + lane_id;
        const auto p_ctx =
            per_prim_eps.is_active()
                ? shared_geometry[g_idx].resolve_context(g_idx, ctx,
                                                         per_prim_eps)
                : ctx;
        my_grad = shared_geometry[g_idx].queryGradContribution(shared_query,
                                                               1.F, p_ctx);
      }
      grad_values[warp_id][lane_id] = my_grad;
      __syncwarp();

      if (my_query_slot == leader_slot) {
        for (uint32_t j = 0; j < LEAF_SIZE; ++j) {
          const uint32_t geom_j = p_base + j;
          if (geom_j >= geometry_count) {
            break;
          }
          const float *v_j = sorted_payload + geom_j * D; // bucket stride

          float partial_dot = payload_partial_dot<COMPONENTS_PER_THREAD>(
              g_block, v_j + my_d0, my_d_count);

          const Vec3 w_grad = grad_values[warp_id][j];
          const Vec3 delta = w_grad * partial_dot;
          if constexpr (UseKahan)
            kahan_add(acc_grad, delta, acc_grad_comp);
          else
            acc_grad += delta;
        }
      }
      __syncwarp();
    }
  }

  if constexpr (THREADS_PER_QUERY > 1) {
    for (uint32_t offset = 1; offset < THREADS_PER_QUERY; offset *= 2) {
      acc_grad.x += __shfl_xor_sync(0xFFFFFFFF, acc_grad.x, offset);
      acc_grad.y += __shfl_xor_sync(0xFFFFFFFF, acc_grad.y, offset);
      acc_grad.z += __shfl_xor_sync(0xFFFFFFFF, acc_grad.z, offset);
    }
  }

  if (my_active && my_dblock == 0) {
    const size_t out_idx = static_cast<size_t>(original_idx) * 3;
    out_query_gradients[out_idx] = acc_grad.x * norm.scale;
    out_query_gradients[out_idx + 1] = acc_grad.y * norm.scale;
    out_query_gradients[out_idx + 2] = acc_grad.z * norm.scale;
  }
}

template <IsGeometry Geometry, uint32_t D>
void payload_field_grad_wrt_queries(
    const PayloadFieldGradWRTQueryParams<Geometry, D> &params, int device_id,
    cudaStream_t stream, bool use_kahan) {
  if (params.query_count == 0) {
    return;
  }

  const auto ctx = Geometry::Context::make(params.epsilon, params.scene_scale,
                                           params.dipole_kernel);

  if (params.geometry_count <= 32) {
    constexpr uint32_t threads = 256;
    constexpr uint32_t Q = queries_per_warp<D>;
    const uint32_t queries_per_block = (threads / 32) * Q;
    const uint32_t blocks =
        (params.query_count + queries_per_block - 1) / queries_per_block;
    if (use_kahan) {
      payload_field_grad_wrt_query_single_leaf_kernel<Geometry, D, true>
          <<<blocks, threads, 0, stream>>>(
              params.queries, params.sort_indirections, params.sorted_geometry,
              params.sorted_payload, params.payload_dim_user,
              params.grad_output, params.query_count, params.geometry_count,
              params.out_query_gradients, ctx, params.norm,
              params.per_prim_eps);
    } else {
      payload_field_grad_wrt_query_single_leaf_kernel<Geometry, D, false>
          <<<blocks, threads, 0, stream>>>(
              params.queries, params.sort_indirections, params.sorted_geometry,
              params.sorted_payload, params.payload_dim_user,
              params.grad_output, params.query_count, params.geometry_count,
              params.out_query_gradients, ctx, params.norm,
              params.per_prim_eps);
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  const float beta_2 = params.beta * params.beta;

  constexpr int threads = 128;

  uint32_t global_device_counter_reset = 0;
  CUDA_CHECK(cudaMemcpyAsync(params.global_device_counter,
                             &global_device_counter_reset, sizeof(uint32_t),
                             cudaMemcpyHostToDevice, stream));

  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, device_id);

  int blocks_per_sm = 0;
  if (use_kahan) {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, payload_field_grad_wrt_query_kernel<Geometry, D, true>,
        threads, 0);
    int blocks = blocks_per_sm * deviceProp.multiProcessorCount;
    payload_field_grad_wrt_query_kernel<Geometry, D, true>
        <<<blocks, threads, 0, stream>>>(
            params.queries, params.sort_indirections, params.bvh8_nodes,
            params.bvh8_leaf_pointers, params.node_coefficients,
            params.leaf_coefficients, params.leaf_aabbs, params.sorted_geometry,
            params.sorted_payload, params.payload_dim_user, params.grad_output,
            params.query_count, params.geometry_count,
            params.out_query_gradients, params.global_device_counter, beta_2,
            ctx, params.norm, params.per_prim_eps);
  } else {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, payload_field_grad_wrt_query_kernel<Geometry, D, false>,
        threads, 0);
    int blocks = blocks_per_sm * deviceProp.multiProcessorCount;
    payload_field_grad_wrt_query_kernel<Geometry, D, false>
        <<<blocks, threads, 0, stream>>>(
            params.queries, params.sort_indirections, params.bvh8_nodes,
            params.bvh8_leaf_pointers, params.node_coefficients,
            params.leaf_coefficients, params.leaf_aabbs, params.sorted_geometry,
            params.sorted_payload, params.payload_dim_user, params.grad_output,
            params.query_count, params.geometry_count,
            params.out_query_gradients, params.global_device_counter, beta_2,
            ctx, params.norm, params.per_prim_eps);
  }
  CUDA_CHECK(cudaGetLastError());
}

#define WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(GEOM, DIM)                        \
  template void payload_field<GEOM, DIM>(                                      \
      const PayloadFieldParams<GEOM, DIM> &, int, cudaStream_t, bool);         \
  template void payload_field_grad_wrt_queries<GEOM, DIM>(                     \
      const PayloadFieldGradWRTQueryParams<GEOM, DIM> &, int, cudaStream_t,    \
      bool);

WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(PointNormal, 1)
WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(PointNormal, 2)
WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(PointNormal, 3)
WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(PointNormal, 4)
WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(PointNormal, 8)
WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(PointNormal, 16)
WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(PointNormal, 32)
WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(PointNormal, 64)
WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(PointNormal, 128)

WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(Triangle, 1)
WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(Triangle, 2)
WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(Triangle, 3)
WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(Triangle, 4)
WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(Triangle, 8)
WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(Triangle, 16)
WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(Triangle, 32)
WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(Triangle, 64)
WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL(Triangle, 128)

#undef WINDER_INSTANTIATE_PAYLOAD_TRAVERSAL

// ===========================================================================
// Payload backward — point-normal.
// ===========================================================================
template <uint32_t D> constexpr auto use_shared_payload_cache() -> bool {
  return D <= 64;
}

template <uint32_t D> constexpr auto shared_payload_capacity() -> uint32_t {
  return use_shared_payload_cache<D>() ? (4 * 32 * D) : 1;
}

template <uint32_t D> struct PayloadFieldGradWRTPointNormalKernelParams {
  const Vec3 *points;
  const Vec3 *normals;
  const uint32_t *sort_indirections;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const BackwardPayloadTaylorCoefficients<D> *leaf_coefficients;
  const BackwardPayloadTaylorCoefficients<D> *node_coefficients;
  const AABB *leaf_aabbs;
  const float *sorted_payload;
  const float *sorted_grad_outputs; // (M, D) bucket-strided
  float *gradients;
  float *epsilon_gradients;
  uint32_t *global_device_counter;
  SoAView<Vec3> sorted_queries;
  uint32_t query_count;
  uint32_t geometry_count;
  uint32_t payload_dim_user;
  float beta;
  PointNormalContext reg_context;
  SceneNormalization norm;
  PerPrimEpsConfig per_prim_eps{};
};

// ===========================================================================
// Single-leaf kernel — used when query_count <= 32.
// ===========================================================================
template <uint32_t D, bool UseKahan, bool ComputeGeometry = true>
__global__ void payload_field_grad_wrt_geometry_point_normal_single_leaf_kernel(
    __grid_constant__ const PayloadFieldGradWRTPointNormalKernelParams<D>
        params) {

  const uint32_t my_geometry_idx = blockIdx.x * blockDim.x + threadIdx.x;

  __shared__ Vec3 shared_queries[32];
  __shared__ float shared_grad_outputs[32][D];

  if (threadIdx.x < params.query_count) {
    shared_queries[threadIdx.x] =
        Vec3::load(params.sorted_queries, threadIdx.x, params.query_count);
    const float *g =
        params.sorted_grad_outputs + static_cast<size_t>(threadIdx.x) * D;
    // #pragma unroll 4
    for (uint32_t c = 0; c < D; ++c) {
      shared_grad_outputs[threadIdx.x][c] = g[c];
    }
  }
  __syncthreads();

  if (my_geometry_idx >= params.geometry_count) {
    return;
  }

  const uint32_t original_idx = params.sort_indirections[my_geometry_idx];
  const auto my_geometry = params.norm.to_normalized(PointNormal{
      .p = params.points[original_idx], .n = params.normals[original_idx]});
  const PointNormalContext my_ctx =
      params.per_prim_eps.is_active()
          ? my_geometry.resolve_context(original_idx, params.reg_context,
                                        params.per_prim_eps)
          : params.reg_context;

  PointNormal my_grad{.p = Vec3::zero(), .n = Vec3::zero()};
  PointNormal geo_compensation{.p = Vec3::zero(), .n = Vec3::zero()};
  float my_epsilon = 0.F;
  float eps_compensation = 0.F;

  const float *my_payload =
      params.sorted_payload + static_cast<size_t>(my_geometry_idx) * D;

  for (uint32_t i = 0; i < params.query_count; ++i) {
    float g_hat = 0.F;
    const float *g_i = shared_grad_outputs[i];
    // #pragma unroll 4
    for (uint32_t c = 0; c < D; ++c) {
      g_hat += g_i[c] * my_payload[c];
    }

    GeometryGradient<PointNormal> contrib =
        my_geometry.gradContributionOfQuery(shared_queries[i], g_hat, my_ctx);
    if constexpr (ComputeGeometry) {
      accum_point_normal<UseKahan>(my_grad, contrib.geometry, geo_compensation);
    }
    accum_float<UseKahan>(my_epsilon, contrib.epsilon, eps_compensation);
  }

  if (params.per_prim_eps.is_area_derived()) {
    my_geometry.apply_area_scale_chain_rule(
        my_grad, my_epsilon, params.per_prim_eps.area_scale, params.norm.scale);
  }

  if constexpr (ComputeGeometry) {
    params.gradients[original_idx * 6 + 0] = my_grad.n.x * params.norm.scale2;
    params.gradients[original_idx * 6 + 1] = my_grad.n.y * params.norm.scale2;
    params.gradients[original_idx * 6 + 2] = my_grad.n.z * params.norm.scale2;
    params.gradients[original_idx * 6 + 3] = my_grad.p.x * params.norm.scale;
    params.gradients[original_idx * 6 + 4] = my_grad.p.y * params.norm.scale;
    params.gradients[original_idx * 6 + 5] = my_grad.p.z * params.norm.scale;
  }
  params.epsilon_gradients[original_idx] = my_epsilon;
}

// ===========================================================================
// Main kernel — warp-based BVH traversal for query_count > 32.
// ===========================================================================
template <uint32_t D, bool UseKahan, bool ComputeGeometry = true>
__global__ void __launch_bounds__(128)
    payload_field_grad_wrt_geometry_point_normal_kernel(
        __grid_constant__ const PayloadFieldGradWRTPointNormalKernelParams<D>
            params) {

  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t lane_id = threadIdx.x % 32;

  __shared__ uint32_t shared_stack[4][64];
  __shared__ BVH8Node current_node_cache[4];
  __shared__ BackwardPayloadTaylorCoefficients<D>
      current_taylor_coefficients_cache[4];
  __shared__ LeafPointers shared_leaf_ptrs[4];
  __shared__ PointNormal shared_warp_geometry[4][32];
  __shared__ float shared_payload_cache[shared_payload_capacity<D>()];

  uint32_t warp_tile_base;

  while (true) {
    if (lane_id == 0) {
      warp_tile_base = atomicAdd(params.global_device_counter, 32);
    }
    warp_tile_base = __shfl_sync(0xFFFFFFFF, warp_tile_base, 0);

    if (warp_tile_base >= params.geometry_count) {
      break;
    }

    int my_required_stack_depth = std::numeric_limits<int>::max();

    uint32_t my_geometry_idx = warp_tile_base + lane_id;

    PointNormalContext my_ctx = params.reg_context;
    if (my_geometry_idx >= params.geometry_count) {
      my_required_stack_depth = -1;
      shared_warp_geometry[warp_id][lane_id] =
          PointNormal{.p = Vec3::zero(), .n = Vec3::zero()};
      if constexpr (use_shared_payload_cache<D>()) {
        // #pragma unroll 4
        for (uint32_t c = 0; c < D; ++c) {
          shared_payload_cache[threadIdx.x * D + c] = 0.F;
        }
      }
    } else {
      const uint32_t original_geometry_idx =
          params.sort_indirections[my_geometry_idx];
      shared_warp_geometry[warp_id][lane_id] =
          params.norm.to_normalized(PointNormal{
              .p = params.points[original_geometry_idx],
              .n = params.normals[original_geometry_idx],
          });
      if (params.per_prim_eps.is_active()) {
        my_ctx = shared_warp_geometry[warp_id][lane_id].resolve_context(
            original_geometry_idx, params.reg_context, params.per_prim_eps);
      }
      if constexpr (use_shared_payload_cache<D>()) {
        const float *src =
            params.sorted_payload + static_cast<size_t>(my_geometry_idx) * D;
        // #pragma unroll 4
        for (uint32_t c = 0; c < D; ++c) {
          shared_payload_cache[threadIdx.x * D + c] = src[c];
        }
      }
    }

    // Note: If no Kahan is used the compiler will not use the compensations
    PointNormal my_gradient{.p = Vec3::zero(), .n = Vec3::zero()};
    PointNormal geo_compensation{.p = Vec3::zero(), .n = Vec3::zero()};
    float my_epsilon = 0.F;
    float eps_compensation = 0.F;

    __syncwarp();

    int stack_ptr = 0;
    if (lane_id == 0) {
      shared_stack[warp_id][stack_ptr] = 0;
    }
    stack_ptr++;

    while (true) {
      uint32_t stack_not_empty_mask = __ballot_sync(0xFFFFFFFF, stack_ptr > 0);
      if (stack_not_empty_mask == 0) {
        break;
      }
      uint32_t current_node_idx;
      --stack_ptr;
      if (lane_id == 0) {
        current_node_idx = shared_stack[warp_id][stack_ptr];
      }
      current_node_idx = __shfl_sync(0xFFFFFFFF, current_node_idx, 0);
      load_shared_cooperative<BVH8Node>(&current_node_cache[warp_id],
                                        params.bvh8_nodes + current_node_idx,
                                        lane_id);
      __syncwarp();

      const BVH8Node &current_node = current_node_cache[warp_id];

      bool is_active = stack_ptr < my_required_stack_depth;
      if (is_active) {
        my_required_stack_depth = std::numeric_limits<int>::max();
      }

      bool need_taylor_coefficients =
          is_active &&
          should_node_be_approximated(shared_warp_geometry[warp_id][lane_id],
                                      current_node.getAABB(), params.beta,
                                      my_ctx);

      uint32_t load_taylor_coefficients_mask =
          __ballot_sync(0xFFFFFFFF, need_taylor_coefficients);
      if (load_taylor_coefficients_mask > 0) {
        load_shared_cooperative<BackwardPayloadTaylorCoefficients<D>>(
            &current_taylor_coefficients_cache[warp_id],
            params.node_coefficients + current_node_idx, lane_id);
        __syncwarp();
      }
      if (need_taylor_coefficients) {
        const auto &coeffs = current_taylor_coefficients_cache[warp_id];
        AABB parent_aabb = current_node.getAABB();

        float G_0 = 0.F;
        Vec3 G_1 = Vec3::zero();
        SymMat3x3 G_2 = {0.F, 0.F, 0.F, 0.F, 0.F, 0.F};

        const float *my_payload_ptr =
            params.sorted_payload + static_cast<size_t>(my_geometry_idx) * D;
        const uint32_t cache_base = threadIdx.x * D;

        // #pragma unroll 4
        for (uint32_t c = 0; c < D; ++c) {
          const float v_c = use_shared_payload_cache<D>()
                                ? shared_payload_cache[cache_base + c]
                                : my_payload_ptr[c];
          G_0 += v_c * coeffs.zero_order[c];
          G_1.x += v_c * coeffs.first_order[c].x;
          G_1.y += v_c * coeffs.first_order[c].y;
          G_1.z += v_c * coeffs.first_order[c].z;
#pragma unroll
          for (int k = 0; k < 6; ++k) {
            G_2.data[k] += v_c * coeffs.second_order[c].data[k];
          }
        }

        if constexpr (ComputeGeometry) {
          PointNormal approx_grad_contribution =
              compute_node_gradient_approximation(
                  shared_warp_geometry[warp_id][lane_id],
                  parent_aabb.center_of_mass, G_0, G_1, G_2);
          accum_point_normal<UseKahan>(my_gradient, approx_grad_contribution,
                                       geo_compensation);
        }

        my_required_stack_depth = stack_ptr;
      }
      bool is_still_active = my_required_stack_depth > stack_ptr;
      uint32_t interest_mask = __ballot_sync(0xFFFFFFFF, is_still_active);
      if (interest_mask == 0) {
        continue;
      }
      bool is_leaf = lane_id < 8
                         ? current_node.getChildMeta(lane_id) == ChildType::LEAF
                         : false;
      uint32_t leaf_mask = __ballot_sync(0xFFFFFFFF, is_leaf);
      if (leaf_mask > 0) {
        load_shared_cooperative(&shared_leaf_ptrs[warp_id],
                                &params.bvh8_leaf_pointers[current_node_idx],
                                lane_id);
        __syncwarp();
      }

      uint32_t added_inner_node_counter = 0;
      for (uint32_t child_idx = 0; child_idx < 8; ++child_idx) {
        ChildType child_type = current_node.getChildMeta(child_idx);
        if (child_type == ChildType::EMPTY) {
          continue;
        }
        if (child_type == ChildType::LEAF) {
          uint32_t leaf_idx = shared_leaf_ptrs[warp_id].indices[child_idx];

          AABB child_aabb = params.leaf_aabbs[leaf_idx];
          bool need_taylor_coefficients =
              is_still_active &&
              should_node_be_approximated(
                  shared_warp_geometry[warp_id][lane_id], child_aabb,
                  params.beta, my_ctx);
          uint32_t needs_taylor_coefficients_mask =
              __ballot_sync(0xFFFFFFFF, need_taylor_coefficients);

          if (needs_taylor_coefficients_mask > 0) {
            load_shared_cooperative<BackwardPayloadTaylorCoefficients<D>>(
                &current_taylor_coefficients_cache[warp_id],
                params.leaf_coefficients + leaf_idx, lane_id);
            __syncwarp();
          }
          bool is_detail_eval_needed = is_still_active;
          if (need_taylor_coefficients) {
            const auto &coeffs = current_taylor_coefficients_cache[warp_id];

            float G_0 = 0.F;
            Vec3 G_1 = Vec3::zero();
            SymMat3x3 G_2 = {0.F, 0.F, 0.F, 0.F, 0.F, 0.F};

            const float *my_payload_ptr =
                params.sorted_payload +
                static_cast<size_t>(my_geometry_idx) * D;
            const uint32_t cache_base = threadIdx.x * D;

            // #pragma unroll 4
            for (uint32_t c = 0; c < D; ++c) {
              const float v_c = use_shared_payload_cache<D>()
                                    ? shared_payload_cache[cache_base + c]
                                    : my_payload_ptr[c];
              G_0 += v_c * coeffs.zero_order[c];
              G_1.x += v_c * coeffs.first_order[c].x;
              G_1.y += v_c * coeffs.first_order[c].y;
              G_1.z += v_c * coeffs.first_order[c].z;
#pragma unroll
              for (int k = 0; k < 6; ++k) {
                G_2.data[k] += v_c * coeffs.second_order[c].data[k];
              }
            }

            if constexpr (ComputeGeometry) {
              PointNormal approx_grad_contribution =
                  compute_node_gradient_approximation(
                      shared_warp_geometry[warp_id][lane_id],
                      child_aabb.center_of_mass, G_0, G_1, G_2);
              accum_point_normal<UseKahan>(
                  my_gradient, approx_grad_contribution, geo_compensation);
            }
            is_detail_eval_needed = false;
          }

          if (is_detail_eval_needed) {
            for (uint32_t query_counter = 0; query_counter < LEAF_SIZE;
                 ++query_counter) {
              uint32_t query_idx = query_counter + leaf_idx * LEAF_SIZE;
              if (query_idx >= params.query_count) {
                break;
              }
              Vec3 query = Vec3::load(params.sorted_queries, query_idx,
                                      params.query_count);

              const float *g_j = params.sorted_grad_outputs +
                                 static_cast<size_t>(query_idx) * D;
              const float *my_payload_ptr =
                  params.sorted_payload +
                  static_cast<size_t>(my_geometry_idx) * D;
              const uint32_t cache_base = threadIdx.x * D;

              float g_hat = 0.F;
              // #pragma unroll 4
              for (uint32_t c = 0; c < D; ++c) {
                const float v_c = use_shared_payload_cache<D>()
                                      ? shared_payload_cache[cache_base + c]
                                      : my_payload_ptr[c];
                g_hat += g_j[c] * v_c;
              }

              GeometryGradient<PointNormal> grad_contribution =
                  shared_warp_geometry[warp_id][lane_id]
                      .gradContributionOfQuery(query, g_hat, my_ctx);
              if constexpr (ComputeGeometry) {
                accum_point_normal<UseKahan>(
                    my_gradient, grad_contribution.geometry, geo_compensation);
              }
              accum_float<UseKahan>(my_epsilon, grad_contribution.epsilon,
                                    eps_compensation);
            }
          }
        } else {
          uint32_t child_node_idx =
              current_node.child_base + added_inner_node_counter;
          added_inner_node_counter++;
          if (lane_id == 0) {
            shared_stack[warp_id][stack_ptr] = child_node_idx;
          }
          stack_ptr++;
        }
      }
    }

    if (my_required_stack_depth >= 0) {
      const uint32_t original_geometry_idx =
          params.sort_indirections[my_geometry_idx];
      if (params.per_prim_eps.is_area_derived()) {
        shared_warp_geometry[warp_id][lane_id].apply_area_scale_chain_rule(
            my_gradient, my_epsilon, params.per_prim_eps.area_scale,
            params.norm.scale);
      }

      if constexpr (ComputeGeometry) {
        params.gradients[original_geometry_idx * 6 + 0] =
            my_gradient.n.x * params.norm.scale2;
        params.gradients[original_geometry_idx * 6 + 1] =
            my_gradient.n.y * params.norm.scale2;
        params.gradients[original_geometry_idx * 6 + 2] =
            my_gradient.n.z * params.norm.scale2;
        params.gradients[original_geometry_idx * 6 + 3] =
            my_gradient.p.x * params.norm.scale;
        params.gradients[original_geometry_idx * 6 + 4] =
            my_gradient.p.y * params.norm.scale;
        params.gradients[original_geometry_idx * 6 + 5] =
            my_gradient.p.z * params.norm.scale;
      }

      params.epsilon_gradients[original_geometry_idx] = my_epsilon;
    }
  }
}

// ===========================================================================
// Dispatcher
// ===========================================================================
template <uint32_t D>
void payload_field_grad_wrt_geometry_point_normal(
    const PayloadFieldGradWRTPointNormalParams<D> &params, int device_id,
    const cudaStream_t &stream, bool use_kahan) {
  if (params.geometry_count == 0) {
    return;
  }

  const auto ctx = PointNormalContext::make(params.epsilon, params.scene_scale,
                                            params.dipole_kernel);

  PayloadFieldGradWRTPointNormalKernelParams<D> kernel_params{
      .points = params.points,
      .normals = params.normals,
      .sort_indirections = params.sort_indirections,
      .bvh8_nodes = params.bvh8_nodes,
      .bvh8_leaf_pointers = params.bvh8_leaf_pointers,
      .leaf_coefficients = params.leaf_coefficients,
      .node_coefficients = params.node_coefficients,
      .leaf_aabbs = params.leaf_aabbs,
      .sorted_payload = params.sorted_payload,
      .sorted_grad_outputs = params.sorted_grad_outputs,
      .gradients = params.gradients,
      .epsilon_gradients = params.epsilon_gradients,
      .global_device_counter = params.global_device_counter,
      .sorted_queries = params.sorted_queries,
      .query_count = params.query_count,
      .geometry_count = params.geometry_count,
      .payload_dim_user = params.payload_dim_user,
      .beta = params.beta,
      .reg_context = ctx,
      .norm = params.norm,
      .per_prim_eps = params.per_prim_eps};

  const bool compute_geometry = params.gradients != nullptr;

  if (params.query_count <= 32) {
    constexpr uint32_t threads = 256;
    const uint32_t blocks = (params.geometry_count + threads - 1) / threads;
    if (compute_geometry) {
      if (use_kahan) {
        payload_field_grad_wrt_geometry_point_normal_single_leaf_kernel<D, true,
                                                                        true>
            <<<blocks, threads, 0, stream>>>(kernel_params);
      } else {
        payload_field_grad_wrt_geometry_point_normal_single_leaf_kernel<
            D, false, true><<<blocks, threads, 0, stream>>>(kernel_params);
      }
    } else {
      if (use_kahan) {
        payload_field_grad_wrt_geometry_point_normal_single_leaf_kernel<D, true,
                                                                        false>
            <<<blocks, threads, 0, stream>>>(kernel_params);
      } else {
        payload_field_grad_wrt_geometry_point_normal_single_leaf_kernel<
            D, false, false><<<blocks, threads, 0, stream>>>(kernel_params);
      }
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  constexpr int threads = 128;
  int blocks_per_sm = 0;

  uint32_t global_device_counter_reset = 0;
  CUDA_CHECK(cudaMemcpyAsync(params.global_device_counter,
                             &global_device_counter_reset, sizeof(uint32_t),
                             cudaMemcpyHostToDevice, stream));

  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, device_id);

  if (compute_geometry) {
    if (use_kahan) {
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm,
          payload_field_grad_wrt_geometry_point_normal_kernel<D, true, true>,
          threads, 0);
      int blocks = blocks_per_sm * deviceProp.multiProcessorCount;
      payload_field_grad_wrt_geometry_point_normal_kernel<D, true, true>
          <<<blocks, threads, 0, stream>>>(kernel_params);
    } else {
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm,
          payload_field_grad_wrt_geometry_point_normal_kernel<D, false, true>,
          threads, 0);
      int blocks = blocks_per_sm * deviceProp.multiProcessorCount;
      payload_field_grad_wrt_geometry_point_normal_kernel<D, false, true>
          <<<blocks, threads, 0, stream>>>(kernel_params);
    }
  } else {
    if (use_kahan) {
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm,
          payload_field_grad_wrt_geometry_point_normal_kernel<D, true, false>,
          threads, 0);
      int blocks = blocks_per_sm * deviceProp.multiProcessorCount;
      payload_field_grad_wrt_geometry_point_normal_kernel<D, true, false>
          <<<blocks, threads, 0, stream>>>(kernel_params);
    } else {
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm,
          payload_field_grad_wrt_geometry_point_normal_kernel<D, false, false>,
          threads, 0);
      int blocks = blocks_per_sm * deviceProp.multiProcessorCount;
      payload_field_grad_wrt_geometry_point_normal_kernel<D, false, false>
          <<<blocks, threads, 0, stream>>>(kernel_params);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

// ===========================================================================
// Explicit instantiations
// ===========================================================================
template void payload_field_grad_wrt_geometry_point_normal<1>(
    const PayloadFieldGradWRTPointNormalParams<1> &, int, const cudaStream_t &,
    bool);
template void payload_field_grad_wrt_geometry_point_normal<2>(
    const PayloadFieldGradWRTPointNormalParams<2> &, int, const cudaStream_t &,
    bool);
template void payload_field_grad_wrt_geometry_point_normal<3>(
    const PayloadFieldGradWRTPointNormalParams<3> &, int, const cudaStream_t &,
    bool);
template void payload_field_grad_wrt_geometry_point_normal<4>(
    const PayloadFieldGradWRTPointNormalParams<4> &, int, const cudaStream_t &,
    bool);
template void payload_field_grad_wrt_geometry_point_normal<8>(
    const PayloadFieldGradWRTPointNormalParams<8> &, int, const cudaStream_t &,
    bool);
template void payload_field_grad_wrt_geometry_point_normal<16>(
    const PayloadFieldGradWRTPointNormalParams<16> &, int, const cudaStream_t &,
    bool);
template void payload_field_grad_wrt_geometry_point_normal<32>(
    const PayloadFieldGradWRTPointNormalParams<32> &, int, const cudaStream_t &,
    bool);
template void payload_field_grad_wrt_geometry_point_normal<64>(
    const PayloadFieldGradWRTPointNormalParams<64> &, int, const cudaStream_t &,
    bool);
template void payload_field_grad_wrt_geometry_point_normal<128>(
    const PayloadFieldGradWRTPointNormalParams<128> &, int,
    const cudaStream_t &, bool);

// ===========================================================================
// Payload backward — triangle soup.
// ===========================================================================

template <uint32_t D>
constexpr auto use_shared_payload_cache_triangle() -> bool {
  return D <= 64; // TODO was 32 - profiler run 5
  // return D <= 128; // Needs too much shared memory
}

template <uint32_t D>
constexpr auto shared_payload_capacity_triangle() -> uint32_t {
  return use_shared_payload_cache_triangle<D>() ? (4 * 32 * D) : 1;
}

template <uint32_t D> struct PayloadFieldGradWRTTriangleKernelParams {
  const Triangle *triangles;
  const uint32_t *sort_indirections;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const BackwardPayloadTaylorCoefficients<D> *leaf_coefficients;
  const BackwardPayloadTaylorCoefficients<D> *node_coefficients;
  const AABB *leaf_aabbs;
  const float *sorted_payload;
  const float *sorted_grad_outputs;
  float *gradients;
  float *epsilon_gradients;
  uint32_t *global_device_counter;
  SoAView<Vec3> sorted_queries;
  uint32_t query_count;
  uint32_t geometry_count;
  uint32_t payload_dim_user;
  float beta;
  typename Triangle::Context reg_context;
  SceneNormalization norm;
  PerPrimEpsConfig per_prim_eps{};
};

// ===========================================================================
// Single-leaf kernel — used when query_count <= 32.
// ===========================================================================
template <uint32_t D, bool UseKahan, bool ComputeGeometry = true>
__global__ void payload_field_grad_wrt_geometry_triangle_single_leaf_kernel(
    __grid_constant__ const PayloadFieldGradWRTTriangleKernelParams<D> params) {

  const uint32_t my_geometry_idx = blockIdx.x * blockDim.x + threadIdx.x;

  __shared__ Vec3 shared_queries[32];
  __shared__ float shared_grad_outputs[32][D];

  if (threadIdx.x < params.query_count) {
    shared_queries[threadIdx.x] =
        Vec3::load(params.sorted_queries, threadIdx.x, params.query_count);
    const float *g =
        params.sorted_grad_outputs + static_cast<size_t>(threadIdx.x) * D;
    for (uint32_t c = 0; c < D; ++c) {
      shared_grad_outputs[threadIdx.x][c] = g[c];
    }
  }
  __syncthreads();

  if (my_geometry_idx >= params.geometry_count) {
    return;
  }

  const uint32_t original_idx = params.sort_indirections[my_geometry_idx];
  const Triangle my_geometry =
      params.norm.to_normalized(params.triangles[original_idx]);
  const typename Triangle::Context my_ctx =
      params.per_prim_eps.is_active()
          ? my_geometry.resolve_context(original_idx, params.reg_context,
                                        params.per_prim_eps)
          : params.reg_context;

  Triangle my_grad{.v0 = Vec3::zero(), .v1 = Vec3::zero(), .v2 = Vec3::zero()};
  Triangle geo_compensation{
      .v0 = Vec3::zero(), .v1 = Vec3::zero(), .v2 = Vec3::zero()};
  float my_epsilon = 0.F;
  float eps_compensation = 0.F;

  const float *my_payload =
      params.sorted_payload + static_cast<size_t>(my_geometry_idx) * D;

  for (uint32_t i = 0; i < params.query_count; ++i) {
    float g_hat = 0.F;
    const float *g_i = shared_grad_outputs[i];
    for (uint32_t c = 0; c < D; ++c) {
      g_hat += g_i[c] * my_payload[c];
    }

    GeometryGradient<Triangle> contrib =
        my_geometry.gradContributionOfQuery(shared_queries[i], g_hat, my_ctx);
    if constexpr (ComputeGeometry) {
      accum_triangle<UseKahan>(my_grad, contrib.geometry, geo_compensation);
    }
    accum_float<UseKahan>(my_epsilon, contrib.epsilon, eps_compensation);
  }

  if (params.per_prim_eps.is_area_derived()) {
    my_geometry.apply_area_scale_chain_rule(
        my_grad, my_epsilon, params.per_prim_eps.area_scale, params.norm.scale);
  }

  if constexpr (ComputeGeometry) {
    float *out_ptr = params.gradients + original_idx * 9;
    const auto *g_ptr = reinterpret_cast<const float *>(&my_grad);
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      out_ptr[i] = g_ptr[i] * params.norm.scale;
    }
  }
  params.epsilon_gradients[original_idx] = my_epsilon;
}

// ===========================================================================
// Main kernel — warp-based BVH traversal for query_count > 32.
// ===========================================================================
template <uint32_t D, bool UseKahan, bool ComputeGeometry = true>
__global__ void
__launch_bounds__(128) payload_field_grad_wrt_geometry_triangle_kernel(
    __grid_constant__ const PayloadFieldGradWRTTriangleKernelParams<D> params) {

  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t lane_id = threadIdx.x % 32;

  __shared__ uint32_t shared_stack[4][64];
  __shared__ BVH8Node current_node_cache[4];
  __shared__ BackwardPayloadTaylorCoefficients<D>
      current_taylor_coefficients_cache[4];
  __shared__ LeafPointers shared_leaf_ptrs[4];
  __shared__ Triangle shared_warp_geometry[4][32];
  __shared__ float shared_payload_cache[shared_payload_capacity_triangle<D>()];

  uint32_t warp_tile_base;

  while (true) {
    if (lane_id == 0) {
      warp_tile_base = atomicAdd(params.global_device_counter, 32);
    }
    warp_tile_base = __shfl_sync(0xFFFFFFFF, warp_tile_base, 0);

    if (warp_tile_base >= params.geometry_count) {
      break;
    }

    int my_required_stack_depth = std::numeric_limits<int>::max();

    uint32_t my_geometry_idx = warp_tile_base + lane_id;

    typename Triangle::Context my_ctx = params.reg_context;
    if (my_geometry_idx >= params.geometry_count) {
      my_required_stack_depth = -1;
      shared_warp_geometry[warp_id][lane_id] =
          Triangle{.v0 = Vec3::zero(), .v1 = Vec3::zero(), .v2 = Vec3::zero()};
      if constexpr (use_shared_payload_cache_triangle<D>()) {
        // #pragma unroll 4
        for (uint32_t c = 0; c < D; ++c) {
          shared_payload_cache[threadIdx.x * D + c] = 0.F;
        }
      }
    } else {
      const uint32_t original_geometry_idx =
          params.sort_indirections[my_geometry_idx];
      shared_warp_geometry[warp_id][lane_id] =
          params.norm.to_normalized(params.triangles[original_geometry_idx]);
      if (params.per_prim_eps.is_active()) {
        my_ctx = shared_warp_geometry[warp_id][lane_id].resolve_context(
            original_geometry_idx, params.reg_context, params.per_prim_eps);
      }
      if constexpr (use_shared_payload_cache_triangle<D>()) {
        const float *src =
            params.sorted_payload + static_cast<size_t>(my_geometry_idx) *
                                        D; // TODO: Why did we sort the payload?
        for (uint32_t c = 0; c < D;
             ++c) { // Maybe just to get the Padding to D?
          shared_payload_cache[threadIdx.x * D + c] = src[c];
        }
      }
    }

    // Note: If no kahan is used the compiler will not use the compensations
    Triangle my_gradient{
        .v0 = Vec3::zero(), .v1 = Vec3::zero(), .v2 = Vec3::zero()};
    Triangle geo_compensation{
        .v0 = Vec3::zero(), .v1 = Vec3::zero(), .v2 = Vec3::zero()};
    float my_epsilon = 0.F;
    float eps_compensation = 0.F;

    __syncwarp();

    int stack_ptr = 0;
    if (lane_id == 0) {
      shared_stack[warp_id][stack_ptr] = 0;
    }
    stack_ptr++;

    while (true) {
      uint32_t stack_not_empty_mask = __ballot_sync(0xFFFFFFFF, stack_ptr > 0);
      if (stack_not_empty_mask == 0) {
        break;
      }
      uint32_t current_node_idx;
      --stack_ptr;
      if (lane_id == 0) {
        current_node_idx = shared_stack[warp_id][stack_ptr];
      }
      current_node_idx = __shfl_sync(0xFFFFFFFF, current_node_idx, 0);
      load_shared_cooperative<BVH8Node>(&current_node_cache[warp_id],
                                        params.bvh8_nodes + current_node_idx,
                                        lane_id);
      __syncwarp();

      const BVH8Node &current_node = current_node_cache[warp_id];

      bool is_active = stack_ptr < my_required_stack_depth;
      if (is_active) {
        my_required_stack_depth = std::numeric_limits<int>::max();
      }

      bool need_taylor_coefficients =
          is_active &&
          should_node_be_approximated(shared_warp_geometry[warp_id][lane_id],
                                      current_node.getAABB(), params.beta,
                                      my_ctx);

      uint32_t load_taylor_coefficients_mask =
          __ballot_sync(0xFFFFFFFF, need_taylor_coefficients);
      if (load_taylor_coefficients_mask > 0) {
        load_shared_cooperative<BackwardPayloadTaylorCoefficients<D>>(
            &current_taylor_coefficients_cache[warp_id],
            params.node_coefficients + current_node_idx, lane_id);
        __syncwarp();
      }
      if (need_taylor_coefficients) {
        const auto &coeffs = current_taylor_coefficients_cache[warp_id];
        AABB parent_aabb = current_node.getAABB();

        float G_0 = 0.F;
        Vec3 G_1 = Vec3::zero();
        SymMat3x3 G_2 = {0.F, 0.F, 0.F, 0.F, 0.F, 0.F};

        const float *my_payload_ptr =
            params.sorted_payload + static_cast<size_t>(my_geometry_idx) * D;
        const uint32_t cache_base = threadIdx.x * D;

        // #pragma unroll 4
        for (uint32_t c = 0; c < D; ++c) {
          const float v_c = use_shared_payload_cache_triangle<D>()
                                ? shared_payload_cache[cache_base + c]
                                : my_payload_ptr[c];
          G_0 += v_c * coeffs.zero_order[c];
          G_1.x += v_c * coeffs.first_order[c].x;
          G_1.y += v_c * coeffs.first_order[c].y;
          G_1.z += v_c * coeffs.first_order[c].z;
#pragma unroll
          for (int k = 0; k < 6; ++k) {
            G_2.data[k] += v_c * coeffs.second_order[c].data[k];
          }
        }

        if constexpr (ComputeGeometry) {
          Triangle approx_grad_contribution =
              compute_node_gradient_approximation(
                  shared_warp_geometry[warp_id][lane_id],
                  parent_aabb.center_of_mass, G_0, G_1, G_2);
          accum_triangle<UseKahan>(my_gradient, approx_grad_contribution,
                                   geo_compensation);
        }

        my_required_stack_depth = stack_ptr;
      }
      bool is_still_active = my_required_stack_depth > stack_ptr;
      uint32_t interest_mask = __ballot_sync(0xFFFFFFFF, is_still_active);
      if (interest_mask == 0) {
        continue;
      }
      bool is_leaf = lane_id < 8
                         ? current_node.getChildMeta(lane_id) == ChildType::LEAF
                         : false;
      uint32_t leaf_mask = __ballot_sync(0xFFFFFFFF, is_leaf);
      if (leaf_mask > 0) {
        load_shared_cooperative(&shared_leaf_ptrs[warp_id],
                                &params.bvh8_leaf_pointers[current_node_idx],
                                lane_id);
        __syncwarp();
      }

      uint32_t added_inner_node_counter = 0;
      for (uint32_t child_idx = 0; child_idx < 8; ++child_idx) {
        ChildType child_type = current_node.getChildMeta(child_idx);
        if (child_type == ChildType::EMPTY) {
          continue;
        }
        if (child_type == ChildType::LEAF) {
          uint32_t leaf_idx = shared_leaf_ptrs[warp_id].indices[child_idx];

          AABB child_aabb = params.leaf_aabbs[leaf_idx];
          bool need_taylor_coefficients =
              is_still_active &&
              should_node_be_approximated(
                  shared_warp_geometry[warp_id][lane_id], child_aabb,
                  params.beta, my_ctx);
          uint32_t needs_taylor_coefficients_mask =
              __ballot_sync(0xFFFFFFFF, need_taylor_coefficients);

          if (needs_taylor_coefficients_mask > 0) {
            load_shared_cooperative<BackwardPayloadTaylorCoefficients<D>>(
                &current_taylor_coefficients_cache[warp_id],
                params.leaf_coefficients + leaf_idx, lane_id);
            __syncwarp();
          }
          bool is_detail_eval_needed = is_still_active;

          if (need_taylor_coefficients) {
            const auto &coeffs = current_taylor_coefficients_cache[warp_id];

            float G_0 = 0.F;
            Vec3 G_1 = Vec3::zero();
            SymMat3x3 G_2 = {0.F, 0.F, 0.F, 0.F, 0.F, 0.F};

            const float *my_payload_ptr =
                params.sorted_payload +
                static_cast<size_t>(my_geometry_idx) * D;
            const uint32_t cache_base = threadIdx.x * D;

            // #pragma unroll 4
            for (uint32_t c = 0; c < D; ++c) {
              const float v_c = use_shared_payload_cache_triangle<D>()
                                    ? shared_payload_cache[cache_base + c]
                                    : my_payload_ptr[c];
              G_0 += v_c * coeffs.zero_order[c];
              G_1.x += v_c * coeffs.first_order[c].x;
              G_1.y += v_c * coeffs.first_order[c].y;
              G_1.z += v_c * coeffs.first_order[c].z;
#pragma unroll
              for (int k = 0; k < 6; ++k) {
                G_2.data[k] += v_c * coeffs.second_order[c].data[k];
              }
            }

            if constexpr (ComputeGeometry) {
              Triangle approx_grad_contribution =
                  compute_node_gradient_approximation(
                      shared_warp_geometry[warp_id][lane_id],
                      child_aabb.center_of_mass, G_0, G_1, G_2);
              accum_triangle<UseKahan>(my_gradient, approx_grad_contribution,
                                       geo_compensation);
            }
            is_detail_eval_needed = false;
          }

          if (is_detail_eval_needed) {
            for (uint32_t query_counter = 0; query_counter < LEAF_SIZE;
                 ++query_counter) {
              uint32_t query_idx = query_counter + leaf_idx * LEAF_SIZE;
              if (query_idx >= params.query_count) {
                break;
              }
              Vec3 query = Vec3::load(params.sorted_queries, query_idx,
                                      params.query_count);

              const float *g_j = params.sorted_grad_outputs +
                                 static_cast<size_t>(query_idx) * D;
              const float *my_payload_ptr =
                  params.sorted_payload +
                  static_cast<size_t>(my_geometry_idx) * D;
              const uint32_t cache_base = threadIdx.x * D;

              float g_hat = 0.F;
              // #pragma unroll 4
              for (uint32_t c = 0; c < D; ++c) {
                const float v_c = use_shared_payload_cache_triangle<D>()
                                      ? shared_payload_cache[cache_base + c]
                                      : my_payload_ptr[c];
                g_hat += g_j[c] * v_c;
              }

              const GeometryGradient<Triangle> grad_contribution =
                  shared_warp_geometry[warp_id][lane_id]
                      .gradContributionOfQuery(query, g_hat, my_ctx);
              if constexpr (ComputeGeometry) {
                accum_triangle<UseKahan>(
                    my_gradient, grad_contribution.geometry, geo_compensation);
              }
              accum_float<UseKahan>(my_epsilon, grad_contribution.epsilon,
                                    eps_compensation);
            }
          }
        } else {
          uint32_t child_node_idx =
              current_node.child_base + added_inner_node_counter;
          added_inner_node_counter++;
          if (lane_id == 0) {
            shared_stack[warp_id][stack_ptr] = child_node_idx;
          }
          stack_ptr++;
        }
      }
    }

    if (my_required_stack_depth >= 0) {
      const uint32_t original_geometry_idx =
          params.sort_indirections[my_geometry_idx];
      if (params.per_prim_eps.is_area_derived()) {
        shared_warp_geometry[warp_id][lane_id].apply_area_scale_chain_rule(
            my_gradient, my_epsilon, params.per_prim_eps.area_scale,
            params.norm.scale);
      }
      if constexpr (ComputeGeometry) {
        float *out_ptr = params.gradients + original_geometry_idx * 9;
        const auto *grad_ptr = reinterpret_cast<const float *>(&my_gradient);
#pragma unroll
        for (int i = 0; i < 9; ++i) {
          out_ptr[i] = grad_ptr[i] * params.norm.scale;
        }
      }
      params.epsilon_gradients[original_geometry_idx] = my_epsilon;
    }
  }
}

// ===========================================================================
// Dispatcher
// ===========================================================================
template <uint32_t D>
void payload_field_grad_wrt_geometry_triangle(
    const PayloadFieldGradWRTTriangleParams<D> &params, int device_id,
    const cudaStream_t &stream, bool use_kahan) {
  if (params.geometry_count == 0) {
    return;
  }

  const bool compute_geometry = params.gradients != nullptr;

  const auto ctx = Triangle::Context::make(params.epsilon, params.scene_scale);

  PayloadFieldGradWRTTriangleKernelParams<D> kernel_params{
      .triangles = params.triangles,
      .sort_indirections = params.sort_indirections,
      .bvh8_nodes = params.bvh8_nodes,
      .bvh8_leaf_pointers = params.bvh8_leaf_pointers,
      .leaf_coefficients = params.leaf_coefficients,
      .node_coefficients = params.node_coefficients,
      .leaf_aabbs = params.leaf_aabbs,
      .sorted_payload = params.sorted_payload,
      .sorted_grad_outputs = params.sorted_grad_outputs,
      .gradients = params.gradients,
      .epsilon_gradients = params.epsilon_gradients,
      .global_device_counter = params.global_device_counter,
      .sorted_queries = params.sorted_queries,
      .query_count = params.query_count,
      .geometry_count = params.geometry_count,
      .payload_dim_user = params.payload_dim_user,
      .beta = params.beta,
      .reg_context = ctx,
      .norm = params.norm,
      .per_prim_eps = params.per_prim_eps,
  };

  if (params.query_count <= 32) {
    constexpr uint32_t threads = 256;
    const uint32_t blocks = (params.geometry_count + threads - 1) / threads;
    if (compute_geometry) {
      if (use_kahan) {
        payload_field_grad_wrt_geometry_triangle_single_leaf_kernel<D, true,
                                                                    true>
            <<<blocks, threads, 0, stream>>>(kernel_params);
      } else {
        payload_field_grad_wrt_geometry_triangle_single_leaf_kernel<D, false,
                                                                    true>
            <<<blocks, threads, 0, stream>>>(kernel_params);
      }
    } else {
      if (use_kahan) {
        payload_field_grad_wrt_geometry_triangle_single_leaf_kernel<D, true,
                                                                    false>
            <<<blocks, threads, 0, stream>>>(kernel_params);
      } else {
        payload_field_grad_wrt_geometry_triangle_single_leaf_kernel<D, false,
                                                                    false>
            <<<blocks, threads, 0, stream>>>(kernel_params);
      }
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  constexpr int threads = 128;
  int blocks_per_sm = 0;

  uint32_t global_device_counter_reset = 0;
  CUDA_CHECK(cudaMemcpyAsync(params.global_device_counter,
                             &global_device_counter_reset, sizeof(uint32_t),
                             cudaMemcpyHostToDevice, stream));

  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, device_id);

  if (compute_geometry) {
    if (use_kahan) {
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm,
          payload_field_grad_wrt_geometry_triangle_kernel<D, true, true>,
          threads, 0);
      int blocks = blocks_per_sm * deviceProp.multiProcessorCount;
      payload_field_grad_wrt_geometry_triangle_kernel<D, true, true>
          <<<blocks, threads, 0, stream>>>(kernel_params);
    } else {
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm,
          payload_field_grad_wrt_geometry_triangle_kernel<D, false, true>,
          threads, 0);
      int blocks = blocks_per_sm * deviceProp.multiProcessorCount;
      payload_field_grad_wrt_geometry_triangle_kernel<D, false, true>
          <<<blocks, threads, 0, stream>>>(kernel_params);
    }
  } else {
    if (use_kahan) {
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm,
          payload_field_grad_wrt_geometry_triangle_kernel<D, true, false>,
          threads, 0);
      int blocks = blocks_per_sm * deviceProp.multiProcessorCount;
      payload_field_grad_wrt_geometry_triangle_kernel<D, true, false>
          <<<blocks, threads, 0, stream>>>(kernel_params);
    } else {
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm,
          payload_field_grad_wrt_geometry_triangle_kernel<D, false, false>,
          threads, 0);
      int blocks = blocks_per_sm * deviceProp.multiProcessorCount;
      payload_field_grad_wrt_geometry_triangle_kernel<D, false, false>
          <<<blocks, threads, 0, stream>>>(kernel_params);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

// ===========================================================================
// Explicit instantiations
// ===========================================================================
template void payload_field_grad_wrt_geometry_triangle<1>(
    const PayloadFieldGradWRTTriangleParams<1> &, int, const cudaStream_t &,
    bool);
template void payload_field_grad_wrt_geometry_triangle<2>(
    const PayloadFieldGradWRTTriangleParams<2> &, int, const cudaStream_t &,
    bool);
template void payload_field_grad_wrt_geometry_triangle<3>(
    const PayloadFieldGradWRTTriangleParams<3> &, int, const cudaStream_t &,
    bool);
template void payload_field_grad_wrt_geometry_triangle<4>(
    const PayloadFieldGradWRTTriangleParams<4> &, int, const cudaStream_t &,
    bool);
template void payload_field_grad_wrt_geometry_triangle<8>(
    const PayloadFieldGradWRTTriangleParams<8> &, int, const cudaStream_t &,
    bool);
template void payload_field_grad_wrt_geometry_triangle<16>(
    const PayloadFieldGradWRTTriangleParams<16> &, int, const cudaStream_t &,
    bool);
template void payload_field_grad_wrt_geometry_triangle<32>(
    const PayloadFieldGradWRTTriangleParams<32> &, int, const cudaStream_t &,
    bool);
template void payload_field_grad_wrt_geometry_triangle<64>(
    const PayloadFieldGradWRTTriangleParams<64> &, int, const cudaStream_t &,
    bool);
template void payload_field_grad_wrt_geometry_triangle<128>(
    const PayloadFieldGradWRTTriangleParams<128> &, int, const cudaStream_t &,
    bool);

// ===========================================================================
// Gradient w.r.t. the payload:   dL/dv_i^d = sum_j w_i(q_j) * g_j^d
//
// Generic over Geometry (PointNormal | Triangle). Node approximation is a
// second-order Taylor expansion of w_i(q) around the query-node center of mass
// c, contracted with the precomputed node moments of g_j^d:
//
//   sum_j w_i(q_j) g_j^d ~= w_i(c) * M0^d + grad w_i(c) . M1^d
//                           + 1/2 Hess w_i(c) : M2^d
//
// with  M0 = sum g, M1 = sum g (q-c), M2 = sum g (q-c)(q-c)^T.
// ===========================================================================

// ---------------------------------------------------------------------------
// MaxAcc: payload channels accumulated per traversal pass.
//
// Every pass redoes the traversal and w_i / grad w_i / Hess w_i, so a larger
// MaxAcc means fewer passes (ceil(D / MaxAcc)) but more accumulator registers
// (2 * MaxAcc with Kahan, MaxAcc without) and a larger shared-memory slice.
// The optimum depends on the architecture, so it is chosen at compile time
// per device pass from __CUDA_ARCH__.
//
// NOTE: This is device code!
//
// Measured: sm75 (RTX 2080 + TITAN RTX, minimax over both), sm86 (RTX 3090),
// sm89 (RTX 4090), sm120 (RTX PRO 6000 Blackwell). sm80 and sm121+ are guesses.
// The result never exceeds D.
// ---------------------------------------------------------------------------
template <typename Geometry, uint32_t D, bool UseKahan>
__host__ __device__ constexpr auto payload_grad_max_acc() -> uint32_t {
  constexpr bool kTriangle = std::is_same_v<Geometry, Triangle>;
  uint32_t cap = 16;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
  // sm75 (Turing). 2080 and TITAN RTX disagree on PointNormal without Kahan
  // (2080 slightly prefers 16, TITAN 32 by ~10 %); 32 minimizes the worst case.
  if constexpr (kTriangle) {
    cap = UseKahan ? 16 : (D >= 128 ? 128 : 32); // one pass wins at D = 128
  } else {
    cap = UseKahan ? 8 : 32;
  }

#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 860)
  // sm80: no data. Same generation as sm86, so use the sm86 rule.
  if constexpr (kTriangle) {
    cap = UseKahan ? 16 : 32;
  } else {
    cap = UseKahan ? (D <= 16 ? 16 : 8) : 16;
  }

#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 890)
  // sm86 (RTX 3090)
  if constexpr (kTriangle) {
    cap = UseKahan ? 16 : 32;
  } else {
    cap = UseKahan ? (D <= 16 ? 16 : 8) : 16;
  }

#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
  // sm89 (RTX 4090), also used for sm90 (no data)
  if constexpr (kTriangle) {
    cap = UseKahan ? 16 : 64;
  } else {
    cap = UseKahan ? 8 : 16;
  }

#else
  // sm120 (RTX PRO 6000 Blackwell) and, without data, sm121 and above.
  // Also the value the host pass sees (unused there, see note above).
  if constexpr (kTriangle) {
    cap = UseKahan ? 32 : 64;
  } else {
    cap = UseKahan ? 16 : 32;
  }
#endif

  return D < cap ? D : cap;
}

// Raw (un-normalized) geometry inputs + loader, one specialization per type.
template <typename Geometry> struct RawGeometryInput;

template <> struct RawGeometryInput<PointNormal> {
  const Vec3 *points;
  const Vec3 *normals;
  __device__ __forceinline__ auto
  load_normalized(const uint32_t idx, const SceneNormalization &norm) const
      -> PointNormal {
    return norm.to_normalized(PointNormal{.p = points[idx], .n = normals[idx]});
  }
};

template <> struct RawGeometryInput<Triangle> {
  const Triangle *triangles;
  __device__ __forceinline__ auto
  load_normalized(const uint32_t idx, const SceneNormalization &norm) const
      -> Triangle {
    return norm.to_normalized(triangles[idx]);
  }
};

template <IsGeometry Geometry, uint32_t D>
struct PayloadFieldGradWRTPayloadKernelParams {
  RawGeometryInput<Geometry> geometry_input;
  const uint32_t *sort_indirections;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const BackwardPayloadTaylorCoefficients<D> *leaf_coefficients;
  const BackwardPayloadTaylorCoefficients<D> *node_coefficients;
  const AABB *leaf_aabbs;
  SoAView<Vec3> sorted_queries;
  const float *sorted_grad_outputs; // (M, D) bucket-strided, sorted
  float *payload_gradients;         // (N, payload_dim_user), original order
  uint32_t *global_device_counter;
  uint32_t query_count;
  uint32_t geometry_count;
  uint32_t payload_dim_user;
  float beta;
  typename Geometry::Context reg_context;
  SceneNormalization norm;
  const uint32_t *frontier = nullptr;       // query subtree roots
  const uint32_t *frontier_count = nullptr; // device scalar
  uint32_t geometry_tiles = 0;
  bool atomic_out = false;
  PerPrimEpsConfig per_prim_eps{};
};

// Shared-memory slice of the node coefficients for the MaxAcc channels of the
// current pass (640 B/warp for MaxAcc = 16, instead of 40*D B for the full
// struct). Per channel: 1 + 3 + 6 floats.
template <uint32_t MaxAcc> struct PayloadCoeffSlice {
  float zero[MaxAcc];
  Vec3 first[MaxAcc];
  SymMat3x3 second[MaxAcc];
};

// Cooperative (one warp) copy of channels [base_d, base_d + d_count) from the
// global coefficient struct. The three member arrays are contiguous in global
// memory, so each copy is a plain coalesced float range.
template <uint32_t D, uint32_t MaxAcc>
__device__ __forceinline__ void
load_payload_coeff_slice(PayloadCoeffSlice<MaxAcc> *dst,
                         const BackwardPayloadTaylorCoefficients<D> *src,
                         const uint32_t base_d, const uint32_t d_count,
                         const uint32_t lane_id) {
  using Coeffs = BackwardPayloadTaylorCoefficients<D>;
  static_assert(sizeof(Vec3) == 3 * sizeof(float), "Vec3 must be 3 floats");
  static_assert(sizeof(SymMat3x3) == 6 * sizeof(float),
                "SymMat3x3 must be 6 floats");
  static_assert(sizeof(Coeffs::zero_order) == D * sizeof(float),
                "zero_order must be a contiguous float[D]");
  static_assert(sizeof(Coeffs::first_order) == D * 3 * sizeof(float),
                "first_order must be a contiguous Vec3[D]");
  static_assert(sizeof(Coeffs::second_order) == D * 6 * sizeof(float),
                "second_order must be a contiguous SymMat3x3[D]");

  const float *zero =
      reinterpret_cast<const float *>(&src->zero_order[0]) + base_d;
  const float *first =
      reinterpret_cast<const float *>(&src->first_order[0]) + 3 * base_d;
  const float *second =
      reinterpret_cast<const float *>(&src->second_order[0]) + 6 * base_d;
  float *dest_zero = dst->zero;
  auto *dest_first = reinterpret_cast<float *>(dst->first);
  auto *dest_second = reinterpret_cast<float *>(dst->second);

  for (uint32_t i = lane_id; i < d_count; i += 32) {
    dest_zero[i] = zero[i];
  }
  for (uint32_t i = lane_id; i < 3 * d_count; i += 32) {
    dest_first[i] = first[i];
  }
  for (uint32_t i = lane_id; i < 6 * d_count; i += 32) {
    dest_second[i] = second[i];
  }
}

// Second-order Taylor contribution of one query node to the d_count channels
// held in `coeffs`:
//   w(c) * M0 + grad w(c) . M1 + 1/2 Hess w(c) : M2
// w, grad and Hess depend only on (geometry, node), so they are computed once.
// The 1/2 and the doubling of the off-diagonals are folded into the Hessian so
// that each channel costs exactly 10 FMAs.
template <IsGeometry Geometry, uint32_t MaxAcc, bool UseKahan>
__device__ __forceinline__ void
payload_grad_taylor_accumulate(const Geometry &geom, const Vec3 &com,
                               const PayloadCoeffSlice<MaxAcc> &coeffs,
                               const uint32_t d_count,
                               const typename Geometry::Context &ctx,
                               float (&acc)[MaxAcc], float (&comp)[MaxAcc]) {
  const float w_at_c = geom.contributionToQuery(com, ctx);
  const Vec3 grad_w_at_c = geom.queryGradContribution(com, 1.F, ctx);
  const SymMat3x3 hess = geom.queryHessianContribution(com, 1.F, ctx);
  // 1/2 Hess : S  ==  h0/2 s0 + h1 s1 + h2 s2 + h3/2 s3 + h4 s4 + h5/2 s5
  const float h0 = 0.5F * hess.data[0];
  const float h1 = hess.data[1];
  const float h2 = hess.data[2];
  const float h3 = 0.5F * hess.data[3];
  const float h4 = hess.data[4];
  const float h5 = 0.5F * hess.data[5];

#pragma unroll
  for (uint32_t d = 0; d < MaxAcc; ++d) {
    if (d >= d_count) {
      break;
    }
    const Vec3 first = coeffs.first[d];
    const SymMat3x3 second = coeffs.second[d];
    float contribution = w_at_c * coeffs.zero[d];
    contribution = __fmaf_rn(grad_w_at_c.x, first.x, contribution);
    contribution = __fmaf_rn(grad_w_at_c.y, first.y, contribution);
    contribution = __fmaf_rn(grad_w_at_c.z, first.z, contribution);
    contribution = __fmaf_rn(h0, second.data[0], contribution);
    contribution = __fmaf_rn(h1, second.data[1], contribution);
    contribution = __fmaf_rn(h2, second.data[2], contribution);
    contribution = __fmaf_rn(h3, second.data[3], contribution);
    contribution = __fmaf_rn(h4, second.data[4], contribution);
    contribution = __fmaf_rn(h5, second.data[5], contribution);
    payload_accum_scalar<UseKahan>(acc[d], comp[d], contribution);
  }
}

// ===========================================================================
// Single-leaf kernel
// One thread per geometry element, loops over all queries.
// ===========================================================================
template <IsGeometry Geometry, uint32_t D, bool UseKahan>
__global__ void payload_field_grad_wrt_payload_single_leaf_kernel(
    __grid_constant__ const PayloadFieldGradWRTPayloadKernelParams<Geometry, D>
        params) {

  constexpr uint32_t MaxAcc = payload_grad_max_acc<Geometry, D, UseKahan>();

  const uint32_t my_geometry_idx = blockIdx.x * blockDim.x + threadIdx.x;

  __shared__ Vec3 shared_queries[32];
  __shared__ float shared_grad_outputs[32][D];

  if (threadIdx.x < params.query_count) {
    shared_queries[threadIdx.x] =
        Vec3::load(params.sorted_queries, threadIdx.x, params.query_count);
    const float *g =
        params.sorted_grad_outputs + static_cast<size_t>(threadIdx.x) * D;
    for (uint32_t c = 0; c < params.payload_dim_user; ++c) {
      shared_grad_outputs[threadIdx.x][c] = g[c];
    }
  }
  __syncthreads();

  if (my_geometry_idx >= params.geometry_count) {
    return;
  }

  const uint32_t original_idx = params.sort_indirections[my_geometry_idx];
  const Geometry my_geom =
      params.geometry_input.load_normalized(original_idx, params.norm);
  const typename Geometry::Context my_ctx =
      params.per_prim_eps.is_active()
          ? my_geom.resolve_context(original_idx, params.reg_context,
                                    params.per_prim_eps)
          : params.reg_context;

  const uint32_t d_total = params.payload_dim_user;
  for (uint32_t base_d = 0; base_d < d_total; base_d += MaxAcc) {
    const uint32_t d_count = min(MaxAcc, d_total - base_d);

    float acc[MaxAcc];
    float comp[MaxAcc];
#pragma unroll
    for (uint32_t d = 0; d < MaxAcc; ++d) {
      acc[d] = 0.F;
      comp[d] = 0.F;
    }

    for (uint32_t i = 0; i < params.query_count; ++i) {
      const float w_i = my_geom.contributionToQuery(shared_queries[i], my_ctx);
#pragma unroll
      for (uint32_t d = 0; d < MaxAcc; ++d) {
        if (d >= d_count) {
          break;
        }
        payload_accum_fma<UseKahan>(acc[d], comp[d], w_i,
                                    shared_grad_outputs[i][base_d + d]);
      }
    }

    float *out = params.payload_gradients +
                 static_cast<size_t>(original_idx) * d_total + base_d;
#pragma unroll
    for (uint32_t d = 0; d < MaxAcc; ++d) {
      if (d >= d_count) {
        break;
      }
      out[d] = acc[d];
    }
  }
}

// ===========================================================================
// Main kernel -- warp-based BVH traversal over the query tree (query_count >
// 32)
// ===========================================================================
template <IsGeometry Geometry, uint32_t D, bool UseKahan>
__global__ void __launch_bounds__(128) payload_field_grad_wrt_payload_kernel(
    __grid_constant__ const PayloadFieldGradWRTPayloadKernelParams<Geometry, D>
        params) {

  constexpr uint32_t MaxAcc = payload_grad_max_acc<Geometry, D, UseKahan>();

  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t lane_id = threadIdx.x % 32;

  __shared__ uint32_t shared_stack[4][64];
  __shared__ BVH8Node current_node_cache[4];
  __shared__ PayloadCoeffSlice<MaxAcc> coeff_slice_cache[4];
  __shared__ LeafPointers shared_leaf_ptrs[4];
  __shared__ Geometry shared_warp_geometry[4][32];

  uint32_t warp_tile_base;
  const uint32_t n_sub = *params.frontier_count;
  const uint32_t total_work = params.geometry_tiles * n_sub;

  while (true) {
    uint32_t work;
    if (lane_id == 0) {
      work = atomicAdd(params.global_device_counter, 1);
    }
    work = __shfl_sync(0xFFFFFFFF, work, 0);
    if (work >= total_work) {
      break;
    }
    const uint32_t root_entry = params.frontier[work / params.geometry_tiles];
    warp_tile_base = (work % params.geometry_tiles) * 32;

    // ---- Load geometry once per tile (unchanged across chunks). ----
    const uint32_t my_geometry_idx = warp_tile_base + lane_id;
    const bool my_active = my_geometry_idx < params.geometry_count;
    uint32_t original_geometry_idx = 0xFFFFFFFF;
    typename Geometry::Context my_ctx = params.reg_context;

    if (!my_active) {
      shared_warp_geometry[warp_id][lane_id] = Geometry{};
    } else {
      original_geometry_idx = params.sort_indirections[my_geometry_idx];
      const Geometry loaded = params.geometry_input.load_normalized(
          original_geometry_idx, params.norm);
      shared_warp_geometry[warp_id][lane_id] = loaded;
      if (params.per_prim_eps.is_active()) {
        my_ctx = loaded.resolve_context(original_geometry_idx,
                                        params.reg_context,
                                        params.per_prim_eps);
      }
    }
    __syncwarp();

    const uint32_t d_total = params.payload_dim_user; // <= D at runtime
    for (uint32_t base_d = 0; base_d < d_total; base_d += MaxAcc) {
      const uint32_t d_count = min(MaxAcc, d_total - base_d);

      float acc[MaxAcc];
      float comp[MaxAcc];
#pragma unroll
      for (uint32_t d = 0; d < MaxAcc; ++d) {
        acc[d] = 0.F;
        comp[d] = 0.F;
      }

      // Traversal state, reset per chunk.
      int my_required_stack_depth = std::numeric_limits<int>::max();
      if (!my_active) {
        my_required_stack_depth = -1;
      }

      int stack_ptr = 0;
      if ((root_entry & kFrontierLeafFlag) == 0U) {
        if (lane_id == 0) {
          shared_stack[warp_id][stack_ptr] = root_entry;
        }
        stack_ptr++;
      } else if (my_active) {
        // subtree is a single leaf: evaluate exactly
        const uint32_t leaf_idx = root_entry & ~kFrontierLeafFlag;
        const Geometry my_geom = shared_warp_geometry[warp_id][lane_id];
        for (uint32_t query_counter = 0; query_counter < LEAF_SIZE;
             ++query_counter) {
          const uint32_t query_idx = query_counter + leaf_idx * LEAF_SIZE;
          if (query_idx >= params.query_count) {
            break;
          }
          const Vec3 query =
              Vec3::load(params.sorted_queries, query_idx, params.query_count);
          const float w_i = my_geom.contributionToQuery(query, my_ctx);
          const float *g_j = params.sorted_grad_outputs +
                             static_cast<size_t>(query_idx) * D + base_d;
#pragma unroll
          for (uint32_t d = 0; d < MaxAcc; ++d) {
            if (d >= d_count) {
              break;
            }
            payload_accum_fma<UseKahan>(acc[d], comp[d], w_i, g_j[d]);
          }
        }
      }

      while (true) {
        uint32_t stack_not_empty_mask =
            __ballot_sync(0xFFFFFFFF, stack_ptr > 0);
        if (stack_not_empty_mask == 0) {
          break;
        }

        uint32_t current_node_idx;
        --stack_ptr;
        if (lane_id == 0) {
          current_node_idx = shared_stack[warp_id][stack_ptr];
        }
        current_node_idx = __shfl_sync(0xFFFFFFFF, current_node_idx, 0);
        load_shared_cooperative<BVH8Node>(&current_node_cache[warp_id],
                                          params.bvh8_nodes + current_node_idx,
                                          lane_id);
        __syncwarp();

        const BVH8Node &current_node = current_node_cache[warp_id];

        bool is_active = stack_ptr < my_required_stack_depth;
        if (is_active) {
          my_required_stack_depth = std::numeric_limits<int>::max();
        }

        bool need_taylor_coefficients =
            is_active &&
            should_node_be_approximated(shared_warp_geometry[warp_id][lane_id],
                                        current_node.getAABB(), params.beta,
                                        my_ctx);

        uint32_t load_taylor_coefficients_mask =
            __ballot_sync(0xFFFFFFFF, need_taylor_coefficients);
        if (load_taylor_coefficients_mask > 0) {
          __syncwarp(); // earlier readers of the slice cache are done
          load_payload_coeff_slice<D, MaxAcc>(&coeff_slice_cache[warp_id],
                                              params.node_coefficients +
                                                  current_node_idx,
                                              base_d, d_count, lane_id);
          __syncwarp();
        }

        if (need_taylor_coefficients) {
          payload_grad_taylor_accumulate<Geometry, MaxAcc, UseKahan>(
              shared_warp_geometry[warp_id][lane_id],
              current_node.getAABB().center_of_mass, coeff_slice_cache[warp_id],
              d_count, my_ctx, acc, comp);
          my_required_stack_depth = stack_ptr;
        }

        bool is_still_active = my_required_stack_depth > stack_ptr;
        uint32_t interest_mask = __ballot_sync(0xFFFFFFFF, is_still_active);
        if (interest_mask == 0) {
          continue;
        }

        bool is_leaf =
            lane_id < 8 ? current_node.getChildMeta(lane_id) == ChildType::LEAF
                        : false;
        uint32_t leaf_mask = __ballot_sync(0xFFFFFFFF, is_leaf);
        if (leaf_mask > 0) {
          load_shared_cooperative(&shared_leaf_ptrs[warp_id],
                                  &params.bvh8_leaf_pointers[current_node_idx],
                                  lane_id);
          __syncwarp();
        }

        uint32_t added_inner_node_counter = 0;
        for (uint32_t child_idx = 0; child_idx < 8; ++child_idx) {
          ChildType child_type = current_node.getChildMeta(child_idx);
          if (child_type == ChildType::EMPTY) {
            continue;
          }

          if (child_type == ChildType::LEAF) {
            const uint32_t leaf_idx =
                shared_leaf_ptrs[warp_id].indices[child_idx];
            const AABB child_aabb = params.leaf_aabbs[leaf_idx];

            bool need_leaf_coeffs =
                is_still_active &&
                should_node_be_approximated(
                    shared_warp_geometry[warp_id][lane_id], child_aabb,
                    params.beta, my_ctx);
            uint32_t needs_mask = __ballot_sync(0xFFFFFFFF, need_leaf_coeffs);
            if (needs_mask > 0) {
              __syncwarp(); // earlier readers of the slice cache are done
              load_payload_coeff_slice<D, MaxAcc>(&coeff_slice_cache[warp_id],
                                                  params.leaf_coefficients +
                                                      leaf_idx,
                                                  base_d, d_count, lane_id);
              __syncwarp();
            }

            bool is_detail_eval_needed = is_still_active;

            if (need_leaf_coeffs) {
              payload_grad_taylor_accumulate<Geometry, MaxAcc, UseKahan>(
                  shared_warp_geometry[warp_id][lane_id],
                  child_aabb.center_of_mass, coeff_slice_cache[warp_id],
                  d_count, my_ctx, acc, comp);
              is_detail_eval_needed = false;
            }

            if (is_detail_eval_needed) {
              const Geometry my_geom = shared_warp_geometry[warp_id][lane_id];

              for (uint32_t query_counter = 0; query_counter < LEAF_SIZE;
                   ++query_counter) {
                const uint32_t query_idx = query_counter + leaf_idx * LEAF_SIZE;
                if (query_idx >= params.query_count) {
                  break;
                }
                const Vec3 query = Vec3::load(params.sorted_queries, query_idx,
                                              params.query_count);
                const float w_i = my_geom.contributionToQuery(query, my_ctx);
                const float *g_j = params.sorted_grad_outputs +
                                   static_cast<size_t>(query_idx) * D + base_d;

#pragma unroll
                for (uint32_t d = 0; d < MaxAcc; ++d) {
                  if (d >= d_count) {
                    break;
                  }
                  payload_accum_fma<UseKahan>(acc[d], comp[d], w_i, g_j[d]);
                }
              }
            }
          } else {
            const uint32_t child_node_idx =
                current_node.child_base + added_inner_node_counter;
            added_inner_node_counter++;
            if (lane_id == 0) {
              shared_stack[warp_id][stack_ptr] = child_node_idx;
            }
            stack_ptr++;
          }
        }
      }

      // ---- Write this chunk's slice. ----
      if (my_required_stack_depth >= 0) {
        float *out = params.payload_gradients +
                     static_cast<size_t>(original_geometry_idx) * d_total +
                     base_d;
#pragma unroll
        for (uint32_t d = 0; d < MaxAcc; ++d) {
          if (d >= d_count) {
            break;
          }
          if (params.atomic_out) {
            atomicAdd(out + d, acc[d]);
          } else {
            out[d] = acc[d];
          }
        }
      }
      __syncwarp();
    }
  }
}

// ===========================================================================
// Launchers
// ===========================================================================
template <IsGeometry Geometry, uint32_t D, bool UseKahan>
void launch_gradient_wrt_payload(
    const PayloadFieldGradWRTPayloadKernelParams<Geometry, D> &kernel_params,
    int device_id, const cudaStream_t &stream) {
  if (kernel_params.query_count <= 32) {
    constexpr uint32_t threads = 256;
    const uint32_t blocks =
        (kernel_params.geometry_count + threads - 1) / threads;
    payload_field_grad_wrt_payload_single_leaf_kernel<Geometry, D, UseKahan>
        <<<blocks, threads, 0, stream>>>(kernel_params);
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  constexpr int threads = 128;
  CUDA_CHECK(cudaMemsetAsync(kernel_params.global_device_counter, 0,
                             sizeof(uint32_t), stream));

  int blocks_per_sm = 0;
  int sm_count = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_sm,
      payload_field_grad_wrt_payload_kernel<Geometry, D, UseKahan>, threads,
      0));
  CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                                    device_id));
  const int blocks = std::max(blocks_per_sm, 1) * sm_count;

  const uint32_t split =
      choose_query_split(kernel_params.geometry_count, blocks);
  uint32_t *frontier =
      make_query_frontier(kernel_params.bvh8_nodes,
                          kernel_params.bvh8_leaf_pointers, split, stream);
  PayloadFieldGradWRTPayloadKernelParams<Geometry, D> split_params =
      kernel_params;
  split_params.frontier = frontier;
  split_params.frontier_count = frontier + kFrontierCap;
  split_params.geometry_tiles = (kernel_params.geometry_count + 31) / 32;
  split_params.atomic_out = split > 1;
  if (split_params.atomic_out) {
    CUDA_CHECK(cudaMemsetAsync(kernel_params.payload_gradients, 0,
                               size_t(kernel_params.geometry_count) *
                                   kernel_params.payload_dim_user *
                                   sizeof(float),
                               stream));
  }

  payload_field_grad_wrt_payload_kernel<Geometry, D, UseKahan>
      <<<blocks, threads, 0, stream>>>(split_params);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaFreeAsync(frontier, stream));
}

template <uint32_t D>
void payload_field_grad_wrt_payload_point_normal(
    const PayloadFieldGradWRTPayloadPointNormalParams<D> &params, int device_id,
    const cudaStream_t &stream, bool use_kahan) {
  if (params.geometry_count == 0) {
    return;
  }
  const auto ctx = PointNormalContext::make(params.epsilon, params.scene_scale,
                                            params.dipole_kernel);

  const PayloadFieldGradWRTPayloadKernelParams<PointNormal, D> kernel_params{
      .geometry_input = {.points = params.points, .normals = params.normals},
      .sort_indirections = params.sort_indirections,
      .bvh8_nodes = params.bvh8_nodes,
      .bvh8_leaf_pointers = params.bvh8_leaf_pointers,
      .leaf_coefficients = params.leaf_coefficients,
      .node_coefficients = params.node_coefficients,
      .leaf_aabbs = params.leaf_aabbs,
      .sorted_queries = params.sorted_queries,
      .sorted_grad_outputs = params.sorted_grad_outputs,
      .payload_gradients = params.payload_gradients,
      .global_device_counter = params.global_device_counter,
      .query_count = params.query_count,
      .geometry_count = params.geometry_count,
      .payload_dim_user = params.payload_dim_user,
      .beta = params.beta,
      .reg_context = ctx,
      .norm = params.norm,
      .per_prim_eps = params.per_prim_eps,
  };

  if (use_kahan) {
    launch_gradient_wrt_payload<PointNormal, D, true>(kernel_params, device_id,
                                                      stream);
  } else {
    launch_gradient_wrt_payload<PointNormal, D, false>(kernel_params, device_id,
                                                       stream);
  }
}

template <uint32_t D>
void payload_field_grad_wrt_payload_triangle(
    const PayloadFieldGradWRTPayloadTriangleParams<D> &params, int device_id,
    const cudaStream_t &stream, bool use_kahan) {
  if (params.geometry_count == 0) {
    return;
  }
  const auto ctx = Triangle::Context::make(params.epsilon, params.scene_scale);

  const PayloadFieldGradWRTPayloadKernelParams<Triangle, D> kernel_params{
      .geometry_input = {.triangles = params.triangles},
      .sort_indirections = params.sort_indirections,
      .bvh8_nodes = params.bvh8_nodes,
      .bvh8_leaf_pointers = params.bvh8_leaf_pointers,
      .leaf_coefficients = params.leaf_coefficients,
      .node_coefficients = params.node_coefficients,
      .leaf_aabbs = params.leaf_aabbs,
      .sorted_queries = params.sorted_queries,
      .sorted_grad_outputs = params.sorted_grad_outputs,
      .payload_gradients = params.payload_gradients,
      .global_device_counter = params.global_device_counter,
      .query_count = params.query_count,
      .geometry_count = params.geometry_count,
      .payload_dim_user = params.payload_dim_user,
      .beta = params.beta,
      .reg_context = ctx,
      .norm = params.norm,
      .per_prim_eps = params.per_prim_eps};

  if (use_kahan) {
    launch_gradient_wrt_payload<Triangle, D, true>(kernel_params, device_id,
                                                   stream);
  } else {
    launch_gradient_wrt_payload<Triangle, D, false>(kernel_params, device_id,
                                                    stream);
  }
}

#define WINDER_INSTANTIATE_GRAD_WRT_PAYLOAD(DIM)                               \
  template void payload_field_grad_wrt_payload_point_normal<DIM>(              \
      const PayloadFieldGradWRTPayloadPointNormalParams<DIM> &, int,           \
      const cudaStream_t &, bool);                                             \
  template void payload_field_grad_wrt_payload_triangle<DIM>(                  \
      const PayloadFieldGradWRTPayloadTriangleParams<DIM> &, int,              \
      const cudaStream_t &, bool);

WINDER_INSTANTIATE_GRAD_WRT_PAYLOAD(1)
WINDER_INSTANTIATE_GRAD_WRT_PAYLOAD(2)
WINDER_INSTANTIATE_GRAD_WRT_PAYLOAD(3)
WINDER_INSTANTIATE_GRAD_WRT_PAYLOAD(4)
WINDER_INSTANTIATE_GRAD_WRT_PAYLOAD(8)
WINDER_INSTANTIATE_GRAD_WRT_PAYLOAD(16)
WINDER_INSTANTIATE_GRAD_WRT_PAYLOAD(32)
WINDER_INSTANTIATE_GRAD_WRT_PAYLOAD(64)
WINDER_INSTANTIATE_GRAD_WRT_PAYLOAD(128)

#undef WINDER_INSTANTIATE_GRAD_WRT_PAYLOAD

// ===========================================================================
// Two-stage adjoint (point-normal winding field)
// ===========================================================================
namespace {
constexpr uint32_t kTsStride =
    20; // 19 used: 3 (order 0) + 6 (1) + 10 (2) (payload two-stage)
constexpr uint32_t kTsWindStride = 36; // 35 used for harmonic rank-5 rows
// Harmonic rows: the far field is harmonic, so a rank-n tensor has 2n+1
// independent components. Ranks 1..5 fit in 35 floats.
constexpr uint32_t kTsCompsMax = 35;
constexpr uint32_t kTsExactStride = 8; // dP (3), dN (3), deps (1)
constexpr uint32_t kTsNil = 0xFFFFFFFFU;
constexpr uint32_t kTsChunk = 32; // list slots reserved per atomic

struct TwoStageNearEntry {
  uint32_t tile_base; // first sorted query index of the warp tile
  uint32_t mask;      // lanes (queries) of the tile that need the leaf exactly
  uint32_t next;      // next record of the same list or kTsNil
  uint32_t pad;
};

struct TwoStageKernelParams {
  SoAView<Vec3> sorted_queries;
  const float *sorted_grad_outputs;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const AABB *leaf_aabbs;
  SoAView<PointNormal> sorted_geometry;
  uint32_t query_count;
  uint32_t geometry_count;
  float *node_acc;
  float *leaf_acc;
  float *exact_acc;
  uint32_t *global_device_counter;
  float beta_2;
  PointNormalContext ctx;
  float q_scale;
  Vec3 q_offset;
  // harmonic rows with ranks 1..harm_rank (twostage_basis_harm),
  // comps = harm_rank^2 + 2 * harm_rank
  uint32_t comps;
  uint32_t harm_rank;
  // deferred near field: (leaf, query tile, lane mask) records in lock-free
  // linked lists, `near_split` list heads per leaf. Null list = scatter.
  TwoStageNearEntry *near_list;
  uint32_t *near_heads;
  uint32_t *near_counter;
  uint32_t near_capacity;
  uint32_t near_split;
  PerPrimEpsConfig per_prim_eps{};
};

// g * derivative of the order-2 node approximation w.r.t. its (symmetrised)
// moments, for a query at `query` and expansion centre `com`.
// v[0..2]  : G1_k   = r_k / (4 pi r^3)
// v[3..8]  : G2_ij  = (delta_ij - 3 r_i r_j) / (4 pi r^3)       xx xy xz yy yz
// zz v[9..18] : G3_ijk = (15 rrr - 3 (r delta)_sym) / (4 pi r^4)
//            xxx xxy xxz xyy xyz xzz yyy yyz yzz zzz
__device__ __forceinline__ void
twostage_basis(const Vec3 &query, const Vec3 &com, const float g, float *v) {
  const Vec3 r = com - query;
  // The callers evaluate this for the whole warp and pass g == 0 for lanes
  // that did not accept the node. Such a lane may sit exactly on the centre
  // (r == 0): 1/|r| = inf and 0 * inf = NaN would poison the warp reduction.
  // An accepting lane always has |r| > 0 (opening test).
  const float inv = g != 0.F ? r.inv_length() : 0.F;
  const float x = r.x * inv;
  const float y = r.y * inv;
  const float z = r.z * inv;
  const float f0 = g * 0.07957747154F * inv * inv;
  const float f1 = f0 * inv;
  const float f2 = f1 * inv;
  v[0] = f0 * x;
  v[1] = f0 * y;
  v[2] = f0 * z;
  v[3] = f1 * (1.F - 3.F * x * x);
  v[4] = f1 * (-3.F * x * y);
  v[5] = f1 * (-3.F * x * z);
  v[6] = f1 * (1.F - 3.F * y * y);
  v[7] = f1 * (-3.F * y * z);
  v[8] = f1 * (1.F - 3.F * z * z);
  v[9] = f2 * (15.F * x * x * x - 9.F * x);
  v[10] = f2 * (15.F * x * x * y - 3.F * y);
  v[11] = f2 * (15.F * x * x * z - 3.F * z);
  v[12] = f2 * (15.F * x * y * y - 3.F * x);
  v[13] = f2 * (15.F * x * y * z);
  v[14] = f2 * (15.F * x * z * z - 3.F * x);
  v[15] = f2 * (15.F * y * y * y - 9.F * y);
  v[16] = f2 * (15.F * y * y * z - 3.F * z);
  v[17] = f2 * (15.F * y * z * z - 3.F * y);
  v[18] = f2 * (15.F * z * z * z - 9.F * z);
}

} // namespace
#include "twostage_harm.cuh"
namespace {

// Warp-reduce the first `comps` values (<= kTsCompsMax) of the accepting lanes
// and add them to one accumulator row; lane (k mod 32) issues the atomic for
// component k.
__device__ __forceinline__ void twostage_accumulate(float *row, const float *v,
                                                    const uint32_t lane_id,
                                                    const uint32_t mask,
                                                    const bool fast,
                                                    const uint32_t comps) {
  if (fast && __popc(mask) <= 2) {
    // few acceptors: they write directly, no warp reduction
    if ((mask >> lane_id) & 1U) {
#pragma unroll
      for (uint32_t k = 0; k < kTsCompsMax; ++k) {
        if (k < comps) {
          atomicAdd(row + k, v[k]);
        }
      }
    }
    return;
  }
#pragma unroll
  for (uint32_t k = 0; k < kTsCompsMax; ++k) {
    if (k < comps) { // uniform across the warp
      const float s = warp_reduce_add_xor(v[k]);
      if (lane_id == (k & 31U)) {
        atomicAdd(row + k, s);
      }
    }
  }
}

__global__ void __launch_bounds__(128)
    winding_field_twostage_gather_kernel(const TwoStageKernelParams params) {
  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t lane_id = threadIdx.x % 32;

  __shared__ uint32_t shared_stack[4][64];
  __shared__ BVH8Node current_node_cache[4];
  __shared__ LeafPointers shared_leaf_ptrs[4];
  uint32_t warp_tile_base;
  const float two_eps = params.ctx.reg_band();
  const float beta_2 = params.beta_2;
  // lane 0 only: reserved slots of the near-field record list
  uint32_t chunk_next = 0;
  uint32_t chunk_left = 0;
  bool list_full = params.near_list == nullptr;

  while (true) {
    if (lane_id == 0) {
      warp_tile_base = atomicAdd(params.global_device_counter, 32);
    }
    warp_tile_base = __shfl_sync(0xFFFFFFFF, warp_tile_base, 0);
    if (warp_tile_base >= params.query_count) {
      break;
    }

    int my_required_stack_depth = std::numeric_limits<int>::max();
    const uint32_t my_query_idx = warp_tile_base + lane_id;
    Vec3 my_query{0.F, 0.F, 0.F};
    float my_g = 0.F;
    if (my_query_idx >= params.query_count) {
      my_required_stack_depth = -1;
    } else {
      const size_t s = params.sorted_queries.stride;
      my_query = Vec3{params.sorted_queries.base_ptr[my_query_idx],
                      params.sorted_queries.base_ptr[s + my_query_idx],
                      params.sorted_queries.base_ptr[2 * s + my_query_idx]} *
                     params.q_scale +
                 params.q_offset;
      my_g = params.sorted_grad_outputs[my_query_idx];
    }

    int stack_ptr = 0;
    if (lane_id == 0) {
      shared_stack[warp_id][stack_ptr] = 0;
    }
    stack_ptr++;

    while (true) {
      uint32_t stack_not_empty_mask = __ballot_sync(0xFFFFFFFF, stack_ptr > 0);
      if (stack_not_empty_mask == 0) {
        break;
      }
      uint32_t current_node_idx = 0;
      --stack_ptr;
      if (lane_id == 0) {
        current_node_idx = shared_stack[warp_id][stack_ptr];
      }
      current_node_idx = __shfl_sync(0xFFFFFFFF, current_node_idx, 0);
      load_shared_cooperative<BVH8Node>(&current_node_cache[warp_id],
                                        params.bvh8_nodes + current_node_idx,
                                        lane_id);
      __syncwarp();
      const BVH8Node &current_node = current_node_cache[warp_id];

      bool is_active = stack_ptr < my_required_stack_depth;
      if (is_active) {
        my_required_stack_depth = std::numeric_limits<int>::max();
      }

      const AABB node_aabb = current_node.getAABB();
      const float node_band =
          params.per_prim_eps.node_max_band != nullptr
              ? params.per_prim_eps.node_max_band[current_node_idx]
              : two_eps;
      const bool accept_node =
          is_active &&
          should_node_be_approximated(my_query, node_aabb, beta_2, node_band);
      const uint32_t accept_node_mask = __ballot_sync(0xFFFFFFFF, accept_node);
      if (accept_node_mask != 0) {
        float v[kTsCompsMax];
        twostage_basis_harm(my_query, node_aabb.center_of_mass,
                            accept_node ? my_g : 0.F, params.harm_rank, v);
        twostage_accumulate(params.node_acc +
                                static_cast<size_t>(current_node_idx) *
                                    kTsWindStride,
                            v, lane_id, accept_node_mask, true, params.comps);
      }
      if (accept_node) {
        my_required_stack_depth = stack_ptr;
      }
      bool is_still_active = my_required_stack_depth > stack_ptr;
      uint32_t interest_mask = __ballot_sync(0xFFFFFFFF, is_still_active);
      if (interest_mask == 0) {
        continue;
      }
      bool is_leaf = lane_id < 8
                         ? current_node.getChildMeta(lane_id) == ChildType::LEAF
                         : false;
      uint32_t leaf_mask = __ballot_sync(0xFFFFFFFF, is_leaf);
      if (leaf_mask > 0) {
        load_shared_cooperative(&shared_leaf_ptrs[warp_id],
                                &params.bvh8_leaf_pointers[current_node_idx],
                                lane_id);
        __syncwarp();
      }

      uint32_t added_inner_node_counter = 0;
      for (uint32_t child_idx = 0; child_idx < 8; ++child_idx) {
        ChildType child_type = current_node.getChildMeta(child_idx);
        if (child_type == ChildType::EMPTY) {
          continue;
        }
        if (child_type == ChildType::LEAF) {
          const uint32_t leaf_idx =
              shared_leaf_ptrs[warp_id].indices[child_idx];
          const AABB child_aabb = params.leaf_aabbs[leaf_idx];
          const float leaf_band =
              params.per_prim_eps.leaf_max_band != nullptr
                  ? params.per_prim_eps.leaf_max_band[leaf_idx]
                  : two_eps;
          const bool accept_leaf =
              is_still_active && should_node_be_approximated(
                                     my_query, child_aabb, beta_2, leaf_band);
          const uint32_t accept_leaf_mask =
              __ballot_sync(0xFFFFFFFF, accept_leaf);
          if (accept_leaf_mask != 0) {
            float v[kTsCompsMax];
            twostage_basis_harm(my_query, child_aabb.center_of_mass,
                                accept_leaf ? my_g : 0.F, params.harm_rank, v);
            twostage_accumulate(
                params.leaf_acc + static_cast<size_t>(leaf_idx) * kTsWindStride,
                v, lane_id, accept_leaf_mask, true, params.comps);
          }
          uint32_t detailed_mask =
              __ballot_sync(0xFFFFFFFF, is_still_active && !accept_leaf);
          if (detailed_mask == 0) {
            continue;
          }
          if (params.near_list != nullptr) {
            // Deferred near field: record (leaf, tile, mask); a later
            // leaf-parallel kernel evaluates the pairs without atomics.
            int recorded = 0;
            if (lane_id == 0 && !list_full) {
              if (chunk_left == 0) {
                chunk_next = atomicAdd(params.near_counter, kTsChunk);
                if (chunk_next + kTsChunk <= params.near_capacity) {
                  chunk_left = kTsChunk;
                } else {
                  list_full = true;
                }
              }
              if (chunk_left > 0) {
                const uint32_t slot = chunk_next++;
                chunk_left--;
                const uint32_t h = (warp_tile_base / 32) % params.near_split;
                const uint32_t old = atomicExch(
                    params.near_heads + leaf_idx * params.near_split + h, slot);
                params.near_list[slot] =
                    TwoStageNearEntry{warp_tile_base, detailed_mask, old, 0U};
                recorded = 1;
              }
            }
            recorded = __shfl_sync(0xFFFFFFFF, recorded, 0);
            if (recorded != 0) {
              continue;
            }
          }
          // Exact part: every lane owns one primitive of the leaf and sums the
          // gradients of all interested queries of the warp.
          const uint32_t my_geometry_idx = leaf_idx * 32 + lane_id;
          const bool in_bounds = my_geometry_idx < params.geometry_count;
          const PointNormal my_geometry = PointNormal::load(
              params.sorted_geometry, my_geometry_idx, params.geometry_count);
          const PointNormalContext my_ctx =
              (in_bounds && params.per_prim_eps.is_active())
                  ? my_geometry.resolve_context(my_geometry_idx, params.ctx,
                                                params.per_prim_eps)
                  : params.ctx;
          Vec3 acc_p = Vec3::zero();
          Vec3 acc_n = Vec3::zero();
          float acc_e = 0.F;
          while (detailed_mask > 0) {
            const int leader = __ffs(detailed_mask) - 1;
            detailed_mask &= ~(1U << leader);
            const Vec3 q{__shfl_sync(0xFFFFFFFF, my_query.x, leader),
                         __shfl_sync(0xFFFFFFFF, my_query.y, leader),
                         __shfl_sync(0xFFFFFFFF, my_query.z, leader)};
            const float g = __shfl_sync(0xFFFFFFFF, my_g, leader);
            if (in_bounds) {
              const auto c =
                  my_geometry.gradContributionOfQuery(q, g, my_ctx);
              acc_p += c.geometry.p;
              acc_n += c.geometry.n;
              acc_e += c.epsilon;
            }
          }
          if (in_bounds) {
            float *row = params.exact_acc +
                         static_cast<size_t>(my_geometry_idx) * kTsExactStride;
            atomicAdd(row + 0, acc_p.x);
            atomicAdd(row + 1, acc_p.y);
            atomicAdd(row + 2, acc_p.z);
            atomicAdd(row + 3, acc_n.x);
            atomicAdd(row + 4, acc_n.y);
            atomicAdd(row + 5, acc_n.z);
            if (my_ctx.inv_eps_length > 0.F) {
              atomicAdd(row + 6, acc_e);
            }
          }
        } else {
          uint32_t child_node_idx =
              current_node.child_base + added_inner_node_counter;
          added_inner_node_counter++;
          if (lane_id == 0) {
            shared_stack[warp_id][stack_ptr] = child_node_idx;
          }
          stack_ptr++;
        }
      }
    }
  }
}

// Deferred near field: one warp per (leaf, list); lane = primitive of the leaf.
__global__ void __launch_bounds__(128)
    winding_field_twostage_near_kernel(const TwoStageKernelParams params,
                                       const uint32_t work_items) {
  const uint32_t lane_id = threadIdx.x % 32;
  uint32_t work = 0;
  const size_t qs = params.sorted_queries.stride;
  while (true) {
    if (lane_id == 0) {
      work = atomicAdd(params.global_device_counter, 1);
    }
    work = __shfl_sync(0xFFFFFFFF, work, 0);
    if (work >= work_items) {
      break;
    }
    uint32_t e = params.near_heads[work];
    if (e == kTsNil) {
      continue;
    }
    const uint32_t leaf_idx = work / params.near_split;
    const uint32_t my_geometry_idx = leaf_idx * 32 + lane_id;
    const bool in_bounds = my_geometry_idx < params.geometry_count;
    const PointNormal my_geometry = PointNormal::load(
        params.sorted_geometry, my_geometry_idx, params.geometry_count);
    const PointNormalContext my_ctx =
        (in_bounds && params.per_prim_eps.is_active())
            ? my_geometry.resolve_context(my_geometry_idx, params.ctx,
                                          params.per_prim_eps)
            : params.ctx;
    Vec3 acc_p = Vec3::zero();
    Vec3 acc_n = Vec3::zero();
    float acc_e = 0.F;
    while (e != kTsNil) {
      const TwoStageNearEntry entry = params.near_list[e];
      uint32_t mask = entry.mask;
      while (mask != 0) {
        const uint32_t j = entry.tile_base + (__ffs(mask) - 1);
        mask &= mask - 1;
        const Vec3 q = Vec3{params.sorted_queries.base_ptr[j],
                            params.sorted_queries.base_ptr[qs + j],
                            params.sorted_queries.base_ptr[2 * qs + j]} *
                           params.q_scale +
                       params.q_offset;
        const float g = params.sorted_grad_outputs[j];
        if (in_bounds) {
          const auto c = my_geometry.gradContributionOfQuery(q, g, my_ctx);
          acc_p += c.geometry.p;
          acc_n += c.geometry.n;
          acc_e += c.epsilon;
        }
      }
      e = entry.next;
    }
    if (in_bounds) {
      float *row = params.exact_acc +
                   static_cast<size_t>(my_geometry_idx) * kTsExactStride;
      atomicAdd(row + 0, acc_p.x);
      atomicAdd(row + 1, acc_p.y);
      atomicAdd(row + 2, acc_p.z);
      atomicAdd(row + 3, acc_n.x);
      atomicAdd(row + 4, acc_n.y);
      atomicAdd(row + 5, acc_n.z);
      atomicAdd(row + 6, acc_e);
    }
  }
}

// Contribution of one local expansion (accumulator row A about centre c) to
// the gradient of a primitive with offset d = p - c and scaled normal n:
//   dL/dn_k = A1_k + A2_ik d_i + 1/2 A3_ijk d_i d_j
//   dL/dp_i = A2_ij n_j + A3_ijk d_j n_k
__device__ __forceinline__ void twostage_apply(const float *A, const Vec3 &d,
                                               const Vec3 &n, Vec3 &gp,
                                               Vec3 &gn) {
  const float a1x = A[0], a1y = A[1], a1z = A[2];
  const float xx = A[3], xy = A[4], xz = A[5], yy = A[6], yz = A[7], zz = A[8];
  const float xxx = A[9], xxy = A[10], xxz = A[11], xyy = A[12], xyz = A[13],
              xzz = A[14], yyy = A[15], yyz = A[16], yzz = A[17], zzz = A[18];
  // B_ij = A3_ijk d_k (symmetric)
  const float bxx = xxx * d.x + xxy * d.y + xxz * d.z;
  const float bxy = xxy * d.x + xyy * d.y + xyz * d.z;
  const float bxz = xxz * d.x + xyz * d.y + xzz * d.z;
  const float byy = xyy * d.x + yyy * d.y + yyz * d.z;
  const float byz = xyz * d.x + yyz * d.y + yzz * d.z;
  const float bzz = xzz * d.x + yzz * d.y + zzz * d.z;
  gn.x += a1x + (xx + 0.5F * bxx) * d.x + (xy + 0.5F * bxy) * d.y +
          (xz + 0.5F * bxz) * d.z;
  gn.y += a1y + (xy + 0.5F * bxy) * d.x + (yy + 0.5F * byy) * d.y +
          (yz + 0.5F * byz) * d.z;
  gn.z += a1z + (xz + 0.5F * bxz) * d.x + (yz + 0.5F * byz) * d.y +
          (zz + 0.5F * bzz) * d.z;
  gp.x += (xx + bxx) * n.x + (xy + bxy) * n.y + (xz + bxz) * n.z;
  gp.y += (xy + bxy) * n.x + (yy + byy) * n.y + (yz + byz) * n.z;
  gp.z += (xz + bxz) * n.x + (yz + byz) * n.y + (zz + bzz) * n.z;
}

__global__ void winding_field_twostage_pushdown_kernel(
    const BVH8Node *__restrict__ bvh8_nodes,
    const AABB *__restrict__ leaf_aabbs,
    const uint32_t *__restrict__ node_parents,
    const uint32_t *__restrict__ leaf_parents,
    const SoAView<PointNormal> sorted_geometry,
    const uint32_t *__restrict__ sort_indirections,
    const float *__restrict__ node_acc, const float *__restrict__ leaf_acc,
    const float *__restrict__ exact_acc, const uint32_t geometry_count,
    const SceneNormalization norm, float *__restrict__ gradients,
    float *__restrict__ epsilon_gradients, const uint32_t harm_rank_n,
    const uint32_t harm_rank_p, const PerPrimEpsConfig per_prim_eps) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= geometry_count) {
    return;
  }
  const PointNormal pn = PointNormal::load(sorted_geometry, i, geometry_count);
  const float *e = exact_acc + static_cast<size_t>(i) * kTsExactStride;
  Vec3 gp{e[0], e[1], e[2]};
  Vec3 gn{e[3], e[4], e[5]};
  const uint32_t leaf = i / 32;
  {
    const float *row = leaf_acc + static_cast<size_t>(leaf) * kTsWindStride;
    const Vec3 d = pn.p - leaf_aabbs[leaf].center_of_mass;
    twostage_apply_harm(row, d, pn.n, harm_rank_n, harm_rank_p, gp, gn);
  }
  uint32_t node = leaf_parents[leaf];
  for (int depth = 0; depth < 64; ++depth) {
    const float *row = node_acc + static_cast<size_t>(node) * kTsWindStride;
    const Vec3 d = pn.p - bvh8_nodes[node]._aabb_com;
    twostage_apply_harm(row, d, pn.n, harm_rank_n, harm_rank_p, gp, gn);
    if (node == 0) {
      break;
    }
    node = node_parents[node];
  }
  float grad_eps = e[6];
  if (per_prim_eps.is_area_derived()) {
    PointNormal grad_pn{.p = gp, .n = gn};
    pn.apply_area_scale_chain_rule(grad_pn, grad_eps, per_prim_eps.area_scale,
                                   norm.scale);
    gp = grad_pn.p;
    gn = grad_pn.n;
  }
  const uint32_t o = sort_indirections[i];
  float *out = gradients + static_cast<size_t>(o) * 6;
  out[0] = gn.x * norm.scale2;
  out[1] = gn.y * norm.scale2;
  out[2] = gn.z * norm.scale2;
  out[3] = gp.x * norm.scale;
  out[4] = gp.y * norm.scale;
  out[5] = gp.z * norm.scale;
  epsilon_gradients[o] = grad_eps;
}

// Single-leaf exact fallback for geometry_count <= LEAF_SIZE (node_count == 0).
__global__ void __launch_bounds__(128)
    winding_field_twostage_single_leaf_kernel(
        const SoAView<Vec3> sorted_queries,
        const float *__restrict__ sorted_grad_outputs,
        const uint32_t query_count, const SoAView<PointNormal> sorted_geometry,
        const uint32_t geometry_count, const float q_scale, const Vec3 q_offset,
        const PointNormalContext ctx, const PerPrimEpsConfig per_prim_eps,
        float *__restrict__ exact_acc) {
  const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const uint32_t lane_id = threadIdx.x % 32;
  const uint32_t num_warps = (gridDim.x * blockDim.x) / 32;

  const bool in_bounds = lane_id < geometry_count;
  const PointNormal my_geometry =
      PointNormal::load(sorted_geometry, lane_id, geometry_count);
  const PointNormalContext my_ctx =
      (in_bounds && per_prim_eps.is_active())
          ? my_geometry.resolve_context(lane_id, ctx, per_prim_eps)
          : ctx;
  Vec3 acc_p = Vec3::zero();
  Vec3 acc_n = Vec3::zero();
  float acc_e = 0.F;
  const size_t s = sorted_queries.stride;

  for (uint32_t tile = warp_id * 32; tile < query_count;
       tile += num_warps * 32) {
    const uint32_t q_idx = tile + lane_id;
    const bool q_valid = q_idx < query_count;
    Vec3 my_q{0.F, 0.F, 0.F};
    float my_g = 0.F;
    if (q_valid) {
      my_q = Vec3{sorted_queries.base_ptr[q_idx],
                  sorted_queries.base_ptr[s + q_idx],
                  sorted_queries.base_ptr[2 * s + q_idx]} *
                 q_scale +
             q_offset;
      my_g = sorted_grad_outputs[q_idx];
    }
    uint32_t active = __ballot_sync(0xFFFFFFFF, q_valid);
    while (active > 0) {
      const int leader = __ffs(active) - 1;
      active &= ~(1U << leader);
      const Vec3 q{__shfl_sync(0xFFFFFFFF, my_q.x, leader),
                   __shfl_sync(0xFFFFFFFF, my_q.y, leader),
                   __shfl_sync(0xFFFFFFFF, my_q.z, leader)};
      const float g = __shfl_sync(0xFFFFFFFF, my_g, leader);
      if (in_bounds) {
        const auto c = my_geometry.gradContributionOfQuery(q, g, my_ctx);
        acc_p += c.geometry.p;
        acc_n += c.geometry.n;
        acc_e += c.epsilon;
      }
    }
  }
  if (in_bounds) {
    float *row = exact_acc + static_cast<size_t>(lane_id) * kTsExactStride;
    atomicAdd(row + 0, acc_p.x);
    atomicAdd(row + 1, acc_p.y);
    atomicAdd(row + 2, acc_p.z);
    atomicAdd(row + 3, acc_n.x);
    atomicAdd(row + 4, acc_n.y);
    atomicAdd(row + 5, acc_n.z);
    if (my_ctx.inv_eps_length > 0.F) {
      atomicAdd(row + 6, acc_e);
    }
  }
}

__global__ void winding_field_twostage_single_leaf_scatter_kernel(
    const float *__restrict__ exact_acc,
    const SoAView<PointNormal> sorted_geometry,
    const uint32_t *__restrict__ sort_indirections,
    const uint32_t geometry_count, const SceneNormalization norm,
    const PerPrimEpsConfig per_prim_eps, float *__restrict__ gradients,
    float *__restrict__ epsilon_gradients) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= geometry_count) {
    return;
  }
  const float *e = exact_acc + static_cast<size_t>(i) * kTsExactStride;
  Vec3 gp{e[0], e[1], e[2]};
  Vec3 gn{e[3], e[4], e[5]};
  float grad_eps = e[6];
  if (per_prim_eps.is_area_derived()) {
    const PointNormal pn =
        PointNormal::load(sorted_geometry, i, geometry_count);
    PointNormal grad_pn{.p = gp, .n = gn};
    pn.apply_area_scale_chain_rule(grad_pn, grad_eps, per_prim_eps.area_scale,
                                   norm.scale);
    gp = grad_pn.p;
    gn = grad_pn.n;
  }
  const uint32_t o = sort_indirections[i];
  float *out = gradients + static_cast<size_t>(o) * 6;
  out[0] = gn.x * norm.scale2;
  out[1] = gn.y * norm.scale2;
  out[2] = gn.z * norm.scale2;
  out[3] = gp.x * norm.scale;
  out[4] = gp.y * norm.scale;
  out[5] = gp.z * norm.scale;
  epsilon_gradients[o] = grad_eps;
}
} // namespace

void winding_field_adjoint_twostage_point_normal(
    const TwoStageAdjointParams &params, int device_id,
    const cudaStream_t &stream) {
  if (params.geometry_count == 0 || params.query_count == 0) {
    return;
  }
  const float q_scale = params.norm.scale / params.query_norm.scale;
  const Vec3 q_offset =
      (params.query_norm.min_p - params.norm.min_p) * params.norm.scale;
  const size_t exact_bytes = static_cast<size_t>(params.geometry_count) *
                             kTsExactStride * sizeof(float);
  float *exact_acc;
  CUDA_CHECK(cudaMallocAsync(&exact_acc, exact_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(exact_acc, 0, exact_bytes, stream));

  if (params.node_count == 0 || params.geometry_count <= 32) {
    const int threads = 128;
    const uint32_t tiles = (params.query_count + 31) / 32;
    int sm_count = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                                      device_id));
    const int blocks = std::max(
        1, std::min<int>(sm_count * 4, static_cast<int>((tiles + 3) / 4)));
    winding_field_twostage_single_leaf_kernel<<<blocks, threads, 0, stream>>>(
        params.sorted_queries, params.sorted_grad_outputs, params.query_count,
        params.sorted_geometry, params.geometry_count, q_scale, q_offset,
        PointNormalContext::make(params.epsilon, params.norm.scale,
                                 params.dipole_kernel),
        params.per_prim_eps, exact_acc);
    CUDA_CHECK(cudaGetLastError());
    winding_field_twostage_single_leaf_scatter_kernel<<<1, 32, 0, stream>>>(
        exact_acc, params.sorted_geometry, params.sort_indirections,
        params.geometry_count, params.norm, params.per_prim_eps,
        params.gradients, params.epsilon_gradients);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFreeAsync(exact_acc, stream));
    return;
  }

  const uint32_t leaf_count = (params.geometry_count + 31) / 32;
  const uint32_t harm_rank =
      std::min<uint32_t>(std::max<uint32_t>(params.harm_rank, 3U), 5U);
  const uint32_t harm_rank_n =
      std::min<uint32_t>(std::max<uint32_t>(params.harm_rank_n, 1U), harm_rank);
  const size_t node_bytes =
      static_cast<size_t>(params.node_count) * kTsWindStride * sizeof(float);
  const size_t leaf_bytes =
      static_cast<size_t>(leaf_count) * kTsWindStride * sizeof(float);
  float *node_acc;
  float *leaf_acc;
  uint32_t *counter;
  CUDA_CHECK(cudaMallocAsync(&node_acc, node_bytes, stream));
  CUDA_CHECK(cudaMallocAsync(&leaf_acc, leaf_bytes, stream));
  CUDA_CHECK(cudaMallocAsync(&counter, sizeof(uint32_t), stream));
  CUDA_CHECK(cudaMemsetAsync(node_acc, 0, node_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(leaf_acc, 0, leaf_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(counter, 0, sizeof(uint32_t), stream));

  TwoStageKernelParams kp{.sorted_queries = params.sorted_queries,
                          .sorted_grad_outputs = params.sorted_grad_outputs,
                          .bvh8_nodes = params.bvh8_nodes,
                          .bvh8_leaf_pointers = params.bvh8_leaf_pointers,
                          .leaf_aabbs = params.leaf_aabbs,
                          .sorted_geometry = params.sorted_geometry,
                          .query_count = params.query_count,
                          .geometry_count = params.geometry_count,
                          .node_acc = node_acc,
                          .leaf_acc = leaf_acc,
                          .exact_acc = exact_acc,
                          .global_device_counter = counter,
                          .beta_2 = params.beta * params.beta,
                          .ctx = PointNormalContext::make(params.epsilon, params.norm.scale,
                                      params.dipole_kernel),
                          .q_scale = q_scale,
                          .q_offset = q_offset,
                          .comps = harm_rank * harm_rank + 2 * harm_rank,
                          .harm_rank = harm_rank,
                          .near_list = nullptr,
                          .near_heads = nullptr,
                          .near_counter = nullptr,
                          .near_capacity = 0,
                          .near_split = 1,
                          .per_prim_eps = params.per_prim_eps};

  int threads = 128;
  int blocks_per_sm = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_sm, winding_field_twostage_gather_kernel, threads, 0);
  int sm_count = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                                    device_id));
  int blocks = std::max(blocks_per_sm, 1) * sm_count;

  uint32_t work_items = 0;
  // Near field: deferred (recorded, then leaf-parallel without contention)
  // pays off while many warps hit the same few leaves; for large clouds the
  // in-traversal scatter is cheaper. Measured crossover: about 1e5 points.
  const bool deferred_near = leaf_count <= 4096;
  if (deferred_near) {
    const uint64_t want = 24ULL * static_cast<uint64_t>(blocks) * 4;
    uint32_t split = 1;
    if (leaf_count < want) {
      split = static_cast<uint32_t>(
          std::min<uint64_t>(1024, (want + leaf_count - 1) / leaf_count));
    }
    const uint32_t per_tile = 384;
    const uint64_t cap64 =
        static_cast<uint64_t>((params.query_count + 31) / 32) * per_tile +
        static_cast<uint64_t>(blocks) * 4 * kTsChunk;
    kp.near_capacity =
        static_cast<uint32_t>(std::min<uint64_t>(cap64, 0x7FFFFFFFULL));
    kp.near_split = split;
    work_items = leaf_count * split;
    const size_t near_bytes =
        static_cast<size_t>(kp.near_capacity) * sizeof(TwoStageNearEntry);
    CUDA_CHECK(cudaMallocAsync(&kp.near_list, near_bytes, stream));
    CUDA_CHECK(cudaMallocAsync(
        &kp.near_heads, static_cast<size_t>(work_items) * sizeof(uint32_t),
        stream));
    CUDA_CHECK(cudaMallocAsync(&kp.near_counter, sizeof(uint32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(
        kp.near_heads, 0xFF, static_cast<size_t>(work_items) * sizeof(uint32_t),
        stream));
    CUDA_CHECK(cudaMemsetAsync(kp.near_counter, 0, sizeof(uint32_t), stream));
  }

  winding_field_twostage_gather_kernel<<<blocks, threads, 0, stream>>>(kp);
  CUDA_CHECK(cudaGetLastError());

  if (deferred_near) {
    CUDA_CHECK(cudaMemsetAsync(counter, 0, sizeof(uint32_t), stream));
    int near_blocks_per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &near_blocks_per_sm, winding_field_twostage_near_kernel, threads, 0);
    const int near_blocks =
        std::min<int>(std::max(near_blocks_per_sm, 1) * sm_count,
                      static_cast<int>((work_items + 3) / 4));
    winding_field_twostage_near_kernel<<<near_blocks, threads, 0, stream>>>(
        kp, work_items);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFreeAsync(kp.near_list, stream));
    CUDA_CHECK(cudaFreeAsync(kp.near_heads, stream));
    CUDA_CHECK(cudaFreeAsync(kp.near_counter, stream));
  }

  const uint32_t t2 = 256;
  winding_field_twostage_pushdown_kernel<<<
      (params.geometry_count + t2 - 1) / t2, t2, 0, stream>>>(
      params.bvh8_nodes, params.leaf_aabbs, params.node_parents,
      params.leaf_parents, params.sorted_geometry, params.sort_indirections,
      node_acc, leaf_acc, exact_acc, params.geometry_count, params.norm,
      params.gradients, params.epsilon_gradients, harm_rank_n, harm_rank,
      params.per_prim_eps);
  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaFreeAsync(node_acc, stream));
  CUDA_CHECK(cudaFreeAsync(leaf_acc, stream));
  CUDA_CHECK(cudaFreeAsync(exact_acc, stream));
  CUDA_CHECK(cudaFreeAsync(counter, stream));
}

// ===========================================================================
// Two-stage adjoint of the payload field w.r.t. the payload (point-normal)
// ===========================================================================
namespace {
struct TwoStagePayloadKernelParams {
  SoAView<Vec3> sorted_queries;
  const float *sorted_grad_outputs;
  const BVH8Node *bvh8_nodes;
  const LeafPointers *bvh8_leaf_pointers;
  const AABB *leaf_aabbs;
  SoAView<PointNormal> sorted_geometry;
  uint32_t query_count;
  uint32_t geometry_count;
  uint32_t bucket;
  uint32_t dim;
  float *node_acc;  // [node][channel][kTsStride]
  float *leaf_acc;  // [leaf][channel][kTsStride]
  float *exact_acc; // [primitive][channel]
  uint32_t *global_device_counter;
  float beta_2;
  PointNormalContext ctx;
  float q_scale;
  Vec3 q_offset;
  PerPrimEpsConfig per_prim_eps{};
};

__device__ __forceinline__ void
twostage_payload_accumulate(float *rows, const float *v, const float *g_row,
                            const bool accept, const uint32_t dim,
                            const uint32_t lane_id, const uint32_t mask) {
  if (__popc(mask) <= 2) {
    if (accept) {
#pragma unroll
      for (uint32_t c = 0; c < kTwoStagePayloadMaxDim; ++c) {
        if (c < dim) {
          const float gc = g_row[c];
#pragma unroll
          for (uint32_t k = 0; k < 19; ++k) {
            atomicAdd(rows + c * kTsStride + k, v[k] * gc);
          }
        }
      }
    }
    return;
  }
#pragma unroll
  for (uint32_t c = 0; c < kTwoStagePayloadMaxDim; ++c) {
    if (c < dim) {
      const float gc = accept ? g_row[c] : 0.F;
#pragma unroll
      for (uint32_t k = 0; k < 19; ++k) {
        const float s = warp_reduce_add_xor(v[k] * gc);
        if (lane_id == k) {
          atomicAdd(rows + c * kTsStride + k, s);
        }
      }
    }
  }
}

__global__ void __launch_bounds__(128) payload_field_twostage_gather_kernel(
    const TwoStagePayloadKernelParams params) {
  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t lane_id = threadIdx.x % 32;

  __shared__ uint32_t shared_stack[4][64];
  __shared__ BVH8Node current_node_cache[4];
  __shared__ LeafPointers shared_leaf_ptrs[4];
  uint32_t warp_tile_base;
  const float two_eps = params.ctx.reg_band();
  const float beta_2 = params.beta_2;
  const uint32_t dim = params.dim;

  while (true) {
    if (lane_id == 0) {
      warp_tile_base = atomicAdd(params.global_device_counter, 32);
    }
    warp_tile_base = __shfl_sync(0xFFFFFFFF, warp_tile_base, 0);
    if (warp_tile_base >= params.query_count) {
      break;
    }

    int my_required_stack_depth = std::numeric_limits<int>::max();
    const uint32_t my_query_idx = warp_tile_base + lane_id;
    Vec3 my_query{0.F, 0.F, 0.F};
    // adjoint row of this lane's query, kept in registers
    float my_g_row[kTwoStagePayloadMaxDim];
#pragma unroll
    for (uint32_t c = 0; c < kTwoStagePayloadMaxDim; ++c) {
      my_g_row[c] = 0.F;
    }
    if (my_query_idx >= params.query_count) {
      my_required_stack_depth = -1;
    } else {
      const float *g_src = params.sorted_grad_outputs +
                           static_cast<size_t>(my_query_idx) * params.bucket;
#pragma unroll
      for (uint32_t c = 0; c < kTwoStagePayloadMaxDim; ++c) {
        if (c < dim) {
          my_g_row[c] = g_src[c];
        }
      }
      const size_t s = params.sorted_queries.stride;
      my_query = Vec3{params.sorted_queries.base_ptr[my_query_idx],
                      params.sorted_queries.base_ptr[s + my_query_idx],
                      params.sorted_queries.base_ptr[2 * s + my_query_idx]} *
                     params.q_scale +
                 params.q_offset;
    }

    int stack_ptr = 0;
    if (lane_id == 0) {
      shared_stack[warp_id][stack_ptr] = 0;
    }
    stack_ptr++;

    while (true) {
      uint32_t stack_not_empty_mask = __ballot_sync(0xFFFFFFFF, stack_ptr > 0);
      if (stack_not_empty_mask == 0) {
        break;
      }
      uint32_t current_node_idx = 0;
      --stack_ptr;
      if (lane_id == 0) {
        current_node_idx = shared_stack[warp_id][stack_ptr];
      }
      current_node_idx = __shfl_sync(0xFFFFFFFF, current_node_idx, 0);
      load_shared_cooperative<BVH8Node>(&current_node_cache[warp_id],
                                        params.bvh8_nodes + current_node_idx,
                                        lane_id);
      __syncwarp();
      const BVH8Node &current_node = current_node_cache[warp_id];

      bool is_active = stack_ptr < my_required_stack_depth;
      if (is_active) {
        my_required_stack_depth = std::numeric_limits<int>::max();
      }

      const AABB node_aabb = current_node.getAABB();
      const float node_band =
          params.per_prim_eps.node_max_band != nullptr
              ? params.per_prim_eps.node_max_band[current_node_idx]
              : two_eps;
      const bool accept_node =
          is_active &&
          should_node_be_approximated(my_query, node_aabb, beta_2, node_band);
      const uint32_t accept_node_mask = __ballot_sync(0xFFFFFFFF, accept_node);
      if (accept_node_mask != 0) {
        float v[19];
        twostage_basis(my_query, node_aabb.center_of_mass,
                       accept_node ? 1.F : 0.F, v);
        twostage_payload_accumulate(
            params.node_acc +
                static_cast<size_t>(current_node_idx) * dim * kTsStride,
            v, my_g_row, accept_node, dim, lane_id, accept_node_mask);
      }
      if (accept_node) {
        my_required_stack_depth = stack_ptr;
      }
      bool is_still_active = my_required_stack_depth > stack_ptr;
      uint32_t interest_mask = __ballot_sync(0xFFFFFFFF, is_still_active);
      if (interest_mask == 0) {
        continue;
      }
      bool is_leaf = lane_id < 8
                         ? current_node.getChildMeta(lane_id) == ChildType::LEAF
                         : false;
      uint32_t leaf_mask = __ballot_sync(0xFFFFFFFF, is_leaf);
      if (leaf_mask > 0) {
        load_shared_cooperative(&shared_leaf_ptrs[warp_id],
                                &params.bvh8_leaf_pointers[current_node_idx],
                                lane_id);
        __syncwarp();
      }

      uint32_t added_inner_node_counter = 0;
      for (uint32_t child_idx = 0; child_idx < 8; ++child_idx) {
        ChildType child_type = current_node.getChildMeta(child_idx);
        if (child_type == ChildType::EMPTY) {
          continue;
        }
        if (child_type == ChildType::LEAF) {
          const uint32_t leaf_idx =
              shared_leaf_ptrs[warp_id].indices[child_idx];
          const AABB child_aabb = params.leaf_aabbs[leaf_idx];
          const float leaf_band =
              params.per_prim_eps.leaf_max_band != nullptr
                  ? params.per_prim_eps.leaf_max_band[leaf_idx]
                  : two_eps;
          const bool accept_leaf =
              is_still_active && should_node_be_approximated(
                                     my_query, child_aabb, beta_2, leaf_band);
          const uint32_t accept_leaf_mask =
              __ballot_sync(0xFFFFFFFF, accept_leaf);
          if (accept_leaf_mask != 0) {
            float v[19];
            twostage_basis(my_query, child_aabb.center_of_mass,
                           accept_leaf ? 1.F : 0.F, v);
            twostage_payload_accumulate(
                params.leaf_acc +
                    static_cast<size_t>(leaf_idx) * dim * kTsStride,
                v, my_g_row, accept_leaf, dim, lane_id, accept_leaf_mask);
          }
          uint32_t detailed_mask =
              __ballot_sync(0xFFFFFFFF, is_still_active && !accept_leaf);
          if (detailed_mask == 0) {
            continue;
          }
          const uint32_t my_geometry_idx = leaf_idx * 32 + lane_id;
          const bool in_bounds = my_geometry_idx < params.geometry_count;
          const PointNormal my_geometry = PointNormal::load(
              params.sorted_geometry, my_geometry_idx, params.geometry_count);
          const PointNormalContext my_ctx =
              (in_bounds && params.per_prim_eps.is_active())
                  ? my_geometry.resolve_context(my_geometry_idx, params.ctx,
                                                params.per_prim_eps)
                  : params.ctx;
          float acc[kTwoStagePayloadMaxDim];
#pragma unroll
          for (uint32_t c = 0; c < kTwoStagePayloadMaxDim; ++c) {
            acc[c] = 0.F;
          }
          while (detailed_mask > 0) {
            const int leader = __ffs(detailed_mask) - 1;
            detailed_mask &= ~(1U << leader);
            const Vec3 q{__shfl_sync(0xFFFFFFFF, my_query.x, leader),
                         __shfl_sync(0xFFFFFFFF, my_query.y, leader),
                         __shfl_sync(0xFFFFFFFF, my_query.z, leader)};
            const float w =
                in_bounds ? my_geometry.contributionToQuery(q, my_ctx) : 0.F;
#pragma unroll
            for (uint32_t c = 0; c < kTwoStagePayloadMaxDim; ++c) {
              if (c < dim) {
                acc[c] += w * __shfl_sync(0xFFFFFFFF, my_g_row[c], leader);
              }
            }
          }
          if (in_bounds) {
            float *row =
                params.exact_acc + static_cast<size_t>(my_geometry_idx) * dim;
#pragma unroll
            for (uint32_t c = 0; c < kTwoStagePayloadMaxDim; ++c) {
              if (c < dim) {
                atomicAdd(row + c, acc[c]);
              }
            }
          }
        } else {
          uint32_t child_node_idx =
              current_node.child_base + added_inner_node_counter;
          added_inner_node_counter++;
          if (lane_id == 0) {
            shared_stack[warp_id][stack_ptr] = child_node_idx;
          }
          stack_ptr++;
        }
      }
    }
  }
}

__global__ void payload_field_twostage_pushdown_kernel(
    const BVH8Node *__restrict__ bvh8_nodes,
    const AABB *__restrict__ leaf_aabbs,
    const uint32_t *__restrict__ node_parents,
    const uint32_t *__restrict__ leaf_parents,
    const SoAView<PointNormal> sorted_geometry,
    const uint32_t *__restrict__ sort_indirections,
    const float *__restrict__ node_acc, const float *__restrict__ leaf_acc,
    const float *__restrict__ exact_acc, const uint32_t geometry_count,
    const uint32_t dim, float *__restrict__ payload_gradients) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= geometry_count) {
    return;
  }
  const PointNormal pn = PointNormal::load(sorted_geometry, i, geometry_count);
  const uint32_t leaf = i / 32;
  const uint32_t o = sort_indirections[i];
  for (uint32_t c = 0; c < dim; ++c) {
    Vec3 gp = Vec3::zero();
    Vec3 gn = Vec3::zero();
    twostage_apply(leaf_acc + (static_cast<size_t>(leaf) * dim + c) * kTsStride,
                   pn.p - leaf_aabbs[leaf].center_of_mass, pn.n, gp, gn);
    uint32_t node = leaf_parents[leaf];
    for (int depth = 0; depth < 64; ++depth) {
      twostage_apply(node_acc +
                         (static_cast<size_t>(node) * dim + c) * kTsStride,
                     pn.p - bvh8_nodes[node]._aabb_com, pn.n, gp, gn);
      if (node == 0) {
        break;
      }
      node = node_parents[node];
    }
    // w_node,i = n . (A1 + A2 d + 1/2 A3 d d)
    payload_gradients[static_cast<size_t>(o) * dim + c] =
        exact_acc[static_cast<size_t>(i) * dim + c] + pn.n.x * gn.x +
        pn.n.y * gn.y + pn.n.z * gn.z;
  }
}
// Single-leaf exact fallback for geometry_count <= LEAF_SIZE (node_count == 0).
__global__ void __launch_bounds__(128)
    payload_field_twostage_single_leaf_kernel(
        const SoAView<Vec3> sorted_queries,
        const float *__restrict__ sorted_grad_outputs,
        const uint32_t query_count, const uint32_t bucket, const uint32_t dim,
        const SoAView<PointNormal> sorted_geometry,
        const uint32_t geometry_count, const float q_scale, const Vec3 q_offset,
        const PointNormalContext ctx, const PerPrimEpsConfig per_prim_eps,
        float *__restrict__ exact_acc) {
  const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const uint32_t lane_id = threadIdx.x % 32;
  const uint32_t num_warps = (gridDim.x * blockDim.x) / 32;

  const bool in_bounds = lane_id < geometry_count;
  const PointNormal my_geometry =
      PointNormal::load(sorted_geometry, lane_id, geometry_count);
  const PointNormalContext my_ctx =
      (in_bounds && per_prim_eps.is_active())
          ? my_geometry.resolve_context(lane_id, ctx, per_prim_eps)
          : ctx;
  float acc[kTwoStagePayloadMaxDim];
#pragma unroll
  for (uint32_t c = 0; c < kTwoStagePayloadMaxDim; ++c) {
    acc[c] = 0.F;
  }
  const size_t s = sorted_queries.stride;

  for (uint32_t tile = warp_id * 32; tile < query_count;
       tile += num_warps * 32) {
    const uint32_t q_idx = tile + lane_id;
    const bool q_valid = q_idx < query_count;
    Vec3 my_q{0.F, 0.F, 0.F};
    float my_g_row[kTwoStagePayloadMaxDim];
#pragma unroll
    for (uint32_t c = 0; c < kTwoStagePayloadMaxDim; ++c) {
      my_g_row[c] = 0.F;
    }
    if (q_valid) {
      my_q = Vec3{sorted_queries.base_ptr[q_idx],
                  sorted_queries.base_ptr[s + q_idx],
                  sorted_queries.base_ptr[2 * s + q_idx]} *
                 q_scale +
             q_offset;
      const float *g_src =
          sorted_grad_outputs + static_cast<size_t>(q_idx) * bucket;
#pragma unroll
      for (uint32_t c = 0; c < kTwoStagePayloadMaxDim; ++c) {
        if (c < dim) {
          my_g_row[c] = g_src[c];
        }
      }
    }
    uint32_t active = __ballot_sync(0xFFFFFFFF, q_valid);
    while (active > 0) {
      const int leader = __ffs(active) - 1;
      active &= ~(1U << leader);
      const Vec3 q{__shfl_sync(0xFFFFFFFF, my_q.x, leader),
                   __shfl_sync(0xFFFFFFFF, my_q.y, leader),
                   __shfl_sync(0xFFFFFFFF, my_q.z, leader)};
      const float w =
          in_bounds ? my_geometry.contributionToQuery(q, my_ctx) : 0.F;
#pragma unroll
      for (uint32_t c = 0; c < kTwoStagePayloadMaxDim; ++c) {
        if (c < dim) {
          acc[c] += w * __shfl_sync(0xFFFFFFFF, my_g_row[c], leader);
        }
      }
    }
  }
  if (in_bounds) {
    float *row = exact_acc + static_cast<size_t>(lane_id) * dim;
#pragma unroll
    for (uint32_t c = 0; c < kTwoStagePayloadMaxDim; ++c) {
      if (c < dim) {
        atomicAdd(row + c, acc[c]);
      }
    }
  }
}

__global__ void payload_field_twostage_single_leaf_scatter_kernel(
    const float *__restrict__ exact_acc,
    const uint32_t *__restrict__ sort_indirections,
    const uint32_t geometry_count, const uint32_t dim,
    float *__restrict__ payload_gradients) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= geometry_count) {
    return;
  }
  const uint32_t o = sort_indirections[i];
  for (uint32_t c = 0; c < dim; ++c) {
    payload_gradients[static_cast<size_t>(o) * dim + c] =
        exact_acc[static_cast<size_t>(i) * dim + c];
  }
}
} // namespace

void payload_field_adjoint_twostage_point_normal(
    const TwoStagePayloadParams &params, int device_id,
    const cudaStream_t &stream) {
  if (params.geometry_count == 0 || params.query_count == 0) {
    return;
  }
  const uint32_t dim = params.payload_dim_user;
  const size_t exact_bytes =
      static_cast<size_t>(params.geometry_count) * dim * sizeof(float);
  float *exact_acc;
  CUDA_CHECK(cudaMallocAsync(&exact_acc, exact_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(exact_acc, 0, exact_bytes, stream));

  if (params.node_count == 0 || params.geometry_count <= 32) {
    const int threads = 128;
    const uint32_t tiles = (params.query_count + 31) / 32;
    int sm_count = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                                      device_id));
    const int blocks = std::max(
        1, std::min<int>(sm_count * 4, static_cast<int>((tiles + 3) / 4)));
    payload_field_twostage_single_leaf_kernel<<<blocks, threads, 0, stream>>>(
        params.sorted_queries, params.sorted_grad_outputs, params.query_count,
        params.bucket, dim, params.sorted_geometry, params.geometry_count,
        params.norm.scale / params.query_norm.scale,
        (params.query_norm.min_p - params.norm.min_p) * params.norm.scale,
        PointNormalContext::make(params.epsilon, params.norm.scale,
                                 params.dipole_kernel),
        params.per_prim_eps, exact_acc);
    CUDA_CHECK(cudaGetLastError());
    payload_field_twostage_single_leaf_scatter_kernel<<<1, 32, 0, stream>>>(
        exact_acc, params.sort_indirections, params.geometry_count, dim,
        params.payload_gradients);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFreeAsync(exact_acc, stream));
    return;
  }

  const uint32_t leaf_count = (params.geometry_count + 31) / 32;
  const size_t node_bytes =
      static_cast<size_t>(params.node_count) * dim * kTsStride * sizeof(float);
  const size_t leaf_bytes =
      static_cast<size_t>(leaf_count) * dim * kTsStride * sizeof(float);
  float *node_acc;
  float *leaf_acc;
  uint32_t *counter;
  CUDA_CHECK(cudaMallocAsync(&node_acc, node_bytes, stream));
  CUDA_CHECK(cudaMallocAsync(&leaf_acc, leaf_bytes, stream));
  CUDA_CHECK(cudaMallocAsync(&counter, sizeof(uint32_t), stream));
  CUDA_CHECK(cudaMemsetAsync(node_acc, 0, node_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(leaf_acc, 0, leaf_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(counter, 0, sizeof(uint32_t), stream));

  TwoStagePayloadKernelParams kp{
      .sorted_queries = params.sorted_queries,
      .sorted_grad_outputs = params.sorted_grad_outputs,
      .bvh8_nodes = params.bvh8_nodes,
      .bvh8_leaf_pointers = params.bvh8_leaf_pointers,
      .leaf_aabbs = params.leaf_aabbs,
      .sorted_geometry = params.sorted_geometry,
      .query_count = params.query_count,
      .geometry_count = params.geometry_count,
      .bucket = params.bucket,
      .dim = dim,
      .node_acc = node_acc,
      .leaf_acc = leaf_acc,
      .exact_acc = exact_acc,
      .global_device_counter = counter,
      .beta_2 = params.beta * params.beta,
      .ctx = PointNormalContext::make(params.epsilon, params.norm.scale,
                                      params.dipole_kernel),
      .q_scale = params.norm.scale / params.query_norm.scale,
      .q_offset =
          (params.query_norm.min_p - params.norm.min_p) * params.norm.scale,
      .per_prim_eps = params.per_prim_eps};

  int threads = 128;
  int blocks_per_sm = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_sm, payload_field_twostage_gather_kernel, threads, 0);
  int sm_count = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                                    device_id));
  int blocks = std::max(blocks_per_sm, 1) * sm_count;
  payload_field_twostage_gather_kernel<<<blocks, threads, 0, stream>>>(kp);
  CUDA_CHECK(cudaGetLastError());

  const uint32_t t2 = 256;
  payload_field_twostage_pushdown_kernel<<<
      (params.geometry_count + t2 - 1) / t2, t2, 0, stream>>>(
      params.bvh8_nodes, params.leaf_aabbs, params.node_parents,
      params.leaf_parents, params.sorted_geometry, params.sort_indirections,
      node_acc, leaf_acc, exact_acc, params.geometry_count, dim,
      params.payload_gradients);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaFreeAsync(node_acc, stream));
  CUDA_CHECK(cudaFreeAsync(leaf_acc, stream));
  CUDA_CHECK(cudaFreeAsync(exact_acc, stream));
  CUDA_CHECK(cudaFreeAsync(counter, stream));
}
