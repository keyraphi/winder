#include "aabb.h"
#include "binary2bvh8.cuh"
#include "binary_node.h"
#include "bvh8.h"
#include "common.cuh"
#include "cub/warp/warp_reduce.cuh"
#include "geometry.h"
#include "soa.h"
#include "vec3.h"
#include <cmath>
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
#include <cstdint>
#include <cstdio>
#include <cub/block/block_scan.cuh>
#include <cub/util_type.cuh>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <device_atomic_functions.h>
#include <driver_types.h>
#include <stdexcept>
#include <vector_functions.h>
#include <vector_types.h>

namespace cg = cooperative_groups;


__global__ void convert_binary_tree_to_bvh8_kernel(
    __grid_constant__ const ConvertBinary2BVH8Params params) {

  cg::grid_group grid = cg::this_grid();
  cg::thread_block block = cg::this_thread_block();

  // These stay in registers, consistent across the whole grid
  uint32_t current_level_width = 1;
  uint32_t current_level_offset = 0;
  uint32_t level_iteration = 0;

  // Initialization only first thread in grid
  if (grid.thread_rank() == 0) {
    params.work_queue_A[0] = 0;
    params.bvh8_internal_parents[0] = 0xFFFFFFFF;
    *(params.global_counter) = 0;
  }
  grid.sync();

  while (true) {
    // pick the correct queue based on the level
    uint32_t *work_queue_in =
        level_iteration % 2 == 0 ? params.work_queue_A : params.work_queue_B;
    uint32_t *work_queue_out =
        level_iteration % 2 == 0 ? params.work_queue_B : params.work_queue_A;
    grid.sync();

    // level_width could be > number of threads in grid
    uint32_t level_width_blocks =
        (current_level_width + blockDim.x - 1) / blockDim.x;
    for (uint32_t idx = grid.thread_rank();
         idx < level_width_blocks * blockDim.x; idx += grid.size()) {

      uint32_t internal_node_count = 0;
      uint32_t my_binary_idx = 0;
      uint32_t child_count = 1;
      uint32_t children[8];
      if (idx < current_level_width) {
        my_binary_idx = work_queue_in[idx];
        children[0] = my_binary_idx;
        for (int iter = 0; iter < 7; ++iter) {
          float max_diag = -1.F;
          int split_idx = -1;

          // Find the best candidate to split
          for (int i = 0; i < child_count; ++i) {
            uint32_t binary_idx = children[i];
            if (!BinaryNode::is_leaf(binary_idx, params.leaf_count)) {
              // find the inner node with the largest aabb
              float d = params.binary_aabbs[binary_idx].radius_sq();
              if (d > max_diag) {
                max_diag = d;
                split_idx = i;
              }
            }
          }

          if (split_idx == -1) {
            break; // No more internal nodes to split
          }

          // Split the winner
          uint32_t node_to_split = children[split_idx];
          children[split_idx] = params.binary_nodes[node_to_split].left_child;
          children[child_count] =
              params.binary_nodes[node_to_split].right_child;
          child_count++;
        }
        // count how many internal nodes (non leafs) were found
        for (uint32_t i = 0; i < child_count; ++i) {
          if (!BinaryNode::is_leaf(children[i], params.leaf_count)) {
            internal_node_count++;
          }
        }
      }

      // At this point it is guaranteed that a full block is running
      // We need to know where in the bvh8_nodes array to store the children
      // (child_base) prefix sum over internal node count to find out the offset
      // for this thread, at least locally in this block.
      typedef cub::BlockScan<uint32_t, 256>
          BlockScan; // Assuming 256 threads per block
      __shared__ typename BlockScan::TempStorage temp_storage;

      uint32_t thread_offset;
      uint32_t total_internal_in_block;
      BlockScan(temp_storage)
          .ExclusiveSum(internal_node_count, thread_offset,
                        total_internal_in_block);

      // Get device wide offset of this block by claiming the current value from
      // the global counter. Only done once per block
      __shared__ uint32_t global_base;
      if (threadIdx.x == 0) {
        // next block that claims the counter will leaf space for all internal
        // nodes in this block. This counter can be used to find out how long
        // work_queue_out is in the end.
        global_base = atomicAdd(params.global_counter, total_internal_in_block);
      }
      block.sync();

      // we don't need the full block in this for loop anymore
      if (idx >= current_level_width) {
        break;
      }

      // index for this bvh8 node
      uint32_t bvh8_idx = current_level_offset + idx;

      // This thread will write its childs at its offset within the block
      // go to start of level -> skip inner nodes of this level ->  skip childs
      // of earlier blocks -> skip childs earlier threas in this block
      uint32_t my_child_base = current_level_offset + current_level_width +
                               global_base + thread_offset;

      BVH8Node out_node;
      AABB parent_aabb = params.binary_aabbs[my_binary_idx];
      out_node.setAABB(parent_aabb);
      out_node.child_base = my_child_base;

      int internal_found = 0;
      uint32_t my_leaf_indices[8];

#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (i < child_count) {
          uint32_t binary_child_idx = children[i];
          bool is_child_leaf =
              BinaryNode::is_leaf(binary_child_idx, params.leaf_count);

          if (is_child_leaf) {
            out_node.setChildMeta(i, ChildType::LEAF);
            uint32_t leaf_raw_idx = binary_child_idx - (params.leaf_count - 1);

            my_leaf_indices[i] = leaf_raw_idx;

            // Let the leaf know which BVH8Node is its parent
            params.bvh8_leaf_parents[leaf_raw_idx] = bvh8_idx;
          } else {
            out_node.setChildMeta(i, ChildType::INTERNAL);
            // Calculate the specific global index for this child in the next
            // level
            uint32_t next_bvh8_idx = my_child_base + internal_found;

            // The work_queue_out points to the inner BinaryNode that must be
            // turned into BVH8Node in the next iteration
            work_queue_out[global_base + thread_offset + internal_found] =
                binary_child_idx;

            params.bvh8_internal_parents[next_bvh8_idx] = bvh8_idx;

            my_leaf_indices[i] = 0xFFFFFFFF;
            internal_found++;
          }
        } else {
          out_node.setChildMeta(i, ChildType::EMPTY);
          my_leaf_indices[i] = 0xFFFFFFFF;
        }
      }

      // let the inner nodes know how many childs they have
      params.nodes_child_count[bvh8_idx] = child_count;

      // Coalesced Writes
      params.bvh8_nodes[bvh8_idx] = out_node;

      // Parallel Leaf Pointers (32-byte vectorized write)
      auto *leaf_ptr_v4 = reinterpret_cast<uint4 *>(params.bvh8_leaf_pointers);
      leaf_ptr_v4[bvh8_idx * 2] =
          make_uint4(my_leaf_indices[0], my_leaf_indices[1], my_leaf_indices[2],
                     my_leaf_indices[3]);
      leaf_ptr_v4[bvh8_idx * 2 + 1] =
          make_uint4(my_leaf_indices[4], my_leaf_indices[5], my_leaf_indices[6],
                     my_leaf_indices[7]);
    }
    // level synchronization
    grid.sync();

    uint32_t next_level_width = __ldcg(params.global_counter);
    current_level_offset += current_level_width;
    current_level_width = next_level_width;
    level_iteration++;
    grid.sync(); // ensure global_counter has been read by everyone
    if (grid.thread_rank() == 0) {
      *(params.global_counter) = 0;
    }
    grid.sync();

    if (current_level_width == 0) {
      if (grid.thread_rank() == 0) {
        *params.bvh8_node_count = current_level_offset;
      }
      break;
    }
  }
}

void convert_binary_tree_to_bvh8(ConvertBinary2BVH8Params params,
                                 const int device_id,
                                 const cudaStream_t &stream) {
  if (params.leaf_count <= 1) {
    if (params.leaf_count == 1) {
      // The only leaf has no parent.
      cudaMemsetAsync(params.bvh8_leaf_parents, 0xFF, sizeof(uint32_t), stream);
      cudaMemsetAsync(params.bvh8_node_count, 0, sizeof(uint32_t), stream);
    }
    return;
  }
  int threads = 256;
  int blocks_per_sm = 0;

  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_sm, convert_binary_tree_to_bvh8_kernel, threads, 0);

  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, device_id);
  int blocks = blocks_per_sm * deviceProp.multiProcessorCount;

  // Check if the device actually supports cooperative launch
  if (!deviceProp.cooperativeLaunch) {
    throw std::runtime_error("Device does not support Cooperative Launch");
  }
  void *args[] = {&params};
  cudaLaunchCooperativeKernel((void *)convert_binary_tree_to_bvh8_kernel,
                              blocks, threads, args, 0, stream);
  CUDA_CHECK(cudaGetLastError());
}

template <HasMaxDistance Geometry>
__global__ void __launch_bounds__(128) compute_exact_max_distances_kernel(
    BVH8Node *nodes, SoAView<Geometry> geometry_view,
    const uint32_t *__restrict__ leaf_parents,
    const uint32_t *__restrict__ internal_parent_map,
    float *__restrict__ tmp_max_distances, const uint32_t geometry_count,
    const uint32_t bvh8_node_count) {

  // Allocate a hand full of integers for the top levels of the bvh8
  __shared__ int shared_max_dists[128];

  using WarpReduce = cub::WarpReduce<float>;
  __shared__ typename WarpReduce::TempStorage temp_storage[4];

  // Initialize shared memory slots cooperatively
  if (threadIdx.x < 128) {
    shared_max_dists[threadIdx.x] = 0;
  }
  __syncthreads();

  uint32_t geo_idx = threadIdx.x + blockIdx.x * blockDim.x;
  int lane_id = threadIdx.x % 32;
  int warp_id = threadIdx.x / 32;

  uint32_t current_node_idx = 0xFFFFFFFF;
  Geometry my_geometry = Geometry::load(geometry_view, geo_idx, geometry_count);

  if (geo_idx < geometry_count) {
    uint32_t leaf_idx = geo_idx / 32;
    current_node_idx = leaf_parents[leaf_idx];
  }

  // Asynchronous climbing loop (No barriers inside!)
  while (__any_sync(0xFFFFFFFF, current_node_idx != 0xFFFFFFFF)) {

    float exact_dist = 0.F;
    if (current_node_idx != 0xFFFFFFFF) {
      AABB aabb = nodes[current_node_idx].getAABB();
      Vec3 com = aabb.center_of_mass;
      exact_dist = my_geometry.max_distance_to(com);
    }

    // High-speed intra-warp reduction from cub
    // (cub::WarpReduce::Max was removed in CUDA 13 / CCCL 3; Reduce exists in
    // both old and new versions)
    float max_dist = WarpReduce(temp_storage[warp_id])
                         .Reduce(exact_dist, [](float a, float b) {
                           return fmaxf(a, b);
                         });

    // Lane 0 routes the warp's maximum to the correct memory space
    if (lane_id == 0 && current_node_idx != 0xFFFFFFFF) {
      int dist_as_int = __float_as_int(max_dist);

      if (current_node_idx < 128) {
        // High contention: intercept and accumulate in fast shared memory
        atomicMax(&shared_max_dists[current_node_idx], dist_as_int);
      } else {
        // Low contention: fire straight to global memory
        int *target_ptr = (int *)&tmp_max_distances[current_node_idx];
        atomicMax(target_ptr, dist_as_int);
      }
    }

    if (current_node_idx != 0xFFFFFFFF) {
      current_node_idx = __ldcg(internal_parent_map + current_node_idx);
    }
  }
  __syncthreads();

  // Flush the aggregated block results to global memory once per block
  if (threadIdx.x < 128 && threadIdx.x < bvh8_node_count) {
    int block_max_int = shared_max_dists[threadIdx.x];
    if (block_max_int > 0) {
      // Only write if this block actually touched the node
      int *global_target_ptr = (int *)&tmp_max_distances[threadIdx.x];
      atomicMax(global_target_ptr, block_max_int);
    }
  }
}

__global__ void
quantize_bvh8_distances_kernel(BVH8Node *nodes,
                               const float *__restrict__ tmp_max_distances,
                               const uint32_t bvh8_node_count) {

  uint32_t node_idx = threadIdx.x + blockIdx.x * blockDim.x;

  if (node_idx < bvh8_node_count) {
    nodes[node_idx]._aabb_max_dist = tmp_max_distances[node_idx];
  }
}

template <HasMaxDistance Geometry>
void compute_max_distances(BVH8Node *__restrict__ nodes, const float *geometry,
                           const uint32_t *__restrict__ leaf_parents,
                           const uint32_t *__restrict__ internal_parent_map,
                           float *__restrict__ tmp_max_distances,
                           const uint32_t geometry_count,
                           const uint32_t bvh8_node_count,
                           const cudaStream_t &stream) {
  if (bvh8_node_count == 0) {
    // No nodes to process
    return;
  }
  {
    const uint32_t threads = 128;
    const uint32_t blocks = (geometry_count + threads - 1) / threads;

    compute_exact_max_distances_kernel<<<blocks, threads, 0, stream>>>(
        nodes, SoAView<Geometry>{geometry, geometry_count}, leaf_parents,
        internal_parent_map, tmp_max_distances, geometry_count,
        bvh8_node_count);
    CUDA_CHECK(cudaGetLastError());
  }

  {
    const uint32_t threads = 256;
    const uint32_t blocks = (bvh8_node_count + threads - 1) / threads;
    quantize_bvh8_distances_kernel<<<blocks, threads, 0, stream>>>(
        nodes, tmp_max_distances, bvh8_node_count);
    CUDA_CHECK(cudaGetLastError());
  }
}

template void compute_max_distances<PointNormal>(
    BVH8Node *__restrict__ nodes, const float *geometry,
    const uint32_t *__restrict__ leaf_parents,
    const uint32_t *__restrict__ internal_parent_map,
    float *__restrict__ tmp_max_distances, const uint32_t geometry_count,
    const uint32_t bvh8_node_count, const cudaStream_t &stream);

template void compute_max_distances<Triangle>(
    BVH8Node *__restrict__ nodes, const float *geometry,
    const uint32_t *__restrict__ leaf_parents,
    const uint32_t *__restrict__ internal_parent_map,
    float *__restrict__ tmp_max_distances, const uint32_t geometry_count,
    const uint32_t bvh8_node_count, const cudaStream_t &stream);

template void compute_max_distances<Vec3>(
    BVH8Node *__restrict__ nodes, const float *geometry,
    const uint32_t *__restrict__ leaf_parents,
    const uint32_t *__restrict__ internal_parent_map,
    float *__restrict__ tmp_max_distances, const uint32_t geometry_count,
    const uint32_t bvh8_node_count, const cudaStream_t &stream);
