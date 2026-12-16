#pragma once
#include "aabb.h"
#include "geometry.h"
#include "vec3.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <stdexcept>
#include <string>

class ScopedCudaDevice {
private:
  int original_device_;

public:
  ScopedCudaDevice(int new_device);
  ~ScopedCudaDevice();

  // Disallow copying
  ScopedCudaDevice(const ScopedCudaDevice &) = delete;
  ScopedCudaDevice &operator=(const ScopedCudaDevice &) = delete;
};

namespace winder_cuda {

// CUDA memory management functions
void *cuda_allocate(size_t size);
void cuda_free(void *ptr);
void cuda_free_async(void *ptr, cudaStream_t stream);
bool cuda_memcpy(void *dest, void *src, size_t bytes);

void thrust_fill_float(float *ptr, size_t count, float value);
} // namespace winder_cuda

void reduce_async(const float *array, float *sum, uint32_t array_len,
                  cudaStream_t compute_stream);

struct SceneParams {
  float scale;
  AABB bounds;
};

__host__ __device__ __forceinline__ auto splitBy3(uint32_t v) -> uint64_t {
  // see
  // https://www.forceflow.be/2013/10/07/morton-encodingdecoding-through-bit-interleaving-implementations/
  uint64_t x = v & 0x1fffff; // we only look at the first 21 bits
  x = (x | x << 32) &
      0x1f00000000ffff; // shift left 32 bits, OR with self, and
                        // 00011111000000000000000000000000000000001111111111111111
  x = (x | x << 16) &
      0x1f0000ff0000ff; // shift left 32 bits, OR with self, and
                        // 00011111000000000000000011111111000000000000000011111111
  x = (x | x << 8) &
      0x100f00f00f00f00f; // shift left 32 bits, OR with self, and
                          // 0001000000001111000000001111000000001111000000001111000000000000
  x = (x | x << 4) &
      0x10c30c30c30c30c3; // shift left 32 bits, OR with self, and
                          // 0001000011000011000011000011000011000011000011000011000100000000
  x = (x | x << 2) & 0x1249249249249249;
  return x;
}

__host__ __device__ __forceinline__ auto morton3D_63bit(uint32_t x, uint32_t y,
                                                        uint32_t z)
    -> uint64_t {
  // see
  // https://www.forceflow.be/2013/10/07/morton-encodingdecoding-through-bit-interleaving-implementations/
  uint64_t answer = 0;
  answer |= splitBy3(x) | splitBy3(y) << 1 | splitBy3(z) << 2;
  return answer;
}

template <IsPrimitiveGeometry PrimitiveGeometry> struct GeometryToMorton {
  float scale;
  Vec3 min_p;

  __device__ auto operator()(const PrimitiveGeometry &g) const -> uint64_t {
    const Vec3 geometry_center = g.centroid();

    // Scale to range [0, 1]
    float tx = (geometry_center.x - min_p.x) * scale;
    float ty = (geometry_center.y - min_p.y) * scale;
    float tz = (geometry_center.z - min_p.z) * scale;

    // Fixed 21-bit integer quantization range [0, 2097151]
    auto x =
        static_cast<uint32_t>(fminf(fmaxf(tx * 2097151.F, 0.F), 2097151.F));
    auto y =
        static_cast<uint32_t>(fminf(fmaxf(ty * 2097151.F, 0.F), 2097151.F));
    auto z =
        static_cast<uint32_t>(fminf(fmaxf(tz * 2097151.F, 0.F), 2097151.F));

    // Expand bits (interleave x, y, z)
    uint64_t result = morton3D_63bit(x, y, z);
    return result;
  }
};

template <IsPrimitiveGeometry PrimitiveGeometry>
auto initializeMortonCodes(const PrimitiveGeometry *geometry,
                           uint64_t *geometry_morton_codes, size_t count,
                           cudaStream_t stream,
                           SceneBounds *out_scene_bounds = nullptr) -> void;

template <IsPrimitiveGeometry PrimitiveGeometry>
auto computeSceneBounds(const PrimitiveGeometry *geometry, size_t count,
                        cudaStream_t stream = nullptr) -> SceneBounds;

// Calibrated Barill et al. (2018) Barnes-Hut opening thresholds
// (dist > max(beta * R, R + reg_band)) across forward, query-gradient,
// reversed-adjoint, and two-stage-adjoint traversals.
template <typename T> struct GeometryTraits {
  static constexpr float default_beta = 2.3F;
  static constexpr float default_query_beta = 3.3F;
  static constexpr float default_gradient_beta = 4.5F;
  // Calibrated on RTX 4090 across Stanford meshes (1k..28M) to match
  // reversed default_gradient_beta (~1e-4 for dN/dP, ~2-3e-4 for dV).
  static constexpr float default_twostage_gradient_beta = 5.0F;
  static constexpr float default_twostage_payload_beta = 6.5F;
};

template <> struct GeometryTraits<Triangle> {
  static constexpr float default_beta = 2.0F;
  static constexpr float default_query_beta = 2.5F;
  static constexpr float default_gradient_beta = 3.3F;
};

enum class AdjointMethod : uint8_t {
  Auto = 0,
  Reversed = 1,
  TwoStage = 2,
};

inline auto parse_adjoint_method(const std::string &method) -> AdjointMethod {
  if (method == "auto") {
    return AdjointMethod::Auto;
  }
  if (method == "reversed") {
    return AdjointMethod::Reversed;
  }
  if (method == "twostage") {
    return AdjointMethod::TwoStage;
  }
  throw std::invalid_argument(
      "Unknown adjoint method '" + method +
      "'. Expected one of: 'auto', 'reversed', 'twostage'.");
}

// Empirically calibrated crossover between reversed traversal O(N log M) and
// two-stage traversal O(M log N) for point-normal adjoints (RTX 4090, matched
// default accuracy).
inline auto should_use_twostage_winding(size_t geometry_count,
                                        size_t query_count,
                                        bool has_geometry_tree) -> bool {
  if (geometry_count <= 32 || query_count == 0) {
    return false;
  }
  if (has_geometry_tree) {
    // Reusing an existing WindingField avoids the geometry-BVH build:
    // two-stage wins once N >= 200k and N / M >= 0.75.
    return geometry_count >= 200'000 && geometry_count * 4 >= query_count * 3;
  }
  // Without a pre-built geometry tree, two-stage also pays the BVH build.
  return geometry_count >= 300'000 && geometry_count >= query_count;
}

inline auto should_use_twostage_payload(size_t geometry_count,
                                        size_t query_count,
                                        uint32_t payload_dim_user,
                                        bool has_geometry_tree) -> bool {
  if (geometry_count <= 32 || query_count == 0 || payload_dim_user > 8) {
    return false;
  }
  // Payload two-stage accumulates D channels of order-2 rows, so the crossover
  // scales roughly with D.
  const size_t dim_factor = std::max<size_t>(payload_dim_user, 2U);
  const size_t min_n = has_geometry_tree ? 1'000'000 : 1'500'000;
  return geometry_count >= min_n && geometry_count >= query_count * dim_factor;
}
