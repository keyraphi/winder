#pragma once

#include "mat3x3.h"
#include "tensor3.h"
#include "vec3.h"
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <vector_types.h>

namespace winder_fp16_detail {

__host__ __device__ __forceinline__ auto float_to_u32(float f) -> uint32_t {
#if defined(__CUDA_ARCH__) && defined(__NVCC__)
  return __float_as_uint(f);
#else
  return std::bit_cast<uint32_t>(f);
#endif
}

__host__ __device__ __forceinline__ auto u32_to_float(uint32_t u) -> float {
#if defined(__CUDA_ARCH__) && defined(__NVCC__)
  return __uint_as_float(u);
#else
  return std::bit_cast<float>(u);
#endif
}

__host__ __device__ __forceinline__ auto exp2_from_i8(int8_t e) -> float {
  int clamped = static_cast<int>(e);
  if (clamped < -120) {
    clamped = -120;
  } else if (clamped > 120) {
    clamped = 120;
  }
  const uint32_t biased = static_cast<uint32_t>(clamped + 127) << 23;
  return u32_to_float(biased);
}

__host__ __device__ __forceinline__ auto quantize_exp_i8(float max_abs)
    -> int8_t {
  if (!(max_abs > 0.F)) {
    return 0;
  }
  const uint32_t bits = float_to_u32(max_abs);
  const int biased = static_cast<int>((bits >> 23) & 0xFFU);
  if (biased == 255) {
    return 0; // Inf or NaN
  }
  int raw_exp = (biased == 0) ? -120 : (biased - 127);
  if (raw_exp < -120) {
    raw_exp = -120;
  } else if (raw_exp > 120) {
    raw_exp = 120;
  }
  return static_cast<int8_t>(raw_exp);
}

__host__ __device__ __forceinline__ auto quantize_vec3_f16(const Vec3 &v,
                                                           int8_t &out_exp)
    -> Vec3_f16 {
  const float m = fmaxf(fabsf(v.x), fmaxf(fabsf(v.y), fabsf(v.z)));
  out_exp = quantize_exp_i8(m);
  const float inv = exp2_from_i8(static_cast<int8_t>(-static_cast<int>(out_exp)));
  return Vec3_f16::from_float(Vec3{v.x * inv, v.y * inv, v.z * inv});
}

__host__ __device__ __forceinline__ auto quantize_mat3x3_f16(const Mat3x3 &m,
                                                             int8_t &out_exp)
    -> Mat3x3_f16 {
  float max_abs = 0.F;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
  for (int i = 0; i < 9; ++i) {
    max_abs = fmaxf(max_abs, fabsf(m.data[i]));
  }
  out_exp = quantize_exp_i8(max_abs);
  const float inv = exp2_from_i8(static_cast<int8_t>(-static_cast<int>(out_exp)));
  Mat3x3 scaled;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
  for (int i = 0; i < 9; ++i) {
    scaled.data[i] = m.data[i] * inv;
  }
  return Mat3x3_f16::from_float(scaled);
}

} // namespace winder_fp16_detail

// For leaf nodes
// 64 byte (exp_zero + exp_first fit into the 4 tail padding bytes)
struct alignas(64) TaylorCoefficientsF16 {
  Vec3_f16 zero_order;
  Mat3x3_f16 first_order;
  Tensor3_bf16_compressed second_order;
  int8_t exp_zero;
  int8_t exp_first;
  uint16_t _pad;
};
static_assert(sizeof(TaylorCoefficientsF16) == 64,
              "TaylorCoefficientsF16 must stay 64 bytes");

// For m2m
// 120 byte aligned to 128 bytes
struct alignas(128) TaylorCoefficients {
  Vec3 zero_order;
  Mat3x3 first_order;
  Tensor3_compressed second_order;

  __host__ __device__ static auto from_f16(const TaylorCoefficientsF16 &t)
      -> TaylorCoefficients {
    TaylorCoefficients result;
    const float sz = winder_fp16_detail::exp2_from_i8(t.exp_zero);
    const float sf = winder_fp16_detail::exp2_from_i8(t.exp_first);
    result.zero_order = Vec3::from_f16(t.zero_order) * sz;
    result.first_order = Mat3x3::from_f16(t.first_order) * sf;
    result.second_order = Tensor3_compressed::from_bf16(t.second_order);
    return result;
  }
};

template <uint32_t D> struct alignas(64) PayloadTaylorCoefficientsF16 {
  // We need to store 30 value per dimension + 2 per-channel fp16 exponents
  // zero order: 3, first_order: 9, second order: 18
  static constexpr uint32_t kSlots = 30;
  uint16_t data[kSlots][D];
  int8_t exp_zero[D];
  int8_t exp_first[D];

  __host__ __device__ __forceinline__ auto getZeroScale(uint32_t d) const
      -> float {
    return winder_fp16_detail::exp2_from_i8(exp_zero[d]);
  }

  __host__ __device__ __forceinline__ auto getFirstScale(uint32_t d) const
      -> float {
    return winder_fp16_detail::exp2_from_i8(exp_first[d]);
  }

  __device__ __forceinline__ auto getZeroOrder(uint32_t d) const -> Vec3_f16 {
    return Vec3_f16{
        .x = __ushort_as_half(data[0][d]),
        .y = __ushort_as_half(data[1][d]),
        .z = __ushort_as_half(data[2][d]),
    };
  }

  __device__ __forceinline__ auto getFirstOrder(uint32_t d) const -> Mat3x3_f16 {
    Mat3x3_f16 result;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      result.data[i] = __ushort_as_half(data[3 + i][d]);
    }
    return result;
  }

  __device__ __forceinline__ auto
  getSecondOrder(uint32_t d) const -> Tensor3_bf16_compressed {
    Tensor3_bf16_compressed result;
#pragma unroll
    for (int i = 0; i < 18; ++i) {
      result.data[i] = __ushort_as_bfloat16(data[12 + i][d]);
    }
    return result;
  }

  __device__ __forceinline__ void set_zero_order(uint32_t d,
                                                 const Vec3_f16 &c) {
    data[0][d] = __half_as_ushort(c.x);
    data[1][d] = __half_as_ushort(c.y);
    data[2][d] = __half_as_ushort(c.z);
  }
  __device__ __forceinline__ void set_first_order(uint32_t d,
                                                  const Mat3x3_f16 &m) {
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      data[3 + i][d] = __half_as_ushort(m.data[i]);
    }
  }
  __device__ __forceinline__ void
  set_zero_order_f32(uint32_t d, const Vec3 &zero) {
    int8_t ez = 0;
    const Vec3_f16 z16 = winder_fp16_detail::quantize_vec3_f16(zero, ez);
    set_zero_order(d, z16);
    exp_zero[d] = ez;
  }

  __device__ __forceinline__ void
  set_first_order_f32(uint32_t d, const Mat3x3 &first) {
    int8_t ef = 0;
    const Mat3x3_f16 f16 = winder_fp16_detail::quantize_mat3x3_f16(first, ef);
    set_first_order(d, f16);
    exp_first[d] = ef;
  }

  __device__ __forceinline__ void
  set_second_order(uint32_t d, const Tensor3_bf16_compressed &t) {
#pragma unroll
    for (int i = 0; i < 18; ++i) {
      data[12 + i][d] = __bfloat16_as_ushort(t.data[i]);
    }
  }
};

// M2M
template <uint32_t D> struct alignas(128) PayloadTaylorCoefficients {
  static constexpr uint32_t kSlots = 30;
  float data[kSlots][D];

  __device__ __forceinline__ auto getZeroOrder(uint32_t d) const -> Vec3 {
    return Vec3{data[0][d], data[1][d], data[2][d]};
  }
  __device__ __forceinline__ auto getFirstOrder(uint32_t d) const -> Mat3x3 {
    Mat3x3 m;
#pragma unroll
    for (int i = 0; i < 9; ++i)
      m.data[i] = data[3 + i][d];
    return m;
  }
  __device__ __forceinline__ auto getSecondOrder(uint32_t d) const
      -> Tensor3_compressed {
    Tensor3_compressed t;
#pragma unroll
    for (int i = 0; i < 18; ++i)
      t.data[i] = data[12 + i][d];
    return t;
  }
  __device__ __forceinline__ void set_zero_order(uint32_t d, const Vec3 &c) {
    data[0][d] = c.x;
    data[1][d] = c.y;
    data[2][d] = c.z;
  }
  __device__ __forceinline__ void set_first_order(uint32_t d, const Mat3x3 &m) {
#pragma unroll
    for (int i = 0; i < 9; ++i)
      data[3 + i][d] = m.data[i];
  }
  __device__ __forceinline__ void
  set_second_order(uint32_t d, const Tensor3_compressed &t) {
#pragma unroll
    for (int i = 0; i < 18; ++i)
      data[12 + i][d] = t.data[i];
  }
};

// ###### GEOMETRY GRADIENTS ########################
// 40 byte
struct BackwardTaylorCoefficients {
  float zero_order;
  Vec3 first_order;
  SymMat3x3 second_order;
};

template <uint32_t D> struct alignas(64) BackwardPayloadTaylorCoefficients {
  float zero_order[D];
  Vec3 first_order[D];
  SymMat3x3 second_order[D];
};

