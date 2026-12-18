#pragma once
#include "aabb.h"
#include "mat3x3.h"
#include "soa.h"
#include "tensor3.h"
#include "vec3.h"
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <format>
#include <numbers>
#include <string>
#include <type_traits>
#include <vector_types.h>

template <typename Geometry> struct GeometryGradient;

__host__ __device__ __forceinline__ auto winder_rsqrtf(const float x) -> float {
#ifdef __CUDA_ARCH__
  return rsqrtf(x);
#else
  return 1.F / sqrtf(x);
#endif
}

// =============================================================================
// Regularization strategies
//
//   RegSharp       r_a = |a|                     exact, no regularization
//   RegPlummer     r_a = sqrt(|a|^2 + eps^2)     Plummer softening
//   RegCompactConv exact 3D radial convolution of the solid angle with the
//                  C^1 nonnegative compact mollifier
//                    K_1(u) = (105 / (32*pi)) * (1 - u^2)_+^2
//                  (exact [0, 1] maximum principle on closed meshes, C^2
//                  across r = eps, exact support radius eps, closed-form
//                  forward / grad_v / grad_q / grad_eps / Hessian_q).
//
// `eps = 0` at runtime falls back to the sharp kernel. RegSharp ignores `eps`
// and takes the sharp branch at compile time.
//
// The library-wide default is `DefaultReg`. Override with
//   -DWINDER_DEFAULT_REG=RegCompactConv
// or by editing the typedef below.
// =============================================================================

struct RegSharp {};
struct RegPlummer {};
struct RegCompactConv {};

#ifndef WINDER_DEFAULT_REG
using DefaultReg = RegCompactConv;
#else
using DefaultReg = WINDER_DEFAULT_REG;
#endif

constexpr float TWO_OVER_SQRT_PI = 1.1283791671F;
constexpr float FOUR_OVER_3SQRT_PI = 0.75225277806F; // (4 / (3 * sqrt(pi)))
constexpr float INV_FOUR_PI = 0.07957747154F;
constexpr float INV_TWO_PI = 0.15915494309F;

// =============================================================================
// Contexts (all values precomputed on host, passed by value to kernels)
// =============================================================================

template <typename Reg> struct TriangleContext;
struct PointNormalContext;

// =============================================================================
// Regularized edge -- internal helper shared by forward and backward
// =============================================================================
struct RegularizedEdge {
  float inv_r;     // 1 / r              (always)
  float r;         // r                  (only when NeedFull)
  float hat_scale; // dr/dv = a * hat_scale  (only when NeedFull)
  float dr_deps;   // dr/deps (only when NeedFull)
  // Hess_a r = hat_scale * I + hess_scale * a a^T   (only when NeedFull)
  float hess_scale;
};

constexpr float INV_SQRT2 = 0.7071067811865476F;
constexpr float SQRT2 = std::numbers::sqrt2_v<float>;

// PointNormal regularization
__host__ __device__ __forceinline__ auto S_regularization(const float t)
    -> float {
  if (t < 0.1F) {
    const float t2 = t * t;
    return FOUR_OVER_3SQRT_PI * (t2 * t) *
           (1.F + t2 * (-0.6F + (3.F / 14.F) * t2));
  }
#ifdef __CUDA_ARCH__
  return erff(t) - (TWO_OVER_SQRT_PI * t * __expf(-t * t));
#else
  return erff(t) - (TWO_OVER_SQRT_PI * t * expf(-t * t));
#endif
}

// =============================================================================
// Triangle contexts -- precompute everything once per launch
// =============================================================================
// =============================================================================
// Dipole regularization kernel selector for PointNormal (Option 6B)
//
// - Gaussian (default): K_eps(r) = pi^(-3/2) eps^(-3) exp(-r^2/eps^2), C^inf,
//   BVH exclusion band R + 4 * eps.
// - Compact (opt-in):   K_eps(r) = (105 / (32 pi eps^3)) (1 - r^2/eps^2)_+^2,
//   C^2 with exact compact support r <= eps, BVH exclusion band R + eps (4x
//   tighter at equal eps, ~1.9x tighter at matched RMS width), zero erff/expf.
// =============================================================================
enum class DipoleKernel : uint8_t {
  Gaussian = 0,
  Compact = 1,
};

template <> struct TriangleContext<RegPlummer> {
  float eps_length;
  float eps_length2;
  float inv_eps_length2;
  float eps_angle;
  float inv_eps_angle;
  float inv_eps_angle2;
  float d_eps_angle;
  float norm_scale;

  __host__ __device__ __forceinline__ static auto
  reg_band_from_eps_length(float eps_len,
                           DipoleKernel /*kernel*/ = DipoleKernel::Gaussian)
      -> float {
    return 4.F * eps_len;
  }

  __host__ __device__ __forceinline__ auto reg_band() const -> float {
    return reg_band_from_eps_length(eps_length);
  }

  __host__ __device__ __forceinline__ static auto make(float eps_world,
                                                       float norm_scale = 1.F)
      -> TriangleContext {
    constexpr float kMaxAngularEps = 0.004F;
    TriangleContext ctx{};
    ctx.eps_angle = fminf(fmaxf(eps_world, 0.F), kMaxAngularEps);
    ctx.inv_eps_angle = ctx.eps_angle > 0.F ? 1.F / ctx.eps_angle : 0.F;
    ctx.inv_eps_angle2 =
        ctx.eps_angle > 0.F ? 1.F / (ctx.eps_angle * ctx.eps_angle) : 0.F;
    ctx.d_eps_angle = (eps_world > 0.F && eps_world < kMaxAngularEps) ? 1.F : 0.F;
    ctx.eps_length = fmaxf(eps_world, 0.F) * norm_scale;
    ctx.eps_length2 = ctx.eps_length * ctx.eps_length;
    ctx.inv_eps_length2 = ctx.eps_length > 0.F ? 1.F / ctx.eps_length2 : 0.F;
    ctx.norm_scale = norm_scale;
    return ctx;
  }
};

template <> struct TriangleContext<RegCompactConv> {
  float eps_length;
  float eps_length2;
  float inv_eps_length;
  float inv_eps_length2;
  float norm_scale;

  __host__ __device__ __forceinline__ static auto
  reg_band_from_eps_length(float eps_len,
                           DipoleKernel /*kernel*/ = DipoleKernel::Gaussian)
      -> float {
    // Exact compact support on ball r <= eps (4x tighter than Gaussian).
    return eps_len;
  }

  __host__ __device__ __forceinline__ auto reg_band() const -> float {
    return reg_band_from_eps_length(eps_length);
  }

  __host__ __device__ __forceinline__ static auto
  make(float eps_world, float norm_scale = 1.F,
       DipoleKernel /*kernel*/ = DipoleKernel::Gaussian) -> TriangleContext {
    TriangleContext ctx{};
    ctx.eps_length = fmaxf(eps_world, 0.F) * norm_scale;
    ctx.eps_length2 = ctx.eps_length * ctx.eps_length;
    if (ctx.eps_length > 0.F) {
      ctx.inv_eps_length = 1.F / ctx.eps_length;
      ctx.inv_eps_length2 = ctx.inv_eps_length * ctx.inv_eps_length;
    } else {
      ctx.inv_eps_length = 0.F;
      ctx.inv_eps_length2 = 0.F;
    }
    ctx.norm_scale = norm_scale;
    return ctx;
  }
};

// =============================================================================
// PointNormal context -- precompute all derived scalars
// =============================================================================
struct PointNormalContext {
  float eps_length;
  float inv_eps_length;
  float inv_eps_world;
  float reg_term_const;
  float near_field_g_denum;
  float norm_scale;
  DipoleKernel kernel;

  __host__ __device__ __forceinline__ static auto
  reg_band_from_eps_length(float eps_len,
                           DipoleKernel kernel = DipoleKernel::Gaussian)
      -> float {
    return (kernel == DipoleKernel::Compact) ? eps_len : (4.F * eps_len);
  }

  __host__ __device__ __forceinline__ auto reg_band() const -> float {
    return reg_band_from_eps_length(eps_length, kernel);
  }

  __host__ __device__ __forceinline__ static auto
  make(float eps_world, float norm_scale = 1.F,
       DipoleKernel kernel = DipoleKernel::Gaussian) -> PointNormalContext {
    constexpr float INV_PI_1_5 = 0.179587122F; // 1/(pi*sqrt(pi))
    const float eps_length = eps_world * norm_scale;
    if (eps_length <= 0.F) {
      return PointNormalContext{
          .eps_length = 0.F,
          .inv_eps_length = 0.F,
          .inv_eps_world = 0.F,
          .reg_term_const = 0.F,
          .near_field_g_denum = 0.F,
          .norm_scale = norm_scale,
          .kernel = kernel,
      };
    }
    const float inv_eps = 1.F / eps_length;
    const float inv_eps3 = inv_eps * inv_eps * inv_eps;
    return PointNormalContext{
        .eps_length = eps_length,
        .inv_eps_length = inv_eps,
        .inv_eps_world = 1.F / eps_world,
        .reg_term_const = inv_eps3 * INV_PI_1_5,
        .near_field_g_denum = (INV_PI_1_5 / 3.F) * inv_eps3,
        .norm_scale = norm_scale,
        .kernel = kernel,
    };
  }
};

template <> struct TriangleContext<RegSharp> {
  __host__ __device__ __forceinline__ static auto
  reg_band_from_eps_length(float /*eps_len*/,
                           DipoleKernel /*kernel*/ = DipoleKernel::Gaussian)
      -> float {
    return 0.F;
  }
  __host__ __device__ __forceinline__ auto reg_band() const -> float {
    return 0.F;
  }
  __host__ __device__ __forceinline__ static auto
  make(float /*eps*/, float /*norm_scale*/ = 1.F,
       DipoleKernel /*kernel*/ = DipoleKernel::Gaussian) -> TriangleContext {
    return {};
  }
};

// =============================================================================
// Per-primitive epsilon configuration (Option 5C)
//
// Supports both:
//   1. General per-primitive world-space epsilon array (N,) -> `prim_eps != nullptr`
//   2. Area-derived per-primitive epsilon eps_i = c * sqrt(area_i) -> `area_scale > 0`
//
// When neither is active (`!is_active()`), scalar-epsilon paths run with 0%
// overhead and zero extra memory (BVH8Node remains strictly 32 bytes).
// =============================================================================
struct PerPrimEpsConfig {
  const float *prim_eps = nullptr;      // [N] eps_world (leaf order in BVH, orig order in BF/rev)
  const float *node_max_band = nullptr; // [num_nodes] max reg_band in subtree (normalized)
  const float *leaf_max_band = nullptr; // [num_leaves] max reg_band in leaf (normalized)
  float area_scale = 0.F;               // c in eps_i = c * sqrt(area_i) (0 if unused)

  __host__ __device__ __forceinline__ auto is_active() const -> bool {
    return prim_eps != nullptr || area_scale > 0.F;
  }
  __host__ __device__ __forceinline__ auto is_per_prim_array() const -> bool {
    return prim_eps != nullptr;
  }
  __host__ __device__ __forceinline__ auto is_area_derived() const -> bool {
    return prim_eps == nullptr && area_scale > 0.F;
  }
};

// =============================================================================
// Edge evaluators
//
// Only the fields under `if constexpr (NeedFull)` are written when NeedFull
// is false; the compiler eliminates the rest at each instantiation.
// =============================================================================

template <bool NeedFull>
__host__ __device__ __forceinline__ auto sharp_edge(const float a2)
    -> RegularizedEdge {
  RegularizedEdge out;
#ifdef __CUDA_ARCH__
  out.inv_r = rsqrtf(a2);
#else
  out.inv_r = 1.F / sqrtf(a2);
#endif
  if constexpr (NeedFull) {
    out.r = a2 * out.inv_r;    // = |a|
    out.hat_scale = out.inv_r; // d|a|/dv = a / |a|
    out.dr_deps = 0.F;
    out.hess_scale = -out.inv_r * out.inv_r * out.inv_r; // -1/|a|^3
  }
  return out;
}

template <bool NeedFull>
__host__ __device__ __forceinline__ auto
plummer_edge(const float a2, const float eps, const float eps2)
    -> RegularizedEdge {
  const float r2 = a2 + eps2;
  RegularizedEdge out;
#ifdef __CUDA_ARCH__
  out.inv_r = rsqrtf(r2);
#else
  out.inv_r = 1.F / sqrtf(r2);
#endif
  if constexpr (NeedFull) {
    out.r = r2 * out.inv_r; // = sqrt(a2 + eps2)
    out.hat_scale = out.inv_r;
    out.dr_deps = eps * out.inv_r;
    out.hess_scale = -out.inv_r * out.inv_r * out.inv_r; // -1/r^3
  }
  return out;
}

template <typename Reg, bool NeedFull>
__host__ __device__ __forceinline__ auto
regularize_edge(const float a2, const TriangleContext<Reg> ctx)
    -> RegularizedEdge {
  if constexpr (std::is_same_v<Reg, RegSharp>) {
    (void)ctx;
    return sharp_edge<NeedFull>(a2);
  } else {
    if (ctx.eps_length2 <= 0.F) {
      return sharp_edge<NeedFull>(a2);
    }
    return plummer_edge<NeedFull>(a2, ctx.eps_length, ctx.eps_length2);
  }
}

__host__ __device__ __forceinline__ auto angular_bump(const float u) -> float {
  const float t = fminf(fmaxf((u - 0.25F) * (4.F / 3.F), 0.F), 1.F);
  return 1.F - t * t * (3.F - 2.F * t);
}

__host__ __device__ __forceinline__ auto angular_bump_prime(const float u)
    -> float {
  const float t = fminf(fmaxf((u - 0.25F) * (4.F / 3.F), 0.F), 1.F);
  return -8.F * t * (1.F - t); // dw/du = -6t(1-t)(4/3) = 8t(1-t)
}

__host__ __device__ __forceinline__ auto angular_bump_prime2(const float u)
    -> float {
  // d2w/du2 = d/du[-8 t (1-t)] = -8 (1 - 2t) (4/3); zero on the clamped parts.
  const float t_raw = (u - 0.25F) * (4.F / 3.F);
  if (t_raw <= 0.F || t_raw >= 1.F) {
    return 0.F;
  }
  return -(32.F / 3.F) * (1.F - 2.F * t_raw);
}

// IEEE-correct fused-safe scalar arithmetic. These are immune to
// -use_fast_math and to any compiler contraction, and are the building
// blocks for numerically robust accumulation (e.g. Kahan summation).
__host__ __device__ __forceinline__ auto ieee_add(float a, float b) -> float {
#ifdef __CUDA_ARCH__
  return __fadd_rn(a, b);
#else
  return a + b;
#endif
}

__host__ __device__ __forceinline__ auto ieee_sub(float a, float b) -> float {
#ifdef __CUDA_ARCH__
  return __fsub_rn(a, b);
#else
  return a - b;
#endif
}

// Scalar Kahan: fast-math-immune. Mirrors the struct versions.
__device__ __forceinline__ void kahan_add(float &sum, float x,
                                          float &compensation) {
  float y = ieee_sub(x, compensation);
  float t = ieee_add(sum, y);
  compensation = ieee_sub(ieee_sub(t, sum), y);
  sum = t;
}

__device__ __forceinline__ void kahan_add(Vec3 &sum, Vec3 x,
                                          Vec3 &compensation) {
  Vec3 y = {
      .x = ieee_sub(x.x, compensation.x),
      .y = ieee_sub(x.y, compensation.y),
      .z = ieee_sub(x.z, compensation.z),
  };
  Vec3 t = {
      .x = ieee_add(sum.x, y.x),
      .y = ieee_add(sum.y, y.y),
      .z = ieee_add(sum.z, y.z),
  };
  compensation.x = ieee_sub(ieee_sub(t.x, sum.x), y.x);
  compensation.y = ieee_sub(ieee_sub(t.y, sum.y), y.y);
  compensation.z = ieee_sub(ieee_sub(t.z, sum.z), y.z);
  sum = t;
}

// Ultra-lean, pure-float32, zero-stack cancellation-free Van Oosterom-Strackee
// helper operating exclusively on the already-computed normalized rays (u, v, w).
// When |1 + cos_ab + cos_ac + cos_bc| < 0.0625, selects the cyclic permutation
// (p, q, r) of (u, v, w) whose first pair is most anti-parallel, refines unit
// lengths by 1 Newton-Raphson step (eliminating fast rsqrtf ~22-bit error on
// sharp rays), and evaluates:
//   s = ieee_add(p, q)
//   Q = 0.5 * (def + |s|^2) + s . r
//   P = s . (q x r)   (exact since (p, q, r) is always an even/cyclic perm!)
__host__ __device__ __forceinline__ void
van_oosterom_PQ_precise_inline(Vec3 u, Vec3 v, Vec3 w, const float cos_ab,
                               const float cos_ac, const float cos_bc,
                               const bool all_sharp, float &P, float &Q) {
  if (all_sharp) {
    u *= (1.5F - 0.5F * u.length2());
    v *= (1.5F - 0.5F * v.length2());
    w *= (1.5F - 0.5F * w.length2());
  }
  // Pick cyclic permutation (p, q, r) with minimum dot(p, q).
  Vec3 p = u;
  Vec3 q = v;
  Vec3 r = w;
  if (cos_ac < cos_ab && cos_ac <= cos_bc) {
    p = w;
    q = u;
    r = v;
  } else if (cos_bc < cos_ab && cos_bc < cos_ac) {
    p = v;
    q = w;
    r = u;
  }
  const Vec3 s{
      .x = ieee_add(p.x, q.x),
      .y = ieee_add(p.y, q.y),
      .z = ieee_add(p.z, q.z),
  };
  const float def = all_sharp
                        ? 0.F
                        : (fmaxf(0.F, 1.F - p.length2()) +
                           fmaxf(0.F, 1.F - q.length2()));
  Q = ieee_add(0.5F * (def + s.length2()), s.dot(r));
  P = s.dot(Vec3::cross(q, r));
}

template <typename Reg>
__host__ __device__ __forceinline__ auto
all_edges_sharp(const TriangleContext<Reg> ctx) -> bool {
  if constexpr (std::is_same_v<Reg, RegSharp>) {
    (void)ctx;
    return true;
  } else if constexpr (std::is_same_v<Reg, RegPlummer>) {
    return ctx.eps_length2 <= 0.F;
  } else {
    return ctx.eps_length <= 0.F;
  }
}

// =============================================================================
// Exact 3D Compact-Support Radial Convolution Helpers (RegCompactConv)
//
// Pure-float32, closed-form, cancellation-free edge primitives for the exact
// 3D convolution of the solid angle with K_1(u) = (105/(32*pi)) * (1 - u^2)_+^2.
// =============================================================================
namespace winder_reg_compact_conv {

constexpr float PI_F = 3.14159265358979323846F;
constexpr float TWO_PI_F = 6.28318530717958647692F;
constexpr float C_M0 = 0.17407571885020575F; // 35 / (64 * pi)
constexpr float C_N0 = 1.0444543131012345F;  // 105 / (32 * pi)

__host__ __device__ __forceinline__ auto eval_M_poly(const float z) -> float {
  const float z2 = z * z;
  return z * (2.1875F + z2 * (-2.1875F + z2 * (1.3125F - 0.3125F * z2)));
}

__host__ __device__ __forceinline__ auto
eval_poly_diffs_5(const float at, const float bt, float &d1, float &d3,
                  float &d5) -> void {
  d1 = bt - at;
  const float a2 = at * at;
  const float b2 = bt * bt;
  const float ab = at * bt;
  const float s2 = a2 + ab + b2;
  d3 = d1 * s2 * (1.F / 3.F);
  const float p4 = s2 * (a2 + b2) - ab * ab;
  d5 = d1 * p4 * 0.2F;
}

__host__ __device__ __forceinline__ auto
eval_poly_diffs_7(const float at, const float bt, float &d1, float &d3,
                  float &d5, float &d7) -> void {
  d1 = bt - at;
  const float a2 = at * at;
  const float b2 = bt * bt;
  const float ab = at * bt;
  const float ab2 = ab * ab;
  const float s2 = a2 + ab + b2;
  const float apb2 = a2 + b2;
  d3 = d1 * s2 * (1.F / 3.F);
  const float p4 = s2 * apb2 - ab2;
  d5 = d1 * p4 * 0.2F;
  const float p6 = p4 * apb2 - ab2 * s2;
  d7 = d1 * p6 * (1.F / 7.F);
}

// Compute outside segment (dtheta, dphi) on [u0, u1] (u0 < u1, r >= eps).
// Every point on an outside segment has rho >= sqrt(eps^2 - h^2) > 0, so both
// dtheta and dphi are completely free of any origin singularity (even when
// q_perp lies exactly on a vertex or edge!).
__host__ __device__ __forceinline__ auto
eval_outside_forward(const float u0, const float u1, const float h,
                     const float d, float &out_dtheta, float &out_dphi)
    -> void {
  if (u1 <= u0 || d == 0.F) {
    out_dtheta = 0.F;
    out_dphi = 0.F;
    return;
  }
  out_dtheta = atan2f(d * (u1 - u0), d * d + u0 * u1);
  if (h == 0.F) {
    out_dphi = 0.F;
    return;
  }
  const float p2 = h * h + d * d;
  const float r0 = sqrtf(p2 + u0 * u0);
  const float r1 = sqrtf(p2 + u1 * u1);
  if (u0 * u1 >= 0.F) {
    const float denom_ss = u1 * r0 + u0 * r1;
    if (fabsf(denom_ss) < 1e-24F) {
      out_dphi = 0.F;
      return;
    }
    const float num_ss = (u1 - u0) * (u1 + u0) * p2 / denom_ss;
    out_dphi = atan2f(d * h * num_ss, d * d * r0 * r1 + h * h * u0 * u1);
    return;
  }
  // u0 < 0 < u1 => p2 >= eps^2 > h^2 => d != 0 strictly.
  const float d2 = d * d;
  out_dphi = atan2f(d * h * u1, d2 * r1) - atan2f(d * h * u0, d2 * r0);
}

__host__ __device__ __forceinline__ auto
eval_outside_dtheta(const float u0, const float u1, const float d) -> float {
  if (u1 <= u0 || d == 0.F) {
    return 0.F;
  }
  return atan2f(d * (u1 - u0), d * d + u0 * u1);
}

// Compute J0 = int_{u0}^{u1} ds / r^3 on an outside segment [u0, u1].
__host__ __device__ __forceinline__ auto
eval_outside_J0(const float u0, const float u1, const float h, const float d)
    -> float {
  if (u1 <= u0) {
    return 0.F;
  }
  const float p2 = h * h + d * d;
  const float r0 = sqrtf(p2 + u0 * u0);
  const float r1 = sqrtf(p2 + u1 * u1);
  if (u0 * u1 >= 0.F) {
    const float denom = r0 * r1 * (u1 * r0 + u0 * r1);
    return fabsf(denom) > 1e-30F ? ((u1 - u0) * (u1 + u0) / denom) : 0.F;
  }
  return p2 > 1e-30F ? ((u1 / r1 - u0 / r0) / p2) : 0.F;
}

// Compute H0 = int_{u0}^{u1} 3 ds / r^5 on an outside segment [u0, u1].
__host__ __device__ __forceinline__ auto
eval_outside_H0(const float u0, const float u1, const float h, const float d)
    -> float {
  if (u1 <= u0) {
    return 0.F;
  }
  const float p2 = h * h + d * d;
  const float r0 = sqrtf(p2 + u0 * u0);
  const float r1 = sqrtf(p2 + u1 * u1);
  if (u0 * u1 >= 0.F) {
    const float r0r1 = r0 * r1;
    const float u0u1 = u0 * u1;
    const float denom = (r0r1 * r0r1 * r0r1) * (u1 * r0 + u0 * r1);
    if (fabsf(denom) <= 1e-36F) {
      return 0.F;
    }
    const float sum_u2 = u0 * u0 + u1 * u1;
    const float den_in = r0r1 + u0u1;
    const float bracket =
        3.F * p2 + 2.F * sum_u2 -
        (den_in > 1e-30F ? (u0u1 * (p2 + sum_u2) / den_in) : 0.F);
    return (u1 - u0) * (u1 + u0) * bracket / denom;
  }
  if (p2 <= 1e-30F) {
    return 0.F;
  }
  const float p4 = p2 * p2;
  return (u1 * (3.F * p2 + 2.F * u1 * u1) / (r1 * r1 * r1) -
          u0 * (3.F * p2 + 2.F * u0 * u0) / (r0 * r0 * r0)) /
         p4;
}

// Cancellation-free J1 = Q(r1) - Q(r0) where Q'(r) = S_K(r/eps) / r^2.
__host__ __device__ __forceinline__ auto
eval_Q_diff(const float r0_sq, const float r1_sq, const float s0,
            const float s1, const float eps2, const float inv_eps,
            const float inv_eps2) -> float {
  const bool in0 = r0_sq < eps2;
  const bool in1 = r1_sq < eps2;
  if (!in0 && !in1) {
    const float r0 = sqrtf(r0_sq);
    const float r1 = sqrtf(r1_sq);
    const float denom = r0 * r1 * (r0 + r1);
    return denom > 1e-30F ? ((s1 - s0) * (s1 + s0) / denom) : 0.F;
  }
  if (in0 && in1) {
    const float u0_2 = r0_sq * inv_eps2;
    const float u1_2 = r1_sq * inv_eps2;
    const float du2 = (s1 - s0) * (s1 + s0) * inv_eps2;
    return du2 *
           (2.1875F - 1.3125F * (u0_2 + u1_2) +
            0.3125F * (u0_2 * u0_2 + u0_2 * u1_2 + u1_2 * u1_2)) *
           inv_eps;
  }
  auto eval_Q = [&](float r2, bool inside) -> float {
    if (inside) {
      const float u2 = r2 * inv_eps2;
      const float P = u2 * (2.1875F + u2 * (-1.3125F + 0.3125F * u2));
      return (P - 2.1875F) * inv_eps;
    }
    return -1.F / sqrtf(fmaxf(r2, 1e-30F));
  };
  return eval_Q(r1_sq, in1) - eval_Q(r0_sq, in0);
}

// Cancellation-free H1 = psi(r0) - psi(r1) where psi(r) = S_K(r/eps) / r^3.
__host__ __device__ __forceinline__ auto
eval_H1_diff(const float r0_sq, const float r1_sq, const float s0,
             const float s1, const float eps2, const float inv_eps2,
             const float inv_eps3) -> float {
  const bool in0 = r0_sq < eps2;
  const bool in1 = r1_sq < eps2;
  if (!in0 && !in1) {
    const float r0 = sqrtf(r0_sq);
    const float r1 = sqrtf(r1_sq);
    const float r0r1 = r0 * r1;
    const float denom = (r0r1 * r0r1 * r0r1) * (r0 + r1);
    return denom > 1e-36F
               ? ((s1 - s0) * (s1 + s0) * (r0_sq + r0r1 + r1_sq) / denom)
               : 0.F;
  }
  if (in0 && in1) {
    const float u0_2 = r0_sq * inv_eps2;
    const float u1_2 = r1_sq * inv_eps2;
    const float du2 = (s1 - s0) * (s1 + s0) * inv_eps2;
    return du2 * (5.25F - 1.875F * (u0_2 + u1_2)) * inv_eps3;
  }
  auto eval_psi = [&](float r2, bool inside) -> float {
    if (inside) {
      const float u2 = r2 * inv_eps2;
      return (4.375F + u2 * (-5.25F + 1.875F * u2)) * inv_eps3;
    }
    const float inv_r = winder_rsqrtf(fmaxf(r2, 1e-30F));
    return inv_r * inv_r * inv_r;
  };
  return eval_psi(r0_sq, in0) - eval_psi(r1_sq, in1);
}

} // namespace winder_reg_compact_conv

template <typename Geometry> struct GeometryGradient {
  Geometry geometry;
  float epsilon;
};

// =============================================================================
// Triangle
// =============================================================================
struct Triangle {
  using Context = TriangleContext<DefaultReg>;

  Vec3 v0, v1, v2;

  __host__ __device__ __forceinline__ auto
  operator+(const Triangle &other) const -> Triangle {
    return Triangle{
        .v0 = v0 + other.v0,
        .v1 = v1 + other.v1,
        .v2 = v2 + other.v2,
    };
  }
  __host__ __device__ __forceinline__ auto
  operator-(const Triangle &other) const -> Triangle {
    return Triangle{
        .v0 = v0 - other.v0,
        .v1 = v1 - other.v1,
        .v2 = v2 - other.v2,
    };
  }
  __host__ __device__ __forceinline__ auto operator+=(const Triangle &other)
      -> Triangle & {
    v0 += other.v0;
    v1 += other.v1;
    v2 += other.v2;
    return *this;
  }
  __host__ __device__ __forceinline__ auto ieee_add(const Triangle &o) const
      -> Triangle {
    return {
        .v0 =
            {
                .x = ::ieee_add(v0.x, o.v0.x),
                .y = ::ieee_add(v0.y, o.v0.y),
                .z = ::ieee_add(v0.z, o.v0.z),
            },
        .v1 =
            {
                .x = ::ieee_add(v1.x, o.v1.x),
                .y = ::ieee_add(v1.y, o.v1.y),
                .z = ::ieee_add(v1.z, o.v1.z),
            },
        .v2 =
            {
                .x = ::ieee_add(v2.x, o.v2.x),
                .y = ::ieee_add(v2.y, o.v2.y),
                .z = ::ieee_add(v2.z, o.v2.z),
            },
    };
  }
  __host__ __device__ __forceinline__ auto ieee_sub(const Triangle &o) const
      -> Triangle {
    return {
        .v0 =
            {
                .x = ::ieee_sub(v0.x, o.v0.x),
                .y = ::ieee_sub(v0.y, o.v0.y),
                .z = ::ieee_sub(v0.z, o.v0.z),
            },
        .v1 =
            {
                .x = ::ieee_sub(v1.x, o.v1.x),
                .y = ::ieee_sub(v1.y, o.v1.y),
                .z = ::ieee_sub(v1.z, o.v1.z),
            },
        .v2 =
            {
                .x = ::ieee_sub(v2.x, o.v2.x),
                .y = ::ieee_sub(v2.y, o.v2.y),
                .z = ::ieee_sub(v2.z, o.v2.z),
            },
    };
  }

  __host__ __device__ __forceinline__ auto get_bounds() const -> SceneBounds {
    Vec3 min{
        .x = fminf(v0.x, fminf(v1.x, v2.x)),
        .y = fminf(v0.y, fminf(v1.y, v2.y)),
        .z = fminf(v0.z, fminf(v1.z, v2.z)),
    };
    Vec3 max{
        .x = fmaxf(v0.x, fmaxf(v1.x, v2.x)),
        .y = fmaxf(v0.y, fmaxf(v1.y, v2.y)),
        .z = fmaxf(v0.z, fmaxf(v1.z, v2.z)),
    };
    SceneBounds result;
    result.min = min;
    result.max = max;
    return result;
  }

  __host__ __device__ __forceinline__ auto get_aabb() const -> AABB {
    Vec3 min{
        .x = fminf(v0.x, fminf(v1.x, v2.x)),
        .y = fminf(v0.y, fminf(v1.y, v2.y)),
        .z = fminf(v0.z, fminf(v1.z, v2.z)),
    };
    Vec3 max{
        .x = fmaxf(v0.x, fmaxf(v1.x, v2.x)),
        .y = fmaxf(v0.y, fmaxf(v1.y, v2.y)),
        .z = fmaxf(v0.z, fmaxf(v1.z, v2.z)),
    };
    AABB result;
    result.min = min;
    result.max = max;
    Vec3 c = centroid();

    float d0 = (v0 - c).length2();
    float d1 = (v1 - c).length2();
    float d2 = (v2 - c).length2();
    float max_dist_sq = fmaxf(d0, fmaxf(d1, d2));
    float max_dist = sqrtf(max_dist_sq);

    result.center_of_mass = c;
    result.max_distance = __float2half(max_dist);
    return result;
  }

  __host__ __device__ __forceinline__ auto get_radius() const -> float {
    const Vec3 c = centroid();
    const float d0 = (v0 - c).length2();
    const float d1 = (v1 - c).length2();
    const float d2 = (v2 - c).length2();
    return sqrtf(fmaxf(d0, fmaxf(d1, d2)));
  }

  __host__ __device__ __forceinline__ auto get_weight() const -> float {
    Vec3 e1 = v1 - v0;
    Vec3 e2 = v2 - v0;
    Vec3 cp = Vec3{
        .x = e1.y * e2.z - e1.z * e2.y,
        .y = e1.z * e2.x - e1.x * e2.z,
        .z = e1.x * e2.y - e1.y * e2.x,
    };
    return 0.5F * sqrtf(cp.x * cp.x + cp.y * cp.y + cp.z * cp.z);
  }
  // Squared distance from `pos` to the segment [a, b]; a == b is allowed.
  __host__ __device__ __forceinline__ static auto
  segment_distance_to2(const Vec3 &pos, const Vec3 &a, const Vec3 &b) -> float {
    const Vec3 ab = b - a;
    const Vec3 ap = pos - a;
    const float len2 = ab.dot(ab);
    float t = len2 > 0.F ? ap.dot(ab) / len2 : 0.F;
    t = fminf(fmaxf(t, 0.F), 1.F);
    return (ap - ab * t).length2();
  }

  __host__ __device__ __forceinline__ auto distance_to2(const Vec3 &pos) const
      -> float {
    const Vec3 e10 = v1 - v0;
    const Vec3 e20 = v2 - v0;

    // Zero-area guard. For a collapsed or collinear triangle the region
    // tests below divide 0 by 0 (duplicate vertices: d1 == d3 == 0; collinear:
    // va + vb + vc == |e10 x e20|^2 == 0) and return NaN. Every comparison
    // with NaN is false, so should_node_be_approximated() never accepted a
    // node for such a triangle, and because the mesh adjoint walks the query
    // tree in warp lockstep, one such triangle made its whole warp open
    // every query leaf (Stanford dragon, 92 of 871k triangles: 9x slower).
    // A degenerate triangle is a segment (or a point), so use the distance
    // to its edges. Zero-area triangles still contribute zero to the field
    // but a non-zero vertex gradient, so they must not be dropped; only the
    // distance used by the opening test is changed. The threshold
    // (sin^2 of the corner angle <= 1e-12) is below fp32 resolution of the
    // cross product, so regular triangles take the path below unchanged.
    const Vec3 area_vec = Vec3::cross(e10, e20);
    if (!(area_vec.length2() > 1e-12F * e10.length2() * e20.length2())) {
      return fminf(segment_distance_to2(pos, v0, v1),
                   fminf(segment_distance_to2(pos, v0, v2),
                         segment_distance_to2(pos, v1, v2)));
    }

    const Vec3 p0 = pos - v0;
    const float d1 = e10.dot(p0);
    const float d2 = e20.dot(p0);
    if (d1 <= 0 && d2 <= 0) {
      return (pos - v0).length2();
    }

    const Vec3 p1 = pos - v1;
    const float d3 = e10.dot(p1);
    const float d4 = e20.dot(p1);
    if (d3 >= 0 && d4 <= d3) {
      return (pos - v1).length2();
    }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
      const float v = d1 / (d1 - d3);
      return (pos - (v0 + v * e10)).length2();
    }

    const Vec3 p2 = pos - v2;
    const float d5 = e10.dot(p2);
    const float d6 = e20.dot(p2);
    if (d6 >= 0 && d5 <= d6) {
      return (pos - v2).length2();
    }

    const float vb = d5 * d2 - d1 * d6;
    if (vb < 0 && d2 >= 0 && d6 <= 0) {
      const float w = d2 / (d2 - d6);
      return (pos - (v0 + w * e20)).length2();
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
      const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
      return (pos - (v1 + w * (v2 - v1))).length2();
    }

    const float denom = 1.F / (va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    const Vec3 p_dash = v0 + v * e10 + w * e20;
    return (pos - p_dash).length2();
  }
  __host__ __device__ __forceinline__ auto distance_to(const Vec3 &pos) const
      -> float {
    return sqrtf(distance_to2(pos));
  }
  __host__ __device__ __forceinline__ auto
  min_vert_distance_to2(const Vec3 &pos) const -> float {
    float d0 = (v0 - pos).length2();
    float d1 = (v1 - pos).length2();
    float d2 = (v2 - pos).length2();
    return fminf(d0, fminf(d1, d2));
  }
  __host__ __device__ __forceinline__ auto
  max_distance_to2(const Vec3 &pos) const -> float {
    float d0 = (v0 - pos).length2();
    float d1 = (v1 - pos).length2();
    float d2 = (v2 - pos).length2();
    return fmaxf(d0, fmaxf(d1, d2));
  }
  __host__ __device__ __forceinline__ auto
  max_distance_to(const Vec3 &pos) const -> float {
    return sqrtf(max_distance_to2(pos));
  }
  __host__ __device__ __forceinline__ auto max_edge_length2() const {
    const Vec3 e01 = v0 - v1;
    const Vec3 e02 = v0 - v2;
    const Vec3 e12 = v1 - v2;
    const float l01_2 = e01.length2();
    const float l02_2 = e02.length2();
    const float l12_2 = e12.length2();
    const float result_2 = fmaxf(fmaxf(l01_2, l02_2), l12_2);
    return result_2;
  }
  __host__ __device__ __forceinline__ auto centroid() const -> Vec3 {
    return (v0 + v1 + v2) / 3.F;
  }

  __host__ __device__ __forceinline__ static auto
  load(const SoAView<Triangle> &view, uint32_t idx, uint32_t count) -> Triangle;
  __host__ __device__ __forceinline__ auto get_scaled_normal() const -> Vec3;

  __host__ __device__ __forceinline__ auto
  get_taylor_terms(const Vec3 &p_center, bool is_active, Vec3 &zero_order,
                   Mat3x3 &first_order, Tensor3_compressed &second_order) const
      -> void;

  // -------------------------------------------------------------------------
  // Fast conservative AABB rejection for RegCompactConv:
  // returns true iff triangle AABB intersects [q - eps, q + eps]^3.
  // -------------------------------------------------------------------------
  __host__ __device__ __forceinline__ auto
  aabb_intersects_eps_ball(const Vec3 &q, const float eps) const -> bool {
    const Vec3 a = v0 - q;
    const Vec3 b = v1 - q;
    const Vec3 c = v2 - q;
    return !(fminf(a.x, fminf(b.x, c.x)) >= eps ||
             fmaxf(a.x, fmaxf(b.x, c.x)) <= -eps ||
             fminf(a.y, fminf(b.y, c.y)) >= eps ||
             fmaxf(a.y, fmaxf(b.y, c.y)) <= -eps ||
             fminf(a.z, fminf(b.z, c.z)) >= eps ||
             fmaxf(a.z, fmaxf(b.z, c.z)) <= -eps);
  }

  // -------------------------------------------------------------------------
  // RegCompactConv near-field evaluators (called only when d(q, T) < eps).
  // Zero local arrays so nvcc keeps STACK: 0 across all traversal kernels.
  // -------------------------------------------------------------------------
  __host__ __device__ __forceinline__ auto
  reg_compact_conv_contribution(const Vec3 &q,
                                const TriangleContext<RegCompactConv> ctx) const
      -> float {
    using namespace winder_reg_compact_conv;
    const Vec3 n_raw = Vec3::cross(v1 - v0, v2 - v0);
    const float two_area2 = n_raw.length2();
    if (two_area2 <= 1e-24F) {
      return 0.F;
    }
    const Vec3 n_hat = n_raw * winder_rsqrtf(two_area2);
    const float h = (v0 - q).dot(n_hat);
    if (fabsf(h) >= ctx.eps_length) {
      return contributionToQuery<RegSharp>(q, TriangleContext<RegSharp>{});
    }

    const float inv_eps = ctx.inv_eps_length;
    const float ht = h * inv_eps;
    const float zh = ht * ht;
    const float M_h = eval_M_poly(ht);
    const float c0 = (35.F - 42.F * zh + 15.F * zh * zh) * 0.0625F;
    const float c1 = (-21.F + 15.F * zh) * 0.0625F;
    constexpr float c2 = 0.3125F;
    const float R_h2 = fmaxf(0.F, ctx.eps_length2 - h * h);

    float sum_dtheta_out = 0.F;
    float sum_dphi_out = 0.F;
    float sum_I_in = 0.F;
    bool any_inside = false;
    bool all_d_pos = true;

#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
    for (int k = 0; k < 3; ++k) {
      const Vec3 va = (k == 0) ? v0 : ((k == 1) ? v1 : v2);
      const Vec3 vb = (k == 0) ? v1 : ((k == 1) ? v2 : v0);
      const Vec3 edge = vb - va;
      const float L_sq = edge.length2();
      if (L_sq <= 1e-24F) {
        continue;
      }
      const float inv_L = winder_rsqrtf(L_sq);
      const float L = L_sq * inv_L;
      const Vec3 e_hat = edge * inv_L;
      const Vec3 nu_hat = Vec3::cross(e_hat, n_hat);
      const Vec3 pa = va - q;
      const float d = pa.dot(nu_hat);
      all_d_pos = all_d_pos && (d > 0.F);
      const float s0 = pa.dot(e_hat);
      const float s1 = s0 + L;
      const float D_k = R_h2 - d * d;

      if (D_k <= 0.F) {
        float dt_o, dp_o;
        eval_outside_forward(s0, s1, h, d, dt_o, dp_o);
        sum_dtheta_out += dt_o;
        sum_dphi_out += dp_o;
      } else {
        const float s_max = sqrtf(D_k);
        if (s0 < -s_max) {
          float dt_o, dp_o;
          eval_outside_forward(s0, fminf(s1, -s_max), h, d, dt_o, dp_o);
          sum_dtheta_out += dt_o;
          sum_dphi_out += dp_o;
        }
        if (s1 > s_max) {
          float dt_o, dp_o;
          eval_outside_forward(fmaxf(s0, s_max), s1, h, d, dt_o, dp_o);
          sum_dtheta_out += dt_o;
          sum_dphi_out += dp_o;
        }
        const float a = fmaxf(s0, -s_max);
        const float b = fminf(s1, s_max);
        if (a < b) {
          any_inside = true;
          const float at = a * inv_eps;
          const float bt = b * inv_eps;
          const float dt = d * inv_eps;
          const float dt2 = dt * dt;
          float d1, d3, d5;
          eval_poly_diffs_5(at, bt, d1, d3, d5);
          const float p0 = c0 + c1 * dt2 + c2 * dt2 * dt2;
          const float p2 = c1 + 2.F * c2 * dt2;
          sum_I_in += ht * dt * (p0 * d1 + p2 * d3 + c2 * d5);
        }
      }
    }
    const float theta_out =
        any_inside ? sum_dtheta_out : (all_d_pos ? TWO_PI_F : 0.F);
    return (M_h * theta_out - sum_dphi_out + sum_I_in) * INV_FOUR_PI;
  }

  __host__ __device__ __forceinline__ auto
  reg_compact_conv_grad_geometry(const Vec3 &q, const float g,
                                 const TriangleContext<RegCompactConv> ctx) const
      -> GeometryGradient<Triangle> {
    using namespace winder_reg_compact_conv;
    const Vec3 e0 = v1 - v0;
    const Vec3 e1 = v2 - v1;
    const Vec3 e2 = v0 - v2;
    const Vec3 n_raw = Vec3::cross(e0, v2 - v0);
    const float two_area2 = n_raw.length2();
    if (two_area2 <= 1e-24F) {
      return GeometryGradient<Triangle>{
          .geometry = Triangle{.v0 = Vec3::zero(),
                               .v1 = Vec3::zero(),
                               .v2 = Vec3::zero()},
          .epsilon = 0.F};
    }
    const float inv_two_area = winder_rsqrtf(two_area2);
    const Vec3 n_hat = n_raw * inv_two_area;
    const float h = (v0 - q).dot(n_hat);
    if (fabsf(h) >= ctx.eps_length) {
      return gradContributionOfQuery<RegSharp>(q, g,
                                               TriangleContext<RegSharp>{});
    }

    const float inv_eps = ctx.inv_eps_length;
    const float inv_eps2 = ctx.inv_eps_length2;
    const float ht = h * inv_eps;
    const float zh = ht * ht;
    const float one_m_zh = 1.F - zh;
    const float R_h2 = fmaxf(0.F, ctx.eps_length2 - h * h);

    float sum_dtheta_out = 0.F;
    float sum_M0_in = 0.F;
    Vec3 M1_vec = Vec3::zero();
    Vec3 eg0 = Vec3::zero();
    Vec3 eg1 = Vec3::zero();
    Vec3 eg2 = Vec3::zero();
    bool any_inside = false;
    bool all_d_pos = true;

#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
    for (int k = 0; k < 3; ++k) {
      const Vec3 va = (k == 0) ? v0 : ((k == 1) ? v1 : v2);
      const Vec3 vb = (k == 0) ? v1 : ((k == 1) ? v2 : v0);
      const Vec3 edge = vb - va;
      const float L_sq = edge.length2();
      if (L_sq <= 1e-24F) {
        continue;
      }
      const float inv_L = winder_rsqrtf(L_sq);
      const float L = L_sq * inv_L;
      const Vec3 e_hat = edge * inv_L;
      const Vec3 nu_hat = Vec3::cross(e_hat, n_hat);
      const Vec3 pa = va - q;
      const Vec3 pb = vb - q;
      const float d = pa.dot(nu_hat);
      all_d_pos = all_d_pos && (d > 0.F);
      const float s0 = pa.dot(e_hat);
      const float s1 = s0 + L;
      const float r0_sq = pa.length2();
      const float r1_sq = pb.length2();
      const float D_k = R_h2 - d * d;

      float J0 = 0.F;
      if (D_k <= 0.F) {
        sum_dtheta_out += eval_outside_dtheta(s0, s1, d);
        J0 = eval_outside_J0(s0, s1, h, d);
      } else {
        const float s_max = sqrtf(D_k);
        if (s0 < -s_max) {
          const float u1_l = fminf(s1, -s_max);
          sum_dtheta_out += eval_outside_dtheta(s0, u1_l, d);
          J0 += eval_outside_J0(s0, u1_l, h, d);
        }
        if (s1 > s_max) {
          const float u0_r = fmaxf(s0, s_max);
          sum_dtheta_out += eval_outside_dtheta(u0_r, s1, d);
          J0 += eval_outside_J0(u0_r, s1, h, d);
        }
        const float a = fmaxf(s0, -s_max);
        const float b = fminf(s1, s_max);
        if (a < b) {
          any_inside = true;
          const float at = a * inv_eps;
          const float bt = b * inv_eps;
          const float dt = d * inv_eps;
          const float dt2 = dt * dt;
          float d1, d3, d5, d7;
          eval_poly_diffs_7(at, bt, d1, d3, d5, d7);

          const float m_p0 =
              3.F * one_m_zh * one_m_zh - 3.F * one_m_zh * dt2 + dt2 * dt2;
          const float m_p2 = -3.F * one_m_zh + 2.F * dt2;
          sum_M0_in += dt * (m_p0 * d1 + m_p2 * d3 + d5);

          const float Dt = one_m_zh - dt2;
          const float m1_int =
              (Dt * Dt * Dt) * d1 - 3.F * (Dt * Dt) * d3 + 3.F * Dt * d5 - d7;
          M1_vec = M1_vec - nu_hat * (C_M0 * m1_int);

          const float pt2 = zh + dt2;
          const float j_p0 = 4.375F - 5.25F * pt2 + 1.875F * pt2 * pt2;
          const float j_p2 = -5.25F + 3.75F * pt2;
          J0 += inv_eps2 * (j_p0 * d1 + j_p2 * d3 + 1.875F * d5);
        }
      }

      const float J1 = eval_Q_diff(r0_sq, r1_sq, s0, s1, ctx.eps_length2,
                                   inv_eps, inv_eps2);
      const Vec3 u_cross_e = nu_hat * (-h) + n_hat * d;
      const Vec3 c_k = u_cross_e * (INV_FOUR_PI * (s1 * J0 - J1) * inv_L);
      const Vec3 c_k1 = u_cross_e * (INV_FOUR_PI * (J1 - s0 * J0) * inv_L);
      if (k == 0) {
        eg0 = eg0 - c_k;
        eg1 = eg1 - c_k1;
      } else if (k == 1) {
        eg1 = eg1 - c_k;
        eg2 = eg2 - c_k1;
      } else {
        eg2 = eg2 - c_k;
        eg0 = eg0 - c_k1;
      }
    }

    const float theta_out =
        any_inside ? sum_dtheta_out : (all_d_pos ? TWO_PI_F : 0.F);
    const float M0 =
        C_M0 * inv_eps *
        ((one_m_zh * one_m_zh * one_m_zh) * theta_out + sum_M0_in);

    const Vec3 g0 = Vec3::cross(n_hat, e1) * inv_two_area;
    const Vec3 g1 = Vec3::cross(n_hat, e2) * inv_two_area;
    const Vec3 g2 = Vec3::cross(n_hat, e0) * inv_two_area;

    const float f0 = -g0.dot(v1 - q) * M0 + g0.dot(M1_vec);
    const float f1 = -g1.dot(v2 - q) * M0 + g1.dot(M1_vec);
    const float f2 = -g2.dot(v0 - q) * M0 + g2.dot(M1_vec);

    return GeometryGradient<Triangle>{
        .geometry =
            Triangle{
                .v0 = (n_hat * f0 + eg0) * g,
                .v1 = (n_hat * f1 + eg1) * g,
                .v2 = (n_hat * f2 + eg2) * g,
            },
        .epsilon = -(ht * M0) * g * ctx.norm_scale,
    };
  }

  __host__ __device__ __forceinline__ auto
  reg_compact_conv_grad_query(const Vec3 &q, const float g,
                              const TriangleContext<RegCompactConv> ctx) const
      -> Vec3 {
    using namespace winder_reg_compact_conv;
    const Vec3 n_raw = Vec3::cross(v1 - v0, v2 - v0);
    const float two_area2 = n_raw.length2();
    if (two_area2 <= 1e-24F) {
      return Vec3::zero();
    }
    const Vec3 n_hat = n_raw * winder_rsqrtf(two_area2);
    const float h = (v0 - q).dot(n_hat);
    if (fabsf(h) >= ctx.eps_length) {
      return queryGradContribution<RegSharp>(q, g, TriangleContext<RegSharp>{});
    }

    const float inv_eps = ctx.inv_eps_length;
    const float inv_eps2 = ctx.inv_eps_length2;
    const float ht = h * inv_eps;
    const float zh = ht * ht;
    const float one_m_zh = 1.F - zh;
    const float R_h2 = fmaxf(0.F, ctx.eps_length2 - h * h);

    float sum_dtheta_out = 0.F;
    float sum_M0_in = 0.F;
    Vec3 edge_bs = Vec3::zero();
    bool any_inside = false;
    bool all_d_pos = true;

#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
    for (int k = 0; k < 3; ++k) {
      const Vec3 va = (k == 0) ? v0 : ((k == 1) ? v1 : v2);
      const Vec3 vb = (k == 0) ? v1 : ((k == 1) ? v2 : v0);
      const Vec3 edge = vb - va;
      const float L_sq = edge.length2();
      if (L_sq <= 1e-24F) {
        continue;
      }
      const float inv_L = winder_rsqrtf(L_sq);
      const float L = L_sq * inv_L;
      const Vec3 e_hat = edge * inv_L;
      const Vec3 nu_hat = Vec3::cross(e_hat, n_hat);
      const Vec3 pa = va - q;
      const float d = pa.dot(nu_hat);
      all_d_pos = all_d_pos && (d > 0.F);
      const float s0 = pa.dot(e_hat);
      const float s1 = s0 + L;
      const float D_k = R_h2 - d * d;

      float J0 = 0.F;
      if (D_k <= 0.F) {
        sum_dtheta_out += eval_outside_dtheta(s0, s1, d);
        J0 = eval_outside_J0(s0, s1, h, d);
      } else {
        const float s_max = sqrtf(D_k);
        if (s0 < -s_max) {
          const float u1_l = fminf(s1, -s_max);
          sum_dtheta_out += eval_outside_dtheta(s0, u1_l, d);
          J0 += eval_outside_J0(s0, u1_l, h, d);
        }
        if (s1 > s_max) {
          const float u0_r = fmaxf(s0, s_max);
          sum_dtheta_out += eval_outside_dtheta(u0_r, s1, d);
          J0 += eval_outside_J0(u0_r, s1, h, d);
        }
        const float a = fmaxf(s0, -s_max);
        const float b = fminf(s1, s_max);
        if (a < b) {
          any_inside = true;
          const float at = a * inv_eps;
          const float bt = b * inv_eps;
          const float dt = d * inv_eps;
          const float dt2 = dt * dt;
          float d1, d3, d5;
          eval_poly_diffs_5(at, bt, d1, d3, d5);

          const float m_p0 =
              3.F * one_m_zh * one_m_zh - 3.F * one_m_zh * dt2 + dt2 * dt2;
          const float m_p2 = -3.F * one_m_zh + 2.F * dt2;
          sum_M0_in += dt * (m_p0 * d1 + m_p2 * d3 + d5);

          const float pt2 = zh + dt2;
          const float j_p0 = 4.375F - 5.25F * pt2 + 1.875F * pt2 * pt2;
          const float j_p2 = -5.25F + 3.75F * pt2;
          J0 += inv_eps2 * (j_p0 * d1 + j_p2 * d3 + 1.875F * d5);
        }
      }

      edge_bs += (nu_hat * (-h) + n_hat * d) * J0;
    }

    const float theta_out =
        any_inside ? sum_dtheta_out : (all_d_pos ? TWO_PI_F : 0.F);
    const float M0 =
        C_M0 * inv_eps *
        ((one_m_zh * one_m_zh * one_m_zh) * theta_out + sum_M0_in);
    return (edge_bs * INV_FOUR_PI - n_hat * M0) * g;
  }

  __host__ __device__ __forceinline__ auto
  reg_compact_conv_hessian_query(const Vec3 &q, const float g,
                                 const TriangleContext<RegCompactConv> ctx) const
      -> SymMat3x3 {
    using namespace winder_reg_compact_conv;
    const Vec3 n_raw = Vec3::cross(v1 - v0, v2 - v0);
    const float two_area2 = n_raw.length2();
    if (two_area2 <= 1e-24F) {
      return SymMat3x3::zero();
    }
    const Vec3 n_hat = n_raw * winder_rsqrtf(two_area2);
    const float h = (v0 - q).dot(n_hat);
    if (fabsf(h) >= ctx.eps_length) {
      return queryHessianContribution<RegSharp>(q, g,
                                                TriangleContext<RegSharp>{});
    }

    const float inv_eps = ctx.inv_eps_length;
    const float inv_eps2 = ctx.inv_eps_length2;
    const float inv_eps3 = inv_eps2 * inv_eps;
    const float inv_eps4 = inv_eps2 * inv_eps2;
    const float ht = h * inv_eps;
    const float zh = ht * ht;
    const float one_m_zh = 1.F - zh;
    const float R_h2 = fmaxf(0.F, ctx.eps_length2 - h * h);

    float sum_dtheta_out = 0.F;
    float sum_N0_in = 0.F;
    Vec3 N1_vec = Vec3::zero();
    SymMat3x3 H = SymMat3x3::zero();
    bool any_inside = false;
    bool all_d_pos = true;

#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
    for (int k = 0; k < 3; ++k) {
      const Vec3 va = (k == 0) ? v0 : ((k == 1) ? v1 : v2);
      const Vec3 vb = (k == 0) ? v1 : ((k == 1) ? v2 : v0);
      const Vec3 edge = vb - va;
      const float L_sq = edge.length2();
      if (L_sq <= 1e-24F) {
        continue;
      }
      const float inv_L = winder_rsqrtf(L_sq);
      const float L = L_sq * inv_L;
      const Vec3 e_hat = edge * inv_L;
      const Vec3 nu_hat = Vec3::cross(e_hat, n_hat);
      const Vec3 pa = va - q;
      const Vec3 pb = vb - q;
      const float d = pa.dot(nu_hat);
      all_d_pos = all_d_pos && (d > 0.F);
      const float s0 = pa.dot(e_hat);
      const float s1 = s0 + L;
      const float r0_sq = pa.length2();
      const float r1_sq = pb.length2();
      const float D_k = R_h2 - d * d;

      float H0 = 0.F;
      if (D_k <= 0.F) {
        sum_dtheta_out += eval_outside_dtheta(s0, s1, d);
        H0 = eval_outside_H0(s0, s1, h, d);
      } else {
        const float s_max = sqrtf(D_k);
        if (s0 < -s_max) {
          const float u1_l = fminf(s1, -s_max);
          sum_dtheta_out += eval_outside_dtheta(s0, u1_l, d);
          H0 += eval_outside_H0(s0, u1_l, h, d);
        }
        if (s1 > s_max) {
          const float u0_r = fmaxf(s0, s_max);
          sum_dtheta_out += eval_outside_dtheta(u0_r, s1, d);
          H0 += eval_outside_H0(u0_r, s1, h, d);
        }
        const float a = fmaxf(s0, -s_max);
        const float b = fminf(s1, s_max);
        if (a < b) {
          any_inside = true;
          const float at = a * inv_eps;
          const float bt = b * inv_eps;
          const float dt = d * inv_eps;
          const float dt2 = dt * dt;
          float d1, d3, d5;
          eval_poly_diffs_5(at, bt, d1, d3, d5);

          sum_N0_in += dt * ((2.F * one_m_zh - dt2) * d1 - d3);

          const float Dt = one_m_zh - dt2;
          const float n1_int = (Dt * Dt) * d1 - 2.F * Dt * d3 + d5;
          N1_vec = N1_vec - nu_hat * (C_N0 * inv_eps2 * n1_int);

          const float pt2 = zh + dt2;
          H0 += (1.5F * inv_eps4) * ((7.F - 5.F * pt2) * d1 - 5.F * d3);
        }
      }

      const float H1 = eval_H1_diff(r0_sq, r1_sq, s0, s1, ctx.eps_length2,
                                    inv_eps2, inv_eps3);
      const Vec3 u_cross_e = nu_hat * (-h) + n_hat * d;
      const Vec3 int_phi_u = (n_hat * h + nu_hat * d) * H0 + e_hat * H1;
      H += SymMat3x3::sym_outer(u_cross_e, int_phi_u) * (0.5F * INV_FOUR_PI);
    }

    const float theta_out =
        any_inside ? sum_dtheta_out : (all_d_pos ? TWO_PI_F : 0.F);
    const float N0 =
        C_N0 * inv_eps3 *
        ((one_m_zh * one_m_zh) * theta_out + sum_N0_in);
    H -= SymMat3x3::outer(n_hat) * (h * N0);
    H -= SymMat3x3::sym_outer(n_hat, N1_vec) * 0.5F;
    return H * g;
  }

  // -------------------------------------------------------------------------
  // Forward: contribution to winding number at query.
  // -------------------------------------------------------------------------
  template <typename Reg = DefaultReg>
  __host__ __device__ __forceinline__ auto
  contributionToQuery(const Vec3 &query, const TriangleContext<Reg> ctx) const
      -> float {
    if constexpr (std::is_same_v<Reg, RegCompactConv>) {
      if (ctx.eps_length > 0.F && aabb_intersects_eps_ball(query, ctx.eps_length) &&
          distance_to2(query) < ctx.eps_length2) {
        return reg_compact_conv_contribution(query, ctx);
      }
      return contributionToQuery<RegSharp>(query, TriangleContext<RegSharp>{});
    } else {
    const Vec3 a = v0 - query;
    const Vec3 b = v1 - query;
    const Vec3 c = v2 - query;

    const float a2 = a.length2() + 1e-20F;
    const float b2 = b.length2() + 1e-20F;
    const float c2 = c.length2() + 1e-20F;

    const float inv_a = regularize_edge<Reg, false>(a2, ctx).inv_r;
    const float inv_b = regularize_edge<Reg, false>(b2, ctx).inv_r;
    const float inv_c = regularize_edge<Reg, false>(c2, ctx).inv_r;

    const Vec3 u = a * inv_a;
    const Vec3 v = b * inv_b;
    const Vec3 w = c * inv_c;

    const float cos_ab = u.dot(v);
    const float cos_ac = u.dot(w);
    const float cos_bc = v.dot(w);

    float P = u.dot(Vec3::cross(v, w));
    float Q = 1.F + cos_ab + cos_ac + cos_bc;
    if (fabsf(Q) < 0.03125F) {
      van_oosterom_PQ_precise_inline(u, v, w, cos_ab, cos_ac, cos_bc,
                                     all_edges_sharp(ctx), P, Q);
    }

    if constexpr (!std::is_same_v<Reg, RegSharp>) {
      if (ctx.inv_eps_length2 > 0.F) {
        const float u = (P * P + Q * Q) * ctx.inv_eps_angle2;
        const float c = ctx.eps_angle * INV_SQRT2 * angular_bump(u);
        P += c;
        Q += c;
      }
    }
    if constexpr (std::is_same_v<Reg, RegSharp>) {
      if (P * P + Q * Q < 1e-24F) {
        return 0.F;
      }
    }
    return atan2f(P, Q) * INV_TWO_PI;
    }
  }

  // -------------------------------------------------------------------------
  // Backward: gradient of contributionToQuery with respect to v0, v1, v2.
  // -------------------------------------------------------------------------
  template <typename Reg = DefaultReg>
  __host__ __device__ __forceinline__ auto
  gradContributionOfQuery(const Vec3 &q, float g,
                          const TriangleContext<Reg> ctx) const
      -> GeometryGradient<Triangle> {
    if constexpr (std::is_same_v<Reg, RegCompactConv>) {
      if (ctx.eps_length > 0.F && aabb_intersects_eps_ball(q, ctx.eps_length) &&
          distance_to2(q) < ctx.eps_length2) {
        return reg_compact_conv_grad_geometry(q, g, ctx);
      }
      return gradContributionOfQuery<RegSharp>(q, g,
                                               TriangleContext<RegSharp>{});
    } else {
    const Vec3 a = v0 - q;
    const Vec3 b = v1 - q;
    const Vec3 c = v2 - q;

    const float a2 = a.length2() + 1e-20F;
    const float b2 = b.length2() + 1e-20F;
    const float c2 = c.length2() + 1e-20F;

    const RegularizedEdge ra = regularize_edge<Reg, true>(a2, ctx);
    const RegularizedEdge rb = regularize_edge<Reg, true>(b2, ctx);
    const RegularizedEdge rc = regularize_edge<Reg, true>(c2, ctx);

    const float inv_a = ra.inv_r;
    const float inv_b = rb.inv_r;
    const float inv_c = rc.inv_r;
    const float a_len = ra.r;
    const float b_len = rb.r;
    const float c_len = rc.r;
    const Vec3 hat_a = a * ra.hat_scale;
    const Vec3 hat_b = b * rb.hat_scale;
    const Vec3 hat_c = c * rc.hat_scale;

    const float b_dot_c = b.dot(c);
    const float c_dot_a = c.dot(a);
    const float a_dot_b = a.dot(b);

    const float cos_ab = a_dot_b * inv_a * inv_b;
    const float cos_ac = c_dot_a * inv_a * inv_c;
    const float cos_bc = b_dot_c * inv_b * inv_c;

    float det_norm = a.dot(Vec3::cross(b, c)) * inv_a * inv_b * inv_c;
    float div_norm = 1.F + cos_ab + cos_ac + cos_bc;
    if (fabsf(div_norm) < 0.03125F) {
      van_oosterom_PQ_precise_inline(a * inv_a, b * inv_b, c * inv_c, cos_ab,
                                     cos_ac, cos_bc, all_edges_sharp(ctx),
                                     det_norm, div_norm);
    }

    const Vec3 dN_dv0 = Vec3::cross(b, c);
    const Vec3 dN_dv1 = Vec3::cross(c, a);
    const Vec3 dN_dv2 = Vec3::cross(a, b);

    const Vec3 dD_dv0 =
        hat_a * (b_len * c_len + b_dot_c) + b * c_len + c * b_len;
    const Vec3 dD_dv1 =
        hat_b * (c_len * a_len + c_dot_a) + c * a_len + a * c_len;
    const Vec3 dD_dv2 =
        hat_c * (a_len * b_len + a_dot_b) + a * b_len + b * a_len;

    const float P = det_norm;
    const float Q = div_norm;
    const float inv_L = inv_a * inv_b * inv_c;

    if constexpr (!std::is_same_v<Reg, RegSharp>) {
      if (ctx.inv_eps_angle2 > 0.F) {
        const float u = (P * P + Q * Q) * ctx.inv_eps_angle2;
        const float w = angular_bump(u);
        const float wp = angular_bump_prime(u);
        const float c = ctx.eps_angle * INV_SQRT2 * w;
        const float alpha = SQRT2 * wp * ctx.inv_eps_angle;
        const float P_reg = P + c;
        const float Q_reg = Q + c;
        const float D_reg = P_reg * P_reg + Q_reg * Q_reg;
        const float QmP = Q - P;
        const float A = Q_reg + alpha * P * QmP;
        const float B = -P_reg + alpha * Q * QmP;
        const float C = QmP * (c - alpha * (P * P + Q * Q));
        const float factor = g * INV_TWO_PI / D_reg;

        // epsilon gradient
        const float sum_hr =
            ra.dr_deps * inv_a + rb.dr_deps * inv_b + rc.dr_deps * inv_c;

        const float P_dot = -P * sum_hr;
        const float Q_dot =
            sum_hr * (1.F - Q) + (a_dot_b * rc.dr_deps + b_dot_c * ra.dr_deps +
                                  c_dot_a * rb.dr_deps) *
                                     inv_L;

        const float D_coeff = (Q - P) * (INV_SQRT2 * w - SQRT2 * wp * u);

        const float eps_grad =
            (ctx.norm_scale * (A * P_dot + B * Q_dot) +
             ctx.d_eps_angle * D_coeff) *
            g * INV_TWO_PI / D_reg;
        return GeometryGradient<Triangle>{
            .geometry =
                Triangle{
                    .v0 = factor * (A * inv_L * dN_dv0 + B * inv_L * dD_dv0 +
                                    C * inv_a * hat_a),
                    .v1 = factor * (A * inv_L * dN_dv1 + B * inv_L * dD_dv1 +
                                    C * inv_b * hat_b),
                    .v2 = factor * (A * inv_L * dN_dv2 + B * inv_L * dD_dv2 +
                                    C * inv_c * hat_c),
                },
            .epsilon = eps_grad,
        };
      }
    }
    // Sharp code path
    const float denom_norm = P * P + Q * Q;
    if (denom_norm < 1e-12F) {
      return GeometryGradient<Triangle>{.geometry =
                                            Triangle{
                                                .v0 = Vec3::zero(),
                                                .v1 = Vec3::zero(),
                                                .v2 = Vec3::zero(),
                                            },
                                        .epsilon = 0.F};
    }
    const float factor = g * INV_TWO_PI * (inv_L / denom_norm);

    return GeometryGradient{
        .geometry =
            Triangle{
                .v0 = (dN_dv0 * Q - dD_dv0 * P) * factor,
                .v1 = (dN_dv1 * Q - dD_dv1 * P) * factor,
                .v2 = (dN_dv2 * Q - dD_dv2 * P) * factor,
            },
        .epsilon = 0.F,
    };
    }
  }

  template <typename Reg = DefaultReg>
  __host__ __device__ __forceinline__ auto
  queryGradContribution(const Vec3 &q, const float g,
                        const TriangleContext<Reg> ctx) const -> Vec3 {
    if constexpr (std::is_same_v<Reg, RegCompactConv>) {
      if (ctx.eps_length > 0.F && aabb_intersects_eps_ball(q, ctx.eps_length) &&
          distance_to2(q) < ctx.eps_length2) {
        return reg_compact_conv_grad_query(q, g, ctx);
      }
      return queryGradContribution<RegSharp>(q, g, TriangleContext<RegSharp>{});
    } else {
    // Returns d(w_T) / dq = -(d(w_T)/dv0 + d(w_T)/dv1 + d(w_T)/dv2).
    const Vec3 a = v0 - q;
    const Vec3 b = v1 - q;
    const Vec3 c = v2 - q;

    const float a2 = a.length2() + 1e-20F;
    const float b2 = b.length2() + 1e-20F;
    const float c2 = c.length2() + 1e-20F;

    const RegularizedEdge ra = regularize_edge<Reg, true>(a2, ctx);
    const RegularizedEdge rb = regularize_edge<Reg, true>(b2, ctx);
    const RegularizedEdge rc = regularize_edge<Reg, true>(c2, ctx);

    const float inv_a = ra.inv_r;
    const float inv_b = rb.inv_r;
    const float inv_c = rc.inv_r;
    const float a_len = ra.r;
    const float b_len = rb.r;
    const float c_len = rc.r;
    const Vec3 hat_a = a * ra.hat_scale;
    const Vec3 hat_b = b * rb.hat_scale;
    const Vec3 hat_c = c * rc.hat_scale;

    const float b_dot_c = b.dot(c);
    const float c_dot_a = c.dot(a);
    const float a_dot_b = a.dot(b);

    const float cos_ab = a_dot_b * inv_a * inv_b;
    const float cos_ac = c_dot_a * inv_a * inv_c;
    const float cos_bc = b_dot_c * inv_b * inv_c;

    const Vec3 sum_dN = Vec3::cross(v1 - v0, v2 - v0);
    float det_norm = a.dot(sum_dN) * inv_a * inv_b * inv_c;
    float div_norm = 1.F + cos_ab + cos_ac + cos_bc;
    if (fabsf(div_norm) < 0.03125F) {
      van_oosterom_PQ_precise_inline(a * inv_a, b * inv_b, c * inv_c, cos_ab,
                                     cos_ac, cos_bc, all_edges_sharp(ctx),
                                     det_norm, div_norm);
    }

    const Vec3 dD_dv0 =
        hat_a * (b_len * c_len + b_dot_c) + b * c_len + c * b_len;
    const Vec3 dD_dv1 =
        hat_b * (c_len * a_len + c_dot_a) + c * a_len + a * c_len;
    const Vec3 dD_dv2 =
        hat_c * (a_len * b_len + a_dot_b) + a * b_len + b * a_len;

    const Vec3 sum_dD = dD_dv0 + dD_dv1 + dD_dv2;

    const float P = det_norm;
    const float Q = div_norm;
    const float inv_L = inv_a * inv_b * inv_c;

    if constexpr (!std::is_same_v<Reg, RegSharp>) {
      if (ctx.inv_eps_angle2 > 0.F) {
        const float u = (P * P + Q * Q) * ctx.inv_eps_angle2;
        const float w = angular_bump(u);
        const float wp = angular_bump_prime(u);
        const float c_bump = ctx.eps_angle * INV_SQRT2 * w;
        const float alpha = SQRT2 * wp * ctx.inv_eps_angle;
        const float P_reg = P + c_bump;
        const float Q_reg = Q + c_bump;
        const float D_reg = P_reg * P_reg + Q_reg * Q_reg;
        const float QmP = Q - P;
        const float A = Q_reg + alpha * P * QmP;
        const float B = -P_reg + alpha * Q * QmP;
        const float C = QmP * (c_bump - alpha * (P * P + Q * Q));
        const float factor = g * INV_TWO_PI / D_reg;

        const Vec3 sum_hat = hat_a * inv_a + hat_b * inv_b + hat_c * inv_c;
        return (A * inv_L * sum_dN + B * inv_L * sum_dD + C * sum_hat) *
               (-factor);
      }
    }
    // Sharp path
    const float denom_norm = P * P + Q * Q;
    if (denom_norm < 1e-12F) {
      return Vec3::zero();
    }
    const float factor = g * INV_TWO_PI * (inv_L / denom_norm);
    return (sum_dN * Q - sum_dD * P) * (-factor);
    }
  }

  // -------------------------------------------------------------------------
  // Hessian of the triangle contribution w.r.t. the query point q
  // (symmetric 3x3, scaled by g).
  //
  // Notation (all w.r.t. q, a = v0-q, b = v1-q, c = v2-q, r_x = regularized
  // |x|):
  //   N = a.(bxc)                 (affine in q:  grad N = -m, Hess N = 0)
  //   D = r_a r_b r_c + (a.b) r_c + (a.c) r_b + (b.c) r_a
  //   L = 1/(r_a r_b r_c),   P = N L,   Q = D L
  //   w = atan2(P + c, Q + c) / 2pi,  c = eps_a/sqrt2 * bump((P^2+Q^2)/eps_a^2)
  //
  //   Hess w = g/(2pi) * [ T_P Hess P + T_Q Hess Q
  //                        + T_PP gP gP^T + T_PQ (gP gQ^T + gQ gP^T)
  //                        + T_QQ gQ gQ^T ]
  //   with T = derivatives of Theta(P,Q) = atan2(P + c, Q + c).
  //
  //   Hess P = P M - L sym(m, Sigma)
  //   Hess Q = L Hess D - L sym(sum_dD, Sigma) + Q M
  //   M      = Sigma Sigma^T + dSigma/dq = Hess(L)/L
  //   Sigma  = sum_k hat_k / r_k = grad_q ln L
  // -------------------------------------------------------------------------
  template <typename Reg = DefaultReg>
  __host__ __device__ __forceinline__ auto
  queryHessianContribution(const Vec3 &q, const float g,
                           const TriangleContext<Reg> ctx) const -> SymMat3x3 {
    if constexpr (std::is_same_v<Reg, RegCompactConv>) {
      if (ctx.eps_length > 0.F && aabb_intersects_eps_ball(q, ctx.eps_length) &&
          distance_to2(q) < ctx.eps_length2) {
        return reg_compact_conv_hessian_query(q, g, ctx);
      }
      return queryHessianContribution<RegSharp>(q, g,
                                                TriangleContext<RegSharp>{});
    } else {
    const Vec3 a = v0 - q;
    const Vec3 b = v1 - q;
    const Vec3 c = v2 - q;

    const float a2 = a.length2() + 1e-20F;
    const float b2 = b.length2() + 1e-20F;
    const float c2 = c.length2() + 1e-20F;

    const RegularizedEdge ra = regularize_edge<Reg, true>(a2, ctx);
    const RegularizedEdge rb = regularize_edge<Reg, true>(b2, ctx);
    const RegularizedEdge rc = regularize_edge<Reg, true>(c2, ctx);

    const float inv_a = ra.inv_r;
    const float inv_b = rb.inv_r;
    const float inv_c = rc.inv_r;
    const float r_a = ra.r;
    const float r_b = rb.r;
    const float r_c = rc.r;
    const Vec3 hat_a = a * ra.hat_scale;
    const Vec3 hat_b = b * rb.hat_scale;
    const Vec3 hat_c = c * rc.hat_scale;

    const float a_dot_b = a.dot(b);
    const float b_dot_c = b.dot(c);
    const float c_dot_a = c.dot(a);

    const float cos_ab = a_dot_b * inv_a * inv_b;
    const float cos_ac = c_dot_a * inv_a * inv_c;
    const float cos_bc = b_dot_c * inv_b * inv_c;

    // m = sum_dN = bxc + cxa + axb = (v1-v0)x(v2-v0): independent of q, and
    // better conditioned in float than summing the three cross products.
    const Vec3 m = Vec3::cross(v1 - v0, v2 - v0);
    const float L = inv_a * inv_b * inv_c;
    float P = a.dot(m) * L;
    float Q = 1.F + cos_ab + cos_ac + cos_bc;
    if (fabsf(Q) < 0.03125F) {
      van_oosterom_PQ_precise_inline(a * inv_a, b * inv_b, c * inv_c, cos_ab,
                                     cos_ac, cos_bc, all_edges_sharp(ctx), P,
                                     Q);
    }

    const float T_bc = r_b * r_c + b_dot_c;
    const float T_ca = r_c * r_a + c_dot_a;
    const float T_ab = r_a * r_b + a_dot_b;
    const Vec3 sD = hat_a * T_bc + b * r_c + c * r_b + hat_b * T_ca + c * r_a +
                    a * r_c + hat_c * T_ab + a * r_b + b * r_a;
    const Vec3 Sigma = hat_a * inv_a + hat_b * inv_b + hat_c * inv_c;

    // grad_q P, grad_q Q
    const Vec3 gP = Sigma * P - m * L;
    const Vec3 gQ = Sigma * Q - sD * L;

    // ---- Derivatives of Theta(P, Q) --------------------------------------
    float t_P;
    float t_Q;
    float t_PP;
    float t_PQ;
    float t_QQ;
    bool regularized = false;
    if constexpr (!std::is_same_v<Reg, RegSharp>) {
      regularized = ctx.inv_eps_angle2 > 0.F;
    }

    if (regularized) {
      float eps_angle = 0.F;
      float inv_eps_angle = 0.F;
      float inv_eps_angle2 = 0.F;
      if constexpr (!std::is_same_v<Reg, RegSharp>) {
        eps_angle = ctx.eps_angle;
        inv_eps_angle = ctx.inv_eps_angle;
        inv_eps_angle2 = ctx.inv_eps_angle2;
      }
      const float u = (P * P + Q * Q) * inv_eps_angle2;
      const float w = angular_bump(u);
      const float wp = angular_bump_prime(u);
      const float wpp = angular_bump_prime2(u);

      const float c_bump = eps_angle * INV_SQRT2 * w;
      const float alpha = SQRT2 * wp * inv_eps_angle; // dc/dz = alpha z
      const float beta = 2.F * SQRT2 * wpp * inv_eps_angle *
                         inv_eps_angle2; // d(alpha)/dz = beta z

      const float P_reg = P + c_bump;
      const float Q_reg = Q + c_bump;
      const float inv_D = 1.F / (P_reg * P_reg + Q_reg * Q_reg);
      const float inv_D2 = inv_D * inv_D;
      const float QmP = Q - P;

      t_P = (Q_reg + alpha * P * QmP) * inv_D;
      t_Q = (-P_reg + alpha * Q * QmP) * inv_D;

      // Hessian of atan2(y = P_reg, x = Q_reg) in (P_reg, Q_reg)
      const float h_PP = -2.F * P_reg * Q_reg * inv_D2;
      const float h_PQ = (P_reg * P_reg - Q_reg * Q_reg) * inv_D2;
      const float h_QQ = 2.F * P_reg * Q_reg * inv_D2;

      // Jacobian of (P_reg, Q_reg) w.r.t. (P, Q): I + alpha * [1 1]^T [P Q]
      const float j00 = 1.F + alpha * P;
      const float j01 = alpha * Q;
      const float j10 = alpha * P;
      const float j11 = 1.F + alpha * Q;
      const float hj00 = h_PP * j00 + h_PQ * j10;
      const float hj01 = h_PP * j01 + h_PQ * j11;
      const float hj10 = h_PQ * j00 + h_QQ * j10;
      const float hj11 = h_PQ * j01 + h_QQ * j11;

      // J^T H J + (Q-P)/D_reg * d2c/dz2,   d2c/dz2 = alpha I + beta z z^T
      const float kc = QmP * inv_D;
      t_PP = j00 * hj00 + j10 * hj10 + kc * (alpha + beta * P * P);
      t_PQ = j00 * hj01 + j10 * hj11 + kc * (beta * P * Q);
      t_QQ = j01 * hj01 + j11 * hj11 + kc * (alpha + beta * Q * Q);
    } else {
      const float denom = P * P + Q * Q;
      if (denom < 1e-12F) {
        return SymMat3x3::zero();
      }
      const float inv_D = 1.F / denom;
      const float inv_D2 = inv_D * inv_D;
      t_P = Q * inv_D;
      t_Q = -P * inv_D;
      t_PP = -2.F * P * Q * inv_D2;
      t_PQ = (P * P - Q * Q) * inv_D2;
      t_QQ = 2.F * P * Q * inv_D2;
    }

    // ---- Assemble ---------------------------------------------------------
    // Hess w * 2pi/g = w_M * M + L t_Q Hess D - L sym(t_P m + t_Q sD, Sigma)
    //                  + t_PP gP gP^T + t_PQ sym(gP, gQ) + t_QQ gQ gQ^T
    // with w_M = t_P P + t_Q Q.
    const float w_M = t_P * P + t_Q * Q;
    const float LtQ = L * t_Q;

    // Hess_a r_x = hs_x I + k_x x x^T
    const float hs_a = ra.hat_scale;
    const float hs_b = rb.hat_scale;
    const float hs_c = rc.hat_scale;
    const float k_a = ra.hess_scale;
    const float k_b = rb.hess_scale;
    const float k_c = rc.hess_scale;

    // Identity part: M has -sum hs_k/r_k, Hess D has sum T_k hs_k + 2 sum r_k
    const float id_M = -(hs_a * inv_a + hs_b * inv_b + hs_c * inv_c);
    const float id_D =
        T_bc * hs_a + T_ca * hs_b + T_ab * hs_c + 2.F * (r_a + r_b + r_c);
    SymMat3x3 H = SymMat3x3::identity() * (w_M * id_M + LtQ * id_D);

    // x x^T parts (M: -(k/r - hs^2/r^2);  Hess D: T_k * k_k)
    H += SymMat3x3::outer(a) *
         (w_M * (hs_a * hs_a * inv_a * inv_a - k_a * inv_a) + LtQ * T_bc * k_a);
    H += SymMat3x3::outer(b) *
         (w_M * (hs_b * hs_b * inv_b * inv_b - k_b * inv_b) + LtQ * T_ca * k_b);
    H += SymMat3x3::outer(c) *
         (w_M * (hs_c * hs_c * inv_c * inv_c - k_c * inv_c) + LtQ * T_ab * k_c);

    // Sigma Sigma^T from M
    H += SymMat3x3::outer(Sigma) * w_M;

    // Mixed terms of Hess D
    H += SymMat3x3::sym_outer(hat_a, hat_b) * (LtQ * r_c);
    H += SymMat3x3::sym_outer(hat_a, hat_c) * (LtQ * r_b);
    H += SymMat3x3::sym_outer(hat_b, hat_c) * (LtQ * r_a);
    H += SymMat3x3::sym_outer(hat_a, b + c) * LtQ;
    H += SymMat3x3::sym_outer(hat_b, a + c) * LtQ;
    H += SymMat3x3::sym_outer(hat_c, a + b) * LtQ;

    // -L sym(t_P m + t_Q sD, Sigma)
    H -= SymMat3x3::sym_outer(m * t_P + sD * t_Q, Sigma) * L;

    // Chain-rule second-order terms
    H += SymMat3x3::outer(gP) * t_PP;
    H += SymMat3x3::sym_outer(gP, gQ) * t_PQ;
    H += SymMat3x3::outer(gQ) * t_QQ;

    return H * (g * INV_TWO_PI);
    }
  }

  __host__ __device__ __forceinline__ auto sqrt_area_norm() const -> float {
    return sqrtf(0.5F * Vec3::cross(v1 - v0, v2 - v0).length());
  }

  __host__ __device__ __forceinline__ auto
  resolve_context(uint32_t prim_idx, const Context &scalar_ctx,
                  const PerPrimEpsConfig &cfg) const -> Context {
    if (cfg.prim_eps != nullptr) {
      return Context::make(cfg.prim_eps[prim_idx], scalar_ctx.norm_scale);
    }
    if (cfg.area_scale > 0.F) {
      const float eps_len = cfg.area_scale * sqrt_area_norm();
      const float eps_world =
          (scalar_ctx.norm_scale > 0.F) ? (eps_len / scalar_ctx.norm_scale)
                                        : eps_len;
      return Context::make(eps_world, scalar_ctx.norm_scale);
    }
    return scalar_ctx;
  }

  // Exact chain rule for eps_i = area_scale * sqrt(area(T_i)):
  // adds d(eps_i)/d(v_k) * grad_eps_world into grad_geom_norm and converts
  // grad_eps_world into dL/d(area_scale) contribution for this triangle.
  __host__ __device__ __forceinline__ auto
  apply_area_scale_chain_rule(Triangle &grad_geom_norm, float &grad_eps_world,
                              float area_scale, float norm_scale) const
      -> void {
    const Vec3 m = Vec3::cross(v1 - v0, v2 - v0);
    const float m2 = m.length2();
    if (m2 > 1e-24F && norm_scale > 0.F) {
      const float sqrt_area = sqrtf(0.5F * sqrtf(m2));
      const float factor =
          (grad_eps_world / norm_scale) * (0.5F * area_scale * sqrt_area / m2);
      const Vec3 w = m * factor;
      grad_geom_norm.v0 += Vec3::cross(v1 - v2, w);
      grad_geom_norm.v1 += Vec3::cross(v2 - v0, w);
      grad_geom_norm.v2 += Vec3::cross(v0 - v1, w);
      grad_eps_world = grad_eps_world * (sqrt_area / norm_scale);
    } else {
      grad_eps_world = 0.F;
    }
  }

  [[nodiscard]] auto dump() const -> std::string {
    return std::format("v0:({:.2f}, {:.2f}, {:.2f}) | v1:({:.2f}, {:.2f}, "
                       "{:.2f}) | v2:({:.2f}, {:.2f}, {:.2f})",
                       v0.x, v0.y, v0.z, v1.x, v1.y, v1.z, v2.x, v2.y, v2.z);
  }
};

// =============================================================================
// PointNormal
// =============================================================================
struct PointNormal {
  using Context = PointNormalContext;

  Vec3 p;
  Vec3 n;

  __host__ __device__ __forceinline__ auto
  operator+(const PointNormal &other) const -> PointNormal {
    return PointNormal{.p = p + other.p, .n = n + other.n};
  }
  __host__ __device__ __forceinline__ auto
  operator-(const PointNormal &other) const -> PointNormal {
    return PointNormal{.p = p - other.p, .n = n - other.n};
  }
  __host__ __device__ __forceinline__ auto operator+=(const PointNormal &other)
      -> PointNormal & {
    p += other.p;
    n += other.n;
    return *this;
  }
  // IEEE-correct, fast-math-immune elementwise operations. Use these
  // instead of + / - in hot accumulation loops where -use_fast_math
  // would otherwise destroy numerical robustness.
  __host__ __device__ __forceinline__ auto ieee_add(const PointNormal &o) const
      -> PointNormal {
    return {
        .p =
            {
                .x = ::ieee_add(p.x, o.p.x),
                .y = ::ieee_add(p.y, o.p.y),
                .z = ::ieee_add(p.z, o.p.z),
            },
        .n =
            {
                .x = ::ieee_add(n.x, o.n.x),
                .y = ::ieee_add(n.y, o.n.y),
                .z = ::ieee_add(n.z, o.n.z),
            },
    };
  }

  __host__ __device__ __forceinline__ auto ieee_sub(const PointNormal &o) const
      -> PointNormal {
    return {
        .p =
            {
                .x = ::ieee_sub(p.x, o.p.x),
                .y = ::ieee_sub(p.y, o.p.y),
                .z = ::ieee_sub(p.z, o.p.z),
            },
        .n =
            {
                .x = ::ieee_sub(n.x, o.n.x),
                .y = ::ieee_sub(n.y, o.n.y),
                .z = ::ieee_sub(n.z, o.n.z),
            },
    };
  }

  __host__ __device__ __forceinline__ static auto
  load(const SoAView<PointNormal> &view, uint32_t idx, uint32_t count)
      -> PointNormal;

  __host__ __device__ __forceinline__ auto get_weight() const -> float {
    return 1.0F;
  }
  __host__ __device__ __forceinline__ auto
  max_distance_to(const Vec3 &pos) const -> float {
    return (p - pos).length();
  }

  __host__ __device__ __forceinline__ auto get_bounds() const -> SceneBounds;
  __host__ __device__ __forceinline__ auto get_aabb() const -> AABB;
  __host__ __device__ __forceinline__ auto centroid() const -> Vec3;
  __host__ __device__ __forceinline__ auto get_scaled_normal() const -> Vec3;
  __host__ __device__ __forceinline__ auto
  get_taylor_terms(const Vec3 &p_center, bool is_active, Vec3 &zero_order,
                   Mat3x3 &first_order, Tensor3_compressed &second_order) const
      -> void;

  __host__ __device__ __forceinline__ auto
  contributionToQuery(const Vec3 &query, const PointNormalContext ctx) const
      -> float {
    const Vec3 d = p - query;
    const float dist2 = d.length2();

#ifdef __CUDA_ARCH__
    const float inv_distance = rsqrtf(dist2 + 1e-20F);
#else
    const float inv_distance = 1.F / sqrtf(dist2 + 1e-20F);
#endif
    const float inv_dist2 = inv_distance * inv_distance;
    const float inv_dist3 = inv_dist2 * inv_distance;

    const float distance = dist2 * inv_distance;
    const float t = distance * ctx.inv_eps_length;

    float s_over_dist3;
    if (ctx.inv_eps_length <= 0.F) {
      s_over_dist3 = inv_dist3;
    } else if (ctx.kernel == DipoleKernel::Compact) {
      const float inv_eps2 = ctx.inv_eps_length * ctx.inv_eps_length;
      const float u = dist2 * inv_eps2;
      if (u < 1.F) {
        const float inv_eps3 = inv_eps2 * ctx.inv_eps_length;
        // S_K(t)/t^3 = 35/8 - 21/4 u + 15/8 u^2 (exact dyadic FP32 constants).
        s_over_dist3 = inv_eps3 * (4.375F + u * (-5.25F + 1.875F * u));
      } else {
        s_over_dist3 = inv_dist3;
      }
    } else if (t < 0.1F) {
      const float inv_eps2 = ctx.inv_eps_length * ctx.inv_eps_length;
      const float t2 = dist2 * inv_eps2;
      s_over_dist3 = FOUR_OVER_3SQRT_PI * (inv_eps2 * ctx.inv_eps_length) *
                     (1.F + t2 * (-0.6F + (3.F / 14.F) * t2));
    } else if (t < 4.F) {
      s_over_dist3 = S_regularization(t) * inv_dist3;
    } else {
      s_over_dist3 = inv_dist3;
    }
    return n.dot(d) * INV_FOUR_PI * s_over_dist3;
  }

  __host__ __device__ __forceinline__ auto
  gradContributionOfQuery(const Vec3 &q, const float g,
                          const PointNormalContext ctx) const
      -> GeometryGradient<PointNormal> {
    const Vec3 d = p - q;
    const float dist2 = d.x * d.x + d.y * d.y + d.z * d.z;

#ifdef __CUDA_ARCH__
    const float inv_dist = rsqrtf(dist2 + 1e-20F);
#else
    const float inv_dist = 1.F / sqrtf(dist2 + 1e-20F);
#endif
    const float inv_dist2 = inv_dist * inv_dist;
    const float inv_dist3 = inv_dist2 * inv_dist;

    const float distance = dist2 * inv_dist;
    const float t = distance * ctx.inv_eps_length;
    const float n_dot_d = n.x * d.x + n.y * d.y + n.z * d.z;

    float scale_n;
    float scale_d;
    float eps_grad;

    if (ctx.inv_eps_length <= 0.F) {
      const float g_denum = INV_FOUR_PI * inv_dist3;
      scale_n = g * g_denum;
      scale_d = g * n_dot_d * inv_dist2 * (-3.F * g_denum);
      eps_grad = 0.F;
    } else if (ctx.kernel == DipoleKernel::Compact) {
      const float inv_eps2 = ctx.inv_eps_length * ctx.inv_eps_length;
      const float u = dist2 * inv_eps2;
      if (u < 1.F) {
        const float inv_eps3 = inv_eps2 * ctx.inv_eps_length;
        const float inv_eps5 = inv_eps3 * inv_eps2;
        const float psi = inv_eps3 * (4.375F + u * (-5.25F + 1.875F * u));
        const float one_m_u = 1.F - u;
        scale_n = g * INV_FOUR_PI * psi;
        scale_d = g * n_dot_d * INV_FOUR_PI * inv_eps5 * (-10.5F + 7.5F * u);
        eps_grad = -g * n_dot_d * INV_FOUR_PI * 13.125F * inv_eps3 *
                   ctx.inv_eps_world * one_m_u * one_m_u;
      } else {
        const float g_denum = INV_FOUR_PI * inv_dist3;
        scale_n = g * g_denum;
        scale_d = g * n_dot_d * inv_dist2 * (-3.F * g_denum);
        eps_grad = 0.F;
      }
    } else if (t < 0.1F) {
      // Near field: S(t)/t^3 = c0 * (1 - 3/5 t^2 + 3/14 t^4 + O(t^6))
      const float inv_eps2 = ctx.inv_eps_length * ctx.inv_eps_length;
      const float t2 = dist2 * inv_eps2;
      const float poly = 1.F + t2 * (-0.6F + (3.F / 14.F) * t2);
      const float exp_poly = 1.F + t2 * (-1.F + 0.5F * t2);
      scale_n = g * ctx.near_field_g_denum * poly;
      scale_d = g * n_dot_d * ctx.near_field_g_denum * inv_eps2 *
                (-1.2F + (6.F / 7.F) * t2);
      eps_grad = -ctx.reg_term_const * ctx.inv_eps_world * g * n_dot_d *
                 exp_poly;
    } else if (t < 4.F) {
      // Mid field:
      const float s_over_dist3 = S_regularization(t) * inv_dist3;
      const float t2 = t * t;
#ifdef __CUDA_ARCH__
      const float exp_t2 = __expf(-t2);
#else
      const float exp_t2 = expf(-t2);
#endif
      const float reg_term = exp_t2 * ctx.reg_term_const;
      const float g_denum = INV_FOUR_PI * s_over_dist3;

      scale_n = g * g_denum;
      scale_d = g * n_dot_d * inv_dist2 * (reg_term - 3.F * g_denum);

      constexpr float FOUR_OVER_SQRT_PI = 2.2567583341910251F;
      eps_grad = -FOUR_OVER_SQRT_PI * t * t * t * exp_t2 * ctx.inv_eps_world *
                 g * n_dot_d * INV_FOUR_PI * inv_dist3;

    } else {
      // Far field:
      const float g_denum = INV_FOUR_PI * inv_dist3;
      scale_n = g * g_denum;
      scale_d = g * n_dot_d * inv_dist2 * (-3.F * g_denum);
      eps_grad = 0.F;
    }

    return GeometryGradient<PointNormal>{
        .geometry = PointNormal{.p =
                                    Vec3{
                                        .x = scale_n * n.x + scale_d * d.x,
                                        .y = scale_n * n.y + scale_d * d.y,
                                        .z = scale_n * n.z + scale_d * d.z,
                                    },
                                .n =
                                    Vec3{
                                        .x = scale_n * d.x,
                                        .y = scale_n * d.y,
                                        .z = scale_n * d.z,
                                    }},
        .epsilon = eps_grad,
    };
  }

  __host__ __device__ __forceinline__ auto
  queryGradContribution(const Vec3 &q, const float g,
                        const PointNormalContext ctx) const -> Vec3 {
    // Returns d(w_i) / dq = -d(w_i)/dp_i.
    const Vec3 d = p - q;
    const float dist2 = d.x * d.x + d.y * d.y + d.z * d.z;

#ifdef __CUDA_ARCH__
    const float inv_dist = rsqrtf(dist2 + 1e-20F);
#else
    const float inv_dist = 1.F / sqrtf(dist2 + 1e-20F);
#endif
    const float inv_dist2 = inv_dist * inv_dist;
    const float inv_dist3 = inv_dist2 * inv_dist;

    const float distance = dist2 * inv_dist;
    const float t = distance * ctx.inv_eps_length;
    const float n_dot_d = n.x * d.x + n.y * d.y + n.z * d.z;

    float scale_n;
    float scale_d;
    if (ctx.inv_eps_length <= 0.F) {
      const float g_denum = INV_FOUR_PI * inv_dist3;
      scale_n = g * g_denum;
      scale_d = g * n_dot_d * inv_dist2 * (-3.F * g_denum);
    } else if (ctx.kernel == DipoleKernel::Compact) {
      const float inv_eps2 = ctx.inv_eps_length * ctx.inv_eps_length;
      const float u = dist2 * inv_eps2;
      if (u < 1.F) {
        const float inv_eps3 = inv_eps2 * ctx.inv_eps_length;
        const float inv_eps5 = inv_eps3 * inv_eps2;
        const float psi = inv_eps3 * (4.375F + u * (-5.25F + 1.875F * u));
        scale_n = g * INV_FOUR_PI * psi;
        scale_d = g * n_dot_d * INV_FOUR_PI * inv_eps5 * (-10.5F + 7.5F * u);
      } else {
        const float g_denum = INV_FOUR_PI * inv_dist3;
        scale_n = g * g_denum;
        scale_d = g * n_dot_d * inv_dist2 * (-3.F * g_denum);
      }
    } else if (t < 0.1F) {
      const float inv_eps2 = ctx.inv_eps_length * ctx.inv_eps_length;
      const float t2 = dist2 * inv_eps2;
      const float poly = 1.F + t2 * (-0.6F + (3.F / 14.F) * t2);
      scale_n = g * ctx.near_field_g_denum * poly;
      scale_d = g * n_dot_d * ctx.near_field_g_denum * inv_eps2 *
                (-1.2F + (6.F / 7.F) * t2);
    } else if (t < 4.F) {
      const float s_over_dist3 = S_regularization(t) * inv_dist3;
      const float t2 = t * t;
#ifdef __CUDA_ARCH__
      const float exp_t2 = __expf(-t2);
#else
      const float exp_t2 = expf(-t2);
#endif
      const float reg_term = exp_t2 * ctx.reg_term_const;
      const float g_denum = INV_FOUR_PI * s_over_dist3;
      scale_n = g * g_denum;
      scale_d = g * n_dot_d * inv_dist2 * (reg_term - 3.F * g_denum);
    } else {
      const float g_denum = INV_FOUR_PI * inv_dist3;
      scale_n = g * g_denum;
      scale_d = g * n_dot_d * inv_dist2 * (-3.F * g_denum);
    }

    // dw/dp = scale_n * n + scale_d * d, and dw/dq = -dw/dp.
    return Vec3{
        .x = -(scale_n * n.x + scale_d * d.x),
        .y = -(scale_n * n.y + scale_d * d.y),
        .z = -(scale_n * n.z + scale_d * d.z),
    };
  }

  // Hessian of w_i(q) w.r.t. q, scaled by g.
  // w = 1/(4 pi) (n.d) f(r),  d = p - q,  f(r) = S(r/eps)/r^3.
  //   Hess_q w = 1/(4 pi) [ A (n d^T + d n^T) + s (A I + C/r^2 d d^T) ]
  // with s = n.d, A = f'(r)/r, C = f''(r) - f'(r)/r.
  __host__ __device__ __forceinline__ auto
  queryHessianContribution(const Vec3 &q, const float g,
                           const PointNormalContext ctx) const -> SymMat3x3 {
    const Vec3 d = p - q;
    const float dist2 = d.x * d.x + d.y * d.y + d.z * d.z;

#ifdef __CUDA_ARCH__
    const float inv_dist = rsqrtf(dist2 + 1e-20F);
#else
    const float inv_dist = 1.F / sqrtf(dist2 + 1e-20F);
#endif
    const float inv_dist2 = inv_dist * inv_dist;
    const float inv_dist5 = inv_dist2 * inv_dist2 * inv_dist;

    const float distance = dist2 * inv_dist;
    const float t = distance * ctx.inv_eps_length;
    const float s = n.x * d.x + n.y * d.y + n.z * d.z;

    float A;         // f'(r) / r
    float C_over_r2; // (f''(r) - f'(r)/r) / r^2

    if (ctx.inv_eps_length <= 0.F) {
      A = -3.F * inv_dist5;
      C_over_r2 = 15.F * inv_dist5 * inv_dist2;
    } else if (ctx.kernel == DipoleKernel::Compact) {
      const float inv_eps2 = ctx.inv_eps_length * ctx.inv_eps_length;
      const float u = dist2 * inv_eps2;
      if (u < 1.F) {
        const float inv_eps5 = inv_eps2 * inv_eps2 * ctx.inv_eps_length;
        const float inv_eps7 = inv_eps5 * inv_eps2;
        A = inv_eps5 * (-10.5F + 7.5F * u);
        C_over_r2 = 15.F * inv_eps7;
      } else {
        A = -3.F * inv_dist5;
        C_over_r2 = 15.F * inv_dist5 * inv_dist2;
      }
    } else if (t >= 4.F) {
      A = -3.F * inv_dist5;
      C_over_r2 = 15.F * inv_dist5 * inv_dist2;
    } else if (t < 0.1F) {
      const float inv_eps2 = ctx.inv_eps_length * ctx.inv_eps_length;
      const float t2 = dist2 * inv_eps2;
      const float inv_eps5 = inv_eps2 * inv_eps2 * ctx.inv_eps_length;
      const float inv_eps7 = inv_eps5 * inv_eps2;
      A = (FOUR_OVER_3SQRT_PI * inv_eps5) *
          (-1.2F + t2 * ((6.F / 7.F) - (1.F / 3.F) * t2));
      C_over_r2 = (FOUR_OVER_3SQRT_PI * inv_eps7) *
                  ((12.F / 7.F) - (4.F / 3.F) * t2);
    } else {
      const float S_t = S_regularization(t);
      const float t2 = t * t;
#ifdef __CUDA_ARCH__
      const float beta = __expf(-t2);
#else
      const float beta = expf(-t2);
#endif
      constexpr float C1 = 2.2567583341910251F; // 4/sqrt(pi)
      const float t3 = t2 * t;
      const float t5 = t3 * t2;
      A = (C1 * t3 * beta - 3.F * S_t) * inv_dist5;
      const float C =
          (-2.F * C1 * t5 * beta - 5.F * C1 * t3 * beta + 15.F * S_t) *
          inv_dist5;
      C_over_r2 = C * inv_dist2;
    }

    const float pref = g * INV_FOUR_PI;
    const float t_xy = pref * A;
    const float t_ij = pref * s * C_over_r2;

    SymMat3x3 H = SymMat3x3::sym_outer(d, n) * t_xy;
    H += SymMat3x3::identity() * (t_xy * s);
    H += SymMat3x3::outer(d) * t_ij;
    return H;
  }

  __host__ __device__ __forceinline__ auto sqrt_area_norm() const -> float {
    return sqrtf(fmaxf(0.F, n.length()));
  }

  __host__ __device__ __forceinline__ auto
  resolve_context(uint32_t prim_idx, const Context &scalar_ctx,
                  const PerPrimEpsConfig &cfg) const -> Context {
    if (cfg.prim_eps != nullptr) {
      return Context::make(cfg.prim_eps[prim_idx], scalar_ctx.norm_scale,
                           scalar_ctx.kernel);
    }
    if (cfg.area_scale > 0.F) {
      const float eps_len = cfg.area_scale * sqrt_area_norm();
      const float eps_world =
          (scalar_ctx.norm_scale > 0.F) ? (eps_len / scalar_ctx.norm_scale)
                                        : eps_len;
      return Context::make(eps_world, scalar_ctx.norm_scale, scalar_ctx.kernel);
    }
    return scalar_ctx;
  }

  // Exact chain rule for eps_i = area_scale * sqrt(|n_i|):
  // adds d(eps_i)/d(n_i) * grad_eps_world into grad_geom_norm.n and converts
  // grad_eps_world into dL/d(area_scale) contribution for this point.
  __host__ __device__ __forceinline__ auto
  apply_area_scale_chain_rule(PointNormal &grad_geom_norm,
                              float &grad_eps_world, float area_scale,
                              float norm_scale) const -> void {
    const float n2 = n.length2();
    if (n2 > 1e-24F && norm_scale > 0.F) {
      const float n_len = sqrtf(n2);
      const float sqrt_area = sqrtf(n_len);
      const float factor =
          (grad_eps_world / norm_scale) * (0.5F * area_scale * sqrt_area / n2);
      grad_geom_norm.n += n * factor;
      grad_eps_world = grad_eps_world * (sqrt_area / norm_scale);
    } else {
      grad_eps_world = 0.F;
    }
  }

  [[nodiscard]] auto dump() const -> std::string {
    return std::format(
        "Pos:({:.2f}, {:.2f}, {:.2f}) | Norm:({:.2f}, {:.2f}, {:.2f})", p.x,
        p.y, p.z, n.x, n.y, n.z);
  }
};

// =============================================================================
// Triangle / PointNormal load and taylor-term implementations
// =============================================================================
__host__ __device__ __forceinline__ auto
Triangle::load(const SoAView<Triangle> &view, uint32_t idx, uint32_t count)
    -> Triangle {
  if (idx < count) {
    return {.v0 =
                Vec3{
                    .x = view.base_ptr[0 * view.stride + idx],
                    .y = view.base_ptr[1 * view.stride + idx],
                    .z = view.base_ptr[2 * view.stride + idx],
                },
            .v1 =
                Vec3{
                    .x = view.base_ptr[3 * view.stride + idx],
                    .y = view.base_ptr[4 * view.stride + idx],
                    .z = view.base_ptr[5 * view.stride + idx],
                },
            .v2 = Vec3{
                .x = view.base_ptr[6 * view.stride + idx],
                .y = view.base_ptr[7 * view.stride + idx],
                .z = view.base_ptr[8 * view.stride + idx],
            }};
  }
  return {
      .v0 = {.x = 1e38F, .y = 1e38F, .z = 1e38F},
      .v1 = {.x = 1e38F, .y = 1e38F, .z = 1e38F},
      .v2 = {.x = 1e38F, .y = 1e38F, .z = 1e38F},
  };
}

__host__ __device__ __forceinline__ auto Triangle::get_scaled_normal() const
    -> Vec3 {
  return Vec3::cross(v1 - v0, v2 - v0) * 0.5F;
}

__host__ __device__ __forceinline__ auto
PointNormal::load(const SoAView<PointNormal> &view, uint32_t idx,
                  uint32_t count) -> PointNormal {
  if (idx < count) {
    return {
        .p =
            Vec3{
                .x = view.base_ptr[0 * view.stride + idx],
                .y = view.base_ptr[1 * view.stride + idx],
                .z = view.base_ptr[2 * view.stride + idx],
            },
        .n =
            Vec3{
                .x = view.base_ptr[3 * view.stride + idx],
                .y = view.base_ptr[4 * view.stride + idx],
                .z = view.base_ptr[5 * view.stride + idx],
            },
    };
  }
  return {
      .p =
          {
              .x = 1e38F,
              .y = 1e38F,
              .z = 1e38F,
          },
      .n =
          {
              .x = 0.F,
              .y = 0.F,
              .z = 0.F,
          },
  };
}

__host__ __device__ __forceinline__ auto PointNormal::get_bounds() const
    -> SceneBounds {
  return p.get_bounds();
}
__host__ __device__ __forceinline__ auto PointNormal::get_aabb() const -> AABB {
  return p.get_aabb();
}
__host__ __device__ __forceinline__ auto PointNormal::centroid() const -> Vec3 {
  return p;
}
__host__ __device__ __forceinline__ auto PointNormal::get_scaled_normal() const
    -> Vec3 {
  return n;
}

__host__ __device__ __forceinline__ auto
Triangle::get_taylor_terms(const Vec3 &p_center, bool is_active,
                           Vec3 &zero_order, Mat3x3 &first_order,
                           Tensor3_compressed &second_order) const -> void {
  if (is_active) {
    const Vec3 n = get_scaled_normal();
    const Vec3 d = centroid() - p_center;

    Vec3 m_ij = ((v0 + v1) * 0.5F) - p_center;
    Vec3 m_jk = ((v1 + v2) * 0.5F) - p_center;
    Vec3 m_ki = ((v2 + v0) * 0.5F) - p_center;

    auto outer_sym = [](const Vec3 &v) -> SymMat3x3 {
      return {v.x * v.x, v.x * v.y, v.x * v.z, v.y * v.y, v.y * v.z, v.z * v.z};
    };

    constexpr float one_over_three = 1.F / 3.F;
    const SymMat3x3 Ct = {
        (outer_sym(m_ij) + outer_sym(m_jk) + outer_sym(m_ki)) * one_over_three,
    };

    zero_order = n;
    first_order = d.outer_product(n);

    second_order.data[0] = 0.5F * Ct.data[0] * n.x;
    second_order.data[1] = 0.5F * Ct.data[0] * n.y;
    second_order.data[2] = 0.5F * Ct.data[0] * n.z;
    second_order.data[3] = 0.5F * Ct.data[1] * n.x;
    second_order.data[4] = 0.5F * Ct.data[1] * n.y;
    second_order.data[5] = 0.5F * Ct.data[1] * n.z;
    second_order.data[6] = 0.5F * Ct.data[2] * n.x;
    second_order.data[7] = 0.5F * Ct.data[2] * n.y;
    second_order.data[8] = 0.5F * Ct.data[2] * n.z;
    second_order.data[9] = 0.5F * Ct.data[3] * n.x;
    second_order.data[10] = 0.5F * Ct.data[3] * n.y;
    second_order.data[11] = 0.5F * Ct.data[3] * n.z;
    second_order.data[12] = 0.5F * Ct.data[4] * n.x;
    second_order.data[13] = 0.5F * Ct.data[4] * n.y;
    second_order.data[14] = 0.5F * Ct.data[4] * n.z;
    second_order.data[15] = 0.5F * Ct.data[5] * n.x;
    second_order.data[16] = 0.5F * Ct.data[5] * n.y;
    second_order.data[17] = 0.5F * Ct.data[5] * n.z;
  } else {
    zero_order = Vec3{.x = 0.F, .y = 0.F, .z = 0.F};
    first_order = Mat3x3::zero();
    for (int i = 0; i < 18; ++i) {
      second_order.data[i] = 0.F;
    }
  }
}

__host__ __device__ __forceinline__ auto
PointNormal::get_taylor_terms(const Vec3 &p_center, bool is_active,
                              Vec3 &zero_order, Mat3x3 &first_order,
                              Tensor3_compressed &second_order) const -> void {
  if (is_active) {
    Vec3 n = get_scaled_normal();
    zero_order = n;

    Vec3 r = p - p_center;
    first_order = r.outer_product(n);

    SymMat3x3 Ct = {r.x * r.x, r.x * r.y, r.x * r.z,
                    r.y * r.y, r.y * r.z, r.z * r.z};

    second_order.data[0] = 0.5F * Ct.data[0] * n.x;
    second_order.data[1] = 0.5F * Ct.data[0] * n.y;
    second_order.data[2] = 0.5F * Ct.data[0] * n.z;
    second_order.data[3] = 0.5F * Ct.data[1] * n.x;
    second_order.data[4] = 0.5F * Ct.data[1] * n.y;
    second_order.data[5] = 0.5F * Ct.data[1] * n.z;
    second_order.data[6] = 0.5F * Ct.data[2] * n.x;
    second_order.data[7] = 0.5F * Ct.data[2] * n.y;
    second_order.data[8] = 0.5F * Ct.data[2] * n.z;
    second_order.data[9] = 0.5F * Ct.data[3] * n.x;
    second_order.data[10] = 0.5F * Ct.data[3] * n.y;
    second_order.data[11] = 0.5F * Ct.data[3] * n.z;
    second_order.data[12] = 0.5F * Ct.data[4] * n.x;
    second_order.data[13] = 0.5F * Ct.data[4] * n.y;
    second_order.data[14] = 0.5F * Ct.data[4] * n.z;
    second_order.data[15] = 0.5F * Ct.data[5] * n.x;
    second_order.data[16] = 0.5F * Ct.data[5] * n.y;
    second_order.data[17] = 0.5F * Ct.data[5] * n.z;
  } else {
    zero_order = Vec3{.x = 0.F, .y = 0.F, .z = 0.F};
    first_order = Mat3x3::zero();
    for (int i = 0; i < 18; ++i) {
      second_order.data[i] = 0.F;
    }
  }
}

__device__ __forceinline__ void kahan_add(PointNormal &gradient,
                                          const PointNormal &x,
                                          PointNormal &compensation) {
  PointNormal y = x.ieee_sub(compensation);
  PointNormal t = gradient.ieee_add(y);
  compensation = t.ieee_sub(gradient).ieee_sub(y);
  gradient = t;
};
__device__ __forceinline__ void kahan_add(Triangle &gradient, const Triangle &x,
                                          Triangle &compensation) {
  Triangle y = x.ieee_sub(compensation);
  Triangle t = gradient.ieee_add(y);
  compensation = t.ieee_sub(gradient).ieee_sub(y);
  gradient = t;
};

// =============================================================================
// Concept -- both geometries must expose a `Context` type and take it by value
// =============================================================================
template <typename T>
concept IsGeometry =
    requires(T g, typename T::Context ctx, Vec3 p, bool active, Vec3 &z,
             Mat3x3 &m, Tensor3_compressed &t, float f, uint32_t u) {
      { T::load(SoAView<T>{}, u, u) } -> std::same_as<T>;
      { g.get_aabb() } -> std::same_as<AABB>;
      { g.centroid() } -> std::same_as<Vec3>;
      { g.get_weight() } -> std::same_as<float>;
      { g.max_distance_to(p) } -> std::same_as<float>;
      { g.get_taylor_terms(p, active, z, m, t) } -> std::same_as<void>;
      { g.contributionToQuery(p, ctx) } -> std::same_as<float>;
      { g.queryGradContribution(p, f, ctx) } -> std::same_as<Vec3>;
      { g.queryHessianContribution(p, f, ctx) } -> std::same_as<SymMat3x3>;
    };

template <typename T>
concept IsPrimitiveGeometry = requires(T g) {
  { g.get_aabb() } -> std::same_as<AABB>;
  { g.get_bounds() } -> std::same_as<SceneBounds>;
  { g.centroid() } -> std::same_as<Vec3>;
};
