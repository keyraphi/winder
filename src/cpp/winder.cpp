#include "geometry.h"
#include "gradient_backend.h"
#include "kernels/payload.cuh"
#include "payload_backend.h"
#include "payload_gradient_backend.h"
#include "utils.h"
#include "vec3.h"
#include "winder_brute_force.h"
#include "winding_numbers_backend.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_runtime_api.h>
#include <format>
#include <memory>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace nb = nanobind;
using namespace nb::literals;

// Device-specific type aliases with exact constraints
// Read-only inputs use `const` element types so nanobind accepts read-only
// DLPack arrays (e.g. JAX Array / TensorFlow Tensor) zero-copy.
using Vec3_t = nb::ndarray<nb::array_api, float, nb::shape<-1, 3>, nb::c_contig,
                           nb::device::cuda>;
using ConstVec3_t = nb::ndarray<nb::array_api, const float, nb::shape<-1, 3>,
                                nb::c_contig, nb::device::cuda>;
using Triangle_t = nb::ndarray<nb::array_api, const float, nb::shape<-1, 3, 3>,
                               nb::c_contig, nb::device::cuda>;
using TriangleIdx_t =
    nb::ndarray<nb::array_api, const uint32_t, nb::shape<-1, 3>, nb::c_contig,
                nb::device::cuda>;
using Scalar_t = nb::ndarray<nb::array_api, float, nb::shape<-1>, nb::c_contig,
                             nb::device::cuda>;
using ConstScalar_t = nb::ndarray<nb::array_api, const float, nb::shape<-1>,
                                  nb::c_contig, nb::device::cuda>;
using SingleScalar_t = nb::ndarray<nb::array_api, float, nb::shape<1>,
                                   nb::c_contig, nb::device::cuda>;
using Payload_t = nb::ndarray<nb::array_api, float, nb::shape<-1, -1>,
                              nb::c_contig, nb::device::cuda>;
using ConstPayload_t =
    nb::ndarray<nb::array_api, const float, nb::shape<-1, -1>, nb::c_contig,
                nb::device::cuda>;
using GradResult_t = nb::ndarray<nb::array_api, float, nb::shape<-1, -1, 3>,
                                 nb::c_contig, nb::device::cuda>;
using VertexGradResult_t = nb::ndarray<nb::array_api, float, nb::shape<-1, 3>,
                                       nb::c_contig, nb::device::cuda>;

namespace {

struct OwnedCudaBuffer {
  void *ptr;
  int device_id;
};

auto empty_cuda_f32(const std::vector<size_t> &shape, int device_id = 0,
                    bool zero = false)
    -> nb::ndarray<nb::array_api, float, nb::device::cuda, nb::c_contig> {
  size_t count = 1;
  for (size_t dim : shape) {
    count *= dim;
  }
  const size_t alloc_bytes = std::max<size_t>(count, 1) * sizeof(float);
  ScopedCudaDevice guard(device_id);
  void *ptr = nullptr;
  cudaError_t err = cudaMalloc(&ptr, alloc_bytes);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaMalloc failed: ") +
                             cudaGetErrorString(err));
  }
  if (zero && count > 0) {
    err = cudaMemset(ptr, 0, count * sizeof(float));
    if (err != cudaSuccess) {
      cudaFree(ptr);
      throw std::runtime_error(std::string("cudaMemset failed: ") +
                               cudaGetErrorString(err));
    }
  }
  auto *owned = new OwnedCudaBuffer{ptr, device_id};
  nb::capsule owner(owned, [](void *p) noexcept {
    auto *b = static_cast<OwnedCudaBuffer *>(p);
    if (b->ptr != nullptr) {
      int prev_dev = 0;
      if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != b->device_id) {
        cudaSetDevice(b->device_id);
        cudaFree(b->ptr);
        cudaSetDevice(prev_dev);
      } else {
        cudaFree(b->ptr);
      }
    }
    delete b;
  });
  return nb::ndarray<nb::array_api, float, nb::device::cuda, nb::c_contig>(
      static_cast<float *>(ptr), shape.size(), shape.data(), owner, nullptr,
      nb::dtype<float>(), nb::device::cuda::value, device_id);
}

auto cuda_synchronize(int device_id = -1) -> void {
  if (device_id >= 0) {
    ScopedCudaDevice guard(device_id);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("cudaDeviceSynchronize failed: ") +
                               cudaGetErrorString(err));
    }
    return;
  }
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaDeviceSynchronize failed: ") +
                             cudaGetErrorString(err));
  }
}

struct ParsedEpsilon {
  float scalar = 0.F;
  const float *per_prim = nullptr;
  float area_scale = 0.F;
  ConstScalar_t array_holder{};
};

auto parse_epsilon_arg(const nb::object &eps_obj, float eps_area_scale,
                       size_t expected_geom_count, int expected_device)
    -> ParsedEpsilon {
  if (eps_area_scale < 0.F) {
    throw std::invalid_argument("epsilon_area_scale must be >= 0.");
  }
  ParsedEpsilon out{};
  out.area_scale = eps_area_scale;

  if (eps_obj.is_none()) {
    return out;
  }
  if (nb::isinstance<nb::float_>(eps_obj) ||
      nb::isinstance<nb::int_>(eps_obj)) {
    out.scalar = nb::cast<float>(eps_obj);
    if (out.scalar > 0.F && eps_area_scale > 0.F) {
      throw std::invalid_argument(
          "Cannot specify both epsilon > 0 and epsilon_area_scale > 0.");
    }
    return out;
  }
  ConstScalar_t arr;
  if (nb::try_cast<ConstScalar_t>(eps_obj, arr)) {
    if (eps_area_scale > 0.F) {
      throw std::invalid_argument(
          "Cannot specify both a per-primitive epsilon array and "
          "epsilon_area_scale > 0.");
    }
    if (arr.device_id() != expected_device) {
      throw std::runtime_error(
          "Per-primitive epsilon array must be on the same CUDA device as "
          "the geometry.");
    }
    if (arr.shape(0) != expected_geom_count) {
      throw std::invalid_argument(std::format(
          "Per-primitive epsilon length ({}) must match primitive count ({}).",
          arr.shape(0), expected_geom_count));
    }
    out.array_holder = std::move(arr);
    out.per_prim = out.array_holder.data();
    return out;
  }
  float scalar_val = 0.F;
  if (nb::try_cast<float>(eps_obj, scalar_val)) {
    out.scalar = scalar_val;
    if (out.scalar > 0.F && eps_area_scale > 0.F) {
      throw std::invalid_argument(
          "Cannot specify both epsilon > 0 and epsilon_area_scale > 0.");
    }
    return out;
  }
  throw std::invalid_argument(
      "epsilon must be a float scalar or a 1-D contiguous float32 CUDA array "
      "of shape (N,).");
}

auto validate_epsilon_gradient(const Scalar_t &eps_grad,
                               const ParsedEpsilon &eps,
                               size_t expected_geom_count, int expected_device)
    -> void {
  if (eps_grad.device_id() != expected_device) {
    throw std::runtime_error(
        "epsilon_gradient must be on the same CUDA device as the geometry.");
  }
  const size_t expected_len =
      eps.per_prim != nullptr ? expected_geom_count : size_t{1};
  if (eps_grad.shape(0) != expected_len) {
    throw std::invalid_argument(std::format(
        "epsilon_gradient length ({}) must be {} ({}).", eps_grad.shape(0),
        expected_len,
        eps.per_prim != nullptr
            ? "matching per-primitive epsilon count N"
            : "1 for scalar epsilon or epsilon_area_scale"));
  }
}

auto parse_dipole_kernel(const std::string &name) -> DipoleKernel {
  if (name == "gaussian") {
    return DipoleKernel::Gaussian;
  }
  if (name == "compact") {
    return DipoleKernel::Compact;
  }
  throw std::invalid_argument(std::format(
      "Unknown dipole_kernel '{}'. Expected 'gaussian' or 'compact'.", name));
}

} // namespace

auto brute_force_winding_numbers(const ConstVec3_t &points,
                                 const ConstVec3_t &scaled_normals,
                                 const ConstVec3_t &queries,
                                 Scalar_t &out_winding_numbers,
                                 const nb::object &epsilon = nb::float_(0.0),
                                 const uint64_t stream = 0,
                                 const bool use_kahan = true,
                                 float epsilon_area_scale = 0.F, const std::string &dipole_kernel = "gaussian") -> void {
  if (points.device_id() != scaled_normals.device_id()) {
    throw std::runtime_error(
        "Points and Normals must be on the same CUDA device.");
  }
  if (points.device_id() != out_winding_numbers.device_id()) {
    throw std::runtime_error(
        "Points and out_winding_numbers must be on the same CUDA device.");
  }
  if (points.shape(0) != scaled_normals.shape(0)) {
    throw std::runtime_error(
        "Shape of points must be equal to shape of normals.");
  }
  if (queries.shape(0) != out_winding_numbers.shape(0)) {
    throw std::runtime_error(
        "Query count must be equal to out_winding_numbers count (shape[0]).");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, points.shape(0),
                               points.device_id());
  brute_force_point_normal_impl(points.data(), scaled_normals.data(),
                                queries.data(), points.shape(0),
                                queries.shape(0), out_winding_numbers.data(),
                                eps.scalar, points.device_id(), stream,
                                use_kahan, eps.per_prim, eps.area_scale, parse_dipole_kernel(dipole_kernel));
}

auto brute_force_winding_numbers(const ConstVec3_t &vertices,
                                 const TriangleIdx_t &triangle_indices,
                                 const ConstVec3_t &queries,
                                 Scalar_t &out_winding_numbers,
                                 const nb::object &epsilon = nb::float_(0.0),
                                 const uint64_t stream = 0,
                                 const bool use_kahan = true,
                                 float epsilon_area_scale = 0.F) -> void {
  if (vertices.device_id() != triangle_indices.device_id()) {
    throw std::runtime_error(
        "Vertices and triangle_indices must be on the same CUDA device.");
  }
  if (vertices.device_id() != out_winding_numbers.device_id()) {
    throw std::runtime_error(
        "Vertices and out_winding_numbers must be on the same CUDA device.");
  }
  if (vertices.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "Vertices and queries must be on the same CUDA device.");
  }
  if (queries.shape(0) != out_winding_numbers.shape(0)) {
    throw std::runtime_error(
        "Query count must be equal to out_winding_numbers count (shape[0]).");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                               triangle_indices.shape(0), vertices.device_id());
  brute_force_mesh_impl(vertices.data(), triangle_indices.data(),
                        queries.data(), triangle_indices.shape(0),
                        vertices.shape(0), queries.shape(0),
                        out_winding_numbers.data(), eps.scalar,
                        vertices.device_id(), stream, use_kahan, eps.per_prim,
                        eps.area_scale);
}

auto brute_force_winding_numbers(const Triangle_t &triangles,
                                 const ConstVec3_t &queries,
                                 Scalar_t &out_winding_numbers,
                                 const nb::object &epsilon = nb::float_(0.0),
                                 const uint64_t stream = 0,
                                 const bool use_kahan = true,
                                 float epsilon_area_scale = 0.F) -> void {
  if (triangles.device_id() != queries.device_id() ||
      triangles.device_id() != out_winding_numbers.device_id()) {
    throw std::runtime_error(
        "Triangles, queries and out_winding_numbers must be on the same CUDA "
        "device.");
  }
  if (queries.shape(0) != out_winding_numbers.shape(0)) {
    throw std::runtime_error(
        "Query count must be equal to out_winding_numbers count (shape[0]).");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, triangles.shape(0),
                               triangles.device_id());
  brute_force_triangle_impl(triangles.data(), queries.data(),
                            triangles.shape(0), queries.shape(0),
                            out_winding_numbers.data(), eps.scalar,
                            triangles.device_id(), stream, use_kahan,
                            eps.per_prim, eps.area_scale);
}

auto brute_force_payload_field(const ConstVec3_t &points,
                               const ConstVec3_t &scaled_normals,
                               const ConstPayload_t &payload,
                               const ConstVec3_t &queries,
                               Payload_t &out_payload,
                               const nb::object &epsilon = nb::float_(0.0),
                               const uint64_t stream = 0,
                               const bool use_kahan = false,
                               float epsilon_area_scale = 0.F, const std::string &dipole_kernel = "gaussian") -> void {
  if (points.device_id() != scaled_normals.device_id()) {
    throw std::runtime_error(
        "Points and Normals must be on the same CUDA device.");
  }
  if (points.device_id() != payload.device_id()) {
    throw std::runtime_error(
        "Points and payload must be on the same CUDA device.");
  }
  if (points.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "Points and queries must be on the same CUDA device.");
  }
  if (points.device_id() != out_payload.device_id()) {
    throw std::runtime_error(
        "Points and out_winding_numbers must be on the same CUDA device.");
  }
  if (points.shape(0) != scaled_normals.shape(0)) {
    throw std::runtime_error(
        "Shape of points must be equal to shape of normals.");
  }
  if (points.shape(0) != payload.shape(0)) {
    throw std::runtime_error(
        "Number of points must be equal to number of payload.");
  }
  if (payload.shape(1) != out_payload.shape(1)) {
    throw std::runtime_error("Dimensionality of payload must be equal to "
                             "dimensionality of out_payload.");
  }
  if (queries.shape(0) != out_payload.shape(0)) {
    throw std::runtime_error(
        "Query count must be equal to out_payload count (shape[0]).");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, points.shape(0),
                               points.device_id());
  brute_force_point_normal_payload_impl(
      points.data(), scaled_normals.data(), payload.data(), queries.data(),
      points.shape(0), queries.shape(0), payload.shape(1), out_payload.data(),
      eps.scalar, points.device_id(), stream, use_kahan, eps.per_prim,
      eps.area_scale, parse_dipole_kernel(dipole_kernel));
}

auto brute_force_payload_field(const ConstVec3_t &vertices,
                               const TriangleIdx_t &triangle_indices,
                               const ConstPayload_t &payload,
                               const ConstVec3_t &queries,
                               Payload_t &out_payload,
                               const nb::object &epsilon = nb::float_(0.0),
                               const uint64_t stream = 0,
                               const bool use_kahan = false,
                               float epsilon_area_scale = 0.F) -> void {
  if (vertices.device_id() != triangle_indices.device_id()) {
    throw std::runtime_error(
        "Vertices and triangle_indices must be on the same CUDA device.");
  }
  if (vertices.device_id() != payload.device_id()) {
    throw std::runtime_error(
        "Vertices and payload must be on the same CUDA device.");
  }
  if (vertices.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "Vertices and queries must be on the same CUDA device.");
  }
  if (vertices.device_id() != out_payload.device_id()) {
    throw std::runtime_error(
        "Vertices and out_payload must be on the same CUDA device.");
  }
  if (payload.shape(1) != out_payload.shape(1)) {
    throw std::runtime_error("Dimensionality of payload must be equal to "
                             "dimensionality of out_payload.");
  }
  if (queries.shape(0) != out_payload.shape(0)) {
    throw std::runtime_error(
        "Query count must be equal to out_payload count (shape[0]).");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                               triangle_indices.shape(0), vertices.device_id());
  brute_force_mesh_payload_impl(
      vertices.data(), triangle_indices.data(), payload.data(), queries.data(),
      triangle_indices.shape(0), vertices.shape(0), queries.shape(0),
      payload.shape(1), out_payload.data(), eps.scalar, vertices.device_id(),
      stream, use_kahan, eps.per_prim, eps.area_scale);
}

auto brute_force_payload_field(const Triangle_t &triangles,
                               const ConstPayload_t &payload,
                               const ConstVec3_t &queries,
                               Payload_t &out_payload,
                               const nb::object &epsilon = nb::float_(0.0),
                               const uint64_t stream = 0,
                               const bool use_kahan = false,
                               float epsilon_area_scale = 0.F) -> void {
  if (triangles.device_id() != payload.device_id()) {
    throw std::runtime_error(
        "Triangles and payload must be on the same CUDA device.");
  }
  if (triangles.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "Triangles and queries must be on the same CUDA device.");
  }
  if (payload.shape(1) != out_payload.shape(1)) {
    throw std::runtime_error("Dimensionality of payload must be equal to "
                             "dimensionality of out_payload.");
  }
  if (queries.shape(0) != out_payload.shape(0)) {
    throw std::runtime_error(
        "Query count must be equal to out_payload count (shape[0]).");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, triangles.shape(0),
                               triangles.device_id());
  brute_force_payload_field_triangle_impl(
      triangles.data(), payload.data(), queries.data(), triangles.shape(0),
      queries.shape(0), payload.shape(1), out_payload.data(), eps.scalar,
      triangles.device_id(), stream, use_kahan, eps.per_prim, eps.area_scale);
}

auto brute_force_winding_number_gradients_wrt_geometry(
    const ConstScalar_t &grad_output, const ConstVec3_t &points,
    const ConstVec3_t &scaled_normals, const ConstVec3_t &queries,
    GradResult_t &output_gradients, Scalar_t &epsilon_gradient,
    const nb::object &epsilon = nb::float_(0.0), const uint64_t stream = 0,
    const bool use_kahan = true, float epsilon_area_scale = 0.F, const std::string &dipole_kernel = "gaussian") -> void {
  if (points.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "points and grad_output must be on the same CUDA device.");
  }
  if (points.device_id() != scaled_normals.device_id()) {
    throw std::runtime_error(
        "points and scaled_normals must be on the same CUDA device.");
  }
  if (points.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "points and queries must be on the same CUDA device.");
  }
  if (points.device_id() != output_gradients.device_id()) {
    throw std::runtime_error(
        "points and output_gradients must be on the same CUDA device.");
  }
  if (points.shape(0) != scaled_normals.shape(0)) {
    throw std::runtime_error(
        "Shape of points must be equal to shape of normals.");
  }
  if (points.shape(0) != output_gradients.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of points must be equal to shape[0] of output_gradients");
  }
  if (output_gradients.shape(1) != 2) {
    throw std::runtime_error("Shape[1] of output_gradients has to be 2");
  }
  if (output_gradients.shape(2) != 3) {
    throw std::runtime_error("Shape[2] of output_gradients has to be 3");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, points.shape(0),
                               points.device_id());
  validate_epsilon_gradient(epsilon_gradient, eps, points.shape(0),
                            points.device_id());
  brute_force_winding_number_gradients_wrt_point_normal_impl(
      grad_output.data(), points.data(), scaled_normals.data(), queries.data(),
      points.shape(0), queries.shape(0), output_gradients.data(),
      epsilon_gradient.data(), eps.scalar, points.device_id(), stream,
      use_kahan, true, eps.per_prim, eps.area_scale, parse_dipole_kernel(dipole_kernel));
}

auto brute_force_winding_number_gradients_wrt_geometry(
    const ConstScalar_t &grad_output, const ConstVec3_t &vertices,
    const TriangleIdx_t &triangle_indices, const ConstVec3_t &queries,
    VertexGradResult_t &output_gradients, Scalar_t &epsilon_gradient,
    const nb::object &epsilon = nb::float_(0.0), const uint64_t stream = 0,
    const bool use_kahan = true, float epsilon_area_scale = 0.F) -> void {
  if (vertices.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "vertices and grad_output must be on the same CUDA device.");
  }
  if (vertices.device_id() != triangle_indices.device_id()) {
    throw std::runtime_error(
        "vertices and triangle_indices must be on the same CUDA device.");
  }
  if (vertices.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "vertices and queries must be on the same CUDA device.");
  }
  if (vertices.device_id() != output_gradients.device_id()) {
    throw std::runtime_error(
        "vertices and output_gradients must be on the same CUDA device.");
  }
  if (vertices.shape(0) != output_gradients.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of vertices must be equal to shape[0] of output_gradients");
  }
  if (output_gradients.shape(1) != 3) {
    throw std::runtime_error("Shape[1] of output_gradients has to be 3");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                               triangle_indices.shape(0), vertices.device_id());
  validate_epsilon_gradient(epsilon_gradient, eps, triangle_indices.shape(0),
                            vertices.device_id());
  brute_force_winding_number_gradients_wrt_mesh_impl(
      grad_output.data(), vertices.data(), triangle_indices.data(),
      queries.data(), triangle_indices.shape(0), queries.shape(0),
      vertices.shape(0), output_gradients.data(), epsilon_gradient.data(),
      eps.scalar, vertices.device_id(), stream, use_kahan, true, eps.per_prim,
      eps.area_scale);
}

auto brute_force_winding_number_gradients_wrt_geometry(
    const ConstScalar_t &grad_output, const Triangle_t &triangles,
    const ConstVec3_t &queries, GradResult_t &output_gradients,
    Scalar_t &epsilon_gradient, const nb::object &epsilon = nb::float_(0.0),
    const uint64_t stream = 0, const bool use_kahan = true,
    float epsilon_area_scale = 0.F) -> void {
  if (triangles.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "triangles and grad_output must be on the same CUDA device.");
  }
  if (triangles.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "triangles and queries must be on the same CUDA device.");
  }
  if (triangles.device_id() != output_gradients.device_id()) {
    throw std::runtime_error(
        "triangles and output_gradients must be on the same CUDA device.");
  }
  if (triangles.shape(0) != output_gradients.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of triangles must be equal to shape[0] of output_gradients");
  }
  if (output_gradients.shape(1) != 3) {
    throw std::runtime_error("Shape[1] of output_gradients has to be 3");
  }
  if (output_gradients.shape(2) != 3) {
    throw std::runtime_error("Shape[2] of output_gradients has to be 3");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, triangles.shape(0),
                               triangles.device_id());
  validate_epsilon_gradient(epsilon_gradient, eps, triangles.shape(0),
                            triangles.device_id());
  brute_force_winding_number_gradients_wrt_triangle_impl(
      grad_output.data(), triangles.data(), queries.data(), triangles.shape(0),
      queries.shape(0), output_gradients.data(), epsilon_gradient.data(),
      eps.scalar, triangles.device_id(), stream, use_kahan, true, eps.per_prim,
      eps.area_scale);
}

auto brute_force_winding_number_grad_wrt_epsilon_point_normal(
    const ConstScalar_t &grad_output, const ConstVec3_t &points,
    const ConstVec3_t &scaled_normals, const ConstVec3_t &queries,
    Scalar_t &epsilon_gradient, const nb::object &epsilon = nb::float_(0.0),
    const uint64_t stream = 0, const bool use_kahan = true,
    float epsilon_area_scale = 0.F, const std::string &dipole_kernel = "gaussian") -> void {
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, points.shape(0),
                               points.device_id());
  validate_epsilon_gradient(epsilon_gradient, eps, points.shape(0),
                            points.device_id());
  brute_force_winding_number_gradients_wrt_point_normal_impl(
      grad_output.data(), points.data(), scaled_normals.data(), queries.data(),
      points.shape(0), queries.shape(0), nullptr, epsilon_gradient.data(),
      eps.scalar, points.device_id(), stream, use_kahan, false, eps.per_prim,
      eps.area_scale, parse_dipole_kernel(dipole_kernel));
}

auto brute_force_winding_number_grad_wrt_epsilon_mesh(
    const ConstScalar_t &grad_output, const ConstVec3_t &vertices,
    const TriangleIdx_t &triangle_indices, const ConstVec3_t &queries,
    Scalar_t &epsilon_gradient, const nb::object &epsilon = nb::float_(0.0),
    const uint64_t stream = 0, const bool use_kahan = true,
    float epsilon_area_scale = 0.F) -> void {
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                               triangle_indices.shape(0), vertices.device_id());
  validate_epsilon_gradient(epsilon_gradient, eps, triangle_indices.shape(0),
                            vertices.device_id());
  brute_force_winding_number_gradients_wrt_mesh_impl(
      grad_output.data(), vertices.data(), triangle_indices.data(),
      queries.data(), triangle_indices.shape(0), queries.shape(0),
      vertices.shape(0), nullptr, epsilon_gradient.data(), eps.scalar,
      vertices.device_id(), stream, use_kahan, false, eps.per_prim,
      eps.area_scale);
}

auto brute_force_winding_number_grad_wrt_epsilon_triangle_soup(
    const ConstScalar_t &grad_output, const Triangle_t &triangles,
    const ConstVec3_t &queries, Scalar_t &epsilon_gradient,
    const nb::object &epsilon = nb::float_(0.0), const uint64_t stream = 0,
    const bool use_kahan = true, float epsilon_area_scale = 0.F) -> void {
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, triangles.shape(0),
                               triangles.device_id());
  validate_epsilon_gradient(epsilon_gradient, eps, triangles.shape(0),
                            triangles.device_id());
  brute_force_winding_number_gradients_wrt_triangle_impl(
      grad_output.data(), triangles.data(), queries.data(), triangles.shape(0),
      queries.shape(0), nullptr, epsilon_gradient.data(), eps.scalar,
      triangles.device_id(), stream, use_kahan, false, eps.per_prim,
      eps.area_scale);
}

auto brute_force_winding_number_grad_wrt_queries(
    const ConstScalar_t &grad_output, const ConstVec3_t &points,
    const ConstVec3_t &scaled_normals, const ConstVec3_t &queries,
    Vec3_t &query_gradients, const nb::object &epsilon = nb::float_(0.0),
    const uint64_t stream = 0, const bool use_kahan = true,
    float epsilon_area_scale = 0.F, const std::string &dipole_kernel = "gaussian") -> void {
  if (points.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "points and grad_output must be on the same CUDA device.");
  }
  if (points.device_id() != scaled_normals.device_id()) {
    throw std::runtime_error(
        "points and scaled_normals must be on the same CUDA device.");
  }
  if (points.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "points and queries must be on the same CUDA device.");
  }
  if (points.device_id() != query_gradients.device_id()) {
    throw std::runtime_error(
        "points and query_gradients must be on the same CUDA device.");
  }
  if (points.shape(0) != scaled_normals.shape(0)) {
    throw std::runtime_error(
        "Shape of points must be equal to shape of normals.");
  }
  if (queries.shape(0) != grad_output.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must be equal to shape[0] of grad_output.");
  }
  if (queries.shape(0) != query_gradients.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must be equal to shape[0] of query_gradients.");
  }
  if (query_gradients.shape(1) != 3) {
    throw std::runtime_error("Shape[1] of query_gradients has to be 3");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, points.shape(0),
                               points.device_id());
  brute_force_winding_number_gradients_wrt_queries_point_normal_impl(
      grad_output.data(), points.data(), scaled_normals.data(), queries.data(),
      points.shape(0), queries.shape(0), query_gradients.data(), eps.scalar,
      points.device_id(), stream, use_kahan, eps.per_prim, eps.area_scale, parse_dipole_kernel(dipole_kernel));
}

auto brute_force_winding_number_grad_wrt_queries(
    const ConstScalar_t &grad_output, const Triangle_t &triangles,
    const ConstVec3_t &queries, Vec3_t &query_gradients,
    const nb::object &epsilon = nb::float_(0.0), const uint64_t stream = 0,
    const bool use_kahan = true, float epsilon_area_scale = 0.F) -> void {
  if (triangles.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "triangles and grad_output must be on the same CUDA device.");
  }
  if (triangles.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "triangles and queries must be on the same CUDA device.");
  }
  if (triangles.device_id() != query_gradients.device_id()) {
    throw std::runtime_error(
        "triangles and query_gradients must be on the same CUDA device.");
  }
  if (queries.shape(0) != grad_output.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must be equal to shape[0] of grad_output.");
  }
  if (queries.shape(0) != query_gradients.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must be equal to shape[0] of query_gradients.");
  }
  if (query_gradients.shape(1) != 3) {
    throw std::runtime_error("Shape[1] of query_gradients has to be 3");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, triangles.shape(0),
                               triangles.device_id());
  brute_force_winding_number_gradients_wrt_queries_triangle_impl(
      grad_output.data(), triangles.data(), queries.data(), triangles.shape(0),
      queries.shape(0), query_gradients.data(), eps.scalar,
      triangles.device_id(), stream, use_kahan, eps.per_prim, eps.area_scale);
}

auto brute_force_winding_number_grad_wrt_queries(
    const ConstScalar_t &grad_output, const ConstVec3_t &vertices,
    const TriangleIdx_t &triangle_indices, const ConstVec3_t &queries,
    Vec3_t &query_gradients, const nb::object &epsilon = nb::float_(0.0),
    const uint64_t stream = 0, const bool use_kahan = true,
    float epsilon_area_scale = 0.F) -> void {
  if (vertices.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "vertices and grad_output must be on the same CUDA device.");
  }
  if (vertices.device_id() != triangle_indices.device_id()) {
    throw std::runtime_error(
        "vertices and triangle_indices must be on the same CUDA device.");
  }
  if (vertices.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "vertices and queries must be on the same CUDA device.");
  }
  if (vertices.device_id() != query_gradients.device_id()) {
    throw std::runtime_error(
        "vertices and query_gradients must be on the same CUDA device.");
  }
  if (queries.shape(0) != query_gradients.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must be equal to shape[0] of query_gradients");
  }
  if (query_gradients.shape(1) != 3) {
    throw std::runtime_error("Shape[1] of query_gradients has to be 3");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                               triangle_indices.shape(0), vertices.device_id());
  brute_force_winding_number_gradients_wrt_queries_mesh_impl(
      grad_output.data(), vertices.data(), triangle_indices.data(),
      queries.data(), triangle_indices.shape(0), queries.shape(0),
      vertices.shape(0), query_gradients.data(), eps.scalar,
      vertices.device_id(), stream, use_kahan, eps.per_prim, eps.area_scale);
}

// PAYLOAD GRADIENTS
auto brute_force_payload_field_grad_wrt_payload(
    const ConstPayload_t &grad_output, const ConstVec3_t &points,
    const ConstVec3_t &scaled_normals, const ConstVec3_t &queries,
    Payload_t &out_gradients, const nb::object &epsilon = nb::float_(0.0),
    const uint64_t stream = 0, const bool use_kahan = true,
    float epsilon_area_scale = 0.F, const std::string &dipole_kernel = "gaussian") -> void {
  if (points.device_id() != scaled_normals.device_id()) {
    throw std::runtime_error(
        "points and scaled_normals must be on the same CUDA device.");
  }
  if (points.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "points and grad_output must be on the same CUDA device.");
  }
  if (points.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "points and queries must be on the same CUDA device.");
  }
  if (points.device_id() != out_gradients.device_id()) {
    throw std::runtime_error(
        "points and out_gradients must be on the same CUDA device.");
  }
  if (points.shape(0) != scaled_normals.shape(0)) {
    throw std::runtime_error(
        "Shape of points must be equal to shape of normals.");
  }
  if (points.shape(0) != out_gradients.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of points must be equal to shape[0] of out_gradients.");
  }
  if (queries.shape(0) != grad_output.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must be equal to shape[0] of grad_output.");
  }
  if (grad_output.shape(1) != out_gradients.shape(1)) {
    throw std::runtime_error(
        "Shape[1] of grad_output must be equal to shape[1] of out_gradients.");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, points.shape(0),
                               points.device_id());
  brute_force_payload_field_grad_wrt_payload_point_normal_impl(
      grad_output.data(), points.data(), scaled_normals.data(), queries.data(),
      points.shape(0), queries.shape(0), grad_output.shape(1),
      out_gradients.data(), eps.scalar, points.device_id(), stream, use_kahan,
      eps.per_prim, eps.area_scale, parse_dipole_kernel(dipole_kernel));
}

auto brute_force_payload_field_grad_wrt_payload(
    const ConstPayload_t &grad_output, const ConstVec3_t &vertices,
    const TriangleIdx_t &triangle_indices, const ConstVec3_t &queries,
    Payload_t &out_gradients, const nb::object &epsilon = nb::float_(0.0),
    const uint64_t stream = 0, const bool use_kahan = true,
    float epsilon_area_scale = 0.F) -> void {
  if (vertices.device_id() != triangle_indices.device_id()) {
    throw std::runtime_error(
        "vertices and triangle_indices must be on the same CUDA device.");
  }
  if (vertices.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "vertices and grad_output must be on the same CUDA device.");
  }
  if (vertices.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "vertices and queries must be on the same CUDA device.");
  }
  if (vertices.device_id() != out_gradients.device_id()) {
    throw std::runtime_error(
        "vertices and out_gradients must be on the same CUDA device.");
  }
  if (triangle_indices.shape(0) != out_gradients.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of triangle_indices must equal shape[0] of out_gradients.");
  }
  if (queries.shape(0) != grad_output.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must equal shape[0] of grad_output.");
  }
  if (grad_output.shape(1) != out_gradients.shape(1)) {
    throw std::runtime_error(
        "Shape[1] of grad_output must equal shape[1] of out_gradients.");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                               triangle_indices.shape(0), vertices.device_id());
  brute_force_payload_field_grad_wrt_payload_mesh_impl(
      grad_output.data(), vertices.data(), triangle_indices.data(),
      queries.data(), triangle_indices.shape(0), vertices.shape(0),
      queries.shape(0), grad_output.shape(1), out_gradients.data(), eps.scalar,
      vertices.device_id(), stream, use_kahan, eps.per_prim, eps.area_scale);
}

auto brute_force_payload_field_grad_wrt_payload(
    const ConstPayload_t &grad_output, const Triangle_t &triangles,
    const ConstVec3_t &queries, Payload_t &out_gradients,
    const nb::object &epsilon = nb::float_(0.0), const uint64_t stream = 0,
    const bool use_kahan = true, float epsilon_area_scale = 0.F) -> void {
  if (triangles.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "triangles and grad_output must be on the same CUDA device.");
  }
  if (triangles.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "triangles and queries must be on the same CUDA device.");
  }
  if (triangles.device_id() != out_gradients.device_id()) {
    throw std::runtime_error(
        "triangles and out_gradients must be on the same CUDA device.");
  }
  if (triangles.shape(0) != out_gradients.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of triangles must equal shape[0] of out_gradients.");
  }
  if (queries.shape(0) != grad_output.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must equal shape[0] of grad_output.");
  }
  if (grad_output.shape(1) != out_gradients.shape(1)) {
    throw std::runtime_error(
        "Shape[1] of grad_output must equal shape[1] of out_gradients.");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, triangles.shape(0),
                               triangles.device_id());
  brute_force_payload_field_grad_wrt_payload_triangle_impl(
      grad_output.data(), triangles.data(), queries.data(), triangles.shape(0),
      queries.shape(0), grad_output.shape(1), out_gradients.data(), eps.scalar,
      triangles.device_id(), stream, use_kahan, eps.per_prim, eps.area_scale);
}

// PAYLOAD GRADIENTS WRT GEOMETRY
auto brute_force_payload_field_grad_wrt_geometry(
    const ConstPayload_t &grad_output, const ConstVec3_t &points,
    const ConstVec3_t &scaled_normals, const ConstPayload_t &payload,
    const ConstVec3_t &queries, GradResult_t &output_gradients,
    Scalar_t &epsilon_gradient, const nb::object &epsilon = nb::float_(0.0),
    const uint64_t stream = 0, const bool use_kahan = true,
    float epsilon_area_scale = 0.F, const std::string &dipole_kernel = "gaussian") -> void {
  if (points.device_id() != scaled_normals.device_id()) {
    throw std::runtime_error(
        "points and scaled_normals must be on the same CUDA device.");
  }
  if (points.device_id() != payload.device_id()) {
    throw std::runtime_error(
        "points and payload must be on the same CUDA device.");
  }
  if (points.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "points and grad_output must be on the same CUDA device.");
  }
  if (points.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "points and queries must be on the same CUDA device.");
  }
  if (points.device_id() != output_gradients.device_id()) {
    throw std::runtime_error(
        "points and output_gradients must be on the same CUDA device.");
  }
  if (points.shape(0) != scaled_normals.shape(0)) {
    throw std::runtime_error(
        "Shape of points must equal shape of scaled_normals.");
  }
  if (points.shape(0) != payload.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of points must equal shape[0] of payload.");
  }
  if (payload.shape(1) != grad_output.shape(1)) {
    throw std::runtime_error(
        "Shape[1] of payload must equal shape[1] of grad_output.");
  }
  if (queries.shape(0) != grad_output.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must equal shape[0] of grad_output.");
  }
  if (points.shape(0) != output_gradients.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of points must equal shape[0] of output_gradients.");
  }
  if (output_gradients.shape(1) != 2 || output_gradients.shape(2) != 3) {
    throw std::runtime_error("Shape of output_gradients must be (N, 2, 3).");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, points.shape(0),
                               points.device_id());
  validate_epsilon_gradient(epsilon_gradient, eps, points.shape(0),
                            points.device_id());
  brute_force_payload_field_grad_wrt_point_normal_impl(
      grad_output.data(), points.data(), scaled_normals.data(), payload.data(),
      queries.data(), points.shape(0), queries.shape(0), payload.shape(1),
      output_gradients.data(), epsilon_gradient.data(), eps.scalar,
      points.device_id(), stream, use_kahan, eps.per_prim, eps.area_scale, parse_dipole_kernel(dipole_kernel));
}

auto brute_force_payload_field_grad_wrt_geometry(
    const ConstPayload_t &grad_output, const ConstVec3_t &vertices,
    const TriangleIdx_t &triangle_indices, const ConstPayload_t &payload,
    const ConstVec3_t &queries, VertexGradResult_t &output_gradients,
    Scalar_t &epsilon_gradient, const nb::object &epsilon = nb::float_(0.0),
    const uint64_t stream = 0, const bool use_kahan = true,
    float epsilon_area_scale = 0.F) -> void {
  if (vertices.device_id() != triangle_indices.device_id()) {
    throw std::runtime_error(
        "vertices and triangle_indices must be on the same CUDA device.");
  }
  if (vertices.device_id() != payload.device_id()) {
    throw std::runtime_error(
        "vertices and payload must be on the same CUDA device.");
  }
  if (vertices.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "vertices and grad_output must be on the same CUDA device.");
  }
  if (vertices.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "vertices and queries must be on the same CUDA device.");
  }
  if (vertices.device_id() != output_gradients.device_id()) {
    throw std::runtime_error(
        "vertices and output_gradients must be on the same CUDA device.");
  }
  if (triangle_indices.shape(0) != payload.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of triangle_indices must equal shape[0] of payload.");
  }
  if (payload.shape(1) != grad_output.shape(1)) {
    throw std::runtime_error(
        "Shape[1] of payload must equal shape[1] of grad_output.");
  }
  if (queries.shape(0) != grad_output.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must equal shape[0] of grad_output.");
  }
  if (vertices.shape(0) != output_gradients.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of vertices must equal shape[0] of output_gradients.");
  }
  if (output_gradients.shape(1) != 3) {
    throw std::runtime_error("Shape[1] of output_gradients must be 3.");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                               triangle_indices.shape(0), vertices.device_id());
  validate_epsilon_gradient(epsilon_gradient, eps, triangle_indices.shape(0),
                            vertices.device_id());
  brute_force_payload_field_grad_wrt_mesh_impl(
      grad_output.data(), vertices.data(), triangle_indices.data(),
      payload.data(), queries.data(), triangle_indices.shape(0),
      queries.shape(0), vertices.shape(0), payload.shape(1),
      output_gradients.data(), epsilon_gradient.data(), eps.scalar,
      vertices.device_id(), stream, use_kahan, eps.per_prim, eps.area_scale);
}

auto brute_force_payload_field_grad_wrt_geometry(
    const ConstPayload_t &grad_output, const Triangle_t &triangles,
    const ConstPayload_t &payload, const ConstVec3_t &queries,
    GradResult_t &output_gradients, Scalar_t &epsilon_gradient,
    const nb::object &epsilon = nb::float_(0.0), const uint64_t stream = 0,
    const bool use_kahan = true, float epsilon_area_scale = 0.F) -> void {
  if (triangles.device_id() != payload.device_id()) {
    throw std::runtime_error(
        "triangles and payload must be on the same CUDA device.");
  }
  if (triangles.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "triangles and grad_output must be on the same CUDA device.");
  }
  if (triangles.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "triangles and queries must be on the same CUDA device.");
  }
  if (triangles.device_id() != output_gradients.device_id()) {
    throw std::runtime_error(
        "triangles and output_gradients must be on the same CUDA device.");
  }
  if (triangles.shape(0) != payload.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of triangles must equal shape[0] of payload.");
  }
  if (payload.shape(1) != grad_output.shape(1)) {
    throw std::runtime_error(
        "Shape[1] of payload must equal shape[1] of grad_output.");
  }
  if (queries.shape(0) != grad_output.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must equal shape[0] of grad_output.");
  }
  if (triangles.shape(0) != output_gradients.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of triangles must equal shape[0] of output_gradients.");
  }
  if (output_gradients.shape(1) != 3 || output_gradients.shape(2) != 3) {
    throw std::runtime_error("Shape of output_gradients must be (N, 3, 3).");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, triangles.shape(0),
                               triangles.device_id());
  validate_epsilon_gradient(epsilon_gradient, eps, triangles.shape(0),
                            triangles.device_id());
  brute_force_payload_field_grad_wrt_triangle_impl(
      grad_output.data(), triangles.data(), payload.data(), queries.data(),
      triangles.shape(0), queries.shape(0), payload.shape(1),
      output_gradients.data(), epsilon_gradient.data(), eps.scalar,
      triangles.device_id(), stream, use_kahan, eps.per_prim, eps.area_scale);
}

// PAYLOAD GRADIENTS WRT EPSILON (epsilon-only, no per-primitive outputs)
auto brute_force_payload_field_grad_wrt_epsilon_point_normal(
    const ConstPayload_t &grad_output, const ConstVec3_t &points,
    const ConstVec3_t &scaled_normals, const ConstPayload_t &payload,
    const ConstVec3_t &queries, Scalar_t &epsilon_gradient,
    const nb::object &epsilon = nb::float_(0.0), const uint64_t stream = 0,
    const bool use_kahan = true, float epsilon_area_scale = 0.F, const std::string &dipole_kernel = "gaussian") -> void {
  if (points.device_id() != scaled_normals.device_id()) {
    throw std::runtime_error(
        "points and scaled_normals must be on the same CUDA device.");
  }
  if (points.device_id() != payload.device_id()) {
    throw std::runtime_error(
        "points and payload must be on the same CUDA device.");
  }
  if (points.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "points and grad_output must be on the same CUDA device.");
  }
  if (points.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "points and queries must be on the same CUDA device.");
  }
  if (points.device_id() != epsilon_gradient.device_id()) {
    throw std::runtime_error(
        "points and epsilon_gradient must be on the same CUDA device.");
  }
  if (points.shape(0) != scaled_normals.shape(0)) {
    throw std::runtime_error(
        "Shape of points must equal shape of scaled_normals.");
  }
  if (points.shape(0) != payload.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of points must equal shape[0] of payload.");
  }
  if (payload.shape(1) != grad_output.shape(1)) {
    throw std::runtime_error(
        "Shape[1] of payload must equal shape[1] of grad_output.");
  }
  if (queries.shape(0) != grad_output.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must equal shape[0] of grad_output.");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, points.shape(0),
                               points.device_id());
  validate_epsilon_gradient(epsilon_gradient, eps, points.shape(0),
                            points.device_id());
  brute_force_payload_field_grad_wrt_point_normal_impl(
      grad_output.data(), points.data(), scaled_normals.data(), payload.data(),
      queries.data(), points.shape(0), queries.shape(0), payload.shape(1),
      /*gradients=*/nullptr, epsilon_gradient.data(), eps.scalar,
      points.device_id(), stream, use_kahan, eps.per_prim, eps.area_scale, parse_dipole_kernel(dipole_kernel));
}

auto brute_force_payload_field_grad_wrt_epsilon_mesh(
    const ConstPayload_t &grad_output, const ConstVec3_t &vertices,
    const TriangleIdx_t &triangle_indices, const ConstPayload_t &payload,
    const ConstVec3_t &queries, Scalar_t &epsilon_gradient,
    const nb::object &epsilon = nb::float_(0.0), const uint64_t stream = 0,
    const bool use_kahan = true, float epsilon_area_scale = 0.F) -> void {
  if (vertices.device_id() != triangle_indices.device_id()) {
    throw std::runtime_error(
        "vertices and triangle_indices must be on the same CUDA device.");
  }
  if (vertices.device_id() != payload.device_id()) {
    throw std::runtime_error(
        "vertices and payload must be on the same CUDA device.");
  }
  if (vertices.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "vertices and grad_output must be on the same CUDA device.");
  }
  if (vertices.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "vertices and queries must be on the same CUDA device.");
  }
  if (vertices.device_id() != epsilon_gradient.device_id()) {
    throw std::runtime_error(
        "vertices and epsilon_gradient must be on the same CUDA device.");
  }
  if (triangle_indices.shape(0) != payload.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of triangle_indices must equal shape[0] of payload.");
  }
  if (payload.shape(1) != grad_output.shape(1)) {
    throw std::runtime_error(
        "Shape[1] of payload must equal shape[1] of grad_output.");
  }
  if (queries.shape(0) != grad_output.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must equal shape[0] of grad_output.");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                               triangle_indices.shape(0), vertices.device_id());
  validate_epsilon_gradient(epsilon_gradient, eps, triangle_indices.shape(0),
                            vertices.device_id());
  brute_force_payload_field_grad_wrt_mesh_impl(
      grad_output.data(), vertices.data(), triangle_indices.data(),
      payload.data(), queries.data(), triangle_indices.shape(0),
      queries.shape(0), vertices.shape(0), payload.shape(1),
      /*vertice_grads=*/nullptr, epsilon_gradient.data(), eps.scalar,
      vertices.device_id(), stream, use_kahan, eps.per_prim, eps.area_scale);
}

auto brute_force_payload_field_grad_wrt_epsilon_triangle_soup(
    const ConstPayload_t &grad_output, const Triangle_t &triangles,
    const ConstPayload_t &payload, const ConstVec3_t &queries,
    Scalar_t &epsilon_gradient, const nb::object &epsilon = nb::float_(0.0),
    const uint64_t stream = 0, const bool use_kahan = true,
    float epsilon_area_scale = 0.F) -> void {
  if (triangles.device_id() != payload.device_id()) {
    throw std::runtime_error(
        "triangles and payload must be on the same CUDA device.");
  }
  if (triangles.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "triangles and grad_output must be on the same CUDA device.");
  }
  if (triangles.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "triangles and queries must be on the same CUDA device.");
  }
  if (triangles.device_id() != epsilon_gradient.device_id()) {
    throw std::runtime_error(
        "triangles and epsilon_gradient must be on the same CUDA device.");
  }
  if (triangles.shape(0) != payload.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of triangles must equal shape[0] of payload.");
  }
  if (payload.shape(1) != grad_output.shape(1)) {
    throw std::runtime_error(
        "Shape[1] of payload must equal shape[1] of grad_output.");
  }
  if (queries.shape(0) != grad_output.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must equal shape[0] of grad_output.");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, triangles.shape(0),
                               triangles.device_id());
  validate_epsilon_gradient(epsilon_gradient, eps, triangles.shape(0),
                            triangles.device_id());
  brute_force_payload_field_grad_wrt_triangle_impl(
      grad_output.data(), triangles.data(), payload.data(), queries.data(),
      triangles.shape(0), queries.shape(0), payload.shape(1),
      /*gradients=*/nullptr, epsilon_gradient.data(), eps.scalar,
      triangles.device_id(), stream, use_kahan, eps.per_prim, eps.area_scale);
}

// PAYLOAD GRADIENTS WRT QUERIES
auto brute_force_payload_field_grad_wrt_queries(
    const ConstPayload_t &grad_output, const ConstVec3_t &points,
    const ConstVec3_t &scaled_normals, const ConstPayload_t &payload,
    const ConstVec3_t &queries, Vec3_t &query_gradients,
    const nb::object &epsilon = nb::float_(0.0), const uint64_t stream = 0,
    const bool use_kahan = true, float epsilon_area_scale = 0.F, const std::string &dipole_kernel = "gaussian") -> void {
  if (points.device_id() != scaled_normals.device_id()) {
    throw std::runtime_error(
        "points and scaled_normals must be on the same CUDA device.");
  }
  if (points.device_id() != payload.device_id()) {
    throw std::runtime_error(
        "points and payload must be on the same CUDA device.");
  }
  if (points.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "points and grad_output must be on the same CUDA device.");
  }
  if (points.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "points and queries must be on the same CUDA device.");
  }
  if (points.device_id() != query_gradients.device_id()) {
    throw std::runtime_error(
        "points and query_gradients must be on the same CUDA device.");
  }
  if (points.shape(0) != scaled_normals.shape(0)) {
    throw std::runtime_error(
        "Shape of points must equal shape of scaled_normals.");
  }
  if (points.shape(0) != payload.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of points must equal shape[0] of payload.");
  }
  if (payload.shape(1) != grad_output.shape(1)) {
    throw std::runtime_error(
        "Shape[1] of payload must equal shape[1] of grad_output.");
  }
  if (queries.shape(0) != grad_output.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must equal shape[0] of grad_output.");
  }
  if (queries.shape(0) != query_gradients.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must equal shape[0] of query_gradients.");
  }
  if (query_gradients.shape(1) != 3) {
    throw std::runtime_error("Shape[1] of query_gradients must be 3.");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, points.shape(0),
                               points.device_id());
  brute_force_payload_field_grad_wrt_queries_point_normal_impl(
      grad_output.data(), points.data(), scaled_normals.data(), payload.data(),
      queries.data(), points.shape(0), queries.shape(0), payload.shape(1),
      query_gradients.data(), eps.scalar, points.device_id(), stream, use_kahan,
      eps.per_prim, eps.area_scale, parse_dipole_kernel(dipole_kernel));
}

auto brute_force_payload_field_grad_wrt_queries(
    const ConstPayload_t &grad_output, const ConstVec3_t &vertices,
    const TriangleIdx_t &triangle_indices, const ConstPayload_t &payload,
    const ConstVec3_t &queries, Vec3_t &query_gradients,
    const nb::object &epsilon = nb::float_(0.0), const uint64_t stream = 0,
    const bool use_kahan = true, float epsilon_area_scale = 0.F) -> void {
  if (vertices.device_id() != triangle_indices.device_id()) {
    throw std::runtime_error(
        "vertices and triangle_indices must be on the same CUDA device.");
  }
  if (vertices.device_id() != payload.device_id()) {
    throw std::runtime_error(
        "vertices and payload must be on the same CUDA device.");
  }
  if (vertices.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "vertices and grad_output must be on the same CUDA device.");
  }
  if (vertices.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "vertices and queries must be on the same CUDA device.");
  }
  if (vertices.device_id() != query_gradients.device_id()) {
    throw std::runtime_error(
        "vertices and query_gradients must be on the same CUDA device.");
  }
  if (triangle_indices.shape(0) != payload.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of triangle_indices must equal shape[0] of payload.");
  }
  if (payload.shape(1) != grad_output.shape(1)) {
    throw std::runtime_error(
        "Shape[1] of payload must equal shape[1] of grad_output.");
  }
  if (queries.shape(0) != grad_output.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must equal shape[0] of grad_output.");
  }
  if (queries.shape(0) != query_gradients.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must equal shape[0] of query_gradients.");
  }
  if (query_gradients.shape(1) != 3) {
    throw std::runtime_error("Shape[1] of query_gradients must be 3.");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                               triangle_indices.shape(0), vertices.device_id());
  brute_force_payload_field_grad_wrt_queries_mesh_impl(
      grad_output.data(), vertices.data(), triangle_indices.data(),
      payload.data(), queries.data(), triangle_indices.shape(0),
      queries.shape(0), vertices.shape(0), payload.shape(1),
      query_gradients.data(), eps.scalar, vertices.device_id(), stream,
      use_kahan, eps.per_prim, eps.area_scale);
}

auto brute_force_payload_field_grad_wrt_queries(
    const ConstPayload_t &grad_output, const Triangle_t &triangles,
    const ConstPayload_t &payload, const ConstVec3_t &queries,
    Vec3_t &query_gradients, const nb::object &epsilon = nb::float_(0.0),
    const uint64_t stream = 0, const bool use_kahan = true,
    float epsilon_area_scale = 0.F) -> void {
  if (triangles.device_id() != payload.device_id()) {
    throw std::runtime_error(
        "triangles and payload must be on the same CUDA device.");
  }
  if (triangles.device_id() != grad_output.device_id()) {
    throw std::runtime_error(
        "triangles and grad_output must be on the same CUDA device.");
  }
  if (triangles.device_id() != queries.device_id()) {
    throw std::runtime_error(
        "triangles and queries must be on the same CUDA device.");
  }
  if (triangles.device_id() != query_gradients.device_id()) {
    throw std::runtime_error(
        "triangles and query_gradients must be on the same CUDA device.");
  }
  if (triangles.shape(0) != payload.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of triangles must equal shape[0] of payload.");
  }
  if (payload.shape(1) != grad_output.shape(1)) {
    throw std::runtime_error(
        "Shape[1] of payload must equal shape[1] of grad_output.");
  }
  if (queries.shape(0) != grad_output.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must equal shape[0] of grad_output.");
  }
  if (queries.shape(0) != query_gradients.shape(0)) {
    throw std::runtime_error(
        "Shape[0] of queries must equal shape[0] of query_gradients.");
  }
  if (query_gradients.shape(1) != 3) {
    throw std::runtime_error("Shape[1] of query_gradients must be 3.");
  }
  auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, triangles.shape(0),
                               triangles.device_id());
  brute_force_payload_field_grad_wrt_queries_triangle_impl(
      grad_output.data(), triangles.data(), payload.data(), queries.data(),
      triangles.shape(0), queries.shape(0), payload.shape(1),
      query_gradients.data(), eps.scalar, triangles.device_id(), stream,
      use_kahan, eps.per_prim, eps.area_scale);
}

// Barnes-Hut Schemes
class WindingField {
public:
  // --- Triangle Mesh Constructor ---
  WindingField(const Triangle_t &triangles, const uint64_t stream) {
    m_impl_tri = WindingFieldImpl<Triangle>::CreateFromTriangles(
        triangles.data(), triangles.shape(0), triangles.device_id(), stream);
    is_backend_triangle = true;
  }

  WindingField(const ConstVec3_t &vertices,
               const TriangleIdx_t &triangle_indices, const uint64_t stream) {
    if (vertices.device_id() != triangle_indices.device_id()) {
      throw std::runtime_error(
          "Vertices and triangle_indices must be on the same CUDA device.");
    }
    m_impl_tri = WindingFieldImpl<Triangle>::CreateFromMesh(
        vertices.data(), vertices.shape(0), triangle_indices.data(),
        triangle_indices.shape(0), vertices.device_id(), stream);
    is_backend_triangle = true;
  }

  // --- Point Cloud Constructor ---
  WindingField(const ConstVec3_t &points, const ConstVec3_t &normals,
               const uint64_t stream) {
    if (points.device_id() != normals.device_id()) {
      throw std::runtime_error(
          "Points and Normals must be on the same CUDA device.");
    }
    if (points.shape(0) != normals.shape(0)) {
      throw std::runtime_error(
          "Shape of points must be equal to shape of normals.");
    }

    m_impl_pn = WindingFieldImpl<PointNormal>::CreateFromPoints(
        points.data(), normals.data(), points.shape(0), points.device_id(),
        stream);
    is_backend_triangle = false;
  }

  auto evaluate(const ConstVec3_t &queries, Scalar_t &out_winding_numbers,
                const float beta = -1.F,
                const nb::object &epsilon = nb::float_(0.0),
                const size_t stream = 0, float epsilon_area_scale = 0.F,
                const std::string &dipole_kernel = "gaussian") -> void {
    size_t n = queries.shape(0);
    const size_t geom_count =
        is_backend_triangle ? m_impl_tri->point_count()
                            : m_impl_pn->point_count();
    const int dev_id = is_backend_triangle ? m_impl_tri->device_id()
                                           : m_impl_pn->device_id();
    auto eps =
        parse_epsilon_arg(epsilon, epsilon_area_scale, geom_count, dev_id);

    if (is_backend_triangle) {
      m_impl_tri->evaluate(queries.data(), n, out_winding_numbers.data(), beta,
                           eps.scalar, stream, eps.per_prim, eps.area_scale);
    } else {
      m_impl_pn->evaluate(queries.data(), n, out_winding_numbers.data(), beta,
                          eps.scalar, stream, eps.per_prim, eps.area_scale,
                          parse_dipole_kernel(dipole_kernel));
    }
  }

  auto query_gradients(const ConstScalar_t &grad_output,
                       const ConstVec3_t &queries, Vec3_t &out_query_gradients,
                       const float beta = -1.F,
                       const nb::object &epsilon = nb::float_(0.0),
                       const size_t stream = 0, float epsilon_area_scale = 0.F,
                       const std::string &dipole_kernel = "gaussian") -> void {
    const size_t geom_count =
        is_backend_triangle ? m_impl_tri->point_count()
                            : m_impl_pn->point_count();
    const int dev_id = is_backend_triangle ? m_impl_tri->device_id()
                                           : m_impl_pn->device_id();
    auto eps =
        parse_epsilon_arg(epsilon, epsilon_area_scale, geom_count, dev_id);
    if (is_backend_triangle) {
      m_impl_tri->query_gradients(grad_output.data(), queries.data(),
                                  queries.shape(0), out_query_gradients.data(),
                                  beta, eps.scalar, stream, eps.per_prim,
                                  eps.area_scale);
    } else {
      m_impl_pn->query_gradients(grad_output.data(), queries.data(),
                                 queries.shape(0), out_query_gradients.data(),
                                 beta, eps.scalar, stream, eps.per_prim,
                                 eps.area_scale,
                                 parse_dipole_kernel(dipole_kernel));
    }
  }

  auto geometry_gradients(const ConstScalar_t &grad_output,
                          const ConstVec3_t &queries,
                          GradResult_t &out_gradients,
                          Scalar_t &epsilon_gradient, const float beta = -1.F,
                          const nb::object &epsilon = nb::float_(0.0),
                          const uint64_t stream = 0,
                          const bool exact_transpose = false,
                          float epsilon_area_scale = 0.F,
                          const std::string &dipole_kernel = "gaussian") const
      -> void {
    if (is_backend_triangle || !m_impl_pn) {
      throw std::runtime_error(
          "WindingField.geometry_gradients (two-stage adjoint) is supported "
          "for point clouds only; use WindingFieldAdjoint for meshes and "
          "triangle soups.");
    }
    if (queries.shape(0) != grad_output.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of queries must equal shape[0] of grad_output.");
    }
    if (queries.device_id() != grad_output.device_id() ||
        queries.device_id() != m_impl_pn->device_id() ||
        out_gradients.device_id() != m_impl_pn->device_id() ||
        epsilon_gradient.device_id() != m_impl_pn->device_id()) {
      throw std::runtime_error(
          "All tensors must be on the same CUDA device as the WindingField.");
    }
    if (out_gradients.shape(0) != m_impl_pn->point_count()) {
      throw std::runtime_error(
          "Shape[0] of out_gradients must equal the WindingField point count.");
    }
    if (out_gradients.shape(1) != 2 || out_gradients.shape(2) != 3) {
      throw std::runtime_error("Shape of out_gradients must be (N, 2, 3).");
    }
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                                 m_impl_pn->point_count(),
                                 m_impl_pn->device_id());
    validate_epsilon_gradient(epsilon_gradient, eps, m_impl_pn->point_count(),
                              m_impl_pn->device_id());
    m_impl_pn->geometry_gradients(
        grad_output.data(), queries.data(), queries.shape(0),
        out_gradients.data(), epsilon_gradient.data(), beta, eps.scalar, stream,
        exact_transpose, eps.per_prim, eps.area_scale,
        parse_dipole_kernel(dipole_kernel));
  }

  [[nodiscard]] auto twostage_view_checked(size_t expected_count,
                                           int expected_device) const
      -> TwoStageGeometryView {
    if (is_backend_triangle || !m_impl_pn) {
      throw std::runtime_error(
          "field passed for two-stage adjoint must be a point-cloud "
          "WindingField.");
    }
    if (m_impl_pn->device_id() != expected_device) {
      throw std::runtime_error(
          "field must be on the same CUDA device as the input geometry.");
    }
    if (m_impl_pn->point_count() != expected_count) {
      throw std::runtime_error(
          "field point count does not match the input geometry count.");
    }
    return m_impl_pn->twostage_view();
  }

  [[nodiscard]] auto dump() const -> std::string {
    std::string result;
    if (is_backend_triangle) {
      result += m_impl_tri->dump();
    } else {
      result += m_impl_pn->dump();
    }
    return result;
  }

private:
  // flag for used backend
  bool is_backend_triangle = false;
  std::unique_ptr<WindingFieldImpl<PointNormal>> m_impl_pn;
  std::unique_ptr<WindingFieldImpl<Triangle>> m_impl_tri;

  // Internal constructor used by factory methods
  explicit WindingField(std::unique_ptr<WindingFieldImpl<PointNormal>> backend)
      : m_impl_pn(std::move(backend)) {}
  explicit WindingField(std::unique_ptr<WindingFieldImpl<Triangle>> backend)
      : m_impl_tri(std::move(backend)) {}
};

class WindingFieldAdjoint {
public:
  WindingFieldAdjoint(const ConstVec3_t &queries,
                      const ConstScalar_t &grad_output,
                      const uint64_t stream = 0)
      : m_impl{WindingFieldAdjointImpl(queries.shape(0), queries.device_id(),
                                       stream)} {
    if (queries.shape(0) != grad_output.shape(0)) {
      throw std::runtime_error(
          "There have to be the same number of queries as grad_output!");
    }
    if (queries.device_id() != grad_output.device_id()) {
      throw std::runtime_error(
          "queries and grad_output has to be on the same device.");
    }
    m_impl.init(queries.data(), grad_output.data());
  }

  ~WindingFieldAdjoint() = default;

  // PointNormal
  auto point_normal_gradients(
      const ConstVec3_t &points, const ConstVec3_t &scaled_normals,
      GradResult_t &output_gradients, Scalar_t &epsilon_gradient,
      float beta = -1.F, const nb::object &epsilon = nb::float_(0.0),
      const uint64_t stream = 0, const std::string &method = "auto",
      const bool exact_transpose = false, const WindingField *field = nullptr,
      float epsilon_area_scale = 0.F,
      const std::string &dipole_kernel = "gaussian") -> void {
    if (points.device_id() != scaled_normals.device_id()) {
      throw std::runtime_error(
          "points and scaled_normals must be on the same CUDA device.");
    }
    if (points.device_id() != output_gradients.device_id()) {
      throw std::runtime_error(
          "points and output_gradients must be on the same CUDA device.");
    }
    if (points.shape(0) != scaled_normals.shape(0)) {
      throw std::runtime_error(
          "Shape of points must be equal to shape of normals.");
    }
    if (points.shape(0) != output_gradients.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of points must be equal to shape[0] of output_gradients");
    }
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, points.shape(0),
                                 points.device_id());
    validate_epsilon_gradient(epsilon_gradient, eps, points.shape(0),
                              points.device_id());
    const AdjointMethod parsed_method = parse_adjoint_method(method);
    TwoStageGeometryView view{};
    const TwoStageGeometryView *view_ptr = nullptr;
    if (field != nullptr) {
      view = field->twostage_view_checked(points.shape(0), points.device_id());
      view_ptr = &view;
    }
    m_impl.point_normal_gradients(
        points.data(), scaled_normals.data(), points.shape(0),
        output_gradients.data(), epsilon_gradient.data(), beta, eps.scalar,
        stream, /*compute_geometry=*/true, parsed_method, exact_transpose,
        view_ptr, eps.per_prim, eps.area_scale,
        parse_dipole_kernel(dipole_kernel));
  }

  // Mesh
  auto mesh_gradients(const ConstVec3_t &vertices,
                      const TriangleIdx_t &triangle_indices,
                      VertexGradResult_t &output_gradients,
                      Scalar_t &epsilon_gradient, float beta = -1.F,
                      const nb::object &epsilon = nb::float_(0.0),
                      const uint64_t stream = 0, float epsilon_area_scale = 0.F)
      -> void {

    if (vertices.device_id() != triangle_indices.device_id()) {
      throw std::runtime_error(
          "vertices and triangle_indices must be on the same CUDA device.");
    }
    if (vertices.device_id() != output_gradients.device_id()) {
      throw std::runtime_error(
          "vertices and queries must be on the same CUDA device.");
    }
    if (vertices.shape(0) != output_gradients.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of vertices must be equal to shape[0] of output_gradients");
    }
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                                 triangle_indices.shape(0),
                                 vertices.device_id());
    validate_epsilon_gradient(epsilon_gradient, eps, triangle_indices.shape(0),
                              vertices.device_id());
    m_impl.mesh_gradients(vertices.data(), triangle_indices.data(),
                          vertices.shape(0), triangle_indices.shape(0),
                          output_gradients.data(), epsilon_gradient.data(),
                          beta, eps.scalar, stream, true, eps.per_prim,
                          eps.area_scale);
  }
  // Triangles
  auto triangle_gradients(const Triangle_t &triangles,
                          GradResult_t &output_gradients,
                          Scalar_t &epsilon_gradient, float beta = -1.F,
                          const nb::object &epsilon = nb::float_(0.0),
                          const uint64_t stream = 0,
                          float epsilon_area_scale = 0.F) -> void {
    if (triangles.device_id() != output_gradients.device_id()) {
      throw std::runtime_error(
          "triangles and output_gradients must be on the same CUDA device.");
    }
    if (triangles.shape(0) != output_gradients.shape(0)) {
      throw std::runtime_error("Shape[0] of triangles must be equal to "
                               "shape[0] of output_gradients");
    }
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                                 triangles.shape(0), triangles.device_id());
    validate_epsilon_gradient(epsilon_gradient, eps, triangles.shape(0),
                              triangles.device_id());

    m_impl.triangle_gradients(triangles.data(), triangles.shape(0),
                              output_gradients.data(), epsilon_gradient.data(),
                              beta, eps.scalar, stream, true, eps.per_prim,
                              eps.area_scale);
  }

  // Epsilon-only gradients (no per-primitive output accumulation or scatter)
  auto point_normal_epsilon_gradient(
      const ConstVec3_t &points, const ConstVec3_t &scaled_normals,
      Scalar_t &epsilon_gradient, float beta = -1.F,
      const nb::object &epsilon = nb::float_(0.0), const uint64_t stream = 0,
      float epsilon_area_scale = 0.F,
      const std::string &dipole_kernel = "gaussian") -> void {
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, points.shape(0),
                                 points.device_id());
    validate_epsilon_gradient(epsilon_gradient, eps, points.shape(0),
                              points.device_id());
    m_impl.point_normal_gradients(
        points.data(), scaled_normals.data(), points.shape(0), nullptr,
        epsilon_gradient.data(), beta, eps.scalar, stream, false,
        AdjointMethod::Auto, false, nullptr, eps.per_prim, eps.area_scale,
        parse_dipole_kernel(dipole_kernel));
  }
  auto mesh_epsilon_gradient(const ConstVec3_t &vertices,
                             const TriangleIdx_t &triangle_indices,
                             Scalar_t &epsilon_gradient, float beta = -1.F,
                             const nb::object &epsilon = nb::float_(0.0),
                             const uint64_t stream = 0,
                             float epsilon_area_scale = 0.F) -> void {
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                                 triangle_indices.shape(0),
                                 vertices.device_id());
    validate_epsilon_gradient(epsilon_gradient, eps, triangle_indices.shape(0),
                              vertices.device_id());
    m_impl.mesh_gradients(vertices.data(), triangle_indices.data(),
                          vertices.shape(0), triangle_indices.shape(0), nullptr,
                          epsilon_gradient.data(), beta, eps.scalar, stream,
                          false, eps.per_prim, eps.area_scale);
  }
  auto triangle_epsilon_gradient(const Triangle_t &triangles,
                                 Scalar_t &epsilon_gradient, float beta = -1.F,
                                 const nb::object &epsilon = nb::float_(0.0),
                                 const uint64_t stream = 0,
                                 float epsilon_area_scale = 0.F) -> void {
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                                 triangles.shape(0), triangles.device_id());
    validate_epsilon_gradient(epsilon_gradient, eps, triangles.shape(0),
                              triangles.device_id());
    m_impl.triangle_gradients(triangles.data(), triangles.shape(0), nullptr,
                              epsilon_gradient.data(), beta, eps.scalar, stream,
                              false, eps.per_prim, eps.area_scale);
  }

  [[nodiscard]] auto dump() const -> std::string {
    std::string result = m_impl.dump();
    return result;
  }

private:
  WindingFieldAdjointImpl m_impl;
};

// =========================================================================
// Type-erasure layer for PayloadWindingNumbersBackend.
//
// The backend is templated on both Geometry (PointNormal / Triangle) and D
// (one of 9 buckets). The Python-facing PayloadField must handle both at
// runtime, so we route every call through a small virtual interface.
//
// The virtual call overhead is irrelevant: compute() dispatches a ~1ms
// kernel launch, and query_gradients the same. The interface pays
// for itself with zero measurable cost.
// =========================================================================

class IPayloadBackendBase {
public:
  virtual ~IPayloadBackendBase() = default;

  [[nodiscard]] virtual auto dimension() const -> uint32_t = 0;

  virtual auto evaluate(
      const float *queries, size_t query_count, float *out_payload, float beta,
      float epsilon, size_t stream, bool use_kahan = false,
      const float *per_prim_eps = nullptr, float eps_area_scale = 0.F,
      DipoleKernel dipole_kernel = DipoleKernel::Gaussian) const -> void = 0;

  virtual auto query_gradients(
      const float *grad_output, const float *queries, size_t query_count,
      float *out_query_gradients, float beta, float epsilon, size_t stream,
      bool use_kahan = false, const float *per_prim_eps = nullptr,
      float eps_area_scale = 0.F,
      DipoleKernel dipole_kernel = DipoleKernel::Gaussian) const -> void = 0;

  virtual auto payload_gradients(
      const float *grad_output, const float *queries, size_t query_count,
      float *out_gradients, float beta, float epsilon, size_t stream,
      const float *per_prim_eps = nullptr, float eps_area_scale = 0.F,
      DipoleKernel dipole_kernel = DipoleKernel::Gaussian) const -> void = 0;

  [[nodiscard]] virtual auto point_count() const -> size_t = 0;
  [[nodiscard]] virtual auto device_id() const -> int = 0;
  [[nodiscard]] virtual auto twostage_view() const -> TwoStageGeometryView = 0;

  [[nodiscard]] virtual auto dump() const -> std::string = 0;
};

template <IsGeometry Geometry, uint32_t D_bucket>
class PayloadBackendImpl final : public IPayloadBackendBase {
public:
  PayloadBackendImpl(std::unique_ptr<PayloadFieldImpl<Geometry, D_bucket>> impl,
                     uint32_t d_user)
      : m_impl(std::move(impl)), m_dim_user(d_user) {}

  [[nodiscard]] auto dimension() const -> uint32_t override {
    return m_dim_user;
  }

  auto evaluate(const float *queries, size_t query_count, float *out_payload,
                float beta, float epsilon, size_t stream,
                bool use_kahan = false, const float *per_prim_eps = nullptr,
                float eps_area_scale = 0.F,
                DipoleKernel dipole_kernel = DipoleKernel::Gaussian) const
      -> void override {
    m_impl->evaluate(queries, query_count, out_payload, beta, epsilon, stream,
                     use_kahan, per_prim_eps, eps_area_scale, dipole_kernel);
  }

  auto query_gradients(
      const float *grad_output, const float *queries, size_t query_count,
      float *out_query_gradients, float beta, float epsilon, size_t stream,
      bool use_kahan = false, const float *per_prim_eps = nullptr,
      float eps_area_scale = 0.F,
      DipoleKernel dipole_kernel = DipoleKernel::Gaussian) const
      -> void override {
    m_impl->query_gradients(grad_output, queries, query_count,
                            out_query_gradients, beta, epsilon, stream,
                            use_kahan, per_prim_eps, eps_area_scale,
                            dipole_kernel);
  }

  auto payload_gradients(
      const float *grad_output, const float *queries, size_t query_count,
      float *out_gradients, float beta, float epsilon, size_t stream,
      const float *per_prim_eps = nullptr, float eps_area_scale = 0.F,
      DipoleKernel dipole_kernel = DipoleKernel::Gaussian) const
      -> void override {
    if constexpr (std::is_same_v<Geometry, PointNormal>) {
      m_impl->payload_gradients(grad_output, queries, query_count,
                                out_gradients, beta, epsilon, stream,
                                per_prim_eps, eps_area_scale, dipole_kernel);
    } else {
      throw std::runtime_error(
          "PayloadField.payload_gradients (two-stage adjoint) is supported "
          "for point clouds only; use PayloadFieldAdjoint for meshes and "
          "triangle soups.");
    }
  }

  [[nodiscard]] auto point_count() const -> size_t override {
    return m_impl->point_count();
  }

  [[nodiscard]] auto device_id() const -> int override {
    return m_impl->device_id();
  }

  [[nodiscard]] auto twostage_view() const -> TwoStageGeometryView override {
    if constexpr (std::is_same_v<Geometry, PointNormal>) {
      return m_impl->twostage_view();
    } else {
      throw std::runtime_error(
          "field passed for two-stage adjoint must be a point-cloud "
          "WindingField or PayloadField.");
    }
  }

  [[nodiscard]] auto dump() const -> std::string override {
    return m_impl->dump();
  }

private:
  std::unique_ptr<PayloadFieldImpl<Geometry, D_bucket>> m_impl;
  uint32_t m_dim_user;
};

// Returns the smallest supported bucket >= d_user.
// Throws if d_user is outside [1, 128].
auto resolve_payload_bucket(uint64_t d_user) -> uint32_t {
  if (d_user < 1 || d_user > 128) {
    throw std::runtime_error(std::format(
        "Payload dimensionality D={} is out of range. Must be in [1, 128].",
        d_user));
  }
  return payload_d_bucket(static_cast<uint32_t>(d_user)); // existing helper
}

template <typename F>
auto dispatch_payload_dim(uint32_t d, F &&f)
    -> std::unique_ptr<IPayloadBackendBase> {
  switch (d) {
  case 1:
    return f.template operator()<1>();
  case 2:
    return f.template operator()<2>();
  case 3:
    return f.template operator()<3>();
  case 4:
    return f.template operator()<4>();
  case 8:
    return f.template operator()<8>();
  case 16:
    return f.template operator()<16>();
  case 32:
    return f.template operator()<32>();
  case 64:
    return f.template operator()<64>();
  case 128:
    return f.template operator()<128>();
  default:
    throw std::runtime_error("dispatch_payload_dim: unreachable");
  }
}

// =========================================================================
// PayloadField — user-facing engine
// =========================================================================

class PayloadField {
public:
  // --- Triangle soup ---
  PayloadField(const Triangle_t &triangles, const ConstPayload_t &payload,
               const uint64_t stream = 0)
      : m_impl{make_triangle_impl(triangles, payload, stream)} {}

  // --- Shared-vertex mesh ---
  PayloadField(const ConstVec3_t &vertices,
               const TriangleIdx_t &triangle_indices,
               const ConstPayload_t &payload, const uint64_t stream = 0)
      : m_impl{make_mesh_impl(vertices, triangle_indices, payload, stream)} {}

  // --- Point cloud ---
  PayloadField(const ConstVec3_t &points, const ConstVec3_t &scaled_normals,
               const ConstPayload_t &payload, const uint64_t stream = 0)
      : m_impl{make_point_impl(points, scaled_normals, payload, stream)} {}

  // --- Forward ---
  auto evaluate(const ConstVec3_t &queries, Payload_t &out_payload,
                float beta = -1.F, const nb::object &epsilon = nb::float_(0.0),
                const uint64_t stream = 0, const bool use_kahan = false,
                float epsilon_area_scale = 0.F,
                const std::string &dipole_kernel = "gaussian") const -> void {
    if (out_payload.shape(0) != queries.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of queries must equal shape[0] of out_payload.");
    }
    if (out_payload.shape(1) != m_impl->dimension()) {
      throw std::runtime_error(
          std::format("Shape[1] of out_payload ({}) must equal payload D ({}).",
                      out_payload.shape(1), m_impl->dimension()));
    }
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                                 m_impl->point_count(), m_impl->device_id());
    m_impl->evaluate(queries.data(), queries.shape(0), out_payload.data(), beta,
                     eps.scalar, stream, use_kahan, eps.per_prim,
                     eps.area_scale, parse_dipole_kernel(dipole_kernel));
  }

  // --- Query gradients ---
  auto query_gradients(const ConstPayload_t &grad_output,
                       const ConstVec3_t &queries, Vec3_t &out_query_gradients,
                       float beta = -1.F,
                       const nb::object &epsilon = nb::float_(0.0),
                       const uint64_t stream = 0, bool use_kahan = false,
                       float epsilon_area_scale = 0.F,
                       const std::string &dipole_kernel = "gaussian") const
      -> void {
    if (grad_output.shape(0) != queries.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of grad_output must equal shape[0] of queries.");
    }
    if (grad_output.shape(1) != m_impl->dimension()) {
      throw std::runtime_error(
          std::format("Shape[1] of grad_output ({}) must equal payload D ({}).",
                      grad_output.shape(1), m_impl->dimension()));
    }
    if (out_query_gradients.shape(0) != queries.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of out_query_gradients must equal shape[0] of queries.");
    }
    if (out_query_gradients.shape(1) != 3) {
      throw std::runtime_error("Shape[1] of out_query_gradients must be 3.");
    }
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                                 m_impl->point_count(), m_impl->device_id());
    m_impl->query_gradients(grad_output.data(), queries.data(),
                            queries.shape(0), out_query_gradients.data(), beta,
                            eps.scalar, stream, use_kahan, eps.per_prim,
                            eps.area_scale, parse_dipole_kernel(dipole_kernel));
  }

  // --- Two-stage payload gradients (point clouds, D <= 8) ---
  auto payload_gradients(const ConstPayload_t &grad_output,
                         const ConstVec3_t &queries, Payload_t &out_gradients,
                         float beta = -1.F,
                         const nb::object &epsilon = nb::float_(0.0),
                         const uint64_t stream = 0,
                         float epsilon_area_scale = 0.F,
                         const std::string &dipole_kernel = "gaussian") const
      -> void {
    if (grad_output.shape(0) != queries.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of grad_output must equal shape[0] of queries.");
    }
    if (grad_output.shape(1) != m_impl->dimension()) {
      throw std::runtime_error(
          std::format("Shape[1] of grad_output ({}) must equal payload D ({}).",
                      grad_output.shape(1), m_impl->dimension()));
    }
    if (out_gradients.shape(0) != m_impl->point_count()) {
      throw std::runtime_error(
          "Shape[0] of out_gradients must equal the PayloadField point count.");
    }
    if (out_gradients.shape(1) != m_impl->dimension()) {
      throw std::runtime_error(std::format(
          "Shape[1] of out_gradients ({}) must equal payload D ({}).",
          out_gradients.shape(1), m_impl->dimension()));
    }
    if (queries.device_id() != m_impl->device_id() ||
        grad_output.device_id() != m_impl->device_id() ||
        out_gradients.device_id() != m_impl->device_id()) {
      throw std::runtime_error(
          "All tensors must be on the same CUDA device as the PayloadField.");
    }
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                                 m_impl->point_count(), m_impl->device_id());
    m_impl->payload_gradients(grad_output.data(), queries.data(),
                              queries.shape(0), out_gradients.data(), beta,
                              eps.scalar, stream, eps.per_prim, eps.area_scale,
                              parse_dipole_kernel(dipole_kernel));
  }

  [[nodiscard]] auto twostage_view_checked(size_t expected_count,
                                           int expected_device) const
      -> TwoStageGeometryView {
    if (m_impl->device_id() != expected_device) {
      throw std::runtime_error(
          "field must be on the same CUDA device as the input geometry.");
    }
    if (m_impl->point_count() != expected_count) {
      throw std::runtime_error(
          "field point count does not match the input geometry count.");
    }
    return m_impl->twostage_view();
  }

  [[nodiscard]] auto dump() const -> std::string { return m_impl->dump(); }

  [[nodiscard]] auto dimension() const -> uint32_t {
    return m_impl->dimension();
  }

private:
  static auto make_triangle_impl(const Triangle_t &triangles,
                                 const ConstPayload_t &payload, uint64_t stream)
      -> std::unique_ptr<IPayloadBackendBase> {
    const auto d_user = static_cast<uint32_t>(payload.shape(1));
    const uint32_t d_bucket = resolve_payload_bucket(d_user);
    return dispatch_payload_dim(
        d_bucket, [&]<uint32_t D>() -> std::unique_ptr<IPayloadBackendBase> {
          auto impl = PayloadFieldImpl<Triangle, D>::CreateFromTriangles(
              triangles.data(), payload.data(), triangles.shape(0), d_user,
              triangles.device_id(), stream);
          return std::make_unique<PayloadBackendImpl<Triangle, D>>(
              std::move(impl), d_user);
        });
  }

  static auto make_mesh_impl(const ConstVec3_t &vertices,
                             const TriangleIdx_t &triangle_indices,
                             const ConstPayload_t &payload, uint64_t stream)
      -> std::unique_ptr<IPayloadBackendBase> {
    const auto d_user = static_cast<uint32_t>(payload.shape(1));
    const uint32_t d_bucket = resolve_payload_bucket(d_user);
    return dispatch_payload_dim(
        d_bucket, [&]<uint32_t D>() -> std::unique_ptr<IPayloadBackendBase> {
          auto impl = PayloadFieldImpl<Triangle, D>::CreateFromMesh(
              vertices.data(), vertices.shape(0), triangle_indices.data(),
              payload.data(), triangle_indices.shape(0), d_user,
              vertices.device_id(), stream);
          return std::make_unique<PayloadBackendImpl<Triangle, D>>(
              std::move(impl), d_user);
        });
  }

  static auto make_point_impl(const ConstVec3_t &points,
                              const ConstVec3_t &scaled_normals,
                              const ConstPayload_t &payload, uint64_t stream)
      -> std::unique_ptr<IPayloadBackendBase> {
    const auto d_user = static_cast<uint32_t>(payload.shape(1));
    const uint32_t d_bucket = resolve_payload_bucket(d_user);
    return dispatch_payload_dim(
        d_bucket, [&]<uint32_t D>() -> std::unique_ptr<IPayloadBackendBase> {
          auto impl = PayloadFieldImpl<PointNormal, D>::CreateFromPoints(
              points.data(), scaled_normals.data(), payload.data(),
              points.shape(0), d_user, points.device_id(), stream);
          return std::make_unique<PayloadBackendImpl<PointNormal, D>>(
              std::move(impl), d_user);
        });
  }

  std::unique_ptr<IPayloadBackendBase> m_impl;
};

// =========================================================================
// Type-erasure layer for PayloadFieldAdjoint.
// =========================================================================
class IPayloadFieldAdjointBase {
public:
  virtual ~IPayloadFieldAdjointBase() = default;

  [[nodiscard]] virtual auto dimension() const -> uint32_t = 0;

  virtual auto
  point_normal_gradients(const float *points, const float *scaled_normals,
                         const float *payload, size_t geometry_count,
                         float *gradients, float *epsilon_gradient, float beta,
                         float epsilon, size_t stream, bool use_kahan,
                         const float *per_prim_eps = nullptr,
                         float eps_area_scale = 0.F,
                         DipoleKernel dipole_kernel = DipoleKernel::Gaussian)
      const -> void = 0;

  virtual auto triangle_gradients(const float *triangles, const float *payload,
                                  size_t geometry_count, float *gradients,
                                  float *epsilon_gradient, float beta,
                                  float epsilon, size_t stream, bool use_kahan,
                                  const float *per_prim_eps = nullptr,
                                  float eps_area_scale = 0.F) const -> void = 0;

  virtual auto mesh_gradients(const float *vertices,
                              const uint32_t *triangle_indices,
                              const float *payload, size_t vertex_count,
                              size_t triangle_count, float *vertex_gradients,
                              float *epsilon_gradient, float beta,
                              float epsilon, size_t stream, bool use_kahan,
                              const float *per_prim_eps = nullptr,
                              float eps_area_scale = 0.F) const -> void = 0;

  // Gradient w.r.t. the payload: out[i, :] = sum_j w_i(q_j) * g_j.
  virtual auto payload_gradients_point_normal(
      const float *points, const float *scaled_normals, size_t geometry_count,
      float *payload_gradients, float beta, float epsilon, size_t stream,
      bool use_kahan, AdjointMethod method,
      const TwoStageGeometryView *geometry_view,
      const float *per_prim_eps = nullptr, float eps_area_scale = 0.F,
      DipoleKernel dipole_kernel = DipoleKernel::Gaussian) const -> void = 0;

  virtual auto payload_gradients_triangle(const float *triangles,
                                          size_t geometry_count,
                                          float *payload_gradients, float beta,
                                          float epsilon, size_t stream,
                                          bool use_kahan,
                                          const float *per_prim_eps = nullptr,
                                          float eps_area_scale = 0.F) const
      -> void = 0;

  virtual auto payload_gradients_mesh(const float *vertices,
                                      const uint32_t *triangle_indices,
                                      size_t triangle_count,
                                      float *payload_gradients, float beta,
                                      float epsilon, size_t stream,
                                      bool use_kahan,
                                      const float *per_prim_eps = nullptr,
                                      float eps_area_scale = 0.F) const
      -> void = 0;

  [[nodiscard]] virtual auto dump() const -> std::string = 0;
};

template <IsGeometry Geometry, uint32_t D_bucket>
class PayloadFieldBackendImpl final : public IPayloadFieldAdjointBase {
public:
  PayloadFieldBackendImpl(
      std::unique_ptr<PayloadFieldAdjointImpl<Geometry, D_bucket>> impl,
      uint32_t d_user)
      : m_impl(std::move(impl)), m_dim_user(d_user) {}

  [[nodiscard]] auto dimension() const -> uint32_t override {
    return m_dim_user;
  }

  auto point_normal_gradients(
      const float *points, const float *scaled_normals, const float *payload,
      size_t geometry_count, float *gradients, float *epsilon_gradient,
      float beta, float epsilon, size_t stream, bool use_kahan,
      const float *per_prim_eps = nullptr, float eps_area_scale = 0.F,
      DipoleKernel dipole_kernel = DipoleKernel::Gaussian) const
      -> void override {
    if constexpr (std::is_same_v<Geometry, PointNormal>) {
      m_impl->evaluate(reinterpret_cast<const Vec3 *>(points),
                       reinterpret_cast<const Vec3 *>(scaled_normals), payload,
                       geometry_count, gradients, epsilon_gradient, beta,
                       epsilon, stream, use_kahan, per_prim_eps,
                       eps_area_scale, dipole_kernel);
    } else {
      throw std::runtime_error(
          "point_normal_gradients called on a triangle-typed backend.");
    }
  }

  auto triangle_gradients(const float *triangles, const float *payload,
                          size_t geometry_count, float *gradients,
                          float *epsilon_gradient, float beta, float epsilon,
                          size_t stream, bool use_kahan,
                          const float *per_prim_eps = nullptr,
                          float eps_area_scale = 0.F) const -> void override {
    if constexpr (std::is_same_v<Geometry, Triangle>) {
      m_impl->evaluate(reinterpret_cast<const Triangle *>(triangles), payload,
                       geometry_count, gradients, epsilon_gradient, beta,
                       epsilon, stream, use_kahan, per_prim_eps,
                       eps_area_scale);
    } else {
      throw std::runtime_error(
          "triangle_gradients called on a point-normal-typed backend.");
    }
  }

  auto mesh_gradients(const float *vertices, const uint32_t *triangle_indices,
                      const float *payload, size_t vertex_count,
                      size_t triangle_count, float *vertex_gradients,
                      float *epsilon_gradient, float beta, float epsilon,
                      size_t stream, bool use_kahan,
                      const float *per_prim_eps = nullptr,
                      float eps_area_scale = 0.F) const -> void override {
    if constexpr (std::is_same_v<Geometry, Triangle>) {
      m_impl->evaluate(vertices, triangle_indices, payload, vertex_count,
                       triangle_count, vertex_gradients, epsilon_gradient, beta,
                       epsilon, stream, use_kahan, per_prim_eps,
                       eps_area_scale);
    } else {
      throw std::runtime_error(
          "mesh_gradients called on a point-normal-typed backend.");
    }
  }

  auto payload_gradients_point_normal(
      const float *points, const float *scaled_normals, size_t geometry_count,
      float *payload_gradients, float beta, float epsilon, size_t stream,
      bool use_kahan, AdjointMethod method,
      const TwoStageGeometryView *geometry_view,
      const float *per_prim_eps = nullptr, float eps_area_scale = 0.F,
      DipoleKernel dipole_kernel = DipoleKernel::Gaussian) const
      -> void override {
    if constexpr (std::is_same_v<Geometry, PointNormal>) {
      m_impl->payload_gradients(reinterpret_cast<const Vec3 *>(points),
                                reinterpret_cast<const Vec3 *>(scaled_normals),
                                geometry_count, payload_gradients, beta,
                                epsilon, stream, use_kahan, method,
                                geometry_view, per_prim_eps, eps_area_scale,
                                dipole_kernel);
    } else {
      throw std::runtime_error("payload_gradients_point_normal called "
                               "on a triangle-typed backend.");
    }
  }

  auto payload_gradients_triangle(const float *triangles, size_t geometry_count,
                                  float *payload_gradients, float beta,
                                  float epsilon, size_t stream, bool use_kahan,
                                  const float *per_prim_eps = nullptr,
                                  float eps_area_scale = 0.F) const
      -> void override {
    if constexpr (std::is_same_v<Geometry, Triangle>) {
      m_impl->payload_gradients(reinterpret_cast<const Triangle *>(triangles),
                                geometry_count, payload_gradients, beta,
                                epsilon, stream, use_kahan, per_prim_eps,
                                eps_area_scale);
    } else {
      throw std::runtime_error("payload_gradients_triangle called "
                               "on a point-normal-typed backend.");
    }
  }

  auto payload_gradients_mesh(const float *vertices,
                              const uint32_t *triangle_indices,
                              size_t triangle_count, float *payload_gradients,
                              float beta, float epsilon, size_t stream,
                              bool use_kahan,
                              const float *per_prim_eps = nullptr,
                              float eps_area_scale = 0.F) const
      -> void override {
    if constexpr (std::is_same_v<Geometry, Triangle>) {
      m_impl->payload_gradients(vertices, triangle_indices, triangle_count,
                                payload_gradients, beta, epsilon, stream,
                                use_kahan, per_prim_eps, eps_area_scale);
    } else {
      throw std::runtime_error("payload_gradients_mesh called on a "
                               "point-normal-typed backend.");
    }
  }

  [[nodiscard]] auto dump() const -> std::string override {
    return m_impl->dump();
  }

private:
  std::unique_ptr<PayloadFieldAdjointImpl<Geometry, D_bucket>> m_impl;
  uint32_t m_dim_user;
};

// =========================================================================
// PayloadFieldAdjoint — Python-facing engine.
//
// Constructed with (queries, grad_output), which are shared across both
// geometries. The two underlying C++ backends are built lazily on the first
// compute call of their respective geometry, so the typical "only triangles"
// or "only point clouds" use case never pays for a second query-BVH build.
// =========================================================================

class PayloadFieldAdjoint {
public:
  PayloadFieldAdjoint(const ConstVec3_t &queries,
                      const ConstPayload_t &grad_output,
                      const uint64_t stream = 0)
      : m_queries{queries}, m_grad_output{grad_output},
        m_d_user{static_cast<uint32_t>(grad_output.shape(1))},
        m_d_bucket{resolve_payload_bucket(m_d_user)},
        m_device_id{queries.device_id()}, m_stream{stream} {
    if (queries.shape(0) != grad_output.shape(0)) {
      throw std::runtime_error(
          "Number of queries must match the number of grad_output rows.");
    }
    if (queries.device_id() != grad_output.device_id()) {
      throw std::runtime_error(
          "queries and grad_output must be on the same CUDA device.");
    }
  }

  ~PayloadFieldAdjoint() = default;

  // --- PointNormal ---
  auto point_normal_gradients(
      const ConstVec3_t &points, const ConstVec3_t &scaled_normals,
      const ConstPayload_t &payload, GradResult_t &out_gradients,
      Scalar_t &epsilon_gradient, float beta = -1.F,
      const nb::object &epsilon = nb::float_(0.0), const uint64_t stream = 0,
      bool use_kahan = false, float epsilon_area_scale = 0.F,
      const std::string &dipole_kernel = "gaussian") -> void {
    if (points.device_id() != scaled_normals.device_id()) {
      throw std::runtime_error(
          "points and scaled_normals must be on the same CUDA device.");
    }
    if (points.device_id() != payload.device_id()) {
      throw std::runtime_error(
          "points and payload must be on the same CUDA device.");
    }
    if (points.device_id() != out_gradients.device_id()) {
      throw std::runtime_error(
          "points and out_gradients must be on the same CUDA device.");
    }
    if (points.shape(0) != scaled_normals.shape(0)) {
      throw std::runtime_error(
          "Shape of points must equal shape of scaled_normals.");
    }
    if (points.shape(0) != payload.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of points must equal shape[0] of payload.");
    }
    if (payload.shape(1) != m_d_user) {
      throw std::runtime_error(
          std::format("Shape[1] of payload ({}) does not match engine D ({}).",
                      payload.shape(1), m_d_user));
    }
    if (points.shape(0) != out_gradients.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of points must equal shape[0] of out_gradients.");
    }
    if (out_gradients.shape(1) != 2 || out_gradients.shape(2) != 3) {
      throw std::runtime_error("Shape of out_gradients must be (N, 2, 3).");
    }
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, points.shape(0),
                                 points.device_id());
    validate_epsilon_gradient(epsilon_gradient, eps, points.shape(0),
                              points.device_id());
    ensure_pn_backend();
    m_pn_impl->point_normal_gradients(
        points.data(), scaled_normals.data(), payload.data(), points.shape(0),
        out_gradients.data(), epsilon_gradient.data(), beta, eps.scalar, stream,
        use_kahan, eps.per_prim, eps.area_scale,
        parse_dipole_kernel(dipole_kernel));
  }

  // --- Triangle soup ---
  auto triangle_gradients(const Triangle_t &triangles,
                          const ConstPayload_t &payload,
                          GradResult_t &out_gradients,
                          Scalar_t &epsilon_gradient, float beta = -1.F,
                          const nb::object &epsilon = nb::float_(0.0),
                          const uint64_t stream = 0, bool use_kahan = false,
                          float epsilon_area_scale = 0.F) -> void {
    if (triangles.device_id() != payload.device_id()) {
      throw std::runtime_error(
          "triangles and payload must be on the same CUDA device.");
    }
    if (triangles.device_id() != out_gradients.device_id()) {
      throw std::runtime_error(
          "triangles and out_gradients must be on the same CUDA device.");
    }
    if (triangles.shape(0) != payload.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of triangles must equal shape[0] of payload.");
    }
    if (payload.shape(1) != m_d_user) {
      throw std::runtime_error(
          std::format("Shape[1] of payload ({}) does not match engine D ({}).",
                      payload.shape(1), m_d_user));
    }
    if (triangles.shape(0) != out_gradients.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of triangles must equal shape[0] of out_gradients.");
    }
    if (out_gradients.shape(1) != 3 || out_gradients.shape(2) != 3) {
      throw std::runtime_error("Shape of out_gradients must be (N, 3, 3).");
    }
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                                 triangles.shape(0), triangles.device_id());
    validate_epsilon_gradient(epsilon_gradient, eps, triangles.shape(0),
                              triangles.device_id());
    ensure_tri_backend();
    m_tri_impl->triangle_gradients(triangles.data(), payload.data(),
                                   triangles.shape(0), out_gradients.data(),
                                   epsilon_gradient.data(), beta, eps.scalar,
                                   stream, use_kahan, eps.per_prim,
                                   eps.area_scale);
  }

  // --- Mesh ---
  auto mesh_gradients(const ConstVec3_t &vertices,
                      const TriangleIdx_t &triangle_indices,
                      const ConstPayload_t &payload,
                      VertexGradResult_t &out_gradients,
                      Scalar_t &epsilon_gradient, float beta = -1.F,
                      const nb::object &epsilon = nb::float_(0.0),
                      const uint64_t stream = 0, bool use_kahan = false,
                      float epsilon_area_scale = 0.F) -> void {
    if (vertices.device_id() != triangle_indices.device_id()) {
      throw std::runtime_error(
          "vertices and triangle_indices must be on the same CUDA device.");
    }
    if (vertices.device_id() != payload.device_id()) {
      throw std::runtime_error(
          "vertices and payload must be on the same CUDA device.");
    }
    if (vertices.device_id() != out_gradients.device_id()) {
      throw std::runtime_error(
          "vertices and out_gradients must be on the same CUDA device.");
    }
    if (triangle_indices.shape(0) != payload.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of triangle_indices must equal shape[0] of payload.");
    }
    if (payload.shape(1) != m_d_user) {
      throw std::runtime_error(
          std::format("Shape[1] of payload ({}) does not match engine D ({}).",
                      payload.shape(1), m_d_user));
    }
    if (vertices.shape(0) != out_gradients.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of vertices must equal shape[0] of out_gradients.");
    }
    if (out_gradients.shape(1) != 3) {
      throw std::runtime_error("Shape[1] of out_gradients must be 3.");
    }
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                                 triangle_indices.shape(0),
                                 vertices.device_id());
    validate_epsilon_gradient(epsilon_gradient, eps, triangle_indices.shape(0),
                              vertices.device_id());
    ensure_tri_backend();
    m_tri_impl->mesh_gradients(
        vertices.data(), triangle_indices.data(), payload.data(),
        vertices.shape(0), triangle_indices.shape(0), out_gradients.data(),
        epsilon_gradient.data(), beta, eps.scalar, stream, use_kahan,
        eps.per_prim, eps.area_scale);
  }

  // =======================================================================
  // Epsilon-only gradients: compute ONLY dL/d(epsilon); skip per-primitive
  // output accumulation + output scatter. Output shape (1,) or (N,).
  // =======================================================================

  // --- PointNormal ---
  auto point_normal_epsilon_gradient(
      const ConstVec3_t &points, const ConstVec3_t &scaled_normals,
      const ConstPayload_t &payload, Scalar_t &epsilon_gradient,
      float beta = -1.F, const nb::object &epsilon = nb::float_(0.0),
      const uint64_t stream = 0, bool use_kahan = false,
      float epsilon_area_scale = 0.F,
      const std::string &dipole_kernel = "gaussian") -> void {
    if (points.device_id() != scaled_normals.device_id()) {
      throw std::runtime_error(
          "points and scaled_normals must be on the same CUDA device.");
    }
    if (points.device_id() != payload.device_id()) {
      throw std::runtime_error(
          "points and payload must be on the same CUDA device.");
    }
    if (points.device_id() != epsilon_gradient.device_id()) {
      throw std::runtime_error(
          "points and epsilon_gradient must be on the same CUDA device.");
    }
    if (points.shape(0) != scaled_normals.shape(0)) {
      throw std::runtime_error(
          "Shape of points must equal shape of scaled_normals.");
    }
    if (points.shape(0) != payload.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of points must equal shape[0] of payload.");
    }
    if (payload.shape(1) != m_d_user) {
      throw std::runtime_error(
          std::format("Shape[1] of payload ({}) does not match engine D ({}).",
                      payload.shape(1), m_d_user));
    }
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, points.shape(0),
                                 points.device_id());
    validate_epsilon_gradient(epsilon_gradient, eps, points.shape(0),
                              points.device_id());
    ensure_pn_backend();
    m_pn_impl->point_normal_gradients(
        points.data(), scaled_normals.data(), payload.data(), points.shape(0),
        /*gradients=*/nullptr, epsilon_gradient.data(), beta, eps.scalar,
        stream, use_kahan, eps.per_prim, eps.area_scale,
        parse_dipole_kernel(dipole_kernel));
  }

  // --- Triangle soup ---
  auto triangle_epsilon_gradient(
      const Triangle_t &triangles, const ConstPayload_t &payload,
      Scalar_t &epsilon_gradient, float beta = -1.F,
      const nb::object &epsilon = nb::float_(0.0), const uint64_t stream = 0,
      bool use_kahan = false, float epsilon_area_scale = 0.F) -> void {
    if (triangles.device_id() != payload.device_id()) {
      throw std::runtime_error(
          "triangles and payload must be on the same CUDA device.");
    }
    if (triangles.device_id() != epsilon_gradient.device_id()) {
      throw std::runtime_error(
          "triangles and epsilon_gradient must be on the same CUDA device.");
    }
    if (triangles.shape(0) != payload.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of triangles must equal shape[0] of payload.");
    }
    if (payload.shape(1) != m_d_user) {
      throw std::runtime_error(
          std::format("Shape[1] of payload ({}) does not match engine D ({}).",
                      payload.shape(1), m_d_user));
    }
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                                 triangles.shape(0), triangles.device_id());
    validate_epsilon_gradient(epsilon_gradient, eps, triangles.shape(0),
                              triangles.device_id());
    ensure_tri_backend();
    m_tri_impl->triangle_gradients(
        triangles.data(), payload.data(), triangles.shape(0),
        /*gradients=*/nullptr, epsilon_gradient.data(), beta, eps.scalar,
        stream, use_kahan, eps.per_prim, eps.area_scale);
  }

  // --- Mesh ---
  auto mesh_epsilon_gradient(const ConstVec3_t &vertices,
                             const TriangleIdx_t &triangle_indices,
                             const ConstPayload_t &payload,
                             Scalar_t &epsilon_gradient, float beta = -1.F,
                             const nb::object &epsilon = nb::float_(0.0),
                             const uint64_t stream = 0, bool use_kahan = false,
                             float epsilon_area_scale = 0.F) -> void {
    if (vertices.device_id() != triangle_indices.device_id()) {
      throw std::runtime_error(
          "vertices and triangle_indices must be on the same CUDA device.");
    }
    if (vertices.device_id() != payload.device_id()) {
      throw std::runtime_error(
          "vertices and payload must be on the same CUDA device.");
    }
    if (vertices.device_id() != epsilon_gradient.device_id()) {
      throw std::runtime_error(
          "vertices and epsilon_gradient must be on the same CUDA device.");
    }
    if (triangle_indices.shape(0) != payload.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of triangle_indices must equal shape[0] of payload.");
    }
    if (payload.shape(1) != m_d_user) {
      throw std::runtime_error(
          std::format("Shape[1] of payload ({}) does not match engine D ({}).",
                      payload.shape(1), m_d_user));
    }
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                                 triangle_indices.shape(0),
                                 vertices.device_id());
    validate_epsilon_gradient(epsilon_gradient, eps, triangle_indices.shape(0),
                              vertices.device_id());
    ensure_tri_backend();
    m_tri_impl->mesh_gradients(
        vertices.data(), triangle_indices.data(), payload.data(),
        vertices.shape(0), triangle_indices.shape(0),
        /*vertex_gradients=*/nullptr, epsilon_gradient.data(), beta, eps.scalar,
        stream, use_kahan, eps.per_prim, eps.area_scale);
  }

  // =======================================================================
  // Gradient w.r.t. the payload: out[i, :] = sum_j w_i(q_j) * grad_output[j, :]
  // The payload itself is not needed (the field is linear in it).
  // =======================================================================

  // --- PointNormal ---
  auto payload_gradients_point_normal(
      const ConstVec3_t &points, const ConstVec3_t &scaled_normals,
      Payload_t &out_gradients, float beta = -1.F,
      const nb::object &epsilon = nb::float_(0.0), const uint64_t stream = 0,
      bool use_kahan = false, const std::string &method = "auto",
      const nb::object &field = nb::none(), float epsilon_area_scale = 0.F,
      const std::string &dipole_kernel = "gaussian") -> void {
    if (points.device_id() != scaled_normals.device_id()) {
      throw std::runtime_error(
          "points and scaled_normals must be on the same CUDA device.");
    }
    if (points.device_id() != out_gradients.device_id()) {
      throw std::runtime_error(
          "points and out_gradients must be on the same CUDA device.");
    }
    if (points.device_id() != m_device_id) {
      throw std::runtime_error(
          "points must be on the same CUDA device as the queries.");
    }
    if (points.shape(0) != scaled_normals.shape(0)) {
      throw std::runtime_error(
          "Shape of points must equal shape of scaled_normals.");
    }
    if (points.shape(0) != out_gradients.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of points must equal shape[0] of out_gradients.");
    }
    if (out_gradients.shape(1) != m_d_user) {
      throw std::runtime_error(std::format(
          "Shape[1] of out_gradients ({}) does not match engine D ({}).",
          out_gradients.shape(1), m_d_user));
    }
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale, points.shape(0),
                                 points.device_id());
    const AdjointMethod parsed_method = parse_adjoint_method(method);
    TwoStageGeometryView view{};
    const TwoStageGeometryView *view_ptr = nullptr;
    if (!field.is_none()) {
      if (nb::isinstance<WindingField>(field)) {
        view = nb::cast<const WindingField &>(field).twostage_view_checked(
            points.shape(0), points.device_id());
      } else if (nb::isinstance<PayloadField>(field)) {
        view = nb::cast<const PayloadField &>(field).twostage_view_checked(
            points.shape(0), points.device_id());
      } else {
        throw std::invalid_argument(
            "field must be None, a point-cloud WindingField, or a point-cloud "
            "PayloadField.");
      }
      view_ptr = &view;
    }
    ensure_pn_backend();
    m_pn_impl->payload_gradients_point_normal(
        points.data(), scaled_normals.data(), points.shape(0),
        out_gradients.data(), beta, eps.scalar, stream, use_kahan,
        parsed_method, view_ptr, eps.per_prim, eps.area_scale,
        parse_dipole_kernel(dipole_kernel));
  }

  // --- Triangle soup ---
  auto payload_gradients_triangle(
      const Triangle_t &triangles, Payload_t &out_gradients, float beta = -1.F,
      const nb::object &epsilon = nb::float_(0.0), const uint64_t stream = 0,
      bool use_kahan = false, float epsilon_area_scale = 0.F) -> void {
    if (triangles.device_id() != out_gradients.device_id()) {
      throw std::runtime_error(
          "triangles and out_gradients must be on the same CUDA device.");
    }
    if (triangles.device_id() != m_device_id) {
      throw std::runtime_error(
          "triangles must be on the same CUDA device as the queries.");
    }
    if (triangles.shape(0) != out_gradients.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of triangles must equal shape[0] of out_gradients.");
    }
    if (out_gradients.shape(1) != m_d_user) {
      throw std::runtime_error(std::format(
          "Shape[1] of out_gradients ({}) does not match engine D ({}).",
          out_gradients.shape(1), m_d_user));
    }
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                                 triangles.shape(0), triangles.device_id());
    ensure_tri_backend();
    m_tri_impl->payload_gradients_triangle(
        triangles.data(), triangles.shape(0), out_gradients.data(), beta,
        eps.scalar, stream, use_kahan, eps.per_prim, eps.area_scale);
  }

  // --- Mesh (output is per triangle, not per vertex) ---
  auto payload_gradients_mesh(
      const ConstVec3_t &vertices, const TriangleIdx_t &triangle_indices,
      Payload_t &out_gradients, float beta = -1.F,
      const nb::object &epsilon = nb::float_(0.0), const uint64_t stream = 0,
      bool use_kahan = false, float epsilon_area_scale = 0.F) -> void {
    if (vertices.device_id() != triangle_indices.device_id()) {
      throw std::runtime_error(
          "vertices and triangle_indices must be on the same CUDA device.");
    }
    if (vertices.device_id() != out_gradients.device_id()) {
      throw std::runtime_error(
          "vertices and out_gradients must be on the same CUDA device.");
    }
    if (vertices.device_id() != m_device_id) {
      throw std::runtime_error(
          "vertices must be on the same CUDA device as the queries.");
    }
    if (triangle_indices.shape(0) != out_gradients.shape(0)) {
      throw std::runtime_error(
          "Shape[0] of triangle_indices must equal shape[0] of out_gradients.");
    }
    if (out_gradients.shape(1) != m_d_user) {
      throw std::runtime_error(std::format(
          "Shape[1] of out_gradients ({}) does not match engine D ({}).",
          out_gradients.shape(1), m_d_user));
    }
    auto eps = parse_epsilon_arg(epsilon, epsilon_area_scale,
                                 triangle_indices.shape(0),
                                 vertices.device_id());
    ensure_tri_backend();
    m_tri_impl->payload_gradients_mesh(
        vertices.data(), triangle_indices.data(), triangle_indices.shape(0),
        out_gradients.data(), beta, eps.scalar, stream, use_kahan, eps.per_prim,
        eps.area_scale);
  }

  [[nodiscard]] auto dimension() const -> uint32_t { return m_d_user; }

  [[nodiscard]] auto dump() const -> std::string {
    if (!m_pn_impl && !m_tri_impl) {
      throw std::runtime_error(
          "Cannot dump: no backend initialized yet (call a compute first).");
    }
    std::string result;
    if (m_pn_impl) {
      result += "// --- PointNormal backend ---\n";
      result += m_pn_impl->dump();
      result += "\n";
    }
    if (m_tri_impl) {
      result += "// --- Triangle backend ---\n";
      result += m_tri_impl->dump();
    }
    return result;
  }

private:
  template <typename Base, typename F>
  static auto dispatch_generic(uint32_t d, F &&f) -> std::unique_ptr<Base> {
    switch (d) {
    case 1:
      return f.template operator()<1>();
    case 2:
      return f.template operator()<2>();
    case 3:
      return f.template operator()<3>();
    case 4:
      return f.template operator()<4>();
    case 8:
      return f.template operator()<8>();
    case 16:
      return f.template operator()<16>();
    case 32:
      return f.template operator()<32>();
    case 64:
      return f.template operator()<64>();
    case 128:
      return f.template operator()<128>();
    default:
      throw std::runtime_error("dispatch_generic: unreachable");
    }
  }

  void ensure_pn_backend() {
    if (m_pn_impl) {
      return;
    }
    m_pn_impl = dispatch_generic<IPayloadFieldAdjointBase>(
        m_d_bucket,
        [&]<uint32_t D>() -> std::unique_ptr<IPayloadFieldAdjointBase> {
          auto backend =
              std::make_unique<PayloadFieldAdjointImpl<PointNormal, D>>(
                  static_cast<size_t>(m_queries.shape(0)), m_d_user,
                  m_device_id, m_stream);
          backend->init(m_queries.data(), m_grad_output.data());
          return std::make_unique<PayloadFieldBackendImpl<PointNormal, D>>(
              std::move(backend), m_d_user);
        });
  }

  void ensure_tri_backend() {
    if (m_tri_impl) {
      return;
    }
    m_tri_impl = dispatch_generic<IPayloadFieldAdjointBase>(
        m_d_bucket,
        [&]<uint32_t D>() -> std::unique_ptr<IPayloadFieldAdjointBase> {
          auto backend = std::make_unique<PayloadFieldAdjointImpl<Triangle, D>>(
              static_cast<size_t>(m_queries.shape(0)), m_d_user, m_device_id,
              m_stream);
          backend->init(m_queries.data(), m_grad_output.data());
          return std::make_unique<PayloadFieldBackendImpl<Triangle, D>>(
              std::move(backend), m_d_user);
        });
  }

  ConstVec3_t m_queries;
  ConstPayload_t m_grad_output;
  uint32_t m_d_user;
  uint32_t m_d_bucket;
  int m_device_id;
  uint64_t m_stream;

  std::unique_ptr<IPayloadFieldAdjointBase> m_pn_impl;
  std::unique_ptr<IPayloadFieldAdjointBase> m_tri_impl;
};

NB_MODULE(winder_module, m) {
  m.doc() = R"doc(
        GPU-accelerated Differentiable Winding Number Field library.
        
        Compatible with any framework supporting DLPack / Array API 
        (PyTorch, JAX, CuPy, etc.). All inputs must reside on the same 
        CUDA device.
    )doc";

  // Reusable epsilon docstring (used by all functions that take an epsilon).
  constexpr const char *EPSILON_DOC = R"doc(
               `epsilon` : float or (N,) float32 CUDA Array, optional
                   Regularization length scale in world-space units (the same
                   coordinate units as the input geometry and queries). Because
                   `epsilon` is independent of the scene bounding box, moving or
                   optimizing vertices (or adding distant geometry) never
                   silently rescales the kernel or introduces hidden bounding-box
                   coupling into geometry gradients.

                   Accepts either:
                     - a scalar float (shared across all primitives; <= 0 disables
                       regularization), OR
                     - a 1-D contiguous float32 CUDA array of shape (N,) giving an
                       independent world-space regularization radius `epsilon[i]`
                       per primitive (useful for non-uniformly sampled point clouds
                       or multi-scale meshes).

                   Default is 0.0. For a scale-relative scalar radius, use
                   `winder.relative_epsilon(geometry, fraction=0.004)`.
               `epsilon_area_scale` : float, optional
                   Alternative zero-extra-memory area-derived per-primitive
                   regularization mode: when > 0, primitive `i` automatically uses
                   `epsilon_i = epsilon_area_scale * sqrt(area_i)` (where `area_i`
                   is `||scaled_normal_i||` for point clouds or triangle area for
                   meshes/triangle soups). Geometry gradients include the exact
                   chain-rule term `(dL/depsilon_i) * (depsilon_i/dgeom_i)`, and
                   `epsilon_gradient` receives the scalar `dL/d(epsilon_area_scale)`.
                   Mutually exclusive with `epsilon > 0` or a per-primitive
                   `epsilon` array. Default is 0.0 (disabled).
  )doc";

  // Reusable docstring for the `epsilon_gradient` output.
  constexpr const char *EPSILON_GRADIENT_DOC = R"doc(
                `epsilon_gradient` : Array
                    Pre-allocated float32 CUDA array on the same CUDA device/stream:
                      - shape (1,) when `epsilon` is a scalar float (receives
                        `dL/depsilon`) or when `epsilon_area_scale > 0` (receives
                        `dL/d(epsilon_area_scale)`).
                      - shape (N,) when `epsilon` is a per-primitive (N,) array
                        (receives per-primitive `dL/depsilon[i]`).
  )doc";

  // Reusable docstring for the `use_kahan` flag.
  constexpr const char *USE_KAHAN_DOC = R"doc(
               `use_kahan` : bool, optional
                   Use compensated (Kahan) summation for numerical stability.
                   Reduces floating-point roundoff noise at a modest performance
                   cost. The default is chosen per pass to be the best tradeoff.
  )doc";

  // Reusable docstring for the payload field output.
  constexpr const char *PAYLOAD_FIELD_DOC = R"doc(
               A *payload field* interpolates a per-primitive vector payload
               `v_i in R^D` into 3D space using the winding number of each
               primitive as its blending weight:

                   w_V(x) = sum_i  v_i * w(x | g_i, epsilon)

               For D = 1 and v_i = 1 for all i, this reduces exactly to the
               scalar winding number field. For general D and v_i, it is a
               smooth D-dimensional field that respects the geometry's
               inside/outside structure: far outside the field decays to 0,
               deep inside it converges to sum_i v_i.

               The field shares the winding number's robustness to broken
               geometry, its harmonicity away from the sources, and its
               invariance under the global regularization length scale.
  )doc";

  // Reusable docstring for the D-vector `grad_output` argument.
  constexpr const char *PAYLOAD_ADJOINT_DOC = R"doc(
                `grad_output` : Array
                    (M, D) float32 CUDA array representing the gradient of the
                    loss with respect to the payload field at each query
                    location (dL/dW). Row `j` is the D-vector adjoint for query
                    `j`, and must be aligned index-for-index with `queries`.
  )doc";

  // ===========================================================================
  // brute_force_winding_numbers_*
  // ===========================================================================

  // --- Point-normal ---------------------------------------------------------
  m.def("brute_force_winding_numbers_point_normal",
        nb::overload_cast<const ConstVec3_t &, const ConstVec3_t &,
                          const ConstVec3_t &, Scalar_t &, const nb::object &, uint64_t,
                          const bool, float, const std::string &>(&brute_force_winding_numbers),
        "points"_a, "scaled_normals"_a, "queries"_a, "out_winding_numbers"_a,
        "epsilon"_a = nb::float_(0.0), "stream"_a = 0, "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def brute_force_winding_numbers_point_normal(points: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], scaled_normals: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_winding_numbers: winder.types.Array[winder.types.Shape[winder.types.M], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = True, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
        (std::string(R"doc(
                Computes the winding number at the given query locations on GPU
                for a point cloud with scaled normals.

                NOTE: Brute Force implementation: exact, but in `O(N*M)`!

                Parameters
                ----------
                `points` : Array
                    A (N, 3) float32 CUDA array of point positions.
                `scaled_normals` : Array
                    A (N, 3) float32 CUDA array of scaled normals. 
                    The scaled normal direction is the orientation,
                    the scale the associated voronoi area.
                `queries` : Array
                    (M, 3) CUDA array of query points for which the winding number field is evaluated.
                `out_winding_numbers`:
                    (M,) float32 CUDA array pre allocated. Will be filled with the winding numbers for the queries
            )doc") +
         EPSILON_DOC + R"doc(
                `stream`  : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream. 
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  // --- Mesh (shared vertices + index array) ---------------------------------
  m.def(
      "brute_force_winding_numbers_mesh",
      nb::overload_cast<const ConstVec3_t &, const TriangleIdx_t &,
                        const ConstVec3_t &, Scalar_t &, const nb::object &, const uint64_t,
                        const bool, float>(&brute_force_winding_numbers),
      "vertices"_a, "triangle_indices"_a, "queries"_a, "out_winding_numbers"_a,
      "epsilon"_a = nb::float_(0.0), "stream"_a = 0, "use_kahan"_a = true,
      "epsilon_area_scale"_a = 0.F,
        nb::sig("def brute_force_winding_numbers_mesh(vertices: winder.types.Array[winder.types.Shape[winder.types.K, typing.Literal[3]], winder.types.float32, winder.types.cuda], triangle_indices: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.uint32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_winding_numbers: winder.types.Array[winder.types.Shape[winder.types.M], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = True, epsilon_area_scale: float = 0.0) -> None"),
      (std::string(R"doc(
                Computes the winding number at the given query locations on GPU
                for a triangle mesh with shared vertices and an index array.

                NOTE: Brute Force implementation: exact, but in `O(N*M)`!

                Parameters
                ----------
                `vertices` : Array
                    A (K, 3) float32 CUDA array holding K vertices.
                `triangle_indices`: Array
                    A (N, 3) index array, where each row defines the three vertices of a triangle.
                    Note: Order the vertices counter-clockwise when seen from the front. 
                `queries` : Array
                    (M, 3) CUDA array of query points for which the winding number field is evaluated.
                `out_winding_numbers`:
                    (M,) float32 CUDA array pre allocated. Will be filled with the winding numbers for the queries
            )doc") +
       EPSILON_DOC + R"doc(
                `stream`  : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream. 
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
       USE_KAHAN_DOC)
          .c_str());

  // --- Triangle soup --------------------------------------------------------
  m.def("brute_force_winding_numbers_triangle_soup",
        nb::overload_cast<const Triangle_t &, const ConstVec3_t &, Scalar_t &,
                          const nb::object &, const uint64_t, const bool, float>(
            &brute_force_winding_numbers),
        "triangles"_a, "queries"_a, "out_winding_numbers"_a,
        "epsilon"_a = nb::float_(0.0), "stream"_a = 0, "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F,
        nb::sig("def brute_force_winding_numbers_triangle_soup(triangles: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3], typing.Literal[3]], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_winding_numbers: winder.types.Array[winder.types.Shape[winder.types.M], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = True, epsilon_area_scale: float = 0.0) -> None"),
        (std::string(R"doc(
                Computes the winding number at the given query locations on GPU
                for an explicit triangle soup.

                NOTE: Brute Force implementation: exact, but in `O(N*M)`!

                Parameters
                ----------
                `triangles` : Array
                    A (N, 3, 3) float32 CUDA array holding N triangles
                    which consists of 3 vertices. 
                    Note: Order the vertices counter-clockwise when seen from the front. 
                `queries` : Array
                    (M, 3) CUDA array of query points for which the winding number field is evaluated.
                `out_winding_numbers`:
                    (M,) float32 CUDA array pre allocated. Will be filled with the winding numbers for the queries
            )doc") +
         EPSILON_DOC + R"doc(
                `stream`  : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream. 
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  // ===========================================================================
  // brute_force_payload_field_*
  //
  // Vector-valued extension of the winding number field: the per-primitive
  // payloads are blended into space by the winding number of each primitive.
  // ===========================================================================

  // --- Point-normal ---------------------------------------------------------
  m.def("brute_force_payload_field_point_normal",
        nb::overload_cast<const ConstVec3_t &, const ConstVec3_t &,
                          const ConstPayload_t &, const ConstVec3_t &,
                          Payload_t &, const nb::object &, const uint64_t, const bool, float, const std::string &>(
            &brute_force_payload_field),
        "points"_a, "scaled_normals"_a, "payload"_a, "queries"_a,
        "out_payload"_a, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
        "use_kahan"_a = false,
        "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def brute_force_payload_field_point_normal(points: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], scaled_normals: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_payload: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
        (std::string(R"doc(
                Computes the payload field at the given query locations on GPU
                for a point cloud with scaled normals.

                NOTE: Brute Force implementation: exact, but in `O(N*M*D)`!

                Parameters
                ----------
                `points` : Array
                    A (N, 3) float32 CUDA array of point positions.
                `scaled_normals` : Array
                    A (N, 3) float32 CUDA array of scaled normals.
                    The scaled normal direction is the orientation,
                    the scale the associated voronoi area.
                `payload` : Array
                    A (N, D) float32 CUDA array of per-primitive payloads.
                    Row `i` is the D-vector blended by the winding contribution
                    of primitive `i`.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points for which the
                    payload field is evaluated.
                `out_payload` : Array
                    (M, D) float32 CUDA array pre-allocated by the caller.
                    Will be filled with `w_V(q_j) = sum_i v_i * w(q_j | g_i)`.

            )doc") +
         PAYLOAD_FIELD_DOC + EPSILON_DOC + R"doc(
                `stream`  : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  // --- Mesh ----------------------------------------------------------------
  m.def("brute_force_payload_field_mesh",
        nb::overload_cast<const ConstVec3_t &, const TriangleIdx_t &,
                          const ConstPayload_t &, const ConstVec3_t &,
                          Payload_t &, const nb::object &, const uint64_t, const bool, float>(
            &brute_force_payload_field),
        "vertices"_a, "triangle_indices"_a, "payload"_a, "queries"_a,
        "out_payload"_a, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
        "use_kahan"_a = false,
        "epsilon_area_scale"_a = 0.F,
        nb::sig("def brute_force_payload_field_mesh(vertices: winder.types.Array[winder.types.Shape[winder.types.K, typing.Literal[3]], winder.types.float32, winder.types.cuda], triangle_indices: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.uint32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_payload: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0) -> None"),
        (std::string(R"doc(
                Computes the payload field at the given query locations on GPU
                for a triangle mesh with shared vertices and an index array.

                NOTE: Brute Force implementation: exact, but in `O(N*M*D)`!

                Parameters
                ----------
                `vertices` : Array
                    A (K, 3) float32 CUDA array holding K vertices.
                `triangle_indices`: Array
                    A (N, 3) index array, where each row defines the three
                    vertices of a triangle.
                    Note: Order the vertices counter-clockwise when seen from the front.
                `payload` : Array
                    A (N, D) float32 CUDA array of per-triangle payloads.
                    Row `i` is the D-vector blended by the winding contribution
                    of triangle `i`.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points for which the
                    payload field is evaluated.
                `out_payload` : Array
                    (M, D) float32 CUDA array pre-allocated by the caller.
                    Will be filled with `w_V(q_j) = sum_i v_i * w(q_j | g_i)`.

            )doc") +
         PAYLOAD_FIELD_DOC + EPSILON_DOC + R"doc(
                `stream`  : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  // --- Triangle soup --------------------------------------------------------
  m.def(
      "brute_force_payload_field_triangle_soup",
      nb::overload_cast<const Triangle_t &, const ConstPayload_t &,
                        const ConstVec3_t &, Payload_t &, const nb::object &, const uint64_t,
                        const bool, float>(&brute_force_payload_field),
      "triangles"_a, "payload"_a, "queries"_a, "out_payload"_a,
      "epsilon"_a = nb::float_(0.0), "stream"_a = 0, "use_kahan"_a = false,
      "epsilon_area_scale"_a = 0.F,
        nb::sig("def brute_force_payload_field_triangle_soup(triangles: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3], typing.Literal[3]], winder.types.float32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_payload: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0) -> None"),
      (std::string(R"doc(
                Computes the payload field at the given query locations on GPU
                for an explicit triangle soup.

                NOTE: Brute Force implementation: exact, but in `O(N*M*D)`!

                Parameters
                ----------
                `triangles` : Array
                    A (N, 3, 3) float32 CUDA array holding N triangles
                    which consists of 3 vertices.
                    Note: Order the vertices counter-clockwise when seen from the front.
                `payload` : Array
                    A (N, D) float32 CUDA array of per-triangle payloads.
                    Row `i` is the D-vector blended by the winding contribution
                    of triangle `i`.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points for which the
                    payload field is evaluated.
                `out_payload` : Array
                    (M, D) float32 CUDA array pre-allocated by the caller.
                    Will be filled with `w_V(q_j) = sum_i v_i * w(q_j | g_i)`.

            )doc") +
       PAYLOAD_FIELD_DOC + EPSILON_DOC + R"doc(
                `stream`  : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
       USE_KAHAN_DOC)
          .c_str());

  // ===========================================================================
  // brute_force_gradients_*
  // ===========================================================================

  // --- Point-normal ---------------------------------------------------------
  m.def("brute_force_winding_number_grad_wrt_epsilon_point_normal",
        &brute_force_winding_number_grad_wrt_epsilon_point_normal,
        "grad_output"_a, "points"_a, "scaled_normals"_a, "queries"_a,
        "epsilon_gradient"_a, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
        "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        (std::string(R"doc(
                Computes ONLY `dL/d(epsilon)`, the gradient of the loss with
                respect to the regularization scale `epsilon`, for an oriented
                point cloud; no per-primitive outputs are accumulated or
                scattered.

                NOTE: Brute Force implementation: exact, but in `O(N*M)`!

                Numerically identical to
                `brute_force_winding_number_grad_wrt_geometry_point_normal`
                restricted to `epsilon_gradient`. Since `epsilon` is a single
                scalar shared by the entire field, contributions from all `N`
                primitives and `M` queries are accumulated into this one `(1,)`
                output.

                Parameters
                ----------
                `grad_output` : Array
                    (M,) float32 CUDA array, `grad_output[j]` = dL/dW at query
                    `j`, aligned with `queries`.
                `points` : Array
                    (N, 3) float32 CUDA array of point positions.
                `scaled_normals` : Array
                    (N, 3) float32 CUDA array of area-scaled normals. The
                    scaled normal direction is the orientation; the scale is
                    the associated Voronoi area.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points.
                `epsilon_gradient` : Array
                    (1,) float32 CUDA array pre-allocated by the caller. Will
                    be filled with dL/depsilon.
            )doc") +
         EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());
  m.def("brute_force_winding_number_grad_wrt_epsilon_mesh",
        &brute_force_winding_number_grad_wrt_epsilon_mesh, "grad_output"_a,
        "vertices"_a, "triangle_indices"_a, "queries"_a, "epsilon_gradient"_a,
        "epsilon"_a = nb::float_(0.0), "stream"_a = 0, "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F,
        (std::string(R"doc(
                Computes ONLY `dL/d(epsilon)`, the gradient of the loss with
                respect to the regularization scale `epsilon`, for a
                shared-vertex triangle mesh; no per-primitive outputs are
                accumulated, scattered, or summed into shared vertices.

                NOTE: Brute Force implementation: exact, but in `O(N*M)`!

                Numerically identical to `brute_force_winding_number_grad_wrt_geometry_mesh`
                restricted to `epsilon_gradient`. Since `epsilon` is a single
                scalar shared by the entire field, contributions from all `N`
                triangles and `M` queries are accumulated into this one `(1,)`
                output.

                Parameters
                ----------
                `grad_output` : Array
                    (M,) float32 CUDA array, `grad_output[j]` = dL/dW at query
                    `j`, aligned with `queries`.
                `vertices` : Array
                    (K, 3) float32 CUDA array holding the shared vertices.
                `triangle_indices` : Array
                    (N, 3) uint32 CUDA array, each row indexes the 3 vertices
                    of a triangle. Order vertices counter-clockwise when seen
                    from the front.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points.
                `epsilon_gradient` : Array
                    (1,) float32 CUDA array pre-allocated by the caller. Will
                    be filled with dL/depsilon.
            )doc") +
         EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());
  m.def("brute_force_winding_number_grad_wrt_epsilon_triangle_soup",
        &brute_force_winding_number_grad_wrt_epsilon_triangle_soup,
        "grad_output"_a, "triangles"_a, "queries"_a, "epsilon_gradient"_a,
        "epsilon"_a = nb::float_(0.0), "stream"_a = 0, "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F,
        (std::string(R"doc(
                Computes ONLY `dL/d(epsilon)`, the gradient of the loss with
                respect to the regularization scale `epsilon`, for an explicit
                triangle soup; no per-primitive outputs are accumulated or
                scattered.

                NOTE: Brute Force implementation: exact, but in `O(N*M)`!

                Numerically identical to
                `brute_force_winding_number_grad_wrt_geometry_triangle_soup`
                restricted to `epsilon_gradient`. Since `epsilon` is a single
                scalar shared by the entire field, contributions from all `N`
                triangles and `M` queries are accumulated into this one `(1,)`
                output.

                Parameters
                ----------
                `grad_output` : Array
                    (M,) float32 CUDA array, `grad_output[j]` = dL/dW at query
                    `j`, aligned with `queries`.
                `triangles` : Array
                    (N, 3, 3) float32 CUDA array holding N triangles. Order
                    vertices counter-clockwise when seen from the front.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points.
                `epsilon_gradient` : Array
                    (1,) float32 CUDA array pre-allocated by the caller. Will
                    be filled with dL/depsilon.
            )doc") +
         EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  m.def(
      "brute_force_winding_number_grad_wrt_geometry_point_normal",
      nb::overload_cast<const ConstScalar_t &, const ConstVec3_t &,
                        const ConstVec3_t &, const ConstVec3_t &,
                        GradResult_t &, Scalar_t &, const nb::object &, const uint64_t,
                        bool, float, const std::string &>(
          &brute_force_winding_number_gradients_wrt_geometry),
      "grad_output"_a, "points"_a, "scaled_normals"_a, "queries"_a,
      "out_gradients"_a, "epsilon_gradient"_a, "epsilon"_a = nb::float_(0.0),
      "stream"_a = 0, "use_kahan"_a = true,
      "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def brute_force_winding_number_grad_wrt_geometry_point_normal(grad_output: winder.types.Array[winder.types.Shape[winder.types.M], winder.types.float32, winder.types.cuda], points: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], scaled_normals: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[2], typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
      (std::string(R"doc(
                Compute the partial derivatives of the winding number field w.r.t.
                the given point positions and scaled normals.

                NOTE: Brute Force implementation: exact, but in `O(N*M)`!

                This method propagates the gradient of a scalar loss function with
                respect to the computed winding numbers back to the geometry.


                Parameters
                ----------
                `grad_output` : Array
                    (M,) float32 CUDA array representing the gradient of the loss
                    with respect to the winding numbers at the query locations
                    (dL/dw). Aligned index-for-index with `queries`.
                `points`  : Array
                    (N, 3) float32 CUDA array representing the point positions for which the
                    winding numbers and loss were computed.
                `scaled_normals` : Array
                    (N, 3) float32 CUDA array representing the area-scaled normals for which the
                    winding numbers and loss were computed.
                `queries` : Array
                    (M, 3) float32 CUDA array with the queries for which the loss was evaluated.
                    You have to make sure that the grad_output is aligned with those queries.
                `out_gradients`:
                    Array (N, 2, 3) float32 CUDA array, to which the results are written.
                    output[i, 0] represents the gradient of the loss 
                      with respect to the input scaled normals at index i (dL/dn). 
                      Calculated as: dL/dn = (dL/dw)^T * (dw/dn).
                    output[i, 1] represents the gradient of the loss 
                      with respect to the source positions at index i (dL/dp)
                      Calculated as: dL/dp = (dL/dw)^T * (dw/dp).
            )doc") +
       EPSILON_GRADIENT_DOC + EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream. 
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).

            )doc" +
       USE_KAHAN_DOC)
          .c_str());

  // --- Mesh ----------------------------------------------------------------
  m.def(
      "brute_force_winding_number_grad_wrt_geometry_mesh",
      nb::overload_cast<const ConstScalar_t &, const ConstVec3_t &,
                        const TriangleIdx_t &, const ConstVec3_t &,
                        VertexGradResult_t &, Scalar_t &, const nb::object &,
                        const uint64_t, const bool, float>(
          &brute_force_winding_number_gradients_wrt_geometry),
      "grad_output"_a, "vertices"_a, "triangle_indices"_a, "queries"_a,
      "out_gradients"_a, "epsilon_gradient"_a, "epsilon"_a = nb::float_(0.0),
      "stream"_a = 0, "use_kahan"_a = true,
      "epsilon_area_scale"_a = 0.F,
        nb::sig("def brute_force_winding_number_grad_wrt_geometry_mesh(grad_output: winder.types.Array[winder.types.Shape[winder.types.M], winder.types.float32, winder.types.cuda], vertices: winder.types.Array[winder.types.Shape[winder.types.K, typing.Literal[3]], winder.types.float32, winder.types.cuda], triangle_indices: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.uint32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.K, typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0) -> None"),
      (std::string(R"doc(
                Compute the partial derivatives of the winding numbers field w.r.t.
                the given triangle mesh vertex positions (shared vertices, indexed triangles).

                NOTE: Brute Force implementation: exact, but in `O(N*M)`!

                This method propagates the gradient of a scalar loss function with
                respect to the computed winding numbers back to the geometry.

                Parameters
                ----------
                `grad_output` : Array
                    (M,) float32 CUDA array representing the gradient of the loss
                    with respect to the winding numbers at the query locations
                    (dL/dw). Aligned index-for-index with `queries`.
                `vertices`  : Array
                    (K, 3) float32 CUDA array representing the shared vertices used in the triangles
                    for which the winding numbers and loss were computed.
                `triangle_indices`: Array
                    A (N, 3) index array, where each row defines the three vertices of a triangle.
                    Note: Order the vertices counter-clockwise when seen from the front. 
                `queries` : Array
                    (M, 3) float32 CUDA array with the queries for which the loss was evaluated.
                    You have to make sure that the grad_output is aligned with those queries.
                `out_gradients`:
                    Array (K, 3) float32 CUDA array, to which the results are written.
                    output[i] represents the gradient of the loss 
                      with respect to the vertex i (dL/dv_i)
                      Calculated as: dL/dv_i = (dL/dw)^T * (dw/dv_i).
            )doc") +
       EPSILON_GRADIENT_DOC + EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream. 
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
       USE_KAHAN_DOC)
          .c_str());

  // --- Triangle soup -------------------------------------------------------
  m.def("brute_force_winding_number_grad_wrt_geometry_triangle_soup",
        nb::overload_cast<const ConstScalar_t &, const Triangle_t &,
                          const ConstVec3_t &, GradResult_t &, Scalar_t &,
                          const nb::object &, const uint64_t, const bool, float>(
            &brute_force_winding_number_gradients_wrt_geometry),
        "grad_output"_a, "triangles"_a, "queries"_a, "out_gradients"_a,
        "epsilon_gradient"_a, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
        "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F,
        nb::sig("def brute_force_winding_number_grad_wrt_geometry_triangle_soup(grad_output: winder.types.Array[winder.types.Shape[winder.types.M], winder.types.float32, winder.types.cuda], triangles: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3], typing.Literal[3]], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3], typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0) -> None"),
        (std::string(R"doc(
                Compute the partial derivatives of the winding number field w.r.t.
                the vertices of an explicit triangle soup.

                NOTE: Brute Force implementation: exact, but in `O(N*M)`!

                This method propagates the gradient of a scalar loss function with
                respect to the computed winding numbers back to the geometry.

                Parameters
                ----------
                `grad_output` : Array
                    (M,) float32 CUDA array representing the gradient of the loss
                    with respect to the winding numbers at the query locations
                    (dL/dw). Aligned index-for-index with `queries`.
                `triangles`  : Array
                    (N, 3, 3) float32 CUDA array representing the triangles used 
                    to evaluate the winding numbers for which the winding numbers and loss was computed.
                `queries` : Array
                    (M, 3) float32 CUDA array with the queries for which the loss was evaluated.
                    You have to make sure that the grad_output is aligned with those queries.
                `out_gradients` :
                    Array (N, 3, 3) float32 CUDA array, to which the results are written
                    output[i, j] represents the gradient of the loss 
                      with respect to the vertex j of triangle i  (dL/dv_j)
                      Calculated as: dL/dv_j = (dL/dw)^T * (dw/dv_j).
            )doc") +
         EPSILON_GRADIENT_DOC + EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream. 
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  // ===========================================================================
  // brute_force_winding_number_grad_wrt_queries_*
  // ===========================================================================

  // --- Point-normal ---------------------------------------------------------
  m.def("brute_force_winding_numbers_grad_wrt_queries_point_normal",
        nb::overload_cast<const ConstScalar_t &, const ConstVec3_t &,
                          const ConstVec3_t &, const ConstVec3_t &, Vec3_t &,
                          const nb::object &, const uint64_t, const bool, float, const std::string &>(
            &brute_force_winding_number_grad_wrt_queries),
        "grad_output"_a, "points"_a, "scaled_normals"_a, "queries"_a,
        "out_query_gradients"_a, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
        "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def brute_force_winding_numbers_grad_wrt_queries_point_normal(grad_output: winder.types.Array[winder.types.Shape[winder.types.M], winder.types.float32, winder.types.cuda], points: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], scaled_normals: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_query_gradients: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = True, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
        (std::string(R"doc(
                Computes the gradient of the loss with respect to the query
                positions for a point cloud with scaled normals.

                NOTE: Brute Force implementation: exact, but in `O(N*M)`!

                This is the query-side counterpart of
                `brute_force_winding_number_grad_wrt_geometry_point_normal`. For each query position
                `q_j`, it computes:

                    dL/dq_j = g_j * sum_i dw_i(q_j) / dq_j
                            = -g_j * sum_i dw_i(q_j) / dp_i

                The two gradients are transposes of each other at the loss
                level, not negatives, so they must both be computed
                independently. Callers who need both gradients should call
                both functions; they share no state.

                Parameters
                ----------
                `grad_output` : Array
                    (M,) float32 CUDA array representing the gradient of the
                    loss with respect to the winding numbers at the query
                    locations (dL/dw). Aligned with `queries`.
                `points` : Array
                    (N, 3) float32 CUDA array of point positions.
                `scaled_normals` : Array
                    (N, 3) float32 CUDA array of scaled normals.
                    The scaled normal direction is the orientation,
                    the scale the associated voronoi area.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points for which the
                    gradient is evaluated.
                `out_query_gradients` : Array
                    (M, 3) float32 CUDA array pre-allocated by the caller.
                    Will be filled with dL/dq for each query.
            )doc") +
         EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  // --- Triangle soup --------------------------------------------------------
  m.def("brute_force_winding_numbers_grad_wrt_queries_triangle_soup",
        nb::overload_cast<const ConstScalar_t &, const Triangle_t &,
                          const ConstVec3_t &, Vec3_t &, const nb::object &, const uint64_t,
                          const bool, float>(
            &brute_force_winding_number_grad_wrt_queries),
        "grad_output"_a, "triangles"_a, "queries"_a, "out_query_gradients"_a,
        "epsilon"_a = nb::float_(0.0), "stream"_a = 0, "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F,
        nb::sig("def brute_force_winding_numbers_grad_wrt_queries_triangle_soup(grad_output: winder.types.Array[winder.types.Shape[winder.types.M], winder.types.float32, winder.types.cuda], triangles: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3], typing.Literal[3]], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_query_gradients: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = True, epsilon_area_scale: float = 0.0) -> None"),
        (std::string(R"doc(
                Computes the gradient of the loss with respect to the query
                positions for an explicit triangle soup.

                NOTE: Brute Force implementation: exact, but in `O(N*M)`!

                This is the query-side counterpart of
                `brute_force_winding_number_grad_wrt_geometry_triangle_soup`. For each query q_j:

                    dL/dq_j = -g_j * (dW_j/dv0 + dW_j/dv1 + dW_j/dv2)

                The three vertex gradients are computed exactly as in the
                primitive-gradient kernel, then summed and negated.

                Parameters
                ----------
                `grad_output` : Array
                    (M,) float32 CUDA array representing the gradient of the
                    loss with respect to the winding numbers at the query
                    locations (dL/dw).
                `triangles` : Array
                    (N, 3, 3) float32 CUDA array holding N triangles.
                    Note: Order the vertices counter-clockwise when seen
                    from the front.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points for which the
                    gradient is evaluated.
                `out_query_gradients` : Array
                    (M, 3) float32 CUDA array pre-allocated by the caller.
                    Will be filled with dL/dq for each query.
            )doc") +
         EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  // --- Mesh ----------------------------------------------------------------
  m.def(
      "brute_force_winding_numbers_grad_wrt_queries_mesh",
      nb::overload_cast<const ConstScalar_t &, const ConstVec3_t &,
                        const TriangleIdx_t &, const ConstVec3_t &, Vec3_t &,
                        const nb::object &, const uint64_t, const bool, float>(
          &brute_force_winding_number_grad_wrt_queries),
      "grad_output"_a, "vertices"_a, "triangle_indices"_a, "queries"_a,
      "out_query_gradients"_a, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
      "use_kahan"_a = true,
      "epsilon_area_scale"_a = 0.F,
        nb::sig("def brute_force_winding_numbers_grad_wrt_queries_mesh(grad_output: winder.types.Array[winder.types.Shape[winder.types.M], winder.types.float32, winder.types.cuda], vertices: winder.types.Array[winder.types.Shape[winder.types.K, typing.Literal[3]], winder.types.float32, winder.types.cuda], triangle_indices: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.uint32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_query_gradients: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = True, epsilon_area_scale: float = 0.0) -> None"),
      (std::string(R"doc(
                Computes the gradient of the loss with respect to the query
                positions for a mesh.

                NOTE: Brute Force implementation: exact, but in `O(N*M)`!

                This is the query-side counterpart of
                `brute_force_winding_number_grad_wrt_geometry_mesh`. For each query q_j:

                    dL/dq_j = -g_j * (dW_j/dv0 + dW_j/dv1 + dW_j/dv2)

                The three vertex gradients are computed exactly as in the
                primitive-gradient kernel, then summed and negated.

                Parameters
                ----------
                `grad_output` : Array
                    (M,) float32 CUDA array representing the gradient of the
                    loss with respect to the winding numbers at the query
                    locations (dL/dw).
                `vertices`  : Array
                    (K, 3) float32 CUDA array representing the shared vertices used in the triangles
                    for which the winding numbers and loss were computed.
                `triangle_indices`: Array
                    A (N, 3) index array, where each row defines the three vertices of a triangle.
                    Note: Order the vertices counter-clockwise when seen from the front. 
                `queries` : Array
                    (M, 3) float32 CUDA array of query points for which the
                    gradient is evaluated.
                `out_query_gradients` : Array
                    (M, 3) float32 CUDA array pre-allocated by the caller.
                    Will be filled with dL/dq for each query.
            )doc") +
       EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
       USE_KAHAN_DOC)
          .c_str());

  // PAYLOAD
  // Gradient wrt payload
  m.def("brute_force_payload_field_grad_wrt_payload_point_normal",
        nb::overload_cast<const ConstPayload_t &, const ConstVec3_t &,
                          const ConstVec3_t &, const ConstVec3_t &, Payload_t &,
                          const nb::object &, const uint64_t, const bool, float, const std::string &>(
            &brute_force_payload_field_grad_wrt_payload),
        "grad_output"_a, "points"_a, "scaled_normals"_a, "queries"_a,
        "out_gradients"_a, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
        "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def brute_force_payload_field_grad_wrt_payload_point_normal(grad_output: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], points: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], scaled_normals: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
        (std::string(R"doc(
                Computes the gradient of the loss with respect to the
                per-primitive payloads of a point cloud.

                NOTE: Brute Force implementation: exact, but in `O(N*M*D)`!

                For each primitive `i`, the output row `i` contains the
                D-vector

                    dL/dv_i = sum_j w_i(q_j) · g_j

                where `w_i(q_j)` is the winding contribution of primitive `i`
                at query `j` and `g_j` is the incoming D-vector adjoint at
                query `j`.

                Parameters
                ----------
                `grad_output` : Array
                    (M, D) float32 CUDA array representing the gradient of the
                    loss with respect to the payload field at each query
                    location (dL/dW). Row `j` is the D-vector adjoint for query
                    `j`, and must be aligned index-for-index with `queries`.
                `points` : Array
                    A (N, 3) float32 CUDA array of point positions.
                `scaled_normals` : Array
                    A (N, 3) float32 CUDA array of scaled normals.
                    The scaled normal direction is the orientation,
                    the scale the associated voronoi area.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points for which the
                    payload field was evaluated.
                `out_gradients` : Array
                    (N, D) float32 CUDA array pre-allocated by the caller.
                    Will be filled with `dL/dv_i` for each primitive.
            )doc") +
         EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  m.def("brute_force_payload_field_grad_wrt_payload_mesh",
        nb::overload_cast<const ConstPayload_t &, const ConstVec3_t &,
                          const TriangleIdx_t &, const ConstVec3_t &,
                          Payload_t &, const nb::object &, const uint64_t, const bool, float>(
            &brute_force_payload_field_grad_wrt_payload),
        "grad_output"_a, "vertices"_a, "triangle_indices"_a, "queries"_a,
        "out_gradients"_a, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
        "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F,
        nb::sig("def brute_force_payload_field_grad_wrt_payload_mesh(grad_output: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], vertices: winder.types.Array[winder.types.Shape[winder.types.K, typing.Literal[3]], winder.types.float32, winder.types.cuda], triangle_indices: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.uint32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0) -> None"),
        (std::string(R"doc(
                Computes the gradient of the loss with respect to the
                per-triangle payloads of a shared-vertex mesh.

                NOTE: Brute Force implementation: exact, but in `O(N*M*D)`!

                The payload is defined per-triangle, so the output is also
                per-triangle: row `i` of `out_gradients` corresponds to the
                i-th triangle in `triangle_indices`, not to a shared vertex.
                Gradients are not accumulated back to the vertices.

                For each triangle `i`:

                    dL/dv_i = sum_j w_i(q_j) · g_j

                where `w_i(q_j)` is the winding contribution of triangle `i`
                at query `j` and `g_j` is the incoming D-vector adjoint.

                Parameters
                ----------
                `grad_output` : Array
                    (M, D) float32 CUDA array representing the gradient of the
                    loss with respect to the payload field at each query
                    location (dL/dW). Row `j` is the D-vector adjoint for query
                    `j`, aligned with `queries`.
                `vertices` : Array
                    A (K, 3) float32 CUDA array holding the shared vertices.
                `triangle_indices` : Array
                    A (N, 3) uint32 index array, where each row defines the
                    three vertices of a triangle.
                    Note: Order the vertices counter-clockwise when seen from the front.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points for which the
                    payload field was evaluated.
                `out_gradients` : Array
                    (N, D) float32 CUDA array pre-allocated by the caller.
                    Will be filled with `dL/dv_i` for each triangle.
            )doc") +
         EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  m.def("brute_force_payload_field_grad_wrt_payload_triangle_soup",
        nb::overload_cast<const ConstPayload_t &, const Triangle_t &,
                          const ConstVec3_t &, Payload_t &, const nb::object &,
                          const uint64_t, const bool, float>(
            &brute_force_payload_field_grad_wrt_payload),
        "grad_output"_a, "triangles"_a, "queries"_a, "out_gradients"_a,
        "epsilon"_a = nb::float_(0.0), "stream"_a = 0, "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F,
        nb::sig("def brute_force_payload_field_grad_wrt_payload_triangle_soup(grad_output: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], triangles: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3], typing.Literal[3]], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0) -> None"),
        (std::string(R"doc(
                Computes the gradient of the loss with respect to the
                per-triangle payloads of an explicit triangle soup.

                NOTE: Brute Force implementation: exact, but in `O(N*M*D)`!

                For each triangle `i`:

                    dL/dv_i = sum_j w_i(q_j) · g_j

                where `w_i(q_j)` is the winding contribution of triangle `i`
                at query `j` and `g_j` is the incoming D-vector adjoint.

                Parameters
                ----------
                `grad_output` : Array
                    (M, D) float32 CUDA array representing the gradient of the
                    loss with respect to the payload field at each query
                    location (dL/dW). Row `j` is the D-vector adjoint for query
                    `j`, aligned with `queries`.
                `triangles` : Array
                    A (N, 3, 3) float32 CUDA array holding N triangles.
                    Note: Order the vertices counter-clockwise when seen from the front.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points for which the
                    payload field was evaluated.
                `out_gradients` : Array
                    (N, D) float32 CUDA array pre-allocated by the caller.
                    Will be filled with `dL/dv_i` for each triangle.
            )doc") +
         EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  // Payload field Gradient wrt geometry
  // --- Payload field: epsilon-only (dL/dε), no per-primitive outputs --------
  m.def("brute_force_payload_field_grad_wrt_epsilon_point_normal",
        &brute_force_payload_field_grad_wrt_epsilon_point_normal,
        "grad_output"_a, "points"_a, "scaled_normals"_a, "payload"_a,
        "queries"_a, "epsilon_gradient"_a, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
        "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def brute_force_payload_field_grad_wrt_epsilon_point_normal(grad_output: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], points: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], scaled_normals: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = True, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
        (std::string(R"doc(
                Computes ONLY `dL/d(epsilon)`, the gradient of the loss with
                respect to the regularization scale `epsilon`, for an oriented
                point cloud; no per-primitive outputs are accumulated or
                scattered.

                NOTE: Brute Force implementation: exact, but in `O(N*M*D)`!

                The payload field interpolates a per-primitive D-vector payload
                `v_i` with the per-primitive winding contribution `w_i(q_j)`;
                `grad_output` row `j` is the incoming D-vector adjoint at query
                `j` (dL/dW). `epsilon` is a single scalar shared by the entire
                field, so contributions from all `N` primitives and `M` queries
                are accumulated into this one `(1,)` output. Numerically
                identical to `brute_force_payload_field_grad_wrt_geometry_point_normal`
                restricted to `epsilon_gradient`.

                Parameters
                ----------
                `grad_output` : Array
                    (M, D) float32 CUDA array, row `j` = D-vector adjoint for
                    query `j`, aligned with `queries`.
                `points` : Array
                    (N, 3) float32 CUDA array of point positions.
                `scaled_normals` : Array
                    (N, 3) float32 CUDA array of area-scaled normals. The
                    scaled normal direction is the orientation; the scale is
                    the associated Voronoi area.
                `payload` : Array
                    (N, D) float32 CUDA array of per-primitive payloads.
                    Row `i` is the D-vector blended by primitive `i`.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points.
                `epsilon_gradient` : Array
                    (1,) float32 CUDA array pre-allocated by the caller. Will
                    be filled with dL/depsilon.
            )doc") +
         EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  m.def("brute_force_payload_field_grad_wrt_epsilon_mesh",
        &brute_force_payload_field_grad_wrt_epsilon_mesh, "grad_output"_a,
        "vertices"_a, "triangle_indices"_a, "payload"_a, "queries"_a,
        "epsilon_gradient"_a, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
        "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F,
        nb::sig("def brute_force_payload_field_grad_wrt_epsilon_mesh(grad_output: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], vertices: winder.types.Array[winder.types.Shape[winder.types.K, typing.Literal[3]], winder.types.float32, winder.types.cuda], triangle_indices: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.uint32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = True, epsilon_area_scale: float = 0.0) -> None"),
        (std::string(R"doc(
                Computes ONLY `dL/d(epsilon)`, the gradient of the loss with
                respect to the regularization scale `epsilon`, for a
                shared-vertex triangle mesh; no per-primitive outputs are
                accumulated, scattered, or summed into shared vertices.

                NOTE: Brute Force implementation: exact, but in `O(N*M*D)`!

                Payload is per-triangle. `grad_output` row `j` is the incoming
                D-vector adjoint at query `j`; `payload` row `i` is the
                D-vector payload blended by triangle `i`. Since `epsilon` is a
                single scalar shared by the entire field, all per-triangle and
                per-query contributions are accumulated into this one `(1,)`
                output. Numerically identical to
                `brute_force_payload_field_grad_wrt_geometry_mesh` restricted
                to `epsilon_gradient`. Per-primitive payload gradients are
                computed separately by `brute_force_payload_field_grad_wrt_payload_mesh`.

                Parameters
                ----------
                `grad_output` : Array
                    (M, D) float32 CUDA array, row `j` = D-vector adjoint for
                    query `j`, aligned with `queries`.
                `vertices` : Array
                    (K, 3) float32 CUDA array holding the shared vertices.
                `triangle_indices` : Array
                    (N, 3) uint32 CUDA array, each row indexes the 3 vertices
                    of a triangle. Order vertices counter-clockwise when seen
                    from the front.
                `payload` : Array
                    (N, D) float32 CUDA array of per-triangle payloads.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points.
                `epsilon_gradient` : Array
                    (1,) float32 CUDA array pre-allocated by the caller. Will
                    be filled with dL/depsilon.
            )doc") +
         EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  m.def("brute_force_payload_field_grad_wrt_epsilon_triangle_soup",
        &brute_force_payload_field_grad_wrt_epsilon_triangle_soup,
        "grad_output"_a, "triangles"_a, "payload"_a, "queries"_a,
        "epsilon_gradient"_a, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
        "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F,
        nb::sig("def brute_force_payload_field_grad_wrt_epsilon_triangle_soup(grad_output: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], triangles: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3], typing.Literal[3]], winder.types.float32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = True, epsilon_area_scale: float = 0.0) -> None"),
        (std::string(R"doc(
                Computes ONLY `dL/d(epsilon)`, the gradient of the loss with
                respect to the regularization scale `epsilon`, for an explicit
                triangle soup; no per-primitive outputs are accumulated or
                scattered.

                NOTE: Brute Force implementation: exact, but in `O(N*M*D)`!

                `grad_output` row `j` is the incoming D-vector adjoint at
                query `j`; `payload` row `i` is the D-vector payload blended
                by triangle `i`. Since `epsilon` is a single scalar shared by
                the entire field, contributions from all `N` triangles and `M`
                queries are accumulated into this one `(1,)` output.
                Numerically identical to
                `brute_force_payload_field_grad_wrt_geometry_triangle_soup`
                restricted to `epsilon_gradient`.

                Parameters
                ----------
                `grad_output` : Array
                    (M, D) float32 CUDA array, row `j` = D-vector adjoint for
                    query `j`, aligned with `queries`.
                `triangles` : Array
                    (N, 3, 3) float32 CUDA array holding N triangles. Order
                    vertices counter-clockwise when seen from the front.
                `payload` : Array
                    (N, D) float32 CUDA array of per-triangle payloads.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points.
                `epsilon_gradient` : Array
                    (1,) float32 CUDA array pre-allocated by the caller. Will
                    be filled with dL/depsilon.
            )doc") +
         EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  m.def("brute_force_payload_field_grad_wrt_geometry_point_normal",
        nb::overload_cast<const ConstPayload_t &, const ConstVec3_t &,
                          const ConstVec3_t &, const ConstPayload_t &,
                          const ConstVec3_t &, GradResult_t &, Scalar_t &,
                          const nb::object &, const uint64_t, const bool, float, const std::string &>(
            &brute_force_payload_field_grad_wrt_geometry),
        "grad_output"_a, "points"_a, "scaled_normals"_a, "payload"_a,
        "queries"_a, "out_gradients"_a, "epsilon_gradient"_a,
        "epsilon"_a = nb::float_(0.0), "stream"_a = 0, "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def brute_force_payload_field_grad_wrt_geometry_point_normal(grad_output: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], points: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], scaled_normals: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[2], typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
        (std::string(R"doc(
                Computes the partial derivatives of the payload field loss
                with respect to the source geometry (point positions and
                scaled normals).

                NOTE: Brute Force implementation: exact, but in `O(N*M*D)`!

                This is the payload-field analogue of
                `brute_force_winding_number_grad_wrt_geometry_point_normal`: it propagates the loss
                gradient from the D-vector payload field back to the geometry,
                using the same weighted contributions as the scalar case.
                For each primitive `i`, the output row `i` contains:

                    output[i, 0] = dL/dn_i   (gradient w.r.t. the scaled normal)
                    output[i, 1] = dL/dp_i   (gradient w.r.t. the point position)

                Parameters
                ----------
                `grad_output` : Array
                    (M, D) float32 CUDA array representing the gradient of the
                    loss with respect to the payload field at each query
                    location (dL/dW). Row `j` is the D-vector adjoint for query
                    `j`, aligned with `queries`.
                `points` : Array
                    A (N, 3) float32 CUDA array of point positions.
                `scaled_normals` : Array
                    A (N, 3) float32 CUDA array of scaled normals.
                    The scaled normal direction is the orientation,
                    the scale the associated voronoi area.
                `payload` : Array
                    A (N, D) float32 CUDA array of per-primitive payloads.
                    Row `i` is the D-vector blended by the winding contribution
                    of primitive `i`.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points for which the
                    payload field was evaluated.
                `out_gradients` : Array
                    (N, 2, 3) float32 CUDA array pre-allocated by the caller.
                    Will be filled with dL/dn_i at index `[i, 0]` and dL/dp_i
                    at index `[i, 1]`.
            )doc") +
         EPSILON_GRADIENT_DOC + EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  m.def("brute_force_payload_field_grad_wrt_geometry_mesh",
        nb::overload_cast<const ConstPayload_t &, const ConstVec3_t &,
                          const TriangleIdx_t &, const ConstPayload_t &,
                          const ConstVec3_t &, VertexGradResult_t &,
                          Scalar_t &, const nb::object &, const uint64_t, const bool, float>(
            &brute_force_payload_field_grad_wrt_geometry),
        "grad_output"_a, "vertices"_a, "triangle_indices"_a, "payload"_a,
        "queries"_a, "out_gradients"_a, "epsilon_gradient"_a,
        "epsilon"_a = nb::float_(0.0), "stream"_a = 0, "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F,
        nb::sig("def brute_force_payload_field_grad_wrt_geometry_mesh(grad_output: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], vertices: winder.types.Array[winder.types.Shape[winder.types.K, typing.Literal[3]], winder.types.float32, winder.types.cuda], triangle_indices: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.uint32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.K, typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0) -> None"),
        (std::string(R"doc(
                Computes the partial derivatives of the payload field loss
                with respect to the shared mesh vertices.

                NOTE: Brute Force implementation: exact, but in `O(N*M*D)`!

                This is the payload-field analogue of
                `brute_force_winding_number_grad_wrt_geometry_mesh`. The payload is per-triangle,
                so each triangle's contribution flows into the shared
                vertices through the usual accumulation step. Output has
                shape (K, 3), with row `i` holding dL/dv_i for vertex `i`.

                Parameters
                ----------
                `grad_output` : Array
                    (M, D) float32 CUDA array representing the gradient of the
                    loss with respect to the payload field at each query
                    location (dL/dW). Row `j` is the D-vector adjoint for query
                    `j`, aligned with `queries`.
                `vertices` : Array
                    A (K, 3) float32 CUDA array holding the shared vertices.
                `triangle_indices` : Array
                    A (N, 3) uint32 index array, where each row defines the
                    three vertices of a triangle.
                    Note: Order the vertices counter-clockwise when seen from the front.
                `payload` : Array
                    A (N, D) float32 CUDA array of per-triangle payloads.
                    Row `i` is the D-vector blended by the winding contribution
                    of triangle `i`.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points for which the
                    payload field was evaluated.
                `out_gradients` : Array
                    (K, 3) float32 CUDA array pre-allocated by the caller.
                    Will be filled with dL/dv_i for each shared vertex.
            )doc") +
         EPSILON_GRADIENT_DOC + EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  m.def("brute_force_payload_field_grad_wrt_geometry_triangle_soup",
        nb::overload_cast<const ConstPayload_t &, const Triangle_t &,
                          const ConstPayload_t &, const ConstVec3_t &,
                          GradResult_t &, Scalar_t &, const nb::object &,
                          const uint64_t, const bool, float>(
            &brute_force_payload_field_grad_wrt_geometry),
        "grad_output"_a, "triangles"_a, "payload"_a, "queries"_a,
        "out_gradients"_a, "epsilon_gradient"_a, "epsilon"_a = nb::float_(0.0),
        "stream"_a = 0, "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F,
        nb::sig("def brute_force_payload_field_grad_wrt_geometry_triangle_soup(grad_output: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], triangles: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3], typing.Literal[3]], winder.types.float32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3], typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0) -> None"),
        (std::string(R"doc(
                Computes the partial derivatives of the payload field loss
                with respect to the vertices of an explicit triangle soup.

                NOTE: Brute Force implementation: exact, but in `O(N*M*D)`!

                This is the payload-field analogue of
                `brute_force_winding_number_grad_wrt_geometry_triangle_soup`. Output has shape
                (N, 3, 3), with `output[i, j]` holding the gradient of the
                loss with respect to vertex `j` of triangle `i`.

                Parameters
                ----------
                `grad_output` : Array
                    (M, D) float32 CUDA array representing the gradient of the
                    loss with respect to the payload field at each query
                    location (dL/dW). Row `j` is the D-vector adjoint for query
                    `j`, aligned with `queries`.
                `triangles` : Array
                    A (N, 3, 3) float32 CUDA array holding N triangles.
                    Note: Order the vertices counter-clockwise when seen from the front.
                `payload` : Array
                    A (N, D) float32 CUDA array of per-triangle payloads.
                    Row `i` is the D-vector blended by the winding contribution
                    of triangle `i`.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points for which the
                    payload field was evaluated.
                `out_gradients` : Array
                    (N, 3, 3) float32 CUDA array pre-allocated by the caller.
                    `output[i, j]` is filled with dL/dv_j for vertex `j` of
                    triangle `i`.
            )doc") +
         EPSILON_GRADIENT_DOC + EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  // payload field gradients wrt queries
  m.def("brute_force_payload_field_grad_wrt_queries_point_normal",
        nb::overload_cast<const ConstPayload_t &, const ConstVec3_t &,
                          const ConstVec3_t &, const ConstPayload_t &,
                          const ConstVec3_t &, Vec3_t &, const nb::object &, const uint64_t,
                          const bool, float, const std::string &>(
            &brute_force_payload_field_grad_wrt_queries),
        "grad_output"_a, "points"_a, "scaled_normals"_a, "payload"_a,
        "queries"_a, "out_query_gradients"_a, "epsilon"_a = nb::float_(0.0),
        "stream"_a = 0, "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def brute_force_payload_field_grad_wrt_queries_point_normal(grad_output: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], points: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], scaled_normals: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_query_gradients: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = True, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
        (std::string(R"doc(
                Computes the gradient of the payload field loss with respect
                to the query positions for a point cloud.

                NOTE: Brute Force implementation: exact, but in `O(N*M*D)`!

                This is the query-side counterpart of
                `brute_force_payload_field_grad_wrt_payload_point_normal`. For each query
                `q_j`, it produces a 3-vector

                    dL/dq_j = sum_i ⟨g_j, v_i⟩ · ∂w_i(q_j)/∂q_j

                where `g_j` is the D-vector adjoint at query `j` and `v_i` is
                the payload of primitive `i`.

                Parameters
                ----------
                `grad_output` : Array
                    (M, D) float32 CUDA array representing the gradient of the
                    loss with respect to the payload field at each query
                    location (dL/dW). Row `j` is the D-vector adjoint for query
                    `j`, aligned with `queries`.
                `points` : Array
                    A (N, 3) float32 CUDA array of point positions.
                `scaled_normals` : Array
                    A (N, 3) float32 CUDA array of scaled normals.
                    The scaled normal direction is the orientation,
                    the scale the associated voronoi area.
                `payload` : Array
                    A (N, D) float32 CUDA array of per-primitive payloads.
                    Row `i` is the D-vector blended by the winding contribution
                    of primitive `i`.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points for which the
                    payload field was evaluated.
                `out_query_gradients` : Array
                    (M, 3) float32 CUDA array pre-allocated by the caller.
                    Will be filled with dL/dq_j for each query.
            )doc") +
         EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  m.def("brute_force_payload_field_grad_wrt_queries_mesh",
        nb::overload_cast<const ConstPayload_t &, const ConstVec3_t &,
                          const TriangleIdx_t &, const ConstPayload_t &,
                          const ConstVec3_t &, Vec3_t &, const nb::object &, const uint64_t,
                          const bool, float>(
            &brute_force_payload_field_grad_wrt_queries),
        "grad_output"_a, "vertices"_a, "triangle_indices"_a, "payload"_a,
        "queries"_a, "out_query_gradients"_a, "epsilon"_a = nb::float_(0.0),
        "stream"_a = 0, "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F,
        nb::sig("def brute_force_payload_field_grad_wrt_queries_mesh(grad_output: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], vertices: winder.types.Array[winder.types.Shape[winder.types.K, typing.Literal[3]], winder.types.float32, winder.types.cuda], triangle_indices: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.uint32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_query_gradients: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = True, epsilon_area_scale: float = 0.0) -> None"),
        (std::string(R"doc(
                Computes the gradient of the payload field loss with respect
                to the query positions for a shared-vertex mesh.

                NOTE: Brute Force implementation: exact, but in `O(N*M*D)`!

                This is the query-side counterpart of
                `brute_force_payload_field_grad_wrt_payload_mesh`. For each query `q_j`,
                it produces a 3-vector

                    dL/dq_j = sum_i ⟨g_j, v_i⟩ · ∂w_i(q_j)/∂q_j

                where `g_j` is the D-vector adjoint at query `j` and `v_i` is
                the payload of triangle `i`.

                Parameters
                ----------
                `grad_output` : Array
                    (M, D) float32 CUDA array representing the gradient of the
                    loss with respect to the payload field at each query
                    location (dL/dW). Row `j` is the D-vector adjoint for query
                    `j`, aligned with `queries`.
                `vertices` : Array
                    A (K, 3) float32 CUDA array holding the shared vertices.
                `triangle_indices` : Array
                    A (N, 3) uint32 index array, where each row defines the
                    three vertices of a triangle.
                    Note: Order the vertices counter-clockwise when seen from the front.
                `payload` : Array
                    A (N, D) float32 CUDA array of per-triangle payloads.
                    Row `i` is the D-vector blended by the winding contribution
                    of triangle `i`.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points for which the
                    payload field was evaluated.
                `out_query_gradients` : Array
                    (M, 3) float32 CUDA array pre-allocated by the caller.
                    Will be filled with dL/dq_j for each query.
            )doc") +
         EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  m.def("brute_force_payload_field_grad_wrt_queries_triangle_soup",
        nb::overload_cast<const ConstPayload_t &, const Triangle_t &,
                          const ConstPayload_t &, const ConstVec3_t &, Vec3_t &,
                          const nb::object &, const uint64_t, const bool, float>(
            &brute_force_payload_field_grad_wrt_queries),
        "grad_output"_a, "triangles"_a, "payload"_a, "queries"_a,
        "out_query_gradients"_a, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
        "use_kahan"_a = true,
        "epsilon_area_scale"_a = 0.F,
        nb::sig("def brute_force_payload_field_grad_wrt_queries_triangle_soup(grad_output: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], triangles: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3], typing.Literal[3]], winder.types.float32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_query_gradients: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = True, epsilon_area_scale: float = 0.0) -> None"),
        (std::string(R"doc(
                Computes the gradient of the payload field loss with respect
                to the query positions for an explicit triangle soup.

                NOTE: Brute Force implementation: exact, but in `O(N*M*D)`!

                This is the query-side counterpart of
                `brute_force_payload_field_grad_wrt_payload_triangle_soup`. For each query
                `q_j`, it produces a 3-vector

                    dL/dq_j = sum_i ⟨g_j, v_i⟩ · ∂w_i(q_j)/∂q_j

                where `g_j` is the D-vector adjoint at query `j` and `v_i` is
                the payload of triangle `i`.

                Parameters
                ----------
                `grad_output` : Array
                    (M, D) float32 CUDA array representing the gradient of the
                    loss with respect to the payload field at each query
                    location (dL/dW). Row `j` is the D-vector adjoint for query
                    `j`, aligned with `queries`.
                `triangles` : Array
                    A (N, 3, 3) float32 CUDA array holding N triangles.
                    Note: Order the vertices counter-clockwise when seen from the front.
                `payload` : Array
                    A (N, D) float32 CUDA array of per-triangle payloads.
                    Row `i` is the D-vector blended by the winding contribution
                    of triangle `i`.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points for which the
                    payload field was evaluated.
                `out_query_gradients` : Array
                    (M, 3) float32 CUDA array pre-allocated by the caller.
                    Will be filled with dL/dq_j for each query.
            )doc") +
         EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc" +
         USE_KAHAN_DOC)
            .c_str());

  // ===========================================================================
  // WindingField
  // ===========================================================================
  nb::class_<WindingField>(m, "WindingField")
      // --- Triangle Mesh Constructor ---
      .def(nb::init<const Triangle_t &, const uint64_t>(), "triangles"_a,
           "stream"_a = 0,
           nb::sig(
               "def __init__(self, triangles: "
               "winder.types.Array[winder.types.Shape[winder.types.N, "
               "typing.Literal[3], typing.Literal[3]], winder.types.float32, "
               "winder.types.cuda], stream: int = 0) -> None"),
           R"doc(
                Initialize the engine for fast winding number calculation using a triangle soup.
                
                Parameters
                ----------
                `triangles` : Array
                    A (N, 3, 3) float32 CUDA array holding N triangles
                    which consists of 3 vertices. 
                    Note: Order the vertices counter-clockwise when seen from the front. 
                `stream`: int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream. 
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc")

      .def(nb::init<const ConstVec3_t &, const TriangleIdx_t &,
                    const uint64_t>(),
           "vertices"_a, "triangle_indices"_a, "stream"_a = 0,
           nb::sig(
               "def __init__(self, vertices: "
               "winder.types.Array[winder.types.Shape[winder.types.K, "
               "typing.Literal[3]], winder.types.float32, winder.types.cuda], "
               "triangle_indices: "
               "winder.types.Array[winder.types.Shape[winder.types.N, "
               "typing.Literal[3]], winder.types.uint32, winder.types.cuda], "
               "stream: int = 0) -> None"),
           R"doc(
                Initialize the engine for fast winding number calculation using a triangle soup with N Triangles using K shared vertices.
                
                Parameters
                ----------
                `vertices` : Array
                    A (K, 3) float32 CUDA array holding K vertices.
                `triangle_indices`: Array
                    A (N, 3) index array, where each row defines the three vertices of a triangle.
                    Note: Order the vertices counter-clockwise when seen from the front. 
                `stream`: int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream. 
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc")

      // --- Point Cloud Constructor ---
      .def(nb::init<const ConstVec3_t &, const ConstVec3_t &, const uint64_t>(),
           "points"_a, "scaled_normals"_a, "stream"_a = 0,
           nb::sig(
               "def __init__(self, points: "
               "winder.types.Array[winder.types.Shape[winder.types.N, "
               "typing.Literal[3]], winder.types.float32, winder.types.cuda], "
               "scaled_normals: "
               "winder.types.Array[winder.types.Shape[winder.types.N, "
               "typing.Literal[3]], winder.types.float32, winder.types.cuda], "
               "stream: int = 0) -> None"),
           R"doc(
                Initialize the engine for fast winding number calculation using a point cloud with scaled normals.
                
                Parameters
                ----------
                `points` : Array
                    A (N, 3) float32 CUDA array of point positions.
                `scaled_normals` : Array
                    A (N, 3) float32 CUDA array of scaled normals. 
                    The scaled normal direction is the orientation,
                    the scale the associated voronoi area.
                `stream`: int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream. 
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc")

      // --- Inference -------------------------------------------------------
      .def("evaluate", &WindingField::evaluate, "queries"_a,
           "out_winding_numbers"_a, "beta"_a = -1.F, "epsilon"_a = nb::float_(0.0),
           "stream"_a = 0,
           "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def evaluate(self, queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_winding_numbers: winder.types.Array[winder.types.Shape[winder.types.M], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
           (std::string(R"doc(
                Computes the winding number at the given query locations.

                Parameters
                ----------
                `queries` : Array
                    (M, 3) CUDA array of query points for which the winding number field is evaluated.
                `out_winding_numbers`:
                    (M,) float32 CUDA array pre allocated. Will be filled with the winding numbers for the queries
                `beta`    : float
                    Scalar that controls the degree of approximation.
                    Larger beta leads to more precise results, but also slower execution.
                    Use any negative number to get default values.
                    Default for point clouds is 2.3.
                    Default for triangles is 2.0
            )doc") +
            EPSILON_DOC + R"doc(
                `stream`  : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream. 
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc")
               .c_str())

      .def("query_gradients", &WindingField::query_gradients, "grad_output"_a,
           "queries"_a, "out_query_gradients"_a, "beta"_a = -1.F,
           "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
           "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def query_gradients(self, grad_output: winder.types.Array[winder.types.Shape[winder.types.M], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_query_gradients: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
           (std::string(R"doc(
                Computes the gradient of a scalar loss with respect to the query
                positions, using the same acceleration structure that this engine
                uses for `compute`.

                This is the query-side counterpart of `WindingFieldAdjoint.compute`:
                `WindingFieldAdjoint` propagates the adjoint to the source geometry,
                whereas this method propagates it to the query coordinates.

                The intended usage pattern is:

                    engine = WindingField(triangles, stream)
                    wn = torch.empty(M, device="cuda")
                    engine.evaluate(queries, wn, beta=2.3, epsilon=0.004, stream=stream)

                    loss = some_loss(wn)
                    loss.backward()
                    dL_dw = wn.grad                       # or any (M,) tensor

                    grad_q = torch.empty(M, 3, device="cuda")
                    engine.query_gradients(dL_dw, queries, grad_q,
                                                   beta=2.3, epsilon=0.004,
                                                   stream=stream)

                The BVH8 built at construction is reused; no re-build is triggered
                by this call. The traversal is independent of `compute` — the
                user is free to call it once, many times with different adjoints,
                or not at all.

                For each query index j the kernel computes:

                    dL/dq_j = g_j * sum_i dw_i(q_j) / dq_j

                where g_j = grad_output[j] is the adjoint supplied by the caller.
                The adjoint is applied once per query, not per (query, primitive)
                pair.

                Parameters
                ----------
                `grad_output` : Array
                    (M,) float32 CUDA array representing the gradient of the loss
                    with respect to the winding numbers at each query. Must be
                    aligned index-for-index with `queries`.
                `queries` : Array
                    (M, 3) float32 CUDA array of query points for which the
                    gradient is evaluated. The order is preserved in the output.
                `out_query_gradients` : Array
                    (M, 3) float32 CUDA array pre-allocated by the caller.
                    Will be filled with dL/dq for each query. 
                `beta` : float
                    Barnes-Hut opening criterion. Same semantics and defaults as
                    in `compute`. Larger beta leads to more precise results but
                    also slower execution. Use any negative number to get the
                    default (2.0 for triangles, 3.3 for point clouds).
            )doc") +
            EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc")
               .c_str())

      .def("geometry_gradients", &WindingField::geometry_gradients,
           "grad_output"_a, "queries"_a, "out_gradients"_a,
           "epsilon_gradient"_a, "beta"_a = -1.F, "epsilon"_a = nb::float_(0.0),
           "stream"_a = 0, "exact_transpose"_a = false,
           "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def geometry_gradients(self, grad_output: winder.types.Array[winder.types.Shape[winder.types.M], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[2], typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, exact_transpose: bool = False, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
           (std::string(R"doc(
                Computes the partial derivatives w.r.t. the point positions,
                scaled normals, and epsilon using the two-stage (harmonic
                rank-5) adjoint, directly reusing this `WindingField`'s
                geometry BVH without building a query BVH.

                Supported for point-cloud `WindingField` instances only. For
                meshes and triangle soups (or small point clouds where
                reversed traversal is faster), use `WindingFieldAdjoint`.

                Parameters
                ----------
                `grad_output` : Array
                    (M,) float32 CUDA array of upstream adjoints dL/dw.
                `queries` : Array
                    (M, 3) float32 CUDA array of query positions.
                `out_gradients` : Array
                    (N, 2, 3) float32 CUDA array: `[i, 0]` receives dL/dn_i
                    and `[i, 1]` receives dL/dp_i.
                `epsilon_gradient` : Array
                    (1,) float32 CUDA array receiving dL/d(epsilon).
                `beta` : float
                    Barnes-Hut opening criterion. Use any negative number for
                    the calibrated two-stage default.
                `exact_transpose` : bool, optional
                    When `False` (default), both dL/dp and dL/dn use full
                    harmonic rank-5 local expansions (higher dL/dn accuracy at
                    no extra cost). Set `True` to restrict dL/dn to rank 3 so
                    that it matches the exact transpose of the order-2 forward
                    approximation.
            )doc") +
            EPSILON_DOC + R"doc(
                `stream` : int, optional
                    Raw 64-bit CUDA stream handle. Default is 0.
            )doc")
               .c_str())

      // --- Utilities -------------------------------------------------------
      .def("dump", &WindingField::dump, nb::sig("def dump(self) -> str"),
           R"doc(
            Returns a detailed .dot string representation of the internal BVH8 Tree.
          )doc");

  // ===========================================================================
  // WindingFieldAdjoint
  // ===========================================================================
  nb::class_<WindingFieldAdjoint>(m, "WindingFieldAdjoint")
      .def(nb::init<const ConstVec3_t &, const ConstScalar_t &, uint64_t>(),
           "queries"_a, "grad_output"_a, "stream"_a = 0,
           nb::sig(
               "def __init__(self, queries: "
               "winder.types.Array[winder.types.Shape[winder.types.M, "
               "typing.Literal[3]], winder.types.float32, winder.types.cuda], "
               "grad_output: "
               "winder.types.Array[winder.types.Shape[winder.types.M], "
               "winder.types.float32, winder.types.cuda], "
               "stream: int = 0) -> None"),
           R"doc(
                Initialize the engine for fast gradient calculation from the given queries.
                
                Parameters
                ----------
                `queries` : Array
                    A (M, 3) float32 CUDA array holding M query positions (xyz).
                    The gradient is computed for a loss computed for the winding numbers
                    at those query locations.
                `grad_output` : Array
                    (M,) float32 CUDA array representing the gradient of the loss
                    with respect to the winding numbers at the queries.
                `stream`  : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream. 
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
                    )doc")

      // --- epsilon-only gradients (dL/dε only, no per-primitive outputs) -----
      .def("mesh_epsilon_gradient", &WindingFieldAdjoint::mesh_epsilon_gradient,
           "vertices"_a, "triangle_indices"_a, "epsilon_gradient"_a,
           "beta"_a = -1.F, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
           "epsilon_area_scale"_a = 0.F,
        nb::sig("def mesh_epsilon_gradient(self, vertices: winder.types.Array[winder.types.Shape[winder.types.K, typing.Literal[3]], winder.types.float32, winder.types.cuda], triangle_indices: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.uint32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, epsilon_area_scale: float = 0.0) -> None"),
           (std::string(R"doc(
                Computes ONLY `dL/d(epsilon)`, the gradient of the loss with
                respect to the regularization scale `epsilon`, for a
                shared-vertex triangle mesh, using the BVH-accelerated
                Barnes-Hut traversal.

                Skips per-primitive output accumulation + output scatter; the
                full per-primitive outputs of `mesh_gradients` are NOT computed
                (in particular, per-triangle contributions are not scattered
                into shared vertices). Same `grad_output`, `beta`, `epsilon`,
                `stream`, and epsilon-gradient semantics as `mesh_gradients`;
                numerically identical to its `epsilon_gradient`, output shape
                `(1,)`. Since `epsilon` is a single scalar shared by the entire
                field, contributions from all `N` triangles and `M` queries are
                accumulated into this one entry.

                Parameters
                ----------
                `vertices` : Array
                    (K, 3) float32 CUDA array holding the shared vertices.
                `triangle_indices` : Array
                    (N, 3) uint32 CUDA array, each row indexes 3 vertices of a
                    triangle. Order vertices counter-clockwise when seen from
                    the front.
                `epsilon_gradient` : Array
                    (1,) float32 CUDA array pre-allocated by the caller. Will
                    be filled with dL/depsilon.
                `beta` : float
                    Barnes-Hut opening criterion. Same semantics as in
                    `mesh_gradients`. Use any negative number to fall back to
                    the default.
            )doc") +
            EPSILON_DOC + R"doc(
                `stream` : int, optional
                    Raw 64-bit CUDA stream handle for the compute kernel.
                    Default is 0 (default/null stream).
            )doc")
               .c_str())
      .def(
          "triangle_epsilon_gradient",
          &WindingFieldAdjoint::triangle_epsilon_gradient, "triangles"_a,
          "epsilon_gradient"_a, "beta"_a = -1.F, "epsilon"_a = nb::float_(0.0),
          "stream"_a = 0,
          "epsilon_area_scale"_a = 0.F,
        nb::sig("def triangle_epsilon_gradient(self, triangles: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3], typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, epsilon_area_scale: float = 0.0) -> None"),
          (std::string(R"doc(
                Computes ONLY `dL/d(epsilon)`, the gradient of the loss with
                respect to the regularization scale `epsilon`, for an explicit
                triangle soup, using the BVH-accelerated Barnes-Hut traversal.

                Skips per-primitive output accumulation + output scatter; the
                full per-primitive outputs of `triangle_gradients` are NOT
                computed. Same `grad_output`, `beta`, `epsilon`, `stream`, and
                epsilon-gradient semantics as `triangle_gradients`; numerically
                identical to its `epsilon_gradient`, output shape `(1,)`. Since
                `epsilon` is a single scalar shared by the entire field,
                contributions from all `N` triangles and `M` queries are
                accumulated into this one entry.

                Parameters
                ----------
                `triangles` : Array
                    (N, 3, 3) float32 CUDA array holding N triangles. Order
                    vertices counter-clockwise when seen from the front.
                `epsilon_gradient` : Array
                    (1,) float32 CUDA array pre-allocated by the caller. Will
                    be filled with dL/depsilon.
                `beta` : float
                    Barnes-Hut opening criterion. Same semantics as in
                    `triangle_gradients`. Use any negative number to fall back
                    to the default.
            )doc") +
           EPSILON_DOC + R"doc(
                `stream` : int, optional
                    Raw 64-bit CUDA stream handle for the compute kernel.
                    Default is 0 (default/null stream).
            )doc")
              .c_str())
      .def("point_normal_epsilon_gradient",
           &WindingFieldAdjoint::point_normal_epsilon_gradient, "points"_a,
           "scaled_normals"_a, "epsilon_gradient"_a, "beta"_a = -1.F,
           "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
           "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def point_normal_epsilon_gradient(self, points: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], scaled_normals: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
           (std::string(R"doc(
                Computes ONLY `dL/d(epsilon)`, the gradient of the loss with
                respect to the regularization scale `epsilon`, for an oriented
                point cloud, using the BVH-accelerated Barnes-Hut traversal.

                Skips per-primitive output accumulation + output scatter; the
                full per-primitive outputs of `point_normal_gradients` are NOT
                computed. Same `grad_output`, `beta`, `epsilon`, `stream`, and
                epsilon-gradient semantics as `point_normal_gradients`;
                numerically identical to its `epsilon_gradient`, output shape
                `(1,)`. Since `epsilon` is a single scalar shared by the entire
                field, contributions from all `N` primitives and `M` queries
                are accumulated into this one entry.

                Parameters
                ----------
                `points` : Array
                    (N, 3) float32 CUDA array of point positions.
                `scaled_normals` : Array
                    (N, 3) float32 CUDA array of area-scaled normals. The
                    scaled normal direction is the orientation; the scale is
                    the associated Voronoi area.
                `epsilon_gradient` : Array
                    (1,) float32 CUDA array pre-allocated by the caller. Will
                    be filled with dL/depsilon.
                `beta` : float
                    Barnes-Hut opening criterion. Same semantics as in
                    `point_normal_gradients`. Use any negative number to fall
                    back to the default.
            )doc") +
            EPSILON_DOC + R"doc(
                `stream` : int, optional
                    Raw 64-bit CUDA stream handle for the compute kernel.
                    Default is 0 (default/null stream).
            )doc")
               .c_str())
      .def("mesh_gradients",
           nb::overload_cast<const ConstVec3_t &, const TriangleIdx_t &,
                             VertexGradResult_t &, Scalar_t &, float,
                             const nb::object &, const uint64_t, float>(
               &WindingFieldAdjoint::mesh_gradients),
           "vertices"_a, "triangle_indices"_a, "out_gradients"_a,
           "epsilon_gradient"_a, "beta"_a = -1.F, "epsilon"_a = nb::float_(0.0),
           "stream"_a = 0,
           "epsilon_area_scale"_a = 0.F,
        nb::sig("def mesh_gradients(self, vertices: winder.types.Array[winder.types.Shape[winder.types.K, typing.Literal[3]], winder.types.float32, winder.types.cuda], triangle_indices: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.uint32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.K, typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, epsilon_area_scale: float = 0.0) -> None"),
           (std::string(R"doc(
                Compute the partial derivatives w.r.t. the given triangle mesh vertex
                positions (shared vertices, indexed triangles).

                This method propagates the gradient of a scalar loss function with
                respect to the computed winding numbers back to the geometry.

                Parameters
                ----------
                `vertices`  : Array
                    (K, 3) float32 CUDA array representing the shared vertices used in the triangles
                    for which the winding numbers and loss were computed.
                `triangle_indices`: Array
                    A (N, 3) index array, where each row defines the three vertices of a triangle.
                    Note: Order the vertices counter-clockwise when seen from the front. 
                `out_gradients`:
                    Array (K, 3) float32 CUDA array, to which the results are written.
                    output[i] represents the gradient of the loss 
                      with respect to the vertex i (dL/dv_i)
                      Calculated as: dL/dv_i = (dL/dw)^T * (dw/dv_i).
                `beta`    : float
                    Scalar that controls the degree of approximation.
                    Larger beta leads to more precise results, but also slower execution.
                    Use any negative number to get default values.
                    Default for triangles is 2.3 
            )doc") +
            EPSILON_GRADIENT_DOC + EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream. 
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc")
               .c_str())

      // --- triangle_gradients -------------------------------------------
      .def("triangle_gradients",
           nb::overload_cast<const Triangle_t &, GradResult_t &,
                             Scalar_t &, float, const nb::object &, const uint64_t, float>(
               &WindingFieldAdjoint::triangle_gradients),
           "triangles"_a, "out_gradients"_a, "epsilon_gradient"_a,
           "beta"_a = -1.F, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
           "epsilon_area_scale"_a = 0.F,
        nb::sig("def triangle_gradients(self, triangles: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3], typing.Literal[3]], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3], typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, epsilon_area_scale: float = 0.0) -> None"),
           (std::string(R"doc(
                Compute the partial derivatives w.r.t. the vertices of an explicit
                triangle soup.

                This method propagates the gradient of a scalar loss function with
                respect to the computed winding numbers back to the geometry.

                Parameters
                ----------
                `triangles`  : Array
                    (N, 3, 3) float32 CUDA array representing the triangles used 
                    to evaluate the winding numbers for which the winding numbers and loss was computed.
                `out_gradients` :
                    Array (N, 3, 3) float32 CUDA array, to which the results are written
                    output[i, j] represents the gradient of the loss 
                      with respect to the vertex j of triangle i  (dL/dv_j)
                      Calculated as: dL/dv_j = (dL/dw)^T * (dw/dv_j).
                `beta`    : float
                    Scalar that controls the degree of approximation.
                    Larger beta leads to more precise results, but also slower execution.
                    Use any negative number to get default values.
                    Default for triangles is 2.3 
            )doc") +
            EPSILON_GRADIENT_DOC + EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream. 
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc")
               .c_str())

      // --- point_normal_gradients --------------------------------------------
      .def("point_normal_gradients",
           &WindingFieldAdjoint::point_normal_gradients, "points"_a,
           "scaled_normals"_a, "out_gradients"_a, "epsilon_gradient"_a,
           "beta"_a = -1.F, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
           "method"_a = "auto", "exact_transpose"_a = false,
           nb::arg("field").none() = nb::none(),
           "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def point_normal_gradients(self, points: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], scaled_normals: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[2], typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, method: str = 'auto', exact_transpose: bool = False, field: WindingField | None = None, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
           (std::string(R"doc(
                Compute the partial derivatives w.r.t. the given point positions
                and scaled normals.

                This method propagates the gradient of a scalar loss function with
                respect to the computed winding numbers back to the geometry.

                Parameters
                ----------
                `points`  : Array
                    (N, 3) float32 CUDA array representing the point positions for which the
                    winding numbers and loss were computed.
                `scaled_normals` : Array
                    (N, 3) float32 CUDA array representing the area-scaled normals for which the
                    winding numbers and loss were computed.
                `out_gradients`:
                    Array (N, 2, 3) float32 CUDA array, to which the results are written.
                    output[i, 0] represents the gradient of the loss
                      with respect to the input scaled normals at index i (dL/dn).
                      Calculated as: dL/dn = (dL/dw)^T * (dw/dn).
                    output[i, 1] represents the gradient of the loss
                      with respect to the source positions at index i (dL/dp)
                      Calculated as: dL/dp = (dL/dw)^T * (dw/dp).
                `beta`    : float
                    Scalar that controls the degree of approximation.
                    Larger beta leads to more precise results, but also slower execution.
                    Use any negative number to get the calibrated per-method default
                    (matched accuracy across `reversed` and `twostage`).
                `method`  : {"auto", "reversed", "twostage"}, optional
                    Adjoint traversal algorithm. `"auto"` (default) chooses
                    between `"reversed"` (query-BVH traversal with automatic
                    subtree splitting, fastest for small/medium point clouds)
                    and `"twostage"` (harmonic rank-5 local expansions on the
                    geometry BVH, fastest for large point clouds).
                `exact_transpose` : bool, optional
                    Two-stage only: when `False` (default), dL/dn uses full
                    rank-5 harmonic accuracy at no extra cost; when `True`,
                    dL/dn is restricted to rank 3 (exact transpose of the
                    order-2 forward approximation).
                `field`   : WindingField, optional
                    Optional point-cloud `WindingField` built from the same
                    `(points, scaled_normals)`. When supplied and two-stage is
                    selected, its geometry BVH is reused instead of rebuilding.
            )doc") +
            EPSILON_GRADIENT_DOC + EPSILON_DOC + R"doc(
                `stream` : int, optional
                    The raw 64-bit identifier (handle) of a CUDA stream.
                    Allows enqueuing operations asynchronously within deep learning frameworks.
                    For example, in PyTorch pass: `torch.cuda.current_stream().cuda_stream`.
                    Default is 0 (the default/null stream).
            )doc")
               .c_str())

      .def("dump", &WindingFieldAdjoint::dump, nb::sig("def dump(self) -> str"),
           R"doc(
            Returns a detailed .dot string representation of the internal BVH8 Tree.
          )doc");
  // ===========================================================================
  // PayloadField
  // ===========================================================================
  nb::class_<PayloadField>(m, "PayloadField")
      // --- Triangle soup ---
      .def(nb::init<const Triangle_t &, const ConstPayload_t &,
                    const uint64_t>(),
           "triangles"_a, "payload"_a, "stream"_a = 0,
           nb::sig(
               "def __init__(self, triangles: "
               "winder.types.Array[winder.types.Shape[winder.types.N, "
               "typing.Literal[3], typing.Literal[3]], winder.types.float32, "
               "winder.types.cuda], payload: "
               "winder.types.Array[winder.types.Shape[winder.types.N, "
               "winder.types.D], winder.types.float32, winder.types.cuda], "
               "stream: int = 0) -> None"),
           R"doc(
              Initialize the payload field engine from an explicit triangle soup.

              Parameters
              ----------
              `triangles` : Array
                  (N, 3, 3) float32 CUDA array holding N triangles.
                  Note: Order the vertices counter-clockwise when seen from the front.
              `payload` : Array
                  (N, D) float32 CUDA array. Row `i` is the D-vector blended by
                  triangle `i`'s winding contribution. `D` must be one of
                  {1, 2, 3, 4, 8, 16, 32, 64, 128}.
              `stream` : int, optional
                  Raw 64-bit CUDA stream handle. Default is 0.
          )doc")

      // --- Mesh ---
      .def(nb::init<const ConstVec3_t &, const TriangleIdx_t &,
                    const ConstPayload_t &, const uint64_t>(),
           "vertices"_a, "triangle_indices"_a, "payload"_a, "stream"_a = 0,
           nb::sig(
               "def __init__(self, vertices: "
               "winder.types.Array[winder.types.Shape[winder.types.K, "
               "typing.Literal[3]], winder.types.float32, winder.types.cuda], "
               "triangle_indices: "
               "winder.types.Array[winder.types.Shape[winder.types.N, "
               "typing.Literal[3]], winder.types.uint32, winder.types.cuda], "
               "payload: "
               "winder.types.Array[winder.types.Shape[winder.types.N, "
               "winder.types.D], winder.types.float32, winder.types.cuda], "
               "stream: int = 0) -> None"),
           R"doc(
              Initialize the payload field engine from a shared-vertex mesh.

              Parameters
              ----------
              `vertices` : Array
                  (K, 3) float32 CUDA array holding K vertices.
              `triangle_indices` : Array
                  (N, 3) uint32 CUDA array, each row indexes 3 vertices of a triangle.
                  Note: Order the vertices counter-clockwise when seen from the front.
              `payload` : Array
                  (N, D) float32 CUDA array, one D-vector per triangle (not
                  per vertex). `D` must be one of {1, 2, 3, 4, 8, 16, 32, 64, 128}.
              `stream` : int, optional
                  Raw 64-bit CUDA stream handle. Default is 0.
          )doc")

      // --- Point cloud ---
      .def(nb::init<const ConstVec3_t &, const ConstVec3_t &,
                    const ConstPayload_t &, const uint64_t>(),
           "points"_a, "scaled_normals"_a, "payload"_a, "stream"_a = 0,
           nb::sig(
               "def __init__(self, points: "
               "winder.types.Array[winder.types.Shape[winder.types.N, "
               "typing.Literal[3]], winder.types.float32, winder.types.cuda], "
               "scaled_normals: "
               "winder.types.Array[winder.types.Shape[winder.types.N, "
               "typing.Literal[3]], winder.types.float32, winder.types.cuda], "
               "payload: "
               "winder.types.Array[winder.types.Shape[winder.types.N, "
               "winder.types.D], winder.types.float32, winder.types.cuda], "
               "stream: int = 0) -> None"),
           R"doc(
              Initialize the payload field engine from an oriented point cloud.

              Parameters
              ----------
              `points` : Array
                  (N, 3) float32 CUDA array of point positions.
              `scaled_normals` : Array
                  (N, 3) float32 CUDA array of area-scaled normals.
                  The scaled normal direction is the orientation,
                  the scale is the associated Voronoi area.
              `payload` : Array
                  (N, D) float32 CUDA array, one D-vector per point.
                  `D` must be one of {1, 2, 3, 4, 8, 16, 32, 64, 128}.
              `stream` : int, optional
                  Raw 64-bit CUDA stream handle. Default is 0.
          )doc")

      // --- Forward ---
      .def("evaluate", &PayloadField::evaluate, "queries"_a, "out_payload"_a,
           "beta"_a = -1.F, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
           "use_kahan"_a = false,
           "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def evaluate(self, queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_payload: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
           (std::string(R"doc(
              Computes the payload field at the given query locations.

              `out_payload` is filled with

                  w_V(q_j) = sum_i v_i * w(q_j | g_i)

              where `w(q_j | g_i)` is the winding contribution of primitive
              `i` at query `j`. For `D=1` and `v_i = 1` for all `i`, this
              reduces exactly to the scalar winding number field.

              Parameters
              ----------
              `queries` : Array
                  (M, 3) float32 CUDA array of query points.
              `out_payload` : Array
                  (M, D) float32 CUDA array pre-allocated by the caller.
              `beta` : float
                  Barnes-Hut opening criterion. Use any negative number to
                  get the default (2.3 for point clouds, 2.0 for triangles).
              `epsilon` : float
                  Dimensionless regularization scale. See the scalar engine's
                  docstring for details. Default is 0.0 (unregularized).
              `stream` : int, optional
                  Raw 64-bit CUDA stream handle. Default is 0.
          )doc") +
            USE_KAHAN_DOC)
               .c_str())

      // --- Query gradients ---
      .def("query_gradients", &PayloadField::query_gradients, "grad_output"_a,
           "queries"_a, "out_query_gradients"_a, "beta"_a = -1.F,
           "epsilon"_a = nb::float_(0.0), "stream"_a = 0, "use_kahan"_a = false,
           "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def query_gradients(self, grad_output: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_query_gradients: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
           (std::string(R"doc(
              Computes the gradient of the loss with respect to the query
              positions.

              Intended usage:

                  engine = PayloadField(triangles, payload, stream)
                  out = torch.empty(M, D, device="cuda")
                  engine.evaluate(queries, out, beta=2.3, epsilon=0.004,
                                  stream=stream)
                  loss = some_loss(out)
                  loss.backward()
                  dL_dW = out.grad
                  grad_q = torch.empty(M, 3, device="cuda")
                  engine.query_gradients(dL_dW, queries, grad_q,
                                                 beta=2.3, epsilon=0.004,
                                                 stream=stream)

              The BVH8 built at construction is reused; no re-build is
              triggered by this call.

              Parameters
              ----------
              `grad_output` : Array
                  (M, D) float32 CUDA array — gradient of the loss w.r.t. the
                  payload field at each query. Row `j` is the D-vector adjoint
                  for query `j`, aligned index-for-index with `queries`.
              `queries` : Array
                  (M, 3) float32 CUDA array of query points.
              `out_query_gradients` : Array
                  (M, 3) float32 CUDA array pre-allocated by the caller.
              `beta`, `epsilon`, `stream` : as in `compute`.
          )doc") +
            USE_KAHAN_DOC)
               .c_str())

      // --- Two-stage payload gradients (point clouds, D <= 8) ---
      .def("payload_gradients", &PayloadField::payload_gradients,
           "grad_output"_a, "queries"_a, "out_gradients"_a, "beta"_a = -1.F,
           "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
           "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def payload_gradients(self, grad_output: winder.types.Array[winder.types.Shape[winder.types.M, winder.types.D], winder.types.float32, winder.types.cuda], queries: winder.types.Array[winder.types.Shape[winder.types.M, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
           (std::string(R"doc(
              Computes the gradient of the loss with respect to the per-point
              payloads using the two-stage adjoint, directly reusing this
              `PayloadField`'s geometry BVH without building a query BVH.

              Supported for point clouds with payload dimension `D <= 8`. For
              larger `D`, meshes, or small point clouds, use
              `PayloadFieldAdjoint`.

              Parameters
              ----------
              `grad_output` : Array
                  (M, D) float32 CUDA array of upstream adjoints dL/dW.
              `queries` : Array
                  (M, 3) float32 CUDA array of query positions.
              `out_gradients` : Array
                  (N, D) float32 CUDA array pre-allocated by the caller.
              `beta` : float
                  Barnes-Hut opening criterion. Use any negative number for
                  the calibrated two-stage default.
          )doc") +
            EPSILON_DOC + R"doc(
              `stream` : int, optional
                  Raw 64-bit CUDA stream handle. Default is 0.
          )doc")
               .c_str())

      // --- Debug ---
      .def("dump", &PayloadField::dump, nb::sig("def dump(self) -> str"),
           R"doc(
              Returns a Graphviz .dot representation of the internal BVH8
              tree, including AABBs and Taylor coefficient tables.

              Coefficient tables are rendered for component `d=0`. For `D>1`
              each node additionally shows the L2 norm of the zero-order
              payload coefficients summed across all D components, so payload
              presence / overflow / NaN issues can be spotted at a glance.
          )doc")

      // --- Introspection ---
      .def_prop_ro(
          "dimension", &PayloadField::dimension,
          "The payload dimensionality D this engine was constructed with.");

  // ===========================================================================
  // PayloadFieldAdjoint
  // ===========================================================================
  nb::class_<PayloadFieldAdjoint>(m, "PayloadFieldAdjoint")
      .def(nb::init<const ConstVec3_t &, const ConstPayload_t &,
                    const uint64_t>(),
           "queries"_a, "grad_output"_a, "stream"_a = 0,
           nb::sig(
               "def __init__(self, queries: "
               "winder.types.Array[winder.types.Shape[winder.types.M, "
               "typing.Literal[3]], winder.types.float32, winder.types.cuda], "
               "grad_output: "
               "winder.types.Array[winder.types.Shape[winder.types.M, "
               "winder.types.D], winder.types.float32, winder.types.cuda], "
               "stream: int = 0) -> None"),
           R"doc(
                Initialize the fast geometry-gradient engine for the payload
                field.

                The engine keeps the two query-side tensors (`queries` and
                `grad_output`) alive for its lifetime. The underlying query
                BVH is built lazily on the first call to a `compute_*` method,
                and separately for each geometry type (point-normal vs
                triangle). Users who only call one geometry family therefore
                only pay for one query-BVH build.

                Parameters
                ----------
                `queries` : Array
                    (M, 3) float32 CUDA array of query positions. Must be the
                    same queries for which the loss `L` was evaluated before
                    calling `.backward()` / extracting `dL/dW`.
                `grad_output` : Array
                    (M, D) float32 CUDA array of the adjoint (dL/dW) at each
                    query. Row `j` is the D-vector adjoint for query `j` and
                    must be aligned index-for-index with `queries`.
                `stream` : int, optional
                    Raw 64-bit CUDA stream handle used for building the query
                    BVH. Default is 0 (default/null stream).
            )doc",
           nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>())

      // --- point_normal_gradients -------------------------------------------
      .def("point_normal_gradients",
           &PayloadFieldAdjoint::point_normal_gradients, "points"_a,
           "scaled_normals"_a, "payload"_a, "out_gradients"_a,
           "epsilon_gradient"_a, "beta"_a = -1.F, "epsilon"_a = nb::float_(0.0),
           "stream"_a = 0, "use_kahan"_a = false,
           "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def point_normal_gradients(self, points: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], scaled_normals: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[2], typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
           (std::string(R"doc(
                Computes the partial derivatives of the payload field loss
                with respect to the source point positions and scaled normals,
                using the BVH-accelerated Barnes-Hut traversal.

                For each primitive `i` the output row `i` contains:

                    out_gradients[i, 0] = dL/dn_i    (scaled-normal gradient)
                    out_gradients[i, 1] = dL/dp_i    (position gradient)

                The D-dimensional payload adjoint is collapsed onto each
                primitive via the per-(primitive, query) weighted adjoint

                    ĝ_ij = <g_j, v_i>

                inside the kernel, so the caller only needs to supply the
                `payload` once.

                Parameters
                ----------
                `points` : Array
                    (N, 3) float32 CUDA array of point positions.
                `scaled_normals` : Array
                    (N, 3) float32 CUDA array of area-scaled normals.
                    The scaled normal direction is the orientation; the scale
                    is the associated Voronoi area.
                `payload` : Array
                    (N, D) float32 CUDA array of per-primitive payloads.
                    Row `i` is the D-vector blended by primitive `i`'s winding
                    contribution.
                `out_gradients` : Array
                    (N, 2, 3) float32 CUDA array pre-allocated by the caller.
                    Row `i` receives dL/dn_i at index `[i, 0]` and dL/dp_i at
                    index `[i, 1]`.
                `epsilon_gradient` : Array
                    (1,) float32 CUDA array pre-allocated by the caller. Will
                    be filled with dL/depsilon (a single scalar because
                    `epsilon` is shared by the entire field).
                `beta` : float
                    Barnes-Hut opening criterion. Same semantics as in the
                    scalar `WindingFieldAdjoint`. Use any negative number to fall
                    back to the default (2.3 for point clouds).
            )doc") +
            EPSILON_DOC + R"doc(
                `stream` : int, optional
                    Raw 64-bit CUDA stream handle for the compute kernel.
                    Default is 0 (default/null stream).
            )doc" +
            USE_KAHAN_DOC)
               .c_str())

      // --- triangle_gradients ------------------------------------------
      .def("triangle_gradients", &PayloadFieldAdjoint::triangle_gradients,
           "triangles"_a, "payload"_a, "out_gradients"_a, "epsilon_gradient"_a,
           "beta"_a = -1.F, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
           "use_kahan"_a = false,
           "epsilon_area_scale"_a = 0.F,
        nb::sig("def triangle_gradients(self, triangles: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3], typing.Literal[3]], winder.types.float32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3], typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0) -> None"),
           (std::string(R"doc(
                Computes the partial derivatives of the payload field loss
                with respect to the vertices of an explicit triangle soup,
                using the BVH-accelerated Barnes-Hut traversal.

                Output shape is (N, 3, 3), with `out_gradients[i, j]` holding
                dL/dv_j for vertex `j` of triangle `i`.

                Parameters
                ----------
                `triangles` : Array
                    (N, 3, 3) float32 CUDA array holding N triangles.
                    Note: Order the vertices counter-clockwise when seen from
                    the front.
                `payload` : Array
                    (N, D) float32 CUDA array of per-triangle payloads.
                    Row `i` is the D-vector blended by triangle `i`'s winding
                    contribution.
                `out_gradients` : Array
                    (N, 3, 3) float32 CUDA array pre-allocated by the caller.
                    `out_gradients[i, j]` receives dL/dv_j for vertex `j` of
                    triangle `i`.
                `epsilon_gradient` : Array
                    (1,) float32 CUDA array pre-allocated by the caller.
                    Will be filled with dL/depsilon.
                `beta` : float
                    Barnes-Hut opening criterion. Same semantics as in the
                    scalar `WindingFieldAdjoint`. Use any negative number to fall
                    back to the default (2.3 for triangle soups).
            )doc") +
            EPSILON_DOC + R"doc(
                `stream` : int, optional
                    Raw 64-bit CUDA stream handle for the compute kernel.
                    Default is 0 (default/null stream).
            )doc" +
            USE_KAHAN_DOC)
               .c_str())

      // --- mesh_gradients ---------------------------------------------------
      .def("mesh_gradients", &PayloadFieldAdjoint::mesh_gradients, "vertices"_a,
           "triangle_indices"_a, "payload"_a, "out_gradients"_a,
           "epsilon_gradient"_a, "beta"_a = -1.F, "epsilon"_a = nb::float_(0.0),
           "stream"_a = 0, "use_kahan"_a = false,
           "epsilon_area_scale"_a = 0.F,
        nb::sig("def mesh_gradients(self, vertices: winder.types.Array[winder.types.Shape[winder.types.K, typing.Literal[3]], winder.types.float32, winder.types.cuda], triangle_indices: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.uint32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.K, typing.Literal[3]], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0) -> None"),
           (std::string(R"doc(
                Computes the partial derivatives of the payload field loss
                with respect to the shared mesh vertices, using the
                BVH-accelerated Barnes-Hut traversal.

                Payload is per-triangle, so the per-triangle contributions
                are scattered into the shared vertices. Output shape is
                (K, 3), with `out_gradients[i]` holding dL/dv_i for vertex `i`.

                Parameters
                ----------
                `vertices` : Array
                    (K, 3) float32 CUDA array holding the shared vertices.
                `triangle_indices` : Array
                    (N, 3) uint32 CUDA array, each row indexes 3 vertices of a
                    triangle. Note: Order the vertices counter-clockwise when
                    seen from the front.
                `payload` : Array
                    (N, D) float32 CUDA array of per-triangle payloads.
                `out_gradients` : Array
                    (K, 3) float32 CUDA array pre-allocated by the caller.
                    Will be filled with dL/dv_i for each shared vertex.
                `epsilon_gradient` : Array
                    (1,) float32 CUDA array pre-allocated by the caller.
                    Will be filled with dL/depsilon.
                `beta` : float
                    Barnes-Hut opening criterion. Same semantics as in the
                    scalar `WindingFieldAdjoint`. Use any negative number to fall
                    back to the default.
            )doc") +
            EPSILON_DOC + R"doc(
                `stream` : int, optional
                    Raw 64-bit CUDA stream handle for the compute kernel.
                    Default is 0 (default/null stream).
            )doc" +
            USE_KAHAN_DOC)
               .c_str())

      // --- epsilon-only gradients (dL/dε only, no per-primitive outputs) -----
      .def("point_normal_epsilon_gradient",
           &PayloadFieldAdjoint::point_normal_epsilon_gradient, "points"_a,
           "scaled_normals"_a, "payload"_a, "epsilon_gradient"_a,
           "beta"_a = -1.F, "epsilon"_a = nb::float_(0.0), "stream"_a = 0,
           "use_kahan"_a = false,
           "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def point_normal_epsilon_gradient(self, points: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], scaled_normals: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
           (std::string(R"doc(
                Computes ONLY `dL/d(epsilon)`, the gradient of the payload
                field loss with respect to the regularization scale `epsilon`,
                for an oriented point cloud, using the BVH-accelerated
                Barnes-Hut traversal.

                Skips per-primitive output accumulation + output scatter; the
                full per-primitive outputs of `point_normal_gradients` are NOT
                computed. Same `grad_output`, per-primitive `payload`, `beta`,
                `epsilon`, `stream`, `use_kahan`, and epsilon-gradient
                semantics as `point_normal_gradients`; numerically identical to
                its `epsilon_gradient`, output shape `(1,)`.

                Since `epsilon` is a single scalar shared by the entire field,
                contributions from all `N` primitives and `M` queries are
                accumulated into this one entry; per-primitive `dL/dn_i`,
                `dL/dp_i`, and payload gradients are not produced.

                Parameters
                ----------
                `points` : Array
                    (N, 3) float32 CUDA array of point positions.
                `scaled_normals` : Array
                    (N, 3) float32 CUDA array of area-scaled normals.
                    The scaled normal direction is the orientation; the scale
                    is the associated Voronoi area.
                `payload` : Array
                    (N, D) float32 CUDA array of per-primitive payloads.
                    Row `i` is the D-vector blended by primitive `i`'s winding
                    contribution. Required because `epsilon` only scales the
                    per-primitive contributions; the field is linear in the
                    payload, not in `epsilon`.
                `epsilon_gradient` : Array
                    (1,) float32 CUDA array pre-allocated by the caller. Will
                    be filled with dL/depsilon.
                `beta` : float
                    Barnes-Hut opening criterion. Same semantics as in the
                    scalar `WindingFieldAdjoint`. Use any negative number to
                    fall back to the default (2.3 for point clouds).
            )doc") +
            EPSILON_DOC + R"doc(
                `stream` : int, optional
                    Raw 64-bit CUDA stream handle for the compute kernel.
                    Default is 0 (default/null stream).
            )doc" +
            USE_KAHAN_DOC)
               .c_str())
      .def("triangle_epsilon_gradient",
           &PayloadFieldAdjoint::triangle_epsilon_gradient, "triangles"_a,
           "payload"_a, "epsilon_gradient"_a, "beta"_a = -1.F,
           "epsilon"_a = nb::float_(0.0), "stream"_a = 0, "use_kahan"_a = false,
           "epsilon_area_scale"_a = 0.F,
        nb::sig("def triangle_epsilon_gradient(self, triangles: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3], typing.Literal[3]], winder.types.float32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0) -> None"),
           (std::string(R"doc(
                Computes ONLY `dL/d(epsilon)`, the gradient of the payload
                field loss with respect to the regularization scale `epsilon`,
                for an explicit triangle soup, using the BVH-accelerated
                Barnes-Hut traversal.

                Skips per-primitive output accumulation + output scatter; the
                full per-primitive outputs of `triangle_gradients` are NOT
                computed. Same `grad_output`, per-primitive `payload`, `beta`,
                `epsilon`, `stream`, `use_kahan`, and epsilon-gradient
                semantics as `triangle_gradients`; numerically identical to
                its `epsilon_gradient`, output shape `(1,)`.

                Since `epsilon` is a single scalar shared by the entire field,
                contributions from all `N` triangles and `M` queries are
                accumulated into this one entry; per-primitive `dL/dv`, and
                payload gradients are not produced.

                Parameters
                ----------
                `triangles` : Array
                    (N, 3, 3) float32 CUDA array holding N triangles.
                    Order the vertices counter-clockwise when seen from the
                    front.
                `payload` : Array
                    (N, D) float32 CUDA array of per-triangle payloads.
                    Row `i` is the D-vector blended by triangle `i`'s winding
                    contribution.
                `epsilon_gradient` : Array
                    (1,) float32 CUDA array pre-allocated by the caller. Will
                    be filled with dL/depsilon.
                `beta` : float
                    Barnes-Hut opening criterion. Same semantics as in the
                    scalar `WindingFieldAdjoint`. Use any negative number to
                    fall back to the default (2.3 for triangle soups).
            )doc") +
            EPSILON_DOC + R"doc(
                `stream` : int, optional
                    Raw 64-bit CUDA stream handle for the compute kernel.
                    Default is 0 (default/null stream).
            )doc" +
            USE_KAHAN_DOC)
               .c_str())
      .def("mesh_epsilon_gradient", &PayloadFieldAdjoint::mesh_epsilon_gradient,
           "vertices"_a, "triangle_indices"_a, "payload"_a,
           "epsilon_gradient"_a, "beta"_a = -1.F, "epsilon"_a = nb::float_(0.0),
           "stream"_a = 0, "use_kahan"_a = false,
           "epsilon_area_scale"_a = 0.F,
        nb::sig("def mesh_epsilon_gradient(self, vertices: winder.types.Array[winder.types.Shape[winder.types.K, typing.Literal[3]], winder.types.float32, winder.types.cuda], triangle_indices: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.uint32, winder.types.cuda], payload: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], epsilon_gradient: winder.types.Array[winder.types.Shape[typing.Literal[1]], winder.types.float32, winder.types.cuda] | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0) -> None"),
           (std::string(R"doc(
                Computes ONLY `dL/d(epsilon)`, the gradient of the payload
                field loss with respect to the regularization scale `epsilon`,
                for a shared-vertex triangle mesh, using the BVH-accelerated
                Barnes-Hut traversal.

                Skips per-primitive output accumulation + output scatter; the
                full per-primitive outputs of `mesh_gradients` are NOT computed
                (in particular, per-triangle contributions are not scattered
                into shared vertices). Same `grad_output`, per-triangle
                `payload`, `beta`, `epsilon`, `stream`, `use_kahan`, and
                epsilon-gradient semantics as `mesh_gradients`; numerically
                identical to its `epsilon_gradient`, output shape `(1,)`.

                Since `epsilon` is a single scalar shared by the entire field,
                contributions from all `N` triangles and `M` queries are
                accumulated into this one entry; per-primitive `dL/dv`, and
                payload gradients are not produced.

                Parameters
                ----------
                `vertices` : Array
                    (K, 3) float32 CUDA array holding the shared vertices.
                `triangle_indices` : Array
                    (N, 3) uint32 CUDA array, each row indexes 3 vertices of a
                    triangle. Order vertices counter-clockwise when seen from
                    the front.
                `payload` : Array
                    (N, D) float32 CUDA array of per-triangle payloads.
                `epsilon_gradient` : Array
                    (1,) float32 CUDA array pre-allocated by the caller. Will
                    be filled with dL/depsilon.
                `beta` : float
                    Barnes-Hut opening criterion. Same semantics as in the
                    scalar `WindingFieldAdjoint`. Use any negative number to
                    fall back to the default.
            )doc") +
            EPSILON_DOC + R"doc(
                `stream` : int, optional
                    Raw 64-bit CUDA stream handle for the compute kernel.
                    Default is 0 (default/null stream).
            )doc" +
            USE_KAHAN_DOC)
               .c_str())

      // --- payload_gradients_point_normal --------------------------
      .def("payload_gradients_point_normal",
           &PayloadFieldAdjoint::payload_gradients_point_normal, "points"_a,
           "scaled_normals"_a, "out_gradients"_a, "beta"_a = -1.F,
           "epsilon"_a = nb::float_(0.0), "stream"_a = 0, "use_kahan"_a = false,
           "method"_a = "auto", nb::arg("field").none() = nb::none(),
           "epsilon_area_scale"_a = 0.F, "dipole_kernel"_a = "gaussian",
        nb::sig("def payload_gradients_point_normal(self, points: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], scaled_normals: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, method: str = 'auto', field: WindingField | PayloadField | None = None, epsilon_area_scale: float = 0.0, dipole_kernel: str = 'gaussian') -> None"),
           (std::string(R"doc(
                Computes the gradient of the loss with respect to the
                per-primitive payloads of a point cloud, using the
                BVH-accelerated Barnes-Hut traversal:

                    out_gradients[i, :] = dL/dv_i = sum_j w_i(q_j) * g_j

                where `g_j` is the `grad_output` row passed to the constructor.
                The payload values themselves are not needed, because the
                field is linear in them.

                Parameters
                ----------
                `points` : Array
                    (N, 3) float32 CUDA array of point positions.
                `scaled_normals` : Array
                    (N, 3) float32 CUDA array of area-scaled normals.
                `out_gradients` : Array
                    (N, D) float32 CUDA array pre-allocated by the caller
                    (overwritten). `D` must match the `grad_output` given to
                    the constructor.
                `beta` : float
                    Barnes-Hut opening criterion. Use any negative number to
                    fall back to the calibrated per-method default.
                `method` : {"auto", "reversed", "twostage"}, optional
                    Adjoint traversal algorithm. `"auto"` (default) selects
                    `"twostage"` automatically for large point clouds when
                    `D <= 8` and `"reversed"` otherwise.
                `field` : WindingField | PayloadField, optional
                    Optional point-cloud `WindingField` or `PayloadField`
                    built from the same `(points, scaled_normals)` to reuse
                    its geometry BVH when two-stage is selected.
            )doc") +
            EPSILON_DOC + R"doc(
                `stream` : int, optional
                    Raw 64-bit CUDA stream handle. Default is 0.
            )doc" +
            USE_KAHAN_DOC)
               .c_str())

      // --- payload_gradients_triangle -------------------------
      .def("payload_gradients_triangle",
           &PayloadFieldAdjoint::payload_gradients_triangle, "triangles"_a,
           "out_gradients"_a, "beta"_a = -1.F, "epsilon"_a = nb::float_(0.0),
           "stream"_a = 0, "use_kahan"_a = false,
           "epsilon_area_scale"_a = 0.F,
        nb::sig("def payload_gradients_triangle(self, triangles: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3], typing.Literal[3]], winder.types.float32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0) -> None"),
           (std::string(R"doc(
                Computes the gradient of the loss with respect to the
                per-triangle payloads of an explicit triangle soup, using the
                BVH-accelerated Barnes-Hut traversal:

                    out_gradients[i, :] = dL/dv_i = sum_j w_i(q_j) * g_j

                Parameters
                ----------
                `triangles` : Array
                    (N, 3, 3) float32 CUDA array holding N triangles.
                    Note: Order the vertices counter-clockwise when seen from
                    the front.
                `out_gradients` : Array
                    (N, D) float32 CUDA array pre-allocated by the caller
                    (overwritten). `D` must match the `grad_output` given to
                    the constructor.
                `beta` : float
                    Barnes-Hut opening criterion. Use any negative number to
                    fall back to the default.
            )doc") +
            EPSILON_DOC + R"doc(
                `stream` : int, optional
                    Raw 64-bit CUDA stream handle. Default is 0.
            )doc" +
            USE_KAHAN_DOC)
               .c_str())

      // --- payload_gradients_mesh ----------------------------------
      .def("payload_gradients_mesh",
           &PayloadFieldAdjoint::payload_gradients_mesh, "vertices"_a,
           "triangle_indices"_a, "out_gradients"_a, "beta"_a = -1.F,
           "epsilon"_a = nb::float_(0.0), "stream"_a = 0, "use_kahan"_a = false,
           "epsilon_area_scale"_a = 0.F,
        nb::sig("def payload_gradients_mesh(self, vertices: winder.types.Array[winder.types.Shape[winder.types.K, typing.Literal[3]], winder.types.float32, winder.types.cuda], triangle_indices: winder.types.Array[winder.types.Shape[winder.types.N, typing.Literal[3]], winder.types.uint32, winder.types.cuda], out_gradients: winder.types.Array[winder.types.Shape[winder.types.N, winder.types.D], winder.types.float32, winder.types.cuda], beta: float = -1, epsilon: float | winder.types.Array[winder.types.Shape[winder.types.N], winder.types.float32, winder.types.cuda] = 0.0, stream: int = 0, use_kahan: bool = False, epsilon_area_scale: float = 0.0) -> None"),
           (std::string(R"doc(
                Computes the gradient of the loss with respect to the
                per-triangle payloads of a shared-vertex mesh, using the
                BVH-accelerated Barnes-Hut traversal.

                The payload lives on the triangles, so the output has one row
                per triangle (not per vertex):

                    out_gradients[i, :] = dL/dv_i = sum_j w_i(q_j) * g_j

                Parameters
                ----------
                `vertices` : Array
                    (K, 3) float32 CUDA array holding the shared vertices.
                `triangle_indices` : Array
                    (N, 3) uint32 CUDA array, each row indexes 3 vertices of a
                    triangle. Note: Order the vertices counter-clockwise when
                    seen from the front.
                `out_gradients` : Array
                    (N, D) float32 CUDA array pre-allocated by the caller
                    (overwritten). `D` must match the `grad_output` given to
                    the constructor.
                `beta` : float
                    Barnes-Hut opening criterion. Use any negative number to
                    fall back to the default.
            )doc") +
            EPSILON_DOC + R"doc(
                `stream` : int, optional
                    Raw 64-bit CUDA stream handle. Default is 0.
            )doc" +
            USE_KAHAN_DOC)
               .c_str())

      // --- dump -----------------------------------------------------------
      .def("dump", &PayloadFieldAdjoint::dump, nb::sig("def dump(self) -> str"),
           R"doc(
                Returns a Graphviz .dot representation of the query BVH
                used by the fast geometry-gradient traversal.

                Only the backends that have already been constructed (via a
                previous `compute_*` call) are dumped. If both geometries
                have been used, both trees are included in the output.
            )doc")

      // --- introspection --------------------------------------------------
      .def_prop_ro("dimension", &PayloadFieldAdjoint::dimension,
                   "The payload dimensionality D this engine was constructed "
                   "with.");

  m.def("_should_use_twostage_winding", &should_use_twostage_winding,
        "geometry_count"_a, "query_count"_a, "has_geometry_tree"_a = false,
        "Internal heuristic matching C++ method='auto' for point-normal "
        "winding gradients.");
  m.def("_should_use_twostage_payload", &should_use_twostage_payload,
        "geometry_count"_a, "query_count"_a, "payload_dim"_a,
        "has_geometry_tree"_a = false,
        "Internal heuristic matching C++ method='auto' for point-normal "
        "payload gradients.");
  m.def(
      "_empty_cuda", &empty_cuda_f32, "shape"_a, "device_id"_a = 0,
      "zero"_a = false,
      "Allocate a writable contiguous float32 CUDA DLPack buffer owned by "
      "winder (used by JAX/TensorFlow wrappers without third-party bridges).");
  m.def("_cuda_synchronize", &cuda_synchronize, "device_id"_a = -1,
        "Synchronize the CUDA device (used by framework DLPack wrappers).");
}
