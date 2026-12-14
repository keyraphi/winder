#!/bin/bash
set -euo pipefail

# Build universal `winder` manylinux_2_28 wheel(s) + clean source distribution (sdist).
#
# Recommended usage (via Docker image built from Dockerfile.dev):
#   docker run --rm -v "$(pwd)":/io cuda13_builder /io/build_wheels.sh
#
# Output in /io/wheelhouse/:
#   - winder-<ver>.tar.gz                                    (clean sdist fallback)
#   - winder-<ver>-cp312-abi3-manylinux_2_28_x86_64.whl      (universal: Python 3.12, 3.13, 3.14+)
#   - winder-<ver>-cp313-cp313t-manylinux_2_28_x86_64.whl    (optional free-threaded, FREE_THREADED=1)
#   - winder-<ver>-cp314-cp314t-manylinux_2_28_x86_64.whl    (optional free-threaded, FREE_THREADED=1)
#
# Every wheel embeds a ZSTD-compressed multi-architecture CUDA fatbin (~22 MB)
# statically linked against cudart (`CUDA::cudart_static`):
#   75-real   Turing (RTX 20-series, T4)
#   80-real   Ampere (A100)
#   86-real   Ampere (RTX 30-series)
#   89-real   Ada Lovelace (RTX 40-series, L4)
#   90-real   Hopper (H100, H200)
#   100-real  Blackwell (B200, GB200)
#   103-real  Blackwell Ultra (B300, GB300)
#   120-real  Blackwell (RTX 50-series, RTX PRO Blackwell)
#   121-real  Blackwell (DGX Spark / GB10)
#   121-virtual  PTX forward-compatibility fallback for future GPUs
#
# Environment overrides:
#   WINDER_CUDA_ARCHES   Semicolon-separated CMake CUDA arch list (default: all 9 + 121-virtual)
#   FREE_THREADED        1 (default) to also build cp313t/cp314t wheels if present; 0 for abi3 only
#   WINDER_NVCC_THREADS  nvcc --threads value (default: 4)
#   CMAKE_BUILD_PARALLEL_LEVEL  Ninja parallel jobs (default: 4)

WINDER_CUDA_ARCHES="${WINDER_CUDA_ARCHES:-75-real;80-real;86-real;89-real;90-real;100-real;103-real;120-real;121-real;121-virtual}"
FREE_THREADED="${FREE_THREADED:-1}"
WINDER_NVCC_THREADS="${WINDER_NVCC_THREADS:-4}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
export CMAKE_GENERATOR="${CMAKE_GENERATOR:-Ninja}"

rm -rf /io/dist /io/wheelhouse
mkdir -p /io/dist /io/wheelhouse

# Locate the CPython 3.12 interpreter for the universal cp312-abi3 wheel.
if [ -d "/opt/python/cp312-cp312/bin" ]; then
    ABI3_PYBIN="/opt/python/cp312-cp312/bin"
else
    ABI3_PYBIN="$(dirname "$(command -v python3)")"
fi

# Collect interpreters to build: one cp312-abi3 + optional free-threaded cp31*t*.
PYBINS=("${ABI3_PYBIN}")
if [ "${FREE_THREADED}" = "1" ]; then
    for pydir in /opt/python/cp31[3-9]*t; do
        if [ -d "${pydir}/bin" ]; then
            PYBINS+=("${pydir}/bin")
        fi
    done
fi

echo "========================================================"
echo "Target CUDA architectures: ${WINDER_CUDA_ARCHES}"
echo "Build Python interpreters: ${PYBINS[*]}"
echo "========================================================"

# 1. Build a clean source distribution (sdist) directly into /io/wheelhouse/.
#    Building wheels from the sdist guarantees no untracked/dev files leak in
#    and verifies that the published sdist itself builds cleanly.
"${ABI3_PYBIN}/pip" install --upgrade pip build
"${ABI3_PYBIN}/python" -m build --sdist --outdir /io/wheelhouse /io

SDIST="$(ls -1 /io/wheelhouse/winder-*.tar.gz | head -n 1)"
echo "Built sdist: ${SDIST}"

# 2. Build wheel(s) from the clean sdist.
for PYBIN in "${PYBINS[@]}"; do
    echo "========================================================"
    echo "Building wheel with ${PYBIN}/python"
    echo "========================================================"
    "${PYBIN}/pip" install --upgrade pip
    "${PYBIN}/pip" wheel "${SDIST}" \
        --no-deps \
        -w /io/dist \
        -C "cmake.define.CMAKE_CUDA_ARCHITECTURES=${WINDER_CUDA_ARCHES}" \
        -C "cmake.define.WINDER_NVCC_THREADS=${WINDER_NVCC_THREADS}"
done

# 3. Repair wheels for manylinux_2_28_x86_64 compliance.
echo "========================================================"
echo "Repairing wheels with auditwheel..."
echo "========================================================"
for whl in /io/dist/*.whl; do
    [ -e "${whl}" ] || continue
    auditwheel repair "${whl}" \
        --plat manylinux_2_28_x86_64 \
        -w /io/wheelhouse/
done

echo "========================================================"
echo "Built artifacts in /io/wheelhouse/:"
echo "========================================================"
ls -lh /io/wheelhouse/
for whl in /io/wheelhouse/*.whl; do
    [ -e "${whl}" ] || continue
    auditwheel show "${whl}"
done
