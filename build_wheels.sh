#!/bin/bash
set -e -x

# Build `winder` sdist and `winder-smXX` wheels across all Python 3.12+ versions
# in /opt/python/.
#
# Default `PER_ARCH=1`: build the base `winder` sdist + one precompiled
# `winder-smXX` wheel per SM in `WINDER_ARCHES` for each Python 3.12+ version.
# `PER_ARCH=0`: legacy behavior; build only base `winder` wheel(s), CMAKE arch
# comes from `WINDER_SM` / `CMAKE_CUDA_ARCHITECTURES` / auto-detect.
#
# SM list (CMake `CMAKE_CUDA_ARCHITECTURES`, no `-real`, comma/space `;` split
# by build backend; this script uses spaces):
#   75   Turing RTX 20 / T4                 sm_75
#   80   Ampere A100                        sm_80
#   86   Ampere RTX 30                      sm_86
#   89   Ada Lovelace RTX 40 / L4           sm_89
#   90   Hopper H100                        sm_90
#   100  Blackwell B200 / GB200             sm_100
#   103  Blackwell Ultra B300 / GB300       sm_103
#   120  Blackwell Base RTX 50 / RTX PRO    sm_120
#   121  Blackwell Extended / Spark GB10    sm_121
# Optional CMake variants (not separate `winder-smXX` here): `X-real`,
# `X-virtual`, `Xa`, `Xf`.
#
# Usage examples:
#   WINDER_ARCHES="75 89 120" PER_ARCH=1 ./build_wheels.sh
#   WINDER_SM=89 PER_ARCH=0 ./build_wheels.sh              # one base build SM
#   WINDER_SM="89;120" PER_ARCH=0 ./build_wheels.sh        # base fatbin two SMs

PER_ARCH="${PER_ARCH:-1}"
WINDER_ARCHES="${WINDER_ARCHES:-75 80 86 89 90 100 103 120 121}"
BASE_PACKAGE="${BASE_PACKAGE:-winder}"

# Clear out old builds
rm -rf /io/dist /io/wheelhouse /io/build
mkdir -p /io/dist /io/wheelhouse

# Collect all Python 3.12+ bin directories (fallback to system python)
get_python_bins() {
    local found=0
    # Matches cp312, cp313, cp314, etc. (excludes cp310 and cp311)
    for pydir in /opt/python/cp31[2-9]*; do
        if [ -d "$pydir" ]; then
            echo "${pydir}/bin"
            found=1
        fi
    done
    if [ "$found" -eq 0 ]; then
        dirname "$(command -v python)"
    fi
}

# `pip wheel` helper. `$1=source` `$2=output` `$3=cmake_arch` `$4=pybin` `$5+=extra pip args...`
build_wheel_from_source() {
    local src="$1"; shift
    local out="$1"; shift
    local cmake_arch="$1"; shift
    local pybin="$1"; shift

    local -a args=(wheel "$src" --no-deps -w "$out")
    if [ -n "$cmake_arch" ]; then
        args+=(-C "cmake.define.CMAKE_CUDA_ARCHITECTURES=$cmake_arch")
    fi

    "$pybin/pip" "${args[@]}" "$@"
}

repair_wheels() {
    echo "Repairing wheels to make them manylinux compliant..."
    local whl
    for whl in /io/dist/*.whl; do
        [ -e "$whl" ] || continue
        auditwheel repair "$whl" \
            --plat manylinux_2_28_x86_64 \
            -w /io/wheelhouse/
    done
    echo "Successfully built and repaired artifacts in '/io/wheelhouse/'!"
}

# Make temp source tree; rename `[project].name`.
make_variant_source() {
    local pkg="$1"
    local dst="$2"
    local toml="$dst/pyproject.toml"
    local tmp="$toml.tmp"

    rm -rf "$dst"
    mkdir -p "$dst"
    cp -a /io/. "$dst/"

    awk -v pkg="$pkg" '
        BEGIN { replaced = 0 }
        !replaced && $0 ~ /^name[[:space:]]*=[[:space:]]*"winder"[[:space:]]*$/ {
            $0 = "name = \"" pkg "\""
            replaced = 1
        }
        !replaced && $0 ~ /^name[[:space:]]*=[[:space:]]*\x27winder\x27[[:space:]]*$/ {
            $0 = "name = \x27" pkg "\x27"
            replaced = 1
        }
        { print }
        END {
            if (!replaced) exit 1
        }
    ' "$toml" > "$tmp" || {
        rm -f "$tmp"
        echo "Could not rename project name in $toml" >&2
        return 1
    }

    mv "$tmp" "$toml"
}

mapfile -t PYBINS < <(get_python_bins)

# Upgrade packaging tools once per Python environment
for PYBIN in "${PYBINS[@]}"; do
    echo "Upgrading packaging tools in ${PYBIN}..."
    "${PYBIN}/pip" install --upgrade pip build setuptools wheel
done

if [ "${PER_ARCH}" = "0" ]; then
    # Legacy: build base `winder`; SM from WINDER_SM / CMAKE / auto-detect.
    TARGET_SM="${WINDER_SM:-${CMAKE_CUDA_ARCHITECTURES:-}}"

    for PYBIN in "${PYBINS[@]}"; do
        echo "========================================================"
        echo "Building ${BASE_PACKAGE} (SM=${TARGET_SM:-auto}) using: ${PYBIN}/python"
        echo "========================================================"
        rm -rf /io/build
        build_wheel_from_source /io /io/dist "${TARGET_SM}" "${PYBIN}"
    done

    repair_wheels
    exit 0
fi

# ----------------------------- per-arch variants -----------------------------
# 1. Build base `winder` sdist (so `pip install winder` builds from source on user GPUs)
echo "========================================================"
echo "Building ${BASE_PACKAGE} source distribution (sdist)..."
echo "========================================================"
"${PYBINS[0]}/python" -m build --sdist --outdir /io/wheelhouse /io

# 2. Build per-arch `winder-smXX` wheels across all detected Python 3.12+ versions.
for arch in ${WINDER_ARCHES}; do
    arch_clean="${arch%-real}"; arch_clean="${arch_clean%-virtual}"
    pkg="winder-sm${arch_clean}"
    src="/tmp/winder-sm${arch_clean}-src"

    make_variant_source "${pkg}" "${src}"

    for PYBIN in "${PYBINS[@]}"; do
        echo "========================================================"
        echo "Building ${pkg} (CMAKE_CUDA_ARCHITECTURES=${arch}) using: ${PYBIN}/python"
        echo "========================================================"
        # Clean any leftover build directory inside the temp source between Python versions
        rm -rf "${src}/build"
        build_wheel_from_source "${src}" /io/dist "${arch}" "${PYBIN}"
    done

    # Clean up temp source directory after all Python builds for this arch finish
    rm -rf "${src}"
done

repair_wheels
