#!/bin/bash
set -e -x

# Build `winder` wheels. 
# 
# Default `PER_ARCH=1`: ship a lean base `winder` wheel + one precompiled
# `winder-smXX` wheel per SM in `WINDER_ARCHES`. 
# `PER_ARCH=0`: legacy behavior; build only base `winder`, CMAKE arch comes from
# `WINDER_SM` / `CMAKE_CUDA_ARCHITECTURES` / auto-detect. 
# 
# SM list (CMake `CMAKE_CUDA_ARCHITECTURES`, no `-real`, comma/space `;` split
# by build backend; this script uses spaces): 
#   75   Turing RTX 20 / T4                 sm_75
#   80   Ampere A100                        sm_80
#   86   Ampere RTX 30                      sm_86
#   89   Ada Lovelace RTX 40 / L4           sm_89
#   90   Hopper H100                        sm_90
#   120  Blackwell Base B200 / consumer     sm_120
#   121  Blackwell Extended / Spark GB10    sm_121
# Optional CMake variants (not separate `winder-smXX` here): `X-real`, 
# `X-virtual`, `Xa`, `Xf`. 
# 
#   WINDER_ARCHES="75 89 120" PER_ARCH=1 ./build_wheels.sh
#   WINDER_SM=89 ./build_wheels.sh                         # one base build SM
#   WINDER_SM="89;120" ./build_wheels.sh                   # base fatbin two SMs

PER_ARCH="${PER_ARCH:-1}"
WINDER_ARCHES="${WINDER_ARCHES:-75 80 86 89 90 100 103 120 121}"
BASE_PACKAGE="${BASE_PACKAGE:-winder}"

# Clear out old builds
rm -rf /io/dist /io/wheelhouse /io/build
mkdir -p /io/dist /io/wheelhouse

# `pip wheel` helper. `$1=source` `$2=output` `$3=cmake_arch` `$4=extra pip args...`
build_wheel_from_source() {
    local src="$1"; shift
    local out="$1"; shift
    local cmake_arch="$1"; shift
    local pybin="$1"; shift

    local -a args=(wheel "$src" --no-deps -w "$out" -C "cmake.define.CMAKE_CUDA_ARCHITECTURES=$cmake_arch")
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
    echo "Successfully built and repaired wheels in 'wheelhouse/'!"
}

# Find one usable Python env; per-arch packages don't need to be rebuilt for
# every Python version here if your release pipeline handles ABI separately. 
find_python() {
    for PYDIR in /opt/python/cp31*; do
        if [ -d "$PYDIR" ]; then echo "$PYDIR/bin"; return 0; fi
    done
    echo "$(dirname "$(command -v python)")"; return 0
}

# Make temp source tree; rename `[project].name`. 
make_variant_source() {
    local pkg="$1"
    local dst="$2"
    rm -rf "$dst"; mkdir -p "$dst"
    cp -a /io/. "$dst/"
    python - "$dst/pyproject.toml" "$pkg" <<'PYEOF'
import re, sys
path, pkg = sys.argv[1], sys.argv[2]
s = open(path).read()
s2 = re.sub(r'(?m)^name\s*=\s*"winder"\s*$', f'name = "{pkg}"', s, count=1)
if s == s2:
    s2 = re.sub(r"(?m)^name\s*=\s*'winder'\s*$", f"name = '{pkg}'", s, count=1)
if s == s2:
    raise SystemExit(f"Could not rename project name in {path}")
open(path, "w").write(s2)
PYEOF
}

if [ "${PER_ARCH}" = "0" ]; then
    # Legacy: build base `winder`; SM from WINDER_SM / CMAKE / auto-detect.
    for PYDIR in /opt/python/cp31*; do
        if [ -d "$PYDIR" ]; then
            PYBIN="${PYDIR}/bin"
            "${PYBIN}/pip" install --upgrade pip build setuptools wheel
            if [ -n "${WINDER_SM:-}" ]; then
                build_wheel_from_source /io /io/dist "${WINDER_SM}" "${PYBIN}"
            elif [ -n "${CMAKE_CUDA_ARCHITECTURES:-}" ]; then
                build_wheel_from_source /io /io/dist "${CMAKE_CUDA_ARCHITECTURES}" "${PYBIN}"
            else
                # Let `winder_build_backend` auto-detect local SM. 
                "${PYBIN}/pip" wheel /io --no-deps -w /io/dist
            fi
        fi
    done
    repair_wheels
    exit 0
fi

# ----------------------------- per-arch variants -----------------------------
# Base `winder` metapackage (no CUDA payload here unless you make it one); 
# users choose `winder-sm75`, `winder-sm89`, `winder-sm120`, ... for precompiled. 
# For base source `pip install winder`, backend auto-detects. 
PYBIN="$(find_python)"
"${PYBIN}/pip" install --upgrade pip build setuptools wheel

# Build per-arch `winder-smXX`. 
for arch in ${WINDER_ARCHES}; do
    arch_clean="${arch%-real}"; arch_clean="${arch_clean%-virtual}"
    pkg="winder-sm${arch_clean}"
    src="/tmp/winder-sm${arch_clean}-src"
    echo "========================================================"
    echo "Building ${pkg} for CMAKE_CUDA_ARCHITECTURES=${arch}"
    echo "========================================================"
    make_variant_source "${pkg}" "${src}"
    build_wheel_from_source "${src}" /io/dist "${arch}" "${PYBIN}"
done

repair_wheels
