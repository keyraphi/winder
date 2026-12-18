#!/usr/bin/env bash
set -euo pipefail

# Build clean sdist + universal manylinux_2_28 wheel for `winder-surgery`.
#
# Because `libcgal_surgery.so` is pure C++ (ctypes ABI, zero Python C-API symbols),
# a single repaired wheel works across Python 3.12, 3.13, 3.14+ (including free-threaded).
#
# Usage inside Docker:
#   docker run --rm -v "$(pwd)":/io winder_surgery_builder /io/build_wheels.sh
#
# Output in /io/wheelhouse/:
#   - winder_surgery-<ver>.tar.gz
#   - winder_surgery-<ver>-py3-none-manylinux_2_28_x86_64.whl

IO_DIR="${IO_DIR:-/io}"
if [ ! -d "${IO_DIR}" ]; then
    IO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

rm -rf "${IO_DIR}/dist" "${IO_DIR}/wheelhouse"
mkdir -p "${IO_DIR}/dist" "${IO_DIR}/wheelhouse"

if [ -d "/opt/python/cp312-cp312/bin" ]; then
    PYBIN="/opt/python/cp312-cp312/bin"
else
    PYBIN="$(dirname "$(command -v python3)")"
fi

export CMAKE_GENERATOR="${CMAKE_GENERATOR:-Ninja}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-4}"

"${PYBIN}/pip" install --upgrade pip build wheel

# 1. Build clean sdist
"${PYBIN}/python" -m build --sdist --outdir "${IO_DIR}/wheelhouse" "${IO_DIR}"
SDIST="$(ls -1 "${IO_DIR}"/wheelhouse/winder_surgery-*.tar.gz | head -n 1)"
echo "Built sdist: ${SDIST}"

# 2. Build wheel from clean sdist and tag as pure-Python-ABI (`py3-none`)
"${PYBIN}/pip" wheel "${SDIST}" --no-deps -w "${IO_DIR}/dist"
RAW_WHL="$(ls -1 "${IO_DIR}"/dist/winder_surgery-*.whl | head -n 1)"

# Retag cp312-cp312 -> py3-none since libcgal_surgery.so has zero Python C-API symbols
"${PYBIN}/python" - "${RAW_WHL}" << 'PYEOF'
import sys
from pathlib import Path
from wheel.wheelfile import WheelFile
import zipfile, shutil, tempfile

whl = Path(sys.argv[1])
parts = whl.name.split("-")
# winder_surgery-ver-cp312-cp312-linux_x86_64.whl -> winder_surgery-ver-py3-none-linux_x86_64.whl
if len(parts) == 5:
    new_name = f"{parts[0]}-{parts[1]}-py3-none-{parts[4]}"
    dst = whl.with_name(new_name)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        with zipfile.ZipFile(whl, "r") as zf:
            zf.extractall(td_p)
        for wf_path in td_p.glob("*.dist-info/WHEEL"):
            txt = wf_path.read_text(encoding="utf-8")
            lines = []
            for ln in txt.splitlines():
                if ln.startswith("Tag:"):
                    lines.append(f"Tag: py3-none-{parts[4].replace('.whl', '')}")
                else:
                    lines.append(ln)
            wf_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with WheelFile(dst, "w") as out_wf:
            out_wf.write_files(td_p)
    whl.unlink()
    print(f"Retagged universal ctypes wheel -> {dst.name}")
PYEOF

# 3. Repair with auditwheel (bundles libgmp, libmpfr, libtbb into wheel)
if command -v auditwheel >/dev/null 2>&1; then
    for whl in "${IO_DIR}"/dist/*.whl; do
        [ -e "${whl}" ] || continue
        auditwheel repair "${whl}" --plat manylinux_2_28_x86_64 -w "${IO_DIR}/wheelhouse/"
    done
    for whl in "${IO_DIR}"/wheelhouse/*.whl; do
        [ -e "${whl}" ] || continue
        auditwheel show "${whl}"
    done
else
    cp "${IO_DIR}"/dist/*.whl "${IO_DIR}/wheelhouse/"
fi

echo "=== Built artifacts in ${IO_DIR}/wheelhouse/ ==="
ls -lh "${IO_DIR}/wheelhouse/"
