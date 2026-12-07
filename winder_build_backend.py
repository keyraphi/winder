"""Custom PEP 517 backend wrapping `scikit-build-core`. 

`pip install winder` (no per-arch package) **source builds** for the GPU(s) on
this machine. Auto-detects SM; no knowledge required. 

Explicit SM selection:
    WINDER_SM=89               pip install winder --no-binary winder
    WINDER_SM=sm89             ...
    WINDER_SM=sm_89            ...
    WINDER_SM=sm89,sm120       multiple (comma / space / `;` separated)
    WINDER_SM=89;120           multiple CMake-style
    WINDER_SM=8.9              compute-capability decimal -> `89`
    WINDER_SM=89-real          CMake architecture suffix passthrough
    WINDER_SM=89-virtual       CMake PTX variant passthrough
OR 
    CMAKE_CUDA_ARCHITECTURES=89     # already-selected CMake value
OR 
    pip install winder -C cmake.define.CMAKE_CUDA_ARCHITECTURES=89  

Precompiled variants (built by `build_wheels.sh`):
    pip install winder-sm75      winder-sm80      winder-sm86      winder-sm89
    pip install winder-sm90      winder-sm120     winder-sm121     ... 

Detection order:
1. caller `-C cmake.define.CMAKE_CUDA_ARCHITECTURES`
2. `WINDER_SM` (or `WINDER_CUDA_ARCHITECTURES`)
3. `CMAKE_CUDA_ARCHITECTURES`
4. `nvidia-smi` compute_cap query (all visible GPUs)
5. default `89`. 
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess

import scikit_build_core.build as _scikit

CMAKE_ARCH_KEY = "cmake.define.CMAKE_CUDA_ARCHITECTURES"
DEFAULT_ARCH = os.environ.get("WINDER_DEFAULT_SM", "89")

# ---------------------------------------------------------------------------
def _split_tokens(value: str) -> list[str]:
    return [t for t in re.split(r"[,;\s]+", value.strip()) if t]


def _normalize_arch(tok: str) -> str | None:
    """Accept sm89 / sm_89 / SM89 / 89 / 8.9 / 89-real / 120a / 121-virtual..."""
    t = tok.strip().lower()
    if not t:
        return None
    # explicit CMake `X-real` / `X-virtual` / `Xa` / `Xf`
    suffix = ""
    for suf in ("-real", "-virtual"):
        if t.endswith(suf):
            suffix = suf; t = t[: -len(suf)]; break
    for prefix in ("sm_", "sm", "compute_", "cc", "capability"):
        if t.startswith(prefix):
            t = t[len(prefix):]; break
    if not t:
        return None
    # dot compute capability `8.9` -> `89`
    if re.fullmatch(r"\d+\.\d+", t):
        major, minor = t.split("."); t = f"{int(major)}{int(minor):02d}" if int(minor) >= 10 else f"{major}{minor}"
    # trailing arch letter `120a`, `90a`, `103a`, `121a`, `120f`
    trail = ""
    m = re.fullmatch(r"(\d+)([a-z])", t)
    if m:
        t, trail = m.group(1), m.group(2)
    if not re.fullmatch(r"\d+", t):
        return None
    return f"{t}{trail}{suffix}"


def _detect_gpu_archs() -> list[str]:
    """Query `nvidia-smi` for compute caps of visible GPUs. `sm89`-style -> `89`."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        raw = subprocess.check_output(
            [exe, "--query-gpu=compute_cap", "--format=csv,noheader"], text=True, timeout=10
        )
    except Exception:
        return []
    archs: list[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        n = _normalize_arch(line)   # `8.9` -> `89`
        if n and n not in archs:
            archs.append(n)
    return archs


def _config_selects_arch(config_settings: dict | None) -> bool:
    if not config_settings:
        return False
    for k in (CMAKE_ARCH_KEY, "cmake.define.CMAKE_CUDA_ARCHITECTURES", "-DCMAKE_CUDA_ARCHITECTURES"):
        if k in config_settings:
            return True
    cmake_args = os.environ.get("CMAKE_ARGS", "") + " " + os.environ.get("SKBUILD_CMAKE_ARGS", "")
    return "CMAKE_CUDA_ARCHITECTURES" in cmake_args


def _cmake_cuda_architectures(config_settings: dict | None = None) -> str:
    if config_settings:
        for k in (CMAKE_ARCH_KEY, "cmake.define.CMAKE_CUDA_ARCHITECTURES"):
            v = config_settings.get(k)
            if v:
                return _normalize_list(str(v))
    for env in ("WINDER_SM", "WINDER_CUDA_ARCHITECTURES", "CMAKE_CUDA_ARCHITECTURES"):
        v = os.environ.get(env, "").strip()
        if v:
            return _normalize_list(v)
    detected = _detect_gpu_archs()
    if detected:
        return ";".join(detected)
    return DEFAULT_ARCH


def _normalize_list(value: str) -> str:
    toks = _split_tokens(value); out: list[str] = []
    for tok in toks:
        n = _normalize_arch(tok)
        if n and n not in out:
            out.append(n)
    return ";".join(out) if out else DEFAULT_ARCH


def _merged_config(config_settings: dict | None, arch_key_val: str | None = None) -> dict:
    settings = dict(config_settings or {})
    if not _config_selects_arch(config_settings):
        val = arch_key_val if arch_key_val is not None else _cmake_cuda_architectures(config_settings)
        settings[CMAKE_ARCH_KEY] = val
    return settings


# ---------------------------------------------------------------------------
def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    return _scikit.build_wheel(wheel_directory, _merged_config(config_settings), metadata_directory)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    return _scikit.build_editable(wheel_directory, _merged_config(config_settings), metadata_directory)


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    return _scikit.prepare_metadata_for_build_wheel(metadata_directory, _merged_config(config_settings))


def prepare_metadata_for_build_editable(metadata_directory, config_settings=None):
    return _scikit.prepare_metadata_for_build_editable(metadata_directory, _merged_config(config_settings))


def get_requires_for_build_wheel(config_settings=None):
    return _scikit.get_requires_for_build_wheel(_merged_config(config_settings))


def get_requires_for_build_editable(config_settings=None):
    return _scikit.get_requires_for_build_editable(_merged_config(config_settings))


def build_sdist(sdist_directory, config_settings=None):
    return _scikit.build_sdist(sdist_directory, config_settings)
