"""Zero-copy `ctypes` bridge to the bundled C++17 / CGAL 6.x `libcgal_surgery.so`."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import numpy as np

_LIB_CACHE: Optional[ctypes.CDLL] = None


def _find_library() -> Path:
    """Locate bundled `libcgal_surgery.so` next to this package (or via env override)."""
    env_override = os.environ.get("WINDER_SURGERY_LIB")
    if env_override:
        p = Path(env_override)
        if p.exists():
            return p
    here = Path(__file__).resolve().parent
    candidates = [
        here / "libcgal_surgery.so",
        here.parent / "libcgal_surgery.so",
        here.parent.parent / "build" / "libcgal_surgery.so",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise RuntimeError(
        "Could not locate compiled native library `libcgal_surgery.so`. "
        "Reinstall `winder-surgery` (requires CGAL 6.x + CMake when building from source) "
        "or set `WINDER_SURGERY_LIB=/path/to/libcgal_surgery.so`."
    )


def get_native_lib() -> ctypes.CDLL:
    """Load and configure `libcgal_surgery.so` once."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    lib = ctypes.CDLL(str(_find_library()))

    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)

    lib.cgal_weld_exact.argtypes = [
        c_dbl_p,
        ctypes.c_int32,
        c_i32_p,
        ctypes.c_int32,
        c_dbl_p,
        c_i32_p,
        c_i32_p,
        c_i32_p,
    ]
    lib.cgal_weld_exact.restype = ctypes.c_int32

    lib.cgal_si_detect_only.argtypes = [
        c_dbl_p,
        ctypes.c_int32,
        c_i32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        c_u8_p,
        c_i64_p,
    ]
    lib.cgal_si_detect_only.restype = ctypes.c_int32

    lib.cgal_autorefine_local.argtypes = [
        c_dbl_p,
        ctypes.c_int32,
        c_i32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        c_i32_p,
        c_i32_p,
        c_i32_p,
    ]
    lib.cgal_autorefine_local.restype = ctypes.c_void_p

    lib.cgal_autorefine_copy.argtypes = [
        ctypes.c_void_p,
        c_dbl_p,
        c_i32_p,
        c_i32_p,
    ]
    lib.cgal_autorefine_copy.restype = None

    lib.cgal_autorefine_free.argtypes = [ctypes.c_void_p]
    lib.cgal_autorefine_free.restype = None

    lib.cgal_build_oriented_sheets.argtypes = [
        c_dbl_p,
        ctypes.c_int32,
        c_i32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        c_i32_p,
        c_i8_p,
        c_i32_p,
        c_i32_p,
        c_i32_p,
    ]
    lib.cgal_build_oriented_sheets.restype = ctypes.c_int32

    lib.cgal_prune_fins_pass2b.argtypes = [
        c_i32_p,
        ctypes.c_int32,
        c_i32_p,
        ctypes.c_int32,
        c_u8_p,
        c_u8_p,
        c_dbl_p,
        c_dbl_p,
        c_u8_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
    ]
    lib.cgal_prune_fins_pass2b.restype = ctypes.c_int32

    lib.cgal_triangulate_hole_polyline.argtypes = [
        c_dbl_p,
        ctypes.c_int32,
        c_i32_p,
        c_i32_p,
    ]
    lib.cgal_triangulate_hole_polyline.restype = ctypes.c_int32

    lib.cgal_find_nm_verts.argtypes = [
        c_i32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        c_u8_p,
        c_i32_p,
    ]
    lib.cgal_find_nm_verts.restype = ctypes.c_int32

    lib.cgal_audit_soup.argtypes = [
        c_dbl_p,
        ctypes.c_int32,
        c_i32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        c_i64_p,
        c_u8_p,
    ]
    lib.cgal_audit_soup.restype = ctypes.c_int32

    _LIB_CACHE = lib
    return lib


def native_weld_exact(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact bitwise coordinate deduplication (never alters coordinates)."""
    lib = get_native_lib()
    Vc = np.ascontiguousarray(V, dtype=np.float64).reshape(-1, 3)
    Fc = np.ascontiguousarray(F, dtype=np.int32).reshape(-1, 3)
    nv, nf = len(Vc), len(Fc)
    if nv == 0 or nf == 0:
        return Vc.copy(), Fc.copy()
    out_V = np.empty((nv, 3), dtype=np.float64)
    out_F = np.empty((nf, 3), dtype=np.int32)
    out_nv = ctypes.c_int32(0)
    rc = lib.cgal_weld_exact(
        Vc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        nv,
        Fc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nf,
        out_V.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_F.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        None,
        ctypes.byref(out_nv),
    )
    if rc != 0:
        raise RuntimeError("cgal_weld_exact failed")
    return out_V[: out_nv.value].copy(), out_F


def native_si_detect_only(
    V: np.ndarray, F: np.ndarray, *, weld_verts: bool = True
) -> tuple[np.ndarray, int]:
    """Parallel CGAL exact triangle-soup self-intersection detection."""
    lib = get_native_lib()
    Vc = np.ascontiguousarray(V, dtype=np.float64).reshape(-1, 3)
    Fc = np.ascontiguousarray(F, dtype=np.int32).reshape(-1, 3)
    nv, nf = len(Vc), len(Fc)
    if nv == 0 or nf == 0:
        return np.zeros(nf, dtype=bool), 0
    mask = np.zeros(nf, dtype=np.uint8)
    pairs = ctypes.c_int64(0)
    rc = lib.cgal_si_detect_only(
        Vc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        nv,
        Fc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nf,
        1 if weld_verts else 0,
        mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.byref(pairs),
    )
    if rc != 0:
        raise RuntimeError("cgal_si_detect_only failed")
    return mask.astype(bool), int(pairs.value)


def native_autorefine_local(
    V: np.ndarray, F: np.ndarray, *, snap_round: bool = False
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
    """Parallel CGAL exact autorefinement with parent-face tracking."""
    lib = get_native_lib()
    Vc = np.ascontiguousarray(V, dtype=np.float64).reshape(-1, 3)
    Fc = np.ascontiguousarray(F, dtype=np.int32).reshape(-1, 3)
    nv, nf = len(Vc), len(Fc)
    if nv == 0 or nf == 0:
        return True, Vc.copy(), Fc.copy(), np.arange(nf, dtype=np.int32)
    out_nv = ctypes.c_int32(0)
    out_nf = ctypes.c_int32(0)
    out_ok = ctypes.c_int32(0)
    handle = lib.cgal_autorefine_local(
        Vc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        nv,
        Fc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nf,
        1 if snap_round else 0,
        ctypes.byref(out_nv),
        ctypes.byref(out_nf),
        ctypes.byref(out_ok),
    )
    try:
        if not out_ok.value:
            return False, Vc.copy(), Fc.copy(), np.arange(nf, dtype=np.int32)
        V_ref = np.empty((out_nv.value, 3), dtype=np.float64)
        F_ref = np.empty((out_nf.value, 3), dtype=np.int32)
        parents = np.empty(out_nf.value, dtype=np.int32)
        lib.cgal_autorefine_copy(
            handle,
            V_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            F_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            parents.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return True, V_ref, F_ref, parents
    finally:
        if handle:
            lib.cgal_autorefine_free(handle)


def native_build_oriented_sheets(
    V: np.ndarray, F: np.ndarray, *, already_welded: bool = False
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flat-C++ manifold-sheet partitioning + BFS 2-coloring across degree-2 edges."""
    lib = get_native_lib()
    Vc = np.ascontiguousarray(V, dtype=np.float64).reshape(-1, 3)
    Fc = np.ascontiguousarray(F, dtype=np.int32).reshape(-1, 3)
    nv, nf = len(Vc), len(Fc)
    if nf == 0:
        z = np.zeros(0, dtype=np.int32)
        return 0, z, np.ones(0, dtype=np.int8), z, z
    sheet_id = np.empty(nf, dtype=np.int32)
    rel_orient = np.empty(nf, dtype=np.int8)
    sh_bnd = np.empty(nf, dtype=np.int32)
    sh_mis = np.empty(nf, dtype=np.int32)
    n_sh = ctypes.c_int32(0)
    rc = lib.cgal_build_oriented_sheets(
        Vc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        nv,
        Fc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nf,
        1 if already_welded else 0,
        sheet_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        rel_orient.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        sh_bnd.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        sh_mis.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(n_sh),
    )
    if rc != 0:
        raise RuntimeError("cgal_build_oriented_sheets failed")
    ns = int(n_sh.value)
    return ns, sheet_id, rel_orient, sh_bnd[:ns].copy(), sh_mis[:ns].copy()


def native_prune_fins_pass2b(
    Fw: np.ndarray,
    sh_id: np.ndarray,
    n_sheets: int,
    sh_all_ref: np.ndarray,
    sh_both_out: np.ndarray,
    s_tot_w: np.ndarray,
    sh_area: np.ndarray,
    sheet_drop: np.ndarray,
    *,
    max_iters: int = 3,
    allow_non_ref: bool = False,
    max_non_ref_area: float = 0.0,
) -> np.ndarray:
    """Flat-C++ iterative topology-safe Pass 2B dangling-fin pruning."""
    lib = get_native_lib()
    Fc = np.ascontiguousarray(Fw, dtype=np.int32).reshape(-1, 3)
    shc = np.ascontiguousarray(sh_id, dtype=np.int32)
    ref_u8 = np.ascontiguousarray(sh_all_ref, dtype=np.uint8)
    bo_u8 = np.ascontiguousarray(sh_both_out, dtype=np.uint8)
    w_f64 = np.ascontiguousarray(s_tot_w, dtype=np.float64)
    a_f64 = np.ascontiguousarray(sh_area, dtype=np.float64)
    drop_u8 = np.ascontiguousarray(sheet_drop, dtype=np.uint8).copy()
    lib.cgal_prune_fins_pass2b(
        Fc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        len(Fc),
        shc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(n_sheets),
        ref_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        bo_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        w_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        a_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        drop_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(max_iters),
        1 if allow_non_ref else 0,
        float(max_non_ref_area),
    )
    return drop_u8.astype(bool)


def native_triangulate_hole_polyline(poly: np.ndarray) -> Optional[np.ndarray]:
    """Triangulate an ordered 3D boundary loop via CGAL `PMP::triangulate_hole_polyline`."""
    lib = get_native_lib()
    pc = np.ascontiguousarray(poly, dtype=np.float64).reshape(-1, 3)
    n_pts = len(pc)
    if n_pts < 3:
        return None
    out_tris = np.empty((n_pts - 2, 3), dtype=np.int32)
    out_nt = ctypes.c_int32(0)
    rc = lib.cgal_triangulate_hole_polyline(
        pc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_pts,
        out_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(out_nt),
    )
    if rc != 0 or out_nt.value <= 0:
        return None
    return out_tris[: out_nt.value].copy()


def native_find_nm_verts(Fw: np.ndarray, nv: int) -> tuple[np.ndarray, int]:
    """Fast C++ detection of non-manifold welded vertices (`nm_mask[nv], n_nme_edges`)."""
    lib = get_native_lib()
    Fc = np.ascontiguousarray(Fw, dtype=np.int32).reshape(-1, 3)
    if nv <= 0 or len(Fc) == 0:
        return np.zeros(max(nv, 0), dtype=bool), 0
    out_nm = np.zeros(nv, dtype=np.uint8)
    out_nme = ctypes.c_int32(0)
    rc = lib.cgal_find_nm_verts(
        Fc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(nv),
        len(Fc),
        out_nm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.byref(out_nme),
    )
    if rc != 0:
        raise RuntimeError("cgal_find_nm_verts failed")
    return out_nm.astype(bool), int(out_nme.value)


def native_audit_soup(
    V: np.ndarray,
    F: np.ndarray,
    *,
    weld_verts: bool = True,
    return_si_mask: bool = False,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Complete in-memory exact CGAL 6.x triangle-soup audit."""
    lib = get_native_lib()
    Vc = np.ascontiguousarray(V, dtype=np.float64).reshape(-1, 3)
    Fc = np.ascontiguousarray(F, dtype=np.int32).reshape(-1, 3)
    nv, nf = len(Vc), len(Fc)
    counts = np.zeros(11, dtype=np.int64)
    mask = np.zeros(nf, dtype=np.uint8) if return_si_mask else None
    mask_ptr = (
        mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        if mask is not None
        else ctypes.POINTER(ctypes.c_uint8)()
    )
    rc = lib.cgal_audit_soup(
        Vc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        nv,
        Fc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nf,
        1 if weld_verts else 0,
        counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        mask_ptr,
    )
    if rc != 0:
        raise RuntimeError("cgal_audit_soup failed")
    return counts, (mask.astype(bool) if mask is not None else None)
