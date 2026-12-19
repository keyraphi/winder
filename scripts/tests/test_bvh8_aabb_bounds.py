"""Regression tests for BVH8 AABB bounds across all forward and backward trees.

Specifically guards against inactive-lane AABB initialization bugs in partial
32-element leaves (N % 32 != 0 or M % 32 != 0), such as initializing inactive
`max` lanes to +65504 instead of -65504, as well as coplanar 2D query slices.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
import torch

import winder

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device required")

_FLOAT_RE = r"([-\d.eE+]+)"
_NODE_BLOCK_RE = re.compile(
    r"(?P<id>[NL]\d+)\s*\[shape=none,\s*label=<\s*<TABLE.*?</TABLE>>\];",
    re.DOTALL,
)
_MIN_RE = re.compile(
    rf"(?:AABB|True)\s+Min:\s*\(\s*{_FLOAT_RE}\s*,\s*{_FLOAT_RE}\s*,\s*{_FLOAT_RE}\s*\)"
)
_MAX_RE = re.compile(
    rf"(?:(?:AABB|True)\s+)?Max:\s*\(\s*{_FLOAT_RE}\s*,\s*{_FLOAT_RE}\s*,\s*{_FLOAT_RE}\s*\)"
)


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def _parse_aabbs(dot_str: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    aabbs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for m in _NODE_BLOCK_RE.finditer(dot_str):
        nid = m.group("id")
        blk = m.group(0)
        mm = _MIN_RE.search(blk)
        mx = _MAX_RE.search(blk)
        if mm and mx:
            bmin = np.array([float(mm.group(i)) for i in range(1, 4)], dtype=np.float64)
            bmax = np.array([float(mx.group(i)) for i in range(1, 4)], dtype=np.float64)
            aabbs[nid] = (bmin, bmax)
    return aabbs


def _assert_valid_normalized_aabbs(
    dot_str: str,
    world_pts: np.ndarray,
    *,
    tol: float = 0.025,
) -> None:
    aabbs = _parse_aabbs(dot_str)
    assert len(aabbs) > 0, "dump() produced no parseable BVH8 AABB nodes"

    raw_min = world_pts.min(axis=0).astype(np.float64)
    raw_max = world_pts.max(axis=0).astype(np.float64)
    extent = raw_max - raw_min
    max_dim = float(np.max(extent))
    if max_dim < 1e-20:
        max_dim = 1.0
    expected_norm_max = extent / max_dim

    for nid, (bmin, bmax) in aabbs.items():
        assert np.all(np.isfinite(bmin)) and np.all(np.isfinite(bmax)), (
            f"Non-finite AABB on {nid}: min={bmin}, max={bmax}"
        )
        # Catch FP16 sentinel leakage (+65504 / -65504) immediately
        assert np.all(bmin >= -tol) and np.all(bmax <= expected_norm_max + tol), (
            f"Out-of-bounds normalized AABB on {nid}: "
            f"min={bmin}, max={bmax}, expected within [0, {expected_norm_max}]"
        )
        assert np.all(bmin <= bmax + 1e-3), (
            f"Inverted AABB on {nid}: min={bmin} > max={bmax}"
        )

    root_id = "N0" if "N0" in aabbs else "L0"
    rmin, rmax = aabbs[root_id]
    assert np.allclose(rmin, 0.0, atol=tol), f"Root {root_id} min={rmin} != 0"
    assert np.allclose(rmax, expected_norm_max, atol=tol), (
        f"Root {root_id} max={rmax} != {expected_norm_max}"
    )


def _random_points(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform([-3.0, 2.0, -5.0], [5.0, 6.0, 1.0], size=(count, 3)).astype(
        np.float32
    )


def _random_triangles(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = _random_points(count, seed)
    offsets = rng.uniform(-0.15, 0.15, size=(count, 3, 3)).astype(np.float32)
    return (centers[:, None, :] + offsets).astype(np.float32)


@requires_cuda
@pytest.mark.parametrize("m_queries", [1, 17, 33, 45, 2025])
def test_winding_adjoint_bvh8_aabbs_non_multiple_of_32(m_queries: int):
    q_np = _random_points(m_queries, seed=100 + m_queries)
    q = torch.from_numpy(q_np).cuda()
    g = torch.ones(m_queries, device="cuda", dtype=torch.float32)
    adj = winder.WindingFieldAdjoint(q, g, _stream())
    torch.cuda.synchronize()
    _assert_valid_normalized_aabbs(adj.dump(), q_np)


@requires_cuda
@pytest.mark.parametrize("slice_axis", [0, 1, 2])
def test_winding_adjoint_bvh8_aabbs_2d_slice_plane(slice_axis: int):
    """Exact reproduction of 45x45=2025 coplanar query slice (2025 % 32 == 9)."""
    u = np.linspace(-4.0, 4.0, 45, dtype=np.float32)
    v = np.linspace(-2.5, 5.5, 45, dtype=np.float32)
    gu, gv = np.meshgrid(u, v, indexing="ij")
    gw = np.full_like(gu, 3.25)
    cols = [None, None, None]
    cols[slice_axis] = gw.ravel()
    other = [a for a in range(3) if a != slice_axis]
    cols[other[0]] = gu.ravel()
    cols[other[1]] = gv.ravel()
    q_np = np.stack(cols, axis=-1).astype(np.float32)

    q = torch.from_numpy(q_np).cuda()
    g = torch.ones(len(q_np), device="cuda", dtype=torch.float32)
    adj = winder.WindingFieldAdjoint(q, g, _stream())
    torch.cuda.synchronize()
    _assert_valid_normalized_aabbs(adj.dump(), q_np)


@requires_cuda
@pytest.mark.parametrize("m_queries", [17, 45, 2025])
def test_payload_adjoint_bvh8_aabbs_non_multiple_of_32(m_queries: int):
    q_np = _random_points(m_queries, seed=200 + m_queries)
    q = torch.from_numpy(q_np).cuda()
    g = torch.ones((m_queries, 3), device="cuda", dtype=torch.float32)
    adj = winder.PayloadFieldAdjoint(q, g, _stream())

    # PayloadFieldAdjoint builds its query BVH lazily on first gradient call.
    pts = torch.from_numpy(_random_points(37, seed=99)).cuda()
    nrms = torch.ones_like(pts) * 0.01
    out = torch.empty((37, 3), device="cuda", dtype=torch.float32)
    adj.payload_gradients_point_normal(pts, nrms, out, -1.0, 0.0, _stream())
    torch.cuda.synchronize()
    _assert_valid_normalized_aabbs(adj.dump(), q_np)


@requires_cuda
@pytest.mark.parametrize("n_prims", [1, 17, 37, 100])
def test_forward_winding_and_payload_bvh8_aabbs_non_multiple_of_32(n_prims: int):
    pts_np = _random_points(n_prims, seed=300 + n_prims)
    pts = torch.from_numpy(pts_np).cuda()
    nrms = torch.ones_like(pts) * 0.01
    payload = torch.ones((n_prims, 3), device="cuda", dtype=torch.float32)

    wf_pn = winder.WindingField(pts, nrms, _stream())
    pf_pn = winder.PayloadField(pts, nrms, payload, _stream())

    tris_np = _random_triangles(n_prims, seed=400 + n_prims)
    tris = torch.from_numpy(tris_np).cuda()
    wf_tri = winder.WindingField(tris, _stream())
    pf_tri = winder.PayloadField(tris, payload, _stream())

    torch.cuda.synchronize()
    _assert_valid_normalized_aabbs(wf_pn.dump(), pts_np)
    _assert_valid_normalized_aabbs(pf_pn.dump(), pts_np)
    _assert_valid_normalized_aabbs(wf_tri.dump(), tris_np.reshape(-1, 3))
    _assert_valid_normalized_aabbs(pf_tri.dump(), tris_np.reshape(-1, 3))
