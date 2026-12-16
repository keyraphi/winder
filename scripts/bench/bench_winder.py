#!/usr/bin/env python3
"""
Benchmark the whole winder module on every mesh in a directory and emit a
paste-ready markdown report.

For every (mesh, geometry kind, payload dimension D, beta) it measures

    forward          WindingField.evaluate           PayloadField.evaluate
    d/d queries      WindingField.query_gradients    PayloadField.query_gradients
    d/d geometry     WindingFieldAdjoint.*_gradients PayloadFieldAdjoint.*_gradients
                     (or WindingField.geometry_gradients for two-stage pn)
    d/d payload      PayloadFieldAdjoint.payload_gradients_*
                     (or PayloadField.payload_gradients for two-stage pn)

against the matching brute-force reference (timed on a small query set and
extrapolated, accuracy compared on that small query set), plus the one-time setup
cost (BVH build / query-BVH build).

Geometry kinds (--geometry):
    mesh   shared-vertex triangle mesh      (vertices + triangle_indices)
    soup   explicit triangle soup           (N, 3, 3)
    pn     oriented point cloud             (one area-weighted surfel per triangle)

Query modes (--query-mode):
    grid   regular N^3 lattice over the padded bounding box (default: 128^3 = 2.1M)
    near   surface-jittered queries around triangle centroids (default: 400k)

Usage:
    python scripts/bench/bench_winder.py MESH_DIR [options]
    python scripts/bench/bench_winder.py --from-json results/run.json -o results/run.md

Examples:
    # default API across geometry kinds
    python scripts/bench/bench_winder.py meshes/ --geometry mesh soup pn --d-payload 4
    # compare auto vs reversed vs twostage on point clouds (grid + near-surface)
    python scripts/bench/bench_winder.py meshes/ --geometry pn --d-payload 4 \
        --adjoint-variants auto reversed twostage --query-mode near
    # accuracy-vs-speed curve, stop per mesh once 0.1 % relative RMS is reached
    python scripts/bench/bench_winder.py meshes/ --geometry pn \
        --adjoint-variants reversed twostage --beta-sweep 2.0 3.0 4.0 5.0 6.0 --target-rel-rms 1e-3
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
import platform
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import winder

# =============================================================================
# Geometry kinds
# =============================================================================

# sfx:   suffix of the brute_force_* functions
# adj:   WindingFieldAdjoint / PayloadFieldAdjoint geometry-gradient method
# pgrad: PayloadFieldAdjoint payload-gradient method
KINDS: dict[str, dict[str, str]] = {
    "mesh": dict(
        sfx="mesh",
        adj="mesh_gradients",
        pgrad="payload_gradients_mesh",
        label="Triangle mesh",
    ),
    "soup": dict(
        sfx="triangle_soup",
        adj="triangle_gradients",
        pgrad="payload_gradients_triangle",
        label="Triangle soup",
    ),
    "pn": dict(
        sfx="point_normal",
        adj="point_normal_gradients",
        pgrad="payload_gradients_point_normal",
        label="Point cloud",
    ),
}


@dataclass
class Geo:
    kind: str
    args: tuple  # geometry tensors in the order the API expects them
    n_prim: int  # rows of the payload / payload gradient
    grad_shape: tuple  # shape of the geometry-gradient output


def make_geo(kind: str, verts_np: np.ndarray, faces_np: np.ndarray) -> Geo:
    n_tris = len(faces_np)
    if kind == "mesh":
        verts = torch.from_numpy(verts_np).cuda()
        faces = torch.from_numpy(faces_np).cuda()
        return Geo(kind, (verts, faces), n_tris, (len(verts_np), 3))
    if kind == "soup":
        tris = torch.from_numpy(np.ascontiguousarray(verts_np[faces_np])).cuda()
        return Geo(kind, (tris,), n_tris, (n_tris, 3, 3))
    if kind == "pn":
        pts_np, nrm_np = mesh_to_point_normal(verts_np, faces_np)
        pts = torch.from_numpy(pts_np).cuda()
        nrm = torch.from_numpy(nrm_np).cuda()
        return Geo(kind, (pts, nrm), n_tris, (n_tris, 2, 3))
    raise ValueError(kind)


def brute(name: str, geo: Geo) -> Callable[..., None]:
    """winder.brute_force_<name>_<mesh|triangle_soup|point_normal>"""
    return getattr(winder, f"brute_force_{name}_{KINDS[geo.kind]['sfx']}")


# =============================================================================
# Mesh I/O and synthetic data
# =============================================================================

MESH_EXTS = {".obj", ".ply", ".stl", ".off", ".glb", ".gltf"}


def discover_meshes(root: Path, max_depth: int) -> list[Path]:
    found: list[Path] = []

    def _walk(p: Path, d: int) -> None:
        if d > max_depth:
            return
        try:
            for child in p.iterdir():
                if child.is_dir():
                    _walk(child, d + 1)
                elif child.suffix.lower() in MESH_EXTS:
                    found.append(child)
        except PermissionError:
            pass

    if root.is_file():
        return [root]
    _walk(root, 0)
    return sorted(found)


def _load_obj_minimal(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Tiny OBJ reader (v / f only, polygons are fan-triangulated)."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[k], idx[k + 1]])
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(faces, dtype=np.uint32),
    )


def load_mesh_as_arrays(path: Path) -> tuple[np.ndarray, np.ndarray]:
    try:
        import trimesh
    except ImportError:
        if path.suffix.lower() == ".obj":
            verts, faces = _load_obj_minimal(path)
            if len(faces) == 0:
                raise ValueError("Mesh has no triangles")
            return verts, faces
        sys.exit("trimesh required for non-OBJ meshes: pip install trimesh")

    scene = trimesh.load(str(path), force="scene", process=False)
    if isinstance(scene, trimesh.Trimesh):
        mesh = scene
    elif isinstance(scene, trimesh.Scene):
        parts = []
        for name, geom in scene.geometry.items():
            if not isinstance(geom, trimesh.Trimesh):
                continue
            T = scene.graph.get(name)[0]
            v = trimesh.transformations.transform_points(geom.vertices, T)
            parts.append(trimesh.Trimesh(vertices=v, faces=geom.faces, process=False))
        if not parts:
            raise ValueError("No triangle geometry in scene")
        mesh = trimesh.util.concatenate(parts)
    else:
        raise ValueError(f"Unsupported load type: {type(scene)}")

    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    if len(faces) == 0:
        raise ValueError("Mesh has no triangles")
    return verts, faces


def break_mesh_faces(faces: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    keep = rng.random(len(faces)) >= fraction
    if not keep.any():
        keep[rng.integers(0, len(faces))] = True
    return faces[keep]


def make_grid(verts: np.ndarray, n: int, padding: float = 0.05) -> torch.Tensor:
    vmin, vmax = verts.min(axis=0), verts.max(axis=0)
    center = (vmin + vmax) / 2.0
    extent = max(float((vmax - vmin).max()), 1e-3) * (1.0 + 2.0 * padding)
    half = extent / 2.0
    axes = [
        torch.linspace(
            float(center[i] - half), float(center[i] + half), n, dtype=torch.float32
        )
        for i in range(3)
    ]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    return grid.reshape(-1, 3).contiguous().cuda()


def make_near_surface_queries(
    verts: np.ndarray,
    faces: np.ndarray,
    count: int,
    seed: int,
    sigma_frac: float = 0.02,
) -> torch.Tensor:
    """Sample query points near the surface (random face centroids + Gaussian jitter)."""
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cents = ((v0 + v1 + v2) / 3.0).astype(np.float32)
    extent = max(float((verts.max(axis=0) - verts.min(axis=0)).max()), 1e-3)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cents), size=count)
    jitter = rng.normal(0.0, sigma_frac * extent, size=(count, 3)).astype(np.float32)
    pts = np.ascontiguousarray(cents[idx] + jitter, dtype=np.float32)
    return torch.from_numpy(pts).cuda()


def checkerboard_payload(
    verts: np.ndarray, faces: np.ndarray, cells: int = 8
) -> np.ndarray:
    """D=3 RGB checkerboard, matches the demo video."""
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cents = (v0 + v1 + v2) / 3.0
    bmin, bmax = cents.min(axis=0), cents.max(axis=0)
    span = np.maximum(bmax - bmin, 1e-6)
    idx = ((cents - bmin) / span * cells).astype(np.int32).clip(0, cells - 1)
    parity = (idx[:, 0] + idx[:, 1] + idx[:, 2]) & 1
    payload = np.zeros((len(faces), 3), dtype=np.float32)
    payload[parity == 0] = (0.95, 0.15, 0.15)
    payload[parity == 1] = (0.15, 0.55, 0.95)
    return payload


def mesh_to_point_normal(
    verts: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """One surfel per triangle: centroid + area-scaled normal."""
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cents = ((v0 + v1 + v2) / 3.0).astype(np.float32)
    normals = (0.5 * np.cross(v1 - v0, v2 - v0)).astype(np.float32)
    return np.ascontiguousarray(cents), np.ascontiguousarray(normals)


def make_payload(
    verts: np.ndarray, faces: np.ndarray, d: int, seed: int
) -> torch.Tensor:
    if d == 3:
        arr = checkerboard_payload(verts, faces)
    else:
        arr = (
            np.random.default_rng(seed)
            .standard_normal((len(faces), d))
            .astype(np.float32)
        )
    return torch.from_numpy(arr).cuda()


# =============================================================================
# Timing / accuracy helpers
# =============================================================================


def timed(fn: Callable[[], None], warmup: int, iters: int) -> float:
    """Median wall time in ms of fn() with a full device sync around each call."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


def timed_cold(
    make: Callable[[], Any],
    first_call: Optional[Callable[[Any], None]],
    repeats: int = 3,
) -> float:
    """Median ms of constructing a fresh object (+ its first call).

    The first iteration is discarded: it pays for lazy CUDA module loading.
    """
    samples = []
    for i in range(repeats + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        obj = make()
        if first_call is not None:
            first_call(obj)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        if i > 0:
            samples.append(dt)
        del obj
    gc.collect()
    torch.cuda.empty_cache()
    samples.sort()
    return samples[len(samples) // 2]


def rms_error(fast: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    """(abs_rms, rel_rms); rel is abs_rms / rms(ref)."""
    diff = fast.float() - ref.float()
    abs_rms = float(torch.sqrt(torch.mean(diff * diff)).item())
    ref_rms = float(torch.sqrt(torch.mean(ref.float() ** 2)).item())
    return abs_rms, abs_rms / (ref_rms + 1e-12)


def absdiff_scalar(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(abs(float(a.reshape(-1)[0].item()) - float(b.reshape(-1)[0].item())))


# =============================================================================
# Operations
#
# Every operation is a builder that binds one query set to one operation and
# returns a Bound: fast() / brute() write into preallocated outputs. The beta
# is read from the context at call time, so the same Bound serves every beta.
# =============================================================================


@dataclass(frozen=True)
class AdjointVariant:
    name: str
    description: str
    method: str  # "auto", "reversed", "twostage"
    reuse_field: bool = True
    exact_transpose: bool = False


ADJOINT_VARIANTS: dict[str, AdjointVariant] = {
    "auto": AdjointVariant(
        "auto",
        "Default user API (`method='auto'`): reuses the forward BVH and picks reversed or two-stage automatically with calibrated defaults.",
        method="auto",
        reuse_field=True,
    ),
    "reversed": AdjointVariant(
        "reversed",
        "Explicit reversed query-BVH adjoint (`method='reversed'`).",
        method="reversed",
        reuse_field=False,
    ),
    "twostage": AdjointVariant(
        "twostage",
        "Explicit two-stage adjoint reusing the forward geometry BVH (`WindingField.geometry_gradients` / `PayloadField.payload_gradients`, harmonic rank-5).",
        method="twostage",
        reuse_field=True,
    ),
    "twostage-cold": AdjointVariant(
        "twostage-cold",
        "Explicit two-stage adjoint via `WindingFieldAdjoint` / `PayloadFieldAdjoint` without reusing a forward BVH (`field=None`).",
        method="twostage",
        reuse_field=False,
    ),
    "twostage-exact": AdjointVariant(
        "twostage-exact",
        "Two-stage adjoint reusing the forward geometry BVH with `exact_transpose=True` (exact order-2 forward transpose, rank-3 `dL/dn`).",
        method="twostage",
        reuse_field=True,
        exact_transpose=True,
    ),
}


@dataclass
class QuerySet:
    q: torch.Tensor  # (M, 3)
    g_s: torch.Tensor  # (M,)   scalar adjoint
    g_p: torch.Tensor  # (M, D) payload adjoint
    cache: dict  # adjoint engines (they own a query BVH, so share them)


@dataclass
class Ctx:
    geo: Geo
    payload: torch.Tensor
    d: int
    stream: int
    beta: float
    wn: Any  # winder.WindingField
    pf: Any  # winder.PayloadField
    variant: AdjointVariant = ADJOINT_VARIANTS["auto"]
    gg_backend: str = "reversed"
    pg_backend: str = "reversed"
    eps: float = 0.0


def resolve_winding_backend(
    variant: AdjointVariant, kind: str, n_prim: int, m_queries: int
) -> str:
    if kind != "pn":
        return "reversed"
    if variant.method == "reversed":
        return "reversed"
    if variant.method == "twostage":
        return "twostage"
    return (
        "twostage"
        if winder._should_use_twostage_winding(n_prim, m_queries, variant.reuse_field)
        else "reversed"
    )


def resolve_payload_backend(
    variant: AdjointVariant, kind: str, n_prim: int, m_queries: int, d: int
) -> str:
    if kind != "pn":
        return "reversed"
    if variant.method == "reversed":
        return "reversed"
    if variant.method == "twostage":
        return "twostage"
    return (
        "twostage"
        if winder._should_use_twostage_payload(
            n_prim, m_queries, d, variant.reuse_field
        )
        else "reversed"
    )


@dataclass
class Bound:
    fast: Callable[[], None]
    fast_out: torch.Tensor
    fast_eps: Optional[torch.Tensor] = None
    brute: Optional[Callable[[], None]] = None
    brute_out: Optional[torch.Tensor] = None
    brute_eps: Optional[torch.Tensor] = None


def _empty(*shape: int) -> torch.Tensor:
    return torch.empty(*shape, dtype=torch.float32, device="cuda")


def _winding_adjoint(ctx: Ctx, qs: QuerySet):
    if "wadj" not in qs.cache:
        qs.cache["wadj"] = winder.WindingFieldAdjoint(qs.q, qs.g_s, ctx.stream)
    return qs.cache["wadj"]


def _payload_adjoint(ctx: Ctx, qs: QuerySet):
    if "padj" not in qs.cache:
        qs.cache["padj"] = winder.PayloadFieldAdjoint(qs.q, qs.g_p, ctx.stream)
    return qs.cache["padj"]


def op_wn(ctx: Ctx, qs: QuerySet, with_brute: bool) -> Bound:
    M, geo = qs.q.shape[0], ctx.geo
    out = _empty(M)
    b = Bound(
        lambda: ctx.wn.evaluate(qs.q, out, ctx.beta, epsilon=ctx.eps, stream=ctx.stream),
        out,
    )
    if with_brute:
        bout = _empty(M)
        b.brute_out = bout
        b.brute = lambda: brute("winding_numbers", geo)(
            *geo.args, qs.q, bout, epsilon=ctx.eps, stream=ctx.stream
        )
    return b


def op_pf(ctx: Ctx, qs: QuerySet, with_brute: bool) -> Bound:
    M, geo = qs.q.shape[0], ctx.geo
    out = _empty(M, ctx.d)
    b = Bound(
        lambda: ctx.pf.evaluate(qs.q, out, ctx.beta, epsilon=ctx.eps, stream=ctx.stream),
        out,
    )
    if with_brute:
        bout = _empty(M, ctx.d)
        b.brute_out = bout
        b.brute = lambda: brute("payload_field", geo)(
            *geo.args, ctx.payload, qs.q, bout, epsilon=ctx.eps, stream=ctx.stream
        )
    return b


def op_qg(ctx: Ctx, qs: QuerySet, with_brute: bool) -> Bound:
    M, geo = qs.q.shape[0], ctx.geo
    out = _empty(M, 3)
    b = Bound(
        lambda: ctx.wn.query_gradients(
            qs.g_s, qs.q, out, ctx.beta, epsilon=ctx.eps, stream=ctx.stream
        ),
        out,
    )
    if with_brute:
        bout = _empty(M, 3)
        b.brute_out = bout
        b.brute = lambda: brute("winding_numbers_grad_wrt_queries", geo)(
            qs.g_s, *geo.args, qs.q, bout, epsilon=ctx.eps, stream=ctx.stream
        )
    return b


def op_qgp(ctx: Ctx, qs: QuerySet, with_brute: bool) -> Bound:
    M, geo = qs.q.shape[0], ctx.geo
    out = _empty(M, 3)
    b = Bound(
        lambda: ctx.pf.query_gradients(
            qs.g_p, qs.q, out, ctx.beta, epsilon=ctx.eps, stream=ctx.stream
        ),
        out,
    )
    if with_brute:
        bout = _empty(M, 3)
        b.brute_out = bout
        b.brute = lambda: brute("payload_field_grad_wrt_queries", geo)(
            qs.g_p, *geo.args, ctx.payload, qs.q, bout, epsilon=ctx.eps, stream=ctx.stream
        )
    return b


def op_gg(ctx: Ctx, qs: QuerySet, with_brute: bool) -> Bound:
    geo = ctx.geo
    out, eg = _empty(*geo.grad_shape), _empty(1)
    if geo.kind == "pn":
        if ctx.gg_backend == "twostage" and ctx.variant.reuse_field:
            fast_fn = lambda: ctx.wn.geometry_gradients(
                qs.g_s,
                qs.q,
                out,
                eg,
                ctx.beta,
                epsilon=ctx.eps,
                stream=ctx.stream,
                exact_transpose=ctx.variant.exact_transpose,
            )
        else:
            adj = _winding_adjoint(ctx, qs)
            field = ctx.wn if ctx.variant.reuse_field else None
            fast_fn = lambda: adj.point_normal_gradients(
                *geo.args,
                out,
                eg,
                ctx.beta,
                epsilon=ctx.eps,
                stream=ctx.stream,
                method=ctx.gg_backend,
                exact_transpose=ctx.variant.exact_transpose,
                field=field,
            )
    else:
        adj = _winding_adjoint(ctx, qs)
        method = getattr(adj, KINDS[geo.kind]["adj"])
        fast_fn = lambda: method(
            *geo.args, out, eg, ctx.beta, epsilon=ctx.eps, stream=ctx.stream
        )
    b = Bound(fast_fn, out, fast_eps=eg)
    if with_brute:
        bout, beg = _empty(*geo.grad_shape), _empty(1)
        b.brute_out, b.brute_eps = bout, beg
        b.brute = lambda: brute("winding_number_grad_wrt_geometry", geo)(
            qs.g_s, *geo.args, qs.q, bout, beg, epsilon=ctx.eps, stream=ctx.stream
        )
    return b


def op_pgg(ctx: Ctx, qs: QuerySet, with_brute: bool) -> Bound:
    geo = ctx.geo
    adj = _payload_adjoint(ctx, qs)
    method = getattr(adj, KINDS[geo.kind]["adj"])
    out, eg = _empty(*geo.grad_shape), _empty(1)
    b = Bound(
        lambda: method(
            *geo.args, ctx.payload, out, eg, ctx.beta, epsilon=ctx.eps, stream=ctx.stream
        ),
        out,
        fast_eps=eg,
    )
    if with_brute:
        bout, beg = _empty(*geo.grad_shape), _empty(1)
        b.brute_out, b.brute_eps = bout, beg
        b.brute = lambda: brute("payload_field_grad_wrt_geometry", geo)(
            qs.g_p, *geo.args, ctx.payload, qs.q, bout, beg, epsilon=ctx.eps, stream=ctx.stream
        )
    return b


def op_pg(ctx: Ctx, qs: QuerySet, with_brute: bool) -> Bound:
    geo = ctx.geo
    out = _empty(geo.n_prim, ctx.d)
    if geo.kind == "pn":
        if ctx.pg_backend == "twostage" and ctx.variant.reuse_field:
            fast_fn = lambda: ctx.pf.payload_gradients(
                qs.g_p, qs.q, out, ctx.beta, epsilon=ctx.eps, stream=ctx.stream
            )
        else:
            adj = _payload_adjoint(ctx, qs)
            field = ctx.pf if ctx.variant.reuse_field else None
            fast_fn = lambda: adj.payload_gradients_point_normal(
                *geo.args,
                out,
                ctx.beta,
                epsilon=ctx.eps,
                stream=ctx.stream,
                method=ctx.pg_backend,
                field=field,
            )
    else:
        adj = _payload_adjoint(ctx, qs)
        method = getattr(adj, KINDS[geo.kind]["pgrad"])
        fast_fn = lambda: method(
            *geo.args, out, ctx.beta, epsilon=ctx.eps, stream=ctx.stream
        )
    b = Bound(fast_fn, out)
    if with_brute:
        bout = _empty(geo.n_prim, ctx.d)
        b.brute_out = bout
        b.brute = lambda: brute("payload_field_grad_wrt_payload", geo)(
            qs.g_p, *geo.args, qs.q, bout, epsilon=ctx.eps, stream=ctx.stream
        )
    return b


@dataclass
class OpSpec:
    key: str
    label: str  # may contain {d}
    build: Callable[[Ctx, QuerySet, bool], Bound]


OPS = [
    OpSpec("wn", "Winding number forward", op_wn),
    OpSpec("pf", "Payload forward (D={d})", op_pf),
    OpSpec("qg", "Query grad (scalar)", op_qg),
    OpSpec("qgp", "Query grad (payload)", op_qgp),
    OpSpec("gg", "Geometry grad (scalar)", op_gg),
    OpSpec("pgg", "Geometry grad (payload)", op_pgg),
    OpSpec("pg", "Payload grad", op_pg),
]
OP_BY_KEY = {o.key: o for o in OPS}


# =============================================================================
# Checkpointing + versioned results
# =============================================================================

CHECKPOINT_FORMAT_VERSION = 1


def checkpoint_key(variant: str, path: Path, kind: str, d: int, beta: float) -> str:
    """Stable per-record checkpoint key; `beta` is a JSON float, not a rounded label."""
    return json.dumps(
        {
            "variant": variant,
            "path": str(path.resolve()),
            "kind": kind,
            "d_payload": int(d),
            "beta": float(beta),
        },
        sort_keys=True,
        separators=(",", ":"),
    )


@dataclass
class CheckpointStore:
    path: Path
    variants: list[str]
    config: dict
    completed: dict[str, dict]

    @classmethod
    def open(
        cls,
        path: Path,
        variants: list[str],
        config: dict,
        resume: bool,
    ) -> "CheckpointStore":
        path.parent.mkdir(parents=True, exist_ok=True)
        completed: dict[str, dict] = {}
        meta: dict = {
            "type": "meta",
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "variants": variants,
            "config": config,
        }

        if resume:
            if not path.exists():
                raise SystemExit(f"Cannot resume: checkpoint does not exist: {path}")
            lines = [line for line in path.read_text().splitlines() if line.strip()]
            if not lines:
                raise SystemExit(f"Cannot resume: empty checkpoint: {path}")
            saved_meta = json.loads(lines[0])
            if saved_meta.get("type") != "meta":
                raise SystemExit(f"Cannot resume: invalid checkpoint header: {path}")
            if saved_meta.get("format_version") != CHECKPOINT_FORMAT_VERSION:
                raise SystemExit(
                    f"Cannot resume checkpoint format {saved_meta.get('format_version')!r}; "
                    f"expected {CHECKPOINT_FORMAT_VERSION}"
                )
            # Requirement: variants are explicitly stated again and must match exactly.
            if saved_meta.get("variants") != variants:
                raise SystemExit(
                    "Cannot resume with different variants.\n"
                    f"checkpoint: {saved_meta.get('variants')}\nrequested:  {variants}"
                )
            if saved_meta.get("config") != config:
                raise SystemExit(
                    "Cannot resume with different benchmark configuration.\n"
                    + json.dumps(
                        {"checkpoint": saved_meta.get("config"), "requested": config},
                        indent=1,
                        sort_keys=True,
                    )
                )
            for line in lines[1:]:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    # A process killed during append may leave one partial last line.
                    print(
                        f"WARNING: ignoring partial checkpoint line in {path}",
                        file=sys.stderr,
                    )
                    break
                if item.get("type") == "record":
                    completed[str(item["key"])] = item["record"]
            return cls(path, variants, config, completed)

        path.write_text(json.dumps(meta, sort_keys=True) + "\n")
        return cls(path, variants, config, completed)

    def get(self, key: str) -> Optional[dict]:
        return self.completed.get(key)

    def add(self, key: str, record: dict) -> None:
        # Only fully successful records are checkpointed. Failed operations are retried.
        if any(k.endswith("_error") for k in record):
            return
        if any(isinstance(v, float) and not math.isfinite(v) for v in record.values()):
            print("WARNING: not checkpointing non-finite record", file=sys.stderr)
            return
        item = {"type": "record", "key": key, "record": record}
        line = json.dumps(item, sort_keys=True, allow_nan=False)
        with self.path.open("a") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.completed[key] = record


def slug(value: Any, max_len: int = 96) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-._")
    return (text or "item")[:max_len]


def next_version_dir(root: Path, name: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    version = 1
    while (root / f"{slug(name)}-v{version}").exists():
        version += 1
    out = root / f"{slug(name)}-v{version}"
    out.mkdir(parents=True)
    return out


def prepare_versioned_run(
    root: Path,
    name: str,
    variants: list[str],
    config: dict,
    resume: Optional[Path],
) -> tuple[Path, CheckpointStore]:
    if resume is not None:
        version_dir = resume
        version_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = version_dir / "checkpoint.jsonl"
    else:
        version_dir = next_version_dir(root, name)
        checkpoint_path = version_dir / "checkpoint.jsonl"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    store = CheckpointStore.open(
        checkpoint_path,
        variants,
        config,
        resume=resume is not None,
    )
    return version_dir, store


# =============================================================================
# One (mesh, kind, D) benchmark; the engines are reused across all betas.
# =============================================================================


def make_query_set(q: torch.Tensor, d: int, seed: int) -> QuerySet:
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    g_s = torch.randn(q.shape[0], device="cuda", generator=gen)
    g_p = torch.randn(q.shape[0], d, device="cuda", generator=gen)
    return QuerySet(q, g_s, g_p, {})


def measure_setup(ctx: Ctx, qs: QuerySet, ops: list[OpSpec]) -> dict[str, float]:
    """One-time costs: BVH build of the forward engines, query-BVH build (+ first
    call, the adjoint engines build lazily) of the adjoint engines."""
    geo, stream = ctx.geo, ctx.stream
    out: dict[str, float] = {}
    keys = {o.key for o in ops}

    if keys & {"wn", "qg"} or (
        geo.kind == "pn"
        and "gg" in keys
        and ctx.gg_backend == "twostage"
        and ctx.variant.reuse_field
    ):
        out["setup_wn_ms"] = timed_cold(
            lambda: winder.WindingField(*geo.args, stream), None
        )
    if keys & {"pf", "qgp"} or (
        geo.kind == "pn"
        and "pg" in keys
        and ctx.pg_backend == "twostage"
        and ctx.variant.reuse_field
    ):
        out["setup_pf_ms"] = timed_cold(
            lambda: winder.PayloadField(*geo.args, ctx.payload, stream), None
        )
    if "gg" in keys:
        if (
            geo.kind == "pn"
            and ctx.gg_backend == "twostage"
            and ctx.variant.reuse_field
        ):
            # Reuses the forward WindingField geometry BVH; no query BVH is built.
            out["setup_gg_ms"] = 0.0
        elif geo.kind == "pn":
            o, eg = _empty(*geo.grad_shape), _empty(1)
            out["setup_gg_ms"] = timed_cold(
                lambda: winder.WindingFieldAdjoint(qs.q, qs.g_s, stream),
                lambda a: a.point_normal_gradients(
                    *geo.args,
                    o,
                    eg,
                    ctx.beta,
                    stream=stream,
                    method=ctx.gg_backend,
                    exact_transpose=ctx.variant.exact_transpose,
                ),
            )
        else:
            o, eg = _empty(*geo.grad_shape), _empty(1)
            meth = KINDS[geo.kind]["adj"]
            out["setup_gg_ms"] = timed_cold(
                lambda: winder.WindingFieldAdjoint(qs.q, qs.g_s, stream),
                lambda a: getattr(a, meth)(*geo.args, o, eg, ctx.beta, stream=stream),
            )
    if keys & {"pgg", "pg"}:
        if (
            "pgg" not in keys
            and geo.kind == "pn"
            and ctx.pg_backend == "twostage"
            and ctx.variant.reuse_field
        ):
            out["setup_pgg_ms"] = 0.0
        else:
            o, eg = _empty(*geo.grad_shape), _empty(1)
            meth = KINDS[geo.kind]["adj"]
            out["setup_pgg_ms"] = timed_cold(
                lambda: winder.PayloadFieldAdjoint(qs.q, qs.g_p, stream),
                lambda a: getattr(a, meth)(
                    *geo.args, ctx.payload, o, eg, ctx.beta, stream=stream
                ),
            )
    return out


def benchmark_config(
    path: Path,
    verts_np: np.ndarray,
    faces_np: np.ndarray,
    kind: str,
    d: int,
    betas: list[float],
    args: argparse.Namespace,
    ops: list[OpSpec],
    q_fast: torch.Tensor,
    q_brute: Optional[torch.Tensor],
    variant: AdjointVariant = ADJOINT_VARIANTS["auto"],
    checkpoint_store: Optional[CheckpointStore] = None,
) -> list[dict]:
    stream = torch.cuda.current_stream().cuda_stream
    do_brute = q_brute is not None
    n_tris, n_verts = len(faces_np), len(verts_np)
    M_fast = q_fast.shape[0]
    M_brute = q_brute.shape[0] if do_brute else 0
    upscale = (M_fast / M_brute) if do_brute else 0.0
    variant_name = variant.name

    torch.manual_seed(args.seed)
    geo = make_geo(kind, verts_np, faces_np)
    payload = make_payload(verts_np, faces_np, d, args.seed)
    qs_fast = make_query_set(q_fast, d, args.seed)
    qs_small = make_query_set(q_brute, d, args.seed + 1) if do_brute else None

    gg_backend = resolve_winding_backend(variant, kind, geo.n_prim, M_fast)
    pg_backend = resolve_payload_backend(variant, kind, geo.n_prim, M_fast, d)

    ctx = Ctx(
        geo=geo,
        payload=payload,
        d=d,
        stream=stream,
        beta=betas[0],
        wn=winder.WindingField(*geo.args, stream),
        pf=winder.PayloadField(*geo.args, payload, stream),
        variant=variant,
        gg_backend=gg_backend,
        pg_backend=pg_backend,
        eps=winder.relative_epsilon(geo.args[0], 0.004),
    )

    base = {
        "path": str(path),
        "kind": kind,
        "n_tris": n_tris,
        "n_verts": n_verts,
        "query_mode": args.query_mode,
        "grid_n": args.grid if args.query_mode == "grid" else 0,
        "brute_grid_n": args.brute_grid if args.query_mode == "grid" else 0,
        "M_fast": M_fast,
        "M_brute": M_brute,
        "d_payload": d,
        "broken": args.broken,
        "variant": variant_name,
        "variant_api": {
            "method": variant.method,
            "reuse_field": variant.reuse_field,
            "exact_transpose": variant.exact_transpose,
        },
        "gg_selected_method": gg_backend,
        "pg_selected_method": pg_backend,
    }

    def cache_key(beta: float) -> str:
        return checkpoint_key(variant_name, path, kind, d, float(beta))

    def checkpointed(beta: float) -> Optional[dict]:
        if checkpoint_store is None:
            return None
        return checkpoint_store.get(cache_key(beta))

    # Fast path: every requested beta (or an earlier early-stop point) is not
    # knowable until cached betas are replayed; full caches avoid all CUDA work.
    if checkpoint_store is not None and all(
        checkpointed(float(beta)) for beta in betas
    ):
        restored: list[dict] = []
        for bi, beta in enumerate(betas):
            r = checkpointed(float(beta))
            assert r is not None
            restored.append(r)
            if args.target_rel_rms is not None and len(betas) > 1:
                worst = worst_rel_rms(r, ops)
                if worst is not None and worst <= args.target_rel_rms:
                    return restored
        return restored

    setup = measure_setup(ctx, qs_fast, ops) if args.setup else {}

    # ---- bind every operation once; brute force is independent of beta ----
    bound: dict[str, tuple[Bound, Optional[Bound]]] = {}
    brute_ms: dict[str, float] = {}
    errors: dict[str, str] = {}
    for op in ops:
        try:
            big = op.build(ctx, qs_fast, False)
            small = op.build(ctx, qs_small, True) if do_brute else None
            if small is not None:
                brute_ms[op.key] = timed(small.brute, args.warmup, args.iters)
            bound[op.key] = (big, small)
        except Exception as e:  # keep going: one broken op must not kill the run
            errors[op.key] = f"{type(e).__name__}: {e}"
            print(f"    {op.key}: SKIPPED ({errors[op.key]})", file=sys.stderr)

    # ---- sweep betas; checkpoint each fully successful record ---------------
    records = []
    for bi, beta in enumerate(betas):
        key = cache_key(float(beta))
        saved = checkpointed(float(beta))
        if saved is not None:
            r = saved
            records.append(r)
            print(f"    checkpoint: beta={beta} ({variant_name})", file=sys.stderr)
            print_record(r, ops)
            if args.target_rel_rms is not None and len(betas) > 1:
                worst = worst_rel_rms(r, ops)
                if worst is not None and worst <= args.target_rel_rms:
                    break
            continue

        ctx.beta = float(beta)
        r = dict(base, beta=beta, beta_index=bi)
        if bi == 0:
            r.update(setup)
        for err_key, msg in errors.items():
            r[f"{err_key}_error"] = msg

        for op in ops:
            if op.key not in bound:
                continue
            big, small = bound[op.key]
            try:
                r[f"{op.key}_fast_ms"] = timed(big.fast, args.warmup, args.iters)
                if small is not None:
                    small.fast()
                    torch.cuda.synchronize()
                    r[f"{op.key}_brute_ms"] = brute_ms[op.key]
                    r[f"{op.key}_speedup"] = (
                        brute_ms[op.key] * upscale / r[f"{op.key}_fast_ms"]
                    )
                    r[f"{op.key}_rms"], r[f"{op.key}_rms_rel"] = rms_error(
                        small.fast_out, small.brute_out
                    )
                    if (
                        kind == "pn"
                        and op.key in ("gg", "pgg")
                        and small.fast_out.ndim == 3
                        and small.fast_out.shape[1] == 2
                    ):
                        r[f"{op.key}_dn_rms"], r[f"{op.key}_dn_rms_rel"] = rms_error(
                            small.fast_out[:, 0, :], small.brute_out[:, 0, :]
                        )
                        r[f"{op.key}_dp_rms"], r[f"{op.key}_dp_rms_rel"] = rms_error(
                            small.fast_out[:, 1, :], small.brute_out[:, 1, :]
                        )
                    if small.fast_eps is not None:
                        r[f"{op.key}_egrad_abs"] = absdiff_scalar(
                            small.fast_eps, small.brute_eps
                        )
            except Exception as e:
                r[f"{op.key}_error"] = f"{type(e).__name__}: {e}"
                print(f"    {op.key}: FAILED ({r[f'{op.key}_error']})", file=sys.stderr)

        records.append(r)
        if checkpoint_store is not None:
            checkpoint_store.add(key, r)
        print_record(r, ops)

        if args.target_rel_rms is not None and len(betas) > 1:
            worst = worst_rel_rms(r, ops)
            if worst is not None and worst <= args.target_rel_rms:
                print(
                    f"    Target rel. RMS {args.target_rel_rms:g} reached at beta={beta} "
                    f"- skipping the remaining betas for this config.",
                    file=sys.stderr,
                )
                break

    del bound, ctx, qs_fast, qs_small, geo, payload
    gc.collect()
    torch.cuda.empty_cache()
    return records


def _op_accuracy_value(r: dict, op_key: str) -> Optional[float]:
    """Worst relative RMS for an operation; separates dL/dn and dL/dp on point clouds."""
    candidates = [
        r.get(f"{op_key}_rms_rel"),
        r.get(f"{op_key}_dn_rms_rel"),
        r.get(f"{op_key}_dp_rms_rel"),
    ]
    vals = [
        float(v)
        for v in candidates
        if isinstance(v, (int, float)) and math.isfinite(float(v))
    ]
    return max(vals) if vals else None


def worst_rel_rms(r: dict, ops: list[OpSpec]) -> Optional[float]:
    vals = [v for o in ops if (v := _op_accuracy_value(r, o.key)) is not None]
    return max(vals) if vals else None


def print_record(r: dict, ops: list[OpSpec]) -> None:
    sel = ""
    if r.get("kind") == "pn" and r.get("gg_selected_method"):
        sel = f" gg→{r['gg_selected_method']}"
        if r.get("pg_selected_method"):
            sel += f" pg→{r['pg_selected_method']}"
    print(f"  [{r['kind']} D={r['d_payload']} beta={r['beta']}{sel}]", file=sys.stderr)
    for o in ops:
        if f"{o.key}_fast_ms" not in r:
            continue
        line = f"    {o.key:4s} fast={r[f'{o.key}_fast_ms']:9.2f} ms"
        if f"{o.key}_speedup" in r:
            line += f"  speedup={r[f'{o.key}_speedup']:9.1f}x"
        if f"{o.key}_rms_rel" in r:
            line += f"  rel_rms={r[f'{o.key}_rms_rel']:.2e}"
        if f"{o.key}_dn_rms_rel" in r and f"{o.key}_dp_rms_rel" in r:
            line += f"  (dL/dn={r[f'{o.key}_dn_rms_rel']:.2e}, dL/dp={r[f'{o.key}_dp_rms_rel']:.2e})"
        print(line, file=sys.stderr)


# =============================================================================
# Markdown formatting
# =============================================================================


def _fmt_time(ms: float) -> str:
    if not isinstance(ms, (int, float)) or not math.isfinite(ms):
        return "failed"
    return f"{ms / 1000:.2f} s" if ms >= 1000 else f"{ms:.2f} ms"


def _fmt_speedup(s: float) -> str:
    if not isinstance(s, (int, float)) or not math.isfinite(s) or s <= 0.0:
        return "—"
    if s >= 100:
        return f"**{s:,.0f}×**"
    if s >= 10:
        return f"**{s:.1f}×**"
    return f"{s:.2f}×"


def _fmt_err(x: float) -> str:
    if not isinstance(x, (int, float)) or not math.isfinite(x):
        return "failed"
    return "0" if x == 0.0 else f"{x:.1e}"


# ===========================================================================
# SVG charts (optional Matplotlib; numeric tables are always retained)
# ===========================================================================


def _chart_save(fig: Any, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="svg", bbox_inches="tight", metadata={"Date": None})
    import matplotlib.pyplot as plt

    plt.close(fig)
    # Matplotlib emits trailing spaces on continued path commands; keep
    # generated committed output compatible with `git diff --check`.
    output.write_text(
        "\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n"
    )


def render_bar_chart(
    title: str,
    labels: list[str],
    series: list[tuple[str, list[float], str]],
    output: Path,
    *,
    x_label: str = "",
    log_scale: bool = False,
    horizontal: bool = True,
) -> bool:
    """Render a grouped bar chart; return False when no finite values exist."""
    finite_series: list[tuple[str, list[float], str]] = []
    for name, values, color in series:
        cleaned = [
            (
                float(v)
                if isinstance(v, (int, float)) and math.isfinite(v)
                else float("nan")
            )
            for v in values
        ]
        finite_series.append((name, cleaned, color))
    if not labels or not finite_series:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        raise RuntimeError("--charts requires Matplotlib") from e

    n_series = len(finite_series)
    width = 11
    height = max(3.5, 0.48 * len(labels) * n_series + 1.8)
    fig, ax = plt.subplots(figsize=(width, height))
    pos = np.arange(len(labels))
    bar_h = 0.78 / n_series
    for si, (name, values, color) in enumerate(finite_series):
        offset = (si - (n_series - 1) / 2) * bar_h
        # Keep zero/failed values visible in the table; log-scaled charts cannot
        # render zero on a log axis, so only those rendering points are omitted.
        render_values = (
            [v if v > 0 else float("nan") for v in values] if log_scale else values
        )
        if horizontal:
            ax.barh(pos + offset, render_values, height=bar_h, label=name, color=color)
        else:
            ax.bar(pos + offset, render_values, width=bar_h, label=name, color=color)
    if log_scale and any(v > 0 for _, vals, _ in finite_series for v in vals):
        if horizontal:
            ax.set_xscale("log")
        else:
            ax.set_yscale("log")
    if horizontal:
        ax.set_yticks(pos, labels)
        ax.invert_yaxis()
        ax.set_xlabel(x_label)
    else:
        ax.set_xticks(pos, labels, rotation=35, ha="right")
        ax.set_ylabel(x_label)
    ax.set_title(title)
    ax.grid(axis="x" if horizontal else "y", alpha=0.25)
    ax.legend(fontsize=8)
    _chart_save(fig, output)
    return True


def render_scatter_chart(
    title: str,
    points: list[dict],
    output: Path,
    *,
    x_label: str,
    y_label: str,
    x_log: bool = True,
    y_log: bool = True,
) -> bool:
    """Render grouped scatter points; each point is label/x/y/group/color."""
    usable = [
        p
        for p in points
        if isinstance(p.get("x"), (int, float))
        and isinstance(p.get("y"), (int, float))
        and math.isfinite(float(p["x"]))
        and math.isfinite(float(p["y"]))
        and (not x_log or float(p["x"]) > 0.0)
        and (not y_log or float(p["y"]) > 0.0)
    ]
    if not usable:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        raise RuntimeError("--charts requires Matplotlib") from e

    fig, ax = plt.subplots(figsize=(9, 6))
    groups: dict[str, list[dict]] = {}
    for p in usable:
        groups.setdefault(str(p.get("group", "value")), []).append(p)
    for name, pts in groups.items():
        xs = [float(p["x"]) for p in pts]
        ys = [float(p["y"]) for p in pts]
        ax.scatter(xs, ys, label=name, alpha=0.78, s=34)
    if x_log and any(float(p["x"]) > 0 for p in usable):
        ax.set_xscale("log")
    if y_log and any(float(p["y"]) > 0 for p in usable):
        ax.set_yscale("log")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    _chart_save(fig, output)
    return True


def chart_url(prefix: str, filename: str) -> str:
    return f"{prefix.rstrip('/')}/{filename}" if prefix else filename


def _extrap_scale(r: dict) -> float:
    m_fast = r.get("M_fast")
    m_brute = r.get("M_brute")
    if (
        isinstance(m_fast, (int, float))
        and isinstance(m_brute, (int, float))
        and m_brute > 0
    ):
        return float(m_fast) / float(m_brute)
    if r.get("brute_grid_n"):
        return float((r["grid_n"] / r["brute_grid_n"]) ** 3)
    return 1.0


def render_operation_charts(
    r: dict,
    ops: list[OpSpec],
    charts_dir: Path,
    stem: str,
    url_prefix: str,
) -> list[tuple[str, str]]:
    """Create per-table time / speedup / accuracy charts and return Markdown links."""
    d = r["d_payload"]
    scale = _extrap_scale(r)
    labels = [o.label.format(d=d) for o in ops]
    fast = [
        float(r[f"{o.key}_fast_ms"]) if f"{o.key}_fast_ms" in r else float("nan")
        for o in ops
    ]
    speedup = [
        float(r[f"{o.key}_speedup"]) if f"{o.key}_speedup" in r else float("nan")
        for o in ops
    ]
    rel = [
        float(r[f"{o.key}_rms_rel"]) if f"{o.key}_rms_rel" in r else float("nan")
        for o in ops
    ]
    brute = [
        (
            float(r[f"{o.key}_brute_ms"]) * scale
            if f"{o.key}_brute_ms" in r
            else float("nan")
        )
        for o in ops
    ]
    base_title = f"{Path(r['path']).name} · {r['kind']} · D={d} · {r.get('variant', 'auto')} · β={r['beta']}"
    outputs: list[tuple[str, str]] = []

    chart_specs = [
        (
            "Fast vs brute time",
            "time",
            [("Fast", fast, "#4C78A8"), ("Brute (extrap.)", brute, "#F58518")],
            "Time (ms)",
            True,
        ),
        (
            "Speedup vs brute force",
            "speedup",
            [("Speedup", speedup, "#54A24B")],
            "Speedup ×",
            True,
        ),
        (
            "Relative accuracy",
            "accuracy",
            [("Rel. RMS", rel, "#E45756")],
            "Rel. RMS",
            False,
        ),
    ]
    for title, suffix, series, x_label, log in chart_specs:
        filename = f"{slug(stem)}-{suffix}.svg"
        output = charts_dir / filename
        if render_bar_chart(
            f"{base_title}\n{title}",
            labels,
            series,
            output,
            x_label=x_label,
            log_scale=log,
        ):
            outputs.append((f"{base_title} — {title}", chart_url(url_prefix, filename)))
    return outputs


SETUP_ROWS = [
    ("setup_wn_ms", "`WindingField` (BVH build)"),
    ("setup_pf_ms", "`PayloadField` (BVH build)"),
    ("setup_gg_ms", "`WindingFieldAdjoint` (query-BVH build + first call)"),
    ("setup_pgg_ms", "`PayloadFieldAdjoint` (query-BVH build + first call)"),
]


def format_record(
    r: dict, ops: list[OpSpec], charts: Optional[list[tuple[str, str]]] = None
) -> str:
    d = r["d_payload"]
    query_mode = r.get("query_mode", "grid")
    if query_mode == "near":
        query_desc = f"near-surface ({r['M_fast']:,} queries)"
    else:
        query_desc = f"{r['grid_n']}³ = {r['M_fast']:,} queries"
    header = (
        f"#### `{Path(r['path']).name}`\n\n"
        f"- **Triangles:** {r['n_tris']:,}  ·  **Vertices:** {r['n_verts']:,}\n"
        f"- **Fast queries:** {query_desc}  ·  "
        f"**Payload:** D = {d}  ·  **β** = {r['beta']}\n"
    )
    if r.get("variant"):
        variant_line = f"- **Adjoint variant:** `{r['variant']}`"
        if r.get("kind") == "pn" and r.get("gg_selected_method"):
            variant_line += f"  (`gg` → `{r['gg_selected_method']}`"
            if r.get("pg_selected_method"):
                variant_line += f", `pg` → `{r['pg_selected_method']}`"
            variant_line += ")"
        header += variant_line + "\n"
    if r.get("variant_api"):
        api = r["variant_api"]
        header += (
            f"- **API settings:** `method={api.get('method')!r}`, "
            f"`reuse_field={api.get('reuse_field')}`, "
            f"`exact_transpose={api.get('exact_transpose')}`\n"
        )
    if r["broken"]:
        header += "- **Mesh state:** 50% of triangles removed\n"
    has_brute = any(f"{o.key}_brute_ms" in r for o in ops)
    scale = _extrap_scale(r)
    if has_brute:
        if query_mode == "near":
            brute_desc = f"near-surface ({r['M_brute']:,} queries)"
        else:
            brute_desc = f"{r['brute_grid_n']}³ = {r['M_brute']:,} queries"
        header += (
            f"- **Brute queries:** {brute_desc} (timings extrapolated ×{scale:.1f})\n"
        )
    header += "\n"

    if has_brute:
        rows = [
            "| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |",
            "|:--|--:|--:|--:|--:|--:|",
        ]
        for o in ops:
            label = o.label.format(d=d)
            fast = r.get(f"{o.key}_fast_ms")
            if fast is None:
                rows.append(f"| {label} | failed | — | — | — | — |")
                continue
            brute_ms = r.get(f"{o.key}_brute_ms")
            if brute_ms is None:
                rows.append(f"| {label} | {_fmt_time(fast)} | — | — | — | — |")
                continue
            rows.append(
                f"| {label} | {_fmt_time(fast)} | {_fmt_time(brute_ms * scale)} | "
                f"{_fmt_speedup(r[f'{o.key}_speedup'])} | {_fmt_err(r[f'{o.key}_rms'])} | "
                f"{_fmt_err(r[f'{o.key}_rms_rel'])} |"
            )
            if f"{o.key}_dn_rms_rel" in r and f"{o.key}_dp_rms_rel" in r:
                rows.append(
                    f"| &nbsp;&nbsp;↳ `dL/dn` (normals) | — | — | — | "
                    f"{_fmt_err(r[f'{o.key}_dn_rms'])} | {_fmt_err(r[f'{o.key}_dn_rms_rel'])} |"
                )
                rows.append(
                    f"| &nbsp;&nbsp;↳ `dL/dp` (positions) | — | — | — | "
                    f"{_fmt_err(r[f'{o.key}_dp_rms'])} | {_fmt_err(r[f'{o.key}_dp_rms_rel'])} |"
                )
        body = "\n".join(rows) + "\n"
    else:
        rows = ["| Operation | Fast |", "|:--|--:|"]
        for o in ops:
            fast = r.get(f"{o.key}_fast_ms")
            rows.append(
                f"| {o.label.format(d=d)} | {_fmt_time(fast) if fast else 'failed'} |"
            )
        body = "\n".join(rows) + "\n"

    setup_rows: list[tuple[str, float]] = []
    for k, lbl in SETUP_ROWS:
        if k not in r:
            continue
        if (
            k == "setup_gg_ms"
            and r.get("kind") == "pn"
            and r.get("gg_selected_method") == "twostage"
            and r.get("variant_api", {}).get("reuse_field")
        ):
            lbl = "`WindingField.geometry_gradients` extra setup (reuses `WindingField` BVH)"
        elif (
            k == "setup_pgg_ms"
            and r.get("kind") == "pn"
            and r.get("pg_selected_method") == "twostage"
            and r.get("variant_api", {}).get("reuse_field")
            and float(r[k]) == 0.0
        ):
            lbl = "`PayloadField.payload_gradients` extra setup (reuses `PayloadField` BVH)"
        setup_rows.append((lbl, r[k]))
    if setup_rows:
        body += "\n| One-time setup | Time |\n|:--|--:|\n"
        for lbl, ms in setup_rows:
            body += f"| {lbl} | {_fmt_time(ms)} |\n"
    if charts:
        body += "\n"
        for alt, url in charts:
            body += f"![{alt}]({url})\n\n"
    return header + body + "\n"


def format_summary(results: list[dict], ops: list[OpSpec]) -> str:
    lines = [
        "| Mesh | Triangles | Vertices | WN speedup | Payload speedup | "
        "Geometry grad speedup | Payload grad speedup | Worst Rel. RMS | Total fast |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]

    def sp(r: dict, key: str) -> str:
        v = r.get(f"{key}_speedup")
        return _fmt_speedup(v) if v else "—"

    for r in results:
        total = sum(r.get(f"{o.key}_fast_ms", 0.0) for o in ops)
        worst = worst_rel_rms(r, ops)
        lines.append(
            f"| `{Path(r['path']).name}` | {r['n_tris']:,} | {r['n_verts']:,} | "
            f"{sp(r, 'wn')} | {sp(r, 'pf')} | {sp(r, 'gg')} | {sp(r, 'pg')} | "
            f"{_fmt_err(worst) if worst is not None else '—'} | {_fmt_time(total)} |"
        )
    return "\n".join(lines) + "\n"


def _select_at_accuracy(
    recs: list[dict],
    op_key: str,
    target: float,
    acc_key: Optional[str] = None,
) -> dict:
    key = acc_key or f"{op_key}_rms_rel"
    accuracy_records = [r for r in recs if isinstance(r.get(key), (int, float))]
    if not accuracy_records:
        return {}
    reaching = [r for r in accuracy_records if float(r[key]) <= target]
    if reaching:
        return {
            "record": min(
                reaching, key=lambda r: r.get(f"{op_key}_fast_ms", float("inf"))
            ),
            "reached": True,
        }
    return {
        "record": min(accuracy_records, key=lambda r: float(r[key])),
        "reached": False,
    }


def format_equal_accuracy_cross_variant(
    recs: list[dict],
    ops: list[OpSpec],
    target: float,
    charts_dir: Optional[Path] = None,
    stem: str = "equal-accuracy",
    url_prefix: str = "",
) -> str:
    """Cross-variant per-operation comparison at `Rel. RMS <= target`, or closest accuracy."""
    variants = sorted({str(r.get("variant", "default")) for r in recs})
    if not variants:
        return ""
    mesh_name = Path(recs[0]["path"]).name
    kind = recs[0]["kind"]
    d = recs[0]["d_payload"]
    lines = [
        f"### Equal accuracy (Rel. RMS ≤ {target:g}); closest achieved otherwise\n",
        "Speed comparison uses the recorded run with **lowest Fast time among runs meeting "
        "the accuracy target**, or separately reports the run with **closest accuracy** when "
        "no recorded β reaches it. `Fast` at equal accuracy is shown only when target was reached.\n",
    ]

    for op in ops:
        acc_key = f"{op.key}_rms_rel"
        speed_key = f"{op.key}_fast_ms"
        speedup_key = f"{op.key}_speedup"
        op_label = op.label.format(d=d)
        lines.extend(
            [
                f"#### {op_label}\n",
                "| Variant | Reached | β at reported point | Rel. RMS | Best / closest Rel. RMS | Fast at equal accuracy | Speedup at equal accuracy |",
                "|:--|:-:|--:|--:|--:|--:|--:|",
            ]
        )
        scatter_points: list[dict] = []
        for r in recs:
            if isinstance(r.get(acc_key), (int, float)) and isinstance(
                r.get(speed_key), (int, float)
            ):
                scatter_points.append(
                    {
                        "label": f"{r.get('variant', 'default')} β={r['beta']}",
                        "x": r[speed_key],
                        "y": r[acc_key],
                        "group": str(r.get("variant", "default")),
                    }
                )
        for variant in variants:
            vrecs = [r for r in recs if str(r.get("variant", "default")) == variant]
            sel = _select_at_accuracy(vrecs, op.key, target)
            if not sel:
                lines.append(f"| `{variant}` | — | — | — | — | — | — |")
                continue
            r = sel["record"]
            reached = bool(sel["reached"])
            acc_value = float(r[acc_key])
            acc_values = [
                float(x[acc_key])
                for x in vrecs
                if isinstance(x.get(acc_key), (int, float))
            ]
            best_accuracy = min(acc_values) if acc_values else acc_value
            if reached:
                fast = _fmt_time(float(r[speed_key]))
                speedup = (
                    _fmt_speedup(float(r[speedup_key])) if speedup_key in r else "—"
                )
                reached_text = "yes"
            else:
                fast = "—"
                speedup = "—"
                reached_text = "no"
            lines.append(
                f"| `{variant}` | {reached_text} | {r['beta']} | {_fmt_err(acc_value)} | "
                f"{_fmt_err(best_accuracy)} | {fast} | {speedup} |"
            )
        if scatter_points and charts_dir is not None:
            filename = f"{slug(stem)}-{slug(op.key)}-speed-accuracy.svg"
            output = charts_dir / filename
            if render_scatter_chart(
                f"{mesh_name} · {kind} · D={d} · {op_label}\nSpeed–accuracy by variant + β",
                scatter_points,
                output,
                x_label="Fast time (ms)",
                y_label="Rel. RMS",
                x_log=True,
                y_log=True,
            ):
                lines.append(
                    f"\n![{mesh_name} {op_label} speed-accuracy]({chart_url(url_prefix, filename)})\n"
                )

    return "\n".join(lines) + "\n"


def environment_block(env: dict) -> str:
    lines = ["- **GPU:** " + env.get("gpu", "?")]
    if "sm" in env:
        lines[
            0
        ] += f" (sm_{env['sm']}, {env.get('sm_count', '?')} SMs, {env.get('mem_gb', '?')} GB)"
    lines.append(
        f"- **Software:** winder {env.get('winder', '?')} · torch {env.get('torch', '?')} "
        f"(CUDA {env.get('cuda', '?')}) · Python {env.get('python', '?')}"
    )
    if "date" in env:
        lines.append(f"- **Date:** {env['date']}")
    if env.get("scope"):
        lines.append(f"- **Scope:** {env['scope']}")
    if env.get("command"):
        lines.append(
            "\n**Reproduce / resume.**\n\n```bash\n" + str(env["command"]) + "\n```"
        )
    return "\n".join(lines) + "\n"


def _mesh_key(r: dict) -> str:
    try:
        return str(Path(r["path"]).resolve())
    except Exception:
        return str(r["path"])


def _mesh_label(r: dict) -> str:
    return Path(str(r["path"])).name


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(float(v))


def _aggregate_metric(
    recs: list[dict],
    kind: str,
    d: int,
    variant: str,
    op_key: str,
    metric_suffix: str,
    target_rel_rms: Optional[float],
) -> float:
    """Median across meshes; choose one recorded run per mesh + variant + op.

    With `target_rel_rms`, `_select_at_accuracy` selects equal accuracy (or
    closest accuracy); `metric_suffix` then reads from that selected run.
    Without a target, choose the first recorded β for each mesh + variant.
    """
    matching = [
        r
        for r in recs
        if r.get("kind") == kind
        and int(r.get("d_payload", -1)) == int(d)
        and str(r.get("variant", "default")) == variant
    ]
    by_mesh: dict[str, list[dict]] = {}
    for r in matching:
        by_mesh.setdefault(_mesh_key(r), []).append(r)

    values: list[float] = []
    metric_key = f"{op_key}_{metric_suffix}"
    acc_key = f"{op_key}_rms_rel"
    for mesh_recs in by_mesh.values():
        mesh_recs.sort(key=lambda r: float(r.get("beta", 0.0)))
        representative: Optional[dict] = None
        if target_rel_rms is not None:
            selected = _select_at_accuracy(mesh_recs, op_key, target_rel_rms)
            if selected:
                representative = selected["record"]
        else:
            representative = next(
                (r for r in mesh_recs if _is_finite_number(r.get(metric_key))), None
            )
            if representative is None:
                representative = next(
                    (r for r in mesh_recs if _is_finite_number(r.get(acc_key))), None
                )
        if representative is None:
            continue
        value = representative.get(metric_key)
        if not _is_finite_number(value):
            continue
        # Time / speedup cannot render negative values; zero accuracy is valid.
        if metric_suffix != "rms_rel" and float(value) < 0.0:
            continue
        values.append(float(value))
    return float(np.median(values)) if values else float("nan")


def _aggregate_matrix(
    recs: list[dict],
    kind: str,
    d: int,
    variants: list[str],
    ops: list[OpSpec],
    metric_suffix: str,
    target_rel_rms: Optional[float],
) -> list[tuple[str, list[float], str]]:
    colors = ["#4C78A8", "#E45756", "#54A24B", "#F58518", "#B279A2", "#72B7B2"]
    series: list[tuple[str, list[float], str]] = []
    for vi, variant in enumerate(variants):
        series.append(
            (
                variant,
                [
                    _aggregate_metric(
                        recs, kind, d, variant, op.key, metric_suffix, target_rel_rms
                    )
                    for op in ops
                ],
                colors[vi % len(colors)],
            )
        )
    return series


def render_aggregate_charts(
    results: list[dict],
    ops: list[OpSpec],
    charts_dir: Path,
    stem_prefix: str = "summary",
    url_prefix: str = "",
    target_rel_rms: Optional[float] = None,
) -> list[tuple[str, str, str, int]]:
    """Joint SVGs per (D, kind); median across meshes, not per-mesh plots.

    Returns `(title, url, kind, D)`. Existing per-mesh numeric tables remain
    below. Meshes lacking finite data for a given op + variant are omitted from
    that rendered statistic, not silently counted as zero; tables retain them.
    """
    variants = sorted({str(r.get("variant", "default")) for r in results})
    keys = sorted(
        {(int(r["d_payload"]), str(r["kind"])) for r in results},
        key=lambda x: (x[0], x[1]),
    )
    outputs: list[tuple[str, str, str, int]] = []
    charts_dir.mkdir(parents=True, exist_ok=True)

    for d, kind in keys:
        kind_recs = [
            r for r in results if int(r["d_payload"]) == d and r.get("kind") == kind
        ]
        kind_name = KINDS[kind]["label"]
        scope = f"D={d} · {kind_name}"
        labels = [o.label.format(d=d) for o in ops]
        group_stem = f"{slug(stem_prefix)}-d{d}-{slug(kind)}"

        chart_specs = [
            (
                "Fast time per call",
                "fast",
                "fast_ms",
                "Time (ms)",
                True,
                "median Fast time",
            ),
            (
                "Speedup vs brute force",
                "speedup",
                "speedup",
                "Speedup ×",
                True,
                "median speedup",
            ),
            (
                "Relative accuracy",
                "accuracy",
                "rms_rel",
                "Rel. RMS",
                False,
                "median Rel. RMS",
            ),
        ]
        for (
            title,
            suffix,
            metric,
            axis_label,
            log_scale,
            aggregate_label,
        ) in chart_specs:
            filename = f"{group_stem}-{suffix}.svg"
            output = charts_dir / filename
            series = _aggregate_matrix(
                kind_recs, kind, d, variants, ops, metric, target_rel_rms
            )
            chart_title = f"{scope}\n{title} · {aggregate_label} across meshes"
            if target_rel_rms is not None:
                chart_title += f"\nper-op equal accuracy target Rel. RMS ≤ {target_rel_rms:g}; closest if unreached"
            if render_bar_chart(
                chart_title,
                labels,
                series,
                output,
                x_label=axis_label,
                log_scale=log_scale,
                horizontal=False,
            ):
                outputs.append(
                    (f"{scope} — {title}", chart_url(url_prefix, filename), kind, d)
                )

    return outputs


def render_focused_dlp_charts(
    kind_recs: list[dict],
    kind: str,
    d: int,
    variants: list[str],
    charts_dir: Path,
    group_stem: str,
    url_prefix: str,
    target_rel_rms: Optional[float],
    beta_sweep: bool,
    scope: str,
) -> list[tuple[str, str, str, int]]:
    """Focused `dL/dp` charts for point-normal `WindingFieldAdjoint`.

    `gg` = `WindingFieldAdjoint.point_normal_gradients`; its call-level runtime
    computes `dL/dn` + `dL/dp` together. `dL/dp` is output `[i, 1]`, but the
    kernel does not expose output-specific `dL/dp`-only timing. This is not
    relabeled as an independently measured `dL/dp` kernel.
    """
    outputs: list[tuple[str, str, str, int]] = []
    if kind != "pn":
        return outputs
    op_key = "gg"
    if not any(_is_finite_number(r.get(f"{op_key}_fast_ms")) for r in kind_recs):
        return outputs
    # Prefer true dL/dp relative RMS when recorded; fall back to pooled gg_rms_rel for legacy JSONs.
    has_split_dp = any(
        _is_finite_number(r.get(f"{op_key}_dp_rms_rel")) for r in kind_recs
    )
    acc_key = f"{op_key}_dp_rms_rel" if has_split_dp else f"{op_key}_rms_rel"
    acc_label = "dL/dp Rel. RMS" if has_split_dp else "Rel. RMS"

    # 1) Mesh-many vertical sections; only equal-error runtime; bars per method.
    if len(variants) > 1 and target_rel_rms is not None and beta_sweep:
        equal_variants = variants
        mesh_keys = sorted({_mesh_key(r) for r in kind_recs})
        mesh_labels = {
            mesh_key: _mesh_label(
                next(r for r in kind_recs if _mesh_key(r) == mesh_key)
            )
            for mesh_key in mesh_keys
        }
        labels = [mesh_labels[m] for m in mesh_keys]
        series: list[tuple[str, list[float], str]] = []
        colors = ["#4C78A8", "#E45756", "#54A24B", "#F58518", "#B279A2"]
        for vi, variant in enumerate(equal_variants):
            values: list[float] = []
            for mesh_key in mesh_keys:
                recs = [
                    r
                    for r in kind_recs
                    if _mesh_key(r) == mesh_key
                    and str(r.get("variant", "default")) == variant
                    and _is_finite_number(r.get(acc_key))
                ]
                recs.sort(key=lambda r: float(r.get("beta", 0.0)))
                selected = _select_at_accuracy(
                    recs, op_key, target_rel_rms, acc_key=acc_key
                )
                if selected and selected["reached"]:
                    value = selected["record"].get(f"{op_key}_fast_ms")
                    values.append(
                        float(value)
                        if _is_finite_number(value) and float(value) >= 0.0
                        else float("nan")
                    )
                else:
                    values.append(float("nan"))
            series.append((variant, values, colors[vi % len(colors)]))

        filename = f"{group_stem}-dlp-equal-accuracy-mesh.svg"
        output = charts_dir / filename
        if render_bar_chart(
            f"{scope}\nPoint-normal `dL/dp`-capable `point_normal_gradients`\n"
            f"Equal-error runtime · {acc_label} ≤ {target_rel_rms:g} · one section per mesh\n"
            "`dL/dp` output + `dL/dn`; call-level Fast time; bar per method",
            labels,
            series,
            output,
            x_label="Time (ms)",
            log_scale=False,
            horizontal=False,
        ):
            outputs.append(
                (
                    f"{scope} — `dL/dp` equal-error runtime per mesh + method",
                    chart_url(url_prefix, filename),
                    kind,
                    d,
                )
            )

    # 2) Beta sweep per method: one joint chart per method + (D, kind),
    # across all meshes; dL/dp Rel. RMS y, per-call Fast x.
    if beta_sweep:
        for variant in variants:
            points: list[dict] = []
            for mesh_key in sorted({_mesh_key(r) for r in kind_recs}):
                mesh_recs = [
                    r
                    for r in kind_recs
                    if _mesh_key(r) == mesh_key
                    and str(r.get("variant", "default")) == variant
                ]
                mesh_recs.sort(key=lambda r: float(r.get("beta", 0.0)))
                mesh_name = (
                    _mesh_label(mesh_recs[0]) if mesh_recs else Path(mesh_key).name
                )
                for r in mesh_recs:
                    x = r.get(f"{op_key}_fast_ms")
                    y = r.get(acc_key)
                    if not _is_finite_number(x) or not _is_finite_number(y):
                        continue
                    if float(x) <= 0.0 or float(y) <= 0.0:
                        continue
                    points.append(
                        {
                            "label": f"{mesh_name} β={r.get('beta')}",
                            "x": float(x),
                            "y": float(y),
                            "group": mesh_name,
                        }
                    )
            filename = f"{group_stem}-{slug(variant)}-dlp-beta-sweep.svg"
            output = charts_dir / filename
            if render_scatter_chart(
                f"{scope} · method={variant}\nPoint-normal `dL/dp`-capable `point_normal_gradients`\n"
                f"β sweep; all meshes; {acc_label} vs per-call time",
                points,
                output,
                x_label="Time per call (ms)",
                y_label=acc_label,
                x_log=True,
                y_log=True,
            ):
                outputs.append(
                    (
                        f"{scope} `{variant}` — `dL/dp` β sweep",
                        chart_url(url_prefix, filename),
                        kind,
                        d,
                    )
                )
    return outputs


def format_pn_api_summary(results: list[dict], ops: list[OpSpec]) -> str:
    """Compact cross-variant overview for point clouds at default β=-1 (or first β)."""
    pn_recs = [r for r in results if r.get("kind") == "pn"]
    if not pn_recs:
        return ""
    variants = sorted({str(r.get("variant", "auto")) for r in pn_recs})
    if len(variants) < 2 or "auto" not in variants:
        return ""
    op_keys = {o.key for o in ops}
    if not (op_keys & {"gg", "pg"}):
        return ""

    # Use default beta (-1.0) if present, otherwise lowest beta
    betas = sorted({float(r.get("beta", -1.0)) for r in pn_recs})
    ref_beta = -1.0 if -1.0 in betas else betas[0]
    sel = [r for r in pn_recs if float(r.get("beta", -1.0)) == ref_beta]
    if not sel:
        return ""

    lines: list[str] = [f"## Point-cloud adjoint API summary (β = {ref_beta:g})\n"]
    for d in sorted({int(r["d_payload"]) for r in sel}):
        d_recs = [r for r in sel if int(r["d_payload"]) == d]
        meshes = sorted(
            {_mesh_key(r) for r in d_recs},
            key=lambda k: next(r["n_tris"] for r in d_recs if _mesh_key(r) == k),
        )
        if "gg" in op_keys:
            lines.extend(
                [
                    f"### Scalar geometry gradients (`gg`, D = {d})\n",
                    "| Mesh | N | M | `auto` choice | `auto` | `reversed` | `twostage` | `auto` vs `rev` | `auto` `dL/dn` | `auto` `dL/dp` |",
                    "|:--|--:|--:|:--:|--:|--:|--:|--:|--:|--:|",
                ]
            )
            for mk in meshes:
                mrecs = {
                    str(r.get("variant", "auto")): r
                    for r in d_recs
                    if _mesh_key(r) == mk
                }
                sample = next(iter(mrecs.values()))
                name = _mesh_label(sample)
                n_pts, m_q = sample["n_tris"], sample["M_fast"]
                r_auto = mrecs.get("auto")
                r_rev = mrecs.get("reversed")
                r_ts = mrecs.get("twostage")
                choice = f"`{r_auto.get('gg_selected_method', '?')}`" if r_auto else "—"
                t_auto = r_auto.get("gg_fast_ms") if r_auto else None
                t_rev = r_rev.get("gg_fast_ms") if r_rev else None
                t_ts = r_ts.get("gg_fast_ms") if r_ts else None
                vs_rev = _fmt_speedup(t_rev / t_auto) if (t_auto and t_rev) else "—"
                dn_err = (
                    _fmt_err(r_auto["gg_dn_rms_rel"])
                    if (r_auto and "gg_dn_rms_rel" in r_auto)
                    else "—"
                )
                dp_err = (
                    _fmt_err(r_auto["gg_dp_rms_rel"])
                    if (r_auto and "gg_dp_rms_rel" in r_auto)
                    else "—"
                )
                lines.append(
                    f"| `{name}` | {n_pts:,} | {m_q:,} | {choice} | "
                    f"{_fmt_time(t_auto) if t_auto is not None else '—'} | "
                    f"{_fmt_time(t_rev) if t_rev is not None else '—'} | "
                    f"{_fmt_time(t_ts) if t_ts is not None else '—'} | "
                    f"{vs_rev} | {dn_err} | {dp_err} |"
                )
            lines.append("")
        if "pg" in op_keys:
            lines.extend(
                [
                    f"### Payload gradients (`pg`, D = {d})\n",
                    "| Mesh | N | M | `auto` choice | `auto` | `reversed` | `twostage` | `auto` vs `rev` | `auto` Rel. RMS |",
                    "|:--|--:|--:|:--:|--:|--:|--:|--:|--:|",
                ]
            )
            for mk in meshes:
                mrecs = {
                    str(r.get("variant", "auto")): r
                    for r in d_recs
                    if _mesh_key(r) == mk
                }
                sample = next(iter(mrecs.values()))
                name = _mesh_label(sample)
                n_pts, m_q = sample["n_tris"], sample["M_fast"]
                r_auto = mrecs.get("auto")
                r_rev = mrecs.get("reversed")
                r_ts = mrecs.get("twostage")
                choice = f"`{r_auto.get('pg_selected_method', '?')}`" if r_auto else "—"
                t_auto = r_auto.get("pg_fast_ms") if r_auto else None
                t_rev = r_rev.get("pg_fast_ms") if r_rev else None
                t_ts = r_ts.get("pg_fast_ms") if r_ts else None
                vs_rev = _fmt_speedup(t_rev / t_auto) if (t_auto and t_rev) else "—"
                err = (
                    _fmt_err(r_auto["pg_rms_rel"])
                    if (r_auto and "pg_rms_rel" in r_auto)
                    else "—"
                )
                lines.append(
                    f"| `{name}` | {n_pts:,} | {m_q:,} | {choice} | "
                    f"{_fmt_time(t_auto) if t_auto is not None else '—'} | "
                    f"{_fmt_time(t_rev) if t_rev is not None else '—'} | "
                    f"{_fmt_time(t_ts) if t_ts is not None else '—'} | "
                    f"{vs_rev} | {err} |"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def render_markdown(
    results: list[dict],
    env: dict,
    ops: list[OpSpec],
    betas: list[float],
    *,
    target_rel_rms: Optional[float] = None,
    charts_dir: Optional[Path] = None,
    chart_url_prefix: str = "",
    report_mode: str = "full",
) -> str:
    md = ["# winder benchmarks\n", environment_block(env)]

    # ------------------------------------------------------------------
    # All plots first. Joint per (D, kind), aggregated across all meshes.
    # No per-mesh or per-table chart output; numeric per-mesh tables follow.
    # ------------------------------------------------------------------
    if charts_dir is not None:
        charts_dir.mkdir(parents=True, exist_ok=True)
        summary_charts: list[tuple[str, str, str, int]] = []
        if report_mode == "focused-dlp":
            variants = sorted({str(r.get("variant", "default")) for r in results})
            pn_recs = [r for r in results if r.get("kind") == "pn"]
            for d in sorted({int(r["d_payload"]) for r in pn_recs}):
                d_recs = [r for r in pn_recs if int(r["d_payload"]) == d]
                beta_sweep = len({float(r.get("beta", 0.0)) for r in d_recs}) > 1
                summary_charts.extend(
                    render_focused_dlp_charts(
                        d_recs,
                        "pn",
                        d,
                        variants,
                        charts_dir,
                        f"focused-dlp-d{d}-pn",
                        chart_url_prefix,
                        target_rel_rms,
                        beta_sweep,
                        f"D={d} · {KINDS['pn']['label']}",
                    )
                )
            summary_description = (
                "Focused **`dL/dp`** report; only summary charts, per-mesh + per-β tables follow. "
                "**Single equal-error mesh-many bar chart** per D: one vertical bar per method "
                "per mesh at `Rel. RMS ≤ target` (closest / no bar is not counted); runtime in "
                "ms; equal-error uses `_select_at_accuracy`. **β sweep per method**, one chart "
                "per method per D; `Rel. RMS` y vs per-call time x; all meshes + β; scatter "
                "points grouped by mesh. `dL/dp` output `[i,1]` belongs to point-normal "
                "`WindingFieldAdjoint.point_normal_gradients`, which computes `dL/dn` + `dL/dp`; "
                "no output-specific `dL/dp`-only kernel timing is claimed.\n"
            )
        else:
            summary_charts = render_aggregate_charts(
                results,
                ops,
                charts_dir,
                stem_prefix="joint",
                url_prefix=chart_url_prefix,
                target_rel_rms=target_rel_rms,
            )
            summary_description = (
                "All charts are shown first; per-mesh + per-β numeric tables follow. "
                "**Joint plots are per payload dimension D + geometry kind, not per mesh.** "
                "Bars / aggregate values show the **median across meshes**, selecting one recorded "
                "β per mesh + variant + operation. When `target_rel_rms` is set, selection uses "
                "equal accuracy (`Rel. RMS ≤ target`) or closest accuracy; equal-accuracy bars "
                "require target actually reached. Meshes lacking finite data for a rendered "
                "statistic are omitted from that rendering, not counted as zero; tables retain "
                "missing / failed data. Select `--report-mode focused-dlp` for focused "
                "`dL/dp`-capable `point_normal_gradients`, equal-error + β-sweep charts.\n"
            )
        if report_mode not in {"full", "focused-dlp"}:
            raise ValueError(f"Unknown report_mode={report_mode!r}")
        if summary_charts:
            md.append("## Summary charts\n")
            md.append(summary_description)
            current_group: Optional[tuple[int, str]] = None
            for title, url, kind, d in summary_charts:
                group = (d, kind)
                if group != current_group:
                    md.append(f"### D = {d} · {KINDS[kind]['label']}\n")
                    current_group = group
                md.append(f"![{title}]({url})\n")

    # ------------------------------------------------------------------
    # Numeric tables. Per-mesh + per-kind + per-D + per-variant + per-β.
    # ------------------------------------------------------------------
    md.append("## Tables\n")
    api_summary = format_pn_api_summary(results, ops)
    if api_summary:
        md.append(api_summary)

    groups: dict[tuple, list[dict]] = {}
    for r in results:
        variant = str(r.get("variant", "default"))
        key = (r["kind"], r["d_payload"], r["broken"], variant)
        groups.setdefault(key, []).append(r)

    # Group per mesh inside each kind + D + variant section.
    for (kind, d, broken, variant), variant_recs in groups.items():
        title = f"### {KINDS[kind]['label']} · D = {d}" + (
            " · 50% of triangles removed" if broken else ""
        )
        md.append(title + "\n")
        md.append(f"#### Adjoint variant: `{variant}`\n")
        if variant in ADJOINT_VARIANTS:
            md.append(ADJOINT_VARIANTS[variant].description + "\n")

        mesh_groups: dict[str, list[dict]] = {}
        for r in variant_recs:
            mesh_groups.setdefault(_mesh_key(r), []).append(r)
        for mesh_key in sorted(
            mesh_groups, key=lambda m: _mesh_label(mesh_groups[m][0])
        ):
            mesh_recs = mesh_groups[mesh_key]
            mesh_recs.sort(key=lambda r: float(r.get("beta", 0.0)))
            mesh_name = _mesh_label(mesh_recs[0])
            md.append(f"##### `{mesh_name}`\n")
            if len(betas) > 1:
                md.append(
                    "Per-β records; `Summary` across meshes follows per kind + D + variant + β.\n"
                )

            # Original per-mesh detailed records, one per recorded β.
            for r in mesh_recs:
                if len(betas) > 1:
                    md.append(f"###### β = {r['beta']}\n")
                md.append(format_record(r, ops))

            # Keep per-mesh equal accuracy numeric table; no per-mesh plots.
            if len({str(r.get("variant", "default")) for r in results}) > 1:
                # Cross-variant rendering is handled separately below; avoid
                # duplicating it inside each variant section.
                pass

        # Original per-mesh tables above. Kind + D + variant summary across
        # meshes, per β, retained for backwards numeric compatibility.
        for beta in sorted({float(r.get("beta", 0.0)) for r in variant_recs}):
            sel = [r for r in variant_recs if float(r.get("beta", 0.0)) == beta]
            if len(betas) > 1:
                md.append(f"##### Summary at β = {beta}\n")
            md.append(
                "##### Summary\n\n" + format_summary(sel, ops)
                if not len(betas) > 1
                else format_summary(sel, ops) + "\n"
            )

    if len({str(r.get("variant", "default")) for r in results}) > 1:
        md.append("# Cross-variant comparisons at equal accuracy\n")
        cross_groups: dict[tuple, list[dict]] = {}
        for r in results:
            key = (
                _mesh_key(r),
                r["kind"],
                r["d_payload"],
                r["broken"],
            )
            cross_groups.setdefault(key, []).append(r)
        for (mesh_path, kind, d, broken), recs in cross_groups.items():
            mesh_name = Path(mesh_path).name
            title = f"### {mesh_name} · {KINDS[kind]['label']} · D = {d}" + (
                " · 50% of triangles removed" if broken else ""
            )
            md.append(title + "\n")
            md.append(
                format_equal_accuracy_cross_variant(
                    recs,
                    ops,
                    target_rel_rms if target_rel_rms is not None else 1e-2,
                    charts_dir=None,
                )
            )

    md.append(
        "\n---\n\n"
        "**Notes**\n\n"
        "- *Brute* timings are measured on the small query set and extrapolated "
        "linearly in query count; brute force is exactly `O(N·M)`, so the "
        "extrapolation is exact up to constant overhead. Brute-force references "
        "are independent of the adjoint variant.\n"
        "- *Fast* timings are the median end-to-end GPU time of one call, "
        "excluding the one-time setup listed under *One-time setup*.\n"
        "- *RMS err* = `||fast − brute||₂ / √M`. *Rel. RMS* = `RMS err / "
        "RMS(brute)`, i.e. fraction of the reference magnitude. For point clouds, "
        "`dL/dn` (normals) and `dL/dp` (positions) are also reported separately.\n"
        "- `β` is the Barnes–Hut opening criterion: lower β → more "
        "approximation (faster, less accurate), higher β → closer to brute "
        "force. `β = -1` selects calibrated defaults matched across reversed and "
        "two-stage adjoints.\n"
        "- Charts are supplemental SVG renderings of numeric tables. "
        "Cross-variant + joint aggregate charts are shown once per D + kind, "
        "not per mesh. Missing / failed values remain in tables but are omitted "
        "from log-scaled charts; equal-accuracy speed is not inferred at equal β.\n"
        "- Adjoint variants exercise the public Python API (`method='auto'`, "
        "`'reversed'`, `'twostage'`, `WindingField.geometry_gradients`, "
        "`PayloadField.payload_gradients`, `exact_transpose=True`) without "
        "environment variables.\n"
    )
    return "\n".join(md)


# =============================================================================
# Main
# =============================================================================


def collect_environment() -> dict:
    env: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": getattr(torch.version, "cuda", "?"),
        "date": datetime.date.today().isoformat(),
    }
    try:
        from importlib.metadata import version

        env["winder"] = version("winder")
    except Exception:
        env["winder"] = getattr(winder, "__version__", "dev")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env["gpu"] = p.name
        env["sm"] = f"{p.major}{p.minor}"
        env["sm_count"] = p.multi_processor_count
        env["mem_gb"] = round(p.total_memory / 2**30)
    return env


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "mesh_dir", type=Path, nargs="?", help="directory (or single file) with meshes"
    )
    ap.add_argument(
        "--query-mode",
        choices=["grid", "near"],
        default="grid",
        help="query distribution: 'grid' (N^3 lattice) or 'near' (near-surface jittered queries)",
    )
    ap.add_argument(
        "--grid",
        type=int,
        default=128,
        help="fast-path query grid size (128 -> 2M queries)",
    )
    ap.add_argument(
        "--brute-grid",
        type=int,
        default=16,
        help="brute-force grid size (16 -> 4k queries)",
    )
    ap.add_argument(
        "--near-queries",
        type=int,
        default=400_000,
        help="fast-path query count when --query-mode=near",
    )
    ap.add_argument(
        "--brute-near-queries",
        type=int,
        default=4096,
        help="brute-force query count when --query-mode=near",
    )
    ap.add_argument(
        "--break",
        dest="broken",
        action="store_true",
        help="remove 50%% of the triangles",
    )
    ap.add_argument(
        "--geometry",
        nargs="+",
        choices=list(KINDS),
        default=["mesh"],
        help="geometry kinds to benchmark",
    )
    ap.add_argument(
        "--d-payload", type=int, nargs="+", default=[3], help="payload dimensions"
    )
    ap.add_argument(
        "--ops",
        nargs="+",
        choices=list(OP_BY_KEY),
        default=list(OP_BY_KEY),
        help="subset of operations",
    )
    ap.add_argument(
        "--adjoint-variants",
        nargs="+",
        choices=list(ADJOINT_VARIANTS),
        default=None,
        help="run an explicit adjoint comparison; choices: "
        + ", ".join(ADJOINT_VARIANTS),
    )
    ap.add_argument(
        "--beta", type=float, default=-1.0, help="-1 = per-geometry default"
    )
    ap.add_argument("--beta-sweep", type=float, nargs="+", default=None)
    ap.add_argument(
        "--target-rel-rms",
        type=float,
        default=None,
        help="per config: stop the beta sweep once reached",
    )
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--max-depth", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--no-brute", dest="no_brute", action="store_true", help="fast timings only"
    )
    ap.add_argument(
        "--no-setup",
        dest="setup",
        action="store_false",
        help="skip the one-time setup timings",
    )
    ap.add_argument("--json", type=Path, help="also dump the raw results as JSON")
    ap.add_argument(
        "--from-json", type=Path, help="re-render markdown from a previous --json dump"
    )
    ap.add_argument(
        "--charts", action="store_true", help="generate SVG charts + GitHub image links"
    )
    ap.add_argument(
        "--report-mode",
        choices=["full", "focused-dlp"],
        default="full",
        help="full = joint per-D + per-kind summary; focused-dlp = only dL/dp equal-error + β-sweep charts",
    )
    ap.add_argument(
        "--checkpoint",
        action="store_true",
        help="checkpoint + versioned output under --results-root (alias for results-root when set)",
    )
    ap.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="create results/ version directory + checkpoint; render output unless -o is given",
    )
    ap.add_argument(
        "--run-name",
        default="adjoint-comparison",
        help="versioned run directory prefix",
    )
    ap.add_argument(
        "--resume",
        type=Path,
        default=None,
        metavar="VERSION_DIR",
        help="resume a checkpointed version directory; require identical explicit variants + configuration",
    )
    ap.add_argument("-o", "--output", type=Path)
    return ap.parse_args()


def write_output(text: str, output: Optional[Path]) -> None:
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text)
        print(f"\nWrote {output}", file=sys.stderr)
    else:
        print(text)


def render_for_output(
    output: Optional[Path],
    results: list[dict],
    env: dict,
    ops: list[OpSpec],
    betas: list[float],
    target_rel_rms: Optional[float],
    charts_dir: Optional[Path],
    report_mode: str = "full",
) -> None:
    """Render numeric tables + generated charts; chart links are output-relative.

    Preserve an existing hand-written / previously inserted usage + reading
    preamble in a README output, replacing only generated content.
    """
    if output is None:
        write_output(
            render_markdown(
                results,
                env,
                ops,
                betas,
                target_rel_rms=target_rel_rms,
                charts_dir=charts_dir,
                chart_url_prefix="",
                report_mode=report_mode,
            ),
            None,
        )
        return
    if charts_dir is not None:
        chart_url_prefix = os.path.relpath(charts_dir, output.parent).replace(
            os.sep, "/"
        )
    else:
        chart_url_prefix = ""
    rendered = render_markdown(
        results,
        env,
        ops,
        betas,
        target_rel_rms=target_rel_rms,
        charts_dir=charts_dir,
        chart_url_prefix=chart_url_prefix,
        report_mode=report_mode,
    )
    existing_prefix = ""
    if output.exists():
        current = output.read_text()
        marker = "- **GPU:**"
        if "## Using `bench_winder.py`" in current and marker in current:
            existing_prefix = current[: current.index(marker)]
    if existing_prefix:
        rendered = rendered.removeprefix("# winder benchmarks\n\n")
        rendered = existing_prefix + rendered
    write_output(rendered, output)


def main() -> None:
    args = parse_args()

    if args.from_json:
        blob = json.loads(args.from_json.read_text())
        ops = [OP_BY_KEY[k] for k in blob["ops"]]
        output = args.output
        charts_dir = None
        if args.charts:
            if output is None:
                charts_dir = (
                    Path("results") / f"{blob.get('run_name', 'benchmark')}_assets"
                )
            else:
                charts_dir = output.parent / f"{output.stem}_assets"
        render_for_output(
            output,
            blob["results"],
            blob["env"],
            ops,
            blob["betas"],
            blob.get("target_rel_rms"),
            charts_dir,
            report_mode=args.report_mode,
        )
        return

    if args.mesh_dir is None:
        sys.exit("mesh_dir required (or use --from-json)")
    if not torch.cuda.is_available():
        sys.exit("CUDA not available")

    meshes = discover_meshes(args.mesh_dir, args.max_depth)
    if not meshes:
        sys.exit(f"No meshes found under {args.mesh_dir}")

    betas = sorted(set(args.beta_sweep)) if args.beta_sweep else [args.beta]
    ops = [OP_BY_KEY[k] for k in args.ops]
    env = collect_environment()

    requested_variant_names = (
        list(args.adjoint_variants) if args.adjoint_variants else ["auto"]
    )
    variants = [ADJOINT_VARIANTS[name] for name in requested_variant_names]
    variant_names = [v.name for v in variants]

    versioned = (
        args.checkpoint or args.results_root is not None or args.resume is not None
    )
    if versioned:
        if not args.adjoint_variants:
            sys.exit("Checkpointed versioned runs require explicit --adjoint-variants.")
        if len(set(variant_names)) != len(variant_names):
            sys.exit("Duplicate adjoint variants are not allowed.")

    run_config = {
        "format": "winder-bench-v2",
        "mesh_dir": str(args.mesh_dir.resolve()),
        "meshes": [str(p.resolve()) for p in meshes],
        "kinds": sorted(set(args.geometry)),
        "d_payload": sorted(set(args.d_payload)),
        "betas": betas,
        "ops": [o.key for o in ops],
        "query_mode": args.query_mode,
        "grid": args.grid,
        "brute_grid": args.brute_grid,
        "near_queries": args.near_queries,
        "brute_near_queries": args.brute_near_queries,
        "no_brute": args.no_brute,
        "setup": args.setup,
        "warmup": args.warmup,
        "iters": args.iters,
        "seed": args.seed,
        "broken": args.broken,
        "target_rel_rms": args.target_rel_rms,
    }

    version_dir: Optional[Path] = None
    checkpoint_store: Optional[CheckpointStore] = None
    charts_dir: Optional[Path] = None
    output: Optional[Path] = args.output

    if versioned:
        if args.results_root is not None:
            results_root = args.results_root
        elif args.resume is not None:
            results_root = args.resume.parent
        else:
            results_root = Path("scripts/bench/results")
        version_dir, checkpoint_store = prepare_versioned_run(
            results_root,
            args.run_name,
            variant_names,
            run_config,
            args.resume,
        )
        print(f"Versioned run: {version_dir}", file=sys.stderr)
        print(f"Checkpoint:    {checkpoint_store.path}", file=sys.stderr)
        output = args.output if args.output is not None else version_dir / "README.md"
        if args.charts:
            charts_dir = version_dir / "assets"
    elif args.charts:
        if output is None:
            charts_dir = Path("results") / "bench_winder_assets"
        else:
            charts_dir = output.parent / f"{output.stem}_assets"

    print(f"GPU:        {env.get('gpu')}", file=sys.stderr)
    print(f"Meshes:     {len(meshes)} under {args.mesh_dir}", file=sys.stderr)
    print(
        f"Geometry:   {args.geometry}   D: {args.d_payload}   betas: {betas}",
        file=sys.stderr,
    )
    print(f"Variants:   {variant_names}", file=sys.stderr)
    if args.query_mode == "near":
        print(
            f"Queries:    near-surface = {args.near_queries:,} queries", file=sys.stderr
        )
        if not args.no_brute:
            print(
                f"Brute:      near-surface = {args.brute_near_queries:,} queries",
                file=sys.stderr,
            )
    else:
        print(f"Fast grid:  {args.grid}^3 = {args.grid**3:,} queries", file=sys.stderr)
        if not args.no_brute:
            print(
                f"Brute grid: {args.brute_grid}^3 = {args.brute_grid**3:,} queries",
                file=sys.stderr,
            )

    results: list[dict] = []
    for mi, path in enumerate(meshes, 1):
        print(f"\n[{mi}/{len(meshes)}] {path.name}", file=sys.stderr)
        try:
            verts_np, faces_np = load_mesh_as_arrays(path)
            if args.broken:
                faces_np = break_mesh_faces(faces_np, 0.5, args.seed)
            if args.query_mode == "near":
                q_fast = make_near_surface_queries(
                    verts_np, faces_np, args.near_queries, args.seed
                )
                q_brute = (
                    None
                    if args.no_brute
                    else make_near_surface_queries(
                        verts_np, faces_np, args.brute_near_queries, args.seed + 1
                    )
                )
            else:
                q_fast = make_grid(verts_np, args.grid)
                q_brute = (
                    None if args.no_brute else make_grid(verts_np, args.brute_grid)
                )
        except Exception as e:
            print(f"    SKIPPED: {e}", file=sys.stderr)
            continue

        for kind in args.geometry:
            for d in args.d_payload:
                for variant in variants:
                    print(f"    variant: {variant.name}", file=sys.stderr)
                    try:
                        results += benchmark_config(
                            path,
                            verts_np,
                            faces_np,
                            kind,
                            d,
                            betas,
                            args,
                            ops,
                            q_fast,
                            q_brute,
                            variant=variant,
                            checkpoint_store=checkpoint_store,
                        )
                    except Exception as e:
                        print(
                            f"    SKIPPED {kind} D={d} variant={variant.name}: "
                            f"{type(e).__name__}: {e}",
                            file=sys.stderr,
                        )
                        gc.collect()
                        torch.cuda.empty_cache()

    if not results:
        sys.exit("No meshes benchmarked successfully")

    json_blob = {
        "env": env,
        "ops": [o.key for o in ops],
        "betas": betas,
        "variants": variant_names,
        "target_rel_rms": args.target_rel_rms,
        "run_config": run_config if versioned else None,
        "results": results,
    }
    json_text = json.dumps(json_blob, indent=1)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json_text)
        print(f"Wrote {args.json}", file=sys.stderr)
    if version_dir is not None:
        (version_dir / "results.json").write_text(json_text)
        print(f"Wrote {version_dir / 'results.json'}", file=sys.stderr)

    render_for_output(
        output,
        results,
        env,
        ops,
        betas,
        args.target_rel_rms,
        charts_dir,
        report_mode=args.report_mode,
    )

    if versioned and version_dir is not None:
        version_output = version_dir / "README.md"
        render_for_output(
            version_output,
            results,
            env,
            ops,
            betas,
            args.target_rel_rms,
            charts_dir,
            report_mode=args.report_mode,
        )


if __name__ == "__main__":
    main()
