#!/usr/bin/env python3
"""
Benchmark the whole winder module on every mesh in a directory and emit a
paste-ready markdown report.

For every (mesh, geometry kind, payload dimension D, beta) it measures

    forward          WindingField.compute            PayloadField.compute
    d/d queries      WindingField.query_gradients    PayloadField.query_gradients
    d/d geometry     WindingFieldAdjoint.*_gradients PayloadFieldAdjoint.*_gradients
    d/d payload      PayloadFieldAdjoint.payload_gradients_*

against the matching brute-force reference (timed on a small grid and
extrapolated, accuracy compared on that small grid), plus the one-time setup
cost (BVH build / query-BVH build).

Geometry kinds (--geometry):
    mesh   shared-vertex triangle mesh      (vertices + triangle_indices)
    soup   explicit triangle soup           (N, 3, 3)
    pn     oriented point cloud             (one area-weighted surfel per triangle)

Usage:
    python bench/bench_winder.py MESH_DIR [options]
    python bench/bench_winder.py --from-json bench/run.json -o bench/run.md

Examples:
    # what the README uses (mesh only, D=3)
    python bench/bench_winder.py meshes/ -o bench/d3.md --json bench/d3.json
    # all geometry kinds, several payload sizes
    python bench/bench_winder.py meshes/ --geometry mesh soup pn --d-payload 3 32
    # accuracy-vs-speed curve, stop per mesh once 0.1 % relative RMS is reached
    python bench/bench_winder.py meshes/ --beta-sweep 1.5 2.0 2.5 3.0 --target-rel-rms 1e-3
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import platform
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
        torch.linspace(float(center[i] - half), float(center[i] + half), n, dtype=torch.float32)
        for i in range(3)
    ]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    return grid.reshape(-1, 3).contiguous().cuda()


def checkerboard_payload(verts: np.ndarray, faces: np.ndarray, cells: int = 8) -> np.ndarray:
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


def mesh_to_point_normal(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One surfel per triangle: centroid + area-scaled normal."""
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cents = ((v0 + v1 + v2) / 3.0).astype(np.float32)
    normals = (0.5 * np.cross(v1 - v0, v2 - v0)).astype(np.float32)
    return np.ascontiguousarray(cents), np.ascontiguousarray(normals)


def make_payload(verts: np.ndarray, faces: np.ndarray, d: int, seed: int) -> torch.Tensor:
    if d == 3:
        arr = checkerboard_payload(verts, faces)
    else:
        arr = np.random.default_rng(seed).standard_normal((len(faces), d)).astype(np.float32)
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


def timed_cold(make: Callable[[], Any], first_call: Optional[Callable[[Any], None]], repeats: int = 3) -> float:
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
    b = Bound(lambda: ctx.wn.compute(qs.q, out, ctx.beta, stream=ctx.stream), out)
    if with_brute:
        bout = _empty(M)
        b.brute_out = bout
        b.brute = lambda: brute("winding_numbers", geo)(*geo.args, qs.q, bout, stream=ctx.stream)
    return b


def op_pf(ctx: Ctx, qs: QuerySet, with_brute: bool) -> Bound:
    M, geo = qs.q.shape[0], ctx.geo
    out = _empty(M, ctx.d)
    b = Bound(lambda: ctx.pf.compute(qs.q, out, ctx.beta, stream=ctx.stream), out)
    if with_brute:
        bout = _empty(M, ctx.d)
        b.brute_out = bout
        b.brute = lambda: brute("payload_field", geo)(
            *geo.args, ctx.payload, qs.q, bout, stream=ctx.stream
        )
    return b


def op_qg(ctx: Ctx, qs: QuerySet, with_brute: bool) -> Bound:
    M, geo = qs.q.shape[0], ctx.geo
    out = _empty(M, 3)
    b = Bound(
        lambda: ctx.wn.query_gradients(qs.g_s, qs.q, out, ctx.beta, stream=ctx.stream), out
    )
    if with_brute:
        bout = _empty(M, 3)
        b.brute_out = bout
        b.brute = lambda: brute("winding_numbers_grad_wrt_queries", geo)(
            qs.g_s, *geo.args, qs.q, bout, stream=ctx.stream
        )
    return b


def op_qgp(ctx: Ctx, qs: QuerySet, with_brute: bool) -> Bound:
    M, geo = qs.q.shape[0], ctx.geo
    out = _empty(M, 3)
    b = Bound(
        lambda: ctx.pf.query_gradients(qs.g_p, qs.q, out, ctx.beta, stream=ctx.stream), out
    )
    if with_brute:
        bout = _empty(M, 3)
        b.brute_out = bout
        b.brute = lambda: brute("payload_field_grad_wrt_queries", geo)(
            qs.g_p, *geo.args, ctx.payload, qs.q, bout, stream=ctx.stream
        )
    return b


def op_gg(ctx: Ctx, qs: QuerySet, with_brute: bool) -> Bound:
    geo = ctx.geo
    adj = _winding_adjoint(ctx, qs)
    method = getattr(adj, KINDS[geo.kind]["adj"])
    out, eg = _empty(*geo.grad_shape), _empty(1)
    b = Bound(
        lambda: method(*geo.args, out, eg, ctx.beta, stream=ctx.stream), out, fast_eps=eg
    )
    if with_brute:
        bout, beg = _empty(*geo.grad_shape), _empty(1)
        b.brute_out, b.brute_eps = bout, beg
        b.brute = lambda: brute("winding_number_grad_wrt_geometry", geo)(
            qs.g_s, *geo.args, qs.q, bout, beg, stream=ctx.stream
        )
    return b


def op_pgg(ctx: Ctx, qs: QuerySet, with_brute: bool) -> Bound:
    geo = ctx.geo
    adj = _payload_adjoint(ctx, qs)
    method = getattr(adj, KINDS[geo.kind]["adj"])
    out, eg = _empty(*geo.grad_shape), _empty(1)
    b = Bound(
        lambda: method(*geo.args, ctx.payload, out, eg, ctx.beta, stream=ctx.stream),
        out,
        fast_eps=eg,
    )
    if with_brute:
        bout, beg = _empty(*geo.grad_shape), _empty(1)
        b.brute_out, b.brute_eps = bout, beg
        b.brute = lambda: brute("payload_field_grad_wrt_geometry", geo)(
            qs.g_p, *geo.args, ctx.payload, qs.q, bout, beg, stream=ctx.stream
        )
    return b


def op_pg(ctx: Ctx, qs: QuerySet, with_brute: bool) -> Bound:
    geo = ctx.geo
    adj = _payload_adjoint(ctx, qs)
    method = getattr(adj, KINDS[geo.kind]["pgrad"])
    out = _empty(geo.n_prim, ctx.d)
    b = Bound(lambda: method(*geo.args, out, ctx.beta, stream=ctx.stream), out)
    if with_brute:
        bout = _empty(geo.n_prim, ctx.d)
        b.brute_out = bout
        b.brute = lambda: brute("payload_field_grad_wrt_payload", geo)(
            qs.g_p, *geo.args, qs.q, bout, stream=ctx.stream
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

    if keys & {"wn", "qg"}:
        out["setup_wn_ms"] = timed_cold(lambda: winder.WindingField(*geo.args, stream), None)
    if keys & {"pf", "qgp"}:
        out["setup_pf_ms"] = timed_cold(
            lambda: winder.PayloadField(*geo.args, ctx.payload, stream), None
        )
    if "gg" in keys:
        o, eg = _empty(*geo.grad_shape), _empty(1)
        meth = KINDS[geo.kind]["adj"]
        out["setup_gg_ms"] = timed_cold(
            lambda: winder.WindingFieldAdjoint(qs.q, qs.g_s, stream),
            lambda a: getattr(a, meth)(*geo.args, o, eg, ctx.beta, stream=stream),
        )
    if keys & {"pgg", "pg"}:
        o, eg = _empty(*geo.grad_shape), _empty(1)
        meth = KINDS[geo.kind]["adj"]
        out["setup_pgg_ms"] = timed_cold(
            lambda: winder.PayloadFieldAdjoint(qs.q, qs.g_p, stream),
            lambda a: getattr(a, meth)(*geo.args, ctx.payload, o, eg, ctx.beta, stream=stream),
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
) -> list[dict]:
    stream = torch.cuda.current_stream().cuda_stream
    do_brute = q_brute is not None
    n_tris, n_verts = len(faces_np), len(verts_np)
    M_fast = q_fast.shape[0]
    M_brute = q_brute.shape[0] if do_brute else 0
    upscale = (args.grid / args.brute_grid) ** 3 if do_brute else 0.0

    torch.manual_seed(args.seed)
    geo = make_geo(kind, verts_np, faces_np)
    payload = make_payload(verts_np, faces_np, d, args.seed)
    qs_fast = make_query_set(q_fast, d, args.seed)
    qs_small = make_query_set(q_brute, d, args.seed + 1) if do_brute else None

    ctx = Ctx(
        geo=geo,
        payload=payload,
        d=d,
        stream=stream,
        beta=betas[0],
        wn=winder.WindingField(*geo.args, stream),
        pf=winder.PayloadField(*geo.args, payload, stream),
    )

    base = {
        "path": str(path),
        "kind": kind,
        "n_tris": n_tris,
        "n_verts": n_verts,
        "grid_n": args.grid,
        "brute_grid_n": args.brute_grid,
        "M_fast": M_fast,
        "M_brute": M_brute,
        "d_payload": d,
        "broken": args.broken,
    }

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

    # ---- sweep betas ----
    records = []
    for bi, beta in enumerate(betas):
        ctx.beta = float(beta)
        r = dict(base, beta=beta, beta_index=bi)
        if bi == 0:
            r.update(setup)
        for key, msg in errors.items():
            r[f"{key}_error"] = msg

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
                    r[f"{op.key}_speedup"] = brute_ms[op.key] * upscale / r[f"{op.key}_fast_ms"]
                    r[f"{op.key}_rms"], r[f"{op.key}_rms_rel"] = rms_error(
                        small.fast_out, small.brute_out
                    )
                    if small.fast_eps is not None:
                        r[f"{op.key}_egrad_abs"] = absdiff_scalar(small.fast_eps, small.brute_eps)
            except Exception as e:
                r[f"{op.key}_error"] = f"{type(e).__name__}: {e}"
                print(f"    {op.key}: FAILED ({r[f'{op.key}_error']})", file=sys.stderr)

        records.append(r)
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


def worst_rel_rms(r: dict, ops: list[OpSpec]) -> Optional[float]:
    vals = [r[f"{o.key}_rms_rel"] for o in ops if f"{o.key}_rms_rel" in r]
    return max(vals) if vals else None


def print_record(r: dict, ops: list[OpSpec]) -> None:
    print(f"  [{r['kind']} D={r['d_payload']} beta={r['beta']}]", file=sys.stderr)
    for o in ops:
        if f"{o.key}_fast_ms" not in r:
            continue
        line = f"    {o.key:4s} fast={r[f'{o.key}_fast_ms']:9.2f} ms"
        if f"{o.key}_speedup" in r:
            line += f"  speedup={r[f'{o.key}_speedup']:9.1f}x"
        if f"{o.key}_rms_rel" in r:
            line += f"  rel_rms={r[f'{o.key}_rms_rel']:.2e}"
        print(line, file=sys.stderr)


# =============================================================================
# Markdown formatting
# =============================================================================


def _fmt_time(ms: float) -> str:
    return f"{ms / 1000:.2f} s" if ms >= 1000 else f"{ms:.2f} ms"


def _fmt_speedup(s: float) -> str:
    if s >= 100:
        return f"**{s:,.0f}×**"
    if s >= 10:
        return f"**{s:.1f}×**"
    return f"{s:.2f}×"


def _fmt_err(x: float) -> str:
    return "0" if x == 0.0 else f"{x:.1e}"


SETUP_ROWS = [
    ("setup_wn_ms", "`WindingField` (BVH build)"),
    ("setup_pf_ms", "`PayloadField` (BVH build)"),
    ("setup_gg_ms", "`WindingFieldAdjoint` (query-BVH build + first call)"),
    ("setup_pgg_ms", "`PayloadFieldAdjoint` (query-BVH build + first call)"),
]


def format_record(r: dict, ops: list[OpSpec]) -> str:
    d = r["d_payload"]
    header = (
        f"#### `{Path(r['path']).name}`\n\n"
        f"- **Triangles:** {r['n_tris']:,}  ·  **Vertices:** {r['n_verts']:,}\n"
        f"- **Fast grid:** {r['grid_n']}³ = {r['M_fast']:,} queries  ·  "
        f"**Payload:** D = {d}  ·  **β** = {r['beta']}\n"
    )
    if r["broken"]:
        header += "- **Mesh state:** 50% of triangles removed\n"
    has_brute = any(f"{o.key}_brute_ms" in r for o in ops)
    if has_brute:
        header += (
            f"- **Brute grid:** {r['brute_grid_n']}³ = {r['M_brute']:,} queries "
            f"(timings extrapolated ×{r['M_fast'] // r['M_brute']})\n"
        )
    header += "\n"

    scale = (r["grid_n"] / r["brute_grid_n"]) ** 3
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
        body = "\n".join(rows) + "\n"
    else:
        rows = ["| Operation | Fast |", "|:--|--:|"]
        for o in ops:
            fast = r.get(f"{o.key}_fast_ms")
            rows.append(f"| {o.label.format(d=d)} | {_fmt_time(fast) if fast else 'failed'} |")
        body = "\n".join(rows) + "\n"

    setup_rows = [(lbl, r[k]) for k, lbl in SETUP_ROWS if k in r]
    if setup_rows:
        body += "\n| One-time setup | Time |\n|:--|--:|\n"
        for lbl, ms in setup_rows:
            body += f"| {lbl} | {_fmt_time(ms)} |\n"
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


def environment_block(env: dict) -> str:
    lines = ["- **GPU:** " + env.get("gpu", "?")]
    if "sm" in env:
        lines[0] += f" (sm_{env['sm']}, {env.get('sm_count', '?')} SMs, {env.get('mem_gb', '?')} GB)"
    lines.append(
        f"- **Software:** winder {env.get('winder', '?')} · torch {env.get('torch', '?')} "
        f"(CUDA {env.get('cuda', '?')}) · Python {env.get('python', '?')}"
    )
    if "date" in env:
        lines.append(f"- **Date:** {env['date']}")
    return "\n".join(lines) + "\n"


def render_markdown(results: list[dict], env: dict, ops: list[OpSpec], betas: list[float]) -> str:
    md = ["# winder benchmarks\n", environment_block(env)]

    # one section per (kind, D); inside, one block per beta when sweeping
    groups: dict[tuple, list[dict]] = {}
    for r in results:
        groups.setdefault((r["kind"], r["d_payload"], r["broken"]), []).append(r)

    for (kind, d, broken), recs in groups.items():
        title = f"## {KINDS[kind]['label']} · D = {d}" + (" · 50% of triangles removed" if broken else "")
        md.append(title + "\n")
        for beta in sorted({r["beta"] for r in recs}):
            sel = [r for r in recs if r["beta"] == beta]
            if len(betas) > 1:
                md.append(f"### β = {beta}\n")
            for r in sel:
                md.append(format_record(r, ops))
            md.append("### Summary\n\n" + format_summary(sel, ops))

    md.append(
        "\n---\n\n"
        "**Notes**\n\n"
        "- *Brute* timings are measured on the small grid and extrapolated "
        "linearly in query count; brute force is exactly `O(N·M)`, so the "
        "extrapolation is exact up to constant overhead.\n"
        "- *Fast* timings are the median end-to-end GPU time of one call, "
        "excluding the one-time setup listed under *One-time setup*.\n"
        "- *RMS err* = `||fast − brute||₂ / √M`. *Rel. RMS* = `RMS err / "
        "RMS(brute)`, i.e. fraction of the reference magnitude.\n"
        "- `β` is the Barnes–Hut opening criterion: lower β → more "
        "approximation (faster, less accurate), higher β → closer to brute "
        "force. `β = -1` selects the per-geometry default.\n"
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh_dir", type=Path, nargs="?", help="directory (or single file) with meshes")
    ap.add_argument("--grid", type=int, default=128, help="fast-path query grid size (128 -> 2M queries)")
    ap.add_argument("--brute-grid", type=int, default=16, help="brute-force grid size (16 -> 4k queries)")
    ap.add_argument("--break", dest="broken", action="store_true", help="remove 50%% of the triangles")
    ap.add_argument("--geometry", nargs="+", choices=list(KINDS), default=["mesh"], help="geometry kinds to benchmark")
    ap.add_argument("--d-payload", type=int, nargs="+", default=[3], help="payload dimensions")
    ap.add_argument("--ops", nargs="+", choices=list(OP_BY_KEY), default=list(OP_BY_KEY), help="subset of operations")
    ap.add_argument("--beta", type=float, default=-1.0, help="-1 = per-geometry default")
    ap.add_argument("--beta-sweep", type=float, nargs="+", default=None)
    ap.add_argument("--target-rel-rms", type=float, default=None, help="per config: stop the beta sweep once reached")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--max-depth", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-brute", dest="no_brute", action="store_true", help="fast timings only")
    ap.add_argument("--no-setup", dest="setup", action="store_false", help="skip the one-time setup timings")
    ap.add_argument("--json", type=Path, help="also dump the raw results as JSON")
    ap.add_argument("--from-json", type=Path, help="re-render markdown from a previous --json dump")
    ap.add_argument("-o", "--output", type=Path)
    return ap.parse_args()


def write_output(text: str, output: Optional[Path]) -> None:
    if output:
        output.write_text(text)
        print(f"\nWrote {output}", file=sys.stderr)
    else:
        print(text)


def main() -> None:
    args = parse_args()

    if args.from_json:
        blob = json.loads(args.from_json.read_text())
        ops = [OP_BY_KEY[k] for k in blob["ops"]]
        write_output(render_markdown(blob["results"], blob["env"], ops, blob["betas"]), args.output)
        return

    if args.mesh_dir is None:
        sys.exit("mesh_dir required (or use --from-json)")
    if not torch.cuda.is_available():
        sys.exit("CUDA not available")

    meshes = discover_meshes(args.mesh_dir, args.max_depth)
    if not meshes:
        sys.exit(f"No meshes found under {args.mesh_dir}")

    betas = sorted(args.beta_sweep) if args.beta_sweep else [args.beta]
    ops = [OP_BY_KEY[k] for k in args.ops]
    env = collect_environment()

    print(f"GPU:        {env.get('gpu')}", file=sys.stderr)
    print(f"Meshes:     {len(meshes)} under {args.mesh_dir}", file=sys.stderr)
    print(f"Geometry:   {args.geometry}   D: {args.d_payload}   betas: {betas}", file=sys.stderr)
    print(f"Fast grid:  {args.grid}^3 = {args.grid**3:,} queries", file=sys.stderr)
    if not args.no_brute:
        print(f"Brute grid: {args.brute_grid}^3 = {args.brute_grid**3:,} queries", file=sys.stderr)

    results: list[dict] = []
    for mi, path in enumerate(meshes, 1):
        print(f"\n[{mi}/{len(meshes)}] {path.name}", file=sys.stderr)
        try:
            verts_np, faces_np = load_mesh_as_arrays(path)
            if args.broken:
                faces_np = break_mesh_faces(faces_np, 0.5, args.seed)
            q_fast = make_grid(verts_np, args.grid)
            q_brute = None if args.no_brute else make_grid(verts_np, args.brute_grid)
        except Exception as e:
            print(f"    SKIPPED: {e}", file=sys.stderr)
            continue

        for kind in args.geometry:
            for d in args.d_payload:
                try:
                    results += benchmark_config(
                        path, verts_np, faces_np, kind, d, betas, args, ops, q_fast, q_brute
                    )
                except Exception as e:
                    print(f"    SKIPPED {kind} D={d}: {type(e).__name__}: {e}", file=sys.stderr)
                    gc.collect()
                    torch.cuda.empty_cache()

    if not results:
        sys.exit("No meshes benchmarked successfully")

    if args.json:
        args.json.write_text(
            json.dumps(
                {"env": env, "ops": [o.key for o in ops], "betas": betas, "results": results},
                indent=1,
            )
        )
        print(f"Wrote {args.json}", file=sys.stderr)
    write_output(render_markdown(results, env, ops, betas), args.output)


if __name__ == "__main__":
    main()
