#!/usr/bin/env python3
"""
Benchmark winder on all meshes under a directory. Emits a markdown report.

Usage:
    python bench/bench_meshes.py MESH_DIR [options]

Options:
    --grid N              fast-path query grid size (default: 128 → 2M queries)
    --brute-grid N        brute-force query grid size (default: 16  → 4k queries)
    --break               run on a version with 50% of triangles removed
    --d-payload N         payload dimension (default: 3)
    --beta F              Barnes-Hut beta for the fast path (default: -1 = engine default)
    --beta-sweep F...     run the suite at each beta, emit a table per beta
    --target-rel-rms R    stop beta sweep early once Rel.RMS <= R for all ops
    --max-depth N         directory recursion depth (default: 2)
    --seed N              RNG seed (default: 0)
    --no-brute            skip brute force entirely (fast timings only)
    -o FILE               write markdown to FILE (default: stdout)
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import winder

try:
    import trimesh
except ImportError:
    sys.exit("trimesh required for mesh loading: pip install trimesh")


# =============================================================================
# I/O and geometry helpers
# =============================================================================

MESH_EXTS = {".obj", ".ply", ".stl", ".off", ".glb", ".gltf"}


def discover_meshes(root: Path, max_depth: int):
    found = []

    def _walk(p: Path, d: int):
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

    _walk(root, 0)
    return sorted(found)


def load_mesh_as_arrays(path: Path):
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


def break_mesh_faces(faces: np.ndarray, fraction: float = 0.5, seed: int = 0):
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
        torch.linspace(center[i] - half, center[i] + half, n, dtype=torch.float32)
        for i in range(3)
    ]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    return grid.reshape(-1, 3).contiguous().cuda()


def checkerboard_payload(verts: np.ndarray, faces: np.ndarray, cells: int = 8):
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cents = (v0 + v1 + v2) / 3.0
    bmin, bmax = cents.min(axis=0), cents.max(axis=0)
    span = np.maximum(bmax - bmin, 1e-6)
    idx = ((cents - bmin) / span * cells).astype(np.int32).clip(0, cells - 1)
    parity = (idx[:, 0] + idx[:, 1] + idx[:, 2]) & 1
    payload = np.zeros((len(faces), 3), dtype=np.float32)
    payload[parity == 0] = (0.95, 0.15, 0.15)
    payload[parity == 1] = (0.15, 0.55, 0.95)
    return payload


def mesh_to_point_normal(verts: np.ndarray, faces: np.ndarray):
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cents = ((v0 + v1 + v2) / 3.0).astype(np.float32)
    normals = (0.5 * np.cross(v1 - v0, v2 - v0)).astype(np.float32)
    return cents, normals


# =============================================================================
# Timing / accuracy helpers
# =============================================================================


def timed(fn, warmup: int = 1, iters: int = 3) -> float:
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


def rms_error(fast: torch.Tensor, ref: torch.Tensor):
    """Return (abs_rms, rel_rms). Rel is abs_rms / rms(ref)."""
    diff = fast.float() - ref.float()
    abs_rms = float(torch.sqrt(torch.mean(diff * diff)).item())
    ref_rms = float(torch.sqrt(torch.mean(ref.float() ** 2)).item())
    rel = abs_rms / (ref_rms + 1e-12)
    return abs_rms, rel


def absdiff_scalar(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(abs(float(a.reshape(-1)[0]) - float(b.reshape(-1)[0])))


# =============================================================================
# Benchmark suite
# =============================================================================


def benchmark_mesh(
    path: Path,
    grid_n: int,
    brute_grid_n: int,
    d_payload: int,
    do_brute: bool,
    seed: int,
    broken: bool,
    beta: float,
) -> dict:
    verts_np, faces_np = load_mesh_as_arrays(path)
    if broken:
        faces_np = break_mesh_faces(faces_np, 0.5, seed=seed)
    n_tris = len(faces_np)
    n_verts = len(verts_np)

    stream = torch.cuda.current_stream().cuda_stream
    verts = torch.from_numpy(verts_np).cuda()
    faces = torch.from_numpy(faces_np).cuda()
    payload_np = (
        checkerboard_payload(verts_np, faces_np)
        if d_payload == 3
        else np.random.default_rng(seed)
        .standard_normal((n_tris, d_payload))
        .astype(np.float32)
    )
    payload = torch.from_numpy(payload_np).cuda()

    q_fast = make_grid(verts_np, grid_n)
    q_brute = make_grid(verts_np, brute_grid_n) if do_brute else None
    M_fast = q_fast.shape[0]
    M_brute = q_brute.shape[0] if do_brute else 0
    upscale = (grid_n / brute_grid_n) ** 3 if do_brute else 0.0

    res = {
        "path": str(path),
        "n_tris": n_tris,
        "n_verts": n_verts,
        "grid_n": grid_n,
        "brute_grid_n": brute_grid_n,
        "M_fast": M_fast,
        "M_brute": M_brute,
        "d_payload": d_payload,
        "broken": broken,
        "beta": beta,
    }

    # ---------- 1. Winding number forward ----------
    wn_engine = winder.WindingNumberEngine(verts, faces, stream)
    wn_fast = torch.empty(M_fast, dtype=torch.float32, device="cuda")
    res["wn_fast_ms"] = timed(
        lambda: wn_engine.compute(q_fast, wn_fast, float(beta), stream=stream)
    )

    if do_brute:
        wn_brute_small = torch.empty(M_brute, dtype=torch.float32, device="cuda")
        res["wn_brute_ms"] = timed(
            lambda: winder.brute_force_winding_numbers_mesh(
                verts, faces, q_brute, wn_brute_small, stream=stream
            )
        )
        res["wn_speedup"] = res["wn_brute_ms"] * upscale / res["wn_fast_ms"]

        wn_fast_small = torch.empty(M_brute, dtype=torch.float32, device="cuda")
        wn_engine.compute(q_brute, wn_fast_small, float(beta), stream=stream)
        res["wn_rms"], res["wn_rms_rel"] = rms_error(wn_fast_small, wn_brute_small)

    # ---------- 2. Payload field forward ----------
    pf = winder.PayloadField(verts, faces, payload, stream)
    p_fast = torch.empty(M_fast, d_payload, dtype=torch.float32, device="cuda")
    res["pf_fast_ms"] = timed(
        lambda: pf.compute(q_fast, p_fast, float(beta), stream=stream)
    )

    if do_brute:
        p_brute_small = torch.empty(
            M_brute, d_payload, dtype=torch.float32, device="cuda"
        )
        res["pf_brute_ms"] = timed(
            lambda: winder.brute_force_payload_field_mesh(
                verts, faces, payload, q_brute, p_brute_small, stream=stream
            )
        )
        res["pf_speedup"] = res["pf_brute_ms"] * upscale / res["pf_fast_ms"]

        p_fast_small = torch.empty(
            M_brute, d_payload, dtype=torch.float32, device="cuda"
        )
        pf.compute(q_brute, p_fast_small, float(beta), stream=stream)
        res["pf_rms"], res["pf_rms_rel"] = rms_error(p_fast_small, p_brute_small)

    # ---------- 3. Query gradients (scalar) ----------
    g_scalar = torch.randn(M_fast, device="cuda")
    qg_fast = torch.empty(M_fast, 3, dtype=torch.float32, device="cuda")
    res["qg_fast_ms"] = timed(
        lambda: wn_engine.compute_query_gradients(
            g_scalar, q_fast, qg_fast, float(beta), stream=stream
        )
    )

    if do_brute:
        g_scalar_small = g_scalar[:M_brute].contiguous()
        qg_brute_small = torch.empty(M_brute, 3, dtype=torch.float32, device="cuda")
        res["qg_brute_ms"] = timed(
            lambda: winder.brute_force_winding_numbers_grad_wrt_queries_mesh(
                g_scalar_small, verts, faces, q_brute, qg_brute_small, stream=stream
            )
        )
        res["qg_speedup"] = res["qg_brute_ms"] * upscale / res["qg_fast_ms"]

        qg_fast_small = torch.empty(M_brute, 3, dtype=torch.float32, device="cuda")
        wn_engine.compute_query_gradients(
            g_scalar_small, q_brute, qg_fast_small, float(beta), stream=stream
        )
        res["qg_rms"], res["qg_rms_rel"] = rms_error(qg_fast_small, qg_brute_small)

    # ---------- 4. Query gradients (payload) ----------
    g_payload = torch.randn(M_fast, d_payload, device="cuda")
    qgp_fast = torch.empty(M_fast, 3, dtype=torch.float32, device="cuda")
    res["qgp_fast_ms"] = timed(
        lambda: pf.compute_query_gradients(
            g_payload, q_fast, qgp_fast, float(beta), stream=stream
        )
    )

    if do_brute:
        g_payload_small = g_payload[:M_brute].contiguous()
        qgp_brute_small = torch.empty(M_brute, 3, dtype=torch.float32, device="cuda")
        res["qgp_brute_ms"] = timed(
            lambda: winder.brute_force_payload_field_grad_wrt_queries_mesh(
                g_payload_small,
                verts,
                faces,
                payload,
                q_brute,
                qgp_brute_small,
                stream=stream,
            )
        )
        res["qgp_speedup"] = res["qgp_brute_ms"] * upscale / res["qgp_fast_ms"]

        qgp_fast_small = torch.empty(M_brute, 3, dtype=torch.float32, device="cuda")
        pf.compute_query_gradients(
            g_payload_small, q_brute, qgp_fast_small, float(beta), stream=stream
        )
        res["qgp_rms"], res["qgp_rms_rel"] = rms_error(qgp_fast_small, qgp_brute_small)

    # ---------- 5. Geometry gradients (mesh, scalar) ----------
    # WindingFieldAdjoint is tied to a specific (queries, grad_output) at construction.
    ge = winder.WindingFieldAdjoint(q_fast, g_scalar, stream)
    gg_fast = torch.empty(n_verts, 3, dtype=torch.float32, device="cuda")
    eg_fast = torch.empty(1, dtype=torch.float32, device="cuda")
    res["gg_fast_ms"] = timed(
        lambda: ge.compute_mesh(
            verts, faces, gg_fast, eg_fast, float(beta), stream=stream
        )
    )

    if do_brute:
        ge_small = winder.WindingFieldAdjoint(
            q_brute, g_scalar[:M_brute].contiguous(), stream
        )
        gg_fast_small = torch.empty(n_verts, 3, dtype=torch.float32, device="cuda")
        eg_fast_small = torch.empty(1, dtype=torch.float32, device="cuda")
        ge_small.compute_mesh(
            verts, faces, gg_fast_small, eg_fast_small, float(beta), stream=stream
        )

        gg_brute = torch.empty(n_verts, 3, dtype=torch.float32, device="cuda")
        eg_brute = torch.empty(1, dtype=torch.float32, device="cuda")
        res["gg_brute_ms"] = timed(
            lambda: winder.brute_force_winding_number_grad_wrt_geometry_mesh(
                g_scalar[:M_brute].contiguous(),
                verts,
                faces,
                q_brute,
                gg_brute,
                eg_brute,
                stream=stream,
            )
        )
        res["gg_speedup"] = res["gg_brute_ms"] * upscale / res["gg_fast_ms"]
        res["gg_rms"], res["gg_rms_rel"] = rms_error(gg_fast_small, gg_brute)
        res["gg_egrad_abs"] = absdiff_scalar(eg_fast_small, eg_brute)

    # ---------- 6. Geometry gradients (mesh, payload) ----------
    pgg = winder.PayloadFieldGeometryGradient(q_fast, g_payload, stream)
    pgg_fast = torch.empty(n_verts, 3, dtype=torch.float32, device="cuda")
    peg_fast = torch.empty(1, dtype=torch.float32, device="cuda")
    res["pgg_fast_ms"] = timed(
        lambda: pgg.compute_mesh(
            verts, faces, payload, pgg_fast, peg_fast, float(beta), stream=stream
        )
    )

    if do_brute:
        pgg_small = winder.PayloadFieldGeometryGradient(
            q_brute, g_payload[:M_brute].contiguous(), stream
        )
        pgg_fast_small = torch.empty(n_verts, 3, dtype=torch.float32, device="cuda")
        peg_fast_small = torch.empty(1, dtype=torch.float32, device="cuda")
        pgg_small.compute_mesh(
            verts,
            faces,
            payload,
            pgg_fast_small,
            peg_fast_small,
            float(beta),
            stream=stream,
        )

        pgg_brute = torch.empty(n_verts, 3, dtype=torch.float32, device="cuda")
        peg_brute = torch.empty(1, dtype=torch.float32, device="cuda")
        res["pgg_brute_ms"] = timed(
            lambda: winder.brute_force_payload_field_grad_wrt_geometry_mesh(
                g_payload[:M_brute].contiguous(),
                verts,
                faces,
                payload,
                q_brute,
                pgg_brute,
                peg_brute,
                stream=stream,
            )
        )
        res["pgg_speedup"] = res["pgg_brute_ms"] * upscale / res["pgg_fast_ms"]
        res["pgg_rms"], res["pgg_rms_rel"] = rms_error(pgg_fast_small, pgg_brute)
        res["pgg_egrad_abs"] = absdiff_scalar(peg_fast_small, peg_brute)

    return res


# =============================================================================
# Markdown formatting
# =============================================================================

OP_ROWS = [
    ("wn", "Winding number forward"),
    ("pf", "Payload forward (D={d})"),
    ("qg", "Query grad (scalar)"),
    ("qgp", "Query grad (payload)"),
    ("gg", "Geometry grad (mesh, scalar)"),
    ("pgg", "Geometry grad (mesh, payload)"),
]


def _fmt_time(ms: float) -> str:
    if ms >= 1000:
        return f"{ms / 1000:.2f} s"
    return f"{ms:.2f} ms"


def _fmt_speedup(s: float) -> str:
    if s >= 100:
        return f"**{s:.0f}×**"
    if s >= 10:
        return f"**{s:.1f}×**"
    return f"{s:.2f}×"


def _fmt_err(x: float) -> str:
    if x == 0.0:
        return "0"
    return f"{x:.1e}"


def format_mesh_markdown(r: dict) -> str:
    header = (
        f"#### `{Path(r['path']).name}`\n\n"
        f"- **Triangles:** {r['n_tris']:,}  ·  **Vertices:** {r['n_verts']:,}\n"
        f"- **Fast grid:** {r['grid_n']}³ = {r['M_fast']:,} queries  ·  "
        f"**Payload:** D = {r['d_payload']}  ·  **β = {r['beta']}\n"
    )
    if r["broken"]:
        header += "- **Mesh state:** 50% of triangles removed\n"
    has_brute = "wn_brute_ms" in r
    if has_brute:
        header += (
            f"- **Brute grid:** {r['brute_grid_n']}³ = {r['M_brute']:,} queries "
            f"(timings extrapolated ×{r['M_fast'] // r['M_brute']})\n"
        )
    header += "\n"

    if has_brute:
        tbl = [
            "| Operation | Fast | Brute (extrap.) | Speedup | RMS err | Rel. RMS |",
            "|:--|--:|--:|--:|--:|--:|",
        ]
        for key, label in OP_ROWS:
            label = label.format(d=r["d_payload"])
            fast = r.get(f"{key}_fast_ms")
            brute = r.get(f"{key}_brute_ms")
            sp = r.get(f"{key}_speedup")
            rms_a = r.get(f"{key}_rms")
            rms_r = r.get(f"{key}_rms_rel")
            if fast is None:
                continue
            if brute is None:
                tbl.append(f"| {label} | {_fmt_time(fast)} | — | — | — | — |")
                continue
            extrap = brute * (r["grid_n"] / r["brute_grid_n"]) ** 3
            tbl.append(
                f"| {label} | {_fmt_time(fast)} | {_fmt_time(extrap)} | "
                f"{_fmt_speedup(sp)} | {_fmt_err(rms_a)} | {_fmt_err(rms_r)} |"
            )
        body = "\n".join(tbl) + "\n"
    else:
        body = "\n| Operation | Fast |\n|:--|--:|\n"
        for key, label in OP_ROWS:
            label = label.format(d=r["d_payload"])
            fast = r.get(f"{key}_fast_ms")
            if fast is not None:
                body += f"| {label} | {_fmt_time(fast)} |\n"

    return header + body + "\n"


def format_summary(results: list[dict]) -> str:
    lines = [
        "### Summary",
        "",
        "| Mesh | Tri | Verts | WN speedup | Payload speedup | "
        "Worst Rel. RMS | Total fast |",
        "|:--|--:|--:|--:|--:|--:|--:|",
    ]
    for r in results:
        total = sum(r.get(f"{k}_fast_ms", 0) for k, _ in OP_ROWS)
        wn_sp = r.get("wn_speedup")
        pf_sp = r.get("pf_speedup")
        rel_vals = [
            r.get(f"{k}_rms_rel")
            for k, _ in OP_ROWS
            if r.get(f"{k}_rms_rel") is not None
        ]
        worst = max(rel_vals) if rel_vals else None
        lines.append(
            f"| `{Path(r['path']).name}` | {r['n_tris']:,} | {r['n_verts']:,} | "
            f"{_fmt_speedup(wn_sp) if wn_sp else '—'} | "
            f"{_fmt_speedup(pf_sp) if pf_sp else '—'} | "
            f"{_fmt_err(worst) if worst is not None else '—'} | "
            f"{_fmt_time(total)} |"
        )
    return "\n".join(lines) + "\n"


# =============================================================================
# Main
# =============================================================================


def run_suite(meshes, args, betas) -> list[dict]:
    results = []
    total = len(meshes) * len(betas)
    step = 0
    for path in meshes:
        for beta in betas:
            step += 1
            label = f"[{step}/{total}] {path.name}"
            if len(betas) > 1:
                label += f"  (β={beta})"
            print(label, file=sys.stderr)
            try:
                r = benchmark_mesh(
                    path,
                    args.grid,
                    args.brute_grid,
                    args.d_payload,
                    do_brute=not args.no_brute,
                    seed=args.seed,
                    broken=args.broken,
                    beta=beta,
                )
                results.append(r)
                for k, _ in OP_ROWS:
                    if f"{k}_fast_ms" in r:
                        line = f"    {k:4s} fast={r[f'{k}_fast_ms']:9.2f} ms"
                        if f"{k}_speedup" in r:
                            line += f"  speedup={r[f'{k}_speedup']:7.1f}×"
                        if f"{k}_rms_rel" in r:
                            line += f"  rel_rms={r[f'{k}_rms_rel']:.2e}"
                        print(line, file=sys.stderr)
            except Exception as e:
                print(f"    SKIPPED: {e}", file=sys.stderr)

        if args.target_rel_rms is not None and len(betas) > 1 and results:
            rel_vals = [
                r.get(f"{k}_rms_rel")
                for k, _ in OP_ROWS
                if r.get(f"{k}_rms_rel") is not None
            ]
            if rel_vals and max(rel_vals) <= args.target_rel_rms:
                print(
                    f"    Target rel. RMS {args.target_rel_rms} reached — stopping.",
                    file=sys.stderr,
                )
                break

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh_dir", type=Path)
    ap.add_argument("--grid", type=int, default=128)
    ap.add_argument("--brute-grid", type=int, default=16)
    ap.add_argument("--break", dest="broken", action="store_true")
    ap.add_argument("--d-payload", type=int, default=4)
    ap.add_argument("--beta", type=float, default=-1.0)
    ap.add_argument("--beta-sweep", type=float, nargs="+", default=None)
    ap.add_argument("--target-rel-rms", type=float, default=None)
    ap.add_argument("--max-depth", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-brute", dest="no_brute", action="store_true")
    ap.add_argument("-o", "--output", type=Path)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA not available")

    meshes = discover_meshes(args.mesh_dir, args.max_depth)
    if not meshes:
        sys.exit(f"No meshes found under {args.mesh_dir}")

    betas = args.beta_sweep if args.beta_sweep else [args.beta]

    print(f"Found {len(meshes)} mesh(es) under {args.mesh_dir}", file=sys.stderr)
    print(f"Fast grid:  {args.grid}³ = {args.grid**3:,} queries", file=sys.stderr)
    if not args.no_brute:
        print(
            f"Brute grid: {args.brute_grid}³ = {args.brute_grid**3:,} queries",
            file=sys.stderr,
        )
    print(f"Payload D:  {args.d_payload}", file=sys.stderr)
    print(f"Broken:     {args.broken}", file=sys.stderr)
    print(f"Betas:      {betas}", file=sys.stderr)

    results = run_suite(meshes, args, betas)
    if not results:
        sys.exit("No meshes benchmarked successfully")

    md = ["# winder benchmarks\n"]
    if len(betas) > 1:
        for beta in betas:
            md.append(f"## β = {beta}\n")
            for r in results:
                if r["beta"] == beta:
                    md.append(format_mesh_markdown(r))
    else:
        for r in results:
            md.append(format_mesh_markdown(r))
    md.append(format_summary(results))
    md.append(
        "\n---\n\n"
        "**Notes**\n\n"
        "- *Brute* timings are measured on the small grid and extrapolated "
        "linearly in query count; brute force is exactly `O(N·M)`, so the "
        "extrapolation is exact up to constant overhead.\n"
        "- *RMS err* = `||fast − brute||₂ / √M`. *Rel. RMS* = `RMS err / "
        "RMS(brute)`, i.e. fraction of the reference magnitude.\n"
        "- `β` is the Barnes–Hut opening criterion. Lower β → more "
        "approximation (faster, less accurate); higher β → closer to brute "
        "(slower, more accurate). Engine default is 2.0 for triangles, 2.3 "
        "for point clouds; `--beta-sweep` exposes the tradeoff curve.\n"
    )
    text = "\n".join(md)

    if args.output:
        args.output.write_text(text)
        print(f"\nWrote {args.output}", file=sys.stderr)
    else:
        print(text)


if __name__ == "__main__":
    main()
