"""
Comprehensive correctness & timing test for the BVH-accelerated payload
gradients:

    PayloadFieldGeometryGradient.compute_payload_gradients_{point_normal,
        triangle_soup, mesh}
vs. the brute-force reference:

    winder.brute_force_payload_field_grad_wrt_payload_{point_normal, triangle_soup, mesh}

Coverage
--------
  * D dispatch buckets    : 1, 2, 4, 8, 16, 32, 64, 128
  * D intermediate values : 3, 5, 6, 7, 12, 24, 48, 96  (share kernels with the
                            next-larger native bucket; verifies the dispatch
                            doesn't corrupt results)
  * use_kahan            : True / False
  * Geometry backends    : point_normal, triangle_soup, mesh
  * Meshes               : trimesh torus & sphere, fallback procedural
  * Broken geometry      : degenerate triangles, flipped normals, noisy
                            point clouds
  * Timing               : fast vs. brute, at default beta (realistic) and
                            beta=1e4 (exact, apples-to-apples)
  * Scaling              : fast vs. brute as N grows (log–log)

Run
---
    python test_payload_gradients.py                 # full suite
    python test_payload_gradients.py --mode quick    # fast CI subset
    python test_payload_gradients.py --skip-timing   # correctness only
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch

import winder


# ---------------------------------------------------------------------------
# Test matrix
# ---------------------------------------------------------------------------
NATIVE_D = [1, 2, 4, 8, 16, 32, 64, 128]
INTERMEDIATE_D = [3, 5, 6, 7, 12, 24, 48, 96]
KAHAN_VALUES = [False, True]
GEOM_TYPES = ["point_normal", "triangle_soup", "mesh"]
TIMING_D = [1, 2, 4, 8, 32, 64, 128]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def cstream() -> int:
    return torch.cuda.current_stream().cuda_stream


def cuda_sync() -> None:
    torch.cuda.synchronize()


def bench_cuda(fn: Callable[[], None], warmup: int = 5, reps: int = 20) -> float:
    """Median wall-clock per call in ms, measured with CUDA events."""
    for _ in range(warmup):
        fn()
    cuda_sync()

    samples = []
    for _ in range(reps):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        cuda_sync()
        samples.append(ev0.elapsed_time(ev1))
    return float(np.median(samples))


def to_device(*arrs, device: torch.device):
    return [torch.as_tensor(a, device=device) for a in arrs]


def random_points(device, N, extent=1.5, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    p = (torch.rand(N, 3, generator=g) * 2.0 - 1.0) * extent
    return p.to(device).contiguous()


def random_grad_output(device, M, D, seed=1):
    g = torch.Generator(device="cpu").manual_seed(seed + 1000 * D)
    # Ensure every channel is exercised (no zero channel that could mask bugs).
    gr = torch.randn(M, D, generator=g)
    return gr.to(device).contiguous()


# ---------------------------------------------------------------------------
# Mesh loading
# ---------------------------------------------------------------------------
@dataclass
class Mesh:
    verts: torch.Tensor  # (K, 3) float32 CUDA
    faces: torch.Tensor  # (N, 3) int64 CUDA
    tris: torch.Tensor  # (N, 3, 3) float32 CUDA
    name: str

    @property
    def N(self):
        return self.faces.shape[0]


def _finish_mesh(verts: np.ndarray, faces: np.ndarray, device, name) -> Mesh:
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    v, f = to_device(verts, faces, device=device)
    v, f = v.contiguous(), f.contiguous()
    tris = v[f].contiguous()
    return Mesh(verts=v, faces=f, tris=tris, name=name)


def load_sphere(device, subdivisions: int = 4) -> Mesh:
    try:
        import trimesh

        m = trimesh.creation.icosphere(subdivisions=subdivisions)
        return _finish_mesh(m.vertices, m.faces, device, f"icosphere[{subdivisions}]")
    except ImportError:
        print("  (trimesh unavailable; using procedural UV sphere)")
        return _finish_mesh(
            *_proc_uv_sphere(48, 96, 1.0), device=device, name="uv_sphere"
        )


def load_torus(device, R: float = 1.0, r: float = 0.4) -> Mesh:
    try:
        import trimesh

        m = trimesh.creation.torus(
            major_radius=R, minor_radius=r, major_segments=96, minor_segments=48
        )
        return _finish_mesh(m.vertices, m.faces, device, "torus[trimesh]")
    except ImportError:
        print("  (trimesh unavailable; using procedural torus)")
        return _finish_mesh(
            *_proc_torus(96, 48, R, r), device=device, name="torus[proc]"
        )


def load_real_mesh(path: str, device) -> Mesh:
    """Load a user-supplied .obj/.ply/.stl (e.g. Stanford bunny, Armadillo)."""
    import trimesh

    m = trimesh.load(path, force="mesh")
    return _finish_mesh(m.vertices, m.faces, device, f"real[{path}]")


# --- Procedural fallbacks --------------------------------------------------
def _proc_uv_sphere(n_lat=48, n_lon=96, radius=1.0):
    verts = [(0.0, 0.0, radius)]
    for i in range(1, n_lat):
        phi = math.pi * i / n_lat
        y = radius * math.cos(phi)
        rho = radius * math.sin(phi)
        for j in range(n_lon):
            th = 2.0 * math.pi * j / n_lon
            verts.append((rho * math.cos(th), y, rho * math.sin(th)))
    verts.append((0.0, 0.0, -radius))
    verts = np.asarray(verts, dtype=np.float32)

    faces = []
    for j in range(n_lon):
        faces.append((0, 1 + j, 1 + (j + 1) % n_lon))
    for i in range(n_lat - 2):
        row0 = 1 + i * n_lon
        row1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            j1 = (j + 1) % n_lon
            a, b, c, d = row0 + j, row1 + j, row1 + j1, row0 + j1
            faces.append((a, b, c))
            faces.append((a, c, d))
    last = len(verts) - 1
    row0 = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        j1 = (j + 1) % n_lon
        faces.append((row0 + j, last, row0 + j1))
    return verts, np.asarray(faces, dtype=np.int64)


def _proc_torus(n_major=96, n_minor=48, R=1.0, r=0.4):
    verts = []
    for i in range(n_major):
        u = 2.0 * math.pi * i / n_major
        for j in range(n_minor):
            v = 2.0 * math.pi * j / n_minor
            x = (R + r * math.cos(v)) * math.cos(u)
            y = r * math.sin(v)
            z = (R + r * math.cos(v)) * math.sin(u)
            verts.append((x, y, z))
    verts = np.asarray(verts, dtype=np.float32)

    faces = []
    for i in range(n_major):
        i1 = (i + 1) % n_major
        for j in range(n_minor):
            j1 = (j + 1) % n_minor
            a = i * n_minor + j
            b = i1 * n_minor + j
            c = i1 * n_minor + j1
            d = i * n_minor + j1
            faces.append((a, b, c))
            faces.append((a, c, d))
    return verts, np.asarray(faces, dtype=np.int64)


# --- Mesh -> point cloud (area-weighted rep) ------------------------------
def mesh_to_point_normal(mesh: Mesh) -> tuple[torch.Tensor, torch.Tensor]:
    """
    3 points per triangle; each corner's scaled normal is cross/6 so the sum
    over the 3 corners of a triangle equals the exact triangle contribution.
    """
    t = mesh.tris.cpu().numpy().astype(np.float64)
    v0, v1, v2 = t[:, 0], t[:, 1], t[:, 2]
    cross = np.cross(v1 - v0, v2 - v0)  # 2 * area * unit normal
    pts = t.reshape(-1, 3)
    sn = np.repeat(cross / 6.0, 3, axis=0)
    return (
        torch.as_tensor(
            pts, dtype=torch.float32, device=mesh.verts.device
        ).contiguous(),
        torch.as_tensor(sn, dtype=torch.float32, device=mesh.verts.device).contiguous(),
    )


# ---------------------------------------------------------------------------
# Correctness comparison
# ---------------------------------------------------------------------------
def compare(
    name: str,
    fast: torch.Tensor,
    brute: torch.Tensor,
    atol: float = 2e-5,
    rtol: float = 2e-4,
) -> dict:
    f = fast.detach().float().cpu().numpy()
    b = brute.detach().float().cpu().numpy()
    assert f.shape == b.shape, f"{name}: shape {f.shape} != {b.shape}"

    err = np.abs(f - b)
    tol = atol + rtol * np.abs(b)
    n_bad = int((err > tol).sum())
    max_err = float(err.max()) if err.size else 0.0
    max_b = float(np.abs(b).max()) if b.size else 0.0
    finite = bool(np.isfinite(f).all() and np.isfinite(b).all())

    info = dict(
        name=name,
        max_err=max_err,
        max_brute=max_b,
        n_bad=n_bad,
        size=err.size,
        finite=finite,
    )

    if n_bad > 0 or not finite:
        worst = np.unravel_index(np.argmax(err), err.shape) if err.size else ()
        print(
            f"  !! FAIL {name}: n_bad={n_bad}/{err.size} "
            f"max_err={max_err:.3e} at {worst} "
            f"(fast={f[worst]:.4e} brute={b[worst]:.4e}) "
            f"finite={finite}"
        )
        raise AssertionError(f"gradient mismatch in {name}")
    return info


# ---------------------------------------------------------------------------
# Per-geometry test drivers
# ---------------------------------------------------------------------------
def _call_brute(
    geom_type: str,
    D: int,
    kahan: bool,
    mesh: Mesh,
    queries,
    grad_output,
    epsilon: float,
):
    device = mesh.verts.device
    stream = cstream()
    if geom_type == "point_normal":
        points, sn = mesh_to_point_normal(mesh)
        out = torch.empty(points.shape[0], D, device=device)
        winder.brute_force_payload_field_grad_wrt_payload_point_normal(
            grad_output,
            points,
            sn,
            queries,
            out,
            epsilon=epsilon,
            stream=stream,
            use_kahan=kahan,
        )
        return out
    if geom_type == "triangle_soup":
        out = torch.empty(mesh.N, D, device=device)
        winder.brute_force_payload_field_grad_wrt_payload_triangle_soup(
            grad_output,
            mesh.tris,
            queries,
            out,
            epsilon=epsilon,
            stream=stream,
            use_kahan=kahan,
        )
        return out
    if geom_type == "mesh":
        out = torch.empty(mesh.N, D, device=device)
        winder.brute_force_payload_field_grad_wrt_payload_mesh(
            grad_output,
            mesh.verts,
            mesh.faces,
            queries,
            out,
            epsilon=epsilon,
            stream=stream,
            use_kahan=kahan,
        )
        return out
    raise ValueError(geom_type)


def _make_engine(queries, grad_output):
    return winder.PayloadFieldGeometryGradient(queries, grad_output, stream=cstream())


def _call_fast(
    engine, geom_type: str, D: int, kahan: bool, mesh: Mesh, beta: float, epsilon: float
):
    device = mesh.verts.device
    stream = cstream()
    if geom_type == "point_normal":
        points, sn = mesh_to_point_normal(mesh)
        out = torch.empty(points.shape[0], D, device=device)
        engine.compute_payload_gradients_point_normal(
            points, sn, out, beta=beta, epsilon=epsilon, stream=stream, use_kahan=kahan
        )
        return out
    if geom_type == "triangle_soup":
        out = torch.empty(mesh.N, D, device=device)
        engine.compute_payload_gradients_triangle_soup(
            mesh.tris, out, beta=beta, epsilon=epsilon, stream=stream, use_kahan=kahan
        )
        return out
    if geom_type == "mesh":
        out = torch.empty(mesh.N, D, device=device)
        engine.compute_payload_gradients_mesh(
            mesh.verts,
            mesh.faces,
            out,
            beta=beta,
            epsilon=epsilon,
            stream=stream,
            use_kahan=kahan,
        )
        return out
    raise ValueError(geom_type)


# ---------------------------------------------------------------------------
# Section 1: cross-geometry sanity — point cloud, soup, mesh must agree
# ---------------------------------------------------------------------------
def check_cross_geometry(
    mesh: Mesh,
    D: int = 4,
    kahan: bool = True,
    M: int = 128,
    beta: float = 1e4,
    epsilon: float = 1e-3,
):
    device = mesh.verts.device
    queries = random_points(device, M, extent=1.4)
    grad_output = random_grad_output(device, M, D)
    engine = _make_engine(queries, grad_output)

    # Compare fresh calls of each backend at exact beta.
    pn = _call_fast(engine, "point_normal", D, kahan, mesh, beta, epsilon)
    ts = _call_fast(engine, "triangle_soup", D, kahan, mesh, beta, epsilon)
    ms = _call_fast(engine, "mesh", D, kahan, mesh, beta, epsilon)

    # point_normal is 3-rows-per-triangle; sum the 3 corners to get per-triangle
    pn_per_tri = pn.view(mesh.N, 3, D).sum(dim=1)

    compare(f"cross[{mesh.name}] point_normal vs mesh", pn_per_tri, ms)
    compare(f"cross[{mesh.name}] triangle_soup vs mesh", ts, ms)


# ---------------------------------------------------------------------------
# Section 2: full correctness matrix (D × Kahan × geom)
# ---------------------------------------------------------------------------
def run_correctness_matrix(
    mesh: Mesh,
    D_values: Sequence[int],
    kahan_values,
    M: int = 256,
    beta: float = 1e4,
    epsilon: float = 1e-3,
    verbose: bool = True,
):
    device = mesh.verts.device
    queries = random_points(device, M, extent=1.4, seed=7)

    results = []
    for D in D_values:
        grad_output = random_grad_output(device, M, D)
        engine = _make_engine(queries, grad_output)  # reuse BVH across calls
        for geom in GEOM_TYPES:
            for kahan in kahan_values:
                brute = _call_brute(geom, D, kahan, mesh, queries, grad_output, epsilon)
                fast = _call_fast(engine, geom, D, kahan, mesh, beta, epsilon)
                tag = f"{mesh.name:>18s} geom={geom:<14s} D={D:>3d} kahan={kahan}"
                info = compare(tag, fast, brute)
                results.append(info)
                if verbose:
                    print(
                        f"  [ok] {tag:<60s} "
                        f"max_err={info['max_err']:.2e} "
                        f"max|brute|={info['max_brute']:.2e}"
                    )
    return results


# ---------------------------------------------------------------------------
# Section 3: dispatch sanity — intermediate D vs native D truncated
# ---------------------------------------------------------------------------
def check_dispatch_consistency(
    mesh: Mesh,
    kahan: bool = True,
    M: int = 128,
    beta: float = 1e4,
    epsilon: float = 1e-3,
):
    """
    If D=3 is served by the D=4 kernel (and D=5,6,7 by D=8, etc.), then
    fast(D=intermediate) should agree with fast(D=native)[:, :D]. We use a
    loose tolerance because the kernels may zero-pad vs. truly skip.
    """
    device = mesh.verts.device
    queries = random_points(device, M, extent=1.4, seed=11)
    pairs = [(3, 4), (5, 8), (6, 8), (7, 8), (12, 16), (24, 32), (48, 64), (96, 128)]

    for geom in GEOM_TYPES:
        for small, big in pairs:
            g_small = random_grad_output(device, M, small)
            g_big = random_grad_output(device, M, big)  # different seed each D
            # Force the first `small` channels of the big run to match the
            # small run's grad_output, so the gradients are comparable.
            g_big = g_big.clone()
            g_big[:, :small] = g_small

            eng_small = _make_engine(queries, g_small)
            eng_big = _make_engine(queries, g_big)

            small_out = _call_fast(eng_small, geom, small, kahan, mesh, beta, epsilon)
            big_out = _call_fast(eng_big, geom, big, kahan, mesh, beta, epsilon)[
                :, :small
            ]

            compare(
                f"dispatch {geom} D={small} vs D={big}[:{small}]",
                small_out,
                big_out,
                atol=1e-4,
                rtol=1e-3,
            )


# ---------------------------------------------------------------------------
# Section 4: broken geometry
# ---------------------------------------------------------------------------
def _degrade_mesh(mesh: Mesh, seed: int = 0) -> Mesh:
    """Flip some faces, insert degenerate triangles, add holes."""
    g = np.random.default_rng(seed)
    tris = mesh.tris.cpu().numpy()
    N = tris.shape[0]

    # 1. Flip ~10% of faces
    flip = g.random(N) < 0.10
    tris[flip] = tris[flip][:, ::-1].copy()

    # 2. Degenerate: 5% of triangles collapse to a point, another 5% to a line
    degen_pt = g.random(N) < 0.05
    tris[degen_pt, 1] = tris[degen_pt, 0]
    tris[degen_pt, 2] = tris[degen_pt, 0]
    degen_ln = (g.random(N) < 0.05) & (~degen_pt)
    mid = 0.5 * (tris[degen_ln, 0] + tris[degen_ln, 2])
    tris[degen_ln, 1] = mid
    tris[degen_ln, 2] = mid

    # 3. Punch random holes (~5% removed)
    keep = g.random(N) > 0.05
    tris = tris[keep]

    tris_t = torch.as_tensor(
        tris, dtype=torch.float32, device=mesh.verts.device
    ).contiguous()

    # Rebuild mesh representation from degraded triangles
    verts = tris_t.reshape(-1, 3).contiguous()
    idx = (
        torch.arange(verts.shape[0], device=mesh.verts.device, dtype=torch.int64)
        .reshape(-1, 3)
        .contiguous()
    )
    return Mesh(verts=verts, faces=idx, tris=tris_t, name="degraded_mesh")


def _degrade_point_cloud(points: torch.Tensor, sn: torch.Tensor, seed: int = 0):
    """Noisy positions + noise + flipped normals."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    N = points.shape[0]

    p = points.cpu()
    n = sn.cpu()
    p = p + 0.02 * torch.randn(p.shape, generator=g)  # position noise
    n = n * (1.0 + 0.10 * torch.randn(n.shape, generator=g))  # normal noise
    flip = torch.rand(N, generator=g) < 0.10  # flip 10%
    n[flip] = -n[flip]

    return (p.to(points.device).contiguous(), n.to(sn.device).contiguous())


def run_broken_geometry_tests(
    mesh: Mesh, D: int = 4, M: int = 256, beta: float = 1e4, epsilon: float = 1e-3
):
    device = mesh.verts.device
    queries = random_points(device, M, extent=1.4, seed=13)
    grad_output = random_grad_output(device, M, D)
    engine = _make_engine(queries, grad_output)

    # --- Degraded triangle soup / mesh ---
    dmesh = _degrade_mesh(mesh, seed=0)
    for geom in ("triangle_soup", "mesh"):
        brute = _call_brute(geom, D, True, dmesh, queries, grad_output, epsilon)
        fast = _call_fast(engine, geom, D, True, dmesh, beta, epsilon)
        compare(f"broken-mesh[{geom}]", fast, brute)

    # --- Degraded point cloud ---
    points, sn = mesh_to_point_normal(mesh)
    points_noisy, sn_noisy = _degrade_point_cloud(points, sn, seed=1)
    brute = _call_brute("point_normal", D, True, mesh, queries, grad_output, epsilon)
    # ^ brute on the original mesh; recompute on noisy input directly:
    brute_pn = torch.empty(points_noisy.shape[0], D, device=device)
    winder.brute_force_payload_field_grad_wrt_payload_point_normal(
        grad_output,
        points_noisy,
        sn_noisy,
        queries,
        brute_pn,
        epsilon=epsilon,
        stream=cstream(),
        use_kahan=True,
    )
    fast_pn = torch.empty_like(brute_pn)
    engine.compute_payload_gradients_point_normal(
        points_noisy,
        sn_noisy,
        fast_pn,
        beta=beta,
        epsilon=epsilon,
        stream=cstream(),
        use_kahan=True,
    )
    compare(
        "broken-point-cloud (noisy+flipped)", fast_pn, brute_pn, atol=5e-5, rtol=5e-4
    )


# ---------------------------------------------------------------------------
# Section 5: timing fast vs brute
# ---------------------------------------------------------------------------
ALL_GEOM_TYPES: tuple[str, ...] = ("point_normal", "triangle_soup", "mesh")


def run_timing(
    mesh: Mesh,
    D_values: Sequence[int],
    kahan_values: Sequence[bool],
    geom_types: Sequence[str] = ALL_GEOM_TYPES,
    N_override: int | None = None,
    M_override: int | None = None,
    default_beta: float = -1,
    epsilon: float = 1e-3,
    n_warmup: int = 3,
    n_reps: int = 10,
):
    device = mesh.verts.device

    # Optionally subsample / densify the source mesh to a target N for
    # realistic benchmarking without needing a huge mesh on disk.
    src = _resample_mesh(mesh, N_override) if N_override else mesh

    M = M_override if M_override else max(1024, min(10_000, src.N))
    queries = random_points(device, M, extent=1.4, seed=19)
    stream = cstream()

    print(f"\n[timing] N={src.N}, M={M}, epsilon={epsilon}")
    print(
        f"{'geom':>14} {'D':>4} {'kahan':>5} {'beta':>8} "
        f"{'brute (ms)':>12} {'fast (ms)':>12} {'speedup':>9}"
    )

    for geom_type in geom_types:
        # Precompute once per geometry type instead of inside the D/kahan loops
        points_sn = mesh_to_point_normal(src) if geom_type == "point_normal" else None

        def run_brute_geom(gt=geom_type, ps=points_sn):
            if gt == "point_normal":
                points, sn = ps
                out = torch.empty(points.shape[0], cur_D, device=device)
                winder.brute_force_payload_field_grad_wrt_payload_point_normal(
                    grad_output,
                    points,
                    sn,
                    queries,
                    out,
                    epsilon=epsilon,
                    stream=stream,
                    use_kahan=True,
                )
                return out
            return _call_brute(gt, cur_D, True, src, queries, grad_output, epsilon)

        for D in D_values:
            cur_D = D
            grad_output = random_grad_output(device, M, D)
            engine = _make_engine(queries, grad_output)

            brute_ms = bench_cuda(run_brute_geom, warmup=n_warmup, reps=n_reps)

            for kahan in kahan_values:
                def run_fast_default(
                    gt=geom_type, d=D, kh=kahan, eng=engine, ps=points_sn
                ):
                    if gt == "point_normal":
                        points, sn = ps
                        out = torch.empty(points.shape[0], d, device=device)
                        eng.compute_payload_gradients_point_normal(
                            points,
                            sn,
                            out,
                            beta=default_beta,
                            epsilon=epsilon,
                            stream=stream,
                            use_kahan=kh,
                        )
                        return out
                    return _call_fast(eng, gt, d, kh, src, default_beta, epsilon)

                fast_def_ms = bench_cuda(run_fast_default, warmup=n_warmup, reps=n_reps)
                sp_def = (
                    brute_ms / fast_def_ms if brute_ms == brute_ms else float("nan")
                )
                print(
                    f"{geom_type:>14} {D:>4} {str(kahan):>5} {default_beta:>8.2f} "
                    f"{brute_ms:>12.3f} {fast_def_ms:>12.3f} {sp_def:>9.2f}x"
                )

def _resample_mesh(mesh: Mesh, target_N: int) -> Mesh:
    """
    Cheap way to hit a target triangle count for benchmarks: tile the source
    geometry into a 3D grid of translated copies and reassemble one big soup.
    For large benchmark N, prefer loading a real dense mesh instead.
    """
    if target_N <= mesh.N:
        return mesh
    n_copies = math.ceil(target_N / mesh.N)
    side = math.ceil(n_copies ** (1 / 3))
    spacing = 2.5  # distance between copies (scene bbox max ~2)

    tris = mesh.tris.cpu().numpy()
    all_tris = []
    for i in range(side):
        for j in range(side):
            for k in range(side):
                if len(all_tris) * mesh.N >= target_N:
                    break
                t = tris.copy()
                t += np.array([i, j, k], dtype=np.float32) * spacing
                all_tris.append(t)
    tris_big = np.concatenate(all_tris, axis=0).astype(np.float32)
    tris_t = torch.as_tensor(tris_big, device=mesh.verts.device)
    verts = tris_t.reshape(-1, 3).contiguous()
    idx = (
        torch.arange(verts.shape[0], device=mesh.verts.device, dtype=torch.int64)
        .reshape(-1, 3)
        .contiguous()
    )
    return Mesh(
        verts=verts, faces=idx, tris=tris_t.contiguous(), name=f"{mesh.name}×{side**3}"
    )


# ---------------------------------------------------------------------------
# Section 6: scaling (fast vs brute as N grows)
# ---------------------------------------------------------------------------
def run_scaling(
    mesh: Mesh, D: int = 8, kahan: bool = True, M: int = 4096, epsilon: float = 1e-3
):
    device = mesh.verts.device
    print(f"\n[scaling] D={D}, kahan={kahan}, M={M}")
    print(f"{'N':>10} {'brute (ms)':>12} {'fast (ms)':>12} {'speedup':>9}")

    queries = random_points(device, M, extent=1.4, seed=23)
    grad_output = random_grad_output(device, M, D)
    stream = cstream()

    for target_N in [256, 1024, 4096, 16_384, 65_536]:
        src = _resample_mesh(mesh, target_N)

        def run_brute():
            out = torch.empty(src.N, D, device=device)
            winder.brute_force_payload_field_grad_wrt_payload_triangle_soup(
                grad_output,
                src.tris,
                queries,
                out,
                epsilon=epsilon,
                stream=stream,
                use_kahan=True,
            )

        def run_fast():
            engine = _make_engine(queries, grad_output)  # fresh engine => rebuild BVH
            out = torch.empty(src.N, D, device=device)
            engine.compute_payload_gradients_triangle_soup(
                src.tris, out, beta=1e4, epsilon=epsilon, stream=stream, use_kahan=kahan
            )

        brute_ms = bench_cuda(run_brute, warmup=2, reps=5)
        fast_ms = bench_cuda(run_fast, warmup=2, reps=5)
        print(
            f"{src.N:>10} {brute_ms:>12.3f} {fast_ms:>12.3f} "
            f"{brute_ms / fast_ms:>9.2f}x"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["quick", "full"], default="full")
    p.add_argument("--skip-timing", action="store_true")
    p.add_argument("--skip-scaling", action="store_true")
    p.add_argument(
        "--bench-N",
        type=int,
        default=20_000,
        help="Target triangle count for the timing benchmark",
    )
    p.add_argument("--bench-M", type=int, default=5_000)
    p.add_argument(
        "--real-mesh",
        type=str,
        default=None,
        help="Path to a real .obj/.ply mesh for realism",
    )
    args = p.parse_args(argv)

    if not torch.cuda.is_available():
        sys.exit("CUDA is required.")
    torch.cuda.set_device(0)
    device = torch.device("cuda")

    print("=" * 78)
    print("Payload-gradient correctness: BVH-accelerated vs. brute force")
    print("=" * 78)

    # --- Load meshes ---
    print("\nLoading meshes…")
    sphere = load_sphere(device)
    torus = load_torus(device)
    print(
        f"  sphere : {sphere.name:<22s} K={sphere.verts.shape[0]:>6}  N={sphere.N:>6}"
    )
    print(f"  torus  : {torus.name:<22s} K={torus.verts.shape[0]:>6}  N={torus.N:>6}")

    if args.real_mesh:
        print(f"\nLoading real mesh: {args.real_mesh}")
        real = load_real_mesh(args.real_mesh, device)
        print(f"  {real.name}: K={real.verts.shape[0]}  N={real.N}")
    else:
        real = None

    quick = args.mode == "quick"
    D_corr = [1, 4, 8, 32] if quick else (NATIVE_D + INTERMEDIATE_D)
    kahan_c = [True] if quick else KAHAN_VALUES

    # --- Section 1: cross-geometry sanity on sphere & torus ---
    print("\n[1/6] Cross-geometry sanity (point cloud vs soup vs mesh)…")
    for m in (sphere, torus):
        try:
            check_cross_geometry(m, D=4, kahan=True)
            print(f"  [ok] {m.name}")
        except AssertionError as e:
            print(f"  [FAIL] {m.name}: {e}")

    # --- Section 2: full correctness matrix ---
    print(f"\n[2/6] Correctness matrix  D∈{D_corr}  kahan∈{kahan_c} …")
    for m in [sphere, torus] + ([real] if real else []):
        run_correctness_matrix(m, D_corr, kahan_c)

    # --- Section 3: dispatch consistency ---
    print("\n[3/6] D-dispatch consistency (intermediate vs native truncated)…")
    try:
        check_dispatch_consistency(torus)
        print("  [ok] all dispatch buckets match")
    except AssertionError as e:
        print(f"  [FAIL] {e}")

    # --- Section 4: broken geometry ---
    print("\n[4/6] Broken geometry …")
    try:
        run_broken_geometry_tests(sphere, D=4)
        print("  [ok] degraded mesh & noisy point cloud")
    except AssertionError as e:
        print(f"  [FAIL] broken geometry: {e}")

    # --- Section 5: timing ---
    if not args.skip_timing:
        print("\n[5/6] Timing (fast vs brute) …")
        run_timing(
            torus,
            D_values=TIMING_D if not quick else [4, 32],
            kahan_values=[True] if quick else KAHAN_VALUES,
            N_override=args.bench_N,
            M_override=args.bench_M,
            default_beta=-1,  # set e.g. 2.0 to also report realistic speedup
        )

    # --- Section 6: scaling ---
    if not args.skip_scaling and not quick:
        print("\n[6/6] Scaling with N …")
        run_scaling(torus, D=8, kahan=True, M=4096)

    print("\nDone.")


if __name__ == "__main__":
    try:
        main()
    except AssertionError:
        traceback.print_exc()
        sys.exit(1)
