"""Standalone test suite for the `winder-surgery` package."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh

import winder_surgery as ws
from winder_surgery._native import get_native_lib


def test_native_library_loads_and_audits() -> None:
    lib = get_native_lib()
    assert lib is not None
    ico = trimesh.creation.icosphere(subdivisions=2)
    aud = ws.audit_mesh(ico.vertices, ico.faces)
    assert aud.si_pairs == 0
    assert aud.boundary_edges == 0
    assert aud.nonmanifold_edges == 0
    assert aud.nonmanifold_vertices == 0
    assert aud.is_watertight
    assert aud.num_components == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for winder")
def test_repair_closed_corrupted_with_uvs_and_torch_input() -> None:
    """Repair interior floater + piercing strut + 10% flips while preserving UVs bit-exact."""
    outer = trimesh.creation.icosphere(subdivisions=3)
    V_clean = np.asarray(outer.vertices, dtype=np.float64)
    F_clean = np.asarray(outer.faces, dtype=np.int32)
    uv_clean = np.stack(
        [V_clean[F_clean, 0] * 0.5 + 0.5, V_clean[F_clean, 1] * 0.5 + 0.5], axis=-1
    ).astype(np.float32)

    # Inject flipped faces (10%), buried interior sphere, and piercing strut box
    rng = np.random.default_rng(42)
    F_mod = F_clean.copy()
    uv_mod = uv_clean.copy()
    flip_idx = rng.choice(len(F_mod), size=len(F_mod) // 10, replace=False)
    F_mod[flip_idx] = F_mod[flip_idx][:, [0, 2, 1]]
    uv_mod[flip_idx] = uv_mod[flip_idx][:, [0, 2, 1], :]

    inner = trimesh.creation.icosphere(subdivisions=2)
    inner.apply_scale(0.4)
    strut = trimesh.creation.box(extents=[0.18, 0.18, 2.4])

    V_all = np.vstack([V_clean, inner.vertices, strut.vertices]).astype(np.float64)
    o1 = len(V_clean)
    o2 = o1 + len(inner.vertices)
    F_all = np.vstack([F_mod, inner.faces + o1, strut.faces + o2]).astype(np.int32)
    uv_all = np.concatenate(
        [
            uv_mod,
            np.zeros((len(inner.faces) + len(strut.faces), 3, 2), dtype=np.float32),
        ],
        axis=0,
    )

    # Also test PyTorch tensor inputs directly
    res = ws.repair_mesh(
        torch.from_numpy(V_all),
        torch.from_numpy(F_all),
        face_uvs=torch.from_numpy(uv_all),
        mode="auto",
    )
    aud = ws.audit_mesh(res.vertices, res.faces)
    pres = ws.compute_preservation(
        V_clean, F_clean, res.vertices, res.faces, uvs_ref=uv_clean, uvs_out=res.face_uvs
    )
    assert aud.si_pairs == 0
    assert aud.boundary_edges == 0
    assert aud.nonmanifold_edges == 0
    assert aud.is_watertight
    assert pres["untouched_exact_pct"] >= 94.0
    assert pres["uv_preserved_pct"] is not None and pres["uv_preserved_pct"] >= 94.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for winder")
def test_open_shell_stays_open() -> None:
    """Genuine open thin shell must stay 100% open & untouched."""
    ico = trimesh.creation.icosphere(subdivisions=3)
    V = np.asarray(ico.vertices, dtype=np.float64)
    F = np.asarray(ico.faces, dtype=np.int32)
    F_open = F[V[F].mean(axis=1)[:, 2] > 0.05]

    res = ws.repair_mesh(V, F_open, mode="auto")
    aud = ws.audit_mesh(res.vertices, res.faces)
    assert aud.boundary_edges > 10
    assert res.stats["stage3_holes_closed"] == 0
    assert len(res.faces) == len(F_open)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for winder")
def test_exterior_aabb_floater_filter() -> None:
    """Distant AABB-bloating floaters are dropped while nearby legitimate closed details survive."""
    main = trimesh.creation.icosphere(subdivisions=3)
    near = trimesh.creation.icosphere(subdivisions=1)
    near.apply_scale(0.08)
    near.apply_translation([1.15, 0.0, 0.0])
    far = trimesh.creation.icosphere(subdivisions=1)
    far.apply_scale(0.04)
    far.apply_translation([10.0, 0.0, 0.0])

    V = np.vstack([main.vertices, near.vertices, far.vertices])
    o1 = len(main.vertices)
    o2 = o1 + len(near.vertices)
    F = np.vstack([main.faces, near.faces + o1, far.faces + o2]).astype(np.int32)

    r_auto = ws.repair_mesh(V, F, mode="auto")
    r_pres = ws.repair_mesh(V, F, mode="preserve")
    assert float((r_auto.vertices.max(0) - r_auto.vertices.min(0)).max()) < 2.5
    assert float((r_pres.vertices.max(0) - r_pres.vertices.min(0)).max()) > 10.0
    assert len(r_auto.faces) == len(main.faces) + len(near.faces)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for winder")
def test_pinch_detachment_and_small_hole_and_attachment_weld() -> None:
    """Verify Stage 3A (pinch), Stage 3B (small pinhole), and Stage 3C (hovering joystick weld)."""
    # 1. Stage 3A: two cubes sharing a degree-4 pinch edge -> watertight
    b1 = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    b2 = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    b2.apply_translation([1.0, 1.0, 0.0])
    r_p = ws.repair_mesh(
        np.vstack([b1.vertices, b2.vertices]),
        np.vstack([b1.faces, b2.faces + len(b1.vertices)]),
        mode="auto",
    )
    ap = ws.audit_mesh(r_p.vertices, r_p.faces)
    assert ap.nonmanifold_edges == 0 and ap.si_pairs == 0 and ap.is_watertight

    # 2. Stage 3B: small pinhole on closed sphere -> sealed watertight
    ico = trimesh.creation.icosphere(subdivisions=3)
    F_h = np.asarray(ico.faces, dtype=np.int32)[1:]  # 1-triangle pinhole
    r_h = ws.repair_mesh(ico.vertices, F_h, mode="auto")
    ah = ws.audit_mesh(r_h.vertices, r_h.faces)
    assert ah.boundary_edges == 0 and ah.si_pairs == 0 and ah.is_watertight

    # 3. Stage 3C: open-bottom joystick hovering 0.004 above closed panel -> welded into 1 WT solid
    panel = trimesh.creation.box(extents=[1.0, 1.0, 0.4])
    stick = trimesh.creation.cylinder(radius=0.06, height=0.25, sections=16)
    stick.apply_translation([0.0, 0.0, 0.2 + 0.004 + 0.125])
    z_min = float(stick.vertices[:, 2].min())
    F_st = np.asarray(stick.faces[stick.vertices[stick.faces].mean(axis=1)[:, 2] > z_min + 1e-4], dtype=np.int32)
    r_w = ws.repair_mesh(
        np.vstack([panel.vertices, stick.vertices]),
        np.vstack([panel.faces, F_st + len(panel.vertices)]),
        mode="auto",
    )
    aw = ws.audit_mesh(r_w.vertices, r_w.faces)
    assert r_w.stats["stage3_attachments_welded"] == 1
    assert aw.num_components == 1 and aw.boundary_edges == 0 and aw.si_pairs == 0 and aw.is_watertight


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for winder")
def test_cli_single_and_compare(tmp_path: Path) -> None:
    """End-to-end CLI smoke test for both single-file repair and --compare --html-viewer."""
    from winder_surgery.cli import main as cli_main

    ico = trimesh.creation.icosphere(subdivisions=2)
    in_npz = tmp_path / "in.npz"
    np.savez(in_npz, vertices=ico.vertices.astype(np.float32), faces=ico.faces.astype(np.int32))

    out_ply = tmp_path / "cleaned.ply"
    assert cli_main([str(in_npz), "-o", str(out_ply), "--mode", "auto", "--audit"]) == 0
    assert out_ply.exists()

    cmp_dir = tmp_path / "cmp"
    assert cli_main([str(in_npz), "-o", str(cmp_dir), "--compare", "--html-viewer"]) == 0
    assert (cmp_dir / "summary.json").exists()
    assert (cmp_dir / "viewer.html").exists()
