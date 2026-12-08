from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "bench"))

import bench_winder as bw  # noqa: E402


def test_variant_environment_applies_clears_and_restores(monkeypatch: pytest.MonkeyPatch):
    for key in bw.WINDER_ENV_KEYS:
        monkeypatch.setenv(key, "sentinel")
    with bw.adjoint_env(bw.ADJOINT_VARIANTS["twostage-cartesian-3"]):
        assert os.environ["WINDER_ADJOINT"] == "twostage"
        assert os.environ["WINDER_TS_DP_ORDER"] == "3"
        assert os.environ.get("WINDER_TS_RANK") is None
        assert os.environ.get("WINDER_SPLIT") is None
        assert os.environ.get("WINDER_TWOSTAGE_CACHE") is None
    for key in bw.WINDER_ENV_KEYS:
        assert os.environ[key] == "sentinel"


def test_reversed_split_uses_automatic_split_and_clears_twostage():
    variant = bw.ADJOINT_VARIANTS["reversed-split"]
    assert variant.name == "reversed-split"
    assert variant.env == {}
    assert variant.description


def test_checkpoint_roundtrip_resume_and_versioning(tmp_path: Path):
    checkpoint = tmp_path / "v1" / "checkpoint.jsonl"
    variants = list(bw.ADJOINT_VARIANTS)
    config = {"mesh_dir": "x", "variants": variants}
    store = bw.CheckpointStore.open(checkpoint, variants, config, resume=False)
    key = bw.checkpoint_key("reversed-split", tmp_path / "mesh.ply", "mesh", 4, 2.0)
    record = {"kind": "mesh", "d_payload": 4, "variant": "reversed-split", "beta": 2.0}
    store.add(key, record)
    assert checkpoint.exists()
    lines = checkpoint.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["record"] == record

    restored = bw.CheckpointStore.open(checkpoint, variants, config, resume=True)
    assert restored.get(key) == record
    with pytest.raises(SystemExit, match="different variants"):
        bw.CheckpointStore.open(checkpoint, variants[:1], config, resume=True)
    with pytest.raises(SystemExit, match="different benchmark configuration"):
        bw.CheckpointStore.open(checkpoint, variants, {"mesh_dir": "y"}, resume=True)

    v1 = bw.next_version_dir(tmp_path, "run")
    v2 = bw.next_version_dir(tmp_path, "run")
    assert v1.name == "run-v1"
    assert v2.name == "run-v2"


def test_checkpoint_does_not_save_failed_or_nonfinite_records(tmp_path: Path):
    checkpoint = tmp_path / "checkpoint.jsonl"
    store = bw.CheckpointStore.open(checkpoint, ["v"], {}, resume=False)
    base = {"ok": 1.0}
    store.add("a", base | {"wn_error": "failed"})
    store.add("b", base | {"wn_rms_rel": float("nan")})
    store.add("c", base)
    lines = checkpoint.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["key"] == "c"


def _record(mesh: Path, kind: str, variant: str, beta: float, rel: float, fast: float) -> dict:
    r = {
        "path": str(mesh),
        "kind": kind,
        "n_tris": 1,
        "n_verts": 3,
        "grid_n": 4,
        "brute_grid_n": 2,
        "M_fast": 64,
        "M_brute": 8,
        "d_payload": 4,
        "broken": False,
        "variant": variant,
        "variant_env": {},
        "beta": beta,
        "beta_index": 0,
    }
    for op in bw.OPS:
        k = op.key
        r[f"{k}_fast_ms"] = fast
        r[f"{k}_brute_ms"] = fast * 100
        r[f"{k}_speedup"] = 100.0 / fast if fast else 0.0
        r[f"{k}_rms"] = 0.01 * rel
        r[f"{k}_rms_rel"] = rel
    return r


def test_select_at_accuracy_chooses_fastest_reaching_run_or_closest_accuracy():
    recs = [
        _record(Path("x"), "mesh", "v", 1.5, 0.02, 2.0),
        _record(Path("x"), "mesh", "v", 2.5, 0.005, 5.0),
        _record(Path("x"), "mesh", "v", 3.5, 0.004, 8.0),
    ]
    selected = bw._select_at_accuracy(recs, "gg", 1e-2)
    assert selected["reached"] is True
    assert selected["record"]["beta"] == 2.5
    closest = bw._select_at_accuracy(recs, "gg", 1e-4)
    assert closest["reached"] is False
    assert closest["record"]["beta"] == 3.5


def test_all_charts_precede_tables_and_are_joint_per_d_kind_not_per_mesh(tmp_path: Path):
    kind = "mesh"
    meshes = [tmp_path / "a.ply", tmp_path / "b.ply", tmp_path / "c.ply"]
    variants = list(bw.ADJOINT_VARIANTS)
    recs: list[dict] = []
    for mesh_i, mesh in enumerate(meshes):
        for variant in variants:
            recs.append(_record(mesh, kind, variant, 2.0, 0.005 + mesh_i * 0.001, 1.0 + mesh_i))
    for kind_name in ("soup", "pn"):
        recs.append(_record(meshes[0], kind_name, variants[0], 2.0, 0.01, 1.0))

    md = bw.render_markdown(
        recs,
        {"gpu": "test"},
        bw.OPS,
        [1.5, 2.0, 2.5],
        target_rel_rms=1e-2,
        charts_dir=tmp_path / "assets",
        chart_url_prefix="assets",
    )
    tables_at = md.index("## Tables")
    summary_at = md.index("## Summary charts")
    assert summary_at < tables_at
    # Every image link precedes every per-mesh numeric table.
    image_positions = [m.start() for m in re.finditer(r"!\[[^]]*\]\([^)]+\)", md)]
    assert image_positions
    assert max(image_positions) < tables_at
    assets = list((tmp_path / "assets").glob("*.svg"))
    assert assets
    for asset in assets:
        assert not any(f"{mesh.stem}-" in asset.name for mesh in meshes)
    # One joint triplet per kind + D, not per mesh; focused charts are separate mode.
    assert (tmp_path / "assets" / "joint-d4-mesh-fast.svg").exists()
    assert (tmp_path / "assets" / "joint-d4-mesh-speedup.svg").exists()
    assert (tmp_path / "assets" / "joint-d4-mesh-accuracy.svg").exists()
    assert (tmp_path / "assets" / "joint-d4-soup-fast.svg").exists()
    assert (tmp_path / "assets" / "joint-d4-pn-fast.svg").exists()
    assert not (tmp_path / "assets" / "joint-d4-pn-dlp-equal-accuracy-mesh.svg").exists()
    assert not list((tmp_path / "assets").glob("*dlp-beta-sweep.svg"))
    # Numeric per-mesh tables remain.
    for mesh in meshes:
        assert f"`{mesh.name}`" in md[tables_at:]
    for line in md.splitlines():
        if line.startswith("!["):
            link = line.rsplit("](", 1)[1].rstrip(")")
            assert (tmp_path / link.removeprefix("assets/")).exists() or (tmp_path / link).exists()


def test_focused_dlp_report_one_equal_accuracy_mesh_chart_plus_beta_sweep_per_method(tmp_path: Path):
    variants = list(bw.ADJOINT_VARIANTS)
    recs: list[dict] = []
    for mesh_i, mesh in enumerate([tmp_path / "a.ply", tmp_path / "b.ply", tmp_path / "c.ply"]):
        for variant in variants:
            recs.extend(
                [
                    _record(mesh, "pn", variant, 1.5, 0.02, 1.0 + mesh_i),
                    _record(mesh, "pn", variant, 2.0, 0.005, 1.5 + mesh_i),
                    _record(mesh, "pn", variant, 2.5, 0.003, 2.0 + mesh_i),
                ]
            )
    md = bw.render_markdown(
        recs,
        {"gpu": "test"},
        [bw.OP_BY_KEY["gg"]],
        [1.5, 2.0, 2.5],
        target_rel_rms=1e-2,
        charts_dir=tmp_path / "assets",
        chart_url_prefix="assets",
        report_mode="focused-dlp",
    )
    tables_at = md.index("## Tables")
    summary = md[:tables_at]
    names = [p.name for p in (tmp_path / "assets").glob("*.svg")]
    equal = [n for n in names if n.endswith("dlp-equal-accuracy-mesh.svg")]
    beta_sweep = [n for n in names if n.endswith("dlp-beta-sweep.svg")]
    assert len(equal) == 1
    assert len(beta_sweep) == len(variants)
    assert len(names) == 1 + len(variants)
    assert "mesh-many" in summary
    assert "equal-error runtime" in summary
    assert "β sweep per method" in summary
    assert "Rel. RMS" in summary
    sweep_svg = ((tmp_path / "assets") / beta_sweep[0]).read_text()
    assert "Rel. RMS" in sweep_svg and "Time per call (ms)" in sweep_svg
    # No per-table / per-mesh charts.
    assert not any("a-ply" in n or "b-ply" in n or "c-ply" in n for n in names)


def test_render_for_output_preserves_usage_and_reading_preamble(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    output = tmp_path / "README.md"
    output.write_text("# winder benchmarks\n\n## Using `bench_winder.py`\n\nGuide.\n\n- **GPU:** old\n")
    mesh = tmp_path / "mesh.ply"
    rec = _record(mesh, "mesh", "reversed-split", 2.0, 0.005, 1.0)
    monkeypatch.setattr(bw, "render_markdown", lambda *a, **k: "# winder benchmarks\n\n- **GPU:** new\n")
    bw.render_for_output(output, [rec], {}, bw.OPS, [2.0], None, None)
    rendered = output.read_text()
    assert rendered.startswith("# winder benchmarks\n\n## Using `bench_winder.py`\n\nGuide.\n\n- **GPU:** new")
    assert rendered.count("# winder benchmarks") == 1


def test_render_cross_variant_equal_accuracy_numeric_summary(tmp_path: Path):
    mesh = tmp_path / "mesh.ply"
    variants = list(bw.ADJOINT_VARIANTS)
    recs = [
        _record(mesh, "mesh", variant, 2.0, rel, fast)
        for variant, rel, fast in [
            ("reversed-split", 0.02, 1.0),
            ("twostage-harmonic-5", 0.005, 1.2),
            ("twostage-cartesian-3", 0.03, 0.8),
        ]
    ]
    md = bw.render_markdown(
        recs,
        {"gpu": "test"},
        bw.OPS,
        [1.5, 2.0, 2.5],
        target_rel_rms=1e-2,
    )
    assert "Cross-variant comparisons at equal accuracy" in md
    assert "Equal accuracy (Rel. RMS ≤ 0.01); closest achieved otherwise" in md
    assert "twostage-harmonic-5" in md
    assert "twostage-cartesian-3" in md
