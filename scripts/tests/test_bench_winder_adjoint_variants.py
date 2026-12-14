from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "bench"))

import bench_winder as bw  # noqa: E402


def test_api_variants_expose_expected_settings():
    assert set(bw.ADJOINT_VARIANTS) == {
        "auto",
        "reversed",
        "twostage",
        "twostage-cold",
        "twostage-exact",
    }
    assert bw.ADJOINT_VARIANTS["auto"].method == "auto"
    assert bw.ADJOINT_VARIANTS["auto"].reuse_field is True
    assert bw.ADJOINT_VARIANTS["reversed"].method == "reversed"
    assert bw.ADJOINT_VARIANTS["twostage"].method == "twostage"
    assert bw.ADJOINT_VARIANTS["twostage"].reuse_field is True
    assert bw.ADJOINT_VARIANTS["twostage"].exact_transpose is False
    assert bw.ADJOINT_VARIANTS["twostage-cold"].reuse_field is False
    assert bw.ADJOINT_VARIANTS["twostage-exact"].exact_transpose is True
    for variant in bw.ADJOINT_VARIANTS.values():
        assert variant.description


def test_backend_resolution_matches_auto_crossover():
    auto = bw.ADJOINT_VARIANTS["auto"]
    rev = bw.ADJOINT_VARIANTS["reversed"]
    ts = bw.ADJOINT_VARIANTS["twostage"]

    # Non-pn always uses reversed
    assert bw.resolve_winding_backend(auto, "mesh", 5_000_000, 100_000) == "reversed"
    assert bw.resolve_payload_backend(auto, "soup", 5_000_000, 100_000, 4) == "reversed"

    # Explicit overrides
    assert bw.resolve_winding_backend(rev, "pn", 5_000_000, 100_000) == "reversed"
    assert bw.resolve_winding_backend(ts, "pn", 10_000, 2_000_000) == "twostage"

    # Auto switches on (N, M, D)
    assert bw.resolve_winding_backend(auto, "pn", 50_000, 400_000) == "reversed"
    assert bw.resolve_winding_backend(auto, "pn", 400_000, 400_000) == "twostage"
    assert bw.resolve_winding_backend(auto, "pn", 350_000, 2_000_000) == "reversed"
    assert bw.resolve_payload_backend(auto, "pn", 500_000, 400_000, 4) == "reversed"
    assert bw.resolve_payload_backend(auto, "pn", 5_000_000, 400_000, 4) == "twostage"
    assert bw.resolve_payload_backend(auto, "pn", 5_000_000, 400_000, 16) == "reversed"


def test_checkpoint_roundtrip_resume_and_versioning(tmp_path: Path):
    checkpoint = tmp_path / "v1" / "checkpoint.jsonl"
    variants = ["auto", "reversed", "twostage"]
    config = {"mesh_dir": "x", "variants": variants}
    store = bw.CheckpointStore.open(checkpoint, variants, config, resume=False)
    key = bw.checkpoint_key("reversed", tmp_path / "mesh.ply", "mesh", 4, 2.0)
    record = {"kind": "mesh", "d_payload": 4, "variant": "reversed", "beta": 2.0}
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


def _record(
    mesh: Path,
    kind: str,
    variant: str,
    beta: float,
    rel: float,
    fast: float,
    *,
    dp_rel: float | None = None,
    dn_rel: float | None = None,
    query_mode: str = "grid",
) -> dict:
    r = {
        "path": str(mesh),
        "kind": kind,
        "n_tris": 1000,
        "n_verts": 500,
        "query_mode": query_mode,
        "grid_n": 4 if query_mode == "grid" else 0,
        "brute_grid_n": 2 if query_mode == "grid" else 0,
        "M_fast": 64,
        "M_brute": 8,
        "d_payload": 4,
        "broken": False,
        "variant": variant,
        "variant_api": {
            "method": variant,
            "reuse_field": variant != "reversed",
            "exact_transpose": False,
        },
        "gg_selected_method": "twostage" if "twostage" in variant else "reversed",
        "pg_selected_method": "twostage" if "twostage" in variant else "reversed",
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
    if kind == "pn":
        r["gg_dn_rms"] = 0.01 * (dn_rel if dn_rel is not None else rel)
        r["gg_dn_rms_rel"] = dn_rel if dn_rel is not None else rel
        r["gg_dp_rms"] = 0.01 * (dp_rel if dp_rel is not None else rel * 2.0)
        r["gg_dp_rms_rel"] = dp_rel if dp_rel is not None else rel * 2.0
    return r


def test_select_at_accuracy_and_split_dn_dp_worst_rel_rms():
    recs = [
        _record(
            Path("x"), "pn", "twostage", 2.0, 0.001, 2.0, dn_rel=0.001, dp_rel=0.05
        ),
        _record(
            Path("x"), "pn", "twostage", 4.0, 0.0005, 5.0, dn_rel=0.0005, dp_rel=0.004
        ),
        _record(
            Path("x"), "pn", "twostage", 6.0, 0.0002, 8.0, dn_rel=0.0002, dp_rel=0.001
        ),
    ]
    # worst_rel_rms must not let small dL/dn hide large dL/dp
    assert bw.worst_rel_rms(recs[0], [bw.OP_BY_KEY["gg"]]) == pytest.approx(0.05)
    assert bw.worst_rel_rms(recs[1], [bw.OP_BY_KEY["gg"]]) == pytest.approx(0.004)

    # Selecting by gg_dp_rms_rel picks beta=4.0 for target=1e-2
    selected = bw._select_at_accuracy(recs, "gg", 1e-2, acc_key="gg_dp_rms_rel")
    assert selected["reached"] is True
    assert selected["record"]["beta"] == 4.0

    closest = bw._select_at_accuracy(recs, "gg", 1e-4, acc_key="gg_dp_rms_rel")
    assert closest["reached"] is False
    assert closest["record"]["beta"] == 6.0


def test_all_charts_precede_tables_and_are_joint_per_d_kind_not_per_mesh(
    tmp_path: Path,
):
    kind = "mesh"
    meshes = [tmp_path / "a.ply", tmp_path / "b.ply", tmp_path / "c.ply"]
    variants = ["auto", "reversed", "twostage"]
    recs: list[dict] = []
    for mesh_i, mesh in enumerate(meshes):
        for variant in variants:
            recs.append(
                _record(mesh, kind, variant, 2.0, 0.005 + mesh_i * 0.001, 1.0 + mesh_i)
            )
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
    image_positions = [m.start() for m in re.finditer(r"!\[[^]]*\]\([^)]+\)", md)]
    assert image_positions
    assert max(image_positions) < tables_at
    assets = list((tmp_path / "assets").glob("*.svg"))
    assert assets
    for asset in assets:
        assert not any(f"{mesh.stem}-" in asset.name for mesh in meshes)
    assert (tmp_path / "assets" / "joint-d4-mesh-fast.svg").exists()
    assert (tmp_path / "assets" / "joint-d4-mesh-speedup.svg").exists()
    assert (tmp_path / "assets" / "joint-d4-mesh-accuracy.svg").exists()
    assert (tmp_path / "assets" / "joint-d4-soup-fast.svg").exists()
    assert (tmp_path / "assets" / "joint-d4-pn-fast.svg").exists()
    assert not (
        tmp_path / "assets" / "joint-d4-pn-dlp-equal-accuracy-mesh.svg"
    ).exists()
    assert not list((tmp_path / "assets").glob("*dlp-beta-sweep.svg"))
    for mesh in meshes:
        assert f"`{mesh.name}`" in md[tables_at:]
    for line in md.splitlines():
        if line.startswith("!["):
            link = line.rsplit("](", 1)[1].rstrip(")")
            assert (tmp_path / link.removeprefix("assets/")).exists() or (
                tmp_path / link
            ).exists()


def test_focused_dlp_report_uses_split_dp_rms_and_emits_api_summary(tmp_path: Path):
    variants = ["auto", "reversed", "twostage"]
    recs: list[dict] = []
    for mesh_i, mesh in enumerate(
        [tmp_path / "a.ply", tmp_path / "b.ply", tmp_path / "c.ply"]
    ):
        for variant in variants:
            recs.extend(
                [
                    _record(
                        mesh,
                        "pn",
                        variant,
                        2.0,
                        0.002,
                        1.0 + mesh_i,
                        dn_rel=0.002,
                        dp_rel=0.02,
                        query_mode="near",
                    ),
                    _record(
                        mesh,
                        "pn",
                        variant,
                        4.0,
                        0.001,
                        1.5 + mesh_i,
                        dn_rel=0.001,
                        dp_rel=0.005,
                        query_mode="near",
                    ),
                    _record(
                        mesh,
                        "pn",
                        variant,
                        5.0,
                        0.0005,
                        2.0 + mesh_i,
                        dn_rel=0.0005,
                        dp_rel=0.002,
                        query_mode="near",
                    ),
                ]
            )
    md = bw.render_markdown(
        recs,
        {"gpu": "test"},
        [bw.OP_BY_KEY["gg"]],
        [2.0, 4.0, 5.0],
        target_rel_rms=1e-2,
        charts_dir=tmp_path / "assets",
        chart_url_prefix="assets",
        report_mode="focused-dlp",
    )
    tables_at = md.index("## Tables")
    names = [p.name for p in (tmp_path / "assets").glob("*.svg")]
    equal = [n for n in names if n.endswith("dlp-equal-accuracy-mesh.svg")]
    beta_sweep = [n for n in names if n.endswith("dlp-beta-sweep.svg")]
    assert len(equal) == 1
    assert len(beta_sweep) == len(variants)
    assert len(names) == 1 + len(variants)
    sweep_svg = ((tmp_path / "assets") / beta_sweep[0]).read_text()
    assert "dL/dp Rel. RMS" in sweep_svg and "Time per call (ms)" in sweep_svg
    assert "Point-cloud adjoint API summary" in md[tables_at:]
    assert "`dL/dn` (normals)" in md[tables_at:]
    assert "`dL/dp` (positions)" in md[tables_at:]
    assert "near-surface" in md[tables_at:]


def test_render_for_output_preserves_usage_and_reading_preamble(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    output = tmp_path / "README.md"
    output.write_text(
        "# winder benchmarks\n\n## Using `bench_winder.py`\n\nGuide.\n\n- **GPU:** old\n"
    )
    mesh = tmp_path / "mesh.ply"
    rec = _record(mesh, "mesh", "reversed", 2.0, 0.005, 1.0)
    monkeypatch.setattr(
        bw, "render_markdown", lambda *a, **k: "# winder benchmarks\n\n- **GPU:** new\n"
    )
    bw.render_for_output(output, [rec], {}, bw.OPS, [2.0], None, None)
    rendered = output.read_text()
    assert rendered.startswith(
        "# winder benchmarks\n\n## Using `bench_winder.py`\n\nGuide.\n\n- **GPU:** new"
    )
    assert rendered.count("# winder benchmarks") == 1


def test_render_cross_variant_equal_accuracy_numeric_summary(tmp_path: Path):
    mesh = tmp_path / "mesh.ply"
    recs = [
        _record(mesh, "pn", variant, 2.0, rel, fast)
        for variant, rel, fast in [
            ("auto", 0.005, 1.0),
            ("reversed", 0.02, 1.5),
            ("twostage", 0.005, 1.0),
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
    assert "auto" in md
    assert "reversed" in md
    assert "twostage" in md
