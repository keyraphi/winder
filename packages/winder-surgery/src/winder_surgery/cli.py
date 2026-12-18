"""Command-line interface for `winder-surgery`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from .audit import audit_mesh, compute_preservation
from .core import SurgeryMode, repair_mesh
from .io import load_mesh, save_mesh
from .viewer import write_comparison_viewer


def _print_audit(title: str, aud: Any, extra: str = "") -> None:
    wt = "YES" if aud.is_watertight else "no"
    em = "YES" if aud.is_edge_manifold else "no"
    print(
        f"  {title:16s} | F={aud.n_f:7d} | SI={aud.si_pairs:5d} | "
        f"NME={aud.nonmanifold_edges:5d} | NMV={aud.nonmanifold_vertices:4d} | "
        f"BND={aud.boundary_edges:5d} | comp={aud.num_components:3d} | "
        f"EM={em:3s} WT={wt:3s}{extra}"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="winder-surgery",
        description="Minimal-invasive 3D mesh surgery via GPU Generalized Winding Numbers.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Input mesh file (.glb, .gltf, .obj, .ply, .stl, .off, .npz).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output mesh file (single-mode) or output directory (with --compare).",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "preserve", "solid", "cull_only"],
        default="auto",
        help="Surgical preset (default: auto).",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run all 4 surgical modes (cull_only, preserve, auto, solid) into output dir.",
    )
    parser.add_argument(
        "--html-viewer",
        action="store_true",
        help="Write standalone interactive Three.js viewer.html (with --compare or single mode).",
    )
    parser.add_argument(
        "--format",
        choices=["ply", "obj", "glb", "stl", "npz"],
        default="ply",
        help="Mesh output format when --compare is used (default: ply).",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Print exact CGAL 6.x before/after audit (SI, NME, NMV, BND, watertightness).",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="PyTorch CUDA device for `winder` (default: cuda).",
    )
    parser.add_argument(
        "--drop-ext-floaters",
        choices=["auto", "off"],
        default=None,
        help="Override exterior AABB-inflating floater filter.",
    )
    parser.add_argument(
        "--detach-pinches",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override Stage 3A local pinch/T-seam detachment.",
    )
    parser.add_argument(
        "--close-holes",
        choices=["auto", "off"],
        default=None,
        help="Override Stage 3B winder-guided small-hole closing.",
    )
    parser.add_argument(
        "--weld-attachments",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override Stage 3C winder-guided attachment-site rim welding.",
    )
    args = parser.parse_args(argv)

    loaded = load_mesh(args.input)
    overrides: dict[str, Any] = {
        "device": args.device,
        "drop_ext_floaters": args.drop_ext_floaters,
        "detach_pinches": args.detach_pinches,
        "close_holes": args.close_holes,
        "weld_attachments": args.weld_attachments,
    }

    if args.compare:
        out_dir: Path = args.output
        out_dir.mkdir(parents=True, exist_ok=True)
        in_aud = audit_mesh(loaded.vertices, loaded.faces)
        print(f"=== winder-surgery comparison: {loaded.name} ({args.input}) ===")
        _print_audit("input", in_aud)

        rows: list[dict[str, Any]] = [
            {
                "mode": "input",
                "untouched_exact_pct": 100.0,
                "uv_preserved_pct": 100.0 if loaded.face_uvs is not None else None,
                "time_ms": 0.0,
                **in_aud.to_dict(),
            }
        ]
        viewer_meshes = {"input": (loaded.vertices, loaded.faces, None)}

        modes: list[SurgeryMode] = ["cull_only", "preserve", "auto", "solid"]
        for m in modes:
            res = repair_mesh(
                loaded.vertices,
                loaded.faces,
                mode=m,
                face_uvs=loaded.face_uvs,
                **overrides,
            )
            save_mesh(
                out_dir / f"{loaded.name}_{m}.{args.format}",
                res.vertices,
                res.faces,
                face_uvs=res.face_uvs,
            )
            aud = audit_mesh(res.vertices, res.faces)
            pres = compute_preservation(
                loaded.vertices,
                loaded.faces,
                res.vertices,
                res.faces,
                uvs_ref=loaded.face_uvs,
                uvs_out=res.face_uvs,
            )
            t_ms = float(res.timings_ms["total_ms"])
            _print_audit(
                m,
                aud,
                f" | exact={pres['untouched_exact_pct']:5.1f}% | {t_ms:7.1f} ms",
            )
            rows.append(
                {
                    "mode": m,
                    "untouched_exact_pct": float(pres["untouched_exact_pct"]),
                    "uv_preserved_pct": pres["uv_preserved_pct"],
                    "time_ms": t_ms,
                    "stats": res.stats,
                    **aud.to_dict(),
                }
            )
            viewer_meshes[m] = (res.vertices, res.faces, res.face_tags)

        (out_dir / "summary.json").write_text(
            json.dumps({"input": str(args.input), "results": rows}, indent=2),
            encoding="utf-8",
        )
        if args.html_viewer:
            vp = write_comparison_viewer(
                out_dir / "viewer.html", loaded.name, rows, viewer_meshes
            )
            print(f"Wrote interactive viewer: {vp}")
        return 0

    # Single-file repair mode
    res = repair_mesh(
        loaded.vertices,
        loaded.faces,
        mode=args.mode,
        face_uvs=loaded.face_uvs,
        **overrides,
    )
    out_file = save_mesh(
        args.output, res.vertices, res.faces, face_uvs=res.face_uvs
    )
    t_ms = float(res.timings_ms["total_ms"])

    if args.audit or args.html_viewer:
        in_aud = audit_mesh(loaded.vertices, loaded.faces)
        out_aud = audit_mesh(res.vertices, res.faces)
        pres = compute_preservation(
            loaded.vertices,
            loaded.faces,
            res.vertices,
            res.faces,
            uvs_ref=loaded.face_uvs,
            uvs_out=res.face_uvs,
        )
        _print_audit("input", in_aud)
        _print_audit(
            args.mode,
            out_aud,
            f" | exact={pres['untouched_exact_pct']:5.1f}% | {t_ms:7.1f} ms",
        )
        if args.html_viewer:
            rows = [
                {"mode": "input", "untouched_exact_pct": 100.0, "time_ms": 0.0, **in_aud.to_dict()},
                {
                    "mode": args.mode,
                    "untouched_exact_pct": float(pres["untouched_exact_pct"]),
                    "time_ms": t_ms,
                    **out_aud.to_dict(),
                },
            ]
            vp = write_comparison_viewer(
                out_file.with_suffix(".viewer.html"),
                loaded.name,
                rows,
                {
                    "input": (loaded.vertices, loaded.faces, None),
                    args.mode: (res.vertices, res.faces, res.face_tags),
                },
            )
            print(f"Wrote interactive viewer: {vp}")
    else:
        print(
            f"Repaired {args.input} -> {out_file} "
            f"(F: {len(loaded.faces)} -> {len(res.faces)}, mode={args.mode}, {t_ms:.1f} ms)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
