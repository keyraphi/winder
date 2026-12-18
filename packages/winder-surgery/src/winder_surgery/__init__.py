"""`winder-surgery`: Minimal-Invasive 3D Mesh Surgery via GPU Generalized Winding Numbers."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from .audit import MeshAudit, audit_mesh, compute_preservation
from .core import (
    SurgeryConfig,
    SurgeryMode,
    SurgeryResult,
    repair_file,
    repair_mesh,
    run_winder_surgery,
)
from .io import LoadedMesh, compact_vertices, load_mesh, save_mesh
from .viewer import write_comparison_viewer

try:
    __version__ = version("winder-surgery")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.1.0b1"

__all__ = [
    "__version__",
    "LoadedMesh",
    "MeshAudit",
    "SurgeryConfig",
    "SurgeryMode",
    "SurgeryResult",
    "audit_mesh",
    "compact_vertices",
    "compute_preservation",
    "load_mesh",
    "repair_file",
    "repair_mesh",
    "run_winder_surgery",
    "save_mesh",
    "write_comparison_viewer",
]
