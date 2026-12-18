# Changelog

All notable changes to `winder-surgery` are documented here.

## 0.1.0b1 (Beta Release)

- Initial standalone beta release of minimal-invasive GPU `winder` mesh surgery.
- Bundled in-memory C++17 / CGAL 6.x + TBB shared library (`libcgal_surgery.so`, zero subprocess / disk I/O).
- Four ergonomic modes (`auto`, `preserve`, `solid`, `cull_only`) via `repair_mesh()`, `repair_file()`, and the `winder-surgery` CLI.
- Pre-Stage 1 core-AABB scale & stray exterior AABB-inflating floater removal (`drop_ext_floaters="auto"`).
- Stage 1 SI-first invariant, manifold-sheet orientation & outward-sign repair, and GPU `winder` enclosed-component culling.
- Stage 2 localized exact CGAL autorefinement, conformal collar stitching, vectorized barycentric UV transfer, and flat-C++ Pass 2B fin pruning.
- Stage 3 practical manifold polish:
  - Stage 3C `winder`-guided attachment-site rim welding (fuses hovering open-base parts onto closed bodies).
  - Stage 3A local pinch edge, T-seam, and non-manifold vertex detachment with strict zero-SI rollback.
  - Stage 3B `winder`-guided small-hole closing (seals accidental pinholes on closed solids while leaving open meshes open).
- Exact in-memory CGAL geometric audit API (`audit_mesh()`) and standalone Three.js HTML cutaway comparison viewer (`--html-viewer`).
