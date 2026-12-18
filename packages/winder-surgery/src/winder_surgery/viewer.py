"""Standalone interactive Three.js HTML viewer for `winder-surgery` results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np


def _quantize_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    center: np.ndarray,
    scale: float,
    *,
    max_faces: int = 18_000,
    face_tags: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    V = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    F = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    tags = np.asarray(face_tags, dtype=np.uint8) if face_tags is not None else None
    if len(F) > max_faces and max_faces > 0:
        try:
            import open3d as o3d
            from scipy.spatial import cKDTree

            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(V)
            mesh.triangles = o3d.utility.Vector3iVector(F)
            if len(F) > 6 * max_faces:
                L_ext = float((V.max(axis=0) - V.min(axis=0)).max())
                dec = mesh.simplify_vertex_clustering(
                    voxel_size=max(L_ext / 140.0, 1e-6),
                    contraction=o3d.geometry.SimplificationContraction.Quadric,
                )
                dec.remove_degenerate_triangles()
            else:
                dec = mesh.simplify_quadric_decimation(
                    target_number_of_triangles=int(max_faces),
                    boundary_weight=100.0,
                )
            dec.remove_unreferenced_vertices()
            v_dec = np.asarray(dec.vertices, dtype=np.float64)
            f_dec = np.asarray(dec.triangles, dtype=np.int32)
            if len(f_dec) > 0:
                if tags is not None:
                    orig_c = V[F].mean(axis=1)
                    dec_c = v_dec[f_dec].mean(axis=1)
                    _, nn_f = cKDTree(orig_c).query(dec_c, k=1)
                    tags = tags[nn_f]
                V, F = v_dec, f_dec
        except Exception:
            pass

    v_norm = (V - center[None, :]) / max(scale, 1e-12)
    v_i16 = np.clip(np.rint(v_norm * 30000.0), -32767, 32767).astype(np.int16)
    out: dict[str, Any] = {
        "n_v": int(len(V)),
        "n_f": int(len(F)),
        "q": 1.0 / 30000.0,
        "v": v_i16.reshape(-1).tolist(),
        "f": F.reshape(-1).tolist(),
    }
    if tags is not None:
        out["tags"] = tags.reshape(-1).tolist()
    return out


def write_comparison_viewer(
    out_path: str | Path,
    mesh_name: str,
    rows: list[dict[str, Any]],
    meshes: dict[str, tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
    *,
    max_faces: int = 18_000,
) -> Path:
    """Write a standalone interactive Three.js viewer comparing surgery modes."""
    all_v = [np.asarray(v, dtype=np.float64).reshape(-1, 3) for v, _, _ in meshes.values() if len(v) > 0]
    stacked = np.vstack(all_v) if all_v else np.zeros((1, 3), dtype=np.float64)
    lo, hi = stacked.min(axis=0), stacked.max(axis=0)
    center = 0.5 * (lo + hi)
    scale = max(float(np.max(hi - lo) * 0.5), 1e-12)

    viewer_meshes = {
        name: _quantize_mesh(v, f, center, scale, max_faces=max_faces, face_tags=tags)
        for name, (v, f, tags) in meshes.items()
    }
    payload_json = json.dumps(
        {"name": mesh_name, "rows": rows, "meshes": viewer_meshes},
        separators=(",", ":"),
    )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>winder-surgery Viewer — {mesh_name}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif; background: #0f172a; color: #e2e8f0; display: flex; height: 100vh; overflow: hidden; }}
  #sidebar {{ width: 410px; background: #1e293b; border-right: 1px solid #334155; padding: 14px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; }}
  #canvas-wrap {{ flex: 1; position: relative; }}
  h1 {{ font-size: 16px; margin: 0; color: #f8fafc; }}
  .sub {{ font-size: 12px; color: #94a3b8; }}
  .btn-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  button {{ padding: 7px 9px; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: #e2e8f0; cursor: pointer; font-size: 12px; text-align: left; }}
  button:hover {{ border-color: #38bdf8; }}
  button.active {{ background: #0284c7; border-color: #38bdf8; color: #fff; font-weight: 600; }}
  .ctrl {{ background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 10px; font-size: 12px; display: flex; flex-direction: column; gap: 8px; }}
  label {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; }}
  input[type=range] {{ width: 170px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11px; }}
  th, td {{ padding: 4px 5px; border-bottom: 1px solid #334155; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: #94a3b8; font-weight: 600; }}
  tr.selected {{ background: rgba(2,132,199,0.25); }}
  .legend {{ display: flex; gap: 10px; font-size: 11px; flex-wrap: wrap; }}
  .swatch {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }}
  #hud {{ position: absolute; top: 12px; left: 12px; background: rgba(15,23,42,0.82); border: 1px solid #334155; padding: 8px 12px; border-radius: 8px; font-size: 12px; pointer-events: none; }}
</style>
</head>
<body>
<div id="sidebar">
  <div>
    <h1>winder-surgery Comparison</h1>
    <div class="sub">Input: <strong>{mesh_name}</strong></div>
  </div>
  <div class="btn-grid" id="method-btns"></div>
  <div class="ctrl">
    <label><span>Wireframe overlay</span><input type="checkbox" id="chk-wire" /></label>
    <label><span>Surgical tag colors</span><input type="checkbox" id="chk-tags" checked /></label>
    <label><span>Double-sided shading</span><input type="checkbox" id="chk-dbl" checked /></label>
    <label><span>X-Clip cutaway</span><input type="range" id="rng-clip" min="-1.1" max="1.1" step="0.01" value="1.1" /></label>
    <div class="legend">
      <span><span class="swatch" style="background:#60a5fa"></span>Untouched (bit-exact)</span>
      <span><span class="swatch" style="background:#f59e0b"></span>Flipped in-place</span>
      <span><span class="swatch" style="background:#10b981"></span>Locally repaired</span>
    </div>
  </div>
  <div>
    <table>
      <thead><tr><th>Mode</th><th>Faces</th><th>Pres%</th><th>SI</th><th>NME</th><th>BND</th><th>ms</th></tr></thead>
      <tbody id="metrics-body"></tbody>
    </table>
  </div>
</div>
<div id="canvas-wrap">
  <div id="hud">Drag to orbit · Scroll to zoom · Right-drag to pan</div>
</div>
<script type="importmap">
{{"imports": {{"three": "https://unpkg.com/three@0.160.0/build/three.module.js", "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"}}}}
</script>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';

const DATA = {payload_json};
const wrap = document.getElementById('canvas-wrap');
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0f172a);
const camera = new THREE.PerspectiveCamera(45, wrap.clientWidth / wrap.clientHeight, 0.01, 100);
camera.position.set(1.8, 1.3, 2.2);

const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setSize(wrap.clientWidth, wrap.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.localClippingEnabled = true;
wrap.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

scene.add(new THREE.AmbientLight(0xffffff, 0.55));
const dir1 = new THREE.DirectionalLight(0xffffff, 0.9);
dir1.position.set(3, 5, 4);
scene.add(dir1);
const dir2 = new THREE.DirectionalLight(0x93c5fd, 0.45);
dir2.position.set(-4, -2, -3);
scene.add(dir2);

const clipPlane = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 1.1);
let activeGroup = null;
let currentMethod = Object.keys(DATA.meshes)[0];

function buildMeshGroup(mdata, useTags, showWire, dblSide) {{
  const group = new THREE.Group();
  const nF = mdata.n_f, q = mdata.q, vSrc = mdata.v, fSrc = mdata.f, tags = mdata.tags || null;
  const pos = new Float32Array(nF * 9);
  const col = new Float32Array(nF * 9);
  const palette = [[0.376, 0.647, 0.980], [0.961, 0.620, 0.043], [0.063, 0.725, 0.506]];
  const defCol = [0.78, 0.84, 0.92];
  for (let i = 0; i < nF; i++) {{
    const t = (useTags && tags) ? palette[Math.min(tags[i], 2)] : defCol;
    for (let k = 0; k < 3; k++) {{
      const vi = fSrc[3 * i + k];
      pos[9 * i + 3 * k] = vSrc[3 * vi] * q;
      pos[9 * i + 3 * k + 1] = vSrc[3 * vi + 1] * q;
      pos[9 * i + 3 * k + 2] = vSrc[3 * vi + 2] * q;
      col[9 * i + 3 * k] = t[0];
      col[9 * i + 3 * k + 1] = t[1];
      col[9 * i + 3 * k + 2] = t[2];
    }}
  }}
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  geo.computeVertexNormals();
  const mat = new THREE.MeshStandardMaterial({{
    vertexColors: true, roughness: 0.45, metalness: 0.08,
    side: dblSide ? THREE.DoubleSide : THREE.FrontSide,
    clippingPlanes: [clipPlane], flatShading: true,
  }});
  group.add(new THREE.Mesh(geo, mat));
  if (showWire) {{
    const wmat = new THREE.MeshBasicMaterial({{ color: 0x0f172a, wireframe: true, transparent: true, opacity: 0.35, clippingPlanes: [clipPlane] }});
    group.add(new THREE.Mesh(geo, wmat));
  }}
  return group;
}}

function renderActive() {{
  if (activeGroup) scene.remove(activeGroup);
  const mdata = DATA.meshes[currentMethod];
  if (!mdata) return;
  activeGroup = buildMeshGroup(
    mdata,
    document.getElementById('chk-tags').checked,
    document.getElementById('chk-wire').checked,
    document.getElementById('chk-dbl').checked,
  );
  scene.add(activeGroup);
  document.querySelectorAll('#method-btns button').forEach(b => b.classList.toggle('active', b.dataset.m === currentMethod));
  document.querySelectorAll('#metrics-body tr').forEach(r => r.classList.toggle('selected', r.dataset.m === currentMethod));
}}

const btnWrap = document.getElementById('method-btns');
const tbody = document.getElementById('metrics-body');
DATA.rows.forEach(row => {{
  if (DATA.meshes[row.mode]) {{
    const b = document.createElement('button');
    b.textContent = row.mode;
    b.dataset.m = row.mode;
    b.onclick = () => {{ currentMethod = row.mode; renderActive(); }};
    btnWrap.appendChild(b);
  }}
  const tr = document.createElement('tr');
  tr.dataset.m = row.mode;
  tr.onclick = () => {{ if (DATA.meshes[row.mode]) {{ currentMethod = row.mode; renderActive(); }} }};
  tr.innerHTML = `<td>${{row.mode}}</td><td>${{row.n_f}}</td><td>${{row.untouched_exact_pct.toFixed(1)}}%</td><td>${{row.si_pairs}}</td><td>${{row.nonmanifold_edges}}</td><td>${{row.boundary_edges}}</td><td>${{row.time_ms.toFixed(1)}}</td>`;
  tbody.appendChild(tr);
}});

['chk-wire', 'chk-tags', 'chk-dbl'].forEach(id => document.getElementById(id).addEventListener('change', renderActive));
document.getElementById('rng-clip').addEventListener('input', e => {{ clipPlane.constant = parseFloat(e.target.value); }});
window.addEventListener('resize', () => {{
  camera.aspect = wrap.clientWidth / wrap.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(wrap.clientWidth, wrap.clientHeight);
}});

renderActive();
(function animate() {{ requestAnimationFrame(animate); controls.update(); renderer.render(scene, camera); }})();
</script>
</body>
</html>"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
