"""Gradient-descent with `winder.torch`: fit a source mesh + smoothing epsilon
to a target mesh by matching winding-number fields (scalar), plus a payload-color
example. Run: `python torch_winding_optimization.py`."""

import numpy as np
import torch
import trimesh

from winder.torch import payload_mesh, winding_mesh

DEVICE = torch.device("cuda")
EPS = 0.004


def query_grid(bounds, n=7, pad=0.15, device=DEVICE):
    lo, hi = bounds
    lo = torch.tensor(lo, device=device)
    hi = torch.tensor(hi, device=device)
    padlen = pad * (hi - lo + 1e-9)
    lo = lo - padlen
    hi = hi + padlen
    g = [torch.linspace(lo[k], hi[k], n, device=device) for k in range(3)]
    GX, GY, GZ = torch.meshgrid(*g, indexing="ij")
    return torch.stack([GX, GY, GZ], -1).reshape(-1, 3).float()


def mesh_tensors(m):
    v = torch.tensor(np.asarray(m.vertices, np.float32), device=DEVICE)
    f = torch.tensor(np.asarray(m.faces, np.uint32), device=DEVICE, dtype=torch.uint32)
    return v, f


def main():
    torch.manual_seed(0)
    source = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    target = trimesh.creation.icosphere(subdivisions=3, radius=1.05)

    src_v, src_f = mesh_tensors(source)
    tgt_v, tgt_f = mesh_tensors(target)
    queries = query_grid(source.bounds, n=7)

    # ---- shape optimization: move source vertices (+ epsilon) toward target shape ----
    with torch.no_grad():
        W_tgt = winding_mesh(tgt_v, tgt_f, queries, epsilon=EPS)

    v = src_v.clone().requires_grad_(True)
    epsilon = torch.tensor(
        0.1, device=DEVICE, requires_grad=True
    )  # source smoothing; target stays EPS
    opt = torch.optim.Adam([v, epsilon], lr=1e-2)
    print("--- shape + epsilon optimization (winding match) ---")
    for step in range(50):
        opt.zero_grad(set_to_none=True)
        W = winding_mesh(v, src_f, queries, epsilon=epsilon)
        loss = 0.5 * (W - W_tgt).pow(2).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            epsilon.clamp_(1e-3, 0.5)
        if step % 10 == 0 or step == 49:
            print(f"step {step:3d}  loss={loss.item():.6f}  eps={epsilon.item():.4f}")
    print("epsilon_source ->", epsilon.item(), "(target epsilon", EPS, ")")

    # ---- payload optimization: recolor source triangles to match a target field ----
    n_tri = len(source.faces)
    D = 3
    tgt_payload = torch.rand(n_tri, D, device=DEVICE)
    tgt_payload_src = tgt_payload
    tgt_field = payload_mesh(
        src_v.detach(), src_f, tgt_payload_src, queries, epsilon=EPS
    )

    payload = torch.zeros(n_tri, D, device=DEVICE, requires_grad=True)
    opt = torch.optim.Adam([payload], lr=5e-2)
    print("--- payload (RGB) optimization, payload-copy target ---")
    for step in range(50):
        opt.zero_grad(set_to_none=True)
        out = payload_mesh(src_v.detach(), src_f, payload, queries, epsilon=EPS)
        loss = 0.5 * (out - tgt_field).pow(2).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            payload.clamp_(0.0, 1.0)
        if step % 10 == 0 or step == 49:
            print(f"step {step:3d}  loss={loss.item():.6f}")


if __name__ == "__main__":
    main()
