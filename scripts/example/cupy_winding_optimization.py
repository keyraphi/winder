"""CuPy + `winder`, NO torch. Caller-allocated CUDA outputs + caller-owned stream.

Requires `pip install cupy-cuda13x`. 
Run `CUDA_VISIBLE_DEVICES=1 python cupy_winding_optimization.py`. 
`winder` writes into CuPy buffers on the CUDA stream you pass; CuPy owns memory. 
"""

import numpy as np

import winder

try:
    import cupy as cp
except ImportError as e:
    raise SystemExit("Install CuPy, e.g. `pip install cupy-cuda13x`.") from e

EPS = 0.004

def query_grid(bounds, n=7, pad=0.15):
    lo, hi = bounds
    lo = lo.get() if isinstance(lo, cp.ndarray) else np.asarray(lo); hi = hi.get() if isinstance(hi, cp.ndarray) else np.asarray(hi)
    padlen = pad * (hi - lo + 1e-9); lo = lo - padlen; hi = hi + padlen
    g = [np.linspace(lo[k], hi[k], n) for k in range(3)]; a, b, c = np.meshgrid(*g, indexing="ij")
    return np.stack([a, b, c], -1).reshape(-1, 3).astype(np.float32)

def main():
    V_np = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], np.float32); F_np = np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]], np.uint32)
    Qn = query_grid([V_np.min(0), V_np.max(0)], n=7); M = len(Qn); N = len(F_np); D = 3
    stream = cp.cuda.Stream(); sh = stream.ptr
    with stream:
        v = cp.asarray(V_np); i = cp.asarray(F_np); q = cp.asarray(Qn)
        out = cp.empty((M,), dtype=cp.float32)
        winder.WindingField(v, i, stream=sh).compute(q, out, -1.0, EPS, sh); stream.synchronize()
        print("winding[0:5]:", cp.asnumpy(out)[:5])

if __name__ == "__main__":
    main()
