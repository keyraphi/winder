"""CuPy output buffers for `winder`. No torch. Caller owns CUDA memory + stream.

Requires `pip install cupy-cuda13x`.
Run: `CUDA_VISIBLE_DEVICES=1 python cupy_winding_optimization.py`.

`winder` writes into caller-allocated, writable, C-contiguous CUDA float32
outputs in place on your stream; no extra copy, no winder-managed output.
JAX handoff (if wanted): `jax.dlpack.from_dlpack(out)` + `jax.block_until_ready`;
JAX can read CuPy-owned output; keep `out` alive; JAX arrays themselves are not
writable winder outputs.

Stream handle `stream=s`. `s = stream.ptr` (`cp.cuda.Stream.null` -> 0;
`stream=0` = default/null stream; NOT `stream.ptr.handle`. `cp.cuda.Stream()`
fresh non-null. `.ptr`. `sync`.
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
    lo = lo.get() if isinstance(lo, cp.ndarray) else np.asarray(lo)
    hi = hi.get() if isinstance(hi, cp.ndarray) else np.asarray(hi)
    padlen = pad * (hi - lo + 1e-9)
    lo = lo - padlen
    hi = hi + padlen
    g = [np.linspace(lo[k], hi[k], n) for k in range(3)]
    a, b, c = np.meshgrid(*g, indexing="ij")
    return np.stack([a, b, c], -1).reshape(-1, 3).astype(np.float32)


def main():
    V_np = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    F_np = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.uint32)
    Qn = query_grid([V_np.min(0), V_np.max(0)], n=7)
    M = len(Qn)
    N = len(F_np)
    D = 3
    stream = cp.cuda.Stream()
    stream_handle = stream.ptr
    beta = -1.0
    with stream:
        v = cp.asarray(V_np)
        i = cp.asarray(F_np)
        q = cp.asarray(Qn)

        # scalar winding number
        out = cp.empty((M,), dtype=cp.float32)
        field = winder.WindingField(v, i, stream=stream_handle)
        field.evaluate(q, out, beta, EPS, stream_handle)

        # per-triangle payload field (D=3 RGB)
        payload = cp.asarray(np.random.default_rng(0).random((N, D)).astype(np.float32))
        out_payload = cp.empty((M, D), dtype=cp.float32)
        pfield = winder.PayloadField(v, i, payload, stream=stram_handle)
        pfield.evaluate(q, out_payload, beta, EPS, stream_handle, True)

        stream.synchronize()  # before host reuse / lifetime end
        print("winding[0:5]:", cp.asnumpy(out)[:5])
        print("payload[0]:", cp.asnumpy(out_payload)[0])

    stream.synchronize()
    del pfield, payload, out_payload, field, out, q, i, v, stream_handle, stream


if __name__ == "__main__":
    main()
