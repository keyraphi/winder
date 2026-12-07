"""Gradient-descent with `winder.jax`. Requires a JAX CUDA build.

Run: `CUDA_VISIBLE_DEVICES=1 python jax_winding_optimization.py`."""

import numpy as np
import jax
import jax.numpy as jnp
import trimesh

from winder.jax import payload_mesh, winding_mesh

EPS = 0.004


def query_grid(bounds, n=7, pad=0.15):
    lo, hi = bounds
    lo = jnp.array(lo)
    hi = jnp.array(hi)
    padlen = pad * (hi - lo + 1e-9)
    lo = lo - padlen
    hi = hi + padlen
    g = [jnp.linspace(lo[k], hi[k], n) for k in range(3)]
    GX, GY, GZ = jnp.meshgrid(*g, indexing="ij")
    return jnp.stack([GX, GY, GZ], -1).reshape(-1, 3).astype(jnp.float32)


def main():
    key = jax.random.PRNGKey(0)
    source = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    target = trimesh.creation.icosphere(subdivisions=3, radius=1.05)

    src_v = jnp.array(np.asarray(source.vertices, np.float32))
    src_f = jnp.array(np.asarray(source.faces, np.uint32))
    tgt_v = jnp.array(np.asarray(target.vertices, np.float32))
    tgt_f = jnp.array(np.asarray(target.faces, np.uint32))
    queries = query_grid(source.bounds, n=7)

    W_tgt = winding_mesh(tgt_v, tgt_f, queries, epsilon=EPS)

    def shape_loss(v, eps):
        return (
            0.5
            * jnp.square(winding_mesh(v, src_f, queries, epsilon=eps) - W_tgt).mean()
        )

    v = src_v
    eps = jnp.float32(0.1)
    lr = 1e-2
    lr_eps = 1e-1
    print("--- shape + epsilon optimization (winding match) ---")
    grad_fn = jax.value_and_grad(shape_loss, argnums=(0, 1))
    for step in range(50):
        L, (gv, ge) = grad_fn(v, eps)
        v = v - lr * gv
        eps = jnp.clip(eps - lr_eps * ge, 1e-3, 0.5)
        if step % 10 == 0 or step == 49:
            print(f"step {step:3d}  loss={L.item():.6f}  eps={eps.item():.4f}")
    print("epsilon_source ->", eps.item(), "(target epsilon", EPS, ")")

    n_tri = len(source.faces)
    D = 3
    key, sub = jax.random.split(key)
    tgt_payload = jax.random.uniform(sub, (n_tri, D), jnp.float32)
    tgt_field = payload_mesh(src_v, src_f, tgt_payload, queries, epsilon=EPS)

    def payload_loss(p):
        return (
            0.5
            * jnp.square(
                payload_mesh(src_v, src_f, p, queries, epsilon=EPS) - tgt_field
            ).mean()
        )

    p = jnp.zeros((n_tri, D), jnp.float32)
    pgrad = jax.value_and_grad(payload_loss)
    print("--- payload (RGB) optimization, payload-copy target (Adam) ---")
    lr_p = 5e-2
    beta1 = 0.9
    beta2 = 0.999
    adam_eps = 1e-8
    m = jnp.zeros_like(p)
    v = jnp.zeros_like(p)
    t = 0
    for step in range(50):
        L, g = pgrad(p)
        t += 1
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        mh = m / (1 - beta1**t)
        vh = v / (1 - beta2**t)
        p = jnp.clip(p - lr_p * mh / (jnp.sqrt(vh) + adam_eps), 0.0, 1.0)
        if step % 10 == 0 or step == 49:
            print(f"step {step:3d}  loss={L.item():.6f}")


if __name__ == "__main__":
    main()
