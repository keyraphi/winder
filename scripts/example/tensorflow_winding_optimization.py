"""Gradient-descent with `winder.tensorflow`. Requires TensorFlow GPU.

Run: `CUDA_VISIBLE_DEVICES=1 python tensorflow_winding_optimization.py`."""

import numpy as np
import tensorflow as tf
import trimesh

from winder.tensorflow import payload_mesh, winding_mesh

EPS = 0.004


def query_grid(bounds, n=7, pad=0.15):
    lo, hi = bounds
    lo = tf.constant(lo, tf.float32)
    hi = tf.constant(hi, tf.float32)
    padlen = pad * (hi - lo + 1e-9)
    lo = lo - padlen
    hi = hi + padlen
    g = [tf.linspace(lo[k], hi[k], n) for k in range(3)]
    GX, GY, GZ = tf.meshgrid(*g, indexing="ij")
    return tf.reshape(tf.stack([GX, GY, GZ], -1), (-1, 3))


def main():
    source = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    target = trimesh.creation.icosphere(subdivisions=3, radius=1.05)

    src_v0 = np.asarray(source.vertices, np.float32)
    src_f = tf.constant(np.asarray(source.faces, np.uint32))
    tgt_v = tf.constant(np.asarray(target.vertices, np.float32))
    tgt_f = tf.constant(np.asarray(target.faces, np.uint32))
    queries = query_grid(source.bounds, n=7)

    W_tgt = winding_mesh(tgt_v, tgt_f, queries, epsilon=EPS)

    v = tf.Variable(src_v0)
    epsilon = tf.Variable(0.1)
    lr = 1e-2
    lr_eps = 1e-1
    opt = tf.keras.optimizers.Adam(lr)
    opt_eps = tf.keras.optimizers.Adam(lr_eps)
    print("--- shape + epsilon optimization (winding match) ---")
    for step in range(50):
        with tf.GradientTape() as tape:
            W = winding_mesh(v, src_f, queries, epsilon=epsilon)
            loss = 0.5 * tf.reduce_mean(tf.square(W - W_tgt))
        gv, ge = tape.gradient(loss, [v, epsilon])
        opt.apply_gradients([(gv, v)])
        opt_eps.apply_gradients([(ge, epsilon)])
        epsilon.assign(tf.clip_by_value(epsilon, 1e-3, 0.5))
        if step % 10 == 0 or step == 49:
            print(f"step {step:3d}  loss={loss.numpy():.6f}  eps={epsilon.numpy():.4f}")
    print("epsilon_source ->", float(epsilon.numpy()), "(target epsilon", EPS, ")")

    n_tri = len(source.faces)
    D = 3
    rng = np.random.default_rng(0)
    tgt_payload = tf.constant(rng.random((n_tri, D)).astype(np.float32))
    src_f32 = tf.constant(src_v0)
    tgt_field = payload_mesh(src_f32, src_f, tgt_payload, queries, epsilon=EPS)

    payload = tf.Variable(tf.zeros((n_tri, D)))
    opt_p = tf.keras.optimizers.Adam(5e-2)
    print("--- payload (RGB) optimization, payload-copy target ---")
    for step in range(50):
        with tf.GradientTape() as tape:
            out = payload_mesh(src_f32, src_f, payload, queries, epsilon=EPS)
            loss = 0.5 * tf.reduce_mean(tf.square(out - tgt_field))
        gp = tape.gradient(loss, payload)
        opt_p.apply_gradients([(gp, payload)])
        payload.assign(tf.clip_by_value(payload, 0.0, 1.0))
        if step % 10 == 0 or step == 49:
            print(f"step {step:3d}  loss={loss.numpy():.6f}")


if __name__ == "__main__":
    main()
