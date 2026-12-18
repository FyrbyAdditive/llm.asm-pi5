#!/usr/bin/env python3
"""LFM3's 4-bit rows (engine/lfm3mm.s) against NumPy, bit for bit.

The oracle's Q4_K vectors are for another kernel, so this one has its own
check: random rows in the file's form (tools/lfm3_export.py: K/2 bytes of
codes in the kernel's order, then an fp16 scale for each 32 weights, a
weight its scale times (code - 8)), random vectors, and the kernel's arithmetic written out here
operation for operation: the quantised vector as engine/matmul.s makes it,
with its second copy in the order a batch takes it; each sub-block's sum an
integer; each fused multiply-add rounded once; the sums in the kernel's
order. Every float has to come out with the same bits, for one vector on the
rows as they lie and for batches of 2 to 48, which go four, two and one at a
time through chunks of one row and of 16,384 weights.

Usage: lfm3_kernel.py --driver build/test-lfm3/kt [--run "qemu-aarch64 -cpu cortex-a76"]
"""
import argparse
import os
import shlex
import struct
import subprocess
import sys

import numpy as np

f32, f64 = np.float32, np.float64
INV127 = np.frombuffer(struct.pack("<I", 0x3C010204), f32)[0]


def record(op, args, bufs, out_len):
    """A tests/kt.s record: ('b', i) in args is buffer i's offset."""
    offs, blob, at = [], b"", 32 + 96
    for b in bufs:
        offs.append(at + len(blob))
        blob += b + b"\0" * (-len(b) % 64)
    out_off = at + len(blob)
    a = [offs[x[1]] if isinstance(x, tuple) else x for x in args]
    a += [0] * (12 - len(a))
    total = out_off + out_len + (-out_len % 64)
    return struct.pack("<4Q12Q", op, total, out_off, out_len, *a) + blob + b"\0" * (total - out_off)


def fma(a, b, c):
    """float32(a * b + c), rounded once: the sum in float64 rounded to odd, then to float32."""
    p = a.astype(f64) * b.astype(f64)           # exact: 24 bits by 24
    c = np.broadcast_to(c.astype(f64), p.shape)
    s = p + c
    t = s - p
    e = (p - (s - t)) + (c - t)                 # what the sum's rounding lost, exactly
    odd = (s.view(np.int64) & 1) != 0
    s = np.where((e != 0) & ~odd, np.nextafter(s, np.where(e > 0, np.inf, -np.inf)), s)
    return s.astype(f32)


def quant(x):
    """quant_x: per block of 32 the values and the scale, and both again as g_xt has them."""
    b = x.reshape(-1, 32)
    amax = np.abs(b).max(axis=1)
    xs = (amax * INV127).astype(f32)
    mult = np.where(amax > 0, f32(127) / np.where(amax > 0, amax, f32(1)), f32(0)).astype(f32)
    q = np.maximum(np.rint(b * mult[:, None]), -127).astype(np.int32)
    # a four of sub-blocks: eight sixteens, sixteen t the values 4t to 4t + 3 of each in turn; then the scales
    t = q.astype(np.int8).reshape(-1, 4, 8, 4).transpose(0, 2, 1, 3).reshape(-1, 128)
    xt = b"".join(t[u].tobytes() + xs[4 * u:4 * u + 4].tobytes() for u in range(len(t)))
    return q, xs, xt


def rows(W, n, k, q, xs):
    """matmul4_range's rows for one vector."""
    b = np.frombuffer(W, np.uint8).reshape(n, k // 2 + k // 16)
    c = b[:, :k // 2].reshape(n, k // 128, 4, 4, 4)                                # [four][i][l][t]
    codes = np.stack([c & 15, c >> 4 ^ 8], axis=4).transpose(0, 1, 3, 2, 4, 5)   # [four][l][i][half][t]
    codes = codes.reshape(n, k // 32, 32).astype(np.int32) - 8
    d = np.ascontiguousarray(b[:, k // 2:]).view("<f2").astype(f32)                # [n, k/32]
    dots = (codes * q.reshape(k // 32, 32)).sum(axis=2).astype(f32)               # a sub-block's sum, exact
    s = (d * xs).astype(f32)
    acc = np.zeros((n, 4), f32)
    for j in range(k // 32):
        acc[:, j % 4] = fma(dots[:, j], s[:, j], acc[:, j % 4])
    return (acc[:, 0] + acc[:, 1]) + (acc[:, 2] + acc[:, 3])


def weights(rng, n, k, largest=False):
    codes = rng.integers(0, 16, (n, k // 2, 2), dtype=np.uint8)                   # a byte's halves
    if largest:
        codes[:] = rng.choice(np.array([0, 15], np.uint8), codes.shape)
    d = (rng.standard_normal((n, k // 32)) * rng.uniform(0.001, 0.2)).astype(np.float16)    # either sign
    d[rng.integers(0, n), rng.integers(0, k // 32)] = 0
    return np.concatenate([codes[:, :, 0] | (codes[:, :, 1] ^ 8) << 4,
                           d.astype("<f2").view(np.uint8).reshape(n, k // 16)], axis=1).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--run", default="", help="command prefix, e.g. qemu-aarch64 -cpu cortex-a76")
    args = ap.parse_args()
    rng = np.random.default_rng(22)
    recs, want, names = [], [], []
    for n, k in ((48, 256), (33, 2048), (16, 7680), (7, 1024)):
        for case in range(6):
            W = weights(rng, n, k, case == 4)                                       # 4: the largest weights
            x = (rng.standard_normal(k) * rng.uniform(0.05, 30)).astype(f32)
            if case == 1:
                x[rng.integers(0, k, 3)] *= 200                                     # outliers
            if case == 2:
                x[:64] = 0                                                         # blocks of zeros
            if case == 3:
                x = (x * 1e-4).astype(f32)                                         # small, as a convolution's are
            if case == 5:
                x = np.round(x * 3).astype(f32) / f32(3)                           # values that tie when rounded
            q, xs, xt = quant(x)
            recs.append(record(26, [("b", 0), k], [x.tobytes()], 2 * k + k // 4))
            want.append(q.astype(np.int8).tobytes() + xs.tobytes() + xt)
            names.append(f"the vector, {k} values, case {case}")
            recs.append(record(28, [2, ("b", 0), ("b", 1), k, 0, n], [W, x.tobytes()], 4 * n))
            want.append(rows(W, n, k, q, xs).astype("<f4").tobytes())
            names.append(f"{n} rows of {k}, case {case}")
    for n, k, vs in ((19, 256, (2, 3, 4, 7)), (11, 2048, (2, 3, 5, 6, 33)), (5, 7680, (3, 7, 21, 22, 48)), (9, 1024, (20, 31))):
        for v in vs:
            W = weights(rng, n, k)
            x = (rng.standard_normal((v, k)) * rng.uniform(0.05, 30, (v, 1))).astype(f32)
            recs.append(record(30, [v, ("b", 0), ("b", 1), k, 0, n], [W, x.tobytes()], 4 * n * v))
            want.append(b"".join(rows(W, n, k, *quant(x[i])[:2]).astype("<f4").tobytes() for i in range(v)))
            names.append(f"{n} rows of {k}, a batch of {v}")
    r = subprocess.run(shlex.split(args.run) + [os.path.abspath(args.driver)], input=b"".join(recs), capture_output=True)
    if r.returncode:
        sys.exit(f"driver exit status {r.returncode}")
    at, bad = 0, []
    for name, w in zip(names, want):
        if r.stdout[at:at + len(w)] != w:
            bad.append(name)
        at += len(w)
    if bad:
        print(f"  FAIL  LFM3's 4-bit rows: {len(bad)} of {len(want)} cases differ, first: {bad[0]}")
    else:
        print(f"  ok    LFM3's 4-bit rows and their vector: {len(want)} cases, every bit NumPy's")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
