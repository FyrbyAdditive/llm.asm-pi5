#!/usr/bin/env python3
"""LFM3's 4-bit rows (engine/matmul4.s assembled with LFM3) against NumPy, bit for bit.

The oracle's Q4_K vectors are for another header, so this build's kernel has
its own check: random rows in the file's form (tools/lfm3_export.py: K/2
bytes of codes, then eight fp16 scales for each 256 weights, a weight its
scale times (code - 8)), random vectors, and the kernel's arithmetic written
out here operation for operation: the quantised vector as engine/matmul.s
makes it, each fused multiply-add rounded once, the sums in the kernel's
order. Every float has to come out with the same bits.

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
    """quant_x: per block of 32 the values, the scale, and float(the values' sum) times the scale."""
    b = x.reshape(-1, 32)
    amax = np.abs(b).max(axis=1)
    xs = (amax * INV127).astype(f32)
    mult = np.where(amax > 0, f32(127) / np.where(amax > 0, amax, f32(1)), f32(0)).astype(f32)
    q = np.maximum(np.rint(b * mult[:, None]), -127).astype(np.int32)
    return q, xs, (q.sum(axis=1).astype(f32) * xs).astype(f32)


def rows(W, n, k, q, xs, xsum):
    """matmul4_range's rows for one vector."""
    b = np.frombuffer(W, np.uint8).reshape(n, k // 2 + k // 16)
    c = b[:, :k // 2].reshape(n, k // 64, 32)
    codes = np.stack([c & 15, c >> 4], axis=2).reshape(n, k // 32, 8, 4).astype(np.int32)
    d = np.ascontiguousarray(b[:, k // 2:]).view("<f2").astype(f32)                # [n, k/32]
    dots = (codes * q.reshape(k // 32, 8, 4)).sum(axis=3).astype(f32)             # four adjacent products a lane
    s = (d * xs).astype(f32)
    m = (d * f32(8)).astype(f32)
    acc = np.zeros((n, 4, 8), f32)
    low = np.zeros((n, 8), f32)
    for j in range(k // 32):
        if j % 8 == 0:
            low = fma(m[:, j:j + 8], xsum[None, j:j + 8], low)
        acc[:, j % 4] = fma(dots[:, j], s[:, j, None], acc[:, j % 4])
    t = ((acc[:, 0] + acc[:, 1]) + (acc[:, 2] + acc[:, 3])) - low
    return ((t[:, 0] + t[:, 1]) + (t[:, 2] + t[:, 3])) + ((t[:, 4] + t[:, 5]) + (t[:, 6] + t[:, 7]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--run", default="", help="command prefix, e.g. qemu-aarch64 -cpu cortex-a76")
    args = ap.parse_args()
    rng = np.random.default_rng(22)
    recs, want, names = [], [], []
    for n, k in ((48, 256), (33, 2048), (16, 7680), (7, 1024)):
        for case in range(6):
            codes = rng.integers(0, 16, (n, k // 64, 2, 32), dtype=np.uint8)
            d = (rng.standard_normal((n, k // 32)) * rng.uniform(0.001, 0.2)).astype(np.float16)    # either sign
            d[rng.integers(0, n), rng.integers(0, k // 32)] = 0
            x = (rng.standard_normal(k) * rng.uniform(0.05, 30)).astype(f32)
            if case == 1:
                x[rng.integers(0, k, 3)] *= 200                                     # outliers
            if case == 2:
                x[:64] = 0                                                         # blocks of zeros
            if case == 3:
                x = (x * 1e-4).astype(f32)                                         # small, as a convolution's are
            if case == 4:
                codes[:] = rng.choice(np.array([0, 15], np.uint8), codes.shape)    # the largest weights
            if case == 5:
                x = np.round(x * 3).astype(f32) / f32(3)                           # values that tie when rounded
            W = np.concatenate([(codes[:, :, 0] | codes[:, :, 1] << 4).reshape(n, k // 2),
                                d.astype("<f2").view(np.uint8).reshape(n, k // 16)], axis=1).tobytes()
            q, xs, xsum = quant(x)
            recs.append(record(26, [("b", 0), k], [x.tobytes()], k + k // 4))
            want.append(q.astype(np.int8).tobytes() + xs.tobytes() + xsum.tobytes())
            names.append(f"the vector, {k} values, case {case}")
            recs.append(record(28, [2, ("b", 0), ("b", 1), k, 0, n], [W, x.tobytes()], 4 * n))
            want.append(rows(W, n, k, q, xs, xsum).astype("<f4").tobytes())
            names.append(f"{n} rows of {k}, case {case}")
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
