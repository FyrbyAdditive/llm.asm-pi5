#!/usr/bin/env python3
"""MiniCPM5's own routines (engine/cpm5mm.s) against NumPy, bit for bit.

The engine's arithmetic is llama.cpp's (docs/DESIGN.md, D27), and what holds
the whole of it to llama.cpp is the recordings. This holds each routine to
the same arithmetic written out here operation for operation, each fused
multiply-add rounded once, on random inputs and on the ones that are hard: a
vector's outliers, zeros and ties, the largest weights. The rows are built in
the vendor's form and laid out by tools/cpm5_export.py, so the file's layout
is held too. The routines the images share with LFM3's are held by
tests/lfm3_kernel.py --shared. With REFS=4b in the environment the routines
are Qwen3-4B's image's (D30), which is on this engine: that model's widths,
its embedding's row, which is a 6-bit one, LFM3's rotation of a head's
halves, and four heads to a kv head.

  the vector       quantised a block of 256 (llama.cpp's Q8_K), as a vector on
                   its own lies
  the 4-bit rows   one vector on the rows as they lie and batches of 2 to 48
  the 6-bit rows   the same, a row's product fused into its sum or rounded
                   first by where llama.cpp would have had the vector in its
                   call
  the embedding    a row of the vendor's blocks as floats (Qwen3-4B: a 6-bit
                   row as it lies)
  the rotation     of adjacent pairs (Qwen3-4B: of a head's halves)
  attention        sixteen heads on two kv heads (Qwen3-4B: on four)

Usage: cpm5_kernel.py --driver build/test-cpm5-1b/kt [--run "qemu-aarch64 -cpu cortex-a76"]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import cpm5_export as X
from lfm3_kernel import attend, check, fma, record

f32, f64 = np.float32, np.float64
Q34 = os.environ.get("REFS") == "4b"
WIDE = {1536: 2560, 4608: 4096, 6144: 9728} if Q34 else {}      # Qwen3-4B's widths for MiniCPM5's


def q8k(x):
    """llama.cpp's Q8_K: per 256 the values and the scale."""
    b = x.reshape(-1, 256)
    mx = b[np.arange(len(b)), np.abs(b).argmax(axis=1)]
    ok = mx != 0
    iscale = np.where(ok, f32(-127) / np.where(ok, mx, f32(1)), f32(0)).astype(f32)
    q = np.minimum(np.rint(b.astype(f64) * iscale[:, None].astype(f64)), 127).astype(np.int64)   # the exact product
    d = np.where(ok, f32(1) / np.where(ok, iscale, f32(1)), f32(0)).astype(f32)
    return q, d


def alone(x):
    """A vector on its own as g_xt has it: (size, a check of its values, sums and scales)."""
    q, d = q8k(x)
    flip = np.where(d < 0, -1, 1)               # the engine's scale is never negative
    q, d = q * flip[:, None], (d * flip).astype(f32)
    lie = q.astype(np.int8).reshape(-1, 2, 4, 8, 4).transpose(0, 1, 3, 2, 4).reshape(-1, 256)   # [half][m][l][t]
    sums = q.reshape(-1, 8, 32).sum(axis=2).astype("<i2")
    want = [lie[b].tobytes() + sums[b, 4:].tobytes() + sums[b, :4].tobytes() + d[b:b + 1].tobytes() for b in range(len(q))]
    return 288 * len(q), lambda got: all(got[288 * b:288 * b + 276] == w for b, w in enumerate(want))


def blocks4(rng, n, k, largest=False):
    """4-bit rows in the vendor's blocks, and their parts."""
    blk = rng.integers(0, 256, (n, k // 256, 144), dtype=np.uint8)
    if largest:
        blk[:, :, 4:] = 255
    d = (rng.standard_normal((n, k // 256, 2)) * rng.uniform(1e-4, 0.02)).astype(np.float16)
    d[:, :, 0] = np.abs(d[:, :, 0])
    d[rng.integers(0, n), rng.integers(0, k // 256)] = 0
    blk[:, :, :4] = d.view(np.uint8).reshape(n, k // 256, 4)
    s = blk[:, :, 4:16].astype(np.int64)
    sc, mn = np.empty((n, k // 256, 8), np.int64), np.empty((n, k // 256, 8), np.int64)
    sc[:, :, :4], mn[:, :, :4] = s[:, :, 0:4] & 63, s[:, :, 4:8] & 63
    sc[:, :, 4:] = (s[:, :, 8:12] & 15) | (s[:, :, 0:4] >> 6) << 4
    mn[:, :, 4:] = (s[:, :, 8:12] >> 4) | (s[:, :, 4:8] >> 6) << 4
    return blk, (X.codes_q4(blk).astype(np.int64), sc, mn, d[:, :, 0].astype(f32), d[:, :, 1].astype(f32))


def rows4(W, x):
    """ggml_gemv_q4_K_8x4_q8_K: a fused step each two sub-blocks, then the minima's part, rounded."""
    codes, sc, mn, d, dmin = W
    n, k = codes.shape
    q, dx = q8k(x)
    D = (codes.reshape(n, k // 32, 32) * q.reshape(1, k // 32, 32)).sum(axis=2).reshape(n, k // 256, 8)
    bs = q.reshape(k // 256, 8, 32).sum(axis=2)
    acc = np.zeros(n, f32)
    for b in range(k // 256):
        S = (d[:, b] * dx[b]).astype(f32)
        for p in range(4):
            acc = fma(S, (sc[:, b, 2 * p] * D[:, b, 2 * p] + sc[:, b, 2 * p + 1] * D[:, b, 2 * p + 1]).astype(f32), acc)
        acc = (acc - ((mn[:, b] * bs[b]).sum(axis=1).astype(f32) * (dmin[:, b] * dx[b]).astype(f32)).astype(f32)).astype(f32)
    return acc


def parts6(rng, n, k, largest=False):
    q = rng.integers(0, 64, (n, k), dtype=np.uint8)
    sc = rng.integers(-128, 128, (n, k // 16), dtype=np.int8)
    if largest:
        q[:] = rng.choice(np.array([0, 63], np.uint8), q.shape)
        sc[:] = rng.choice(np.array([-128, 127], np.int8), sc.shape)
    d = (rng.standard_normal((n, k // 256)) * 1e-4).astype(np.float16)
    d[rng.integers(0, n), rng.integers(0, k // 256)] = 0
    return X.rows_q6k(q, sc, d).tobytes(), (q.astype(np.int64) - 32, sc.astype(np.int64), d.astype(f32))


def rows6(W, x, fused):
    """ggml_gemv_q6_K_8x4_q8_K (fused) or ggml_gemm_q6_K_8x4_q8_K (the product rounded first)."""
    v, sc, d = W
    n, k = v.shape
    q, dx = q8k(x)
    isum = ((v.reshape(n, k // 16, 16) * q.reshape(1, k // 16, 16)).sum(axis=2) * sc).reshape(n, k // 256, 16).sum(axis=2)
    acc = np.zeros(n, f32)
    for b in range(k // 256):
        S = (d[:, b] * dx[b]).astype(f32)
        acc = fma(isum[:, b].astype(f32), S, acc) if fused else (acc + (isum[:, b].astype(f32) * S).astype(f32)).astype(f32)
    return acc


def vector(rng, k, c):
    x = (rng.standard_normal(k) * rng.uniform(0.05, 30)).astype(f32)
    if c == 1:
        x[rng.integers(0, k, 3)] *= 200                                             # outliers
    if c == 2:
        x[:256] = 0                                                                # a block of zeros
    if c == 3:
        x = (x * 1e-4).astype(f32)
    if c == 4:
        x = np.where(rng.integers(0, 2, k) == 0, f32(-3), f32(3))                   # every value the largest
    if c == 5:
        x = np.round(x * 3).astype(f32) / f32(3)                                   # values that tie when rounded
    if c == 6:
        x = -np.abs(x)                                                             # the largest value negative
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--run", default="", help="command prefix, e.g. qemu-aarch64 -cpu cortex-a76")
    args = ap.parse_args()
    rng = np.random.default_rng(27)
    cases = []

    def case(group, name, rec, w):
        cases.append((group, name, rec, w))

    for n, k in ((48, 256), (33, 1536), (9, 4608), (16, 6144), (7, 2048)):
        k = WIDE.get(k, k)
        for c in range(7):
            x = vector(rng, k, c)
            case("vector", f"{k} values, case {c}", record(26, [("b", 0), k], [x.tobytes()], k + k // 8), alone(x))
            blk, W = blocks4(rng, n, k, c == 4)
            case("4-bit rows", f"{n} rows of {k}, case {c}",
                 record(28, [2, ("b", 0), ("b", 1), k, 0, n], [X.rows_q4k(blk).tobytes(), x.tobytes()], 4 * n),
                 rows4(W, x).astype("<f4").tobytes())
            R, W = parts6(rng, n, k, c == 4)
            case("6-bit rows", f"{n} rows of {k}, case {c}",
                 record(28, [6, ("b", 0), ("b", 1), k, 0, n], [R, x.tobytes()], 4 * n), rows6(W, x, True).astype("<f4").tobytes())
    # batches: (vectors, where the pass starts in llama.cpp's call, the call's tokens)
    for n, k, vs in ((19, 256, ((2, 0, 2), (3, 4, 7), (4, 0, 4), (5, 0, 5), (7, 0, 7))),
                     (11, 1536, ((2, 8, 10), (3, 0, 3), (5, 0, 5), (6, 48, 54), (8, 0, 11), (33, 0, 33))),
                     (5, 6144, ((3, 0, 3), (7, 0, 7), (21, 0, 21), (22, 0, 22), (48, 0, 51), (48, 0, 48))),
                     (70, 2048, ((9, 0, 9), (20, 0, 23), (31, 0, 31))), (9, 4608, ((4, 4, 9), (12, 0, 12), (47, 0, 47)))):
        k = WIDE.get(k, k)
        for v, ti, tn in vs:
            x = np.stack([vector(rng, k, (0, 0, 0, 1, 2, 4, 5, 6)[rng.integers(0, 8)]) for _ in range(v)])
            blk, W = blocks4(rng, n, k)
            case("4-bit rows", f"{n} rows of {k}, a batch of {v}",
                 record(30, [v, ("b", 0), ("b", 1), k, 0, n], [X.rows_q4k(blk).tobytes(), x.tobytes()], 4 * n * v),
                 b"".join(rows4(W, x[i]).astype("<f4").tobytes() for i in range(v)))
            R, W = parts6(rng, n, k)
            four = max((tn & ~3) - ti, 0)                                           # the pass's vectors llama.cpp takes in fours
            case("6-bit rows", f"{n} rows of {k}, a batch of {v} at {ti} of {tn}",
                 record(30, [v, ("b", 0), ("b", 1), k, 0, n, 1, ti, tn], [R, x.tobytes()], 4 * n * v),
                 b"".join(rows6(W, x[i], i >= four).astype("<f4").tobytes() for i in range(v)))

    # the embedding
    for k in (2560, 256) if Q34 else ():
        for c in range(3):
            R, (v, sc, d) = parts6(rng, 1, k, c == 2)
            w = ((d[0].repeat(16) * sc[0].astype(f32)).astype(f32).repeat(16) * v[0].astype(f32)).astype(f32)
            case("embedding and rotation", f"a 6-bit row of {k} as floats, case {c}", record(43, [("b", 0), k], [R], 4 * k), w.tobytes())
    for k in () if Q34 else (1536, 2048, 256):
        for c in range(3):
            blk, (codes, sc, mn, d, dmin) = blocks4(rng, 1, k, c == 2)
            w = ((d[0].repeat(8) * sc[0].reshape(-1).astype(f32)).astype(f32).repeat(32) * codes[0].astype(f32)).astype(f32)
            w = (w - (dmin[0].repeat(8) * mn[0].reshape(-1).astype(f32)).astype(f32).repeat(32)).astype(f32)
            case("embedding and rotation", f"a row of {k} as floats, case {c}",
                 record(43, [("b", 0), k], [blk.tobytes()], 4 * k), w.tobytes())

    # the rotation
    for heads in (40, 4, 1) if Q34 else ():
        v = rng.standard_normal((heads, 128)).astype(f32)
        ang = rng.uniform(-40, 40, 64)
        c, s = np.cos(ang).astype(f32), np.sin(ang).astype(f32)
        a, b = v[:, :64], v[:, 64:]
        w = np.concatenate([fma(a, c, -(b * s).astype(f32)), fma(a, s, (b * c).astype(f32))], axis=1)
        case("embedding and rotation", f"the rotation of {heads} heads",
             record(9, [("b", 0), ("b", 1), heads, 128], [c.tobytes(), s.tobytes()], v.nbytes, v.tobytes()), w.tobytes())
    for heads in () if Q34 else (18, 4, 1):
        v = (rng.standard_normal((heads, 64, 2)) * 5).astype(f32)
        ang = rng.uniform(-40, 40, 64)
        c, s = np.cos(ang).astype(f32), np.sin(ang).astype(f32)
        a, b = v[:, :, 0], v[:, :, 1]
        w = np.stack([fma(-b, s, (a * c).astype(f32)), fma(a, s, (b * c).astype(f32))], axis=2)
        case("embedding and rotation", f"the rotation of {heads} heads",
             record(9, [("b", 0), ("b", 1), ("b", 2), heads], [v.tobytes(), c.tobytes(), s.tobytes()], v.nbytes), w.tobytes())

    # attention: sixteen heads, eight to a kv head (Qwen3-4B: four)
    per = 4 if Q34 else 8
    for pos, n, ti, tn, way in ((37, 1, 0, 0, "chunk"), (60, 3, 60, 63, "chunk"), (301, 1, 0, 0, "split"), (59, 5, 59, 64, "tiled")):
        cells = (pos + n + 255) // 256 * 256
        K = (rng.standard_normal((16 // per, cells, 128)) * rng.uniform(0.3, 3)).astype(np.float16)
        V = rng.standard_normal((16 // per, cells, 128)).astype(np.float16)
        q = (rng.standard_normal((n, 16, 128)) * rng.uniform(0.3, 6)).astype(f32)
        w = np.stack([np.stack([attend(q[t, h], K[h // per], V[h // per], pos + t, 0, way) for h in range(16)]) for t in range(n)])
        case("attention", f"{n} at position {pos}, {way}",
             record(45, [("b", 0), ("b", 1), ("b", 2), pos, n, 1 << 40, ti, tn, cells, 4], [K.tobytes(), V.tobytes(), q.tobytes()], q.nbytes),
             w.astype("<f4").tobytes())

    sys.exit(check(args.driver, args.run, cases, "Qwen3-4B's" if Q34 else "MiniCPM5's"))


if __name__ == "__main__":
    main()
