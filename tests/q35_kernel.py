#!/usr/bin/env python3
"""Qwen3.5's own routines (engine/q35x.s, and engine/cpm5mm.s's for it) against
NumPy, bit for bit.

The engine's arithmetic is llama.cpp's (docs/DESIGN.md, D28), and what holds
the whole of it to llama.cpp is the recordings. This holds each routine to
the same arithmetic written out here operation for operation, as
tests/cpm5_kernel.py does MiniCPM5's, whose vectors and 4-bit and 6-bit rows
these images have too: they are held here at this model's sizes. The rows are
built in the vendor's form and laid out by tools/q35_export.py, so the file's
layout is held too. The routines the images share with LFM3's are held by
tests/lfm3_kernel.py --shared --head 256.

  the vector       quantised a block of 256, as a vector on its own lies
  the 4-bit rows   one vector on the rows as they lie and batches
  the 5-bit rows   the same
  the 6-bit rows   the same, fused or rounded first by the vector's place
  the 8-bit rows   a recurrent layer's beta and alpha, fused or rounded first
  rows of floats   the same two in a file with the head (--floats; D29): a
                   call's sum, and a token's alone
  the head's first matrix (--floats, in the place of the 8-bit rows): its
                   input quantised, and 8-bit rows on a pass's inputs together
  the embedding    a 6-bit row as floats
  the rotation     of a head's first 64, pairs 32 apart
  attention        eight heads on two kv heads and sixteen on four, of 256
  the state        a head's 128 rows of 128 through a token, in place and not
  the rest         the convolution, silu, a head to unit length, the gates,
                   and what the state decays by: the C library's log1pf

--wide adds batches on 6-bit rows of 9216, the 4B's feed-forward's, which only
its image opens two of at a time (engine/cpm5mm.s, CHUNK6).

--q8 is the image for the file of 8-bit rows (D32), whose every matrix is
such rows (engine/q35q8.s) and which has no other kind, and the image for
that file with the head, which has no rows of floats (no --floats with it):

  the vector       quantised 32 at a time, as a vector on its own lies
  the 8-bit rows   one vector on the rows as they lie, fused, and batches,
                   each vector fused or rounded first by its place
  the embedding    an 8-bit row as floats

and the rest as the others.

Usage: q35_kernel.py --driver build/test-q35-0.8b/kt [--run "qemu-aarch64 -cpu cortex-a76"] [--wide] [--floats] [--q8]
"""
import argparse
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import cpm5_export as C
import q35_export as X
from cpm5_kernel import alone, blocks4, parts6, q8k, rows4, rows6, vector
from lfm3_kernel import attend, check, expf, fma, record, v_expf

f32, f64 = np.float32, np.float64
ISQ = np.array(0x3db504f3, np.uint32).view(f32)[()]         # 1 / sqrtf(128)


def bits(x):
    return int(np.array(x, f32).view(np.uint32))


def fl(b):
    return np.array(b, np.uint32).view(f32)[()]


def fm(a, b, c):
    return f32(fma(a, b, c))


# --- the 5-bit rows ---
def blocks5(rng, n, k, largest=False):
    """5-bit rows in the vendor's blocks, and their parts."""
    blk = rng.integers(0, 256, (n, k // 256, 176), dtype=np.uint8)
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
    low = C.codes_q4(np.concatenate([blk[:, :, :16], blk[:, :, 48:]], axis=2)).astype(np.int64)
    top = (blk[:, :, 16:48, None].astype(np.int64) >> np.arange(8)) & 1                 # [byte l][sub-block s]
    codes = low + 16 * top.transpose(0, 1, 3, 2).reshape(n, k)
    return blk, (codes, sc, mn, d[:, :, 0].astype(f32), d[:, :, 1].astype(f32))


# --- the 8-bit rows ---
def quant8(x):
    """quantize_row_q8_0: per 32 the values, and the scale through half precision."""
    b = x.reshape(-1, 32)
    d = (np.abs(b).max(axis=1) / f32(127)).astype(f32)
    with np.errstate(divide="ignore"):
        inv = np.where(d != 0, f32(1) / d, f32(0)).astype(f32)
    q = np.rint((b * inv[:, None]).astype(f32)).astype(np.int64)
    return q, d.astype(np.float16).astype(f32)


def rows8(W, wd, x, fused):
    """ggml_gemv_q8_0_4x4_q8_0 (fused) or ggml_gemm_q8_0_4x4_q8_0 (the product rounded first)."""
    q, xd = quant8(x)
    s = (W.reshape(len(W), -1, 32).astype(np.int64) * q[None]).sum(axis=2).astype(f32)
    acc = np.zeros(len(W), f32)
    for b in range(q.shape[0]):
        sc = (wd[:, b].astype(f32) * xd[b]).astype(f32)
        acc = fma(s[:, b], sc, acc) if fused else (acc + (s[:, b] * sc).astype(f32)).astype(f32)
    return acc


def rowsf(W, x):
    """llamafile's tinyBLAS on floats: a cell is one sum of four lanes, fused."""
    acc = np.zeros((len(W), 4), f32)
    for o in range(0, W.shape[1], 4):
        acc = fma(W[:, o:o + 4], x[o:o + 4], acc)
    return ((acc[:, 0] + acc[:, 1]).astype(f32) + (acc[:, 2] + acc[:, 3]).astype(f32)).astype(f32)


# --- the state ---
def dot(a, b):
    """ggml_vec_dot_f32 of each row of a with b: four sums of four lanes, fused."""
    acc = np.zeros((4, len(a), 4), f32)
    for o in range(0, a.shape[1], 16):
        for j in range(4):
            acc[j] = fma(a[:, o + 4 * j:o + 4 * j + 4], b[o + 4 * j:o + 4 * j + 4], acc[j])
    v = ((acc[0] + acc[2]).astype(f32) + (acc[1] + acc[3]).astype(f32)).astype(f32)
    return ((v[:, 0] + v[:, 1]).astype(f32) + (v[:, 2] + v[:, 3]).astype(f32)).astype(f32)


def gdn(S, q, k, v, beta, eg):
    """ggml_compute_forward_gated_delta_net for one head and one token: (out, the state after)."""
    R = (S * f32(eg)).astype(f32)
    d = ((v - dot(R, k)).astype(f32) * f32(beta)).astype(f32)
    R = fma(k[None, :], d[:, None], R)
    return (dot(R, q) * ISQ).astype(f32), R


# --- the C library's log1pf, as engine/q35x.s has it ---
LN2H, LN2L = fl(0x3f317180), fl(0x3717f7d1)
LP = [fl(b) for b in (0x3f2aaaab, 0x3ecccccd, 0x3e924925, 0x3e638e29, 0x3e3a3325, 0x3e1cd04f, 0x3e178897)]


def log1pf(x):
    """glibc 2.39's log1pf for aarch64, for 0 <= x < 2^53."""
    x = f32(x)
    hx, one, half = bits(x), f32(1), f32(0.5)
    c = f32(0)
    if hx <= 0x3ed413d6:
        if hx <= 0x30ffffff:
            return x if hx <= 0x247fffff else fm(-f32(x * x), half, x)
        f, k, hu = x, 0, 1
    else:
        u = f32(x + one)
        hu = bits(u)
        k = (hu >> 23) - 127
        c = f32(f32(one - f32(u - x)) if k > 0 else f32(x - f32(u - one)))
        c = f32(c / u)
        hu &= 0x7fffff
        if hu <= 0x3504f6:
            f = f32(fl(hu | 0x3f800000) - one)
        else:
            k += 1
            f = f32(fl(hu | 0x3f000000) - one)
            hu = (0x800000 - hu) >> 2
    hfsq = f32(f32(f * half) * f)
    kf = f32(k)
    if hu == 0:                                 # |f| below 2^-20
        t = fm(kf, LN2L, c)
        if f == 0:
            return f32(0) if k == 0 else fm(kf, LN2H, t)
        R = f32(fm(-f, LP[0], one) * hfsq)
        if k == 0:
            return f32(f - R)
        return fm(kf, LN2H, -f32(f32(R - t) - f))
    s = f32(f / f32(f32(2) + f))
    z = f32(s * s)
    R = fm(z, LP[6], LP[5])
    for p in LP[4::-1]:
        R = fm(R, z, p)
    t = f32(s * fm(R, z, hfsq))
    if k == 0:
        return f32(f - f32(hfsq - t))
    e = f32(fm(kf, LN2L, c) + t)
    return fm(kf, LN2H, -f32(f32(hfsq - e) - f))


def sigm(x):
    return f32(f32(1) / f32(f32(1) + expf(-f32(x))))


def soft_eg(x, a):
    """expf(softplus(x) * a): softplus is x above 20, or log1pf(expf(x))."""
    x = f32(x)
    return expf(f32((x if x > f32(20) else log1pf(expf(x))) * f32(a)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--run", default="", help="command prefix, e.g. qemu-aarch64 -cpu cortex-a76")
    ap.add_argument("--wide", action="store_true", help="the 4B's image: batches on 6-bit rows of 9216 too")
    ap.add_argument("--narrow", action="store_true", help="the 0.8B's image with the head: no batches on 6-bit rows of 6144")
    ap.add_argument("--floats", action="store_true", help="an image for a file with the head: rows of floats")
    ap.add_argument("--q8", action="store_true", help="the image for the file of 8-bit rows: no other kind")
    args = ap.parse_args()
    rng = np.random.default_rng(28)
    cases = []

    def case(group, name, rec, w):
        cases.append((group, name, rec, w))

    def blocks8(n, k, largest=False):
        """8-bit rows in the vendor's blocks, and their parts."""
        W = rng.integers(-127, 128, (n, k), dtype=np.int8)
        wd = (np.abs(rng.standard_normal((n, k // 32))) * rng.uniform(1e-4, 0.02)).astype(np.float16)
        if largest:
            W[:] = rng.choice(np.array([-128, 127], np.int8), W.shape)
        wd[rng.integers(0, n), rng.integers(0, k // 32)] = 0
        return np.concatenate([wd.view(np.uint8).reshape(n, k // 32, 2), W.view(np.uint8).reshape(n, k // 32, 32)], axis=2), W, wd

    # the file of 8-bit rows: one vector, the 0.8B's widths, and rows that are not a whole four
    for n, k in ((48, 256), (33, 1024), (9, 3584), (7, 2048), (2, 1024), (1, 256), (3, 512)) if args.q8 else ():
        for c in range(7):
            x = vector(rng, k, c)
            q, d = quant8(x)
            case("vector", f"{k} values, case {c}", record(26, [("b", 0), k], [x.tobytes()], k + k // 8),
                 q.astype(np.int8).tobytes() + d.astype("<f4").tobytes())
            blk, W, wd = blocks8(n, k, c == 4)
            case("8-bit rows", f"{n} rows of {k}, case {c}",
                 record(28, [2, ("b", 0), ("b", 1), k, 0, n], [X.rows_q8(blk).tobytes(), x.tobytes()], 4 * n),
                 rows8(W, wd, x, True).astype("<f4").tobytes())
            if c < 2:                                                                   # one vector is fused wherever it was in the call
                case("8-bit rows", f"{n} rows of {k}, case {c}, one vector at 19 of 20",
                     record(30, [1, ("b", 0), ("b", 1), k, 0, n, 0, 19, 20], [X.rows_q8(blk).tobytes(), x.tobytes()], 4 * n),
                     rows8(W, wd, x, True).astype("<f4").tobytes())
    for n, k, vs in ((19, 256, ((2, 0, 2), (3, 4, 7), (4, 0, 4), (5, 0, 5), (7, 0, 7))),
                     (11, 1024, ((2, 8, 10), (3, 0, 3), (5, 0, 5), (6, 48, 54), (8, 0, 11), (33, 0, 33), (48, 0, 51), (48, 0, 48))),
                     (70, 2048, ((9, 0, 9), (20, 0, 23), (31, 0, 31))), (9, 3584, ((4, 4, 9), (12, 0, 12), (47, 0, 47))),
                     (6, 3584, ((3, 0, 3), (13, 0, 13), (48, 0, 48)))) if args.q8 else ():
        for v, ti, tn in vs:
            x = np.stack([vector(rng, k, (0, 0, 0, 1, 2, 4, 5, 6)[rng.integers(0, 8)]) for _ in range(v)])
            blk, W, wd = blocks8(n, k)
            four = max((tn & ~3) - ti, 0)                                               # the pass's vectors llama.cpp takes in fours
            case("8-bit rows", f"{n} rows of {k}, a batch of {v} at {ti} of {tn}",
                 record(30, [v, ("b", 0), ("b", 1), k, 0, n, 0, ti, tn], [X.rows_q8(blk).tobytes(), x.tobytes()], 4 * n * v),
                 b"".join(rows8(W, wd, x[i], i >= four).astype("<f4").tobytes() for i in range(v)))
    for k in (1024, 256) if args.q8 else ():
        for c in range(3):
            blk, W, wd = blocks8(1, k, c == 2)
            case("embedding and rotation", f"a row of {k} as floats, case {c}", record(43, [("b", 0), k], [X.rows_q8(blk).tobytes()], 4 * k),
                 (W[0].astype(f32) * wd[0].astype(f32).repeat(32)).astype("<f4").tobytes())

    # the rows, one vector: the three models' widths
    for n, k in ((48, 256), (33, 1024), (9, 3584), (16, 6144), (7, 2048), (5, 2560), (4, 9216), (6, 4096)) if not args.q8 else ():
        for c in range(7):
            x = vector(rng, k, c)
            case("vector", f"{k} values, case {c}", record(26, [("b", 0), k], [x.tobytes()], k + k // 8), alone(x))
            blk, W = blocks4(rng, n, k, c == 4)
            case("4-bit rows", f"{n} rows of {k}, case {c}",
                 record(28, [2, ("b", 0), ("b", 1), k, 0, n], [C.rows_q4k(blk).tobytes(), x.tobytes()], 4 * n),
                 rows4(W, x).astype("<f4").tobytes())
            blk, W = blocks5(rng, n, k, c == 4)
            case("5-bit rows", f"{n} rows of {k}, case {c}",
                 record(28, [18, ("b", 0), ("b", 1), k, 0, n], [X.rows_q5k(blk).tobytes(), x.tobytes()], 4 * n),
                 rows4(W, x).astype("<f4").tobytes())
            R, W = parts6(rng, n, k, c == 4)
            case("6-bit rows", f"{n} rows of {k}, case {c}",
                 record(28, [6, ("b", 0), ("b", 1), k, 0, n], [R, x.tobytes()], 4 * n), rows6(W, x, True).astype("<f4").tobytes())
    # batches: (vectors, where the pass starts in llama.cpp's call, the call's tokens)
    for n, k, vs in ((19, 256, ((2, 0, 2), (3, 4, 7), (4, 0, 4), (5, 0, 5), (7, 0, 7))),
                     (11, 1024, ((2, 8, 10), (3, 0, 3), (5, 0, 5), (6, 48, 54), (8, 0, 11), (33, 0, 33))),
                     (5, 6144, ((3, 0, 3), (7, 0, 7), (21, 0, 21), (22, 0, 22), (48, 0, 51), (48, 0, 48))),
                     (70, 2048, ((9, 0, 9), (20, 0, 23), (31, 0, 31))), (9, 3584, ((4, 4, 9), (12, 0, 12), (47, 0, 47))),
                     (6, 2560, ((3, 0, 3), (13, 0, 13), (48, 0, 48))), (4, 9216, ((2, 0, 2), (3, 0, 3), (7, 0, 7), (30, 0, 30))),
                     (3, 4096, ((6, 0, 6), (17, 0, 19)))) if not args.q8 else ():
        for v, ti, tn in vs:
            x = np.stack([vector(rng, k, (0, 0, 0, 1, 2, 4, 5, 6)[rng.integers(0, 8)]) for _ in range(v)])
            blk, W = blocks4(rng, n, k)
            case("4-bit rows", f"{n} rows of {k}, a batch of {v}",
                 record(30, [v, ("b", 0), ("b", 1), k, 0, n], [C.rows_q4k(blk).tobytes(), x.tobytes()], 4 * n * v),
                 b"".join(rows4(W, x[i]).astype("<f4").tobytes() for i in range(v)))
            blk, W = blocks5(rng, n, k)
            case("5-bit rows", f"{n} rows of {k}, a batch of {v}",
                 record(30, [v, ("b", 0), ("b", 1), k, 0, n, 2, ti, tn], [X.rows_q5k(blk).tobytes(), x.tobytes()], 4 * n * v),
                 b"".join(rows4(W, x[i]).astype("<f4").tobytes() for i in range(v)))
            R, W = parts6(rng, n, k)
            if k == 9216 and not args.wide or k == 6144 and args.narrow:
                continue
            four = max((tn & ~3) - ti, 0)                                           # the pass's vectors llama.cpp takes in fours
            case("6-bit rows", f"{n} rows of {k}, a batch of {v} at {ti} of {tn}",
                 record(30, [v, ("b", 0), ("b", 1), k, 0, n, 1, ti, tn], [R, x.tobytes()], 4 * n * v),
                 b"".join(rows6(W, x[i], i >= four).astype("<f4").tobytes() for i in range(v)))

    # the 8-bit rows
    for n, k in ((32, 1024), (32, 2048), (64, 2560), (2, 32)) if not args.floats and not args.q8 else ():
        for c in range(7):
            x = vector(rng, max(k, 256), c)[:k]
            W = rng.integers(-127, 128, (n, k), dtype=np.int8)
            wd = (np.abs(rng.standard_normal((n, k // 32))) * rng.uniform(1e-4, 0.02)).astype(np.float16)
            if c == 4:
                W[:] = rng.choice(np.array([-128, 127], np.int8), W.shape)
            wd[rng.integers(0, n), rng.integers(0, k // 32)] = 0
            blk = np.concatenate([wd.view(np.uint8).reshape(n, k // 32, 2), W.view(np.uint8).reshape(n, k // 32, 32)], axis=2)
            for fused in (1, 0):
                case("8-bit rows", f"{n} rows of {k}, case {c}, " + ("fused" if fused else "rounded first"),
                     record(51, [("b", 0), ("b", 1), n, k, fused], [X.rows_q8(blk).tobytes(), x.tobytes()], 4 * n),
                     rows8(W, wd, x, fused).astype("<f4").tobytes())

    # rows of floats: a call of four tokens or more, and a token alone
    for n, k in ((32, 2048), (64, 2560), (32, 1024), (4, 16)) if args.floats else ():
        for c in range(7):
            x = vector(rng, max(k, 256), c)[:k]
            W = (rng.standard_normal((n, k)) * rng.uniform(1e-3, 0.5)).astype(f32)
            W[rng.integers(0, n)] = 0
            for one, want in ((0, rowsf(W, x)), (1, dot(W, x))):
                case("rows of floats", f"{n} rows of {k}, case {c}, " + ("a token alone" if one else "a call's"),
                     record(54, [("b", 0), ("b", 1), n, k, one], [W.tobytes(), x.tobytes()], 4 * n), want.astype("<f4").tobytes())

    # the head's first matrix: its input quantised, and 8-bit rows on a pass's inputs together
    for n, k, m in ((20, 64, 3), (600, 2048, 2), (300, 4096, 1), (200, 5120, 1), (24, 64, 1)) if args.floats else ():
        for c in range(7):
            xs = [vector(rng, max(k, 256), (c + j) % 7)[:k] for j in range(m)]
            W = rng.integers(-127, 128, (n, k), dtype=np.int8)
            wd = (np.abs(rng.standard_normal((n, k // 32))) * rng.uniform(1e-4, 0.02)).astype(np.float16)
            if c == 4:
                W[:] = rng.choice(np.array([-128, 127], np.int8), W.shape)
            wd[rng.integers(0, n), rng.integers(0, k // 32)] = 0
            blk = np.concatenate([wd.view(np.uint8).reshape(n, k // 32, 2), W.view(np.uint8).reshape(n, k // 32, 32)], axis=2)
            qs = []
            for x in xs:
                q, d = quant8(x)
                qs.append(q.astype(np.int8).tobytes() + d.astype("<f4").tobytes())
            case("the head's first matrix", f"{k} values quantised, case {c}", record(55, [("b", 0), k], [xs[0].tobytes()], k + k // 8), qs[0])
            stride = 4 * n
            case("the head's first matrix", f"{n} rows of {k} on {m}, case {c}",
                 record(56, [("b", 0), ("b", 1), n, k, m, stride], [X.rows_q8(blk).tobytes(), b"".join(q.ljust(stride, b"\0") for q in qs)], stride * m),
                 b"".join(rows8(W, wd, x, True).astype("<f4").tobytes() for x in xs))

    # the embedding: a 6-bit row as floats
    for k in (1024, 2048, 2560, 256) if not args.q8 else ():
        for c in range(3):
            R, (v, sc, d) = parts6(rng, 1, k, c == 2)
            w = ((d[0].repeat(16) * sc[0].astype(f32)).astype(f32).repeat(16) * v[0].astype(f32)).astype(f32)
            case("embedding and rotation", f"a row of {k} as floats, case {c}", record(43, [("b", 0), k], [R], 4 * k), w.tobytes())

    # the rotation
    for heads in (8, 2, 16, 1):
        v = (rng.standard_normal((heads, 256)) * 5).astype(f32)
        ang = rng.uniform(-40, 40, 32)
        c, s = np.cos(ang).astype(f32), np.sin(ang).astype(f32)
        a, b = v[:, :32], v[:, 32:64]
        w = v.copy()
        w[:, :32], w[:, 32:64] = fma(a, c, -(b * s).astype(f32)), fma(a, s, (b * c).astype(f32))
        case("embedding and rotation", f"the rotation of {heads} heads",
             record(9, [("b", 0), ("b", 1), 0, heads], [v.tobytes(), c.tobytes() + s.tobytes()], v.nbytes), w.tobytes())

    # attention: four heads to a kv head
    for pos, n, ti, tn, way, nkv in ((37, 1, 0, 0, "chunk", 2), (60, 3, 60, 63, "chunk", 2), (301, 1, 0, 0, "split", 2),
                                     (59, 5, 59, 64, "tiled", 2), (11, 2, 0, 13, "chunk", 4), (270, 1, 0, 0, "split", 4),
                                     (3, 4, 3, 70, "tiled", 4)):
        cells = (pos + n + 255) // 256 * 256
        K = (rng.standard_normal((nkv, cells, 256)) * rng.uniform(0.3, 3)).astype(np.float16)
        V = rng.standard_normal((nkv, cells, 256)).astype(np.float16)
        q = (rng.standard_normal((n, 4 * nkv, 256)) * rng.uniform(0.3, 6)).astype(f32)
        w = np.stack([np.stack([attend(q[t, h], K[h // 4], V[h // 4], pos + t, 0, way) for h in range(4 * nkv)]) for t in range(n)])
        case("attention", f"{n} at position {pos}, {4 * nkv} heads, {way}",
             record(45, [("b", 0), ("b", 1), ("b", 2), pos, n, 1 << 40, ti, tn, cells, nkv], [K.tobytes(), V.tobytes(), q.tobytes()], q.nbytes),
             w.astype("<f4").tobytes())

    # the state
    for c in range(8):
        S = (rng.standard_normal((128, 128)) * rng.uniform(0.01, 2)).astype(f32)
        q, k, v = ((rng.standard_normal(128) * s).astype(f32) for s in (0.09, 0.09, rng.uniform(0.1, 4)))
        beta, eg = f32(rng.uniform(0, 1)), f32(rng.uniform(0.2, 1))
        if c == 0:
            S[:] = 0                                                                # a turn's first token
        if c == 1:
            beta, eg = f32(1), f32(1)
        if c == 2:
            k[:] = 0
        out, R = gdn(S, q, k, v, beta, eg)
        case("state", f"a head through a token, case {c}",
             record(47, [("b", 0), ("b", 1), ("b", 2), ("b", 3), bits(beta), bits(eg), c & 1],
                    [S.tobytes(), q.tobytes(), k.tobytes(), v.tobytes()], 512 + 65536), out.tobytes() + R.tobytes())

    # the convolution, silu, a head to unit length
    for n in (6144, 8192, 4):
        t = (rng.standard_normal((4, n)) * 0.3).astype(f32)
        x = (rng.standard_normal((4, n)) * rng.uniform(0.1, 9)).astype(f32)
        w = np.zeros(n, f32)
        for i in range(4):
            w = (w + (x[i] * t[i]).astype(f32)).astype(f32)
        case("convolution, silu and length", f"{n} channels",
             record(48, [("b", 0), ("b", 1), ("b", 2), ("b", 3), ("b", 4), n], [t.tobytes()] + [x[i].tobytes() for i in range(4)], 4 * n),
             w.tobytes())
    ends = [0.0, -0.0, 1.0, -1.0, 20.0, -20.0, 88.0, 89.0, -104.0, -150.0, 200.0, 1e-30, -1e-30]
    x = np.concatenate([np.array(ends, f32), (rng.standard_normal(3000) * 8).astype(f32), rng.uniform(-104, 89, 1083).astype(f32)])
    with np.errstate(all="ignore"):
        w = (x / (f32(1) + v_expf((f32(0) - x).astype(f32))).astype(f32)).astype(f32)
    case("convolution, silu and length", f"silu of {len(x)}", record(49, [("b", 0), len(x)], [x.tobytes()], x.nbytes), w.tobytes())
    for c in range(6):
        x = (rng.standard_normal(128) * (1e-4, 0.05, 1, 30, 1, 1)[c]).astype(f32)
        eps = f32((1e-6, 1e-6, 1e-6, 1e-6, 1e-5, 1e-6)[c])
        if c == 5:
            x[:] = 0
        mean = f64(0)
        for s in (x * x).astype(f32):
            mean += f64(s)
        m = f32(f32(mean / 128) + f32(eps * f32(1 / 128)))
        w = ((x * f32(f32(1) / np.sqrt(m))).astype(f32) * ISQ).astype(f32)
        case("convolution, silu and length", f"a head to unit length, case {c}",
             record(50, [("b", 0), bits(eps)], [x.tobytes()], 512), w.tobytes())

    # the gates, and what the state decays by
    ends = [0.0, -0.0, 1.0, -1.0, 16.0, 17.0, 19.999, 20.0, 20.001, 30.0, 88.0, 89.0, -17.5, -30.0, -88.0, -104.0, -150.0, 200.0,
            1e-30, -1e-30, 1e-9, -1e-9, 0.4, -0.4]
    x = np.concatenate([np.array(ends, f32), (rng.standard_normal(1500) * 6).astype(f32), rng.uniform(-104, 89, 500).astype(f32)])
    case("gates and decay", f"the gate of {len(x)}", record(42, [("b", 0), len(x)], [x.tobytes()], x.nbytes),
         np.array([sigm(v) for v in x], f32).tobytes())
    y = (rng.standard_normal(len(x)) * 3).astype(f32)
    case("gates and decay", f"{len(x)} values times their gates",
         record(53, [("b", 0), ("b", 1), len(x)], [y.tobytes(), x.tobytes()], x.nbytes),
         np.array([f32(a * sigm(g)) for a, g in zip(y, x)], f32).tobytes())
    x = np.concatenate([np.array(ends, f32), (rng.standard_normal(2500) * 6).astype(f32), rng.uniform(-40, 25, 1500).astype(f32),
                        fl(rng.integers(0x24000000, 0x42000000, 1000).astype(np.uint32))]).astype(f32)
    a = np.where(rng.integers(0, 4, len(x)) == 0, f32(-1), -np.abs(rng.standard_normal(len(x)) * 0.4).astype(f32)).astype(f32)
    case("gates and decay", f"the decay of {len(x)}", record(52, [("b", 0), len(x), ("b", 1)], [x.tobytes(), a.tobytes()], x.nbytes),
         np.array([soft_eg(v, s) for v, s in zip(x, a)], f32).tobytes())

    sys.exit(check(args.driver, args.run, cases, "Qwen3.5's"))


if __name__ == "__main__":
    main()
