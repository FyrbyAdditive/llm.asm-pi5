#!/usr/bin/env python3
"""LFM3's routines (engine/lfm3mm.s, lfm3x.s, lfm3out.s) against NumPy, bit for bit.

The engine's arithmetic is llama.cpp's (docs/DESIGN.md, D26), and what holds
the whole of it to llama.cpp is the recordings (tests/lfm3_record.py). This
holds each routine to the same arithmetic written out here operation for
operation, each fused multiply-add rounded once, on random inputs and on the
ones that are hard: a vector's outliers, zeros and ties, the exponentials'
ends, an attention's three ways through its cells. It runs in seconds, and
under an emulated Cortex-A76 as well.

  the 4-bit rows   the vector quantised (llama.cpp's Q8_0), one vector on the
                   rows as they lie and batches of 2 to 48
  the norm, the gated product, the gate, the rotation
  the exponentials glibc 2.39's expf, in doubles, and ggml's of four floats
  the embedding    a row as floats; the output layer on the vector quantised
                   a block of 256 (llama.cpp's Q8_K); and the output layer in
                   two stages (engine/head2.s), which has to leave the largest
                   logit, and the first of equals, where every row's own
                   arithmetic has it, the same float
  attention        a token alone before position 256 (one pass over the
                   cells), alone from there (four parts joined), and one of 64
                   or more given together (64 cells at a time)

Usage: lfm3_kernel.py --driver build/test-lfm3/kt [--run "qemu-aarch64 -cpu cortex-a76"] [--shared] [--head 256]

--shared: only the routines MiniCPM5's images have of these (tests/cpm5_kernel.py
holds its own): not the 4-bit rows, the gate, the rotation, a row as floats or
the output layer. Qwen3.5's images have them too, with heads of 256 in
attention (--head 256; tests/q35_kernel.py holds its own).
"""
import argparse
import decimal
import os
import shlex
import struct
import subprocess
import sys
from fractions import Fraction

import numpy as np

f32, f64 = np.float32, np.float64
INF = f32(np.inf)


def record(op, args, bufs, out_len, out=b""):
    """A tests/kt.s record: ('b', i) in args is buffer i's offset; out is what the output area starts as."""
    offs, blob, at = [], b"", 32 + 96
    for b in bufs:
        offs.append(at + len(blob))
        blob += b + b"\0" * (-len(b) % 64)
    out_off = at + len(blob)
    a = [offs[x[1]] if isinstance(x, tuple) else x for x in args]
    a += [0] * (12 - len(a))
    total = out_off + out_len + (-out_len % 64)
    return struct.pack("<4Q12Q", op, total, out_off, out_len, *a) + blob + out + b"\0" * (total - out_off - len(out))


def fma(a, b, c):
    """float32(a * b + c), rounded once: the sum in float64 rounded to odd, then to float32."""
    a, b, c = (np.asarray(v, f32).astype(f64) for v in (a, b, c))
    p = a * b                                   # exact: 24 bits by 24
    with np.errstate(invalid="ignore"):
        s = p + c
        t = s - p
        e = (p - (s - t)) + (c - t)             # what the sum's rounding lost, exactly
        odd = (s.view(np.int64) & 1) != 0
        s = np.where((e != 0) & ~odd & np.isfinite(s), np.nextafter(s, np.where(e > 0, np.inf, -np.inf)), s)
    return s.astype(f32)


# --- the exponentials ---
def fma64(a, b, c):
    return float(Fraction(a) * Fraction(b) + Fraction(c))


decimal.getcontext().prec = 60
EXP2 = [struct.unpack("<Q", struct.pack("<d", float(decimal.Decimal(2) ** (decimal.Decimal(i) / 32))))[0] - (i << 47)
        for i in range(32)]
LN2N, C0, C1, C2 = (float.fromhex(h) for h in ("0x1.71547652b82fep+5", "0x1.c6af84b912394p-20", "0x1.ebfce50fac4f3p-13",
                                                "0x1.62e42ff0c52d6p-6"))


def expf(x):
    """glibc 2.39's expf for aarch64 (ARM's Optimized Routines'), one float."""
    x = f32(x)
    bits = int(np.array(x).view(np.uint32))
    if bits >> 20 & 0x7ff > 0x42a:              # 88 or more, either way
        if bits == 0xff800000:
            return f32(0)
        if bits >> 20 & 0x7ff >= 0x7f8:
            return f32(x + x)
        if x > f32(float.fromhex("0x1.62e42ep6")):
            return INF
        if x < f32(float.fromhex("-0x1.9fe368p6")):
            return f32(0)
        if x < f32(float.fromhex("-0x1.9d1d9ep6")):
            return np.array(1, np.uint32).view(f32)[()]
    z = float(x) * LN2N
    k = int(z)                                  # to the nearest, a half away from 0
    k += (z - k >= 0.5) - (z - k <= -0.5)
    r = z - k
    y = fma64(fma64(C0, r, C1), r * r, fma64(C2, r, 1.0))
    s = struct.unpack("<d", struct.pack("<Q", (EXP2[k & 31] + (k << 47)) & (1 << 64) - 1))[0]
    return f32(y * s)


def v_expf(x):
    """ggml_v_expf: four floats at a time on Arm."""
    x = np.asarray(x, f32)
    H = lambda t: f32(float.fromhex(t))
    with np.errstate(all="ignore"):
        r = H("0x1.8p23")
        z = fma(x, H("0x1.715476p+0"), r)
        n = (z - r).astype(f32)
        b = fma(-n, H("0x1.7f7d1cp-20"), fma(-n, H("0x1.62e4p-1"), x))
        e = z.view(np.uint32) << np.uint32(23)
        k = (e + np.array(1, f32).view(np.uint32)).view(f32)
        c = np.abs(n) > 126
        u = (b * b).astype(f32)
        j = fma(fma(fma(H("0x1.0e4020p-7"), b, H("0x1.573e2ep-5")), u, fma(H("0x1.555e66p-3"), b, H("0x1.fffdb6p-2"))), u,
                (H("0x1.ffffecp-1") * b).astype(f32))
        out = fma(j, k, k)
        d = np.where(n <= 0, np.uint32(0x82000000), np.uint32(0))
        s1 = (d + np.uint32(0x7f000000)).view(f32)
        s2 = (e - d).view(f32)
        out = np.where(np.abs(n) > 192, (s1 * s1).astype(f32), np.where(c, (fma(s2, j, s2) * s1).astype(f32), out))
    return out.astype(f32)


# --- the 4-bit rows ---
def quant(x):
    """quant_x, llama.cpp's Q8_0: per block of 32 the values and the scale, and both as g_xt has them."""
    b = x.reshape(-1, 32)
    d = (np.abs(b).max(axis=1) / f32(127)).astype(f32)
    inv = np.where(d != 0, f32(1) / np.where(d != 0, d, f32(1)), f32(0)).astype(f32)
    q = np.rint((b * inv[:, None]).astype(f32)).astype(np.int32)
    xs = d.astype(np.float16).astype(f32)       # the scale is kept as a half
    # a four of sub-blocks: eight sixteens, sixteen t the values 4t to 4t + 3 of each in turn; then the scales
    t = q.astype(np.int8).reshape(-1, 4, 8, 4).transpose(0, 2, 1, 3).reshape(-1, 128)
    xt = b"".join(t[u].tobytes() + xs[4 * u:4 * u + 4].tobytes() for u in range(len(t)))
    return q, xs, xt


def rows(W, n, k, q, xs):
    """matmul4_range's rows for one vector: one running sum a row, a fused step a sub-block."""
    b = np.frombuffer(W, np.uint8).reshape(n, k // 2 + k // 16)
    c = b[:, :k // 2].reshape(n, k // 128, 4, 4, 4)                                # [four][i][l][t]
    codes = np.stack([c & 15, c >> 4 ^ 8], axis=4).transpose(0, 1, 3, 2, 4, 5)   # [four][l][i][half][t]
    codes = codes.reshape(n, k // 32, 32).astype(np.int32) - 8
    d = np.ascontiguousarray(b[:, k // 2:]).view("<f2").astype(f32)                # [n, k/32]
    dots = (codes * q.reshape(k // 32, 32)).sum(axis=2).astype(f32)               # a sub-block's sum, exact
    s = (d * xs).astype(f32)
    acc = np.zeros(n, f32)
    for j in range(k // 32):
        acc = fma(dots[:, j], s[:, j], acc)
    return acc


def weights(rng, n, k, largest=False):
    codes = rng.integers(0, 16, (n, k // 2, 2), dtype=np.uint8)                   # a byte's halves
    if largest:
        codes[:] = rng.choice(np.array([0, 15], np.uint8), codes.shape)
    d = (rng.standard_normal((n, k // 32)) * rng.uniform(0.001, 0.2)).astype(np.float16)    # either sign
    d[rng.integers(0, n), rng.integers(0, k // 32)] = 0
    return np.concatenate([codes[:, :, 0] | (codes[:, :, 1] ^ 8) << 4,
                           d.astype("<f2").view(np.uint8).reshape(n, k // 16)], axis=1).tobytes()


# --- the embedding and the output layer ---
def emb_rows(rng, n, k, largest=False):
    """Rows in the file's form, and their parts: values [n, k/16, 16], sc [n, k/16], d [n, k/256]."""
    q = rng.integers(-32, 32, (n, k // 16, 16), dtype=np.int8)
    sc = rng.integers(-128, 128, (n, k // 16), dtype=np.int8)
    if largest:
        q[:] = rng.choice(np.array([-32, 31], np.int8), q.shape)
        sc[:] = rng.choice(np.array([-128, 127], np.int8), sc.shape)
    d = (rng.standard_normal((n, k // 256)) * 1e-4).astype(np.float16)
    order = q.reshape(n, k // 64, 4, 4, 4).transpose(0, 1, 3, 2, 4)               # [64][i][l][t]
    return (np.concatenate([order.reshape(n, k).view(np.uint8), sc.view(np.uint8), d.astype("<f2").view(np.uint8)], axis=1).tobytes(),
            q.astype(np.int64), sc.astype(np.int64), d.astype(f32))


def quant8(x):
    """out_quant, llama.cpp's Q8_K: per 256 the values, in the rows' order, and the scales."""
    b = x.reshape(-1, 256)
    mx = b[np.arange(len(b)), np.abs(b).argmax(axis=1)]
    ok = mx != 0
    iscale = np.where(ok, f32(-127) / np.where(ok, mx, f32(1)), f32(0)).astype(f32)
    q = np.minimum(np.rint(b.astype(f64) * iscale[:, None].astype(f64)), 127).astype(np.int64)   # the exact product
    d = np.where(ok, f32(1) / np.where(ok, iscale, f32(1)), f32(0)).astype(f32)
    lie = q.astype(np.int8).reshape(-1, 4, 4, 4).transpose(0, 2, 1, 3)
    return q, d, lie.tobytes() + d.tobytes()


def out_rows(q6, sc, d6, q8, d8):
    n, nb = d6.shape
    isum = ((q6 * q8.reshape(1, -1, 16)).sum(axis=2) * sc).reshape(n, nb, 16).sum(axis=2)
    acc = np.zeros(n, f32)
    for b in range(nb):
        acc = fma((d6[:, b] * d8[b]).astype(f32), isum[:, b].astype(f32), acc)
    return acc


# --- attention ---
def dots(K, q):
    """ggml_vec_dot_f16_f32 of every cell's key with q: 64 at a time in four sums of four
    lanes, the 64s added as doubles."""
    k = K.astype(f32)
    total = np.zeros(len(k), f64)
    for i in range(0, k.shape[1], 64):
        acc = np.zeros((4, len(k), 4), f32)
        for t in range(4):
            for j in range(4):
                o = i + 16 * t + 4 * j
                acc[j] = fma(k[:, o:o + 4], q[o:o + 4], acc[j])
        x0 = ((acc[0] + acc[2]).astype(f32) + (acc[1] + acc[3]).astype(f32)).astype(f32)
        total += ((x0[:, 0] + x0[:, 1]).astype(f32) + (x0[:, 2] + x0[:, 3]).astype(f32)).astype(f32)
    return total.astype(f32)


def chunk(sc, V, lo, hi):
    """Cells lo to hi - 1 in one pass: the maximum, the sum of weights, the sum of values."""
    S, M = f32(0), -INF
    vkq = np.zeros(V.shape[1], f32)
    for ic in range(lo, hi):
        s, ms, vs = sc[ic], f32(1), f32(1)
        if s > M:
            ms = expf(M - s)
            M = s
            vkq = (vkq * ms).astype(f32)
        else:
            vs = expf(s - M)
        vkq = fma(V[ic].astype(f32), vs, vkq)
        S = fma(S, ms, vs)
    return M, S, vkq


def attend(q, K, V, pos, first, way):
    """One head's output for the token at pos, which sees cells first to pos."""
    scale = f32(1) / np.sqrt(f32(K.shape[1]))
    if way == "tiled":
        M, S = -INF, f32(0)
        vkq = np.zeros(V.shape[1], f32)
        for ic in range(first // 64 * 64, pos + 1, 64):
            k = K[ic:ic + 64].astype(f32)
            kq = np.zeros(64, f32)
            for dk in range(k.shape[1]):
                kq = fma(k[:, dk], q[dk], kq)
            cells = np.arange(ic, ic + 64)
            kq = np.where((cells < first) | (cells > pos), -INF, (kq * scale).astype(f32))
            Mn = max(M, kq.max())
            if Mn > M:
                ms = expf(M - Mn)
                vkq, S = (vkq * ms).astype(f32), f32(S * ms)
            M = Mn
            with np.errstate(invalid="ignore"):
                p = v_expf((kq - Mn).astype(f32))
            S = f32(float(S) + sum(float(f32(f32(p[i] + p[i + 1]) + f32(p[i + 2] + p[i + 3]))) for i in range(0, 64, 4)))
            v = V[ic:ic + 64].astype(f32)
            for tk in range(64):
                vkq = fma(v[tk], p[tk], vkq)
        return (vkq * (f32(1) / S)).astype(f32)
    sc = (dots(K[:pos + 1], q) * scale).astype(f32)
    if way == "chunk":
        M, S, vkq = chunk(sc, V, first, pos + 1)
        return (vkq * (f32(1) / S)).astype(f32)
    size = (pos + 256) // 256 * 256 // 4        # split: a quarter of the cells, to a multiple of 256
    Mf, Sf, vf = -INF, f32(0), np.zeros(V.shape[1], f32)
    for c in range(4):
        lo, hi = max(c * size, first), min(c * size + size, pos + 1)
        if lo >= hi:
            continue
        Mc, Sc, vc = chunk(sc, V, lo, hi)
        Mn = max(Mf, Mc)
        so, sn = expf(Mf - Mn), expf(Mc - Mn)
        vf, Sf, Mf = fma(vf, so, (vc * sn).astype(f32)), fma(Sf, so, f32(Sc * sn)), Mn
    return (vf * (f32(1) / Sf)).astype(f32)


def check(driver, run, cases, whose):
    """Run the cases' records through the driver; 1 if any output is not what its case wants."""
    r = subprocess.run(shlex.split(run) + [os.path.abspath(driver)], input=b"".join(c[2] for c in cases), capture_output=True)
    if r.returncode:
        sys.exit(f"driver exit status {r.returncode}")
    at, bad, count = 0, {}, {}
    for group, name, _, w in cases:
        count[group] = count.get(group, 0) + 1
        size, same = w if isinstance(w, tuple) else (len(w), w.__eq__)
        if not same(r.stdout[at:at + size]):
            bad.setdefault(group, []).append(name)
        at += size
    for group, n in count.items():
        if group in bad:
            print(f"  FAIL  {whose} {group}: {len(bad[group])} of {n} cases differ, first: {bad[group][0]}")
        else:
            print(f"  ok    {whose} {group}: {n} cases, " + ("the largest where NumPy has it, the same float"
                                                             if "stages" in group else "every bit NumPy's"))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--run", default="", help="command prefix, e.g. qemu-aarch64 -cpu cortex-a76")
    ap.add_argument("--shared", action="store_true", help="only what MiniCPM5's images have of these")
    ap.add_argument("--head", type=int, default=128, help="a head's size in attention: 256 for Qwen3.5's images")
    ap.add_argument("--rows", type=int, default=1, help="the rows whose output layer's first stage is one read (OUT_ROWS)")
    args = ap.parse_args()
    rng = np.random.default_rng(26)
    cases = []

    def case(group, name, rec, w):
        if args.shared and (group.startswith("4-bit") or "output layer" in group or name in ("the gate",) or "rotation of" in name):
            return
        cases.append((group, name, rec, w))

    # the 4-bit rows
    for n, k in ((48, 256), (33, 2048), (16, 7680), (7, 1024)):
        for c in range(6):
            W = weights(rng, n, k, c == 4)                                          # 4: the largest weights
            x = (rng.standard_normal(k) * rng.uniform(0.05, 30)).astype(f32)
            if c == 1:
                x[rng.integers(0, k, 3)] *= 200                                     # outliers
            if c == 2:
                x[:64] = 0                                                         # blocks of zeros
            if c == 3:
                x = (x * 1e-4).astype(f32)                                         # small, as a convolution's are
            if c == 5:
                x = np.round(x * 3).astype(f32) / f32(3)                           # values that tie when rounded
            q, xs, xt = quant(x)
            case("4-bit rows and their vector", f"the vector, {k} values, case {c}",
                 record(26, [("b", 0), k], [x.tobytes()], k + k // 8), xt)
            case("4-bit rows and their vector", f"{n} rows of {k}, case {c}",
                 record(28, [2, ("b", 0), ("b", 1), k, 0, n], [W, x.tobytes()], 4 * n), rows(W, n, k, q, xs).astype("<f4").tobytes())
    for n, k, vs in ((19, 256, (2, 3, 4, 7)), (11, 2048, (2, 3, 5, 6, 33)), (5, 7680, (3, 7, 21, 22, 48)), (9, 1024, (20, 31))):
        for v in vs:
            W = weights(rng, n, k)
            x = (rng.standard_normal((v, k)) * rng.uniform(0.05, 30, (v, 1))).astype(f32)
            case("4-bit rows and their vector", f"{n} rows of {k}, a batch of {v}",
                 record(30, [v, ("b", 0), ("b", 1), k, 0, n], [W, x.tobytes()], 4 * n * v),
                 b"".join(rows(W, n, k, *quant(x[i])[:2]).astype("<f4").tobytes() for i in range(v)))

    # the exponentials: every range's ends, and floats at random
    ends = [0.0, -0.0, 1.0, -1.0, 88.0, 88.72283, 88.72284, 88.8, 89.0, -103.0, -103.2789, -103.279, -103.9, -103.972,
            -103.9721, -104.0, -150.0, 200.0, np.inf, -np.inf, np.nan, 1e-30, -1e-30, 0.010830, -0.010831]
    x = np.concatenate([np.array(ends, f32), (rng.standard_normal(4000) * 30).astype(f32), rng.uniform(-104, 89, 4000).astype(f32),
                        rng.integers(0, 1 << 32, 2000, dtype=np.uint32).view(f32)])
    with np.errstate(all="ignore"):
        e = np.array([expf(v) for v in x], f32)
        case("exponential and gate", "expf", record(41, [("b", 0), len(x)], [x.tobytes()], 4 * len(x)), e.tobytes())
        g = np.array([f32(1) / (f32(1) + expf(-v)) for v in x], f32)
        case("exponential and gate", "the gate", record(42, [("b", 0), len(x)], [x.tobytes()], 4 * len(x)), g.tobytes())

        # the gated product: silu(gate) x up, the exponential four at a time
        gate = np.concatenate([x[:10024].copy(), (rng.standard_normal(7680) * 4).astype(f32)])
        gate[np.isnan(gate)] = 3
        up = (rng.standard_normal(len(gate)) * 3).astype(f32)
        w = ((gate / (f32(1) + v_expf(f32(0) - gate))).astype(f32) * up).astype(f32)
    case("norm, gated product and rotation", "the gated product",
         record(12, [("b", 0), len(gate)], [up.tobytes()], 4 * len(gate), gate.tobytes()), w.tobytes())

    # the norm
    for n in (2048, 256, 7680):
        for c in range(3):
            x = (rng.standard_normal(n) * (1e-3, 1, 300)[c]).astype(f32)
            g = (rng.standard_normal(n) + 1).astype(f32)
            eps = f32(1e-5)
            mean = f32(np.add.accumulate((x * x).astype(f32).astype(f64))[-1] / n)      # in order, as doubles
            scale = f32(1) / np.sqrt(f32(mean + eps))
            case("norm, gated product and rotation", f"the norm of {n}, case {c}",
                 record(10, [("b", 0), ("b", 1), n, int(np.array(eps).view(np.uint32))], [x.tobytes(), g.tobytes()], 4 * n),
                 ((x * scale).astype(f32) * g).astype(f32).tobytes())

    # the rotation
    for heads in (16, 4, 1):
        v = rng.standard_normal((heads, 128)).astype(f32)
        ang = rng.uniform(-40, 40, 64)
        c, s = np.cos(ang).astype(f32), np.sin(ang).astype(f32)
        a, b = v[:, :64], v[:, 64:]
        w = np.concatenate([fma(a, c, -(b * s).astype(f32)), fma(a, s, (b * c).astype(f32))], axis=1)
        case("norm, gated product and rotation", f"the rotation of {heads} heads",
             record(9, [("b", 0), ("b", 1), heads, 128], [c.tobytes(), s.tobytes()], v.nbytes, v.tobytes()), w.tobytes())

    # the embedding and the output layer
    for n, k in ((37, 2048), (64, 256), (9, 1024)):
        for c in range(5):
            E, q6, sc, d6 = emb_rows(rng, n, k, c == 4)
            x = (rng.standard_normal(k) * rng.uniform(0.05, 30)).astype(f32)
            if c == 1:
                x[rng.integers(0, k, 3)] *= 200
            if c == 2:
                x[:256] = 0
            if c == 3:
                x = np.round(x * 3).astype(f32) / f32(3)
            w = ((d6[0].repeat(16) * sc[0].astype(f32)).astype(f32)[:, None] * q6[0].astype(f32)).astype(f32)
            case("embedding and output layer", f"a row of {k} as floats, case {c}",
                 record(43, [("b", 0), k], [E[:k + k // 16 + k // 128]], 4 * k), w.tobytes())
            q8, d8, lie = quant8(x)
            case("embedding and output layer", f"{n} rows of {k}, case {c}",
                 record(44, [("b", 0), ("b", 1), k, n], [E, x.tobytes()], 4 * n + k + k // 64),
                 out_rows(q6, sc, d6, q8, d8).astype("<f4").tobytes() + lie)

    # the output layer in two stages: what it leaves in each row is that row's logit, or a limit
    # above it and below the largest lower limit
    def two(exact, n):
        def check(got):
            out = np.frombuffer(got[:4 * n], "<f4")
            low, redone = struct.unpack("<fI", got[4 * n:4 * n + 8])
            best = int(exact.argmax())
            same = out.view(np.uint32) == exact.view(np.uint32)
            return (int(out.argmax()) == best and same[best] and bool((out[~same] > exact[~same]).all())
                    and bool((out[~same] < exact[best]).all()) and low <= exact[best] and same.sum() <= redone <= n)
        return 4 * n + 8, check
    for n, k, shares in ((512, 2048, 1), (1024, 2048, 3), (64, 2048, 4), (256, 1024, 2), (128, 256, 1)):
        for c in range(4):
            E, q6, sc, d6 = emb_rows(rng, n, k, c == 3)
            gain = np.ones(k, f32)
            big = rng.choice(k, 64, replace=False)
            gain[big] = 40                                                          # the columns kept whole
            x = (rng.standard_normal(k) * 0.02).astype(f32)
            x[big] = (rng.standard_normal(64) * 30).astype(f32)
            if c == 1:
                x = (rng.standard_normal(k) * 3).astype(f32)                       # nothing stands out: most rows redone
            if c == 2:
                E, q6, sc, d6 = emb_rows(rng, n, k)
                rows6 = np.frombuffer(E, np.uint8).reshape(n, -1).copy()
                rows6[7] = rows6[n - 5]                                            # two rows the same: the first of equals
                E = rows6.tobytes()
                q6[7], sc[7], d6[7] = q6[n - 5], sc[n - 5], d6[n - 5]
            q8, d8, _ = quant8(x)
            exact = out_rows(q6, sc, d6, q8, d8)
            if c == 2:
                x = (x * np.sign(exact[7])).astype(f32)                             # and they the largest, if the vector allows
                q8, d8, _ = quant8(x)
                exact = out_rows(q6, sc, d6, q8, d8)
            # as each row of a pass of each size, the other rows another vector (a driver built with OUT_ROWS)
            ways = [(row, of) for of in range(1, args.rows + 1) for row in range(of)]
            for row, of in ways if c == 0 else ways[(len(cases) + c) % len(ways):][:1]:
                case("output layer in two stages", f"{n} rows of {k} in {shares} shares, case {c}" + (f", row {row} of {of}" if args.rows > 1 else ""),
                     record(46, [("b", 0), ("b", 1), ("b", 2), n, k, shares, row, of], [E, gain.tobytes(), x.tobytes()], 4 * n + 8), two(exact, n))

    # attention: pos, tokens, window, where the turn's tokens start, the turn's tokens (0: alone), the way
    for pos, n, win, ti, tn, way in ((0, 1, 4096, 0, 0, "chunk"), (37, 1, 4096, 0, 0, "chunk"), (255, 1, 256, 0, 0, "chunk"),
                                     (0, 23, 4096, 0, 23, "chunk"), (60, 3, 4096, 60, 63, "chunk"), (300, 2, 256, 520, 540, "chunk"),
                                     (256, 1, 4096, 0, 0, "split"), (301, 1, 256, 0, 0, "split"), (700, 1, 4096, 0, 0, "split"),
                                     (600, 1, 256, 0, 0, "split"), (0, 5, 4096, 0, 64, "tiled"), (59, 5, 4096, 59, 64, "tiled"),
                                     (130, 4, 256, 20, 100, "tiled"), (330, 3, 256, 520, 600, "tiled"), (511, 2, 4096, 1022, 1100, "tiled")):
        cells = (pos + n + 255) // 256 * 256
        K = (rng.standard_normal((cells, args.head)) * rng.uniform(0.3, 3)).astype(np.float16)
        V = rng.standard_normal((cells, args.head)).astype(np.float16)
        q = (rng.standard_normal((n, 4, args.head)) * rng.uniform(0.3, 6)).astype(f32)
        w = np.stack([np.stack([attend(q[t, h], K, V, pos + t, max(0, pos + t - win + 1), way) for h in range(4)]) for t in range(n)])
        case("attention", f"{n} at position {pos}, a window of {win}, {way}",
             record(45, [("b", 0), ("b", 1), ("b", 2), pos, n, win, ti, tn, cells, 1], [K.tobytes(), V.tobytes(), q.tobytes()], q.nbytes),
             w.astype("<f4").tobytes())

    sys.exit(check(args.driver, args.run, cases, "the shared" if args.shared else "LFM3's"))


if __name__ == "__main__":
    main()
