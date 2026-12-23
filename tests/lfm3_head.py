#!/usr/bin/env python3
"""LFM3's head for multi-token prediction (engine/lfm3.s; docs/DESIGN.md, D31) on recorded states.

No oracle says what the head guesses: llama.cpp has no head for this model,
and a guess that is not the token that came costs time and no token. What
there is to hold the engine's head to is the head itself, written from its
repository's description, on streams llama.cpp's build of the model gave
(tests/expected/lfm3-mtp/head: 96 positions of two replies).

  the file's rows   the head in NumPy on the model file's own numbers,
                    operation for operation as the engine's routines have
                    them, which tests/lfm3_kernel.py holds each to: the 4-bit
                    rows on a vector rounded as llama.cpp's Q8_0, the norm,
                    the gated product, the output layer's rows on a vector
                    rounded as its Q8_K. The head's blocks are layers of the
                    model's kind, so this is the arithmetic a layer has. The
                    engine has to send as many guesses at each position, the
                    same tokens, and give the output layer the same vector,
                    every bit.
  a pass's rows     the same states as generate gives them, the positions the
                    guesses were right about as rows of a pass: every bit
                    the same as a position at a time.
  the head as       the recorded guesses and vectors of the head with its
  floats            matrices as trained, no vector rounded, every row of the
                    output layer read. The engine's guess has to be its guess
                    wherever that one's lead is CLEAR or more and its token
                    is one the engine reads, and the vectors agree to within
                    FLOAT_TOL: what the 4-bit rows and the rounded vectors
                    cost.

Usage: lfm3_head.py --run build/test-lfm3-mtp/run --model models/lfm3-1.7b-mtp-q4_0.asmbin
                    [--all] [--threads 4] [--prefix "qemu-aarch64 -cpu cortex-a76"] [--states 24]

--all: the build that reads a guess from every row of the output layer
(GUESS=all). --states: so many positions of each reply and no more.
"""
import argparse
import json
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lfm3_kernel import fma, quant, quant8, v_expf  # noqa: E402

f32, f64 = np.float32, np.float64
FLOAT_TOL = 1.0         # a value of the vector for the output layer, the engine against the head as floats
CLEAR = 1.0             # a lead of the head as floats that the 4-bit rows have to keep the guess of


def constants():
    """The head's numbers in engine/constants.inc, from the part that is LFM3's with the head."""
    s = open(os.path.join(HERE, "..", "engine", "constants.inc")).read()
    s = s[s.index("CTX_HFLOOR"):]
    return {n: int(re.search(r"\.equ\s+%s,\s*(\d+)" % n, s).group(1)) for n in ("GUESSES", "GUESS_ROWS", "LEAD_FIRST", "LEAD_NEXT")}


class File:
    """The model file's head and output layer, in the parts the arithmetic takes them in."""

    def __init__(self, path, every, listed):
        m = np.memmap(path, dtype=np.uint8, mode="r")
        hdr = struct.unpack("<II8I2f4I7QI", m[:124].tobytes())
        if hdr[1] != 12 or not hdr[15] & 2048:
            sys.exit("%s: not a file with the head" % path)
        self.dim, self.hidden, self.vocab, self.eps = hdr[2], hdr[3], hdr[8], f32(hdr[10])
        dim, self.m, self.at = self.dim, m, 64 * hdr[23]
        count = int(self.take(4).view("<u4")[0])
        self.at += 60
        self.ids = self.take(4 * count).view("<u4").astype(np.int64)
        self.pad()
        self.norm = {n: self.floats(dim) for n in ("enorm", "hnorm", "last")}
        self.pad()
        self.eh = self.q4(dim, 2 * dim)
        self.blocks = []
        for _ in range(2):
            b = {}
            self.pad()
            self.at += 64
            for n in ("attn", "post_attn", "ffn", "post_ffn"):
                b[n] = self.floats(dim)
            self.pad()
            b["in"] = self.q4(3 * dim, dim)
            self.pad()
            b["taps"] = self.floats(7 * dim).reshape(7, dim)
            self.pad()
            b["out"] = self.q4(dim, dim)
            self.pad()
            b["gate_up"] = self.q4(2 * self.hidden, dim)
            self.pad()
            b["down"] = self.q4(dim, self.hidden)
            self.blocks.append(b)
        self.pad()
        if self.at != len(m):
            sys.exit("%s: the head does not end the file" % path)
        # the embedding, which is the output layer: all of it, or the rows a guess is read from, in the rows' order
        self.row = dim + dim // 16 + dim // 128
        self.emb = m[hdr[17]:hdr[17] + self.vocab * self.row].reshape(self.vocab, self.row)
        self.rows = np.arange(self.vocab) if every else np.sort(self.ids[:listed])
        n = len(self.rows)
        self.A, self.d6 = np.empty((dim // 32, n, 32), f32), np.empty((n, dim // 256), f32)
        for i in range(0, n, 8000):
            q, sc, d = self.parts(self.rows[i:i + 8000])
            self.A[:, i:i + len(q)] = (q * sc[:, :, None]).reshape(len(q), dim // 32, 32).transpose(1, 0, 2)
            self.d6[i:i + len(q)] = d

    def take(self, n):
        self.at += n
        return self.m[self.at - n:self.at]

    def pad(self):
        self.at += -self.at % 64

    def floats(self, n):
        return np.array(self.take(4 * n).view("<f4"))

    def q4(self, n, k):
        """A matrix of 4-bit rows (tools/lfm3_export.py has the layout): each 32's weights over their scale, for every
        row [k/32][n][32], and the scales [n][k/32]."""
        b = self.take(n * (k // 2 + k // 16)).reshape(n, k // 2 + k // 16)
        c = b[:, :k // 2].reshape(n, k // 128, 4, 4, 4)                               # [four][i][l][t]
        codes = np.stack([c & 15, c >> 4 ^ 8], axis=4).transpose(0, 1, 3, 2, 4, 5)   # [four][l][i][half][t]
        codes = codes.reshape(n, k // 32, 32).transpose(1, 0, 2).astype(f32) - 8
        return np.ascontiguousarray(codes), np.ascontiguousarray(b[:, k // 2:]).view("<f2").astype(f32)

    def parts(self, ids):
        """Rows of the embedding: values [n][k/16][16] and the scales of each 16 [n][k/16], both whole numbers, and of
        each 256 [n][k/256]."""
        b, k = self.emb[ids], self.dim
        q = b[:, :k].view(np.int8).reshape(len(b), k // 64, 4, 4, 4).transpose(0, 1, 3, 2, 4).reshape(len(b), k // 16, 16)
        return (q.astype(f32), b[:, k:k + k // 16].view(np.int8).astype(f32),
                np.ascontiguousarray(b[:, k + k // 16:]).view("<f2").astype(f32))

    def floats_of(self, tok):
        """emb_row: a weight is the scale of its 256 times the scale of its 16, rounded, times its value."""
        q, sc, d = self.parts(np.array([tok]))
        return ((d[0].repeat(16) * sc[0]).astype(f32)[:, None] * q[0]).astype(f32).reshape(-1)

    def logits(self, x):
        """out_quant and the rows' products: the vector as llama.cpp's Q8_K, a 256's sum a whole number (the sums of
        32 here are exact as floats), a fused step for each 256."""
        q8, d8, _ = quant8(x)
        q8 = q8.astype(f32).reshape(-1, 32)
        acc = np.zeros(len(self.rows), f32)
        for b in range(self.dim // 256):
            isum = np.zeros(len(self.rows), np.int64)
            for c in range(8 * b, 8 * b + 8):
                isum += (self.A[c] @ q8[c]).astype(np.int64)
            acc = fma((self.d6[:, b] * d8[b]).astype(f32), isum.astype(f32), acc)
        return acc


def norm(x, g, eps):
    """rmsnorm: the squares summed in order as doubles."""
    mean = f32(np.add.accumulate((x * x).astype(f32).astype(f64))[-1] / len(x))
    return ((x * (f32(1) / np.sqrt(f32(mean + eps)))).astype(f32) * g).astype(f32)


def mm(M, x):
    """4-bit rows on a vector (matmul4_range): the vector as llama.cpp's Q8_0, a sub-block's sum a whole number, one
    running sum a row and a fused step a sub-block."""
    C, d = M
    q, xs, _ = quant(x)
    q = q.astype(f32)
    acc = np.zeros(C.shape[1], f32)
    for j in range(len(C)):
        acc = fma(C[j] @ q[j], (d[:, j] * xs[j]).astype(f32), acc)
    return acc


class Head:
    """The head, a row at a time, with the state an engine keeps (the head's repository, docs/HEAD.md): the u of the
    reply's last six rows, and while one position's guesses are made the u of its rows in each block."""

    def __init__(self, f, bounds):
        self.f, self.bounds, self.hist = f, bounds, []

    def reset(self):
        self.hist = []

    def first(self, h, tok):
        """A row begins (r_hcat), and its first block as far as u."""
        f, b, D = self.f, self.f.blocks[0], self.f.dim
        x = mm(f.eh, np.concatenate([norm(f.floats_of(tok), f.norm["enorm"], f.eps), norm(h, f.norm["hnorm"], f.eps)]))
        bcg = mm(b["in"], norm(x, b["attn"], f.eps))
        return x, bcg[D:2 * D], (bcg[:D] * bcg[2 * D:]).astype(f32)

    def rest(self, b, x, c, us):
        """us: this row's u, then the rows' before it, newest first: the last tap is this row's. The taps in their
        order, the four oldest a product rounded and then added, the three newest fused (r_u)."""
        f = self.f
        z = np.zeros(f.dim, f32)
        for tap in range(7):
            if 6 - tap < len(us):
                u = us[6 - tap]
                z = (z + (u * b["taps"][tap]).astype(f32)).astype(f32) if tap < 4 else fma(u, b["taps"][tap], z)
        x = (x + norm(mm(b["out"], (z * c).astype(f32)), b["post_attn"], f.eps)).astype(f32)
        gu = mm(b["gate_up"], norm(x, b["ffn"], f.eps))
        g, up = gu[:f.hidden], gu[f.hidden:]
        with np.errstate(all="ignore"):
            act = ((g / (f32(1) + v_expf(f32(0) - g))).astype(f32) * up).astype(f32)
        return (x + norm(mm(b["down"], act), b["post_ffn"], f.eps)).astype(f32)

    def passed(self, h, tok):
        self.hist = (self.hist + [self.first(h, tok)[2]])[-6:]

    def guess(self, h, a):
        """The guesses sent after a, each carried on from the one before, until one's lead is under its bound; and the
        last vector the output layer was given."""
        f, D = self.f, self.f.dim
        mine, mine2, sent = [], [], []
        state, tok = h, a
        for bound in self.bounds:
            x, c, u = self.first(state, tok)
            o = self.rest(f.blocks[0], x, c, [u] + mine[::-1] + self.hist[::-1])
            mine.append(u)
            bcg = mm(f.blocks[1]["in"], norm(o, f.blocks[1]["attn"], f.eps))
            u2 = (bcg[:D] * bcg[2 * D:]).astype(f32)
            o = self.rest(f.blocks[1], o, bcg[D:2 * D], [u2] + mine2[::-1])
            mine2.append(u2)
            out = norm(o, f.norm["last"], f.eps)
            logits = f.logits(out)
            top = int(np.argmax(logits))                # the first of equals: the rows are in their order
            best = logits[top]
            logits[top] = -np.inf
            if f32(best - logits.max()) < f32(bound):
                break
            tok = int(f.rows[top])
            sent.append(tok)
            state = out
        self.hist = (self.hist + [mine[0]])[-6:]
        return sent, out


def engine(args, H, recs, flags):
    """The test program on the states: for each that is not a pass's row, (guesses, the last vector's first four)."""
    with tempfile.NamedTemporaryFile(suffix=".states") as t:
        for i, r in enumerate(recs):
            t.write(struct.pack("<I", r["token"] | flags[i]) + H[i].tobytes())
        t.flush()
        r = subprocess.run(shlex.split(args.prefix) + [args.run, args.model, str(args.threads), "1", "4", t.name], capture_output=True)
    m = re.search(r"HEAD:([0-9,]*)", r.stderr.decode(errors="replace"))
    if r.returncode or not m:
        sys.exit("the test program: exit status %d, no HEAD line" % r.returncode)
    w, out, at = [int(x) for x in m.group(1).split(",")], [], 0
    while at < len(w):
        n = w[at]
        out.append((w[at + 1:at + 1 + n], np.array(w[at + 1 + n:at + 5 + n], np.uint32).view(f32)))
        at += 5 + n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--states", type=int, default=0)
    ap.add_argument("--expected", default=os.path.join(HERE, "expected", "lfm3-mtp", "head"))
    args = ap.parse_args()
    c = constants()
    G, bounds = c["GUESSES"], [c["LEAD_FIRST"] / 8] + [c["LEAD_NEXT"] / 8] * (c["GUESSES"] - 1)       # eighths: exact
    f = File(args.model, args.all, c["GUESS_ROWS"])
    recs = json.load(open(os.path.join(args.expected, "MANIFEST.json")))["rows"]
    H = np.fromfile(os.path.join(args.expected, "h.f32"), "<f4").reshape(len(recs), f.dim)
    first = [i == 0 or recs[i]["run"] != recs[i - 1]["run"] for i in range(len(recs))]
    if args.states:
        keep, n = [], 0
        for i in range(len(recs)):
            n = 0 if first[i] else n + 1
            if n < args.states:
                keep.append(i)
        recs, H, first = [recs[i] for i in keep], H[keep], [first[i] for i in keep]
    N = len(recs)
    where = "under " + args.prefix.split()[-1] if args.prefix else "native"
    failed = False

    def say(bad, what, text):
        nonlocal failed
        failed |= bool(bad)
        print("  %s  %-18s %s" % ("FAIL" if bad else "ok  ", what, text))

    # a position at a time, against NumPy on the file's rows
    head, want = Head(f, bounds), []
    for i in range(N):
        if first[i]:
            head.reset()
        want.append(head.guess(H[i], recs[i]["token"]))
    got = engine(args, H, recs, [first[i] << 31 for i in range(N)])
    if len(got) != N:
        sys.exit("the test program: %d positions' lines, not %d" % (len(got), N))
    bad = [i for i in range(N) if got[i][0] != want[i][0] or got[i][1].tobytes() != want[i][1][:4].tobytes()]
    say(bad, "the file's rows", "%d positions %s, %d guesses sent: the guesses and the output layer's vector %s"
        % (N, where, sum(len(g[0]) for g in got), "differ, first at position %d" % bad[0] if bad else "every bit NumPy's"))

    # as generate gives them: the positions a guess was right about are a pass's rows
    flags, i, lone = [], 0, []
    while i < N:
        lone.append(i)
        flags.append(first[i] << 31)
        m = 0                                           # guesses that were the tokens that came, with a position after them
        while (m < len(got[i][0]) and i + m + 2 < N and not any(first[i + 1:i + m + 3])
               and got[i][0][m] == recs[i + 1 + m]["token"]):
            m += 1
        flags += [1 << 30] * m
        i += m + 1
    again = engine(args, H, recs, flags)
    rows = sum(1 for x in flags if x >> 30 & 1)
    same = len(again) == len(lone) and all(again[j][0] == got[i][0] and again[j][1].tobytes() == got[i][1].tobytes()
                                           for j, i in enumerate(lone))
    say(not same or not rows, "a pass's rows", "%d of the positions as rows of a pass, the %d others' guesses and vectors %s"
        % (rows, len(lone), "every bit the same" if same else "differ"))

    # against the head as floats
    listed = set(int(x) for x in f.rows)
    n = eq = clear = 0
    bad, worst = [], 0.0
    for i in range(N):
        toks, out4 = got[i]
        r = recs[i]
        k = len(toks)
        chain = True                                    # the tokens the rows before were carried on from are the same
        for d in range(k):
            if not chain:
                break
            n += 1
            eq += toks[d] == r["guesses"][d]
            if r["leads"][d] >= CLEAR and r["guesses"][d] in listed:
                clear += 1
                if toks[d] != r["guesses"][d]:
                    bad.append(i)
            chain = toks[d] == r["guesses"][d]
        d = min(k, G - 1)
        if toks[:d] == r["guesses"][:d]:
            diff = float(np.abs(out4 - np.array(r["out_first4"][d], f32)).max())
            worst = max(worst, diff)
            if not diff <= FLOAT_TOL:
                bad.append(i)
    say(bad or not clear, "the head as floats", "%d guesses sent, %d its guess, among them all %d where its lead is %.1f or more; "
        "the vector within %.3f (allowed %.1f)" % (n, eq, clear, CLEAR, worst, FLOAT_TOL))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
