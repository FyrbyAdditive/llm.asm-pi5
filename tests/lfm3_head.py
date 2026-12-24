#!/usr/bin/env python3
"""LFM3's head for multi-token prediction, version 2.1 (engine/lfm3.s; docs/DESIGN.md, D31 and D36),
on its release's test vectors.

No oracle says what the head guesses: llama.cpp has no head for this model,
and a guess that is not the token that came costs time and no token. What
there is to hold the engine's head to is the head's release: 180 positions of
the Pi's own prompts and conversations, each with the model's streams there
(after its final norm and after layers 18 and 22, as llama.cpp gave them),
the conversation so far, and what the release's reference computes from them
a row at a time: the copy candidate, the guesses chained until "none of the
listed", each one's lead and its share.

  the reference     every guess of every position, all the chain whatever a
                    guess's share: the engine's tokens are the reference's.
                    But where the narrow table keeps another 64: the engine's
                    sums are llama.cpp's fused ones and the reference's are
                    not, a last bit of difference moves an 8-bit rounding
                    after it, and a score near the 64th can come out on the
                    other side of it. A guess may differ where the
                    reference's token is not among the engine's 64, at CUT of
                    the guesses at most.
  the file's rows   the head in NumPy on the model file's own numbers,
                    operation for operation as the engine's routines have
                    them, which tests/lfm3_kernel.py holds each to. The
                    engine has to give the same guesses, and for the last
                    guess read at each position the same vector to the output
                    layer, the same tokens kept of the narrow table's scores
                    in the same order and the same logit for each, every bit.
                    NumPy's leads are within LEAD_TOL of the reference's and
                    its shares within SHARE_TOL, as far along a chain as the
                    guesses are the same.
  what is sent      the same positions as generate has them: a guess is sent
                    while its share is the bound or more, and where the
                    conversation's end repeats TRUST tokens of before, the
                    tokens that followed them are sent and the head is not
                    run. The engine sends what NumPy does.
  the model's own   the conversation up to a position through the model, and
  streams           the head on the streams the engine kept of it: the two
                    layers' are the ones the release recorded, to within
                    STREAM_TOL of their size (the release's are of a reply
                    decoded a token at a time and these of one pass, which
                    llama.cpp sums another way), and the first guess is the
                    reference's wherever its lead is CLEAR or more.

Usage: lfm3_head.py --run build/test-lfm3-mtp/run --model models/lfm3-1.7b-mtp-v2.1-q4_0.asmbin
                    [--vectors models/lfm3-mtp-head-v2.1/vectors] [--threads 4]
                    [--prefix "qemu-aarch64 -cpu cortex-a76"] [--rows 60]

--rows: so many of the positions and no more, spread over the runs.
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
from lfm3_kernel import expf, fma, quant, v_expf  # noqa: E402

f32, f64 = np.float32, np.float64
LEAD_TOL = 0.1          # a lead, NumPy on the file's rows against the reference
SHARE_TOL = 0.02        # and a share
CUT = 0.01              # of the guesses, those that may differ because the narrow table kept another 64
STREAM_TOL = 0.05       # the engine's own stream against the recorded one, the largest difference over the largest value
CLEAR = 1.0             # a lead of the reference's that the model's own streams have to keep the guess of
OWN = 48                # the longest conversation that goes through the model for its own streams
CLASS = [0, 1, 2, 3, 4, 5, 5, 5, 6]     # of a run's length (the release's config.json)
EVERY = 8               # head_n's flag: all the chain, and the head whatever the run


def constants():
    """The head's numbers in engine/constants.inc, from the part that is LFM3's with the head."""
    s = open(os.path.join(HERE, "..", "engine", "constants.inc")).read()
    s = s[s.index("CTX_HTAP"):]
    names = ("GUESSES", "HEAD_ROWS", "HEAD_KEPT", "HEAD_RANK", "HEAD_FFN", "HEAD_MID", "TAP_A", "TAP_B", "RUN_MAX", "TRUST",
             "SHARE_FIRST", "SHARE_NEXT")
    return {n: int(re.search(r"\.equ\s+%s,\s*(\d+)" % n, s).group(1)) for n in names}


class File:
    """The model file's head and output layer, in the parts the arithmetic takes them in."""

    def __init__(self, path):
        m = np.memmap(path, dtype=np.uint8, mode="r")
        hdr = struct.unpack("<II8I2f4I7QI", m[:124].tobytes())
        if hdr[1] != 15 or not hdr[15] & 2048:
            sys.exit("%s: not a file with the head's version 2.1" % path)
        self.dim, self.vocab, self.eps = hdr[2], hdr[8], f32(hdr[10])
        dim, self.m, self.at = self.dim, m, 64 * hdr[23]
        self.shape = [int(x) for x in self.take(32).view("<u4")]
        count, self.rank, self.ffn, self.mid, _, _, classes, guesses = self.shape
        self.at += 32
        self.ids = self.take(4 * count).view("<u4").astype(np.int64)
        self.pad()
        self.first = self.vectors("enorm", "hnorm", ("cnorm", classes), "tap_a", "tap_b", "last", "other", ("cgate", classes))
        self.first["cbias"] = self.floats(classes)
        self.eh = self.q4(dim, 3 * dim)
        self.tap_a, self.tap_b = self.q4(dim, dim), self.q4(dim, dim)
        self.pad()
        self.at += 64
        b = self.block = self.vectors("attn", "post_attn", "ffn", "post_ffn")
        b["in"] = self.q4(3 * dim, dim)
        self.pad()
        b["taps"] = self.floats(7 * dim).reshape(7, dim)
        b["out"] = self.q4(dim, dim)
        b["gate_up"] = self.q4(2 * self.ffn, dim)
        b["down"] = self.q4(dim, self.ffn)
        self.pre_proj, self.pre_rows = self.q4(self.rank, dim), self.q4(count, self.rank)
        self.depth = []
        for _ in range(2, guesses + 1):
            self.pad()
            d = self.vectors("enorm", "hnorm", ("cnorm", classes), "post")
            d["in"], d["out"] = self.q4(self.mid, 3 * dim), self.q4(dim, self.mid)
            self.depth.append(d)
        self.pad()
        if self.at != len(m):
            sys.exit("%s: the head does not end the file" % path)
        self.row = dim + dim // 16 + dim // 128     # the embedding, which is the output layer
        self.emb = m[hdr[17]:hdr[17] + self.vocab * self.row].reshape(self.vocab, self.row)

    def take(self, n):
        self.at += n
        return self.m[self.at - n:self.at]

    def pad(self):
        self.at += -self.at % 64

    def floats(self, n):
        return np.array(self.take(4 * n).view("<f4"))

    def vectors(self, *names):
        out = {}
        for n in names:
            out[n] = self.floats(self.dim) if isinstance(n, str) else None
            if out[n] is None:
                out.pop(n)
                out[n[0]] = self.floats(n[1] * self.dim).reshape(n[1], self.dim)
        return out

    def q4(self, n, k):
        """A matrix of 4-bit rows on a 64-byte boundary (tools/lfm3_export.py has the layout): each 32's weights over
        their scale, for every row [k/32][n][32], and the scales [n][k/32]."""
        self.pad()
        b = self.take(n * (k // 2 + k // 16)).reshape(n, k // 2 + k // 16)
        c = b[:, :k // 2].reshape(n, k // 128, 4, 4, 4)                               # [four][i][l][t]
        codes = np.stack([c & 15, c >> 4 ^ 8], axis=4).transpose(0, 1, 3, 2, 4, 5)   # [four][l][i][half][t]
        codes = codes.reshape(n, k // 32, 32).transpose(1, 0, 2).astype(f32) - 8
        return np.ascontiguousarray(codes), np.ascontiguousarray(b[:, k // 2:]).view("<f2").astype(f32)

    def rows(self, ids):
        """emb_row for each: a weight is the scale of its 256 times the scale of its 16, rounded, times its value."""
        b, k = self.emb[np.asarray(ids)], self.dim
        q = b[:, :k].view(np.int8).reshape(len(b), k // 64, 4, 4, 4).transpose(0, 1, 3, 2, 4).reshape(len(b), k // 16, 16)
        sc = b[:, k:k + k // 16].view(np.int8).astype(f32)
        d = np.ascontiguousarray(b[:, k + k // 16:]).view("<f2").astype(f32)
        return ((d.repeat(16, axis=1) * sc).astype(f32)[:, :, None] * q.astype(f32)).astype(f32).reshape(len(b), k)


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


def rounded(x):
    """h_q8: the vector as llama.cpp's Q8_0 and back to floats, a value its whole number times the scale as a half."""
    q, xs, _ = quant(x)
    return (q.astype(f32) * xs[:, None]).astype(f32).reshape(-1)


def dots(A, b):
    """h_dot for each row of A: sixteen values a step into four sums of four lanes, each step fused; the four sums
    added in pairs, then the lanes in pairs."""
    acc = np.zeros((len(A), 4, 4), f32)
    A, b = A.reshape(len(A), -1, 4, 4), b.reshape(-1, 4, 4)
    for i in range(len(b)):
        acc = fma(A[:, i], b[i], acc)
    v = ((acc[:, 0] + acc[:, 1]).astype(f32) + (acc[:, 2] + acc[:, 3]).astype(f32)).astype(f32)
    return ((v[:, 0] + v[:, 1]).astype(f32) + (v[:, 2] + v[:, 3]).astype(f32)).astype(f32)


def silu(x):
    with np.errstate(all="ignore"):
        return (x / (f32(1) + v_expf(f32(0) - x))).astype(f32)


def scan(hist, longest):
    """The copy candidate: the token after the longest earlier run that ends as hist ends, the latest of the longest,
    and the run's length and place; (-1, 0, -1) if the newest token has not come before."""
    best, at, n = 0, -1, len(hist)
    for j in range(n - 2, -1, -1):
        if hist[j] != hist[-1]:
            continue
        k = 1
        while k < longest and j - k >= 0 and hist[j - k] == hist[n - 1 - k]:
            k += 1
        if k > best:
            best, at = k, j
            if best == longest:
                break
    return (hist[at + 1], best, at) if best else (-1, 0, -1)


class Head:
    """The head, a row at a time, as its release's card has it and in the engine's order of operations."""

    def __init__(self, f, c):
        self.f, self.c = f, c

    def cat(self, part, tok, stream, hist):
        """What a guess's first matrix takes: the token's row, the stream and the candidate's row, each normed."""
        f = self.f
        cand, run, _ = scan(hist, self.c["RUN_MAX"])
        c = norm(f.rows([cand])[0], part["cnorm"][CLASS[run]], f.eps) if run else np.zeros(f.dim, f32)
        return np.concatenate([norm(f.rows([tok])[0], part["enorm"], f.eps), norm(stream, part["hnorm"], f.eps), c]), cand, run

    def block(self, h, taps, hist):
        """The first guess's stream: the three inputs, the two layers' streams, and the one block with no row before."""
        f, b, D, p = self.f, self.f.block, self.f.dim, self.f.first
        v, cand, run = self.cat(p, hist[-1], h, hist)
        x = mm(f.eh, v)
        x = (x + mm(f.tap_a, norm(taps[0], p["tap_a"], f.eps))).astype(f32)
        x = (x + mm(f.tap_b, norm(taps[1], p["tap_b"], f.eps))).astype(f32)
        bcg = mm(b["in"], norm(x, b["attn"], f.eps))
        z = fma((bcg[:D] * bcg[2 * D:]).astype(f32), b["taps"][6], np.zeros(D, f32))    # the newest tap alone, fused
        x = (x + norm(mm(b["out"], (z * bcg[D:2 * D]).astype(f32)), b["post_attn"], f.eps)).astype(f32)
        gu = mm(b["gate_up"], norm(x, b["ffn"], f.eps))
        act = (silu(gu[:f.ffn]) * gu[f.ffn:]).astype(f32)
        return (x + norm(mm(b["down"], act), b["post_ffn"], f.eps)).astype(f32), cand, run

    def step(self, d, o, hist):
        """A later guess's stream, from the one before and the guess."""
        f, p = self.f, self.f.depth[d]
        v, cand, run = self.cat(p, hist[-1], o, hist)
        act = (silu(mm(p["in"], v)) * f32(1)).astype(f32)
        return (o + norm(mm(p["out"], act), p["post"], f.eps)).astype(f32), cand, run

    def read(self, o, cand, run):
        """A guess from a stream: the narrow table's scores, the tokens kept, their rows of the output layer, the
        candidate's and "none of the listed" (-1). Returns the guess, its lead, the sum its share is one over, and
        the vector, the tokens and the logits."""
        f, p, K = self.f, self.f.first, self.c["HEAD_KEPT"]
        out = rounded(norm(o, p["last"], f.eps))
        score = mm(f.pre_rows, mm(f.pre_proj, out))[:self.c["HEAD_ROWS"]]
        toks = [int(f.ids[i]) for i in np.argsort(-score, kind="stable")[:K]]     # the smaller place first among equals
        if run and cand not in toks:
            toks.append(cand)
        val = dots(f.rows(toks), out)
        if run:
            c = CLASS[run]
            add = f32(dots(p["cgate"][c][None], out)[0] + p["cbias"][c])
            val[toks.index(cand)] = f32(val[toks.index(cand)] + add)
        toks.append(-1)
        val = np.append(val, dots(p["other"][None], out)).astype(f32)
        top = int(np.argmax(val))                       # the first of equals
        s = f32(0)
        for v in val:
            s = f32(s + expf(f32(v - val[top])))
        lead = float(val[top] - np.delete(val, top).max())
        return toks[top], lead, s, out, toks, val

    def guess(self, h, taps, hist, every):
        """The guesses after hist's last token, with leads and shares, the last read's vector, tokens and logits, and
        the tokens every read kept. every: the reference's chain, to "none of the listed". Otherwise what generate
        sends."""
        c, hist = self.c, list(hist)
        cand, run, at = scan(hist, c["RUN_MAX"])
        if not every and run >= c["TRUST"]:
            sent = []
            for i in range(c["GUESSES"]):               # one at a time: the second may be the first's copy
                hist.append(hist[at + 1 + i])
                sent.append(hist[-1])
            return sent, [], [], None, []
        sent, leads, shares, kept = [], [], [], []
        o, cand, run = self.block(h, taps, hist)
        for d in range(c["GUESSES"]):
            if d:
                o, cand, run = self.step(d - 1, o, hist)
            tok, lead, s, out, toks, val = self.read(o, cand, run)
            leads.append(lead)
            shares.append(float(f32(1) / s))
            kept.append(toks)
            bound = c["SHARE_FIRST"] if d == 0 else c["SHARE_NEXT"]
            if tok < 0 or not every and not f32(s * f32(bound)) <= f32(100):
                break
            sent.append(tok)
            hist.append(tok)
        return sent, leads, shares, (out, toks, val), kept


def engine(args, f, recs):
    """The test program on records (tokens, flags, streams or None for the model's own): for each, the guesses, and
    the last read's vector's first four values, its tokens and its logits; and the two layers' streams' first
    values for the model's own."""
    with tempfile.NamedTemporaryFile(suffix=".states") as t:
        for toks, flags, streams in recs:
            t.write(struct.pack("<II", len(toks), flags | (0 if streams is not None else 1 << 31)))
            t.write(np.asarray(toks, "<u4").tobytes())
            if streams is not None:
                t.write(np.concatenate(streams).astype("<f4").tobytes())
        t.flush()
        r = subprocess.run(shlex.split(args.prefix) + [args.run, args.model, str(args.threads), "1", "4", t.name], capture_output=True)
    lines = re.findall(r"HEAD:([0-9,]*)", r.stderr.decode(errors="replace"))
    if r.returncode or len(lines) != len(recs):
        sys.exit("the test program: exit status %d, %d HEAD lines for %d records" % (r.returncode, len(lines), len(recs)))
    out = []
    for line in lines:
        w = np.array([int(x) for x in line.split(",")], np.uint32)
        n, k = int(w[0]), int(w[1])
        at = 2 + n
        out.append({"sent": [int(x) for x in w[2:at]], "out4": w[at:at + 4].view(f32),
                    "toks": [int(x) if x != 0xffffffff else -1 for x in w[at + 4:at + 4 + k]],
                    "val": w[at + 4 + k:at + 4 + 2 * k].view(f32), "streams": w[at + 4 + 2 * k:].view(f32)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--vectors", default=os.path.join(HERE, "..", "models", "lfm3-mtp-head-v2.1", "vectors"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--rows", type=int, default=0)
    args = ap.parse_args()
    c = constants()
    f = File(args.model)
    if f.shape != [c["HEAD_ROWS"], c["HEAD_RANK"], c["HEAD_FFN"], c["HEAD_MID"], c["TAP_A"], c["TAP_B"], len(set(CLASS)), c["GUESSES"]]:
        sys.exit("%s: the head's sizes %r are not engine/constants.inc's" % (args.model, f.shape))
    man = json.load(open(os.path.join(args.vectors, "MANIFEST.json")))
    if (man["rows_read"], man["rows_kept"]) != (c["HEAD_ROWS"], c["HEAD_KEPT"]):
        sys.exit("the vectors are for %d rows scored and %d kept" % (man["rows_read"], man["rows_kept"]))
    recs = man["rows"]
    S = [np.fromfile(os.path.join(args.vectors, n), "<f4").reshape(len(recs), f.dim) for n in ("h.f32", "tap-18.f32", "tap-22.f32")]
    pick = list(range(len(recs)))
    if args.rows and args.rows < len(recs):
        pick = [int(i) for i in np.linspace(0, len(recs) - 1, args.rows).round()]
    hists = [man["runs"][recs[i]["run"]]["tokens"][:recs[i]["tokens"]] for i in pick]
    recs, S = [recs[i] for i in pick], [s[pick] for s in S]
    N = len(recs)
    where = "under " + args.prefix.split()[-1] if args.prefix else "native"
    failed = False

    def say(bad, what, text):
        nonlocal failed
        failed |= bool(bad)
        print("  %s  %-18s %s" % ("FAIL" if bad else "ok  ", what, text))

    head = Head(f, c)
    streams = [(S[0][i], S[1][i], S[2][i]) for i in range(N)]
    own = [i for i in range(N) if len(hists[i]) <= OWN][:4]
    got = engine(args, f, [(hists[i], 1 | EVERY, streams[i]) for i in range(N)]
                 + [(hists[i], 1, streams[i]) for i in range(N)]
                 + [(hists[i], 1 | EVERY, None) for i in own])
    full, sent, owns = got[:N], got[N:2 * N], got[2 * N:]

    # NumPy on the file's rows: the engine's every bit
    model = [head.guess(S[0][i], (S[1][i], S[2][i]), hists[i], True) for i in range(N)]
    bad = []
    for i in range(N):
        toks, _, _, (out, kept, val), _ = model[i]
        g = full[i]
        if (g["sent"] != toks or g["out4"].tobytes() != out[:4].tobytes() or g["toks"] != kept
                or g["val"].tobytes() != val.tobytes()):
            bad.append(i)
    say(bad, "the file's rows", "%d positions %s: the guesses, the vector for the output layer, the tokens kept and their logits %s"
        % (N, where, "differ from NumPy's, first at position %d" % pick[bad[0]] if bad else "every bit NumPy's"))

    # every guess of the chain, against the reference
    bad, cut, far, n, copies, lead, share = [], [], [], 0, 0, 0.0, 0.0
    for i in range(N):
        r, g = recs[i], full[i]["sent"]
        toks, leads, shares, _, kept = model[i]
        cand, run, _ = scan(hists[i], c["RUN_MAX"])
        copies += run > 0
        if hists[i][-1] != r["pick"] or [cand, run] != r["copy"]:
            bad.append(i)
            continue
        n += len(r["guesses"])
        same = 0                                        # reads whose guess is the reference's, -1 among them
        mine = g + [-1] * (len(g) < len(leads))
        while same < min(len(mine), len(r["guesses"])) and mine[same] == r["guesses"][same]:
            same += 1
        if same < len(r["guesses"]):
            if g != toks or same >= len(kept) or r["guesses"][same] in kept[same]:
                bad.append(i)
            else:
                cut.append(i)
        for d in range(same):
            lead, share = max(lead, abs(leads[d] - r["leads"][d])), max(share, abs(shares[d] - r["shares"][d]))
            if abs(leads[d] - r["leads"][d]) > LEAD_TOL or abs(shares[d] - r["shares"][d]) > SHARE_TOL:
                far.append(i)
    allowed = max(1, int(CUT * n))
    say(bad or far or len(cut) > allowed, "the reference", "%d reads, %d copy candidates: %s%s; the leads within %.3f of the "
        "reference's and the shares within %.3f (allowed %.1f and %.2f)%s"
        % (n, copies, "differ, first at position %d" % pick[bad[0]] if bad else "every guess the reference's",
           " but %d where its token is not among the 64 the narrow table kept here (position %s; %d allowed)"
           % (len(cut), ", ".join(str(pick[i]) for i in cut), allowed) if cut else "", lead, share, LEAD_TOL, SHARE_TOL,
           ", but not at position %d" % pick[far[0]] if far else ""))

    # what generate sends
    bad, n, trusted = [], 0, 0
    for i in range(N):
        toks, leads, _, _, _ = head.guess(S[0][i], (S[1][i], S[2][i]), hists[i], False)
        n += len(toks)
        trusted += not leads
        if sent[i]["sent"] != toks:
            bad.append(i)
    say(bad or not n, "what is sent", "%d guesses sent of the %d, the tokens after a repeat of %d at %d of the positions: %s"
        % (n, sum(len(g["sent"]) for g in full), c["TRUST"], trusted, "differ from NumPy's, first at position %d" % pick[bad[0]] if bad
           else "the engine's are NumPy's"))

    # the model's own streams
    bad, worst, clear = [], 0.0, 0
    for j, i in enumerate(own):
        w = owns[j]["streams"].reshape(3, -1)
        k = w.shape[1]
        diff = max(float(np.abs(w[s] - S[s][i][:k]).max() / np.abs(S[s][i]).max()) for s in range(3))
        worst = max(worst, diff)
        r = recs[i]
        sure = r["leads"][0] >= CLEAR and r["guesses"][0] >= 0
        clear += sure
        if not diff <= STREAM_TOL or sure and owns[j]["sent"][:1] != r["guesses"][:1]:
            bad.append(i)
    say(bad or not own, "the model's own", "%d conversations through the model: the three streams within %.4f of the "
        "recorded ones' size (allowed %.2f), the first guess the reference's at all %d with a lead of %.1f or more"
        % (len(own), worst, STREAM_TOL, clear, CLEAR))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
