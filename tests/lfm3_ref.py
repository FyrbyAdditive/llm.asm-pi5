#!/usr/bin/env python3
"""A NumPy model of the MODEL=lfm3 engine, reading the same .asmbin v6 file.

It is the engine's arithmetic written the short way: the tokenizer from the
file's tables, every matmul on the activation vector quantised as
engine/matmul.s quantises it (a scale and 32 int8 values a block), the rest
in float32. What differs from the engine is the order of the float additions.
A difference in the last bit of a value that is then quantised now and then
gives the next integer, so the logits agree to a few tenths and no closer,
and greedy tokens are the same unless two logits lie that close. So the
engine's tokens are not compared with this model's: tests/lfm3_record.py
feeds it the engine's and takes its logits where the engine picked.

    lfm3_ref.py MODEL --tokenize TEXT            the text's token ids
    lfm3_ref.py MODEL [--think] [--n N] TEXT     one chat turn, greedy: PROMPT_TOKENS and
                                                 GEN_TOKENS lines, as tests/run.s prints them
    lfm3_ref.py MODEL --ids 1,2,3 [--n N]        the same from token ids, with each pick's
                                                 five best logits
"""
import argparse
import struct
import sys

import numpy as np

f32 = np.float32
WINDOW, SWA_THETA, TAPS, ROTATED = 256, 10000.0, 7, 32
BOS, IM_START, IM_END, THINK, THINK_END, USER, ASSISTANT, NL = 124894, 124899, 124900, 124901, 124902, 5922, 63514, 207


class Model:
    def __init__(self, path):
        m = self.m = np.memmap(path, dtype=np.uint8, mode="r")
        h = struct.unpack("<II8I2f4I7QI", m[:124].tobytes())
        assert h[0] == 0x4C4D5341 and h[1] == 6 and h[15] == 79, "not an .asmbin v6 file"
        (self.dim, self.hidden, self.n_layers, self.heads, self.kv_heads, self.head_dim, self.vocab,
         self.max_seq) = h[2:10]
        self.eps, self.theta = f32(h[10]), h[11]
        self.eos = h[12:14]
        off_tok, off_emb, off_layers, _, off_norm, size = h[16:22]
        assert size == len(m)
        t = [int(x) + off_tok for x in np.frombuffer(m[off_tok:off_tok + 48].tobytes(), "<u8")]
        self.b2t = m[t[0]:t[0] + 1024].view("<u4")
        self.offs = m[t[1]:t[1] + 4 * (self.vocab + 1)].view("<u4")
        self.bytes = m[t[2]:t[2] + int(self.offs[-1])]
        ht = m[t[3]:t[3] + (16 << 19)].view(np.dtype([("key", "<u8"), ("merged", "<u4"), ("rank", "<u4")]))
        used = ht["rank"] != 0xFFFFFFFF
        self.merges = {int(k): (int(r), int(g)) for k, g, r in zip(ht["key"][used], ht["merged"][used], ht["rank"][used])}
        self.page = m[t[4]:t[4] + 0x2200].view("<u2")
        self.pages = m[t[4] + 0x2200:t[5]]
        self.vt = m[t[5]:t[5] + (4 << 18)].view("<u4")
        self.off_emb, self.off_norm = off_emb, off_norm
        self.emb = None
        self.layers = []
        p = off_layers
        d, hd = self.dim, self.head_dim
        for _ in range(self.n_layers):
            p = (p + 63) // 64 * 64
            L = {"kind": int(m[p:p + 4].view("<u4")[0])}
            p += 64
            for n in ("norm_in", "norm_post", "norm_ffn", "norm_post_ffn"):
                L[n] = m[p:p + 4 * d].view("<f4")
                p += 4 * d
            if L["kind"]:
                L["norm_q"] = m[p:p + 4 * hd].view("<f4")
                L["norm_k"] = m[p + 4 * hd:p + 8 * hd].view("<f4")
                p += 8 * hd
                shapes = [("qkvg", d + 2 * self.kv_heads * hd + self.heads, d), ("o", d, d)]
            else:
                shapes = [("in", 3 * d, d), ("taps", 0, 0), ("out", d, d)]
            shapes += [("gu", 2 * self.hidden, d), ("down", d, self.hidden)]
            for n, rows, k in shapes:
                p = (p + 63) // 64 * 64
                if n == "taps":
                    L[n] = m[p:p + 4 * TAPS * d].view("<f4").reshape(TAPS, d)
                    p += 4 * TAPS * d
                else:
                    L[n] = (p, rows, k)
                    p += rows * (k // 2 + k // 16)
            self.layers.append(L)
        self.norm_out = m[off_norm:off_norm + 4 * d].view("<f4")
        self.w = {}
        self.reset()

    # --- weights as float32, made when first used ---
    def q4(self, at):
        if at not in self.w:
            p, rows, k = at
            b = self.m[p:p + rows * (k // 2 + k // 16)].reshape(rows, k // 2 + k // 16)
            c = b[:, :k // 2].reshape(rows, k // 128, 4, 4, 4)                      # [four][i][l][t]
            codes = np.stack([c & 15, c >> 4 ^ 8], axis=4).transpose(0, 1, 3, 2, 4, 5)  # [four][l][i][half][t]
            codes = codes.reshape(rows, k // 32, 32).astype(np.int8) - np.int8(8)
            d = np.ascontiguousarray(b[:, k // 2:]).view("<f2").astype(f32)
            self.w[at] = (codes.astype(f32) * d[:, :, None]).reshape(rows, k)
        return self.w[at]

    def embedding(self):
        if self.emb is None:
            k = self.dim
            b = self.m[self.off_emb:self.off_emb + self.vocab * (k + k // 16)].reshape(self.vocab, k + k // 16)
            d = np.ascontiguousarray(b[:, k:]).view("<f2").astype(f32)
            self.emb = (b[:, :k].view(np.int8).reshape(self.vocab, k // 32, 32).astype(f32) * d[:, :, None]).reshape(self.vocab, k)
        return self.emb

    # --- the tokenizer ---
    def cls(self, cp):
        return int(self.pages[int(self.page[cp >> 8]) * 256 + (cp & 255)]) if cp < 0x110000 else 0

    def chars(self, text):
        """(start, code point, class) of each character; a byte that is no UTF-8 is one of class 0."""
        out, i, n = [], 0, len(text)
        while i < n:
            b = text[i]
            size = 1 if b < 0xC0 else 2 if b < 0xE0 else 3 if b < 0xF0 else 4 if b < 0xF8 else 1
            cp = b if size == 1 else b & (0x7F >> size)
            ok = size == 1 and b < 0x80 or size > 1 and i + size <= n
            for j in range(1, size if ok else 1):
                if text[i + j] & 0xC0 != 0x80:
                    ok = False
                    break
                cp = cp << 6 | text[i + j] & 0x3F
            if not ok:
                size, cp = 1, 0x110000
            out.append((i, cp, self.cls(cp)))
            i += size
        return out

    def pieces(self, text):
        ch = self.chars(text)
        n = len(ch)
        start = [c[0] for c in ch] + [len(text)]
        cp = [c[1] for c in ch]
        k = [c[2] for c in ch]

        def run(i, kinds):
            while i < n and k[i] in kinds:
                i += 1
            return i

        def low(c):
            return ord("s") if c == 0x17F else c | 0x20 if 0x41 <= c <= 0x5A else c

        i = 0
        while i < n:
            e = None
            if cp[i] == 0x27 and i + 1 < n:
                a = low(cp[i + 1])
                if a in (0x73, 0x74, 0x6D, 0x64):
                    e = i + 2
                elif i + 2 < n and (a, low(cp[i + 2])) in ((0x72, 0x65), (0x76, 0x65), (0x6C, 0x6C)):
                    e = i + 3
            if e is None:
                if k[i] in (0, 3) and i + 1 < n and k[i + 1] == 1:
                    e = run(i + 1, (1,))
                elif k[i] == 1:
                    e = run(i, (1,))
                elif k[i] == 2:
                    e = min(run(i, (2,)), i + 3)
                else:
                    j = i + 1 if cp[i] == 0x20 and i + 1 < n and k[i + 1] == 0 else i
                    if k[j] == 0:
                        e = run(run(j, (0,)), (4,))
                    else:
                        e = run(i, (3, 4))
                        last = max((j for j in range(i, e) if k[j] == 4), default=None)
                        if last is not None:
                            e = last + 1
                        elif e < n and e - i > 1:
                            e -= 1
            yield text[start[i]:start[e]]
            i = e

    def whole(self, piece):
        h = 0x811C9DC5
        for x in piece:
            h = ((h ^ x) * 0x01000193) & 0xFFFFFFFF
        slot = (h ^ h >> 16) & 0x3FFFF
        while True:
            t = int(self.vt[slot])
            if t == 0xFFFFFFFF:
                return None
            if self.bytes[self.offs[t]:self.offs[t + 1]].tobytes() == piece:
                return t
            slot = (slot + 1) & 0x3FFFF

    def encode(self, text):
        out = []
        for piece in self.pieces(text):
            t = self.whole(piece)
            if t is not None:
                out.append(t)
                continue
            ids = [int(self.b2t[b]) for b in piece]
            while len(ids) > 1:
                best = min(((self.merges.get(ids[j] << 32 | ids[j + 1], (1 << 40, 0))[0], j) for j in range(len(ids) - 1)))
                if best[0] == 1 << 40:
                    break
                j = best[1]
                ids[j:j + 2] = [self.merges[ids[j] << 32 | ids[j + 1]][1]]
            out += ids
        return out

    def chat(self, text, think):
        return ([BOS, IM_START, USER, NL] + self.encode(text) + [IM_END, NL, IM_START, ASSISTANT, NL, THINK]
                + ([] if think else [THINK_END]))

    def text(self, ids):
        return b"".join(self.bytes[self.offs[t]:self.offs[t + 1]].tobytes() for t in ids)

    # --- the forward pass, a token at a time ---
    def reset(self):
        self.k, self.v, self.u = {}, {}, {}

    def rms(self, x, w):
        x = x.astype(f32)
        return (x * (f32(1) / np.sqrt((x * x).mean(-1, keepdims=True, dtype=f32) + self.eps))) * w

    @staticmethod
    def quant(x):
        """engine/matmul.s's quant_x, then the values times their blocks' scales."""
        b = x.astype(f32).reshape(-1, 32)
        amax = np.abs(b).max(axis=1)
        scale = amax * f32(1 / 127)
        mult = np.where(amax > 0, f32(127) / np.where(amax > 0, amax, 1), 0).astype(f32)
        q = np.maximum(np.rint(b * mult[:, None]), -127)
        return (q * scale[:, None]).astype(f32).reshape(-1)

    def rope(self, x, pos, kind):
        i = np.arange(64, dtype=np.float64)
        inv = (self.theta if kind == 1 else SWA_THETA) ** (-(2 * i) / 128)
        if kind == 1:
            inv[ROTATED:] = 0
        c, s = np.cos(pos * inv).astype(f32), np.sin(pos * inv).astype(f32)
        a, b = x[..., :64], x[..., 64:]
        return np.concatenate([a * c - b * s, b * c + a * s], -1)

    def forward(self, token, pos, logits=True):
        d, hd, H, G = self.dim, self.head_dim, self.heads, self.kv_heads
        h = self.embedding()[token].copy()
        for l, L in enumerate(self.layers):
            x = self.rms(h, L["norm_in"])
            if L["kind"] == 0:
                bcx = self.q4(L["in"]) @ self.quant(x)
                u = self.u.setdefault(l, {})
                u[pos] = bcx[:d] * bcx[2 * d:]
                z = np.zeros(d, f32)
                for t in range(TAPS):
                    if pos - 6 + t >= 0:
                        z += L["taps"][t] * u[pos - 6 + t]
                y = self.q4(L["out"]) @ self.quant(bcx[d:2 * d] * z)
            else:
                r = self.q4(L["qkvg"]) @ self.quant(x)
                q = self.rope(self.rms(r[:d].reshape(H, hd), L["norm_q"]), pos, L["kind"])
                k = self.rope(self.rms(r[d:d + G * hd].reshape(G, hd), L["norm_k"]), pos, L["kind"])
                self.k.setdefault(l, {})[pos] = k
                self.v.setdefault(l, {})[pos] = r[d + G * hd:d + 2 * G * hd].reshape(G, hd)
                lo = max(0, pos - WINDOW + 1) if L["kind"] == 2 else 0
                K = np.stack([self.k[l][s] for s in range(lo, pos + 1)])          # [S, G, hd]
                V = np.stack([self.v[l][s] for s in range(lo, pos + 1)])
                a = np.empty((H, hd), f32)
                for hh in range(H):
                    sc = (K[:, hh // (H // G)] @ q[hh]) * f32(1 / np.sqrt(hd))
                    sc = np.exp(sc - sc.max())
                    a[hh] = (sc / sc.sum()) @ V[:, hh // (H // G)]
                gate = f32(1) / (f32(1) + np.exp(-r[d + 2 * G * hd:]))
                y = self.q4(L["o"]) @ self.quant((a * gate[:, None]).reshape(d))
            h = h + self.rms(y, L["norm_post"])
            n = self.quant(self.rms(h, L["norm_ffn"]))
            gu = self.q4(L["gu"]) @ n
            g1, up = gu[:self.hidden], gu[self.hidden:]
            f = self.q4(L["down"]) @ self.quant((g1 / (f32(1) + np.exp(-g1))) * up)
            h = h + self.rms(f, L["norm_post_ffn"])
        if not logits:
            return None
        self.x = self.rms(h, self.norm_out)
        return self.embedding() @ self.quant(self.x)

    def generate(self, ids, n, show=False):
        self.reset()
        for p, t in enumerate(ids):
            lg = self.forward(t, p, p == len(ids) - 1)
        gen, pos = [], len(ids)
        while len(gen) < n:
            t = int(np.argmax(lg))
            if show:
                top = np.argsort(-lg)[:5]
                print("%6d %-16r %s" % (t, self.text([t]), " ".join("%d:%.4f" % (j, lg[j]) for j in top)), flush=True)
            if t in self.eos:
                break
            gen.append(t)
            if len(gen) == n:
                break
            lg = self.forward(t, pos)
            pos += 1
        return gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("text", nargs="?")
    ap.add_argument("--tokenize", action="store_true")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--ids")
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_intermixed_args()
    m = Model(a.model)
    if a.tokenize:
        print(",".join(map(str, m.encode(a.text.encode()))))
        return
    ids = [int(x) for x in a.ids.split(",")] if a.ids else m.chat(a.text.encode(), a.think)
    print("PROMPT_TOKENS:" + ",".join(map(str, ids)), flush=True)
    gen = m.generate(ids, a.n, show=bool(a.ids))
    print("GEN_TOKENS:" + ",".join(map(str, gen)))
    sys.stdout.flush()
    sys.stdout.buffer.write(m.text(gen) + b"\n")


if __name__ == "__main__":
    main()
