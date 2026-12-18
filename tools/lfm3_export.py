#!/usr/bin/env python3
"""LFM3-1.7B from the vendor's GGUF (LFM3-1.7B-QAD-Q4_0.gguf) to .asmbin v6,
the file the MODEL=lfm3 image reads (docs/DESIGN.md, D22).

    lfm3_export.py IN.gguf OUT.asmbin

Nothing is computed again but the embedding: every layer matrix keeps the
vendor's 4-bit codes and half-precision scales, laid out for engine/lfm3mm.s;
the embedding, which is also the output layer, is the vendor's Q6_K values
rounded to 8 bits with a scale per 32, the rows engine/matmul.s and
engine/head2.s read.

The file (all little-endian; engine/constants.inc has the offsets):

  header, 128 bytes         as .asmbin v2's, version 6, flags 79, no layer
                            stride: the layers differ in size
  tokenizer                 six u64 offsets, then: the token of each byte
                            value; each token's bytes; the merge table (2^19
                            entries of key, merged, rank); the class of every
                            code point (a u16 page number for each 256, then
                            the pages, a byte a code point: 0 other, 1 letter,
                            2 number, 3 white space, 4 CR or LF); the table
                            of whole pieces (2^18 token ids by the FNV-1a of
                            their bytes)
  embedding                 vocab rows of dim int8 and dim/32 fp16 scales
  24 layers, each           u32 kind (0 convolution, 1 attention over all
                            positions, 2 over the last 256), 60 zero bytes;
                            the four norms [dim]; with attention the q and k
                            norms [head_dim]; then on 64-byte boundaries
                              convolution: in_proj [3 dim x dim], the taps
                                [7][dim] float32, out_proj [dim x dim]
                              attention: q|k|v|gate [q + 2 kv + heads x dim],
                                o [dim x dim]
                              both: gate|up [2 hidden x dim], down [dim x hidden]
  output norm [dim]

A 4-bit row is K/2 bytes of codes and then K/32 fp16 scales, one per
sub-block of 32 weights, and a weight is its scale times (code - 8). The
codes lie in the order engine/lfm3mm.s takes them, 64 bytes for each four
sub-blocks: byte 16i + 4l + t, each of i, l and t 0 to 3, holds weight 8i + t
of sub-block l in its low half, and weight 8i + 4 + t of that sub-block in
its high half with the code's top bit the other way (code - 8 as a signed
number of four bits). Version 5 had the vendor's order.

Host tool: Python 3 and numpy, nothing else. The GGUF reader below reads what
this one file has.
"""
import struct
import sys
import unicodedata

import numpy as np

MAGIC = 0x4C4D5341
VERSION = 6
FLAGS = 79
HT_BITS = 19
HT_MULT = 0x9E3779B97F4A7C15
VT_BITS = 18
GGUF_F32, GGUF_F16, GGUF_Q4_0, GGUF_Q6_K = 0, 1, 2, 14


# --- the GGUF ---------------------------------------------------------------
class Gguf:
    SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def __init__(self, path):
        self.m = np.memmap(path, dtype=np.uint8, mode="r")
        self.p = 0
        magic, version, n_tensors, n_kv = self.take("<IIQQ")
        if magic != 0x46554747 or version != 3:
            sys.exit("not a GGUF version 3 file")
        self.kv = {}
        for _ in range(n_kv):
            key = self.string().decode()
            self.kv[key] = self.value(self.take("<I")[0])
        self.tensors = {}
        for _ in range(n_tensors):
            name = self.string().decode()
            dims = self.take("<%dQ" % self.take("<I")[0])
            kind, offset = self.take("<IQ")
            self.tensors[name] = (dims, kind, offset)
        align = self.kv.get("general.alignment", 32)
        self.data = (self.p + align - 1) // align * align

    def take(self, fmt):
        n = struct.calcsize(fmt)
        v = struct.unpack(fmt, self.m[self.p:self.p + n].tobytes())
        self.p += n
        return v

    def string(self):
        n = self.take("<Q")[0]
        s = self.m[self.p:self.p + n].tobytes()
        self.p += n
        return s

    def value(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.take("<IQ")
            if et in self.SCALAR:
                fmt = self.SCALAR[et]
                size = struct.calcsize(fmt)
                a = np.frombuffer(self.m[self.p:self.p + n * size].tobytes(), dtype=np.dtype(fmt))
                self.p += n * size
                return a
            return [self.value(et) for _ in range(n)]
        return self.take(self.SCALAR[t])[0]

    def raw(self, name, kind, size):
        dims, k, offset = self.tensors[name]
        if k != kind:
            sys.exit("%s: tensor type %d, expected %d" % (name, k, kind))
        return dims, self.m[self.data + offset:self.data + offset + size]

    def f32(self, name):
        dims, k, offset = self.tensors[name]
        n = int(np.prod(dims))
        if k == GGUF_F16:
            return self.m[self.data + offset:self.data + offset + 2 * n].view(np.float16).astype(np.float32)
        return self.raw(name, GGUF_F32, 4 * n)[1].view(np.float32)

    def q4_0(self, name, rows, k):
        """The matrix as (codes [rows, k] 0..15, scales [rows, k/32] fp16)."""
        dims, b = self.raw(name, GGUF_Q4_0, rows * k // 32 * 18)
        assert tuple(dims) == (k, rows), (name, dims)
        b = b.reshape(rows, k // 32, 18)
        scales = b[:, :, :2].copy().view(np.float16).reshape(rows, k // 32)
        qs = b[:, :, 2:]
        codes = np.concatenate([qs & 15, qs >> 4], axis=2).reshape(rows, k)
        return codes, scales

    def q6_k(self, name, rows, k):
        """The matrix as float32 [rows, k]."""
        dims, b = self.raw(name, GGUF_Q6_K, rows * k // 256 * 210)
        assert tuple(dims) == (k, rows), (name, dims)
        out = np.empty((rows, k), np.float32)
        step = 4000
        for r0 in range(0, rows, step):
            blk = b[r0 * (k // 256) * 210:(r0 + step) * (k // 256) * 210].reshape(-1, 210)
            ql = blk[:, :128].reshape(-1, 2, 64)
            qh = blk[:, 128:192].reshape(-1, 2, 32)
            sc = blk[:, 192:208].view(np.int8).reshape(-1, 2, 4, 2).astype(np.float32)
            d = blk[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(-1, 1, 1, 1)
            lo = ql & 15
            hi = ql >> 4
            q = np.stack([lo[:, :, :32] | ((qh >> 0) & 3) << 4, lo[:, :, 32:] | ((qh >> 2) & 3) << 4,
                          hi[:, :, :32] | ((qh >> 4) & 3) << 4, hi[:, :, 32:] | ((qh >> 6) & 3) << 4], axis=2)
            q = q.astype(np.int8).astype(np.float32) - np.float32(32)       # [n, 2, 4, 32]
            y = (d * sc).reshape(-1, 2, 4, 2, 1) * q.reshape(-1, 2, 4, 2, 16)
            out[r0:r0 + step] = y.reshape(-1, k)
        return out


# --- rows -------------------------------------------------------------------
def rows_q8(w):
    """float32 [rows, k] to int8 values and fp16 scales, a scale per 32."""
    rows, k = w.shape
    blk = w.reshape(rows, k // 32, 32)
    d = (np.abs(blk).max(axis=2) / np.float32(127)).astype(np.float16)
    d32 = d.astype(np.float32)
    inv = np.where(d32 > 0, np.float32(1) / np.where(d32 > 0, d32, 1), 0).astype(np.float32)
    q = np.clip(np.rint(blk * inv[:, :, None]), -127, 127).astype(np.int8)
    return np.concatenate([q.reshape(rows, k).view(np.uint8), d.view(np.uint8).reshape(rows, k // 16)], axis=1)


def rows_q4(codes, scales):
    """Codes [rows, k] and fp16 scales [rows, k/32] to the rows of the file."""
    rows, k = codes.shape
    c = codes.reshape(rows, k // 128, 4, 4, 2, 4).transpose(0, 1, 3, 2, 4, 5)   # [four][i][l][half][t]
    packed = (c[:, :, :, :, 0, :] | (c[:, :, :, :, 1, :] ^ 8) << 4).reshape(rows, k // 2)
    return np.concatenate([packed, scales.view(np.uint8).reshape(rows, k // 16)], axis=1)


# --- the tokenizer ----------------------------------------------------------
def byte_chars():
    """GPT-2's printable stand-in for each byte value."""
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table, n = {}, 0
    for b in range(256):
        if b in keep:
            table[chr(b)] = b
        else:
            table[chr(256 + n)] = b
            n += 1
    return table


WHITE = [0x85, 0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000] + list(range(9, 14)) + [0x20] + list(range(0x2000, 0x200B))


def classes():
    c = np.zeros(0x110000, np.uint8)
    for cp in range(0x110000):
        cat = unicodedata.category(chr(cp))
        if cat[0] == "L":
            c[cp] = 1
        elif cat[0] == "N":
            c[cp] = 2
    c[WHITE] = 3
    c[[10, 13]] = 4
    pages, index, seen = [], np.zeros(0x1100, np.uint16), {}
    for i in range(0x1100):
        page = c[i * 256:(i + 1) * 256].tobytes()
        if page not in seen:
            seen[page] = len(pages)
            pages.append(page)
        index[i] = seen[page]
    return index.tobytes() + b"".join(pages)


def fnv(b):
    h = 0x811C9DC5
    for x in b:
        h = ((h ^ x) * 0x01000193) & 0xFFFFFFFF
    return h


def tokenizer(g, vocab):
    chars = byte_chars()
    kinds = g.kv["tokenizer.ggml.token_type"]
    tokens = g.kv["tokenizer.ggml.tokens"]
    by_text, raw = {}, []
    for i, t in enumerate(tokens):
        s = t.decode()
        by_text[s] = i
        if kinds[i] == 1 and all(ch in chars for ch in s):          # a normal token: its bytes
            raw.append(bytes(chars[ch] for ch in s))
        else:                                                       # a control token: its name
            raw.append(t)
    raw += [b""] * (vocab - len(raw))
    inverse = {v: k for k, v in chars.items()}
    b2t = np.array([by_text[inverse[b]] for b in range(256)], np.uint32)
    offsets = np.zeros(vocab + 1, np.uint32)
    offsets[1:] = np.cumsum([len(r) for r in raw])
    data = b"".join(raw)

    ht = np.zeros(1 << HT_BITS, np.dtype([("key", "<u8"), ("merged", "<u4"), ("rank", "<u4")]))
    ht["rank"] = 0xFFFFFFFF
    mask = (1 << HT_BITS) - 1
    for rank, m in enumerate(g.kv["tokenizer.ggml.merges"]):
        left, right = m.decode().split(" ")
        key = by_text[left] << 32 | by_text[right]
        slot = ((key * HT_MULT) & (2 ** 64 - 1)) >> (64 - HT_BITS)
        while ht["rank"][slot] != 0xFFFFFFFF:
            if ht["key"][slot] == key:
                break                                               # the first rank stands
            slot = (slot + 1) & mask
        else:
            ht[slot] = (key, by_text[left + right], rank)

    vt = np.full(1 << VT_BITS, 0xFFFFFFFF, np.uint32)
    vmask = (1 << VT_BITS) - 1
    seen = set()
    for i, r in enumerate(raw):
        if i >= len(tokens) or kinds[i] != 1 or not r or r in seen:
            continue
        seen.add(r)
        h = fnv(r)
        slot = (h ^ h >> 16) & vmask
        while vt[slot] != 0xFFFFFFFF:
            slot = (slot + 1) & vmask
        vt[slot] = i

    parts = [b2t.tobytes(), offsets.tobytes(), data, ht.tobytes(), classes(), vt.tobytes()]
    head, at = [], 6 * 8
    for i, p in enumerate(parts):
        at = (at + 63) // 64 * 64
        head.append(at)
        at += len(p)
    out = bytearray(struct.pack("<6Q", *head))
    for o, p in zip(head, parts):
        out += b"\0" * (o - len(out)) + p
    return bytes(out)


# --- the file ---------------------------------------------------------------
def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    g = Gguf(sys.argv[1])
    kv = g.kv
    if kv["general.architecture"] != b"lfm3":
        sys.exit("not an LFM3 model")
    dim = int(kv["lfm3.embedding_length"])
    hidden = int(kv["lfm3.feed_forward_length"])
    layers = int(kv["lfm3.block_count"])
    heads = int(kv["lfm3.attention.head_count"])
    kvh = [int(x) for x in kv["lfm3.attention.head_count_kv"]]
    swa = [bool(x) for x in kv["lfm3.attention.sliding_window_pattern"]]
    vocab = len(kv["tokenizer.ggml.tokens"])
    head_dim = dim // heads
    n_kv = max(kvh)
    fixed = (int(kv["lfm3.attention.sliding_window"]), float(kv["lfm3.rope.freq_base_swa"]),
             int(kv["lfm3.shortconv.l_cache"]))
    if fixed != (256, 10000.0, 7):                   # what engine/constants.inc holds
        sys.exit("window, its rotation's base or the taps are not the engine's: %r" % (fixed,))
    freqs = g.f32("rope_freqs.weight")
    if not (np.all(freqs[:32] == 1) and np.all(freqs[32:] > 1e29)):
        sys.exit("the rotated pairs are not the first 32")

    out = open(sys.argv[2], "wb")

    def pad():
        out.write(b"\0" * (-out.tell() % 64))

    out.write(b"\0" * 128)
    off_tok = out.tell()
    out.write(tokenizer(g, vocab))
    pad()
    off_emb = out.tell()
    emb = g.q6_k("token_embd.weight", vocab, dim)
    for r0 in range(0, vocab, 8000):
        out.write(rows_q8(emb[r0:r0 + 8000]).tobytes())
    del emb
    pad()
    off_layers = out.tell()

    def q4(name, rows, k):
        return rows_q4(*g.q4_0(name, rows, k))

    for l in range(layers):
        p = "blk.%d." % l
        pad()
        kind = 0 if kvh[l] == 0 else 2 if swa[l] else 1
        out.write(struct.pack("<I", kind) + b"\0" * 60)
        for n in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            out.write(g.f32(p + n + ".weight").tobytes())
        if kind == 0:
            pad()
            out.write(q4(p + "shortconv.in_proj.weight", 3 * dim, dim).tobytes())
            pad()
            taps = g.f32(p + "shortconv.conv.weight").reshape(dim, 7)       # [channel][tap]
            out.write(np.ascontiguousarray(taps.T).tobytes())
            pad()
            out.write(q4(p + "shortconv.out_proj.weight", dim, dim).tobytes())
        else:
            assert kvh[l] == n_kv
            out.write(g.f32(p + "attn_q_norm.weight").tobytes())
            out.write(g.f32(p + "attn_k_norm.weight").tobytes())
            pad()
            for n, rows in (("attn_q", dim), ("attn_k", n_kv * head_dim), ("attn_v", n_kv * head_dim), ("attn_gate", heads)):
                out.write(q4(p + n + ".weight", rows, dim).tobytes())
            pad()
            out.write(q4(p + "attn_output.weight", dim, dim).tobytes())
        pad()
        out.write(q4(p + "ffn_gate.weight", hidden, dim).tobytes())
        out.write(q4(p + "ffn_up.weight", hidden, dim).tobytes())
        pad()
        out.write(q4(p + "ffn_down.weight", dim, hidden).tobytes())
    pad()
    off_norm = out.tell()
    out.write(g.f32("output_norm.weight").tobytes())
    pad()
    size = out.tell()

    names = [t.decode() for t in kv["tokenizer.ggml.tokens"]]
    eos = (names.index("<|im_end|>"), names.index("<|endoftext|>"))
    out.seek(0)
    out.write(struct.pack("<II8I2f4I7QI", MAGIC, VERSION, dim, hidden, layers, heads, n_kv, head_dim, vocab,
                          int(kv["lfm3.context_length"]), float(kv["lfm3.attention.layer_norm_rms_epsilon"]),
                          float(kv["lfm3.rope.freq_base"]), eos[0], eos[1], (1 << HT_BITS) - 1, FLAGS,
                          off_tok, off_emb, off_layers, 0, off_norm, size, 0, 0))
    out.close()
    print("%s: %d bytes" % (sys.argv[2], size))


if __name__ == "__main__":
    main()
