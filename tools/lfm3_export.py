#!/usr/bin/env python3
"""LFM3-1.7B from the vendor's GGUF (LFM3-1.7B-QAD-Q4_0.gguf) to .asmbin v7,
the file the MODEL=lfm3 image reads (docs/DESIGN.md, D22 and D26); or, with
our head for multi-token prediction after it, to .asmbin v15, which the
MODEL=lfm3-mtp image reads (D31; the head's version 2.3, D36).

    lfm3_export.py IN.gguf OUT.asmbin [HEAD.safetensors TOKENS]

No weight is computed again: every layer matrix keeps the vendor's 4-bit
codes and half-precision scales, laid out for engine/lfm3mm.s, and the
embedding, which is also the output layer, keeps the vendor's 6-bit values,
their scales of 16 and of 256, laid out for engine/lfm3out.s. What is
computed is the table of rotations, the cosine and sine of every position's
angles as llama.cpp's library takes them from glibc (rotations below).

The file (all little-endian; engine/constants.inc has the offsets):

  header, 128 bytes         as .asmbin v2's, version 7, flags 79; the
                            context limit is the rotations' positions; where
                            v2 has the layer stride, the rotations' offset:
                            the layers differ in size
  tokenizer                 six u64 offsets, then: the token of each byte
                            value; each token's bytes; the merge table (2^19
                            entries of key, merged, rank); the class of every
                            code point (a u16 page number for each 256, then
                            the pages, a byte a code point: 0 other, 1 letter,
                            2 number, 3 white space, 4 CR or LF); the table
                            of whole pieces (2^18 token ids by the FNV-1a of
                            their bytes)
  embedding                 vocab rows of dim int8, dim/16 int8 scales and
                            dim/256 fp16 scales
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
  rotations                 for attention over all positions and then for
                            attention over the last 256: for each position
                            head_dim/2 cosines and then as many sines, float32

With the head (version 15, flags 2127, and at byte 120 of the header a u32,
the head's place in 64s), after the rotations, each part on a 64-byte
boundary:

  the head                  eight u32 and 32 zero bytes: how many tokens are
                            listed, the narrow table's width, the block's
                            feed-forward width, a later guess's width, the
                            two layers whose streams it takes, the classes of
                            a run's length, the guesses
  the listed tokens         their ids, a u32 each, the most picked first
  vectors [dim]             enorm, hnorm, cnorm (7), tap.18.norm,
                            tap.22.norm, shared_head_norm, other, cgate (7);
                            then cbias, 7 floats
  eh_proj [dim x 3 dim], tap.18.proj and tap.22.proj [dim x dim]
  the block                 laid out as a convolution layer above, its
                            feed-forward 2,560 wide
  pre.proj [256 x dim] and pre.rows [listed x 256]
  guesses 2 and 3, each     vectors [dim]: enorm, hnorm, cnorm (7),
                            post_norm; in [1,024 x 3 dim]; out [dim x 1,024]

The head's file is 32-bit floats (its release's card names every tensor and
says what a row computes). Its fourteen matrices are rounded here to the
4-bit rows the layers have, each 32 weights as llama.cpp's
quantize_row_q4_0_ref rounds them: the form the release's figures and test
vectors are for. TOKENS is that release's list of the tokens the model picked
in the replies the head was trained on, a line each, the most picked first:
row i of pre.rows is the i-th token's, and the file has as many ids as that
matrix has rows (engine/lfm3.s).

An embedding row is the vendor's Q6_K: a weight is d x sc x (q - 32), d the
scale of its 256, sc of its 16. The row has q - 32 a byte each, in the order
engine/lfm3out.s takes them, 64 bytes for each four sixteens: byte
16i + 4l + t, each of i, l and t 0 to 3, is weight 4i + t of sixteen l; then
every sc, a byte each, and every d.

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
import hashlib
import json
import struct
import sys
import unicodedata

import numpy as np

MAGIC = 0x4C4D5341
VERSION = 7
VERSION_HEAD, FLAG_HEAD = 15, 2048
HEAD_RANK, HEAD_FFN, HEAD_MID = 256, 2560, 1024         # the head's widths, which engine/constants.inc has too:
HEAD_TAPS, HEAD_CLASSES, HEAD_GUESSES = (18, 22), 7, 3  # the narrow table's, the block's feed-forward, a later guess's
POSITIONS = 8192                # the rotations' table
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

    def q6_k(self, name, rows, k, r0, r1):
        """Rows r0 to r1 of the matrix as (values [n, k] 0..63, scales [n, k/16] int8, scales [n, k/256] fp16)."""
        dims, b = self.raw(name, GGUF_Q6_K, rows * k // 256 * 210)
        assert tuple(dims) == (k, rows), (name, dims)
        r1 = min(r1, rows)
        blk = b[r0 * (k // 256) * 210:r1 * (k // 256) * 210].reshape(-1, 210)
        ql = blk[:, :128].reshape(-1, 2, 64)
        qh = blk[:, 128:192].reshape(-1, 2, 32)
        lo = ql & 15
        hi = ql >> 4
        q = np.stack([lo[:, :, :32] | ((qh >> 0) & 3) << 4, lo[:, :, 32:] | ((qh >> 2) & 3) << 4,
                      hi[:, :, :32] | ((qh >> 4) & 3) << 4, hi[:, :, 32:] | ((qh >> 6) & 3) << 4], axis=2)
        return (q.reshape(r1 - r0, k), blk[:, 192:208].copy().view(np.int8).reshape(r1 - r0, k // 16),
                blk[:, 208:210].copy().view(np.float16).reshape(r1 - r0, k // 256))


# --- rows -------------------------------------------------------------------
def rows_q6(q, sc, d):
    """Q6_K's parts ([rows, k] 0..63, [rows, k/16] int8, [rows, k/256] fp16) to the rows of the file."""
    rows, k = q.shape
    v = (q.astype(np.int8) - 32).reshape(rows, k // 64, 4, 4, 4).transpose(0, 1, 3, 2, 4)      # [64][i][l][t]
    return np.concatenate([v.reshape(rows, k).view(np.uint8), sc.view(np.uint8), d.view(np.uint8).reshape(rows, k // 128)], axis=1)


def rows_q4(codes, scales):
    """Codes [rows, k] and fp16 scales [rows, k/32] to the rows of the file."""
    rows, k = codes.shape
    c = codes.reshape(rows, k // 128, 4, 4, 2, 4).transpose(0, 1, 3, 2, 4, 5)   # [four][i][l][half][t]
    packed = (c[:, :, :, :, 0, :] | (c[:, :, :, :, 1, :] ^ 8) << 4).reshape(rows, k // 2)
    return np.concatenate([packed, scales.view(np.uint8).reshape(rows, k // 16)], axis=1)


def quant_q4(w):
    """Float rows [rows, k] to Q4_0's parts, as llama.cpp's quantize_row_q4_0_ref: of each 32 the
    value largest in size (the first of them) over -8 is the scale, a weight's code is its value over
    the scale plus 8.5 cut to a whole number, 15 at most, and the scale is kept as a 16-bit float."""
    rows, k = w.shape
    b = np.ascontiguousarray(w, np.float32).reshape(rows, k // 32, 32)
    i = np.abs(b).argmax(axis=2)[:, :, None]
    d = np.take_along_axis(b, i, axis=2) / np.float32(-8)
    with np.errstate(divide="ignore"):
        inv = np.where(d != 0, np.float32(1) / d, np.float32(0)).astype(np.float32)
    codes = np.minimum((b * inv + np.float32(8.5)).astype(np.int8), 15).astype(np.uint8)
    return codes.reshape(rows, k), d.astype(np.float16).reshape(rows, k // 32)


class Head:
    """The head's file: safetensors, a u64 length, that many bytes of JSON, then the tensors."""

    def __init__(self, path):
        self.m = np.memmap(path, dtype=np.uint8, mode="r")
        n = int(self.m[:8].view("<u8")[0])
        self.at = 8 + n
        self.t = json.loads(self.m[8:8 + n].tobytes())

    def f32(self, name, *shape):
        e = self.t[name]
        if e["dtype"] != "F32" or tuple(e["shape"]) != shape:
            sys.exit("%s: %s %r, expected F32 %r" % (name, e["dtype"], e["shape"], shape))
        a, b = e["data_offsets"]
        return self.m[self.at + a:self.at + b].view("<f4").reshape(shape)


def head_section(h, tokens, dim):
    """The head's part of the file."""
    out = bytearray(struct.pack("<8I", len(tokens), HEAD_RANK, HEAD_FFN, HEAD_MID, *HEAD_TAPS, HEAD_CLASSES, HEAD_GUESSES))
    out += b"\0" * 32 + np.asarray(tokens, "<u4").tobytes()

    def pad():
        out.extend(b"\0" * (-len(out) % 64))

    def f(name, *shape):
        return h.f32("nextn.%s.weight" % name, *shape).tobytes()

    def q4(name, rows, k):
        pad()
        out.extend(rows_q4(*quant_q4(h.f32("nextn.%s.weight" % name, rows, k))).tobytes())

    pad()
    out += f("enorm", dim) + f("hnorm", dim) + f("cnorm", HEAD_CLASSES, dim)
    for t in HEAD_TAPS:
        out += f("tap.%d.norm" % t, dim)
    out += f("shared_head_norm", dim) + f("other", dim) + f("cgate", HEAD_CLASSES, dim) + f("cbias", HEAD_CLASSES)
    q4("eh_proj", dim, 3 * dim)
    for t in HEAD_TAPS:
        q4("tap.%d.proj" % t, dim, dim)
    pad()
    out += struct.pack("<I", 0) + b"\0" * 60
    for n in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
        out += f(n, dim)
    q4("shortconv.in_proj", 3 * dim, dim)
    pad()
    out += np.ascontiguousarray(h.f32("nextn.shortconv.conv.weight", dim, 7).T).tobytes()      # [tap][channel]
    q4("shortconv.out_proj", dim, dim)
    q4("ffn_gate", HEAD_FFN, dim)
    out += rows_q4(*quant_q4(h.f32("nextn.ffn_up.weight", HEAD_FFN, dim))).tobytes()
    q4("ffn_down", dim, HEAD_FFN)
    q4("pre.proj", HEAD_RANK, dim)
    q4("pre.rows", len(tokens), HEAD_RANK)
    for d in range(2, HEAD_GUESSES + 1):
        pad()
        p = "depth.%d." % d
        out += f(p + "enorm", dim) + f(p + "hnorm", dim) + f(p + "cnorm", HEAD_CLASSES, dim) + f(p + "post_norm", dim)
        q4(p + "in", HEAD_MID, 3 * dim)
        q4(p + "out", dim, HEAD_MID)
    pad()
    return bytes(out)


def guess_tokens(path, vocab, rows):
    """The list's first ids, as many as the narrow table has rows, each once and a token of the model's."""
    ids = [int(line) for line in open(path) if line.strip()][:rows]
    if len(ids) != rows or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= vocab:
        sys.exit("%s: not %d different tokens" % (path, rows))
    return ids


# --- rotations --------------------------------------------------------------
# llama.cpp rotates pair i of a head at position p by the angle theta_i / f_i,
# theta_0 = p and theta_(i+1) = theta_i x powf(base, -2 / 128), each a float32,
# f the model's rope_freqs for attention over all positions and 1 for the
# other; and takes cosf and sinf of it from the C library. Its output is held
# to the build of it that ran on glibc 2.39 for aarch64, so the three are
# written out here as that library computes them: the two powers as constants,
# and sinf and cosf step for step in doubles (after ARM's Optimized Routines,
# which is where glibc has them from; MIT). The library fuses some of the
# multiply-and-add steps and this does not: for every angle of the table that
# gives the same float32, which the table's SHA-256 holds it to.
SCALE_FULL = float.fromhex("0x1.9c9758p-1")     # powf(1e6, -2 / 128)
SCALE_NEAR = float.fromhex("0x1.bb5faep-1")     # powf(1e4, -2 / 128)
ROTATIONS_SHA = "ab1d7b3fd1872cc33a0cc53a121e21f16aec70c6c08c27cdd7e69f1b984cea14"
H = float.fromhex
HPI_INV, HPI = H("0x1.45f306dc9c883p-1"), H("0x1.921fb54442d18p+0")
C = [H("0x1p+0"), H("-0x1.ffffffd0c621cp-2"), H("0x1.55553e1068f19p-5"), H("-0x1.6c087e89a359dp-10"), H("0x1.99343027bf8c3p-16")]
S = [H("-0x1.555545995a603p-3"), H("0x1.1107605230bc4p-7"), H("-0x1.994eb3774cf24p-13")]
PI63 = H("0x1.921fb54442d18p-62")
INV_PIO4 = np.array([0xa2, 0xa2f9, 0xa2f983, 0xa2f9836e, 0xf9836e4e, 0x836e4e44, 0x6e4e4415, 0x4e441529, 0x441529fc, 0x1529fc27,
                     0x29fc2757, 0xfc2757d1, 0x2757d1f5, 0x57d1f534, 0xd1f534dd, 0xf534ddc0, 0x34ddc0db, 0xddc0db62, 0xc0db6295,
                     0xdb629599, 0x6295993c, 0x95993c43, 0x993c4390, 0x3c439041], np.uint64)
SIGN = np.array([1.0, -1.0, -1.0, 1.0])

def _reduce(x):
    """x float32 >= 0, finite: (n, r, small) with x = n pi/2 + r; small where |x| < pi/4 (n 0, r x)."""
    xi = x.view(np.uint32).astype(np.uint64)
    top = (xi >> np.uint64(20)) & np.uint64(0x7ff)
    xd = x.astype(np.float64)
    z = xd * HPI_INV                                         # up to 120
    kd = np.floor(z); kd = kd + (z - kd >= 0.5)
    r1 = xd - kd * HPI
    j = ((xi >> np.uint64(26)) & np.uint64(15)).astype(np.int64)      # above 120
    m = ((xi & np.uint64(0x7fffff)) | np.uint64(0x800000)) << ((xi >> np.uint64(23)) & np.uint64(7))
    m &= np.uint64(0xffffffff)
    res0 = (m * INV_PIO4[j]) & np.uint64(0xffffffff)
    res2 = m * INV_PIO4[j + 8]
    with np.errstate(over="ignore"):
        res0 = ((res0 << np.uint64(32)) | (res2 >> np.uint64(32))) + m * INV_PIO4[j + 4]
        n2 = (res0 + (np.uint64(1) << np.uint64(61))) >> np.uint64(62)
        res0 = res0 - (n2 << np.uint64(62))
    r2 = res0.view(np.int64).astype(np.float64) * PI63
    small, big = top <= 0x3f3, top > 0x42e
    n = np.where(small, 0, np.where(big, n2.astype(np.int64), kd.astype(np.int64)))
    r = np.where(small, xd, np.where(big, r2, r1))
    return n, r, top

def _cpoly(x2, neg):
    c = [np.where(neg, -v, v) for v in C]
    x4 = x2 * x2
    return (c[0] + x2 * c[1] + x4 * c[2]) + (c[3] + x2 * c[4]) * (x2 * x4)

def _spoly(x, x2):
    x3 = x * x2
    return (x + x3 * S[0]) + (S[1] + x2 * S[2]) * (x2 * x3)

def cosf(x):
    x = np.asarray(x, np.float32)
    n, r, top = _reduce(x)
    x2 = r * r
    y = np.where(n & 1, _spoly(r * SIGN[n & 3], x2), _cpoly(x2, (n & 2) != 0))
    return np.where(top <= 0x397, np.float32(1), y.astype(np.float32))

def sinf(x):
    x = np.asarray(x, np.float32)
    n, r, top = _reduce(x)
    x2 = r * r
    y = np.where(n & 1, _cpoly(x2, (n & 2) != 0), _spoly(r * SIGN[n & 3], x2))
    return np.where(top <= 0x397, x, y.astype(np.float32))


def rotations(n_pos, scale, ff):
    """[n_pos, 2, 64] float32: the cosines and the sines of each position's angles."""
    theta = np.arange(n_pos, dtype=np.float32)
    th = np.empty((n_pos, 64), np.float32)
    for i in range(64):
        th[:, i] = theta / np.float32(ff[i])
        theta = (theta * np.float32(scale)).astype(np.float32)
    return np.stack([cosf(th), sinf(th)], axis=1)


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


def classes(marks=False):
    """The class of every code point, as llama.cpp's table has it (Unicode 15.1): the ideographs that
    added (U+2EBF0 to U+2EE5D) are letters, whatever this Python's Unicode is. With marks (Qwen3.5's),
    a mark (category M) is a letter too."""
    c = np.zeros(0x110000, np.uint8)
    for cp in range(0x110000):
        cat = unicodedata.category(chr(cp))
        if cat[0] == "L" or marks and cat[0] == "M":
            c[cp] = 1
        elif cat[0] == "N":
            c[cp] = 2
    c[0x2EBF0:0x2EE5E] = 1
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


def tokenizer(g, vocab, marks=False, whole=True, ranks=1 << 18):
    """The tokenizer's section; without whole, no table of whole pieces (its offset 0). ranks is how
    many merges engine/tokenizer.s can tell apart: a rank is 18 bits of a pair's key, and with LFM3's
    table 19, less the empty one."""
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
    assert len(g.kv["tokenizer.ggml.merges"]) <= ranks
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

    parts = [b2t.tobytes(), offsets.tobytes(), data, ht.tobytes(), classes(marks)] + ([vt.tobytes()] if whole else [])
    head, at = [], 6 * 8
    for i, p in enumerate(parts):
        at = (at + 63) // 64 * 64
        head.append(at)
        at += len(p)
    out = bytearray(struct.pack("<6Q", *(head + [0] * (6 - len(head)))))
    for o, p in zip(head, parts):
        out += b"\0" * (o - len(out)) + p
    return bytes(out)


# --- the file ---------------------------------------------------------------
def main():
    if len(sys.argv) not in (3, 5):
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
    if head_dim != 128 or float(kv["lfm3.rope.freq_base"]) != 1e6:
        sys.exit("a head's size or the rotation's base is not what the rotations here are for")
    freqs = g.f32("rope_freqs.weight")

    out = open(sys.argv[2], "wb")

    def pad():
        out.write(b"\0" * (-out.tell() % 64))

    out.write(b"\0" * 128)
    off_tok = out.tell()
    out.write(tokenizer(g, vocab, ranks=(1 << 19) - 1))
    pad()
    off_emb = out.tell()
    for r0 in range(0, vocab, 8000):
        out.write(rows_q6(*g.q6_k("token_embd.weight", vocab, dim, r0, r0 + 8000)).tobytes())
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
    off_rot = out.tell()
    rot = np.concatenate([rotations(POSITIONS, SCALE_FULL, freqs), rotations(POSITIONS, SCALE_NEAR, np.ones(64, np.float32))])
    if hashlib.sha256(rot.tobytes()).hexdigest() != ROTATIONS_SHA:
        sys.exit("the rotations are not the ones llama.cpp's were checked against")
    out.write(rot.tobytes())
    pad()
    off_head = 0
    if len(sys.argv) == 5:
        off_head = out.tell()
        h = Head(sys.argv[3])
        rows = h.t["nextn.pre.rows.weight"]["shape"][0]
        out.write(head_section(h, guess_tokens(sys.argv[4], vocab, rows), dim))
    size = out.tell()

    names = [t.decode() for t in kv["tokenizer.ggml.tokens"]]
    eos = (names.index("<|im_end|>"), names.index("<|endoftext|>"))
    out.seek(0)
    out.write(struct.pack("<II8I2f4I7QI", MAGIC, VERSION_HEAD if off_head else VERSION, dim, hidden, layers, heads,
                          n_kv, head_dim, vocab, POSITIONS, float(kv["lfm3.attention.layer_norm_rms_epsilon"]),
                          float(kv["lfm3.rope.freq_base"]), eos[0], eos[1], (1 << HT_BITS) - 1,
                          FLAGS | (FLAG_HEAD if off_head else 0),
                          off_tok, off_emb, off_layers, off_rot, off_norm, size, 0, off_head // 64))
    out.close()
    print("%s: %d bytes" % (sys.argv[2], size))


if __name__ == "__main__":
    main()
