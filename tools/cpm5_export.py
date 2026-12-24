#!/usr/bin/env python3
"""MiniCPM5-1B or MiniCPM5-2B from the vendor's GGUF (MiniCPM5-1B-Q4_K_M.gguf,
MiniCPM5-2B-Q4_K_M.gguf) to .asmbin v8, the file the MODEL=cpm5-1b and
MODEL=cpm5-2b images read (docs/DESIGN.md, D27).

    cpm5_export.py IN.gguf OUT.asmbin [TABLE.tsv]

With TABLE.tsv, MiniCPM5-1B's table of likely next tokens
(tools/ngram/cpm5-1b.tsv, made by tools/ngram_table.py; docs/DESIGN.md, D33),
the file is .asmbin v13: v8 with that table behind the embedding, for the
MODEL=cpm5-1b image, which looks for it there (engine/ngram.s).

No weight is computed again: every matrix keeps the vendor's codes and
scales, 4-bit (Q4_K) or 6-bit (Q6_K) as the vendor chose for it, laid out for
engine/cpm5mm.s, the output layer as any other of 6-bit rows; and the
embedding is the vendor's bytes as they are. What is computed is the table of
rotations, as tools/lfm3_export.py computes LFM3's and with its routines.

The file (all little-endian; engine/constants.inc has the offsets):

  header, 128 bytes         as .asmbin v7's, version 8, flags 207; where v7
                            has a zero, at 112, the embedding's offset
  tokenizer                 as v7's
  output layer              vocab 6-bit rows of dim
  layers, each              u32 flags (1: v's rows are 6-bit, 2: down's are),
                            60 zero bytes; attn_norm [dim], ffn_norm [dim];
                            then on 64-byte boundaries q|k [q + kv x dim],
                            v [kv x dim], o [dim x q], gate|up [2 hidden x
                            dim], down [dim x hidden]
  output norm [dim]
  rotations                 for each position head_dim/2 cosines and then as
                            many sines, float32
  embedding                 vocab rows of dim/256 Q4_K blocks, the vendor's
  v13: the table            on the 64-byte boundary the embedding ends on: a
                            u32, its entries, and twelve zero bytes; then the
                            entries in rising order of their keys, each a u64
                            key (a context's length, 1 to 3, in the top four
                            bits, and its tokens 17 bits each, the newest
                            lowest) and two u32, the tokens to try after it:
                            the second 0 where there is one, both 0 where
                            there is none.
                            The header has its place in 64s at 120 and its
                            entries at 124, both u32 (v8: zeros)

A 4-bit row is K/2 bytes of codes and then 16 bytes for each 256 weights: the
vendor's twelve bytes of 6-bit scales and minima, and its two fp16 scales d
and dmin. A weight is d x sc x code - dmin x m, sc and m its sub-block of
32's. The codes lie in the order engine/cpm5mm.s takes them, which is
engine/lfm3mm.s's, 64 bytes for each four sub-blocks: byte 16i + 4l + t, each
of i, l and t 0 to 3, holds weight 8i + t of sub-block l in its low half and
weight 8i + 4 + t of that sub-block in its high half.

A 6-bit row is 3K/4 bytes of values, then 16 bytes of scales sc for each 256
weights, one a sixteen, then K/256 fp16 scales d: a weight is
d x sc x (q - 32). A value is q - 32 in six bits, and four sixteens of them
lie in three sixteens of bytes: a byte of the first is a value of the first
over the low two bits of one of the fourth, of the second the fourth's
middle two bits over a value of the second, of the third the fourth's top
two over a value of the third. Sixteen m of a 128 weights, m 0 to 7, has at
4l + t, l and t 0 to 3, weight 32l + 4m + t; the first four sixteens are
packed together and then the last four. A 256's scales lie for each of its
halves the four even sixteens' and then the four odd ones'.

Host tool: Python 3 and numpy, nothing else.
"""
import hashlib
import struct
import sys

import numpy as np

import lfm3_export as base
from lfm3_export import Gguf

VERSION = 8
VERSION_TABLE = 13
FLAGS = 207
POSITIONS = 8192                # the rotations' table
GGUF_Q4_K, GGUF_Q6_K = 12, 14
SCALE = float.fromhex("0x1.92584ep-1")          # powf(5e6, -2 / 128)
ROTATIONS_SHA = "3912640a5e3979c8ec1a7c0c02b7fb689ba745a1b072001f06c8e684068599e7"
NAMES = (b"MiniCPM5 1B", b"MiniCPM5 2.6B")


def q4_k(g, name, rows, k):
    """The matrix's blocks [rows, k/256, 144]: d, dmin, twelve bytes of scales, 128 of codes."""
    dims, b = g.raw(name, GGUF_Q4_K, rows * k // 256 * 144)
    assert tuple(dims) == (k, rows), (name, dims)
    return b.reshape(rows, k // 256, 144)


def codes_q4(blk):
    """The blocks' codes [rows, k] 0..15 in the weights' order."""
    rows, nb = blk.shape[:2]
    qs = blk[:, :, 16:].reshape(rows, nb, 4, 32)
    return np.stack([qs & 15, qs >> 4], axis=3).reshape(rows, nb * 256)


def rows_q4k(blk):
    """Q4_K blocks to the rows of the file."""
    rows, nb = blk.shape[:2]
    k = nb * 256
    c = codes_q4(blk).reshape(rows, k // 128, 4, 4, 2, 4).transpose(0, 1, 3, 2, 4, 5)   # [four][i][l][half][t]
    packed = (c[:, :, :, :, 0, :] | c[:, :, :, :, 1, :] << 4).reshape(rows, k // 2)
    tail = np.concatenate([blk[:, :, 4:16], blk[:, :, 0:4]], axis=2).reshape(rows, nb * 16)
    return np.concatenate([packed, tail], axis=1)


def rows_q6k(q, sc, d):
    """Q6_K's parts ([rows, k] 0..63, [rows, k/16] int8, [rows, k/256] fp16) to a layer's rows of the file."""
    rows, k = q.shape
    v = (q - 32 & 63).reshape(rows, k // 128, 4, 8, 4).transpose(0, 1, 3, 2, 4)                # [128][m][l][t]
    a, b, c, e = (v.reshape(rows, k // 64, 4, 16)[:, :, i] for i in range(4))
    v = np.stack([a << 2 | e & 3, (e >> 2 & 3) << 6 | b, e >> 4 << 6 | c], axis=2)
    s = sc.reshape(rows, k // 256, 2, 4, 2).transpose(0, 1, 2, 4, 3)                            # [256][half][odd][l]
    return np.concatenate([v.reshape(rows, k // 4 * 3), np.ascontiguousarray(s).reshape(rows, k // 16).view(np.uint8),
                           d.view(np.uint8).reshape(rows, k // 128)], axis=1)


def rotations(n_pos):
    return base.rotations(n_pos, SCALE, np.ones(64, np.float32))


def table(path, vocab):
    """The table's bytes from its text: a line a context (ids, oldest first), a tab, a guess, a tab, a second;
    "-" where there is none, which is 0 in the file."""
    entries = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        f = line.split("\t")
        c = [int(x) for x in f[0].split()]
        g = tuple(0 if x == "-" else int(x) for x in f[1:3])
        if not 1 <= len(c) <= 3 or max(c + list(g)) >= min(vocab, 1 << 17) or min(c + list(g)) < 0 \
                or "0" in f[1:3] or g[1] and not g[0]:
            sys.exit("%s: not a context of one to three tokens and its guesses: %r" % (path, line))
        key = len(c) << 60
        for t in c:
            key = key & ~((1 << 51) - 1) | (key << 17 | t) & ((1 << 51) - 1)
        if key in entries:
            sys.exit("%s: a context twice: %r" % (path, line))
        entries[key] = g
    return struct.pack("<I12x", len(entries)) + b"".join(struct.pack("<QII", k, *entries[k]) for k in sorted(entries)), len(entries)


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    g = Gguf(sys.argv[1])
    kv = g.kv
    if kv["general.architecture"] != b"llama" or kv["general.name"] not in NAMES:
        sys.exit("not MiniCPM5-1B or MiniCPM5-2B")
    dim = int(kv["llama.embedding_length"])
    hidden = int(kv["llama.feed_forward_length"])
    layers = int(kv["llama.block_count"])
    heads = int(kv["llama.attention.head_count"])
    n_kv = int(kv["llama.attention.head_count_kv"])
    head_dim = int(kv["llama.attention.key_length"])
    vocab = len(kv["tokenizer.ggml.tokens"])
    fixed = (head_dim, int(kv["llama.attention.value_length"]), int(kv["llama.rope.dimension_count"]),
             float(kv["llama.rope.freq_base"]), heads // n_kv)
    if fixed != (128, 128, 128, 5e6, 8) or dim % 256 or hidden % 256:
        sys.exit("a head's size, the rotation's base or the heads to a kv head are not the engine's: %r" % (fixed,))
    # the engine's tokenizer cuts a text as llama.cpp does for the file's own type
    want = b"llama-bpe" if kv["general.name"] == NAMES[0] else b"minicpm5"
    if kv["tokenizer.ggml.pre"] != want:
        sys.exit("the tokenizer's type is %r: the image for this model takes %r" % (kv["tokenizer.ggml.pre"], want))
    q_dim, kv_dim = heads * head_dim, n_kv * head_dim

    out = open(sys.argv[2], "wb")

    def pad():
        out.write(b"\0" * (-out.tell() % 64))

    def matrix(name, rows, k):
        """The matrix's rows into the file; 1 if they are 6-bit."""
        pad()
        if g.tensors[name][1] == GGUF_Q6_K:
            out.write(rows_q6k(*g.q6_k(name, rows, k, 0, rows)).tobytes())
            return 1
        out.write(rows_q4k(q4_k(g, name, rows, k)).tobytes())
        return 0

    out.write(b"\0" * 128)
    off_tok = out.tell()
    out.write(base.tokenizer(g, vocab))
    pad()
    off_out = out.tell()
    for r0 in range(0, vocab, 8000):
        out.write(rows_q6k(*g.q6_k("output.weight", vocab, dim, r0, r0 + 8000)).tobytes())
    pad()
    off_layers = out.tell()
    for l in range(layers):
        p = "blk.%d." % l
        pad()
        head = out.tell()
        out.write(b"\0" * 64)
        out.write(g.f32(p + "attn_norm.weight").tobytes())
        out.write(g.f32(p + "ffn_norm.weight").tobytes())
        pad()
        for n, rows in (("attn_q", q_dim), ("attn_k", kv_dim)):
            out.write(rows_q4k(q4_k(g, p + n + ".weight", rows, dim)).tobytes())
        flags = matrix(p + "attn_v.weight", kv_dim, dim)
        matrix(p + "attn_output.weight", dim, q_dim)
        pad()
        for n in ("ffn_gate", "ffn_up"):
            out.write(rows_q4k(q4_k(g, p + n + ".weight", hidden, dim)).tobytes())
        flags |= 2 * matrix(p + "ffn_down.weight", dim, hidden)
        end = out.tell()
        out.seek(head)
        out.write(struct.pack("<I", flags))
        out.seek(end)
    pad()
    off_norm = out.tell()
    out.write(g.f32("output_norm.weight").tobytes())
    pad()
    off_rot = out.tell()
    rot = rotations(POSITIONS)
    if hashlib.sha256(rot.tobytes()).hexdigest() != ROTATIONS_SHA:
        sys.exit("the rotations are not the ones llama.cpp's were checked against")
    out.write(rot.tobytes())
    pad()
    off_emb = out.tell()
    out.write(q4_k(g, "token_embd.weight", vocab, dim).tobytes())
    if out.tell() % 64:
        sys.exit("the embedding does not end on a 64-byte boundary")
    version, ng = VERSION, (0, 0)
    if len(sys.argv) == 4:
        if kv["general.name"] != NAMES[0]:
            sys.exit("the table of likely next tokens is MiniCPM5-1B's")
        t, n = table(sys.argv[3], vocab)
        version, ng = VERSION_TABLE, (out.tell() // 64, n)
        out.write(t)
    pad()
    size = out.tell()

    names = [t.decode() for t in kv["tokenizer.ggml.tokens"]]
    eos = (names.index("<|im_end|>"), names.index("</s>"))
    out.seek(0)
    out.write(struct.pack("<II8I2f4I7QII", base.MAGIC, version, dim, hidden, layers, heads, n_kv, head_dim, vocab,
                          POSITIONS, float(kv["llama.attention.layer_norm_rms_epsilon"]),
                          float(kv["llama.rope.freq_base"]), eos[0], eos[1], (1 << base.HT_BITS) - 1, FLAGS,
                          off_tok, off_out, off_layers, off_rot, off_norm, size, off_emb, *ng))
    out.close()
    print("%s: %d bytes" % (sys.argv[2], size))


if __name__ == "__main__":
    main()
