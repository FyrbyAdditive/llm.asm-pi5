#!/usr/bin/env python3
"""Qwen3-4B from the Qwen team's GGUF (Qwen3-4B-Q4_K_M.gguf) to .asmbin v11,
the file the MODEL=4b image reads (docs/DESIGN.md, D30).

    qwen3_export.py IN.gguf OUT.asmbin

No weight is computed again: every matrix keeps the file's codes and scales,
4-bit (Q4_K) or 6-bit (Q6_K) as the file has it, laid out for engine/cpm5mm.s
by tools/cpm5_export.py's routines. The embedding is the output layer, 6-bit
rows, once. What is computed is the table of rotations, as
tools/lfm3_export.py computes LFM3's and with its routines.

The file (all little-endian; engine/constants.inc has the offsets):

  header, 128 bytes         as .asmbin v8's, version 11, flags 1231; at 112 a
                            zero: the embedding is the output layer
  tokenizer                 six u64 offsets, the last 0; then the other
                            Qwen3 images' tables, byte for byte (the token
                            of each byte value, each token's bytes, the
                            merge table), and each code point's class as
                            .asmbin v7's: llama.cpp cuts a text into pieces
                            before it merges, and engine/tokenizer.s with it
  output layer              vocab 6-bit rows of dim
  layers, each              u32 flags (1: v's rows are 6-bit, 2: down's are),
                            60 zero bytes; attn_norm [dim], ffn_norm [dim],
                            attn_q_norm [head_dim], attn_k_norm [head_dim];
                            then on 64-byte boundaries q|k [q + kv x dim],
                            v [kv x dim], o [dim x q], gate|up [2 hidden x
                            dim], down [dim x hidden]
  output norm [dim]
  rotations                 for each position head_dim/2 cosines and then as
                            many sines, float32

tools/cpm5_export.py has a 4-bit row and a 6-bit row.

Host tool: Python 3 and numpy, nothing else.
"""
import hashlib
import struct
import sys
import unicodedata

import numpy as np

import lfm3_export as base
from cpm5_export import GGUF_Q6_K, POSITIONS, q4_k, rows_q4k, rows_q6k
from lfm3_export import Gguf

VERSION = 11
FLAGS = 1231
ROTATIONS_SHA = "9fe244e0cfc2363af69080e3b6a7c07196805862cd6d3dab7b28d7adfcb07523"


def classes():
    """The class of every code point, as llama.cpp's table has it (Unicode 15.1): the ideographs that
    added (U+2EBF0 to U+2EE5D) are letters, whatever this Python's Unicode is. A u16 page number for
    each 256, then the pages."""
    c = np.zeros(0x110000, np.uint8)
    for cp in range(0x110000):
        cat = unicodedata.category(chr(cp))
        if cat[0] == "L":
            c[cp] = 1
        elif cat[0] == "N":
            c[cp] = 2
    c[0x2EBF0:0x2EE5E] = 1
    c[base.WHITE] = 3
    c[[10, 13]] = 4
    pages, index, seen = [], np.zeros(0x1100, np.uint16), {}
    for i in range(0x1100):
        page = c[i * 256:(i + 1) * 256].tobytes()
        if page not in seen:
            seen[page] = len(pages)
            pages.append(page)
        index[i] = seen[page]
    return index.tobytes() + b"".join(pages)


def tokenizer(g, vocab):
    """A token for each byte, the tokens' bytes, the merges, the classes; no table of whole pieces."""
    chars = base.byte_chars()
    kinds = g.kv["tokenizer.ggml.token_type"]
    tokens = g.kv["tokenizer.ggml.tokens"]
    by_text, raw = {}, []
    for i, t in enumerate(tokens):
        s = t.decode()
        by_text[s] = i
        if kinds[i] == 1 and all(ch in chars for ch in s):          # a normal token: its bytes
            raw.append(bytes(chars[ch] for ch in s))
        else:                                                       # a tag: its name; one never used: nothing
            raw.append(b"" if kinds[i] == 5 else t)
    inverse = {v: k for k, v in chars.items()}
    b2t = np.array([by_text[inverse[b]] for b in range(256)], np.uint32)
    offsets = np.zeros(vocab + 1, np.uint32)
    offsets[1:] = np.cumsum([len(r) for r in raw])

    ht = np.zeros(1 << base.HT_BITS, np.dtype([("key", "<u8"), ("merged", "<u4"), ("rank", "<u4")]))
    ht["rank"] = 0xFFFFFFFF
    mask = (1 << base.HT_BITS) - 1
    assert len(g.kv["tokenizer.ggml.merges"]) < 1 << 18             # a rank is 18 bits of a pair's key
    for rank, m in enumerate(g.kv["tokenizer.ggml.merges"]):
        left, right = m.decode().split(" ")
        key = by_text[left] << 32 | by_text[right]
        slot = ((key * base.HT_MULT) & (2 ** 64 - 1)) >> (64 - base.HT_BITS)
        while ht["rank"][slot] != 0xFFFFFFFF:
            if ht["key"][slot] == key:
                break                                               # the first rank stands
            slot = (slot + 1) & mask
        else:
            ht[slot] = (key, by_text[left + right], rank)

    parts = [b2t.tobytes(), offsets.tobytes(), b"".join(raw), ht.tobytes(), classes()]
    head, at = [], 6 * 8
    for p in parts:
        at = (at + 63) // 64 * 64
        head.append(at)
        at += len(p)
    out = bytearray(struct.pack("<6Q", *head, 0))
    for o, p in zip(head, parts):
        out += b"\0" * (o - len(out)) + p
    return bytes(out)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    g = Gguf(sys.argv[1])
    kv = g.kv
    if kv["general.architecture"] != b"qwen3":
        sys.exit("not Qwen3")
    dim = int(kv["qwen3.embedding_length"])
    hidden = int(kv["qwen3.feed_forward_length"])
    layers = int(kv["qwen3.block_count"])
    heads = int(kv["qwen3.attention.head_count"])
    n_kv = int(kv["qwen3.attention.head_count_kv"])
    head_dim = int(kv["qwen3.attention.key_length"])
    vocab = len(kv["tokenizer.ggml.tokens"])
    fixed = (dim, layers, head_dim, int(kv["qwen3.attention.value_length"]), int(kv.get("qwen3.rope.dimension_count", 128)),
             float(kv["qwen3.rope.freq_base"]), heads // n_kv)
    if fixed != (2560, 36, 128, 128, 128, 1e6, 4) or hidden % 256:
        sys.exit("not Qwen3-4B's sizes, a head's, the rotation's base or the heads to a kv head: %r" % (fixed,))
    if kv["tokenizer.ggml.pre"] != b"qwen2":
        sys.exit("the tokenizer's type is %r, not Qwen3's" % kv["tokenizer.ggml.pre"])
    q_dim, kv_dim = heads * head_dim, n_kv * head_dim

    out = open(sys.argv[2], "wb")

    def pad():
        out.write(b"\0" * (-out.tell() % 64))

    def matrix(name, rows, k):
        """The matrix's rows into the file; 1 if they are 6-bit."""
        pad()
        if g.tensors[name][1] == GGUF_Q6_K:
            for r0 in range(0, rows, 8000):
                out.write(rows_q6k(*g.q6_k(name, rows, k, r0, r0 + 8000)).tobytes())
            return 1
        out.write(rows_q4k(q4_k(g, name, rows, k)).tobytes())
        return 0

    out.write(b"\0" * 128)
    off_tok = out.tell()
    out.write(tokenizer(g, vocab))
    pad()
    off_out = out.tell()
    if not matrix("token_embd.weight", vocab, dim):
        sys.exit("the embedding's rows are not 6-bit")
    pad()
    off_layers = out.tell()
    for l in range(layers):
        p = "blk.%d." % l
        pad()
        head = out.tell()
        out.write(b"\0" * 64)
        for n in ("attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm"):
            out.write(g.f32(p + n + ".weight").tobytes())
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
    rot = base.rotations(POSITIONS, base.SCALE_FULL, np.ones(64, np.float32))
    if hashlib.sha256(rot.tobytes()).hexdigest() != ROTATIONS_SHA:
        sys.exit("the rotations are not the ones llama.cpp's were checked against: " + hashlib.sha256(rot.tobytes()).hexdigest())
    out.write(rot.tobytes())
    pad()
    size = out.tell()

    names = [t.decode() for t in kv["tokenizer.ggml.tokens"]]
    eos = (names.index("<|im_end|>"), names.index("<|endoftext|>"))
    out.seek(0)
    out.write(struct.pack("<II8I2f4I7QI", base.MAGIC, VERSION, dim, hidden, layers, heads, n_kv, head_dim, vocab,
                          POSITIONS, float(kv["qwen3.attention.layer_norm_rms_epsilon"]),
                          float(kv["qwen3.rope.freq_base"]), eos[0], eos[1], (1 << base.HT_BITS) - 1, FLAGS,
                          off_tok, off_out, off_layers, off_rot, off_norm, size, 0, 0))
    out.close()
    print("%s: %d bytes" % (sys.argv[2], size))


if __name__ == "__main__":
    main()
