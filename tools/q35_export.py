#!/usr/bin/env python3
"""Qwen3.5-0.8B, -2B or -4B from unsloth's GGUF (Qwen3.5-0.8B-Q4_K_M.gguf,
Qwen3.5-2B-Q4_K_M.gguf, Qwen3.5-4B-Q4_K_M.gguf) to .asmbin v9, the file the
MODEL=q35-0.8b, q35-2b and q35-4b images read (docs/DESIGN.md, D28); or from
its file of 8-bit weights (Qwen3.5-0.8B-Q8_0.gguf) to .asmbin v12, for
MODEL=q35-0.8b-q8 (D32), or v14 where that file has the head, for
MODEL=q35-0.8b-mtp-q8.

    q35_export.py IN.gguf OUT.asmbin

No weight is computed again: every matrix keeps the file's codes and scales,
4-bit (Q4_K), 5-bit (Q5_K), 6-bit (Q6_K) or 8-bit (Q8_0) as the file has it,
laid out for engine/cpm5mm.s and engine/q35x.s. The embedding is the output
layer, and is in the file once. What is computed is the table of rotations,
with tools/lfm3_export.py's routines.

The file (all little-endian; engine/constants.inc has the offsets):

  header, 128 bytes         as .asmbin v8's, version 9, flags 463; where v8
                            has the embedding's offset, at 112, two u32: the
                            recurrent layers' value heads, and their key heads
  tokenizer                 as v7's, with a mark a letter and without the
                            table of whole pieces (its offset 0)
  output layer              vocab 6-bit rows of dim: the embedding too
  layers, each              u32 flags (1: v's rows are 6-bit, 2: down's are,
                            4: a recurrent layer), 60 zero bytes;
                            attn_norm [dim], post_attention_norm [dim]; then
                              attention: q_norm, k_norm [256]; on 64-byte
                                boundaries q|gate|k [2 q + kv x dim] (every
                                head's q rows, then every head's gate rows),
                                v [kv x dim], o [dim x q]
                              recurrent: ssm_norm [128], ssm_a [H], ssm_dt
                                [H], the taps [4][C] float32; on 64-byte
                                boundaries qkv [C x dim] 5-bit, z [V x dim]
                                4-bit, beta|alpha [2 H x dim] 8-bit,
                                out [dim x V] 5-bit
                              both: gate|up [2 hidden x dim], down [dim x
                                hidden]
  output norm [dim]
  rotations                 for each position 32 cosines and then 32 sines,
                            float32

H is the value heads, C the convolution's channels (128 x (2 key heads + H))
and V = 128 H. The 4-bit and 6-bit rows are .asmbin v8's (tools/cpm5_export.py).

A 5-bit row is 176 bytes for each 256 weights: 128 bytes of the codes' low
four bits in the 4-bit row's order; 32 bytes of their top bits, each the
other way up (1 for a code below 16); and the 4-bit row's 16: twelve bytes of
6-bit scales and minima, and the fp16 scales d and dmin. A weight is
d x sc x code - dmin x m. The top bits lie 16 bytes for each four sub-blocks:
byte 4i + l, i and l 0 to 3, has at bit t, t 0 to 3, weight 8i + t of
sub-block l and at bit 4 + t weight 8i + 4 + t: the four bytes at 4i go with
the sixteen bytes of low bits at 16i.

An 8-bit row is K int8 and then K/32 fp16 scales, one for each 32.

A file with the model's head for multi-token prediction (unsloth's
Qwen3.5-2B-MTP-GGUF, Qwen3.5-4B-MTP-GGUF; D29) is written as .asmbin v10, for
the MODEL=q35-2b-mtp and q35-4b-mtp images: a recurrent layer's q, k and v
are 4-bit or 6-bit rows there (bit 3 of the layer's flags says 6-bit), its
beta and alpha rows of floats, and after the last layer comes the head: its
three norms, its first matrix as 8-bit rows of 2 dim, and a layer of
attention. The header's u32 at 120 is the head's place in 64s.

A file whose matrices are all 8-bit (unsloth's Q8_0; D32) is written as
.asmbin v12, flags 2511, for the MODEL=q35-0.8b-q8 image: v9's layout with
every matrix, the output layer too, as 8-bit rows (engine/q35q8.s), and a
layer's flags its bit 2 alone. Such a file with the head (the
Qwen3.5-0.8B-Q8_0.gguf of unsloth's Qwen3.5-0.8B-MTP-GGUF; D32) is .asmbin
v14, flags 3023, for the MODEL=q35-0.8b-mtp-q8 image: v12's layout, beta and
alpha 8-bit rows as there, with v10's u32 at 120 and the head after the last
layer, its matrices 8-bit rows as every other. (13 is a number another
branch's file has.)

Host tool: Python 3 and numpy, nothing else.
"""
import hashlib
import struct
import sys

import numpy as np

import cpm5_export as cpm
import lfm3_export as base
from lfm3_export import Gguf

VERSION = 9
FLAGS = 463
VERSION_MTP = 10                # a file with the head (D29)
FLAGS_MTP = 975
VERSION_Q8 = 12                 # a file of 8-bit rows (D32)
FLAGS_Q8 = 2511
VERSION_Q8_MTP = 14             # a file of 8-bit rows with the head (D32)
FLAGS_Q8_MTP = 3023
POSITIONS = 8192                # the rotations' table
GGUF_F32, GGUF_Q8_0, GGUF_Q4_K, GGUF_Q5_K, GGUF_Q6_K = 0, 8, 12, 13, 14
SCALE = float.fromhex("0x1.356656p-1")          # powf(1e7, -2 / 64)
ROTATIONS_SHA = "3f75812867c888f549f817a623e88ac1f8199fdca92fc0bfa9239e0bde9cc7aa"
NAMES = (b"Qwen3.5-0.8B", b"Qwen3.5-2B", b"Qwen3.5-4B")
A = "qwen35."


def q5_k(g, name, rows, k):
    """The matrix's blocks [rows, k/256, 176]: d, dmin, twelve bytes of scales, 32 of top bits, 128 of low bits."""
    dims, b = g.raw(name, GGUF_Q5_K, rows * k // 256 * 176)
    assert tuple(dims) == (k, rows), (name, dims)
    return b.reshape(rows, k // 256, 176)


def rows_q5k(b):
    """Q5_K blocks to the rows of the file."""
    rows, nb = b.shape[:2]
    out = np.empty((rows, nb, 176), np.uint8)
    for r0 in range(0, rows, 512):
        blk = b[r0:r0 + 512]
        n = blk.shape[0]
        qs = blk[:, :, 48:].reshape(n, nb, 4, 32)
        lo = np.stack([qs & 15, qs >> 4], axis=3)                               # [pair][odd][weight]
        c = lo.reshape(n, nb, 2, 4, 4, 2, 4).transpose(0, 1, 2, 4, 3, 5, 6)     # [four][i][l][half][t]
        out[r0:r0 + n, :, :128] = (c[..., 0, :] | c[..., 1, :] << 4).reshape(n, nb, 128)
        qh = blk[:, :, 16:48]                                                   # bit s of byte l: sub-block s
        top = (qh[:, :, None, :] >> np.arange(8, dtype=np.uint8)[None, None, :, None] & 1) ^ 1     # [sub-block][weight]
        t = top.reshape(n, nb, 2, 4, 4, 8).transpose(0, 1, 2, 4, 3, 5)          # [four][i][l][bit]
        out[r0:r0 + n, :, 128:160] = np.packbits(t, axis=-1, bitorder="little").reshape(n, nb, 32)
        out[r0:r0 + n, :, 160:172] = blk[:, :, 4:16]
        out[r0:r0 + n, :, 172:176] = blk[:, :, 0:4]
    return out.reshape(rows, nb * 176)


def q8_0(g, name, rows, k):
    """The matrix's blocks [rows, k/32, 34]: an fp16 scale and 32 int8."""
    dims, b = g.raw(name, GGUF_Q8_0, rows * k // 32 * 34)
    assert tuple(dims) == (k, rows), (name, dims)
    return b.reshape(rows, k // 32, 34)


def rows_q8(b):
    """Q8_0 blocks to the rows of the file."""
    rows, nb = b.shape[:2]
    return np.concatenate([b[:, :, 2:].reshape(rows, nb * 32), b[:, :, :2].reshape(rows, nb * 2)], axis=1)


def rotations(n_pos):
    """[n_pos, 2, 32] float32: the cosines and the sines of each position's angles (tools/lfm3_export.py)."""
    theta = np.arange(n_pos, dtype=np.float32)
    th = np.empty((n_pos, 32), np.float32)
    for i in range(32):
        th[:, i] = theta
        theta = (theta * np.float32(SCALE)).astype(np.float32)
    return np.stack([base.cosf(th), base.sinf(th)], axis=1)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    g = Gguf(sys.argv[1])
    kv = g.kv
    if kv["general.architecture"] != b"qwen35" or kv["general.name"] not in NAMES:
        sys.exit("not Qwen3.5-0.8B, -2B or -4B")
    dim = int(kv[A + "embedding_length"])
    hidden = int(kv[A + "feed_forward_length"])
    mtp = int(kv.get(A + "nextn_predict_layers", 0))
    if mtp > 1:
        sys.exit("more than one block in the head")
    layers = int(kv[A + "block_count"]) - mtp
    heads = int(kv[A + "attention.head_count"])
    n_kv = int(kv[A + "attention.head_count_kv"])
    head_dim = int(kv[A + "attention.key_length"])
    vh = int(kv[A + "ssm.time_step_rank"])
    kh = int(kv[A + "ssm.group_count"])
    vocab = len(kv["tokenizer.ggml.tokens"])
    fixed = (head_dim, int(kv[A + "attention.value_length"]), int(kv[A + "rope.dimension_count"]),
             float(kv[A + "rope.freq_base"]), heads // n_kv, int(kv[A + "full_attention_interval"]),
             int(kv[A + "ssm.conv_kernel"]), int(kv[A + "ssm.state_size"]), int(kv[A + "ssm.inner_size"]) // vh, vh % kh)
    if fixed != (256, 256, 64, 1e7, 4, 4, 4, 128, 128, 0) or dim % 256 or hidden % 256:
        sys.exit("a head's size, the rotation, the heads to a kv head or the recurrent layers' sizes are not the engine's: %r" % (fixed,))
    if kv["tokenizer.ggml.pre"] != b"qwen35":
        sys.exit("the tokenizer's type is %r: the image takes b'qwen35'" % (kv["tokenizer.ggml.pre"],))
    q_dim, kv_dim = heads * head_dim, n_kv * head_dim
    chan, vdim = 128 * (2 * kh + vh), 128 * vh
    eight = g.tensors["token_embd.weight"][1] == GGUF_Q8_0          # every matrix 8-bit (D32)
    version, file_flags = ((VERSION, FLAGS), (VERSION_MTP, FLAGS_MTP), (VERSION_Q8, FLAGS_Q8), (VERSION_Q8_MTP, FLAGS_Q8_MTP))[2 * eight + mtp]

    out = open(sys.argv[2], "wb")

    def pad():
        out.write(b"\0" * (-out.tell() % 64))

    def q8(name, rows, k):
        return rows_q8(q8_0(g, name, rows, k))

    def q4(name, rows, k):
        """The matrix's 4-bit rows; in a file of 8-bit rows, those."""
        if eight:
            return q8(name, rows, k)
        return cpm.rows_q4k(cpm.q4_k(g, name, rows, k))

    def q5(name, rows, k):
        """Its 5-bit rows, or likewise."""
        if eight:
            return q8(name, rows, k)
        return rows_q5k(q5_k(g, name, rows, k))

    def matrix(name, rows, k):
        """The matrix's rows into the file; 1 if they are 6-bit."""
        pad()
        if g.tensors[name][1] == GGUF_Q6_K:
            out.write(cpm.rows_q6k(*g.q6_k(name, rows, k, 0, rows)).tobytes())
            return 1
        out.write(q4(name, rows, k).tobytes())
        return 0

    out.write(b"\0" * 128)
    off_tok = out.tell()
    out.write(base.tokenizer(g, vocab, marks=True, whole=False))
    pad()
    off_out = out.tell()
    if eight:
        out.write(q8("token_embd.weight", vocab, dim).tobytes())
    else:
        for r0 in range(0, vocab, 8000):
            out.write(cpm.rows_q6k(*g.q6_k("token_embd.weight", vocab, dim, r0, r0 + 8000)).tobytes())
    pad()
    off_layers = out.tell()
    off_head = 0
    for l in range(layers + mtp):
        p = "blk.%d." % l
        pad()
        if l == layers:                         # the head: its own vectors and matrix, then a layer of attention
            off_head = out.tell()
            for n in ("enorm", "hnorm", "shared_head_norm"):
                out.write(g.f32(p + "nextn." + n + ".weight").tobytes())
            pad()
            out.write(q8(p + "nextn.eh_proj.weight", dim, 2 * dim).tobytes())
            pad()
        head = out.tell()
        out.write(b"\0" * 64)
        out.write(g.f32(p + "attn_norm.weight").tobytes())
        out.write(g.f32(p + "post_attention_norm.weight").tobytes())
        if l % 4 == 3 or l == layers:
            out.write(g.f32(p + "attn_q_norm.weight").tobytes())
            out.write(g.f32(p + "attn_k_norm.weight").tobytes())
            pad()
            q = q4(p + "attn_q.weight", 2 * q_dim, dim).reshape(heads, 2, head_dim, -1)     # a head's q rows, then its gate's
            out.write(np.ascontiguousarray(q.transpose(1, 0, 2, 3)).tobytes())
            out.write(q4(p + "attn_k.weight", kv_dim, dim).tobytes())
            flags = matrix(p + "attn_v.weight", kv_dim, dim)
            matrix(p + "attn_output.weight", dim, q_dim)
        else:
            flags = 4
            for n, size in (("ssm_norm.weight", 128), ("ssm_a", vh), ("ssm_dt.bias", vh)):
                a = g.f32(p + n)
                assert a.size == size, (n, a.size)
                out.write(a.tobytes())
            taps = g.f32(p + "ssm_conv1d.weight").reshape(chan, 4)                         # [channel][tap]
            out.write(np.ascontiguousarray(taps.T).tobytes())
            if mtp:
                flags |= 8 * matrix(p + "attn_qkv.weight", chan, dim)
            else:
                pad()
                out.write(q5(p + "attn_qkv.weight", chan, dim).tobytes())
            pad()
            out.write(q4(p + "attn_gate.weight", vdim, dim).tobytes())
            pad()
            for n in ("ssm_beta.weight", "ssm_alpha.weight"):
                if mtp and not eight:
                    a = g.f32(p + n)
                    assert a.size == vh * dim, (n, a.size)
                    out.write(a.tobytes())
                else:
                    out.write(q8(p + n, vh, dim).tobytes())
            pad()
            out.write(q5(p + "ssm_out.weight", dim, vdim).tobytes())
        pad()
        for n in ("ffn_gate", "ffn_up"):
            out.write(q4(p + n + ".weight", hidden, dim).tobytes())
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
    size = out.tell()

    names = [t.decode() for t in kv["tokenizer.ggml.tokens"]]
    eos = (names.index("<|im_end|>"), names.index("<|endoftext|>"))
    out.seek(0)
    out.write(struct.pack("<II8I2f4I6Q3I", base.MAGIC, version, dim, hidden,
                          layers, heads, n_kv,
                          head_dim, vocab, POSITIONS, float(kv[A + "attention.layer_norm_rms_epsilon"]),
                          float(kv[A + "rope.freq_base"]), eos[0], eos[1], (1 << base.HT_BITS) - 1,
                          file_flags, off_tok, off_out, off_layers, off_rot, off_norm,
                          size, vh, kh,
                          off_head >> 6))
    out.close()
    print("%s: %d bytes" % (sys.argv[2], size))


if __name__ == "__main__":
    main()
