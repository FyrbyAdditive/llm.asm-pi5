// ============================================================================
// engine/lfm3x.s -- LFM3's arithmetic outside its matmuls, operation for
// operation what llama.cpp's CPU code does (docs/DESIGN.md, D26). Only in the
// image for LFM3-1.7B, where engine/math.s has the same for Qwen3, and in
// MiniCPM5's (D27) and Qwen3-4B's (D30), whose arithmetic is llama.cpp's too.
//
// Exported (AAPCS64):
//   void  rmsnorm(float *out, const float *x, const float *w, u64 n, float eps)
//   void  silu_mul(float *gate, const float *up, u64 n)   n a multiple of 4
//   void  rope_apply(float *vec, const float *cos, const float *sin,
//                    u64 n_heads, u64 head_dim)
//   float sigm(float x)                    1 / (1 + exp(-x))
//   void  attn_range(u64 kv_base, u64 pos, u64 g0, u64 g1, u64 n)
//                  attention for kv heads g0 <= g < g1 of the layer in hand,
//                  for the n tokens of a pass. Called through par_attn, on
//                  any core. (Qwen3.5's, assembled with Q35: a head is 256,
//                  and g counts every token's kv heads, token after token.)
//
// What is repeated, and from where (llama.cpp 3ea58b1, ggml/src/ggml-cpu):
//   rmsnorm        the squares as floats, summed one by one as doubles; the
//                  mean to a float; x times 1 / sqrt(mean + eps), then times w
//   silu_mul       x / (1 + e), e = the vector exponential of 0 - x (vec.h,
//                  ggml_v_expf), then times up
//   rope_apply     a head's halves a, b: a cos - b sin with b sin rounded and
//                  the rest fused; a sin + b cos with b cos rounded
//   sigm           the C library's expf (ll_expf)
//   attention      the keys and values are half precision. A token's sum
//                  over the cache is taken in one of three ways, by how
//                  llama.cpp would have been given the token (CTX_TURN_I and
//                  CTX_TURN_N, engine/lfm3.s):
//       tiled      in a call of 64 tokens or more. The cells 64 at a time
//                  from cell 0: each score a chain of fused steps over the
//                  key; the tile's largest joins the running maximum, and if
//                  that rose the sums so far are scaled by exp of the rise;
//                  the weights are the vector exponential; their sum is
//                  taken four at a time and added as doubles; the values are
//                  added a cell at a time, fused.
//       one chunk  in a call of fewer, or alone below position 256. A cell
//                  at a time: the score is the dot product in four sums of
//                  four lanes over each 64, the two 64s added as doubles; a
//                  new maximum scales the sums so far by expf of the step,
//                  anything else is weighted by expf of its distance below.
//       split      alone from position 256: llama.cpp gives each of its
//                  threads a quarter of the cells in view (the position's
//                  count, up to a multiple of 256), each a one-chunk sum of
//                  its own, and joins the four in order. The oracle is its
//                  four-thread run, so here it is four parts whatever the
//                  cores.
// ll_expf is glibc 2.39's expf for aarch64 (which is ARM's Optimized
// Routines'), instruction for instruction, special cases and all.
//
// Origin: rewritten from llama.cpp (MIT) ggml/src/ggml-cpu ops.cpp
// (rms_norm, rope, flash_attn_ext's three paths), vec.h and vec.cpp
// (ggml_v_expf, ggml_v_silu, ggml_vec_dot_f16_f32) and simd-gemm.h; ll_expf
// from ARM Optimized Routines math/expf.c (MIT) as glibc 2.39 compiles it.
// See NOTICE.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "engine/constants.inc"

        .text
        .ifdef  Q35                             // (engine/q35x.s uses them)
        .global ll_expf, ll_vexp_k, ll_vexp
        .endif
        .ifdef  LFM3_MTP                        // (engine/lfm3.s: a guess's share)
        .global ll_expf
        .endif

// ----------------------------------------------------------------------------
// ll_expf: s0 = expf(s0). Clobbers x9-x11, v1-v5.
// ----------------------------------------------------------------------------
ll_expf:
        fmov    w9, s0
        fcvt    d1, s0
        ubfx    w10, w9, #20, #11
        cmp     w10, #0x42a
        b.hi    2f                              // 88 or more, either way
1:      adr     x11, k_exp2
        ldp     d3, d4, [x11, #256]
        ldp     d2, d5, [x11, #272]
        fmov    d0, #1.0
        fmul    d1, d1, d3                      // z = x 32 / ln 2
        frinta  d3, d1
        fcvtas  x9, d1                          // k
        fsub    d1, d1, d3                      // r
        and     x10, x9, #31
        fmadd   d2, d4, d1, d2                  // c0 r + c1
        fmadd   d0, d5, d1, d0                  // c2 r + 1
        fmul    d1, d1, d1
        ldr     x10, [x11, x10, lsl #3]
        add     x9, x10, x9, lsl #47            // 2^(k / 32)
        fmadd   d0, d2, d1, d0
        fmov    d1, x9
        fmul    d0, d0, d1
        fcvt    s0, d0
        ret
2:      cmn     w9, #0x800, lsl #12             // -inf: 0
        b.eq    4f
        cmp     w10, #0x7f7
        b.hi    5f                              // inf or NaN: x + x
        ldr     s2, k_exp_over
        fcmpe   s0, s2
        b.gt    6f
        ldr     s2, k_exp_under
        fcmpe   s0, s2
        b.mi    4f
        ldr     s2, k_exp_tiny
        fcmpe   s0, s2
        b.pl    1b
        mov     w9, #1                          // the smallest float
        fmov    s0, w9
        ret
4:      movi    d0, #0
        ret
5:      fadd    s0, s0, s0
        ret
6:      mov     w9, #0x7f800000
        fmov    s0, w9
        ret

// ----------------------------------------------------------------------------
// float sigm(float x)
// ----------------------------------------------------------------------------
        .ifndef CPM5                            // (MiniCPM5 has no gate)
fn sigm
        mov     x12, x30
        fneg    s0, s0
        bl      ll_expf
        fmov    s1, #1.0
        fadd    s0, s1, s0
        fdiv    s0, s1, s0
        ret     x12
        .endif

// ----------------------------------------------------------------------------
// ll_vexp_k: the constants ll_vexp reads, v16-v27. Clobbers x9.
// ll_vexp: v0 = exp of each of v0's four (ggml_v_expf). Clobbers x9, v1-v7.
// ----------------------------------------------------------------------------
ll_vexp_k:
        adr     x9, k_vexp
        .irp    r, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27
        ld1r    {v\r\().4s}, [x9], #4
        .endr
        ret

ll_vexp:
        mov     v1.16b, v16.16b
        fmla    v1.4s, v0.4s, v17.4s            // z = r + x log2(e)
        fsub    v2.4s, v1.4s, v16.4s            // n
        fmls    v0.4s, v2.4s, v18.4s
        fmls    v0.4s, v2.4s, v19.4s            // b = x - n ln 2, in two steps
        shl     v3.4s, v1.4s, #23               // e
        add     v4.4s, v3.4s, v26.4s            // k = 2^n
        fmul    v5.4s, v0.4s, v0.4s             // u
        mov     v6.16b, v23.16b
        fmla    v6.4s, v22.4s, v0.4s
        mov     v7.16b, v21.16b
        fmla    v7.4s, v20.4s, v0.4s
        fmla    v6.4s, v7.4s, v5.4s
        fmul    v7.4s, v24.4s, v0.4s
        fmla    v7.4s, v6.4s, v5.4s             // j
        facgt   v1.4s, v2.4s, v25.4s            // |n| > 126
        umaxv   s5, v1.4s
        fmov    w9, s5
        cbnz    w9, 1f
        mov     v0.16b, v4.16b
        fmla    v0.4s, v7.4s, v4.4s             // k + j k
        ret
1:      fcmle   v5.4s, v2.4s, #0.0
        movi    v6.4s, #0x82, lsl #24
        and     v5.16b, v5.16b, v6.16b          // d
        movi    v6.4s, #0x7f, lsl #24
        add     v6.4s, v5.4s, v6.4s             // s1
        sub     v5.4s, v3.4s, v5.4s             // s2
        mov     v0.16b, v5.16b
        fmla    v0.4s, v5.4s, v7.4s
        fmul    v0.4s, v0.4s, v6.4s             // (s2 + s2 j) s1
        mov     v3.16b, v4.16b
        fmla    v3.4s, v4.4s, v7.4s             // k + k j
        bit     v3.16b, v0.16b, v1.16b
        fmul    v6.4s, v6.4s, v6.4s             // s1 s1
        facgt   v1.4s, v2.4s, v27.4s            // |n| > 192
        bit     v3.16b, v6.16b, v1.16b
        mov     v0.16b, v3.16b
        ret

// ----------------------------------------------------------------------------
// void silu_mul(float *gate, const float *up, u64 n)
// ----------------------------------------------------------------------------
fn silu_mul
        cbz     x2, 2f
        mov     x12, x30
        bl      ll_vexp_k
        movi    v28.2d, #0
        fmov    v29.4s, #1.0
1:      ldr     q30, [x0]
        fsub    v0.4s, v28.4s, v30.4s
        bl      ll_vexp
        fadd    v0.4s, v29.4s, v0.4s
        fdiv    v0.4s, v30.4s, v0.4s
        ldr     q1, [x1], #16
        fmul    v0.4s, v0.4s, v1.4s
        str     q0, [x0], #16
        subs    x2, x2, #4
        b.hi    1b
        mov     x30, x12
2:      ret

// ----------------------------------------------------------------------------
// void rmsnorm(float *out, const float *x, const float *w, u64 n, float eps)
// out may be x.
// ----------------------------------------------------------------------------
fn rmsnorm
        movi    d16, #0
        mov     x9, x1
        add     x10, x1, x3, lsl #2
1:      ldr     q1, [x9], #16
        fmul    v1.4s, v1.4s, v1.4s
        fcvtl   v2.2d, v1.2s
        fcvtl2  v3.2d, v1.4s
        mov     d4, v2.d[1]
        mov     d5, v3.d[1]
        fadd    d16, d16, d2
        fadd    d16, d16, d4
        fadd    d16, d16, d3
        fadd    d16, d16, d5
        cmp     x9, x10
        b.lo    1b
        ucvtf   d1, x3
        fdiv    d16, d16, d1
        fcvt    s16, d16
        fadd    s16, s16, s0
        fsqrt   s16, s16
        fmov    s1, #1.0
        fdiv    s1, s1, s16
2:      ldr     q2, [x1], #16
        ldr     q3, [x2], #16
        fmul    v2.4s, v2.4s, v1.s[0]
        fmul    v2.4s, v2.4s, v3.4s
        str     q2, [x0], #16
        subs    x3, x3, #4
        b.ne    2b
        ret

        .ifndef MC5                             // (MiniCPM5's is engine/cpm5mm.s's)
// ----------------------------------------------------------------------------
// void rope_apply(float *vec, const float *cos, const float *sin,
//                 u64 n_heads, u64 head_dim)
// ----------------------------------------------------------------------------
fn rope_apply
        lsl     x9, x4, #1                      // bytes in half a head
1:      cbz     x3, 4f
        add     x10, x0, x9
        mov     x11, #0
2:      ldr     q0, [x0, x11]
        ldr     q1, [x10, x11]
        ldr     q2, [x1, x11]
        ldr     q3, [x2, x11]
        fmul    v4.4s, v1.4s, v3.4s
        fneg    v4.4s, v4.4s
        fmla    v4.4s, v0.4s, v2.4s             // a cos - (b sin)
        fmul    v5.4s, v1.4s, v2.4s
        fmla    v5.4s, v0.4s, v3.4s             // a sin + (b cos)
        str     q4, [x0, x11]
        str     q5, [x10, x11]
        add     x11, x11, #16
        cmp     x11, x9
        b.lo    2b
        add     x0, x10, x9
        sub     x3, x3, #1
        b       1b
4:      ret

        .endif

// ----------------------------------------------------------------------------
// void attn_range(u64 kv_base, u64 pos, u64 g0, u64 g1, u64 n)
// A kv head's four query heads go together: one reading of a cell's key and
// of its value serves the four.
// x19 ctx, x20 kv_base, x21 pos, x22 kv head, x23 g1, x24 n, x25 token,
// x26, x27 the head's keys and values (cell 0), x28 the token's four q,
// x29 its position, s8 1 / sqrt(head_dim); in a part x12 its maxima and sums,
// x13 its four sums of values, x14 the cell, x15 the last. The frame:
// ----------------------------------------------------------------------------
        .ifdef  Q35                             // head_dim: the exporter's check
        .equ    HDS, 8
        .else
        .equ    HDS, 7
        .endif
        .equ    HD, 1 << HDS
        .equ    A_M, 0                          // four heads' running maxima
        .equ    A_S, 16                         // and their sums of weights
        .equ    A_VS, 32                        // a cell's four scores, then weights
        .equ    A_M2, 48                        // a part's maxima and sums (split)
        .equ    A_S2, 64
        .equ    A_LR, 80                        // token's return, part's
        .equ    A_LR2, 88
        .equ    A_OUT, 96                       // the token's four outputs
        .equ    A_FIRST, 104                    // the first cell it attends to
        .equ    A_C, 112                        // split: the part; tiled: the tile's first cell
        .equ    A_CSZ, 120                      // split: cells in a part
        .equ    A_TILE, 128                     // [64 cells][4 heads]; a part's cells in hand
        .ifdef  Q35                             // (each where an add reaches it)
        .equ    A_QT, 4096
        .else
        .equ    A_QT, A_TILE + 1024             // the four q, [HD][4 heads]
        .endif
        .equ    A_TMP, A_QT + HD * 16           // a part's four sums of values
        .equ    A_SIZE, A_TMP + HD * 16
        .equ    TILE, 64
// RUN: the cells a part's sums of values take at once (madn). MiniCPM5-1B's
// longest conversation's last reply is written at 25.51 tok/s with 4, 25.35
// with 2, 25.46 with 8 and 25.04 a cell at a time; the reply to its longest
// prompt at 25.00, 24.96, 24.96 and 24.86, at 24.94 with 16 and 24.75 with 64
// (the 16 GB board). LFM3's at 19.46 with 16, 19.43 with 8, 19.31 with 4,
// 19.03 with 2 and 18.95 a cell at a time (the 8 GB board; docs/RPI5.md,
// 21 Dec 2026). Qwen3-4B's is LFM3's, whose heads to a kv head it has: a
// first guess, not timed.
        .ifdef  MC5                             // (Qwen3.5's as MiniCPM5's until timed)
        .equ    RUN, 4
        .else
        .equ    RUN, 16
        .endif

fn attn_range
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        str     d8, [sp, #96]
        sub     sp, sp, #A_SIZE & 0xfff000
        sub     sp, sp, #A_SIZE & 0xfff
        adrl    x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        mov     x23, x3
        mov     x24, x4
        mov     w9, #HD
        scvtf   s8, w9
        fsqrt   s8, s8
        fmov    s0, #1.0
        fdiv    s8, s0, s8
        .ifdef  Q35
// Qwen3.5 has two kv heads or four, fewer than the cores: g0 and g1 count a
// token's kv heads, token after token, n kv heads' worth of them, and x24 is
// the one in hand.
        mov     x24, x2
1:      cmp     x24, x23
        b.hs    9f
        ldr     x9, [x19, #CTX_N_KV_HEADS]
        udiv    x25, x24, x9
        msub    x22, x25, x9, x24
        ldr     x9, [x19, #CTX_MAX_SEQ]
        lsl     x9, x9, #HDS + 1
        madd    x9, x22, x9, x20
        ldp     x26, x27, [x19, #CTX_K_CACHE]
        add     x26, x26, x9
        add     x27, x27, x9
        bl      token
        add     x24, x24, #1
        b       1b
        .else
1:      cmp     x22, x23
        b.hs    9f
        ldr     x9, [x19, #CTX_MAX_SEQ]
        lsl     x9, x9, #HDS + 1                // a kv head's bytes: HD halves a cell
        .ifdef  MC5                             // (MiniCPM5 has eight query heads to
        lsr     x10, x22, #1                    // a kv head: x22 counts fours of them)
        madd    x9, x10, x9, x20
        .else
        madd    x9, x22, x9, x20
        .endif
        ldp     x26, x27, [x19, #CTX_K_CACHE]
        add     x26, x26, x9
        add     x27, x27, x9
        mov     x25, #0
2:      bl      token
        add     x25, x25, #1
        cmp     x25, x24
        b.lo    2b
        add     x22, x22, #1
        b       1b
        .endif
9:      add     sp, sp, #A_SIZE & 0xfff
        add     sp, sp, #A_SIZE & 0xfff000
        ldr     d8, [sp, #96]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret

// token: token x25's four outputs for kv head x22.
token:  str     x30, [sp, #A_LR]
        add     x29, x21, x25
        ldr     x9, [x19, #CTX_ROW]
        mul     x9, x9, x25
        ldr     x28, [x19, #CTX_Q]
        add     x28, x28, x9
        add     x28, x28, x22, lsl #HDS + 4     // four heads of HD floats
        ldr     x13, [x19, #CTX_ATT_OUT]
        add     x13, x13, x9
        add     x13, x13, x22, lsl #HDS + 4
        str     x13, [sp, #A_OUT]
        movi    v0.2d, #0
        mov     x9, #0
1:      str     q0, [x13, x9]
        add     x9, x9, #16
        cmp     x9, #HD * 16
        b.lo    1b
        mvni    v1.4s, #0x7f, msl #16           // 0xff800000: -inf
        stp     q1, q0, [sp, #A_M]
        ldr     x9, [x19, #CTX_WIN]             // the first cell in view
        subs    x10, x29, x9
        add     x10, x10, #1
        csel    x10, x10, xzr, ge
        str     x10, [sp, #A_FIRST]
        ldp     x9, x11, [x19, #CTX_TURN_I]     // how llama.cpp would have had it:
        mov     x16, #1                         // alone,
        cbz     x11, 2f
        add     x9, x9, x25                     // or with the others of its 512 of
        and     x9, x9, #~511                   // the turn
        sub     x11, x11, x9
        mov     x16, #512
        cmp     x11, x16
        csel    x16, x11, x16, lo
2:      cmp     x16, #TILE
        b.hs    tiled
        lsr     x9, x29, #8                     // alone, from position 256
        cmp     x16, #1
        ccmp    x9, #1, #0, eq
        b.hs    split
        mov     x11, x29                        // one chunk
        add     x12, sp, #A_M
        bl      part
t_end:  add     x12, sp, #A_M                   // each output over its sum of weights
        ldr     x13, [sp, #A_OUT]
        mov     x16, #0
4:      add     x9, x12, #A_S
        ldr     s1, [x9, x16, lsl #2]
        fmov    s0, #1.0
        fdiv    s0, s0, s1
        add     x0, x13, x16, lsl #HDS + 2
        bl      scale1
        add     x16, x16, #1
        cmp     x16, #4
        b.lo    4b
        ldr     x30, [sp, #A_LR]
        ret

// split: the cells in view in four parts, joined in order.
split:  add     x9, x29, #256
        and     x9, x9, #~255
        lsr     x9, x9, #2
        stp     xzr, x9, [sp, #A_C]
1:      ldp     x9, x11, [sp, #A_C]
        mul     x10, x9, x11                    // the part's cells, of which those
        add     x11, x10, x11                   // in view
        sub     x11, x11, #1
        ldr     x9, [sp, #A_FIRST]
        cmp     x10, x9
        csel    x10, x10, x9, hi
        cmp     x11, x29
        csel    x11, x11, x29, lo
        cmp     x10, x11
        b.hi    6f
        movi    v0.2d, #0
        mvni    v1.4s, #0x7f, msl #16
        stp     q1, q0, [sp, #A_M2]
        add     x13, sp, #A_TMP
        mov     x9, #0
2:      str     q0, [x13, x9]
        add     x9, x9, #16
        cmp     x9, #HD * 16
        b.lo    2b
        add     x12, sp, #A_M2
        bl      part
        mov     x16, #0                         // join it to the parts before
3:      add     x12, sp, x16, lsl #2
        ldr     s6, [x12, #A_M]
        ldr     s7, [x12, #A_M2]
        fmaxnm  s16, s6, s7                     // the maximum of both
        fsub    s0, s6, s16
        bl      ll_expf
        fmov    s6, s0                          // what the old sums are scaled by
        fsub    s0, s7, s16
        bl      ll_expf
        fmov    s7, s0                          // and the part's
        str     s16, [x12, #A_M]
        ldr     s1, [x12, #A_S]
        ldr     s2, [x12, #A_S2]
        fmul    s2, s2, s7
        fmadd   s1, s1, s6, s2
        str     s1, [x12, #A_S]
        ldr     x0, [sp, #A_OUT]
        add     x0, x0, x16, lsl #HDS + 2
        add     x1, sp, #A_TMP
        add     x1, x1, x16, lsl #HDS + 2
        mov     x9, #HD * 4
4:      subs    x9, x9, #16
        ldr     q1, [x0, x9]
        ldr     q2, [x1, x9]
        fmul    v2.4s, v2.4s, v7.s[0]
        fmla    v2.4s, v1.4s, v6.s[0]
        str     q2, [x0, x9]
        b.ne    4b
        add     x16, x16, #1
        cmp     x16, #4
        b.lo    3b
6:      ldr     x9, [sp, #A_C]
        add     x9, x9, #1
        str     x9, [sp, #A_C]
        cmp     x9, #4
        b.lo    1b
        b       t_end

// part: cells x10 to x11 into the maxima and sums at x12 and the four sums
// of values at x13, a cell at a time; the values RUN cells at a time, x4 of
// them in hand, their weights at A_TILE.
part:   str     x30, [sp, #A_LR2]
        mov     x14, x10
        mov     x15, x11
        mov     x4, #0                          // cells in hand
1:      add     x1, x26, x14, lsl #HDS + 1
        mov     x2, x28
        add     x3, sp, #A_VS
        bl      dota
        mov     x16, #0
2:      add     x9, sp, #A_VS
        ldr     s0, [x9, x16, lsl #2]
        fmul    s0, s0, s8                      // the score
        add     x17, x12, #A_S
        ldr     s6, [x12, x16, lsl #2]
        ldr     s7, [x17, x16, lsl #2]
        fcmp    s0, s6
        b.gt    3f
        fsub    s0, s0, s6                      // below the maximum: its weight
        bl      ll_expf
        fadd    s7, s7, s0
        b       4f
3:
        cbz     x4, 31f                         // (the cells in hand go in first)
        bl      flush
        b       2b
31:
        str     s0, [x12, x16, lsl #2]          // a new maximum: the sums so far
        fsub    s0, s6, s0                      // come down by the step
        bl      ll_expf
        fmov    s1, #1.0
        fmadd   s7, s7, s0, s1
        add     x0, x13, x16, lsl #HDS + 2
        bl      scale1
        fmov    s0, #1.0
4:      str     s7, [x17, x16, lsl #2]
        add     x9, sp, #A_VS
        str     s0, [x9, x16, lsl #2]
        add     x16, x16, #1
        cmp     x16, #4
        b.lo    2b
        ldr     q0, [sp, #A_VS]                 // the cell's weights with those in
        add     x9, sp, #A_TILE                 // hand, RUN of them at most
        str     q0, [x9, x4, lsl #4]
        add     x4, x4, #1
        add     x14, x14, #1
        cmp     x4, #RUN
        b.lo    5f
        bl      flush
5:      cmp     x14, x15
        b.ls    1b
        cbz     x4, 6f
        bl      flush
6:      ldr     x30, [sp, #A_LR2]
        ret
// flush: part's x4 cells in hand, the last the one before x14, into the sums.
flush:  mov     x0, x13
        sub     x1, x14, x4
        add     x1, x27, x1, lsl #HDS + 1
        add     x2, sp, #A_TILE
        mov     x3, x4
        mov     x4, #0
        b       madn

// tiled: the cells 64 at a time from cell 0, the four heads in the four lanes.
.macro  ch_zero c, a, b
        movi    v\c\().2d, #0
.endm
.macro  ch_key c, a, b
        ldr     d2\c, [x1, #HD * 2 * \c]
        fcvtl   v2\c\().4s, v2\c\().4h
.endm
.macro  ch_step c, q, i
        fmla    v\c\().4s, v\q\().4s, v2\c\().s[\i]
.endm
.macro  ch_out c, a, b
        fmul    v\c\().4s, v\c\().4s, v8.s[0]
        str     q\c, [x3, #16 * \c]
.endm
// chforc n, m, a, b: macro m for each of n cells, with a and b.
.macro  chforc n, m, a, b
        \m      0, \a, \b
        .if     \n > 1
        .irp    c, 1, 2, 3, 4, 5, 6, 7
        \m      \c, \a, \b
        .endr
        .endif
.endm
// chain n: the scores of n cells in a row, keys at x1, for the four q at
// A_QT, to x3; x1 and x3 move past them. Uses x2, x9, v0-v7, v20-v31.
.macro  chain n
        add     x2, sp, #A_QT
        chforc  \n, ch_zero
        mov     x9, #HD / 4
1:      chforc  \n, ch_key
        ldp     q28, q29, [x2], #32
        ldp     q30, q31, [x2], #32
        chforc  \n, ch_step, 28, 0
        chforc  \n, ch_step, 29, 1
        chforc  \n, ch_step, 30, 2
        chforc  \n, ch_step, 31, 3
        add     x1, x1, #8
        subs    x9, x9, #1
        b.ne    1b
        chforc  \n, ch_out
        add     x1, x1, #HD * 2 * \n - HD * 2
        add     x3, x3, #16 * \n
.endm

tiled:  add     x9, sp, #A_QT                   // the four q, a lane each
        mov     x10, #0
1:      ldr     q0, [x28, x10]
        add     x11, x28, #HD * 4
        ldr     q1, [x11, x10]
        add     x11, x11, #HD * 4
        ldr     q2, [x11, x10]
        add     x11, x11, #HD * 4
        ldr     q3, [x11, x10]
        zip1    v4.4s, v0.4s, v1.4s
        zip2    v5.4s, v0.4s, v1.4s
        zip1    v6.4s, v2.4s, v3.4s
        zip2    v7.4s, v2.4s, v3.4s
        zip1    v0.2d, v4.2d, v6.2d
        zip2    v1.2d, v4.2d, v6.2d
        zip1    v2.2d, v5.2d, v7.2d
        zip2    v3.2d, v5.2d, v7.2d
        stp     q0, q1, [x9], #32
        stp     q2, q3, [x9], #32
        add     x10, x10, #16
        cmp     x10, #HD * 4
        b.lo    1b
        ldr     x14, [sp, #A_FIRST]
        and     x14, x14, #~(TILE - 1)
        str     x14, [sp, #A_C]
t_tile: ldr     x14, [sp, #A_C]                 // the tile's cells in view: x14 to x15
        add     x15, x14, #TILE - 1
        cmp     x15, x29
        csel    x15, x15, x29, lo
        ldr     x9, [sp, #A_FIRST]
        cmp     x14, x9
        csel    x14, x14, x9, hi
        mvni    v0.4s, #0x7f, msl #16           // the rest: -inf
        add     x3, sp, #A_TILE
        mov     x9, #0
1:      str     q0, [x3, x9]
        add     x9, x9, #16
        cmp     x9, #TILE * 16
        b.lo    1b
        ldr     x9, [sp, #A_C]
        sub     x9, x14, x9
        add     x3, x3, x9, lsl #4
        add     x1, x26, x14, lsl #HDS + 1
        sub     x16, x15, x14
        add     x16, x16, #1                    // cells to score
2:      cmp     x16, #8
        b.lo    3f
        chain   8
        sub     x16, x16, #8
        b       2b
3:      cbz     x16, 4f
        chain   1
        sub     x16, x16, #1
        b       3b
4:      add     x3, sp, #A_TILE                 // the tile's largest, a head a lane
        ldr     q0, [x3]
        mov     x9, #16
5:      ldr     q1, [x3, x9]
        fmaxnm  v0.4s, v0.4s, v1.4s
        add     x9, x9, #16
        cmp     x9, #TILE * 16
        b.lo    5b
        ldr     q1, [sp, #A_M]
        fmaxnm  v0.4s, v0.4s, v1.4s
        str     q0, [sp, #A_M2]                 // the new maxima
        mov     x16, #0
6:      add     x12, sp, x16, lsl #2
        ldr     s6, [x12, #A_M]
        ldr     s7, [x12, #A_M2]
        fcmp    s7, s6
        b.le    7f
        str     s7, [x12, #A_M]                 // it rose: the sums so far come
        fsub    s0, s6, s7                      // down by the rise
        bl      ll_expf
        ldr     s1, [x12, #A_S]
        fmul    s1, s1, s0
        str     s1, [x12, #A_S]
        ldr     x0, [sp, #A_OUT]
        add     x0, x0, x16, lsl #HDS + 2
        bl      scale1
7:      add     x16, x16, #1
        cmp     x16, #4
        b.lo    6b
        bl      ll_vexp_k                       // the weights, where the scores were
        ldr     q28, [sp, #A_M]
        add     x3, sp, #A_TILE
        mov     x10, #0
8:      ldr     q0, [x3, x10]
        fsub    v0.4s, v0.4s, v28.4s
        bl      ll_vexp
        str     q0, [x3, x10]
        add     x10, x10, #16
        cmp     x10, #TILE * 16
        b.lo    8b
        movi    v6.2d, #0                       // their sum, four at a time, as
        movi    v7.2d, #0                       // doubles
        mov     x10, #0
9:      add     x9, x3, x10
        ldp     q0, q1, [x9]
        ldp     q2, q3, [x9, #32]
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v0.4s, v0.4s, v2.4s
        fcvtl   v1.2d, v0.2s
        fcvtl2  v2.2d, v0.4s
        fadd    v6.2d, v6.2d, v1.2d
        fadd    v7.2d, v7.2d, v2.2d
        add     x10, x10, #64
        cmp     x10, #TILE * 16
        b.lo    9b
        ldr     q0, [sp, #A_S]
        fcvtl   v1.2d, v0.2s
        fcvtl2  v2.2d, v0.4s
        fadd    v1.2d, v1.2d, v6.2d
        fadd    v2.2d, v2.2d, v7.2d
        fcvtn   v0.2s, v1.2d
        fcvtn2  v0.4s, v2.2d
        str     q0, [sp, #A_S]
10:     ldr     x0, [sp, #A_OUT]                // and the values by them
        add     x1, x27, x14, lsl #HDS + 1
        ldr     x9, [sp, #A_C]
        sub     x9, x14, x9
        add     x2, sp, #A_TILE
        add     x2, x2, x9, lsl #4
        sub     x3, x15, x14                    // (the tile's cells at once)
        add     x3, x3, #1
        bl      madn
        ldr     x9, [sp, #A_C]
        add     x9, x9, #TILE
        str     x9, [sp, #A_C]
        cmp     x9, x29
        b.ls    t_tile
        b       t_end

// dota: [x3] four floats = the cell's key at x1 . each of the four q at x2,
// as ggml_vec_dot_f16_f32 sums them. Uses x0, x1, x2, x9-x11, v0-v7, v16-v31.
.macro  dstep j, r, off
        ldr     q4, [x2, #\off]
        fmla    v\j\().4s, v4.4s, v\r\().4s
.endm
// dhead b: d0 = the 64 of the key in v16-v31 . the 64 of q at x2 + b.
.macro  dhead b
        movi    v0.2d, #0
        movi    v1.2d, #0
        movi    v2.2d, #0
        movi    v3.2d, #0
        dstep   0, 16, \b
        dstep   1, 17, \b + 16
        dstep   2, 18, \b + 32
        dstep   3, 19, \b + 48
        dstep   0, 20, \b + 64
        dstep   1, 21, \b + 80
        dstep   2, 22, \b + 96
        dstep   3, 23, \b + 112
        dstep   0, 24, \b + 128
        dstep   1, 25, \b + 144
        dstep   2, 26, \b + 160
        dstep   3, 27, \b + 176
        dstep   0, 28, \b + 192
        dstep   1, 29, \b + 208
        dstep   2, 30, \b + 224
        dstep   3, 31, \b + 240
        fadd    v0.4s, v0.4s, v2.4s
        fadd    v1.4s, v1.4s, v3.4s
        fadd    v0.4s, v0.4s, v1.4s
        faddp   v0.4s, v0.4s, v0.4s
        faddp   s0, v0.2s
        fcvt    d0, s0
.endm
// dkey: v16-v31 = the next 64 of the key at x1.
.macro  dkey
        .irp    r, 16, 18, 20, 22, 24, 26, 28, 30
        ldr     q\r, [x1], #16
        .endr
        fcvtl2  v17.4s, v16.8h
        fcvtl   v16.4s, v16.4h
        fcvtl2  v19.4s, v18.8h
        fcvtl   v18.4s, v18.4h
        fcvtl2  v21.4s, v20.8h
        fcvtl   v20.4s, v20.4h
        fcvtl2  v23.4s, v22.8h
        fcvtl   v22.4s, v22.4h
        fcvtl2  v25.4s, v24.8h
        fcvtl   v24.4s, v24.4h
        fcvtl2  v27.4s, v26.8h
        fcvtl   v26.4s, v26.4h
        fcvtl2  v29.4s, v28.8h
        fcvtl   v28.4s, v28.4h
        fcvtl2  v31.4s, v30.8h
        fcvtl   v30.4s, v30.4h
.endm
        .ifdef  Q35
// (A head of 256: four 64s, added in order as doubles from nothing.)
.macro  dsum g, b
        dhead   \b
        fmov    d5, \g
        fadd    d0, d5, d0
        fmov    \g, d0
.endm
dota:   mov     x9, #0
        mov     x10, #0
        mov     x11, #0
        mov     x0, #0
        .irp    c, 0, 1, 2, 3
        dkey
        dsum    x9, 256 * \c
        dsum    x10, HD * 4 + 256 * \c
        dsum    x11, HD * 8 + 256 * \c
        dsum    x0, HD * 12 + 256 * \c
        .endr
        fmov    d0, x9
        fmov    d1, x10
        fmov    d2, x11
        fmov    d3, x0
        fcvt    s0, d0
        fcvt    s1, d1
        fcvt    s2, d2
        fcvt    s3, d3
        stp     s0, s1, [x3]
        stp     s2, s3, [x3, #8]
        ret
        .else
dota:   dkey
        dhead   0
        fmov    x9, d0
        dhead   HD * 4
        fmov    x10, d0
        dhead   HD * 8
        fmov    x11, d0
        dhead   HD * 12
        fmov    x0, d0
        dkey
        dhead   256
        fmov    d5, x9
        fadd    d0, d5, d0
        fcvt    s0, d0
        str     s0, [x3]
        dhead   HD * 4 + 256
        fmov    d5, x10
        fadd    d0, d5, d0
        fcvt    s0, d0
        str     s0, [x3, #4]
        dhead   HD * 8 + 256
        fmov    d5, x11
        fadd    d0, d5, d0
        fcvt    s0, d0
        str     s0, [x3, #8]
        dhead   HD * 12 + 256
        fmov    d5, x0
        fadd    d0, d5, d0
        fcvt    s0, d0
        str     s0, [x3, #12]
        ret
        .endif

// madn: the four sums at x0, HD floats each, += each of x3 cells' values
// (from x1, a cell 256 bytes on) times its four floats (from x2, a cell 16
// on), fused, a cell after another for each element as a cell at a time has
// them: eight elements of each sum stay in registers through the cells, where
// a cell at a time (mad4, until 21 Dec 2026) read and wrote every sum for
// every cell. A cell is then 410 cycles for a part with runs of 4 and 283
// tiled, from 458 and 329 (MiniCPM5 on the 16 GB board, keys and values in
// the cache; docs/RPI5.md, 21 Dec 2026).
// Uses x0, x1, x5-x8, v0-v7, v16-v18.
madn:   mov     x5, #HD / 8
1:      .irp    j, 0, 1, 2, 3, 4, 5, 6, 7
        ldr     q\j, [x0, #(\j / 2) * HD * 4 + (\j & 1) * 16]
        .endr
        mov     x6, x1
        mov     x7, x2
        mov     x8, x3
2:      ldr     q16, [x6]
        ldr     q18, [x7], #16
        add     x6, x6, #HD * 2
        fcvtl2  v17.4s, v16.8h
        fcvtl   v16.4s, v16.4h
        fmla    v0.4s, v16.4s, v18.s[0]
        fmla    v1.4s, v17.4s, v18.s[0]
        fmla    v2.4s, v16.4s, v18.s[1]
        fmla    v3.4s, v17.4s, v18.s[1]
        fmla    v4.4s, v16.4s, v18.s[2]
        fmla    v5.4s, v17.4s, v18.s[2]
        fmla    v6.4s, v16.4s, v18.s[3]
        fmla    v7.4s, v17.4s, v18.s[3]
        subs    x8, x8, #1
        b.ne    2b
        .irp    j, 0, 1, 2, 3, 4, 5, 6, 7
        str     q\j, [x0, #(\j / 2) * HD * 4 + (\j & 1) * 16]
        .endr
        add     x0, x0, #32
        add     x1, x1, #16
        subs    x5, x5, #1
        b.ne    1b
        ret

// scale1: the HD floats at x0 times s0. Uses x0, x9, v1-v4.
scale1: mov     x9, #HD / 16
1:      ldp     q1, q2, [x0]
        ldp     q3, q4, [x0, #32]
        fmul    v1.4s, v1.4s, v0.s[0]
        fmul    v2.4s, v2.4s, v0.s[0]
        fmul    v3.4s, v3.4s, v0.s[0]
        fmul    v4.4s, v4.4s, v0.s[0]
        stp     q1, q2, [x0]
        stp     q3, q4, [x0, #32]
        add     x0, x0, #64
        subs    x9, x9, #1
        b.ne    1b
        ret

        .section .rodata
        .balign 8
// 2^(i / 32) with i 2^47 taken from its bits, i < 32; then 32 / ln 2 and the
// polynomial's three, each over its power of 32.
k_exp2: .quad   0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51
        .quad   0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1
        .quad   0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d
        .quad   0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585
        .quad   0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13
        .quad   0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d
        .quad   0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069
        .quad   0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540
        .quad   0x40471547652b82fe              // 0x1.71547652b82fep+5
        .quad   0x3ebc6af84b912394              // 0x1.c6af84b912394p-20
        .quad   0x3f2ebfce50fac4f3              // 0x1.ebfce50fac4f3p-13
        .quad   0x3f962e42ff0c52d6              // 0x1.62e42ff0c52d6p-6
k_exp_over:     .word   0x42b17217              // above it: inf
k_exp_under:    .word   0xc2cff1b4              // below it: 0
k_exp_tiny:     .word   0xc2ce8ecf              // below it: the smallest float
// ggml_v_expf's: 0x1.8p23, log2(e), ln 2 in two parts, the polynomial from
// its highest term, 126, 1, 192.
k_vexp: .word   0x4b400000, 0x3fb8aa3b, 0x3f317200, 0x35bfbe8e
        .word   0x3c072010, 0x3d2b9f17, 0x3e2aaf33, 0x3efffedb
        .word   0x3f7ffff6, 0x42fc0000, 0x3f800000, 0x43400000
