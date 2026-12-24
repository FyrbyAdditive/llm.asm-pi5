// ============================================================================
// engine/q35x.s -- Qwen3.5's arithmetic that no other model has: its
// recurrent layers' (Gated DeltaNet's), its attention's gate and rotation.
// Operation for operation what llama.cpp's CPU code does (docs/DESIGN.md,
// D28). Only in the images for Qwen3.5 (MODEL=q35-0.8b, q35-2b, q35-4b).
//
// Exported (AAPCS64):
//   void  gdn(const float *in, float *out_state, const float *q,
//             const float *k, const float *v, float *out, float beta,
//             float eg)
//                  one head's state, 128 rows of 128, through one token: to
//                  out_state, which may be in; out [128]
//   void  conv4(float *out, const float *taps, const float *x0,
//               const float *x1, const float *x2, const float *x3, u64 n)
//                  the convolution over four positions' n channels, x3 the
//                  newest; the taps [4][n]
//   void  silu_n(float *x, u64 n)          x = silu(x); n a multiple of 4
//   void  l2n(float *x, float eps)         128 values to unit length
//   void  q8_rows(const void *W, const float *x, float *out, u64 rows,
//                 u64 K, u64 fused)
//                  out = W x for 8-bit rows (.asmbin v9), x quantised here
//   void  f32_rows(const float *W, const float *x, float *out, u64 rows,
//                  u64 K, u64 alone)
//                  out = W x for rows of floats (.asmbin v10, the files with
//                  the head: MODEL=q35-2b-mtp, q35-4b-mtp, D29)
//   void  q8v(const float *x, void *out, u64 K)
//   void  q8_dots(const void *W, const void *q, float *out, u64 rows, u64 K,
//                 u64 n, u64 stride)
//                  those images' in the place of q8_rows: the head's first
//                  matrix, 8-bit rows, on a pass's vectors together
//   float soft_eg(float x, float a)        expf(softplus(x) * a)
//   float sigm(float x)                    1 / (1 + expf(-x))
//   void  gate_mul(float *out, const float *gate, u64 n)
//                  out[i] *= sigm(gate[i])
//   void  rope32(float *vec, const float *cs, u64 heads)
//                  each head of 256: its first 64 turned, pairs i and i + 32
//                  by the position's 32 cosines and then 32 sines at cs
//
// What is repeated, and from where (llama.cpp 3ea58b1):
//   gdn        ggml-cpu/ops.cpp, ggml_compute_forward_gated_delta_net: for
//              each row r of the state, r times eg; d = (v - r . k) beta;
//              r += k d, fused; out = (r . q) / sqrt(128). A dot product is
//              ggml_vec_dot_f32's: four sums of four lanes, fused, over each
//              16; the sums added first and third, second and fourth, then
//              those; the lanes first and second, third and fourth, then
//              those. A row is done whole before the next, which is what
//              lets the state be a row's 512 bytes at a time in a core's
//              first cache: the row once for r eg and r . k, once for the
//              rest.
//   conv4      ops.cpp, ggml_compute_forward_ssm_conv: the four products
//              rounded and added in order from zero
//   silu_n     vec.h, ggml_v_silu: x / (1 + e), e the vector exponential of
//              0 - x (engine/lfm3x.s, ll_vexp)
//   l2n        src/models/models.h, build_gdn_l2_norm: an rms norm with
//              eps / 128 (the squares as floats, summed one by one as
//              doubles; the mean to a float), then times 1 / sqrt(128)
//   q8_rows    arch/arm/repack.cpp, ggml_gemv_q8_0_4x4_q8_0 and
//              ggml_gemm_q8_0_4x4_q8_0, and ggml-quants.c, quantize_row_q8_0:
//              per 32 values d = the largest size / 127, a value times 1 / d
//              rounded to the nearest whole number, d kept through half
//              precision; per 32 of a row the whole sum times (the row's
//              scale times d, rounded), fused into the running sum for a
//              vector llama.cpp takes alone and rounded first for one it
//              takes among four (engine/cpm5mm.s has which)
//   f32_rows   ggml-cpu.c, ggml_compute_forward_mul_mat on floats: a call of
//              four tokens or more is llamafile's (llamafile/sgemm.cpp,
//              tinyBLAS): a cell is one sum of four lanes, fused, over each
//              4, the lanes then first and second, third and fourth, then
//              those. Fewer, and a decoded token, is ggml_vec_dot_f32's, as
//              gdn has it
//   soft_eg    unary-ops.cpp, softplus: x above 20, or log1pf(expf(x)); the
//              C library's expf (engine/lfm3x.s, ll_expf) and its log1pf
//   sigm, gate_mul     vec.h, ggml_vec_sigmoid_f32: the C library's expf
//   rope32     ops.cpp, the rotation with three sections of one angle: a
//              head's i and i + 32, a and b: a cos - b sin with b sin
//              rounded and the rest fused; a sin + b cos with b cos rounded
// lg1p is glibc 2.39's log1pf for aarch64 as GCC compiled it (which fuses
// some of its steps), for what softplus gives it: 0 and above, below 2^53.
//
// Origin: rewritten from llama.cpp (MIT), the files named above; lg1p from
// glibc 2.39 sysdeps/ieee754/flt-32/s_log1pf.c, which is Sun's fdlibm and
// carries this notice:
//   Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//   Developed at SunPro, a Sun Microsystems, Inc. business.
//   Permission to use, copy, modify, and distribute this
//   software is freely granted, provided that this notice
//   is preserved.
// See NOTICE.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "engine/constants.inc"

        .text

// ----------------------------------------------------------------------------
// void gdn(in, out_state, q, k, v, out, s0 beta, s1 eg)
// x0 the row of in, x1 of out_state, x4 its v, x5 its out, x6 rows left;
// v0-v3 a dot product's four sums. Uses x9-x12, v0-v7, v16-v23, v27-v29.
// ----------------------------------------------------------------------------
// red: s0 = the four sums' sum, in ggml's order.
.macro  red
        fadd    v0.4s, v0.4s, v2.4s
        fadd    v1.4s, v1.4s, v3.4s
        fadd    v0.4s, v0.4s, v1.4s
        faddp   v0.4s, v0.4s, v0.4s
        faddp   s0, v0.2s
.endm
.macro  zero4
        movi    v0.2d, #0
        movi    v1.2d, #0
        movi    v2.2d, #0
        movi    v3.2d, #0
.endm
fn gdn
        fmov    s28, s0
        dup     v29.4s, v1.s[0]
        ldr     s27, k_isq
        mov     x6, #128
1:      zero4
        mov     x10, x1
        mov     x11, x3
        add     x12, x1, #512
2:      ldp     q16, q17, [x0], #32             // r eg, kept; r . k
        ldp     q18, q19, [x0], #32
        ldp     q20, q21, [x11], #32
        ldp     q22, q23, [x11], #32
        fmul    v16.4s, v16.4s, v29.4s
        fmul    v17.4s, v17.4s, v29.4s
        fmul    v18.4s, v18.4s, v29.4s
        fmul    v19.4s, v19.4s, v29.4s
        stp     q16, q17, [x10], #32
        stp     q18, q19, [x10], #32
        fmla    v0.4s, v16.4s, v20.4s
        fmla    v1.4s, v17.4s, v21.4s
        fmla    v2.4s, v18.4s, v22.4s
        fmla    v3.4s, v19.4s, v23.4s
        cmp     x10, x12
        b.lo    2b
        red
        ldr     s4, [x4], #4
        fsub    s4, s4, s0
        fmul    s4, s4, s28                     // d
        zero4
        mov     x9, x2
        mov     x11, x3
3:      ldp     q16, q17, [x1]                  // r += k d; r . q
        ldp     q18, q19, [x1, #32]
        ldp     q20, q21, [x11], #32
        ldp     q22, q23, [x11], #32
        fmla    v16.4s, v20.4s, v4.s[0]
        fmla    v17.4s, v21.4s, v4.s[0]
        fmla    v18.4s, v22.4s, v4.s[0]
        fmla    v19.4s, v23.4s, v4.s[0]
        ldp     q20, q21, [x9], #32
        ldp     q22, q23, [x9], #32
        stp     q16, q17, [x1], #32
        stp     q18, q19, [x1], #32
        fmla    v0.4s, v16.4s, v20.4s
        fmla    v1.4s, v17.4s, v21.4s
        fmla    v2.4s, v18.4s, v22.4s
        fmla    v3.4s, v19.4s, v23.4s
        cmp     x1, x12
        b.lo    3b
        red
        fmul    s0, s0, s27
        str     s0, [x5], #4
        subs    x6, x6, #1
        b.ne    1b
        ret

// ----------------------------------------------------------------------------
// void conv4(float *out, const float *taps, x0, x1, x2, x3, u64 n)
// ----------------------------------------------------------------------------
fn conv4
        lsl     x9, x6, #2
        add     x10, x1, x9
        add     x11, x10, x9
        add     x12, x11, x9
        movi    v7.2d, #0
1:      ldr     q0, [x2], #16
        ldr     q1, [x1], #16
        ldr     q2, [x3], #16
        ldr     q3, [x10], #16
        fmul    v0.4s, v0.4s, v1.4s
        fmul    v2.4s, v2.4s, v3.4s
        ldr     q4, [x4], #16
        ldr     q5, [x11], #16
        ldr     q6, [x5], #16
        ldr     q16, [x12], #16
        fmul    v4.4s, v4.4s, v5.4s
        fmul    v6.4s, v6.4s, v16.4s
        fadd    v0.4s, v7.4s, v0.4s
        fadd    v0.4s, v0.4s, v2.4s
        fadd    v0.4s, v0.4s, v4.4s
        fadd    v0.4s, v0.4s, v6.4s
        str     q0, [x0], #16
        subs    x6, x6, #4
        b.ne    1b
        ret

// ----------------------------------------------------------------------------
// void silu_n(float *x, u64 n)
// ----------------------------------------------------------------------------
fn silu_n
        mov     x12, x30
        bl      ll_vexp_k
        movi    v28.2d, #0
        fmov    v29.4s, #1.0
1:      ldr     q30, [x0]
        fsub    v0.4s, v28.4s, v30.4s
        bl      ll_vexp
        fadd    v0.4s, v29.4s, v0.4s
        fdiv    v0.4s, v30.4s, v0.4s
        str     q0, [x0], #16
        subs    x1, x1, #4
        b.hi    1b
        ret     x12

// ----------------------------------------------------------------------------
// void l2n(float *x, float eps)
// ----------------------------------------------------------------------------
fn l2n
        movi    d16, #0
        mov     x9, x0
        add     x10, x0, #512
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
        mov     x9, #128
        ucvtf   d1, x9
        fdiv    d16, d16, d1
        fcvt    s16, d16
        mov     w9, #0x3c000000                 // 1 / 128
        fmov    s1, w9
        fmul    s1, s0, s1
        fadd    s16, s16, s1
        fsqrt   s16, s16
        fmov    s1, #1.0
        fdiv    s1, s1, s16
        ldr     s3, k_isq
2:      ldr     q2, [x0]
        fmul    v2.4s, v2.4s, v1.s[0]
        fmul    v2.4s, v2.4s, v3.s[0]
        str     q2, [x0], #16
        cmp     x0, x10
        b.lo    2b
        ret

// ----------------------------------------------------------------------------
// void q8_rows(const void *W, const float *x, float *out, u64 rows, u64 K,
//              u64 fused)
// A row is K int8 and then K/32 fp16 scales. K a multiple of 32, 2560 at
// most (the 4B's width). The vector on the stack: K int8, then K/32 floats.
// ----------------------------------------------------------------------------
        .equ    Q8_SCR, 2560 + 320
.macro  q8n a, b
        fmul    v\a\().4s, v\a\().4s, v18.s[0]
        fmul    v\b\().4s, v\b\().4s, v18.s[0]
        fcvtns  v\a\().4s, v\a\().4s
        fcvtns  v\b\().4s, v\b\().4s
        xtn     v\a\().4h, v\a\().4s
        xtn2    v\a\().8h, v\b\().4s
.endm
// q8q: quantize_row_q8_0 of the floats at \in up to x11, the values to \out and a
// scale for each 32 to x10; s26 has 127 and s27 1. Uses v0-v7, v16-v23.
.macro  q8q in, out
1:      ldp     q0, q1, [\in]
        ldp     q2, q3, [\in, #32]
        ldp     q4, q5, [\in, #64]
        ldp     q6, q7, [\in, #96]
        add     \in, \in, #128
        fabs    v16.4s, v0.4s
        fabs    v17.4s, v1.4s
        fabs    v18.4s, v2.4s
        fabs    v19.4s, v3.4s
        fabs    v20.4s, v4.4s
        fabs    v21.4s, v5.4s
        fabs    v22.4s, v6.4s
        fabs    v23.4s, v7.4s
        fmax    v16.4s, v16.4s, v17.4s
        fmax    v18.4s, v18.4s, v19.4s
        fmax    v20.4s, v20.4s, v21.4s
        fmax    v22.4s, v22.4s, v23.4s
        fmax    v16.4s, v16.4s, v18.4s
        fmax    v20.4s, v20.4s, v22.4s
        fmax    v16.4s, v16.4s, v20.4s
        fmaxv   s16, v16.4s
        fdiv    s17, s16, s26                   // d
        movi    d18, #0                         // 1 / d, or 0
        fcmp    s17, #0.0
        b.eq    2f
        fdiv    s18, s27, s17
2:      fcvt    h19, s17
        fcvt    s19, h19
        str     s19, [x10], #4
        q8n     0, 1
        q8n     2, 3
        q8n     4, 5
        q8n     6, 7
        xtn     v0.8b, v0.8h
        xtn2    v0.16b, v2.8h
        xtn     v4.8b, v4.8h
        xtn2    v4.16b, v6.8h
        stp     q0, q4, [\out], #32
        cmp     \in, x11
        b.lo    1b
.endm
        .ifdef  Q35_Q8                          // (every row is 8-bit there: engine/q35q8.s)
        .else
        .ifndef Q35_MTP
fn q8_rows
        sub     sp, sp, #Q8_SCR
        mov     x9, sp
        add     x10, sp, x4
        add     x11, x1, x4, lsl #2
        mov     w12, #127
        scvtf   s26, w12
        fmov    s27, #1.0
        q8q     x1, x9
3:      mov     x9, sp                          // a row
        add     x10, sp, x4
        add     x12, x0, x4                     // its scales
        mov     x13, x12
        movi    d0, #0
4:      ldp     q1, q2, [x0], #32
        ldp     q3, q4, [x9], #32
        movi    v5.2d, #0
        sdot    v5.4s, v1.16b, v3.16b
        sdot    v5.4s, v2.16b, v4.16b
        addv    s5, v5.4s
        scvtf   s5, s5
        ldr     h6, [x12], #2
        ldr     s7, [x10], #4
        fcvt    s6, h6
        fmul    s6, s6, s7
        cbz     x5, 5f
        fmadd   s0, s5, s6, s0
        b       6f
5:      fmul    s5, s5, s6
        fadd    s0, s0, s5
6:      cmp     x0, x13
        b.lo    4b
        str     s0, [x2], #4
        mov     x0, x12
        subs    x3, x3, #1
        b.ne    3b
        add     sp, sp, #Q8_SCR
        ret
        .else
// ----------------------------------------------------------------------------
// void q8v(const float *x, void *out, u64 K)
// The head's input as its first matrix takes it: K values quantised as
// q8_rows does a vector, the values to out and a scale as a float for each 32
// behind them. K a multiple of 32.
// void q8_dots(const void *W, const void *q, float *out, u64 rows, u64 K,
//              u64 n, u64 stride)
// out[r] = row r of W, from the row at W, on each of n vectors as q8v left
// them, a vector's sums fused; a vector and its out lie a stride after the
// one before. Uses x9-x16, v0-v7.
// ----------------------------------------------------------------------------
fn q8v
        add     x10, x1, x2
        add     x11, x0, x2, lsl #2
        mov     w12, #127
        scvtf   s26, w12
        fmov    s27, #1.0
        q8q     x0, x1
        ret

fn q8_dots
1:      add     x12, x0, x4                     // the row's scales
        mov     x13, x1
        mov     x14, x2
        mov     x15, x5
2:      mov     x9, x0
        mov     x10, x12
        mov     x11, x13
        add     x16, x13, x4                    // the vector's
        movi    d0, #0
3:      ldp     q1, q2, [x9], #32
        ldp     q3, q4, [x11], #32
        movi    v5.2d, #0
        sdot    v5.4s, v1.16b, v3.16b
        sdot    v5.4s, v2.16b, v4.16b
        addv    s5, v5.4s
        scvtf   s5, s5
        ldr     h6, [x10], #2
        ldr     s7, [x16], #4
        fcvt    s6, h6
        fmul    s6, s6, s7
        fmadd   s0, s5, s6, s0
        cmp     x9, x12
        b.lo    3b
        str     s0, [x14]
        add     x13, x13, x6
        add     x14, x14, x6
        subs    x15, x15, #1
        b.ne    2b
        mov     x0, x10
        add     x2, x2, #4
        subs    x3, x3, #1
        b.ne    1b
        ret
        .endif
        .endif

        .ifdef  Q35_MTP
        .ifndef Q35_Q8                          // (the file of 8-bit rows has none of floats)
// ----------------------------------------------------------------------------
// void f32_rows(const float *W, const float *x, float *out, u64 rows, u64 K,
//               u64 alone)
// rows a multiple of 4, K of 16. A call's rows four at a time, a cell's sum
// each; a token alone a row at a time, its four sums.
// Uses x9-x13, v0-v4, v16-v23.
// ----------------------------------------------------------------------------
fn f32_rows
        cbnz    x5, 3f
1:      add     x9, x0, x4, lsl #2
        add     x10, x9, x4, lsl #2
        add     x11, x10, x4, lsl #2
        mov     x12, x1
        mov     x13, x9
        zero4
2:      ldr     q4, [x12], #16
        ldr     q16, [x0], #16
        ldr     q17, [x9], #16
        ldr     q18, [x10], #16
        ldr     q19, [x11], #16
        fmla    v0.4s, v16.4s, v4.4s
        fmla    v1.4s, v17.4s, v4.4s
        fmla    v2.4s, v18.4s, v4.4s
        fmla    v3.4s, v19.4s, v4.4s
        cmp     x0, x13
        b.lo    2b
        faddp   v0.4s, v0.4s, v1.4s
        faddp   v2.4s, v2.4s, v3.4s
        faddp   v0.4s, v0.4s, v2.4s
        str     q0, [x2], #16
        mov     x0, x11
        subs    x3, x3, #4
        b.ne    1b
        ret
3:      mov     x12, x1
        add     x13, x0, x4, lsl #2
        zero4
4:      ldp     q16, q17, [x0], #32
        ldp     q18, q19, [x0], #32
        ldp     q20, q21, [x12], #32
        ldp     q22, q23, [x12], #32
        fmla    v0.4s, v16.4s, v20.4s
        fmla    v1.4s, v17.4s, v21.4s
        fmla    v2.4s, v18.4s, v22.4s
        fmla    v3.4s, v19.4s, v23.4s
        cmp     x0, x13
        b.lo    4b
        red
        str     s0, [x2], #4
        subs    x3, x3, #1
        b.ne    3b
        ret
        .endif
        .endif

// ----------------------------------------------------------------------------
// float sigm(float x)
// ----------------------------------------------------------------------------
fn sigm
        mov     x12, x30
        fneg    s0, s0
        bl      ll_expf
        fmov    s1, #1.0
        fadd    s0, s1, s0
        fdiv    s0, s1, s0
        ret     x12

// ----------------------------------------------------------------------------
// void gate_mul(float *out, const float *gate, u64 n)
// ----------------------------------------------------------------------------
fn gate_mul
        mov     x13, x30
1:      ldr     s0, [x1], #4
        bl      sigm
        ldr     s1, [x0]
        fmul    s0, s1, s0
        str     s0, [x0], #4
        subs    x2, x2, #1
        b.ne    1b
        ret     x13

// ----------------------------------------------------------------------------
// float soft_eg(float x, float a)
// ----------------------------------------------------------------------------
fn soft_eg
        mov     x13, x30
        fmov    s22, s1
        fmov    s2, #20.0
        fcmp    s0, s2
        b.gt    1f
        bl      ll_expf
        bl      lg1p
1:      fmul    s0, s0, s22
        bl      ll_expf
        ret     x13

// lg1p: s0 = log1pf(s0), for 0 <= s0 < 2^53. k w10, f s4, hfsq s3, c s5.
// Uses x9-x12, v1-v7, v16-v21.
lg1p:   fmov    w9, s0
        adr     x12, k_lg
        fmov    s1, #1.0
        fmov    s2, #0.5
        mov     w10, #0x13d6
        movk    w10, #0x3ed4, lsl #16
        cmp     w9, w10
        b.hi    3f
        mov     w10, #0x30ffffff
        cmp     w9, w10
        b.hi    2f
        mov     w10, #0x247fffff                // below 2^-54: itself
        cmp     w9, w10
        b.ls    9f
        fmul    s3, s0, s0                      // below 2^-29: x - x x / 2
        fmsub   s0, s3, s2, s0
9:      ret
2:      fmov    s4, s0                          // below 0.41: no reduction
        fmul    s3, s0, s2
        fmul    s3, s3, s0
        mov     w10, #0
        b       7f
3:      fadd    s6, s0, s1                      // u = 1 + x, and what the sum lost
        fmov    w11, s6
        lsr     w10, w11, #23
        sub     w10, w10, #127
        fsub    s3, s6, s1
        fsub    s3, s0, s3
        fsub    s4, s6, s0
        fsub    s4, s1, s4
        cmp     w10, #0
        fcsel   s5, s3, s4, le
        fdiv    s5, s5, s6
        and     w11, w11, #0x7fffff
        mov     w9, #0x04f6
        movk    w9, #0x35, lsl #16
        cmp     w11, w9
        b.hi    4f
        orr     w9, w11, #0x3f800000            // u's fraction below sqrt 2
        fmov    s4, w9
        fsub    s4, s4, s1
        b       5f
4:      add     w10, w10, #1                    // or half of it, and one more two
        orr     w9, w11, #0x3f000000
        fmov    s4, w9
        fsub    s4, s4, s1
        mov     w9, #0x800000
        sub     w11, w9, w11
        lsr     w11, w11, #2
5:      fmul    s3, s4, s2
        fmul    s3, s3, s4                      // hfsq
        cbnz    w11, 7f
        scvtf   s16, w10                        // |f| below 2^-20
        ldp     s17, s18, [x12]                 // ln 2, in two parts
        fmadd   s19, s16, s18, s5               // k ln2_lo + c
        fcmp    s4, #0.0
        b.ne    6f
        movi    d0, #0
        cbz     w10, 9b
        fmadd   s0, s16, s17, s19
        ret
6:      ldr     s20, [x12, #8]
        fmsub   s20, s4, s20, s1                // 1 - 2/3 f
        fmul    s20, s20, s3                    // R
        cbnz    w10, 61f
        fsub    s0, s4, s20
        ret
61:     fsub    s20, s20, s19
        fsub    s20, s20, s4
        fnmsub  s0, s16, s17, s20
        ret
7:      fmov    s6, #2.0                        // the polynomial in s = f / (2 + f)
        fadd    s6, s6, s4
        fdiv    s6, s4, s6
        fmul    s7, s6, s6                      // z
        ldp     s20, s21, [x12, #28]            // Lp6, Lp7
        fmadd   s20, s7, s21, s20
        ldr     s21, [x12, #24]
        fmadd   s20, s20, s7, s21
        ldr     s21, [x12, #20]
        fmadd   s20, s20, s7, s21
        ldr     s21, [x12, #16]
        fmadd   s20, s20, s7, s21
        ldr     s21, [x12, #12]
        fmadd   s20, s20, s7, s21
        ldr     s21, [x12, #8]
        fmadd   s20, s20, s7, s21
        fmadd   s20, s20, s7, s3
        fmul    s20, s6, s20                    // t
        cbnz    w10, 8f
        fsub    s3, s3, s20
        fsub    s0, s4, s3
        ret
8:      scvtf   s16, w10
        ldp     s17, s18, [x12]
        fmadd   s19, s16, s18, s5
        fadd    s19, s19, s20
        fsub    s3, s3, s19
        fsub    s3, s3, s4
        fnmsub  s0, s16, s17, s3
        ret

// ----------------------------------------------------------------------------
// void rope32(float *vec, const float *cs, u64 heads)
// ----------------------------------------------------------------------------
fn rope32
1:      mov     x11, #0
        add     x10, x0, #128
        add     x12, x1, #128
2:      ldr     q0, [x0, x11]
        ldr     q1, [x10, x11]
        ldr     q2, [x1, x11]
        ldr     q3, [x12, x11]
        fmul    v4.4s, v1.4s, v3.4s
        fneg    v4.4s, v4.4s
        fmla    v4.4s, v0.4s, v2.4s             // a cos - (b sin)
        fmul    v5.4s, v1.4s, v2.4s
        fmla    v5.4s, v0.4s, v3.4s             // a sin + (b cos)
        str     q4, [x0, x11]
        str     q5, [x10, x11]
        add     x11, x11, #16
        cmp     x11, #128
        b.lo    2b
        add     x0, x0, #1024
        subs    x2, x2, #1
        b.ne    1b
        ret

        .balign 4
k_isq:          .word   0x3db504f3              // 1 / sqrtf(128): 0x1.6a09e6p-4
// log1pf's: ln 2 in two parts; Lp1 to Lp7, of which the first is the 2/3 too.
k_lg:   .word   0x3f317180, 0x3717f7d1
        .word   0x3f2aaaab, 0x3ecccccd, 0x3e924925, 0x3e638e29, 0x3e3a3325, 0x3e1cd04f, 0x3e178897
