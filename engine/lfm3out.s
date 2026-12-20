// ============================================================================
// engine/lfm3out.s -- LFM3's embedding, which is also its output layer: the
// vendor's Q6_K rows, read as llama.cpp's CPU code reads them (docs/DESIGN.md,
// D26). Only in the image for LFM3-1.7B.
//
// A row is K bytes, each a weight's 6-bit value less 32, then K/16 bytes, the
// scale sc of each sixteen, then K/256 half-precision floats, the scale d of
// each 256: a weight is d x sc x (q - 32), and rows are K + K/16 + K/128
// bytes apart (.asmbin v7, tools/lfm3_export.py). The values lie in the order
// the output layer takes them, 64 bytes for each four sixteens: byte
// 16i + 4l + t, each of i, l and t 0 to 3, is weight 4i + t of sixteen l, so
// that each lane of a dot product is one sixteen.
//
// Exported (AAPCS64):
//   void emb_row(const void *row, float *out, u64 K)
//                  the row as floats: (d x sc) x (q - 32)
//   void out_quant(const float *x, u64 K)
//                  x as the output layer takes it, into g_x8: per 256 a scale
//                  d = 1 / iscale, iscale = -127 / the value largest in size
//                  (the first of them), and values round(iscale x), 127 at
//                  most, in the rows' order. The product is rounded once, to
//                  the whole number: llama.cpp's is fused into the add that
//                  rounds it, as GCC compiles it
//   void out_range(const void *E, float *out, u64 r0, u64 r1)
//                  out[r] = row r . g_x8 for r0 <= r < r1, of the rows at E,
//                  g_ctx's dim long: per 256 the integer sum of sc x (the sum
//                  over a sixteen of (q - 32) x value), made a float, times
//                  (d x the vector's d), added to the row's sum in one fused
//                  step, the 256s in order
//   void out_list(const void *E, float *out, const u32 *list, u64 c0, u64 c1)
//                  the same for rows list[c0] to list[c1 - 1]
//   void out_floats(float *dst, u64 K)
//                  g_x8 as floats, value x scale, in the rows' order
//   void out_gain(float *dst, const float *gain, u64 K)
//                  a vector of K in the rows' order
// The last three are for engine/head2.s, which finds a greedy pick's few rows.
//
// Origin: rewritten from llama.cpp (MIT) ggml/src/ggml-quants.c
// (dequantize_row_q6_K, quantize_row_q8_K_ref) and ggml/src/ggml-cpu/arch/arm/
// quants.c (ggml_vec_dot_q6_K_q8_K), whose sums these are, taken another way.
// See NOTICE.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "engine/constants.inc"

        .equ    MAX_K, 16384

        .text

// ----------------------------------------------------------------------------
// void emb_row(const void *row, float *out, u64 K)
// ----------------------------------------------------------------------------
fn emb_row
        add     x9, x0, x2                      // sc
        add     x10, x9, x2, lsr #4             // d
        mov     x11, x9
1:      ldr     h0, [x10], #2
        fcvt    s0, h0
        mov     x12, #4                         // a 256: four 64s
2:      ldr     s1, [x9], #4
        sxtl    v1.8h, v1.8b
        sxtl    v1.4s, v1.4h
        scvtf   v1.4s, v1.4s
        fmul    v1.4s, v1.4s, v0.s[0]           // d sc, of the four sixteens
        mov     x13, #0
3:      ldr     q2, [x0], #16
        sxtl    v3.8h, v2.8b
        sxtl2   v4.8h, v2.16b
        sxtl    v5.4s, v3.4h
        sxtl2   v6.4s, v3.8h
        sxtl    v7.4s, v4.4h
        sxtl2   v16.4s, v4.8h
        scvtf   v5.4s, v5.4s
        scvtf   v6.4s, v6.4s
        scvtf   v7.4s, v7.4s
        scvtf   v16.4s, v16.4s
        fmul    v5.4s, v5.4s, v1.s[0]
        fmul    v6.4s, v6.4s, v1.s[1]
        fmul    v7.4s, v7.4s, v1.s[2]
        fmul    v16.4s, v16.4s, v1.s[3]
        add     x14, x1, x13
        str     q5, [x14]
        str     q6, [x14, #64]
        str     q7, [x14, #128]
        str     q16, [x14, #192]
        add     x13, x13, #16
        cmp     x13, #64
        b.lo    3b
        add     x1, x1, #256
        subs    x12, x12, #1
        b.ne    2b
        cmp     x0, x11
        b.lo    1b
        ret

// ----------------------------------------------------------------------------
// void out_quant(const float *x, u64 K)
// ----------------------------------------------------------------------------
fn out_quant
        adrl    x9, g_x8
        movi    v6.4s, #0x4b, lsl #24           // 1.5 x 2^23
        mov     w12, #0x40
        ins     v6.b[2], w12
        dup     v6.4s, v6.s[0]
        add     x10, x9, x1                     // the scales
        add     x11, x0, x1, lsl #2
1:      movi    v0.2d, #0
        mov     x12, #0
2:      ldr     q1, [x0, x12]
        fabs    v1.4s, v1.4s
        fmaxnm  v0.4s, v0.4s, v1.4s
        add     x12, x12, #16
        cmp     x12, #1024
        b.lo    2b
        fmaxnmv s0, v0.4s
        movi    d3, #0
        movi    d4, #0
        fcmp    s0, #0.0
        b.eq    4f
        mov     x12, #0
3:      ldr     s1, [x0, x12]                   // the first that large
        fabs    s2, s1
        add     x12, x12, #4
        fcmp    s2, s0
        b.ne    3b
        mov     w13, #-127
        scvtf   s4, w13
        fdiv    s4, s4, s1                      // iscale
        fmov    s3, #1.0
        fdiv    s3, s3, s4
4:      str     s3, [x10], #4
        mov     x12, #4                         // four 64s
5:      mov     x13, #0                         // sixteen l, its four i
6:      ldp     q0, q1, [x0], #32
        ldp     q2, q5, [x0], #32
        mov     v16.16b, v6.16b                 // the product is not rounded by
        mov     v17.16b, v6.16b                 // itself: it is added, fused, to
        mov     v18.16b, v6.16b                 // 1.5 x 2^23, whose sum has no
        mov     v19.16b, v6.16b                 // fraction bits
        fmla    v16.4s, v0.4s, v4.s[0]
        fmla    v17.4s, v1.4s, v4.s[0]
        fmla    v18.4s, v2.4s, v4.s[0]
        fmla    v19.4s, v5.4s, v4.s[0]
        fsub    v0.4s, v16.4s, v6.4s
        fsub    v1.4s, v17.4s, v6.4s
        fsub    v2.4s, v18.4s, v6.4s
        fsub    v5.4s, v19.4s, v6.4s
        fcvtzs  v0.4s, v0.4s
        fcvtzs  v1.4s, v1.4s
        fcvtzs  v2.4s, v2.4s
        fcvtzs  v5.4s, v5.4s
        sqxtn   v0.4h, v0.4s
        sqxtn   v1.4h, v1.4s
        sqxtn   v2.4h, v2.4s
        sqxtn   v5.4h, v5.4s
        sqxtn   v0.8b, v0.8h
        sqxtn   v1.8b, v1.8h
        sqxtn   v2.8b, v2.8h
        sqxtn   v5.8b, v5.8h
        add     x14, x9, x13
        str     s0, [x14]
        str     s1, [x14, #16]
        str     s2, [x14, #32]
        str     s5, [x14, #48]
        add     x13, x13, #4
        cmp     x13, #16
        b.lo    6b
        add     x9, x9, #64
        subs    x12, x12, #1
        b.ne    5b
        cmp     x0, x11
        b.lo    1b
        ret

// o64 off: 64 weights of the row (x4, its sc x5) times the vector's (x7), each
// sixteen's sum times its sc, added to v1.
.macro  o64 off
        ldp     q4, q5, [x4, #\off]
        ldp     q6, q7, [x4, #\off + 32]
        ldp     q16, q17, [x7, #\off]
        ldp     q18, q19, [x7, #\off + 32]
        movi    v2.2d, #0
        sdot    v2.4s, v4.16b, v16.16b
        sdot    v2.4s, v5.16b, v17.16b
        sdot    v2.4s, v6.16b, v18.16b
        sdot    v2.4s, v7.16b, v19.16b
        ldr     s3, [x5, #\off / 16]
        sxtl    v3.8h, v3.8b
        sxtl    v3.4s, v3.4h
        mla     v1.4s, v2.4s, v3.4s
.endm
// row: the row at x4 times g_x8 (x14), K x11. s0 = the logit, x6 = the row
// after it. Uses x5, x7, x13, x15, v1-v7, v16-v19.
row:    add     x5, x4, x11                     // its sc
        add     x6, x5, x11, lsr #4             // its d
        mov     x7, x14
        add     x15, x14, x11                   // the vector's d
        lsr     x13, x11, #8                    // 256s
        movi    d0, #0
2:      movi    v1.2d, #0
        o64     0
        o64     64
        o64     128
        o64     192
        addv    s1, v1.4s
        scvtf   s1, s1
        ldr     h2, [x6], #2
        fcvt    s2, h2
        ldr     s3, [x15], #4
        fmul    s2, s2, s3
        fmadd   s0, s2, s1, s0
        add     x4, x4, #256
        add     x5, x5, #16
        add     x7, x7, #256
        subs    x13, x13, #1
        b.ne    2b
        ret

// ----------------------------------------------------------------------------
// void out_range(const void *E, float *out, u64 r0, u64 r1)
// Rows are independent: any split of the rows into ranges gives the same
// bytes.
// ----------------------------------------------------------------------------
fn out_range
        cmp     x2, x3
        b.hs    9f
        mov     x17, x30
        adrl    x9, g_ctx
        ldr     x11, [x9, #CTX_DIM]
        add     x12, x11, x11, lsr #4
        add     x12, x12, x11, lsr #7           // bytes between rows
        madd    x4, x2, x12, x0
        add     x0, x1, x2, lsl #2
        sub     x2, x3, x2
        adrl    x14, g_x8
1:      bl      row
        str     s0, [x0], #4
        mov     x4, x6
        subs    x2, x2, #1
        b.ne    1b
        ret     x17
9:      ret

// ----------------------------------------------------------------------------
// void out_list(const void *E, float *out, const u32 *list, u64 c0, u64 c1)
// ----------------------------------------------------------------------------
fn out_list
        cmp     x3, x4
        b.hs    9f
        mov     x17, x30
        adrl    x9, g_ctx
        ldr     x11, [x9, #CTX_DIM]
        add     x12, x11, x11, lsr #4
        add     x12, x12, x11, lsr #7
        adrl    x14, g_x8
        mov     x8, x0
        mov     x10, x4
1:      ldr     w16, [x2, x3, lsl #2]
        madd    x4, x16, x12, x8
        bl      row
        str     s0, [x1, x16, lsl #2]
        add     x3, x3, #1
        cmp     x3, x10
        b.lo    1b
        ret     x17
9:      ret

// ----------------------------------------------------------------------------
// void out_floats(float *dst, u64 K)
// ----------------------------------------------------------------------------
fn out_floats
        adrl    x9, g_x8
        add     x10, x9, x1
1:      ld1r    {v4.4s}, [x10], #4
        mov     x11, #256
2:      ldr     q0, [x9], #16
        sxtl    v1.8h, v0.8b
        sxtl2   v2.8h, v0.16b
        sxtl    v3.4s, v1.4h
        sxtl2   v1.4s, v1.8h
        sxtl    v5.4s, v2.4h
        sxtl2   v2.4s, v2.8h
        .irp    r, 3, 1, 5, 2
        scvtf   v\r\().4s, v\r\().4s
        fmul    v\r\().4s, v\r\().4s, v4.4s
        .endr
        stp     q3, q1, [x0], #32
        stp     q5, q2, [x0], #32
        subs    x11, x11, #16
        b.ne    2b
        subs    x1, x1, #256
        b.ne    1b
        ret

// ----------------------------------------------------------------------------
// void out_gain(float *dst, const float *gain, u64 K)
// ----------------------------------------------------------------------------
fn out_gain
1:      mov     x9, #0                          // i
2:      mov     x10, #0                         // l
3:      add     x11, x9, x10, lsl #2
        ldr     q0, [x1, x11, lsl #4]           // weights 4 i to 4 i + 3 of sixteen l
        add     x11, x10, x9, lsl #2
        str     q0, [x0, x11, lsl #4]
        add     x10, x10, #1
        cmp     x10, #4
        b.lo    3b
        add     x9, x9, #1
        cmp     x9, #4
        b.lo    2b
        add     x0, x0, #256
        add     x1, x1, #256
        subs    x2, x2, #64
        b.ne    1b
        ret

        .bss
        .balign 64
        .global g_x8
g_x8:   .space  MAX_K + MAX_K / 64
