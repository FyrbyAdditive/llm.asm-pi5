// ============================================================================
// engine/q35q8.s -- Qwen3.5's weights as 8-bit rows, unsloth's Q8_0, times
// activation vectors quantised the same way; and a row of them as floats.
// Only in the images for Qwen3.5-0.8B on that file and on that publisher's
// 8-bit file with the head (MODEL=q35-0.8b-q8, q35-0.8b-mtp-q8;
// docs/DESIGN.md, D32), where engine/cpm5mm.s is in the other Qwen3.5
// images: every matrix of either file is such rows, the output layer and the
// head's too, so this is the image's one kind of row.
//
// A row is K int8 and then K/32 half-precision scales d, one for each 32
// weights (.asmbin v12, tools/q35_export.py): a weight is d x its value, and
// rows are K + K/16 bytes apart.
//
// The activation vector is quantised here (quant_x), a scale for each 32
// values. One on its own, which a decoded token is, lies in g_xt as its
// values in order, its scales as floats in g_xd. The others lie four
// vectors together: 128 bytes for each 32 values, a sixteen for each four
// values in their order, four bytes of each vector, so that a lane of a dot
// product is a vector; the scales of four f at g_xd + f K/2, a sixteen for
// each 32 values, a lane a vector.
//
// Exported (AAPCS64):
//   void  quant_x(const float *x, u64 v, u64 b0, u64 b1, u64 K, u64 n)
//                              the 256s b0 <= b < b1 of vector v, one of n
//   void  matmul8_range(const void *W, float *out, u64 K, u64 r0, u64 r1,
//                       u64 n, u64 stride)
//                              out[r] for r0 <= r < r1, for vectors
//                              0 .. n - 1; vector v's out is v * stride
//                              bytes after out
//   void  emb_row8(const void *row, float *out, u64 K)
//                              a row as floats: the embedding is the output
//                              layer
//   g_xt, g_xd                 as said
// K is a multiple of 256, K <= MAX_K.
//
// Numerics: llama.cpp's on a CPU with sdot for these rows (D32). The vector
// as its Q8_0: per 32, d = the largest size / 127; a value x (1 / d) rounded
// to the nearest whole number; d kept through half precision. Per 32 of a
// row, in order,
//   I = the sum of value x value                              exact
//   acc += float(I) x S, S = the row's d x the vector's       S rounded;
// fused, or the product rounded and then added: llama.cpp takes the vectors
// of a call four at a time and those left over alone, and rounds the
// product for the fours. A vector here is one or the other by where it was
// in the call (g_ctx's CTX_TURN_I and CTX_TURN_N, engine/q35.s), and a pass
// has its vectors of the first kind in fours from its first. A row's result
// does not depend on the rows it is taken with.
//
// Origin: rewritten from llama.cpp (MIT) ggml/src/ggml-cpu/arch/arm/repack.cpp
// (ggml_gemv_q8_0_4x4_q8_0, ggml_gemm_q8_0_4x4_q8_0,
// ggml_quantize_mat_q8_0_4x4) and ggml/src/ggml-quants.c (quantize_row_q8_0,
// dequantize_row_q8_0), whose sums these are, taken this tree's way: the
// rows as the file has them and not laid four side by side, four rows at a
// time on a batch's vectors in fours, a lane a vector, and four rows at a
// time on one vector, a lane a row. The frame is engine/cpm5mm.s's: the rows
// in chunks for a batch, the next chunk asked for while this one is used.
// See NOTICE.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "engine/constants.inc"

// CHUNK8: weights taken at a time for a batch, in whole fours of rows, four
// rows at least. SCR8: a chunk's rows' scales as floats, a sixteen for each
// 32 weights of four rows: no less than CHUNK8 / 8 and MAX_K / 2. PF8: how
// far ahead a row's bytes are asked for, for one vector. CHUNK8 and PF8 are
// the best of those timed on the Pi 5 with 8 GB (docs/RPI5.md, 24 Dec 2026;
// they were 16384 and 3072 as first written); the 16 GB board has timed
// neither.
        .equ    MAX_K, 3584                     // (its feed-forward)
        .equ    CHUNK8, 8192
        .equ    SCR8, 2048
        .equ    PF8, 3712

// q8blk: quantize_row_q8_0 of the 32 floats at x0, which moves past them:
// the values v0 and v4, a byte each, and the scale s19 as it comes back from
// half precision. s26 has 127 and s27 1. Uses v0-v7, v16-v23.
.macro  q8n a, b
        fmul    v\a\().4s, v\a\().4s, v18.s[0]
        fmul    v\b\().4s, v\b\().4s, v18.s[0]
        fcvtns  v\a\().4s, v\a\().4s
        fcvtns  v\b\().4s, v\b\().4s
        xtn     v\a\().4h, v\a\().4s
        xtn2    v\a\().8h, v\b\().4s
.endm
.macro  q8blk
        ldp     q0, q1, [x0]
        ldp     q2, q3, [x0, #32]
        ldp     q4, q5, [x0, #64]
        ldp     q6, q7, [x0, #96]
        add     x0, x0, #128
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
        b.eq    8f
        fdiv    s18, s27, s17
8:      fcvt    h19, s17
        fcvt    s19, h19
        q8n     0, 1
        q8n     2, 3
        q8n     4, 5
        q8n     6, 7
        xtn     v0.8b, v0.8h
        xtn2    v0.16b, v2.8h
        xtn     v4.8b, v4.8h
        xtn2    v4.16b, v6.8h
.endm

// row8 p, s: 32 weights of the row at \p, which moves past them, on the four
// vectors' 32 values v16 to v23: the four sums as floats in v\s. A sum
// starts at the bits of 1.5 x 2^23 (v7) and one fsub then leaves the float
// (it is less than 2^22 either way): an scvtf has one pipe on the
// Cortex-A76.
.macro  row8 p, s
        ldp     q5, q6, [\p], #32
        mov     v\s\().16b, v7.16b
        sdot    v\s\().4s, v16.16b, v5.4b[0]
        sdot    v\s\().4s, v17.16b, v5.4b[1]
        sdot    v\s\().4s, v18.16b, v5.4b[2]
        sdot    v\s\().4s, v19.16b, v5.4b[3]
        sdot    v\s\().4s, v20.16b, v6.4b[0]
        sdot    v\s\().4s, v21.16b, v6.4b[1]
        sdot    v\s\().4s, v22.16b, v6.4b[2]
        sdot    v\s\().4s, v23.16b, v6.4b[3]
        fsub    v\s\().4s, v\s\().4s, v7.4s
.endm

// row1 p, s: 32 weights of the row at \p on the one vector's 32 values v16
// and v17: four parts of the sum in v\s.
.macro  row1 p, s
        ldp     q5, q6, [\p], #32
        movi    v\s\().2d, #0
        sdot    v\s\().4s, v5.16b, v16.16b
        sdot    v\s\().4s, v6.16b, v17.16b
.endm

// four p, a, b, c: the rows after the one at \p, \p's bytes x27 on each; of
// fewer than four (x6 of them) the last again.
.macro  four p, a, b, c
        add     \a, \p, x27
        add     \b, \a, x27
        add     \c, \b, x27
        cmp     x6, #2
        csel    \a, \p, \a, lo
        csel    \b, \a, \b, ls
        cmp     x6, #4
        csel    \c, \b, \c, lo
.endm

        .text

// ----------------------------------------------------------------------------
// void quant_x(const float *x, u64 v, u64 b0, u64 b1, u64 K, u64 n)
// llama.cpp's quantize_row_q8_0, which its ggml_quantize_mat_q8_0_4x4 is for
// each of four. x15 is where the values go and x13 where the scale does.
// ----------------------------------------------------------------------------
fn quant_x
        subs    x10, x3, x2
        b.ls    9f
        lsl     x10, x10, #3                    // 32s
        add     x0, x0, x2, lsl #10
        adrl    x15, g_xt
        adrl    x13, g_xd
        mov     w9, #127
        scvtf   s26, w9
        fmov    s27, #1.0
        cmp     x5, #1
        b.ne    2f
        add     x15, x15, x2, lsl #8            // on its own
        add     x13, x13, x2, lsl #5
1:      q8blk
        stp     q0, q4, [x15], #32
        str     s19, [x13], #4
        subs    x10, x10, #1
        b.ne    1b
9:      ret
2:      lsr     x9, x1, #2                      // one of four: the four's sixteens,
        and     x11, x1, #3                     // and its lane
        mul     x9, x9, x4
        add     x15, x15, x9, lsl #2
        add     x15, x15, x2, lsl #10
        add     x15, x15, x11, lsl #2
        add     x13, x13, x9, lsr #1
        add     x13, x13, x2, lsl #7
        add     x13, x13, x11, lsl #2
        mov     x16, #16
3:      q8blk
        st1     {v0.s}[0], [x15], x16
        st1     {v0.s}[1], [x15], x16
        st1     {v0.s}[2], [x15], x16
        st1     {v0.s}[3], [x15], x16
        st1     {v4.s}[0], [x15], x16
        st1     {v4.s}[1], [x15], x16
        st1     {v4.s}[2], [x15], x16
        st1     {v4.s}[3], [x15], x16
        str     s19, [x13], #16
        subs    x10, x10, #1
        b.ne    3b
        ret

// ----------------------------------------------------------------------------
// void matmul8_range(const void *W, float *out, u64 K, u64 r0, u64 r1,
//                    u64 n, u64 stride)
// One vector takes the rows as they lie, four at a time, a lane a row: a
// 32's four sums are added in pairs to the lanes, and the four rows' scales
// go beside each other. More vectors take CHUNK8 weights' rows at a time:
// the chunk's scales are written to the stack as floats once, the four
// rows' beside each other, and the vectors go through the chunk four at a
// time, a lane a vector, while the next chunk's bytes are asked for, a
// share at each four rows. x29: how many of the pass's vectors llama.cpp
// would have taken in fours, a multiple of four; a four past them has the
// product fused into its sum, as one vector has.
// One vector is always fused: where a pass has one llama.cpp took it alone
// too, a decoded token, a call's one left over, and the call's last token
// after the last layer's attention, which is all it has from there on. (The
// head's rows, in the image with it, are no call of llama.cpp's.)
// x19 W, x20 out, x21 K, x22 first row of the chunk, x23 r1, x24 its end,
// x25 n, x26 stride, x27 a row's bytes, x28 rows in a chunk; in the chunk x7
// the four's first vector, x8 what is asked for next and x12 a share of it.
// ----------------------------------------------------------------------------
fn matmul8_range
        cmp     x3, x4
        b.hs    9f
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        mov     x23, x4
        mov     x25, x5
        mov     x26, x6
        add     x27, x21, x21, lsr #4
        cmp     x25, #1
        b.eq    6f
        adrl    x9, g_ctx
        ldp     x10, x11, [x9, #CTX_TURN_I]
        and     x29, x11, #~3                   // the call's fours, and this pass's
        subs    x29, x29, x10                   // of them
        csel    x29, x29, xzr, hi
        mov     x9, #CHUNK8
        udiv    x28, x9, x21
        and     x28, x28, #~3
        mov     x9, #4
        cmp     x28, x9
        csel    x28, x28, x9, hi
        add     x9, x25, #3                     // a four rows' share of the next
        lsr     x9, x9, #2                      // chunk: their bytes over the fours
        lsl     x12, x27, #2                    // of vectors, in whole 64s
        add     x12, x12, x9
        sub     x12, x12, #1
        udiv    x12, x12, x9
        add     x12, x12, #63
        and     x12, x12, #~63
        mov     w9, #0x4b400000                 // 1.5 x 2^23, as a float and as its bits
        dup     v7.4s, w9
        sub     sp, sp, #SCR8
1:      add     x24, x22, x28
        cmp     x24, x23
        csel    x24, x24, x23, lo
        madd    x0, x22, x27, x19               // the chunk's scales
        add     x0, x0, x21
        mov     x10, sp
        sub     x6, x24, x22
2:      four    x0, x1, x2, x3
        add     x4, x0, x21, lsr #4
3:      ldr     h0, [x0], #2
        ld1     {v0.h}[1], [x1], #2
        ld1     {v0.h}[2], [x2], #2
        ld1     {v0.h}[3], [x3], #2
        fcvtl   v0.4s, v0.4h
        str     q0, [x10], #16
        cmp     x0, x4
        b.lo    3b
        add     x0, x3, x21                     // (the fourth row's end, and the next's values)
        subs    x6, x6, #4
        b.hi    2b
        madd    x8, x24, x27, x19               // the next chunk
        mov     x7, #0
4:      mul     x9, x7, x21                     // the four's values and scales
        adrl    x10, g_xt
        add     x10, x10, x9
        adrl    x11, g_xd
        add     x11, x11, x9, lsr #3
        madd    x5, x7, x26, x20                // its first vector's out
        add     x5, x5, x22, lsl #2
        sub     x13, x25, x7                    // those of it that are there
        mov     x9, #4
        cmp     x13, x9
        csel    x13, x13, x9, lo
        cmp     x7, x29
        cset    x14, hs                         // fused
        madd    x0, x22, x27, x19
        mov     x15, sp
        sub     x6, x24, x22
5:      four    x0, x1, x2, x3
        add     x4, x0, x21
        mov     x16, x10
        mov     x17, x11
        movi    v0.2d, #0
        movi    v1.2d, #0
        movi    v2.2d, #0
        movi    v3.2d, #0
        add     x9, x8, x12                     // this four rows' share of the next chunk
50:     prfm    pldl2keep, [x8]
        add     x8, x8, #64
        cmp     x8, x9
        b.lo    50b
51:     ldp     q16, q17, [x16]
        ldp     q18, q19, [x16, #32]
        ldp     q20, q21, [x16, #64]
        ldp     q22, q23, [x16, #96]
        add     x16, x16, #128
        ldr     q24, [x17], #16                 // the vectors' scales
        ldr     q25, [x15], #16                 // the rows'
        row8    x0, 26
        row8    x1, 27
        row8    x2, 28
        row8    x3, 29
        fmul    v30.4s, v24.4s, v25.s[0]        // S
        fmul    v31.4s, v24.4s, v25.s[1]
        fmul    v4.4s, v24.4s, v25.s[2]
        fmul    v5.4s, v24.4s, v25.s[3]
        cbz     x14, 52f
        fmla    v0.4s, v26.4s, v30.4s
        fmla    v1.4s, v27.4s, v31.4s
        fmla    v2.4s, v28.4s, v4.4s
        fmla    v3.4s, v29.4s, v5.4s
        b       53f
52:     fmul    v26.4s, v26.4s, v30.4s
        fmul    v27.4s, v27.4s, v31.4s
        fmul    v28.4s, v28.4s, v4.4s
        fmul    v29.4s, v29.4s, v5.4s
        fadd    v0.4s, v0.4s, v26.4s
        fadd    v1.4s, v1.4s, v27.4s
        fadd    v2.4s, v2.4s, v28.4s
        fadd    v3.4s, v3.4s, v29.4s
53:     cmp     x0, x4
        b.lo    51b
        zip1    v4.4s, v0.4s, v2.4s             // a lane a vector to a lane a row
        zip1    v5.4s, v1.4s, v3.4s
        zip2    v6.4s, v0.4s, v2.4s
        zip2    v30.4s, v1.4s, v3.4s
        zip1    v16.4s, v4.4s, v5.4s
        zip2    v17.4s, v4.4s, v5.4s
        zip1    v18.4s, v6.4s, v30.4s
        zip2    v19.4s, v6.4s, v30.4s
        mov     x9, x5
        mov     x1, x13
54:     bl      put
        add     x9, x9, x26
        mov     v16.16b, v17.16b
        mov     v17.16b, v18.16b
        mov     v18.16b, v19.16b
        subs    x1, x1, #1
        b.ne    54b
        add     x5, x5, #16
        add     x0, x3, x21, lsr #4             // past the fourth row's scales
        subs    x6, x6, #4
        b.hi    5b
        add     x7, x7, #4
        cmp     x7, x25
        b.lo    4b
        mov     x22, x24
        cmp     x22, x23
        b.lo    1b
        add     sp, sp, #SCR8
7:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
9:      ret

6:      madd    x0, x22, x27, x19               // one vector: the rows as they lie
        add     x9, x20, x22, lsl #2
        sub     x6, x23, x22
60:     four    x0, x1, x2, x3
        add     x10, x0, x21                    // the rows' scales
        add     x11, x1, x21
        add     x12, x2, x21
        add     x13, x3, x21
        mov     x4, x10
        adrl    x16, g_xt
        adrl    x17, g_xd
        add     x8, x0, #PF8
        movi    v0.2d, #0
61:     ldp     q16, q17, [x16], #32
        row1    x0, 26
        row1    x1, 27
        row1    x2, 28
        row1    x3, 29
        addp    v26.4s, v26.4s, v27.4s
        addp    v28.4s, v28.4s, v29.4s
        addp    v26.4s, v26.4s, v28.4s          // a lane a row
        scvtf   v26.4s, v26.4s
        ldr     h4, [x10], #2
        ld1     {v4.h}[1], [x11], #2
        ld1     {v4.h}[2], [x12], #2
        ld1     {v4.h}[3], [x13], #2
        fcvtl   v4.4s, v4.4h
        ld1r    {v24.4s}, [x17], #4
        fmul    v4.4s, v4.4s, v24.4s            // S
        fmla    v0.4s, v26.4s, v4.4s
        prfm    pldl1keep, [x8]                 // 136 bytes of the four rows a turn
        prfm    pldl1keep, [x8, #64]
        prfm    pldl1keep, [x8, #128]
        add     x8, x8, #136
        cmp     x0, x4
        b.lo    61b
        mov     v16.16b, v0.16b
        bl      put
        add     x9, x9, #16
        mov     x0, x13                         // (the fourth row's end)
        subs    x6, x6, #4
        b.hi    60b
        b       7b

// put: v16's first x6 lanes, four at most, to x9 and on. Uses x4.
put:    cmp     x6, #4
        b.lo    1f
        str     q16, [x9]
        ret
1:      mov     x4, x9
        st1     {v16.s}[0], [x4], #4
        cmp     x6, #2
        b.lo    2f
        st1     {v16.s}[1], [x4], #4
        b.eq    2f
        st1     {v16.s}[2], [x4]
2:      ret

// ----------------------------------------------------------------------------
// void emb_row8(const void *row, float *out, u64 K)
// llama.cpp's dequantize_row_q8_0: a weight is its value as a float times d.
// ----------------------------------------------------------------------------
.macro  emb8 r
        sxtl    v2.8h, v\r\().8b
        sxtl2   v3.8h, v\r\().16b
        sxtl    v4.4s, v2.4h
        sxtl2   v5.4s, v2.8h
        sxtl    v6.4s, v3.4h
        sxtl2   v7.4s, v3.8h
        scvtf   v4.4s, v4.4s
        scvtf   v5.4s, v5.4s
        scvtf   v6.4s, v6.4s
        scvtf   v7.4s, v7.4s
        fmul    v4.4s, v4.4s, v0.s[0]
        fmul    v5.4s, v5.4s, v0.s[0]
        fmul    v6.4s, v6.4s, v0.s[0]
        fmul    v7.4s, v7.4s, v0.s[0]
        stp     q4, q5, [x1], #32
        stp     q6, q7, [x1], #32
.endm
fn emb_row8
        add     x9, x0, x2                      // its scales
        mov     x10, x9
1:      ldr     h0, [x9], #2
        fcvt    s0, h0
        ldp     q16, q17, [x0], #32
        emb8    16
        emb8    17
        cmp     x0, x10
        b.lo    1b
        ret

        .bss
        .balign 131072
        .space  0x840
        .global g_xt
g_xt:   .space  MAX_K * BATCH
        .global g_xd
g_xd:   .space  MAX_K / 2 * (BATCH / 4)
