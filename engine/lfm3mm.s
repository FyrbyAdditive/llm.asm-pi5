// ============================================================================
// engine/lfm3mm.s -- LFM3's 4-bit weights times quantised activation vectors.
// Only in the image for LFM3-1.7B (MODEL=lfm3; docs/DESIGN.md, D22 and D23),
// where engine/matmul4.s is in Qwen3-1.7B's, with that file's export. The
// output layer is engine/lfm3out.s's.
//
// A weight row is K/2 bytes of 4-bit codes and then K/32 scales, fp16, one
// for each sub-block of 32 weights, so rows are K/2 + K/16 bytes apart
// (.asmbin v7, tools/lfm3_export.py). A weight is its sub-block's scale times
// (code - 8). The codes lie in the order this kernel takes them, 64 bytes for
// each four sub-blocks: byte 16i + 4l + t, each of i, l and t 0 to 3, holds
// weight 8i + t of sub-block l in its low half, the code as it is, and weight
// 8i + 4 + t of that sub-block in its high half, the code with its top bit
// the other way: code - 8 as a signed number of four bits.
//
// The activation vector is quantised here (quant_x) into g_xt. One on its
// own, which a decoded token is and the last of a batch one more than fours,
// lies in the same order: 144 bytes for each four sub-blocks, eight sixteens
// and then the four scales, sixteen m holding values 4m to 4m + 3 of each of
// the four sub-blocks in turn. So a byte's low half meets sixteen 2i, its
// high half sixteen 2i + 1, and each lane of a dot product is one sub-block.
// The others lie four vectors together, where the first of them would: a
// sixteen for each four values in their order, four bytes of each vector, so
// that a lane is a vector. The scales lie a second time in g_xs, sub-block
// b's for vector v at [b][v], for every vector.
//
// Exported (AAPCS64):
//   void  quant_x(const float *x, u64 v, u64 b0, u64 b1, u64 K, u64 n)
//                              sub-blocks b0 <= b < b1 of vector v, one of
//                              n, into g_xt and g_xs
//   void  matmul4_range(const void *W, float *out, u64 K, u64 r0, u64 r1,
//                       u64 n, u64 stride)
//                              out[r] for r0 <= r < r1, for vectors 0 .. n - 1;
//                              vector v's out is v * stride bytes after out
//   g_xt                       per vector K + K/8 bytes, as said; four
//                              together 4 K at the first one's place
// K is a multiple of 256, K <= MAX_K.
//
// Numerics: llama.cpp's for Q4_0 rows on a CPU (D26): the vector quantised
// as its Q8_0 (quant_x below), and per sub-block j, in order,
//   I_j = the sum of (code - 8) x value over its 32 weights    an integer
//   S_j = d_j xs_j                                             one product, rounded
//   acc += float(I_j) S_j                                      fused
// one running sum a row. |I_j| <= 32 x 8 x 127, so the sum and its float are
// exact, and every path here gives the same bits: one vector on the rows as
// they lie, and four or one on an opened chunk. Four go with a vector in each
// lane of the sum and of the running sum; one keeps a lane a sub-block and
// adds the lanes in turn.
// On the rows as they lie the sum is taken without opening a code: the low
// halves are the codes, so their sum starts at -8 times the sum of the values
// they meet, once a call for each four sub-blocks; a byte without its low
// half is 16 (code - 8), so the high halves' sum is 16 times too large, and
// is a multiple of 16 that one shift puts right.
//
// Origin: the sums are llama.cpp's (MIT; ggml/src/ggml-cpu/arch/arm/quants.c
// quantize_row_q8_0 and repack.cpp ggml_gemv_q4_0_4x4_q8_0), taken this
// tree's way. The frame is engine/matmul4.s's: the rows in chunks for a
// batch, a chunk opened once on the stack for every vector, and the next
// chunk asked for while this one is used. See NOTICE.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "engine/constants.inc"

        .equ    MAX_K, 16384
        .equ    CHUNK4, 16384                   // weights opened at a time for a batch; no
        .equ    SMALL4, 6                       // less than MAX_K. Two rows at a time for
        .equ    XS_ROW, BATCH * 4               // SMALL4 vectors or fewer. g_xs: a
        .equ    SCR4, CHUNK4 + CHUNK4 / 4       // sub-block's scales. On the stack a chunk
                                                // is CHUNK4 + CHUNK4 / 8 bytes
        .ifdef  RAM8                            // one vector asks for a row's bytes this
        .equ    PF4, 4096                       // far on: what each board writes a reply
        .else                                   // fastest with (docs/RPI5.md, 18 and 19
        .equ    PF4, 3072                       // Dec 2026)
        .endif
        .equ    PF4D, 3072                      // two to four vectors, two rows at a time:
                                                // this far on either board (25 Dec 2026)

// A batch, on the chunk open4 left on the stack. rows4x4 and rows4x1: out
// x1 [r] for rows x3 <= r < x4 of the chunk, of which x3 is the first; K x2;
// a vector's out is x26 bytes after the one before's. At each row they
// prefetch the x29 bytes at x8 into the L2 cache and move x8 past them
// (matmul4_range).
//
// rows4x4: the four vectors from x7, a multiple of four, of which the first
// x13 are there, two at least. They lie in g_xt a sixteen for each four
// values, a lane a vector (quant_x), and their scales in g_xs. A sixteen of
// the chunk is four weights of each of the four sub-blocks, so the dot
// product by element l is sub-block l's for the four vectors at once, a lane
// a vector, and the running sum is one fmla a sub-block for the four. A
// sub-block's sum starts at the bits of 2^23 + 2^15 and one fsub then leaves
// the float (the sum is less than 2^15 either way): an scvtf has one pipe on
// the Cortex-A76. Two rows go at a time, this one and the next (a last odd
// row with itself), each sixteen of values read once for both: the loads
// are what holds this loop up there (docs/RPI5.md, 20 Dec 2026).
// Sums v10-v13 and v24-v27, running sums v0 and v1, the rows' scales v28 and
// v29, the vectors' v16-v19.
// Uses x0, x3-x7, x9-x12, x14-x17, v0-v7, v10-v13, v16-v30; x8 as said.
.macro  step4 t
        ldr     q5, [x3, #16 * \t]
        ldr     q6, [x11, #16 * \t]
        ldr     q20, [x10, #16 * \t]
        ldr     q21, [x10, #16 * \t + 128]
        ldr     q22, [x10, #16 * \t + 256]
        ldr     q23, [x10, #16 * \t + 384]
        sdot    v10.4s, v20.16b, v5.4b[0]
        sdot    v11.4s, v21.16b, v5.4b[1]
        sdot    v12.4s, v22.16b, v5.4b[2]
        sdot    v13.4s, v23.16b, v5.4b[3]
        sdot    v24.4s, v20.16b, v6.4b[0]
        sdot    v25.4s, v21.16b, v6.4b[1]
        sdot    v26.4s, v22.16b, v6.4b[2]
        sdot    v27.4s, v23.16b, v6.4b[3]
.endm
// chain4 acc, d, a, b, c, e: the four sub-blocks' sums a, b, c, e, their
// scales the row's d by the vectors' v16-v19, onto the running sum, in order.
.macro  chain4 acc, d, a, b, c, e
        fmul    v2.4s, v16.4s, v\d\().s[0]      // S = d xs
        fmul    v3.4s, v17.4s, v\d\().s[1]
        fmul    v4.4s, v18.4s, v\d\().s[2]
        fmul    v30.4s, v19.4s, v\d\().s[3]
        fsub    v\a\().4s, v\a\().4s, v7.4s
        fsub    v\b\().4s, v\b\().4s, v7.4s
        fsub    v\c\().4s, v\c\().4s, v7.4s
        fsub    v\e\().4s, v\e\().4s, v7.4s
        fmla    v\acc\().4s, v\a\().4s, v2.4s
        fmla    v\acc\().4s, v\b\().4s, v3.4s
        fmla    v\acc\().4s, v\c\().4s, v4.4s
        fmla    v\acc\().4s, v\e\().4s, v30.4s
.endm
// out4 acc: the running sum's first x13 lanes to x5 and on, x26 apart.
.macro  out4 acc
        st1     {v\acc\().s}[0], [x5], x26
        st1     {v\acc\().s}[1], [x5], x26
        cmp     x13, #3
        b.lo    7f
        st1     {v\acc\().s}[2], [x5], x26
        b.eq    7f
        st1     {v\acc\().s}[3], [x5]
7:
.endm
// pf4: this row's share of the next chunk.
.macro  pf4
        mov     x4, x8
        add     x8, x8, x29
4:      prfm    pldl2keep, [x4]
        add     x4, x4, #64
        cmp     x4, x8
        b.lo    4b
.endm

        .text

// ----------------------------------------------------------------------------
// void quant_x(const float *x, u64 v, u64 b0, u64 b1, u64 K, u64 n)
// llama.cpp's quantize_row_q8_0: per sub-block of 32, d = max|x| / 127, a
// value is round(x (1 / d)), to even, and the scale the kernel takes is d as
// a half-precision float. x15 is where the sub-block's first four values go,
// the next four 16 bytes on; x16 the sub-block, x14 its scale in g_xs. x12 is
// 124 for a vector on its own, whose sub-block ends 124 bytes before the
// next one's place, and 0 for one of four, whose next sub-block
// is where this one ends; x11 the 128 that one on its own goes on after its
// fourth sub-block, past the four's scales.
// ----------------------------------------------------------------------------
fn quant_x
        adrl    x15, g_xt
        add     x9, x4, x4, lsr #3
        sub     x10, x5, #1                     // on its own: the last of a count
        cmp     x1, x10                         // that is one more than fours
        and     x10, x5, #3
        ccmp    x10, #1, #0, eq
        b.eq    6f
        and     x10, x1, #~3                    // one of four: the four's sixteens,
        madd    x15, x10, x9, x15               // 128 bytes a sub-block, and its
        add     x15, x15, x2, lsl #7            // lane
        and     x10, x1, #3
        add     x15, x15, x10, lsl #2
        mov     x12, #0
        mov     x11, #0
        b       7f
6:      madd    x15, x1, x9, x15
        lsr     x16, x2, #2
        mov     x17, #144
        madd    x15, x16, x17, x15
        and     x16, x2, #3
        add     x15, x15, x16, lsl #2
        mov     x12, #124
        mov     x11, #128
7:      mov     x16, x2
        adrl    x14, g_xs
        mov     x9, #XS_ROW
        madd    x14, x2, x9, x14
        add     x14, x14, x1, lsl #2
        add     x0, x0, x2, lsl #7
        mov     w9, #127
        scvtf   s26, w9
        fmov    s27, #1.0
        subs    x10, x3, x2
        b.ls    4f
1:      ldp     q0, q1, [x0]
        ldp     q2, q3, [x0, #32]
        ldp     q4, q5, [x0, #64]
        ldp     q6, q7, [x0, #96]
        .irp    r, 0, 1, 2, 3, 4, 5, 6, 7
        fabs    v\r\().4s, v\r\().4s
        .endr
        fmaxnm  v0.4s, v0.4s, v1.4s
        fmaxnm  v2.4s, v2.4s, v3.4s
        fmaxnm  v4.4s, v4.4s, v5.4s
        fmaxnm  v6.4s, v6.4s, v7.4s
        fmaxnm  v0.4s, v0.4s, v2.4s
        fmaxnm  v4.4s, v4.4s, v6.4s
        fmaxnm  v0.4s, v0.4s, v4.4s
        fmaxnmv s0, v0.4s
        fdiv    s1, s0, s26                     // d
        movi    d30, #0
        fcmp    s1, #0.0
        b.eq    2f
        fdiv    s30, s27, s1                    // 1 / d
2:      fcvt    h2, s1
        fcvt    s2, h2
        str     s2, [x14]
        add     x14, x14, #XS_ROW
        cbz     x12, 2f
        str     s2, [x15, #128]
2:      mov     w13, #8
3:      ldr     q0, [x0], #16
        fmul    v0.4s, v0.4s, v30.s[0]
        fcvtns  v1.4s, v0.4s
        sqxtn   v1.4h, v1.4s
        sqxtn   v1.8b, v1.8h
        str     s1, [x15], #16
        subs    w13, w13, #1
        b.ne    3b
        sub     x15, x15, x12                   // the next sub-block's place
        add     x16, x16, #1
        tst     x16, #3
        b.ne    5f
        add     x15, x15, x11                   // and past the four's scales
5:      subs    x10, x10, #1
        b.ne    1b
4:      ret

// ----------------------------------------------------------------------------
// void matmul4_range(const void *W, float *out, u64 K, u64 r0, u64 r1,
//                    u64 n, u64 stride)
// Reads g_xt. Rows are independent: any split of [0, M) into ranges
// gives the same bytes.
//
// One vector, which is what a decoded token is, takes each row as it lies
// (rows4), and so do two to four, a decoded token with its guesses, two rows
// at a time (rows4d). A batch of more takes the rows a chunk at a time,
// CHUNK4 weights, or two rows for SMALL4 vectors or fewer: open4 writes the
// chunk to the stack, once, and the vectors go through that from the cache
// four at a time (two or three left over as four; rows4x4), and one left
// over on its own (rows4x1). While a chunk is used the next is asked for:
// each call, at each of its rows, prefetches its share of the next chunk's
// bytes into the L2 cache, so open4 does not wait for memory. That runs past
// the range's last row at the end; a prefetch of what is not there does
// nothing.
// x19 W, x20 out, x21 K, x22 first row of the chunk, x23 r1, x24 its end,
// x25 n, x26 stride, x27 vector, x28 rows in a chunk, x29 the bytes of the
// next chunk a call asks for at each row, x8 where that has got to.
// ----------------------------------------------------------------------------
fn matmul4_range
        stp     x29, x30, [sp, #-128]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        stp     d10, d11, [sp, #96]
        stp     d12, d13, [sp, #112]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        mov     x23, x4
        mov     x25, x5
        mov     x26, x6
        cmp     x22, x23
        b.hs    5f
        cmp     x25, #4
        b.ls    6f
        mov     x9, #CHUNK4
        udiv    x28, x9, x21                    // rows in a chunk, and two for a
        cmp     x25, #SMALL4                    // few vectors
        mov     x9, #2
        csel    x28, x28, x9, hi
        lsr     x9, x21, #1
        add     x9, x9, x21, lsr #4
        add     x10, x25, #3                    // the calls a chunk gets, one for
        lsr     x10, x10, #2                    // each four begun; a call's share at
        udiv    x29, x9, x10                    // each row, and one more so that
                                                // nothing is left over
        add     x29, x29, #1
        sub     sp, sp, #SCR4
1:      add     x24, x22, x28
        cmp     x24, x23
        csel    x24, x24, x23, lo
        lsr     x9, x21, #1
        add     x9, x9, x21, lsr #4
        madd    x0, x22, x9, x19
        sub     x1, x24, x22
        mov     x2, x21
        bl      open4
        mov     x8, x0                          // the next chunk's first row
        mov     x27, #0
3:      madd    x1, x27, x26, x20
        mov     x2, x21
        mov     x3, x22
        mov     x4, x24
        mov     x7, x27
        sub     x13, x25, x27                   // vectors left: four of them, or
        cmp     x13, #1                         // the two or three there are as
        b.eq    32f                             // four; one on its own
        mov     x9, #4
        cmp     x13, x9
        csel    x13, x13, x9, lo
        bl      rows4x4
        b       34f
32:     bl      rows4x1
34:     add     x27, x27, #4
        cmp     x27, x25
        b.lo    3b
        mov     x22, x24
        cmp     x22, x23
        b.lo    1b
        add     sp, sp, #SCR4
5:      ldp     d12, d13, [sp, #112]
        ldp     d10, d11, [sp, #96]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #128
        ret
6:      mov     x0, x19                         // four vectors or fewer: the rows as
        mov     x1, x20                         // they lie
        mov     x2, x21
        mov     x3, x22
        mov     x4, x23
        mov     x13, x25
        cmp     x25, #1
        b.eq    7f
        bl      rows4d
        b       5b
7:      bl      rows4
        b       5b

// rows4d: out x1 [r] = row r of W x0 . each of vectors 0 to x13 - 1, two to
// four, for x3 <= r < x4; K x2; a vector's out x26 bytes after the one
// before's. The vectors lie as four together (quant_x), a lane a vector, and
// the rows are taken as they lie, two at a time as rows4x4 takes them: a
// sixteen of the file has four sub-blocks' codes in its bytes' low halves
// and four more of each in their high halves, so its low halves by element l
// are sub-block l's against one sixteen of values and its high halves,
// shifted down, against the next. A low half is the code and not code - 8:
// a sub-block's sum starts 8 times the sum of the values they meet lower,
// once a call (the stack), with the bits of 2^23 + 2^15 that rows4x4 starts
// from. x12 and x9 the rows, x15 and x16 their scales, x3 the values, x17
// where the sums start, x4 the vectors' scales.
// Uses x0, x3-x6, x9-x12, x14-x17, v0-v7, v10-v13, v16-v31.
.macro  stepd i
        ldr     q5, [x12, #16 * \i]
        ldr     q6, [x9, #16 * \i]
        and     v2.16b, v5.16b, v31.16b
        and     v3.16b, v6.16b, v31.16b
        sshr    v5.16b, v5.16b, #4
        sshr    v6.16b, v6.16b, #4
        ldr     q20, [x3, #32 * \i]
        ldr     q21, [x3, #32 * \i + 128]
        ldr     q22, [x3, #32 * \i + 256]
        ldr     q23, [x3, #32 * \i + 384]
        sdot    v10.4s, v20.16b, v2.4b[0]
        sdot    v11.4s, v21.16b, v2.4b[1]
        sdot    v12.4s, v22.16b, v2.4b[2]
        sdot    v13.4s, v23.16b, v2.4b[3]
        sdot    v24.4s, v20.16b, v3.4b[0]
        sdot    v25.4s, v21.16b, v3.4b[1]
        sdot    v26.4s, v22.16b, v3.4b[2]
        sdot    v27.4s, v23.16b, v3.4b[3]
        ldr     q20, [x3, #32 * \i + 16]
        ldr     q21, [x3, #32 * \i + 144]
        ldr     q22, [x3, #32 * \i + 272]
        ldr     q23, [x3, #32 * \i + 400]
        sdot    v10.4s, v20.16b, v5.4b[0]
        sdot    v11.4s, v21.16b, v5.4b[1]
        sdot    v12.4s, v22.16b, v5.4b[2]
        sdot    v13.4s, v23.16b, v5.4b[3]
        sdot    v24.4s, v20.16b, v6.4b[0]
        sdot    v25.4s, v21.16b, v6.4b[1]
        sdot    v26.4s, v22.16b, v6.4b[2]
        sdot    v27.4s, v23.16b, v6.4b[3]
.endm
rows4d: sub     x6, x4, x3                      // rows to do
        add     x1, x1, x3, lsl #2
        lsr     x10, x2, #1
        add     x11, x10, x2, lsr #4            // bytes between rows
        madd    x12, x3, x11, x0                // the first row
        sub     sp, sp, #MAX_K / 2
        adr     x9, k_magic
        ldr     q7, [x9]
        movi    v31.16b, #0xf8                  // -8
        adrl    x3, g_xt
        mov     x17, sp
        add     x14, x17, x2, lsr #1
1:      ldr     q4, [x3]                        // the sixteens the low halves meet
        ldr     q5, [x3, #32]
        ldr     q6, [x3, #64]
        ldr     q16, [x3, #96]
        mov     v2.16b, v7.16b
        sdot    v2.4s, v4.16b, v31.16b
        sdot    v2.4s, v5.16b, v31.16b
        sdot    v2.4s, v6.16b, v31.16b
        sdot    v2.4s, v16.16b, v31.16b
        str     q2, [x17], #16
        add     x3, x3, #128
        cmp     x17, x14
        b.lo    1b
        movi    v31.16b, #0x0f
1:      add     x9, x12, x11                    // the second row, or the first again
        cmp     x6, #1
        csel    x9, x12, x9, eq
        add     x15, x12, x10                   // the rows' scales
        add     x16, x9, x10
        mov     x14, x15
        adrl    x3, g_xt
        adrl    x4, g_xs
        mov     x17, sp
        movi    v0.2d, #0
        movi    v1.2d, #0
2:      prfm    pldl2keep, [x12, #PF4D]
        prfm    pldl2keep, [x9, #PF4D]
        ldr     d28, [x15], #8                  // four sub-blocks: 128 weights of
        ldr     d29, [x16], #8                  // each row
        ldr     q10, [x17]
        ldr     q11, [x17, #16]
        ldr     q12, [x17, #32]
        ldr     q13, [x17, #48]
        add     x17, x17, #64
        fcvtl   v28.4s, v28.4h
        fcvtl   v29.4s, v29.4h
        mov     v24.16b, v10.16b
        mov     v25.16b, v11.16b
        mov     v26.16b, v12.16b
        mov     v27.16b, v13.16b
        stepd   0
        stepd   1
        stepd   2
        stepd   3
        ldr     q16, [x4]                       // the vectors' scales
        ldr     q17, [x4, #XS_ROW]
        ldr     q18, [x4, #2 * XS_ROW]
        ldr     q19, [x4, #3 * XS_ROW]
        add     x4, x4, #4 * XS_ROW
        chain4  0, 28, 10, 11, 12, 13
        chain4  1, 29, 24, 25, 26, 27
        add     x12, x12, #64
        add     x9, x9, #64
        add     x3, x3, #512
        cmp     x12, x14
        b.lo    2b
        mov     x5, x1
        out4    0
        subs    x6, x6, #1
        b.eq    3f
        add     x5, x1, #4
        out4    1
        add     x1, x1, #8
        add     x12, x9, x2, lsr #4             // past the scales: the next rows
        subs    x6, x6, #1
        b.ne    1b
3:      add     sp, sp, #MAX_K / 2
        ret

// rows4: out x1 [r] = row r of W x0 . vector 0, for x3 <= r < x4; K x2.
// x12 the row's codes, x15 its scales, x13 the vector, x17 where each four
// sub-blocks' sum starts (the stack); v27 the low halves' sums, v28 the high.
// Uses x3-x6, x8-x15, x17, v0, v2-v7, v16, v18, v20-v30.
.macro  dot2 lo, hi, off
        ldr     q4, [x13, #\off]
        ldr     q5, [x13, #\off + 16]
        sdot    v27.4s, v\lo\().16b, v4.16b
        sdot    v28.4s, v\hi\().16b, v5.16b
.endm
rows4:  adrl    x8, g_xt
        sub     x6, x4, x3                      // rows to do
        add     x1, x1, x3, lsl #2
        lsr     x10, x2, #1
        add     x11, x10, x2, lsr #4            // bytes between rows
        madd    x12, x3, x11, x0                // the first row
        sub     sp, sp, #MAX_K / 8
        movi    v25.16b, #0xf8                  // -8
        adr     x9, k_magic
        ldr     q30, [x9]
        mov     x13, x8
        mov     x17, sp
        add     x14, x17, x2, lsr #3
1:      ldr     q4, [x13]                       // the sixteens the low halves meet
        ldr     q5, [x13, #32]
        ldr     q6, [x13, #64]
        ldr     q7, [x13, #96]
        mov     v27.16b, v30.16b
        sdot    v27.4s, v4.16b, v25.16b
        sdot    v27.4s, v5.16b, v25.16b
        sdot    v27.4s, v6.16b, v25.16b
        sdot    v27.4s, v7.16b, v25.16b
        str     q27, [x17], #16
        add     x13, x13, #144
        cmp     x17, x14
        b.lo    1b
        movi    v25.16b, #0x0f
        movi    v26.16b, #0xf0
1:      add     x15, x12, x10                   // the row's scales
        mov     x14, x15
        mov     x13, x8
        mov     x17, sp
        movi    v0.2d, #0
2:      prfm    pldl2keep, [x12, #PF4]
        ldr     q6, [x12]                       // four sub-blocks: 128 weights
        ldr     q7, [x12, #16]
        ldr     q20, [x12, #32]
        ldr     q21, [x12, #48]
        ldr     d16, [x15], #8
        ldr     q18, [x13, #128]
        ldr     q27, [x17], #16
        fcvtl   v24.4s, v16.4h
        fmul    v24.4s, v24.4s, v18.4s          // S = d xs
        and     v2.16b, v6.16b, v25.16b
        and     v3.16b, v7.16b, v25.16b
        and     v22.16b, v20.16b, v25.16b
        and     v23.16b, v21.16b, v25.16b
        and     v6.16b, v6.16b, v26.16b
        and     v7.16b, v7.16b, v26.16b
        and     v20.16b, v20.16b, v26.16b
        and     v21.16b, v21.16b, v26.16b
        movi    v28.2d, #0
        dot2    2, 6, 0
        dot2    3, 7, 32
        dot2    22, 20, 64
        dot2    23, 21, 96
        ssra    v27.4s, v28.4s, #4
        fsub    v27.4s, v27.4s, v30.4s          // the sums as floats
        fmla    s0, s27, v24.s[0]
        mov     s29, v27.s[1]
        fmla    s0, s29, v24.s[1]
        mov     s29, v27.s[2]
        fmla    s0, s29, v24.s[2]
        mov     s29, v27.s[3]
        fmla    s0, s29, v24.s[3]
        add     x12, x12, #64
        add     x13, x13, #144
        cmp     x12, x14
        b.lo    2b
        str     s0, [x1], #4
        add     x12, x12, x2, lsr #4            // past the scales: the next row
        subs    x6, x6, #1
        b.ne    1b
        add     sp, sp, #MAX_K / 8
        ret

// open4: x1 rows of K x2 weights at x0, written to the stack for rows4x1, 2
// and 4: code - 8 a byte each, K bytes a row, a byte's low half and then its
// high half, which is g_xt's order; then, CHUNK4 on, each sub-block's scale
// as a float, K/8 bytes a row. Leaves x0 after the rows.
// Uses x0, x1, x10, x11, x14, x15, v2-v4, v6, v7, v16, v17, v20-v23, v25, v26.
open4:  mov     x10, sp
        add     x11, x10, #CHUNK4
        movi    v25.16b, #0x0f
        movi    v26.16b, #8
1:      add     x15, x0, x2, lsr #1             // the row's scales
        add     x14, x15, x2, lsr #4            // and its end
2:      ldr     q6, [x0], #16                   // four sub-blocks
        ldr     q7, [x0], #16
        ldr     q20, [x0], #16
        ldr     q21, [x0], #16
        and     v2.16b, v6.16b, v25.16b
        and     v3.16b, v7.16b, v25.16b
        and     v22.16b, v20.16b, v25.16b
        and     v23.16b, v21.16b, v25.16b
        sshr    v6.16b, v6.16b, #4
        sshr    v7.16b, v7.16b, #4
        sshr    v20.16b, v20.16b, #4
        sshr    v21.16b, v21.16b, #4
        sub     v2.16b, v2.16b, v26.16b
        sub     v3.16b, v3.16b, v26.16b
        sub     v22.16b, v22.16b, v26.16b
        sub     v23.16b, v23.16b, v26.16b
        stp     q2, q6, [x10]
        stp     q3, q7, [x10, #32]
        stp     q22, q20, [x10, #64]
        stp     q23, q21, [x10, #96]
        add     x10, x10, #128
        cmp     x0, x15
        b.lo    2b
3:      ldr     q4, [x15], #16
        fcvtl   v16.4s, v4.4h
        fcvtl2  v17.4s, v4.8h
        stp     q16, q17, [x11], #32
        cmp     x15, x14
        b.lo    3b
        mov     x0, x14
        subs    x1, x1, #1
        b.ne    1b
        ret

rows4x4:
        add     x17, x2, x2, lsr #3
        adrl    x9, g_xt
        madd    x0, x7, x17, x9                 // the four's values
        adrl    x9, g_xs
        add     x7, x9, x7, lsl #2
        adr     x9, k_magic
        ldr     q7, [x9]
        sub     x6, x4, x3
        add     x1, x1, x3, lsl #2
        mov     x3, sp                          // weights
        add     x15, x3, #CHUNK4                // scales
1:      add     x11, x3, x2                     // the second row, or the first again
        add     x12, x15, x2, lsr #3
        cmp     x6, #1
        csel    x11, x3, x11, eq
        csel    x12, x15, x12, eq
        b.eq    2f
        pf4
2:      pf4
        mov     x10, x0
        add     x14, x3, x2
        mov     x16, x7                         // the scales of the four, a
        movi    v0.2d, #0                       // sub-block after another
        movi    v1.2d, #0
        .balign 64
3:      ldr     q28, [x15], #16                 // four sub-blocks: 128 weights of
        ldr     q29, [x12], #16                 // each row
        .irp    r, 10, 11, 12, 13, 24, 25, 26, 27
        mov     v\r\().16b, v7.16b
        .endr
        step4   0
        step4   1
        step4   2
        step4   3
        step4   4
        step4   5
        step4   6
        step4   7
        ldr     q16, [x16]                      // the four vectors' scales
        ldr     q17, [x16, #XS_ROW]
        ldr     q18, [x16, #2 * XS_ROW]
        ldr     q19, [x16, #3 * XS_ROW]
        add     x16, x16, #4 * XS_ROW
        chain4  0, 28, 10, 11, 12, 13
        chain4  1, 29, 24, 25, 26, 27
        add     x3, x3, #128
        add     x11, x11, #128
        add     x10, x10, #512
        cmp     x3, x14
        b.lo    3b
        mov     x5, x1
        out4    0
        subs    x6, x6, #1
        b.eq    5f
        add     x5, x1, #4
        out4    1
        add     x1, x1, #8
        mov     x3, x11                         // past the second row
        mov     x15, x12
        subs    x6, x6, #1
        b.ne    1b
5:      ret

// rows4x1: vector x7, one left over after the fours, as quant_x leaves a
// vector on its own: a lane a sub-block, the lanes added in turn.
// Uses x0, x3-x6, x9, x10, x14, x15, x17, v0, v5-v7, v10, v20; x8 as said.
rows4x1:
        add     x17, x2, x2, lsr #3
        adrl    x9, g_xt
        madd    x0, x7, x17, x9                 // the vector's values
        sub     x6, x4, x3
        add     x1, x1, x3, lsl #2
        mov     x3, sp                          // weights
        add     x15, x3, #CHUNK4                // scales
1:      pf4
        mov     x10, x0
        add     x14, x3, x2
        movi    v0.2d, #0
3:      ldr     q6, [x15], #16                  // four sub-blocks: 128 weights
        movi    v10.2d, #0
        .irp    t, 0, 1, 2, 3, 4, 5, 6, 7
        ldr     q5, [x3, #16 * \t]
        ldr     q20, [x10, #16 * \t]
        sdot    v10.4s, v5.16b, v20.16b
        .endr
        ldr     q20, [x10, #128]
        fmul    v20.4s, v6.4s, v20.4s           // S = d xs
        scvtf   v10.4s, v10.4s
        fmla    s0, s10, v20.s[0]
        mov     s7, v10.s[1]
        fmla    s0, s7, v20.s[1]
        mov     s7, v10.s[2]
        fmla    s0, s7, v20.s[2]
        mov     s7, v10.s[3]
        fmla    s0, s7, v20.s[3]
        add     x3, x3, #128
        add     x10, x10, #144
        cmp     x3, x14
        b.lo    3b
        str     s0, [x1], #4
        subs    x6, x6, #1
        b.ne    1b
        ret

        .balign 16
k_magic:
        .rept   8
        .long   0x4b008000                      // 2^23 + 2^15, as a float and as its bits
        .endr

        .bss
        .balign 131072
        .space  0x840
        .global g_xt
g_xt:   .space  (MAX_K + MAX_K / 8) * BATCH
        .global g_xs
g_xs:   .space  MAX_K / 32 * XS_ROW
