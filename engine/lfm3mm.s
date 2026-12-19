// ============================================================================
// engine/lfm3mm.s -- LFM3's 4-bit weights times quantised activation vectors.
// Only in the image for LFM3-1.7B (MODEL=lfm3; docs/DESIGN.md, D22 and D23),
// where engine/matmul4.s is in Qwen3-1.7B's, with that file's export. The
// output layer is Q8_0 and stays with engine/matmul.s.
//
// A weight row is K/2 bytes of 4-bit codes and then K/32 scales, fp16, one
// for each sub-block of 32 weights, so rows are K/2 + K/16 bytes apart
// (.asmbin v6, tools/lfm3_export.py). A weight is its sub-block's scale times
// (code - 8). The codes lie in the order this kernel takes them, 64 bytes for
// each four sub-blocks: byte 16i + 4l + t, each of i, l and t 0 to 3, holds
// weight 8i + t of sub-block l in its low half, the code as it is, and weight
// 8i + 4 + t of that sub-block in its high half, the code with its top bit
// the other way: code - 8 as a signed number of four bits.
//
// The activation vector is the one engine/matmul.s quantises (g_xq: K int8
// values, K/32 scales xs). In this build quant_x writes it a second time,
// g_xt, in the same order: 144 bytes for each four sub-blocks, eight sixteens
// and then the four scales, sixteen m holding values 4m to 4m + 3 of each of
// the four sub-blocks in turn. So a byte's low half meets sixteen 2i, its
// high half sixteen 2i + 1, and each lane of a dot product is one sub-block.
//
// Exported (AAPCS64):
//   void  matmul4_range(const void *W, float *out, u64 K, u64 r0, u64 r1,
//                       u64 n, u64 stride)
//                              out[r] for r0 <= r < r1, for vectors 0 .. n - 1;
//                              vector v's out is v * stride bytes after out
//   g_xt                       per vector K + K/8 bytes, as said
// K is a multiple of 256, K <= MAX_K.
//
// Numerics: this file's own (D23), and tests/lfm3_kernel.py is the same in
// NumPy. Per sub-block j
//   I_j = the sum of (code - 8) x value over its 32 weights    an integer
//   S_j = d_j xs_j                                             one product, rounded
//   acc[j mod 4] += float(I_j) S_j                             fused
// and a row is (acc0 + acc1) + (acc2 + acc3). |I_j| <= 32 x 8 x 127, so the
// sum and its float are exact, and every path here gives the same bits: one
// vector on the rows as they lie, and one, two or four on an opened chunk.
// On the rows as they lie the sum is taken without opening a code: the low
// halves are the codes, so their sum starts at -8 times the sum of the values
// they meet, once a call for each four sub-blocks; a byte without its low
// half is 16 (code - 8), so the high halves' sum is 16 times too large, and
// is a multiple of 16 that one shift puts right.
//
// Origin: written for this tree. The frame is engine/matmul4.s's: the rows
// in chunks for a batch, a chunk opened once on the stack for every vector,
// and the next chunk asked for while this one is used. See NOTICE.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "engine/constants.inc"

        .equ    MAX_K, 16384
        .equ    CHUNK4, 16384                   // weights opened at a time for a batch; no
        .equ    SMALL4, 6                       // less than MAX_K. One row at a time for
        .equ    SCR4, CHUNK4 + CHUNK4 / 4       // this many vectors or fewer. On the stack
                                                // a chunk is CHUNK4 + CHUNK4 / 8 bytes
        .ifdef  RAM8                            // one vector asks for a row's bytes this
        .equ    PF4, 4096                       // far on: what each board writes a reply
        .else                                   // fastest with (docs/RPI5.md, 18 and 19
        .equ    PF4, 3072                       // Dec 2026)
        .endif

// A batch, on an opened chunk. Vector v of the one, two or four a routine
// takes has its values at x1v, its accumulator in v<v>, its four sums in v1<v>
// and its values and then its scales in v2<v>; v5 is the weights' sixteen and
// v6 the row's four scales.
// forv n, m, a: macro m for each of n vectors, with a.
.macro  forv n, m, a
        \m      0, \a
        .if     \n > 1
        \m      1, \a
        .endif
        .if     \n > 2
        \m      2, \a
        \m      3, \a
        .endif
.endm
.macro  v_zero v, a
        movi    v\a\v\().2d, #0
.endm
.macro  v_load v, off
        ldr     q2\v, [x1\v, #\off]
.endm
.macro  v_dot v, a
        sdot    v1\v\().4s, v5.16b, v2\v\().16b
.endm
.macro  v_scale v, a
        fmul    v2\v\().4s, v6.4s, v2\v\().4s   // S = d xs
.endm
.macro  v_float v, a
        scvtf   v1\v\().4s, v1\v\().4s
.endm
.macro  v_acc v, a
        fmla    v\v\().4s, v1\v\().4s, v2\v\().4s
.endm
.macro  v_next v, a
        add     x1\v, x1\v, #144
.endm
.macro  v_pairs v, a
        faddp   v\v\().4s, v\v\().4s, v\v\().4s
.endm
.macro  v_sum v, a
        faddp   s\v, v\v\().2s
.endm
.macro  v_out v, a
        str     s\v, [x5]
        add     x5, x5, x26
.endm
// step n, t: sixteen t of the four sub-blocks at x3, for each vector.
.macro  step n, t
        ldr     q5, [x3, #16 * \t]
        forv    \n, v_load, 16 * \t
        forv    \n, v_dot
.endm

// rowsx n: rows4x<n>: out x1 [r] for vectors x7 to x7 + n - 1 and rows
// x3 <= r < x4 of the chunk open4 left on the stack, of which x3 is the
// first; K x2; a vector's out is x26 bytes after the one before's. At each
// row it prefetches the x29 bytes at x8 into the L2 cache and moves x8 past
// them (matmul4_range).
// Uses x0, x3-x6, x9-x15, x17, v0-v6, v10-v13, v20-v23; x8 as said.
.macro  rowsx n
rows4x\n:
        add     x17, x2, x2, lsr #3             // from a vector to the next
        adrl    x9, g_xt
        madd    x0, x7, x17, x9                 // the first vector's values
        sub     x6, x4, x3
        add     x1, x1, x3, lsl #2
        mov     x3, sp                          // weights
        add     x15, x3, #CHUNK4                // scales
1:      mov     x4, x8                          // its share of the next chunk
        add     x8, x8, x29
4:      prfm    pldl2keep, [x4]
        add     x4, x4, #64
        cmp     x4, x8
        b.lo    4b
        mov     x10, x0
        .if     \n > 1
        add     x11, x10, x17
        .endif
        .if     \n > 2
        add     x12, x11, x17
        add     x13, x12, x17
        .endif
        add     x14, x3, x2
        forv    \n, v_zero
        .balign 64
3:      ldr     q6, [x15], #16                  // four sub-blocks: 128 weights
        forv    \n, v_zero, 1
        step    \n, 0
        step    \n, 1
        step    \n, 2
        step    \n, 3
        step    \n, 4
        step    \n, 5
        step    \n, 6
        step    \n, 7
        forv    \n, v_load, 128
        forv    \n, v_scale
        forv    \n, v_float
        forv    \n, v_acc
        add     x3, x3, #128
        forv    \n, v_next
        cmp     x3, x14
        b.lo    3b
        forv    \n, v_pairs
        forv    \n, v_sum
        mov     x5, x1
        forv    \n, v_out
        add     x1, x1, #4
        subs    x6, x6, #1
        b.ne    1b
        ret
.endm

        .text

// ----------------------------------------------------------------------------
// void matmul4_range(const void *W, float *out, u64 K, u64 r0, u64 r1,
//                    u64 n, u64 stride)
// Reads g_xt. Rows are independent: any split of [0, M) into ranges
// gives the same bytes.
//
// One vector, which is what a decoded token is, takes each row as it lies
// (rows4). A batch takes the rows a chunk at a time, CHUNK4 weights, and for
// SMALL4 vectors or fewer, which a decoded token with its guesses is, one
// row: open4 writes the chunk to the stack,
// once, and the vectors go through that from the cache four at a time, then
// a pair, then one. While a chunk is used the next is asked for: each call,
// at each of its rows, prefetches its share of the next chunk's bytes into
// the L2 cache, so open4 does not wait for memory. That runs past the
// range's last row at the end; a prefetch of what is not there does nothing.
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
        cmp     x25, #1
        b.eq    6f
        mov     x9, #CHUNK4
        udiv    x28, x9, x21                    // rows in a chunk, and one for a
        cmp     x25, #SMALL4                    // few vectors
        csinc   x28, x28, xzr, hi
        lsr     x9, x21, #1
        add     x9, x9, x21, lsr #4
        lsr     x10, x25, #2                    // the calls a chunk gets: fours, a
        ubfx    x11, x25, #1, #1                // pair, one; a call's share at each
        add     x10, x10, x11                   // row, and one more so that nothing
        and     x11, x25, #1                    // is left over
        add     x10, x10, x11
        udiv    x29, x9, x10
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
        sub     x9, x25, x27                    // vectors left
        cmp     x9, #4
        b.hs    34f
        cmp     x9, #2
        b.hs    32f
        bl      rows4x1
        add     x27, x27, #1
        b       35f
32:     bl      rows4x2
        add     x27, x27, #2
        b       35f
34:     bl      rows4x4
        add     x27, x27, #4
35:     cmp     x27, x25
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
6:      mov     x0, x19                         // one vector: the rows as they lie
        mov     x1, x20
        mov     x2, x21
        mov     x3, x22
        mov     x4, x23
        bl      rows4
        b       5b

// rows4: out x1 [r] = row r of W x0 . vector 0, for x3 <= r < x4; K x2.
// x12 the row's codes, x15 its scales, x13 the vector, x17 where each four
// sub-blocks' sum starts (the stack); v27 the low halves' sums, v28 the high.
// Uses x3-x6, x8, x10-x15, x17, v0, v2-v7, v16, v18, v20-v28.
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
        mov     x13, x8
        mov     x17, sp
        add     x14, x17, x2, lsr #3
1:      ldr     q4, [x13]                       // the sixteens the low halves meet
        ldr     q5, [x13, #32]
        ldr     q6, [x13, #64]
        ldr     q7, [x13, #96]
        movi    v27.2d, #0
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
        scvtf   v27.4s, v27.4s
        fmla    v0.4s, v27.4s, v24.4s
        add     x12, x12, #64
        add     x13, x13, #144
        cmp     x12, x14
        b.lo    2b
        faddp   v0.4s, v0.4s, v0.4s
        faddp   s0, v0.2s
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

        rowsx   1
        rowsx   2
        rowsx   4

        .bss
        .balign 131072
        .space  0x840
        .global g_xt
g_xt:   .space  (MAX_K + MAX_K / 8) * BATCH
