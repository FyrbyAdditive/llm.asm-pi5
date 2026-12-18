// ============================================================================
// engine/matmul4.s -- Q4_K weights times a quantised activation vector. Only
// in the image for Qwen3-1.7B (MODEL=1.7b; docs/DESIGN.md, D17), whose layer
// matrices are these rows. Its output layer is Q8_0 and stays with
// engine/matmul.s. The image for LFM3-1.7B (MODEL=lfm3; D22) has it too, for
// that model's 4-bit rows: a header of another form (hdr4), the rest as here.
//
// A weight row is K/2 bytes of 4-bit codes and then K/256 headers of 16
// bytes, one per super-block of 256 weights, so rows are K/2 + K/16 bytes
// apart (.asmbin v4). A super-block is eight sub-blocks of 32 weights. Its
// codes are four groups of 32 bytes; byte j of group g holds weight 64g + j
// in its low half and weight 64g + 32 + j in its high half, so a group is
// sub-blocks 2g and 2g + 1. Its header is
//   +0  fp16 d       +2  fp16 dmin
//   +4  8 bytes      byte j: (sc_j & 15) | (m_j & 15) << 4
//   +12 u32          bits 2j, 2j + 1: sc_j >> 4; bits 16 + 2j, 17 + 2j: m_j >> 4
// and weight i of sub-block j is  d sc_j code - dmin m_j,  code in 0..15,
// sc_j and m_j in 0..63.
//
// The activation vector is the one engine/matmul.s quantises (g_xq: K int8
// values, K/32 scales xs), with one number more per block of 32, which
// quant_x writes in this build: g_xsum = float(sum of the block's values) xs.
//
// Exported (AAPCS64; d8-d15 saved, nothing else callee-saved is touched):
//   void  matmul4_range(const void *W, float *out, u64 K, u64 r0, u64 r1,
//                       u64 n, u64 stride)
//                              out[r] for r0 <= r < r1, for vectors 0 .. n - 1;
//                              vector v's out is v * stride bytes after out
//   g_xsum                     per vector K/32 floats, K/8 bytes apart
// K is a multiple of 256, K <= MAX_K.
//
// Numerics: upstream's, to the bit. Per super-block and sub-block j
//   S_j = (float(sc_j) d) xs_j         two products, each rounded
//   M_j = float(m_j) dmin
//   min[j] += M_j xsum_j               fused; eight lanes, one per j
//   acc[j mod 4][l] += float(sum of four adjacent code x value) S_j   fused
// with four 8-lane accumulators as in engine/matmul.s, and a row is
//   ((acc0 + acc1) + (acc2 + acc3)) - min
// summed within each half and then low half + high half. A NaN produced by
// overflow is given x86's sign.
//
// The codes are not negative and the values are in [-127, 127], so a plain
// sdot gives each lane exactly: there is no second, verification form of
// this kernel. The dot products are summed onto the bits of 1.5 x 2^23, as
// in engine/matmul.s, and one fsub leaves the float.
//
// Origin: alesha-pro/llm.asm pull request #64 (the Q4 format and its x86
// kernels, by another contributor) through jpr5/llm.asm aarch64/q4.inc
// @251f38d (matmul_q4k_range, the A64_EXACT form), MIT. Rewritten here: the
// header is unpacked in general registers, the rows go in chunks for every
// vector of a batch and two vectors at a time, as engine/matmul.s's do, and
// a chunk is opened once for all of them. See NOTICE.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "engine/constants.inc"

        .equ    MAX_K, 16384
        .equ    CHUNK4, 16384                   // weights opened at a time for a batch,
        .equ    BIG4, 20                        // and for one of this many vectors
        .equ    CHUNK4B, 32768                  // or more
        .equ    SMALL4, 6                       // one row at a time for this many or fewer
        .equ    OPEN4, 32768                    // the most; no less than MAX_K
        .equ    SCR4, OPEN4 + OPEN4 / 4         // and what that takes on the stack

// Accumulator n of 0..3 is the register pair (v2n, vn), as in engine/matmul.s.
// v25 = 0x0f in every byte, v26 = the bits of 1.5 x 2^23, x3 = four of those.

// hdr4: the header at x15 to v24, v31 = float(sc) d and v6, v7 = float(m) dmin,
// eight lanes each. The sixteen 6-bit numbers are put together in general
// registers, which the dot products around this do not wait for. v26 is the
// bits of 1.5 x 2^23.
// Uses x4, x5, x9, x16, v4, v5, v16.
        .ifdef  LFM3
// With LFM3 a header is eight fp16 scales, one per sub-block, and a weight is
// its scale times (code - 8): in the terms above sc is 1, d the sub-block's
// own, and m dmin is 8 d (tools/lfm3_export.py). The rest of the file is as
// it is for Q4_K. Uses v4, v16.
.macro  hdr4
        ldr     q4, [x15]
        fmov    v16.4s, #8.0
        fcvtl   v24.4s, v4.4h
        fcvtl2  v31.4s, v4.8h
        fmul    v6.4s, v24.4s, v16.4s
        fmul    v7.4s, v31.4s, v16.4s
.endm
        .else
.macro  hdr4
        ldur    x9, [x15, #4]
        ldr     w5, [x15, #12]
        and     x4, x9, #0x0f0f0f0f0f0f0f0f     // the eight sc's low four bits
        lsr     x9, x9, #4
        and     x9, x9, #0x0f0f0f0f0f0f0f0f     // the eight m's
        and     x16, x5, #0xffff                // their high two: sixteen bits spread
        lsr     x5, x5, #16                     // over eight bytes
        orr     x16, x16, x16, lsl #24
        orr     x5, x5, x5, lsl #24
        and     x16, x16, #0x000000ff000000ff
        and     x5, x5, #0x000000ff000000ff
        orr     x16, x16, x16, lsl #12
        orr     x5, x5, x5, lsl #12
        and     x16, x16, #0x000f000f000f000f
        and     x5, x5, #0x000f000f000f000f
        orr     x16, x16, x16, lsl #6
        orr     x5, x5, x5, lsl #6
        and     x16, x16, #0x0303030303030303
        and     x5, x5, #0x0303030303030303
        orr     x4, x4, x16, lsl #4
        orr     x9, x9, x5, lsl #4
        fmov    d4, x4
        fmov    d5, x9
        ldr     s16, [x15]
        uxtl    v4.8h, v4.8b
        uxtl    v5.8h, v5.8b
        fcvtl   v16.4s, v16.4h                  // d, dmin
        uaddw   v24.4s, v26.4s, v4.4h           // to floats as the dot products go:
        uaddw2  v31.4s, v26.4s, v4.8h           // an scvtf has one pipe, and waits
        uaddw   v6.4s, v26.4s, v5.4h
        uaddw2  v7.4s, v26.4s, v5.8h
        fsub    v24.4s, v24.4s, v26.4s
        fsub    v31.4s, v31.4s, v26.4s
        fsub    v6.4s, v6.4s, v26.4s
        fsub    v7.4s, v7.4s, v26.4s
        fmul    v24.4s, v24.4s, v16.s[0]
        fmul    v31.4s, v31.4s, v16.s[0]
        fmul    v6.4s, v6.4s, v16.s[1]
        fmul    v7.4s, v7.4s, v16.s[1]
.endm
        .endif

// grp g, s, l, a, b: group g of the super-block at x12, the vector's values
// at x13. Its two sub-blocks go to accumulators a and b with v\s's lanes l
// and l + 1.
.macro  grp g, s, l, a, b
        ldr     q6, [x12, #32 * \g]
        ldr     q7, [x12, #32 * \g + 16]
        ldr     q27, [x13, #64 * \g]
        ldr     q28, [x13, #64 * \g + 16]
        ldr     q29, [x13, #64 * \g + 32]
        ldr     q30, [x13, #64 * \g + 48]
        ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x3]
        and     v4.16b, v6.16b, v25.16b
        and     v5.16b, v7.16b, v25.16b
        ushr    v6.16b, v6.16b, #4
        ushr    v7.16b, v7.16b, #4
        sdot    v16.4s, v4.16b, v27.16b
        sdot    v17.4s, v5.16b, v28.16b
        sdot    v18.4s, v6.16b, v29.16b
        sdot    v19.4s, v7.16b, v30.16b
        fsub    v16.4s, v16.4s, v26.4s
        fsub    v17.4s, v17.4s, v26.4s
        fsub    v18.4s, v18.4s, v26.4s
        fsub    v19.4s, v19.4s, v26.4s
        fmla    v2\a\().4s, v16.4s, v\s\().s[\l]
        fmla    v\a\().4s, v17.4s, v\s\().s[\l]
        fmla    v2\b\().4s, v18.4s, v\s\().s[\l + 1]
        fmla    v\b\().4s, v19.4s, v\s\().s[\l + 1]
.endm

// For a batch the weights are a byte each (open4) and the loops are
// engine/matmul.s's for two vectors and for one:
// half4 d, w, x, off: d += sixteen weights in w . the vector's sixteen at x + off.
// wts4 n, p, q: sub-block n of four's weights, at x12, to v\p and v\q.
// dot4 x, n, p, q, a, b: (a, b) += those . the values of the vector at x.
// sub4: four such sums as floats. acc4 n: sub-block n's for the first vector
// (a, b) and the second (c, d); v24 and v31 are their S.
// blk1, acc1: a sub-block for the first vector alone.
.macro  half4 d, w, x, off
        ldr     q4, [\x, #\off]
        sdot    v\d\().4s, v4.16b, v\w\().16b
.endm
.macro  wts4 n, p, q
        ldr     q\p, [x12, #32 * \n]
        ldr     q\q, [x12, #32 * \n + 16]
.endm
.macro  dot4 x, n, p, q, a, b
        half4   \a, \p, \x, 32 * \n
        half4   \b, \q, \x, 32 * \n + 16
.endm
.macro  sub4 a, b, c, d
        fsub    v\a\().4s, v\a\().4s, v26.4s
        fsub    v\b\().4s, v\b\().4s, v26.4s
        fsub    v\c\().4s, v\c\().4s, v26.4s
        fsub    v\d\().4s, v\d\().4s, v26.4s
.endm
.macro  acc4 n, a, b, c, d, lo, hi
        fmla    v2\n\().4s, v\a\().4s, v24.s[\n]
        fmla    v\n\().4s, v\b\().4s, v24.s[\n]
        fmla    v\lo\().4s, v\c\().4s, v31.s[\n]
        fmla    v\hi\().4s, v\d\().4s, v31.s[\n]
.endm
.macro  blk1 n, a, b
        ldr     q6, [x12, #32 * \n]
        ldr     q7, [x12, #32 * \n + 16]
        half4   \a, 6, x13, 32 * \n
        half4   \b, 7, x13, 32 * \n + 16
        fsub    v\a\().4s, v\a\().4s, v26.4s
        fsub    v\b\().4s, v\b\().4s, v26.4s
.endm
.macro  acc1 n, a, b
        fmla    v2\n\().4s, v\a\().4s, v24.s[\n]
        fmla    v\n\().4s, v\b\().4s, v24.s[\n]
.endm

// rsum4: a row's eight accumulators and its minimum term (lo, hi) to one
// float in w5, upstream's order.
.macro  rsum4 l0, l1, l2, l3, h0, h1, h2, h3, lo, hi
        fadd    v\l0\().4s, v\l0\().4s, v\l1\().4s  // (a0 + a1) + (a2 + a3)
        fadd    v\h0\().4s, v\h0\().4s, v\h1\().4s
        fadd    v\l2\().4s, v\l2\().4s, v\l3\().4s
        fadd    v\h2\().4s, v\h2\().4s, v\h3\().4s
        fadd    v\l0\().4s, v\l0\().4s, v\l2\().4s
        fadd    v\h0\().4s, v\h0\().4s, v\h2\().4s
        fsub    v\l0\().4s, v\l0\().4s, v\lo\().4s
        fsub    v\h0\().4s, v\h0\().4s, v\hi\().4s
        faddp   v\l0\().4s, v\l0\().4s, v\l0\().4s
        faddp   v\h0\().4s, v\h0\().4s, v\h0\().4s
        faddp   s\l0, v\l0\().2s
        faddp   s\h0, v\h0\().2s
        fadd    s\l0, s\l0, s\h0
        fmov    w5, s\l0                         // the default NaN with x86's sign
        mov     w9, #0x7fc00000
        orr     w4, w5, #0x80000000
        cmp     w5, w9
        csel    w5, w4, w5, eq
.endm

        .text

// ----------------------------------------------------------------------------
// void matmul4_range(const void *W, float *out, u64 K, u64 r0, u64 r1,
//                    u64 n, u64 stride)
// Reads g_xq and g_xsum. Rows are independent: any split of [0, M) into
// ranges gives the same bytes.
//
// One vector, which is what a decoded token is, takes each row as it lies
// (rows4). A batch takes the rows a chunk at a time, CHUNK4 weights or, for
// BIG4 vectors or more, CHUNK4B, and for SMALL4 or fewer, which a decoded
// token with its guesses is, one row: open4 writes the chunk's codes a byte each
// and its headers as floats to the stack, once, and every vector then goes
// through that from the cache with engine/matmul.s's loops, two at a time
// (rows4x2) after the odd one (rows4x1). While a chunk is used the next is
// asked for, as in engine/matmul.s: each pair, at each of its rows, prefetches
// its share of the next chunk's bytes into the L2 cache, so open4 does not
// wait for memory. That runs past the range's last row at the end; a prefetch
// of what is not there does nothing.
// x19 W, x20 out, x21 K, x22 first row of the chunk, x23 r1, x24 its end,
// x25 n, x26 stride, x27 vector, x28 rows in a chunk, x29 the bytes of the
// next chunk a pair asks for at each row, x8 where that has got to.
// ----------------------------------------------------------------------------
fn matmul4_range
        stp     x29, x30, [sp, #-160]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        stp     d8, d9, [sp, #96]
        stp     d10, d11, [sp, #112]
        stp     d12, d13, [sp, #128]
        stp     d14, d15, [sp, #144]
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
        mov     x10, #CHUNK4B
        cmp     x25, #BIG4
        csel    x9, x10, x9, hs
        udiv    x28, x9, x21                    // rows in a chunk: at least one,
        cmp     x28, #0                         // and one for a few vectors
        cinc    x28, x28, eq
        cmp     x25, #SMALL4
        csinc   x28, x28, xzr, hi
        lsr     x9, x21, #1
        add     x9, x9, x21, lsr #4
        lsr     x10, x25, #1                    // a pair's share at each row, and one
        udiv    x29, x9, x10                    // more so that nothing is left over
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
        tbz     x25, #0, 3f
        mov     x1, x20                         // the odd vector first, alone
        mov     x2, x21
        mov     x3, x22
        mov     x4, x24
        mov     x7, #0
        bl      rows4x1
        mov     x27, #1
3:      madd    x1, x27, x26, x20
        mov     x2, x21
        mov     x3, x22
        mov     x4, x24
        mov     x7, x27
        bl      rows4x2
        add     x27, x27, #2
        cmp     x27, x25
        b.lo    3b
        mov     x22, x24
        cmp     x22, x23
        b.lo    1b
        add     sp, sp, #SCR4
5:      ldp     d14, d15, [sp, #144]
        ldp     d12, d13, [sp, #128]
        ldp     d10, d11, [sp, #112]
        ldp     d8, d9, [sp, #96]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #160
        ret
6:      mov     x0, x19                         // one vector: the rows as they lie
        mov     x1, x20
        mov     x2, x21
        mov     x3, x22
        mov     x4, x23
        mov     x7, #0
        bl      rows4
        b       5b

// rows4: out x1 [r] = row r of W x0 . vector x7, for x3 <= r < x4; K x2.
// Uses x3-x17, v8, v9.
rows4:  adrl    x9, g_xq
        add     x5, x2, x2, lsr #3
        madd    x8, x7, x5, x9                  // the vector's values, x8 + K its scales
        adrl    x9, g_xsum
        lsr     x5, x2, #3
        madd    x7, x7, x5, x9                  // and its blocks' sums
        sub     x6, x4, x3                      // rows to do
        add     x1, x1, x3, lsl #2
        lsr     x10, x2, #1
        add     x11, x10, x2, lsr #4            // bytes between rows
        madd    x12, x3, x11, x0                // the first row
        adr     x3, k_magic4
        ldr     q26, [x3]
        movi    v25.16b, #0x0f
1:      add     x15, x12, x10                   // x12 the row's codes; its headers
        mov     x14, x15
        mov     x13, x8
        add     x17, x8, x2
        mov     x11, x7
        .irp    r, 0, 1, 2, 3, 20, 21, 22, 23, 8, 9
        movi    v\r\().2d, #0
        .endr
2:      prfm    pldl1keep, [x12, x10]           // as far on as engine/matmul.s asks
        add     x5, x12, x10
        prfm    pldl1keep, [x5, #64]
        hdr4
        ldr     q18, [x17], #16
        ldr     q19, [x17], #16
        fmul    v24.4s, v24.4s, v18.4s          // S = (float(sc) d) xs
        fmul    v31.4s, v31.4s, v19.4s
        ldr     q18, [x11], #16
        ldr     q19, [x11], #16
        fmla    v8.4s, v6.4s, v18.4s            // the minimum term
        fmla    v9.4s, v7.4s, v19.4s
        grp     0, 24, 0, 0, 1
        grp     1, 24, 2, 2, 3
        grp     2, 31, 0, 0, 1
        grp     3, 31, 2, 2, 3
        add     x12, x12, #128
        add     x13, x13, #256
        add     x15, x15, #16
        cmp     x12, x14
        b.lo    2b
        rsum4   20, 21, 22, 23, 0, 1, 2, 3, 8, 9
        str     w5, [x1], #4
        add     x12, x12, x2, lsr #4            // past the headers: the next row
        subs    x6, x6, #1
        b.ne    1b
        ret

// open4: x1 rows of K x2 weights at x0, written to the stack for rows4x1 and
// rows4x2: their codes a byte each in the weights' order, K bytes a row;
// then, OPEN4 on, each super-block's float(sc) d, 32 bytes, K/8 a row; then,
// OPEN4 / 8 further, its float(m) dmin the same way. Leaves x0 after the rows.
// Uses x0, x1, x4, x5, x9-x16.
open4:  mov     x10, sp
        add     x11, x10, #OPEN4
        add     x12, x11, #OPEN4 / 8
        movi    v25.16b, #0x0f
        adr     x9, k_magic4
        ldr     q26, [x9]
1:      add     x15, x0, x2, lsr #1             // the row's headers
        add     x14, x15, x2, lsr #4            // and its end
2:      ldr     q6, [x0], #16
        ldr     q7, [x0], #16
        and     v4.16b, v6.16b, v25.16b
        and     v5.16b, v7.16b, v25.16b
        ushr    v6.16b, v6.16b, #4
        ushr    v7.16b, v7.16b, #4
        stp     q4, q5, [x10]
        stp     q6, q7, [x10, #32]
        add     x10, x10, #64
        cmp     x0, x15
        b.lo    2b
3:      hdr4
        stp     q24, q31, [x11], #32
        stp     q6, q7, [x12], #32
        add     x15, x15, #16
        cmp     x15, x14
        b.lo    3b
        mov     x0, x14
        subs    x1, x1, #1
        b.ne    1b
        ret

// rows4x1: out x1 [r] for vector x7 and rows x3 <= r < x4 of the chunk open4
// left on the stack, of which x3 is the first; K x2. The arithmetic is
// rows4's own.
// Uses x0, x3-x7, x9-x16, v8, v9.
rows4x1:
        adrl    x9, g_xq
        add     x5, x2, x2, lsr #3
        madd    x0, x7, x5, x9                  // the vector's values
        adrl    x9, g_xsum
        lsr     x5, x2, #3
        madd    x7, x7, x5, x9                  // and its blocks' sums
        sub     x6, x4, x3
        add     x1, x1, x3, lsl #2
        mov     x12, sp                         // weights
        add     x15, x12, #OPEN4                // float(sc) d
        add     x10, x15, #OPEN4 / 8            // float(m) dmin
        adr     x3, k_magic4
        ldr     q26, [x3]
1:      mov     x11, x7
        mov     x13, x0
        add     x16, x0, x2                     // its scales
        add     x14, x12, x2
        .irp    r, 0, 1, 2, 3, 20, 21, 22, 23, 8, 9
        movi    v\r\().2d, #0
        .endr
        lsr     x4, x2, #8
2:      ldr     q4, [x10]                       // the minimum term; an ldp of two
        ldr     q5, [x10, #16]                  // vector registers is slower here
        ldr     q6, [x11]
        ldr     q7, [x11, #16]
        fmla    v8.4s, v4.4s, v6.4s
        fmla    v9.4s, v5.4s, v7.4s
        add     x10, x10, #32
        add     x11, x11, #32
        subs    x4, x4, #1
        b.ne    2b
3:      ldr     q24, [x15], #16                 // four sub-blocks: 128 weights
        ldr     q25, [x16], #16
        fmul    v24.4s, v24.4s, v25.4s          // S = (float(sc) d) xs
        ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x3]
        ld1     {v27.16b, v28.16b, v29.16b, v30.16b}, [x3]
        blk1    0, 16, 17
        blk1    1, 18, 19
        blk1    2, 27, 28
        blk1    3, 29, 30
        acc1    0, 16, 17
        acc1    1, 18, 19
        acc1    2, 27, 28
        acc1    3, 29, 30
        add     x12, x12, #128
        add     x13, x13, #128
        cmp     x12, x14
        b.lo    3b
        rsum4   20, 21, 22, 23, 0, 1, 2, 3, 8, 9
        str     w5, [x1], #4
        subs    x6, x6, #1
        b.ne    1b
        ret

// rows4x2: the same for vectors x7 and x7 + 1, the second's out x26 bytes
// after the first's. Each vector's arithmetic is as if it were alone. A row's
// two minimum terms are summed first and wait on the stack. At each row it
// prefetches the x29 bytes at x8 into the L2 cache and moves x8 past them
// (matmul4_range).
// Uses x0, x3-x7, x9-x17, v8-v15; x8 as said.
rows4x2:
        sub     sp, sp, #64
        adrl    x9, g_xq
        add     x17, x2, x2, lsr #3             // from a vector to the next
        madd    x0, x7, x17, x9                 // the first vector's values
        adrl    x9, g_xsum
        lsr     x5, x2, #3
        madd    x7, x7, x5, x9                  // and its blocks' sums
        sub     x6, x4, x3
        add     x1, x1, x3, lsl #2
        add     x12, sp, #64                    // weights
        add     x15, x12, #OPEN4                // float(sc) d
        add     x10, x15, #OPEN4 / 8            // float(m) dmin
        adr     x3, k_magic4
        ldr     q26, [x3]
1:      mov     x11, x8                         // its share of the next chunk
        add     x8, x8, x29
4:      prfm    pldl2keep, [x11]
        add     x11, x11, #64
        cmp     x11, x8
        b.lo    4b
        mov     x11, x7
        add     x4, x7, x2, lsr #3
        lsr     x14, x2, #8
        .irp    r, 16, 17, 18, 19
        movi    v\r\().2d, #0
        .endr
2:      ldr     q4, [x10]                       // the minimum terms
        ldr     q5, [x10, #16]
        ldr     q6, [x11]
        ldr     q7, [x11, #16]
        fmla    v16.4s, v4.4s, v6.4s
        fmla    v17.4s, v5.4s, v7.4s
        ldr     q6, [x4]
        ldr     q7, [x4, #16]
        fmla    v18.4s, v4.4s, v6.4s
        fmla    v19.4s, v5.4s, v7.4s
        add     x10, x10, #32
        add     x11, x11, #32
        add     x4, x4, #32
        subs    x14, x14, #1
        b.ne    2b
        stp     q16, q17, [sp]
        stp     q18, q19, [sp, #32]
        mov     x13, x0                         // the first vector's values,
        add     x16, x0, x2                     // scales,
        add     x9, x0, x17                     // the second's
        add     x4, x9, x2
        add     x14, x12, x2
        .irp    r, 0, 1, 2, 3, 20, 21, 22, 23, 8, 9, 10, 11, 12, 13, 14, 15
        movi    v\r\().2d, #0
        .endr
3:      ldr     q24, [x15], #16                 // four sub-blocks: 128 weights
        ldr     q25, [x16], #16
        ldr     q31, [x4], #16
        fmul    v31.4s, v24.4s, v31.4s          // S = (float(sc) d) xs, the second's
        fmul    v24.4s, v24.4s, v25.4s          // and the first's
        wts4    0, 6, 7                         // two sub-blocks at a time, by what is
        wts4    1, 5, 25                        // done and not by sub-block: their
        ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x3]      // weights, the first
        dot4    x13, 0, 6, 7, 16, 17            // vector's four sums, the second's,
        dot4    x13, 1, 5, 25, 18, 19           // then every fsub, then every fmla
        ld1     {v27.16b, v28.16b, v29.16b, v30.16b}, [x3]      // (the orders tried:
        dot4    x9, 0, 6, 7, 27, 28             // docs/RPI5.md, 15 Dec 2026)
        dot4    x9, 1, 5, 25, 29, 30
        sub4    16, 17, 27, 28
        sub4    18, 19, 29, 30
        acc4    0, 16, 17, 27, 28, 8, 12
        acc4    1, 18, 19, 29, 30, 9, 13
        wts4    2, 6, 7
        wts4    3, 5, 25
        ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x3]
        dot4    x13, 2, 6, 7, 16, 17
        dot4    x13, 3, 5, 25, 18, 19
        ld1     {v27.16b, v28.16b, v29.16b, v30.16b}, [x3]
        dot4    x9, 2, 6, 7, 27, 28
        dot4    x9, 3, 5, 25, 29, 30
        sub4    16, 17, 27, 28
        sub4    18, 19, 29, 30
        acc4    2, 16, 17, 27, 28, 10, 14
        acc4    3, 18, 19, 29, 30, 11, 15
        add     x12, x12, #128
        add     x13, x13, #128
        add     x9, x9, #128
        cmp     x12, x14
        b.lo    3b
        ldp     q24, q31, [sp, #32]
        rsum4   8, 9, 10, 11, 12, 13, 14, 15, 24, 31
        str     w5, [x1, x26]
        ldp     q24, q31, [sp]
        rsum4   20, 21, 22, 23, 0, 1, 2, 3, 24, 31
        str     w5, [x1], #4
        subs    x6, x6, #1
        b.ne    1b
        add     sp, sp, #64
        ret

        .section .rodata
        .balign 64
k_magic4:       .fill   16, 4, 0x4b400000       // 1.5 x 2^23, for four registers

        .bss
        .balign 64
        .global g_xsum
g_xsum: .space  MAX_K / 8 * BATCH               // per vector: K/32 sums
