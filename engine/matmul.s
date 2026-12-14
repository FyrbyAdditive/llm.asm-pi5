// ============================================================================
// engine/matmul.s -- Q8_0 weights times a quantised activation vector.
//
// A weight row is K int8 values followed by K/32 half-precision scales, one
// per 32-value block, so rows are K + K/16 bytes apart (.asmbin v2). The
// activation vector is quantised the same way once per matmul, into g_xq, K
// values and then K/32 scales, one vector after another, and every row is
// then an int8 dot product per block, scaled and summed.
//
// Up to BATCH activation vectors go through one matmul. The rows are taken a
// few at a time, CHUNK bytes of weights, and each chunk is used for every
// vector before the next is read: the first use brings it from memory, the
// rest find it in the L1 cache. On the Pi 5 one core takes weights from
// memory as fast as all four can between them (docs/RPI5.md), so a prompt's
// rate is the kernel's own, from the cache. The vectors go through a chunk two
// at a time, its weights loaded and their scales converted once for both: 17
// cycles for 128 weights on the Cortex-A76 where one vector alone takes 19.
// Each vector's arithmetic is as if it were alone.
//
// A batch whose vectors are more than FIT bytes of g_xq does not stay in the
// L1 cache beside a chunk, so it is taken in tiles: TILE bytes of vectors go
// through RBLOCK bytes of rows, chunk by chunk, and then the next tile goes
// through the same rows, which are still in the L2 cache. On the Pi 5 that is
// 0.2 to 0.6% of a prompt of more than 20 tokens (docs/RPI5.md). A batch that
// fits goes as before, by the same instructions.
//
// Exported (AAPCS64; matmul_range saves d8-d15, nothing else callee-saved is
// touched):
//   void  quant_x(const float *x, u64 v, u64 b0, u64 b1, u64 K)
//                              -> blocks b0 <= b < b1 of vector v's part of g_xq
//   void  matmul_range(const void *W, float *out, u64 K, u64 r0, u64 r1,
//                      u64 n, u64 stride)
//                              out[r] for r0 <= r < r1, for vectors 0 .. n - 1;
//                              vector v's out is v * stride bytes after out
//   void  matmul_list(const void *W, float *out, u64 K, const u32 *list,
//                     u64 c0, u64 c1)
//                              one vector: out[r] for each row r = list[c],
//                              c0 <= c < c1
//   void  dequant_x(float *out, u64 K)
//                              vector 0 of g_xq as the kernel takes it,
//                              values times their blocks' scales
//   void  dequant_row(const void *row, float *out, u64 K)
//   void  dot2_f32(const float *q0, const float *q1, const float *k,
//                  float *s0, float *s1, u64 npos, u64 n, float scale)
//                              for each of npos rows of k, n floats each:
//                              *s0++ = q0 . row * scale, *s1++ = q1 . row * scale
//   void  saxpy2_f32(float *o0, float *o1, const float *v,
//                    const float *s0, const float *s1, u64 npos, u64 n)
//                              for each of npos rows of v in turn:
//                              o0 += s0[row] * row, o1 += s1[row] * row, fused
// K and n are multiples of 32; K <= MAX_K.
//
// Assemble-time: EXACT=1 builds the verification kernel, which reproduces
// upstream's x86 arithmetic for every weight byte. The default kernel is a
// plain sdot. The two give the same bytes for weights in [-127, 127], which is
// all the exporter writes; they differ only for a weight of -128, where the
// x86 sign trick wraps.
//
// Numerics: float additions happen in upstream's order. Each row runs four
// 8-lane accumulators, one per block of a 128-byte group, reduced as
// (a0 + a1) + (a2 + a3), then within each half, then low half + high half.
// A NaN produced by overflow is negative on x86 and positive here; results
// are stored with x86's sign so the bytes match.
//
// Origin: alesha-pro/llm.asm shared/matmul.asm (FAST_Q8=1, FP16 scales) and
// its A64 translation jpr5/llm.asm aarch64/matmul.s @251f38d (the A64_EXACT
// kernel and "variant 1"), both MIT. Rewritten here for one format and one
// kernel: no FP32-scale path, no kernel selection, compact per-element loops
// outside the row kernel. See NOTICE.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "engine/constants.inc"

        .ifndef EXACT
        .equ    EXACT, 0
        .endif
        .equ    MAX_K, 16384
        .equ    XQ_ROW, MAX_K + MAX_K / 8       // g_xq: room for a vector of MAX_K
        .equ    CHUNK, 8192
        .equ    FIT, 0x10000                    // bytes of a batch's vectors that go
                                                // without tiles: the L1 cache's size
        .equ    TILE, 0xc000                    // bytes of g_xq a tile of vectors is
        .equ    RBLOCK, 0x40000                 // bytes of weights a block of rows is
        .equ    S_T, 0                          // the tiles' frame: vectors a tile,
        .equ    S_B0, 8                         // the block's first row, its end,
        .equ    S_B1, 16
        .equ    S_T0, 24                        // the tile's first vector
        .if     TILE < 2 * XQ_ROW
        .error  "a tile holds at least two vectors"
        .endif
// Accumulator n of 0..3 is the register pair (v2n, vn): v20-v23 hold the low
// four lanes, v0-v3 the high four.
//
// The Cortex-A76 converts four integers to floats (scvtf) once in two cycles,
// on one of its two vector pipes, and that alone held the kernel to 21 cycles
// for 128 weights. So the dot products are summed onto the bits of 1.5 x 2^23
// (v26): the register then reads as that float plus the sum, exactly, the sum
// being far below 2^22, and one fsub leaves the sum as scvtf would give it.
// Loads are ldr and ld1: ldp of two vector registers takes 1.4 cycles here.
// (tests/kbench.s measures both.)

// blk n, a, b: one 32-byte block, n of its group. x12 = weights, x13 =
// activations; va, vb hold v26 on entry and float(int8 dot products) after.
// acc n, a, b: accumulator n += those times v24.s[n]. A group's four come
// after its blocks, so that none waits in the queue for the scales.
.macro  blk n, a, b
        ldr     q4, [x13, #32 * \n]
        ldr     q5, [x13, #32 * \n + 16]
        ldr     q6, [x12, #32 * \n]
        ldr     q7, [x12, #32 * \n + 16]
        .if     EXACT
        cmlt    v31.16b, v4.16b, #0             // x86: |x| . sign(w, x), where
        abs     v4.16b, v4.16b                  // sign() negates w with wrap
        neg     v25.16b, v6.16b
        bit     v6.16b, v25.16b, v31.16b
        cmlt    v31.16b, v5.16b, #0
        abs     v5.16b, v5.16b
        neg     v25.16b, v7.16b
        bit     v7.16b, v25.16b, v31.16b
        .endif
        sdot    v\a\().4s, v4.16b, v6.16b
        sdot    v\b\().4s, v5.16b, v7.16b
        fsub    v\a\().4s, v\a\().4s, v26.4s
        fsub    v\b\().4s, v\b\().4s, v26.4s
.endm
.macro  acc n, a, b
        fmla    v2\n\().4s, v\a\().4s, v24.s[\n]
        fmla    v\n\().4s, v\b\().4s, v24.s[\n]
.endm

// The same for two vectors at once, a row's weights loaded once for both.
// half d, w, x, off: d += sixteen weights in w . the vector's sixteen at x + off.
// blk2 n, a, b, c, d: block n for the first vector (a, b) and the second (c, d);
// x13 and x9 are their activations. acc2: v24 and v31 are their scales.
.macro  half d, w, x, off
        ldr     q4, [\x, #\off]
        .if     EXACT
        cmlt    v25.16b, v4.16b, #0
        abs     v4.16b, v4.16b
        neg     v5.16b, v\w\().16b
        bsl     v25.16b, v5.16b, v\w\().16b
        sdot    v\d\().4s, v4.16b, v25.16b
        .else
        sdot    v\d\().4s, v4.16b, v\w\().16b
        .endif
.endm
.macro  blk2 n, a, b, c, d
        ldr     q6, [x12, #32 * \n]
        ldr     q7, [x12, #32 * \n + 16]
        half    \a, 6, x13, 32 * \n
        half    \b, 7, x13, 32 * \n + 16
        half    \c, 6, x9, 32 * \n
        half    \d, 7, x9, 32 * \n + 16
        fsub    v\a\().4s, v\a\().4s, v26.4s
        fsub    v\b\().4s, v\b\().4s, v26.4s
        fsub    v\c\().4s, v\c\().4s, v26.4s
        fsub    v\d\().4s, v\d\().4s, v26.4s
.endm
.macro  acc2 n, a, b, c, d, lo, hi
        fmla    v2\n\().4s, v\a\().4s, v24.s[\n]
        fmla    v\n\().4s, v\b\().4s, v24.s[\n]
        fmla    v\lo\().4s, v\c\().4s, v31.s[\n]
        fmla    v\hi\().4s, v\d\().4s, v31.s[\n]
.endm
// rsum: a row's eight accumulators to one float in w5, upstream's order.
.macro  rsum l0, l1, l2, l3, h0, h1, h2, h3
        fadd    v\l0\().4s, v\l0\().4s, v\l1\().4s  // (a0 + a1) + (a2 + a3)
        fadd    v\h0\().4s, v\h0\().4s, v\h1\().4s
        fadd    v\l2\().4s, v\l2\().4s, v\l3\().4s
        fadd    v\h2\().4s, v\h2\().4s, v\h3\().4s
        fadd    v\l0\().4s, v\l0\().4s, v\l2\().4s
        fadd    v\h0\().4s, v\h0\().4s, v\h2\().4s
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

// maxsel a, b: a = a > b ? a : b, as x86 maxps (b on NaN). Uses v24.
.macro  maxsel a, b
        fcmgt   v24.4s, \a\().4s, \b\().4s
        bif     \a\().16b, \b\().16b, v24.16b
.endm

        .text

// ----------------------------------------------------------------------------
// void quant_x(const float *x, u64 v, u64 b0, u64 b1, u64 K)
// Per 32-value block: scale = max|x| / 127, value = round(x 127 / max|x|),
// clamped to [-127, 127]. The maximum is taken in upstream's order so that a
// NaN among the inputs selects the same value.
// ----------------------------------------------------------------------------
fn quant_x
        adrl    x11, g_xq
        add     x9, x4, x4, lsr #3              // a vector: K values, K/32 scales
        madd    x11, x1, x9, x11
        add     x12, x11, x4
        add     x11, x11, x2, lsl #5
        add     x12, x12, x2, lsl #2
        add     x0, x0, x2, lsl #7
        ldr     s25, k_inv127
        mov     w9, #127
        scvtf   s26, w9
        movi    v27.16b, #0x81                  // -127
        movi    v28.4s, #0x4f, lsl #24          // 2^31 as a float
        movi    v29.4s, #0x80, lsl #24          // INT32_MIN
        subs    x10, x3, x2
        b.ls    4f
1:      ldp     q0, q1, [x0]
        ldp     q2, q3, [x0, #32]
        ldp     q4, q5, [x0, #64]
        ldp     q6, q7, [x0, #96]
        .irp    r, 0, 1, 2, 3, 4, 5, 6, 7
        fabs    v\r\().4s, v\r\().4s
        .endr
        maxsel  v0, v2
        maxsel  v1, v3
        maxsel  v4, v6
        maxsel  v5, v7
        maxsel  v0, v4
        maxsel  v1, v5
        maxsel  v0, v1
        ext     v1.16b, v0.16b, v0.16b, #8
        maxsel  v0, v1
        mov     s1, v0.s[1]
        fcmp    s0, s1
        fcsel   s0, s0, s1, gt                  // max |x|
        fmul    s1, s0, s25
        str     s1, [x12], #4
        movi    d30, #0                         // multiplier, 0 for an all-zero block
        fcmp    s0, #0.0
        b.le    2f
        fdiv    s30, s26, s0
2:      mov     w13, #8
3:      ldr     q0, [x0], #16
        fmul    v0.4s, v0.4s, v30.s[0]
        fcvtns  v1.4s, v0.4s
        fcmgt   v0.4s, v28.4s, v0.4s            // x86 cvtps2dq: INT32_MIN unless
        bif     v1.16b, v29.16b, v0.16b         // the value is below 2^31
        sqxtn   v1.4h, v1.4s
        sqxtn   v1.8b, v1.8h
        smax    v1.8b, v1.8b, v27.8b
        str     s1, [x11], #4
        subs    w13, w13, #1
        b.ne    3b
        subs    x10, x10, #1
        b.ne    1b
4:      ret

// ----------------------------------------------------------------------------
// void matmul_range(const void *W, float *out, u64 K, u64 r0, u64 r1,
//                   u64 n, u64 stride)
// Reads g_xq. Rows are independent: any split of [0, M) into ranges gives
// the same bytes.
// x19 W, x20 out, x21 K, x22 first row of the chunk, x23 r1, x24 its end,
// x25 n, x26 stride, x27 vector, x28 the vectors taken alone.
// ----------------------------------------------------------------------------
fn matmul_range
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
        b       90f                             // to the tiles if the batch is large;
0:      tst     x21, #127                       // x28 = n & 1. Vectors taken alone: the
        csel    x28, x28, x25, eq               // odd one, or all of them when K is not
1:      cmp     x22, x23                        // in whole groups; the rest go in twos
        b.hs    3f
        add     x9, x21, x21, lsr #4            // rows in a chunk: at least one
        mov     x10, #CHUNK
        udiv    x24, x10, x9
        cmp     x24, #0
        cinc    x24, x24, eq
        add     x24, x22, x24
        cmp     x24, x23
        csel    x24, x24, x23, lo
        mov     x27, #0
2:      mov     x0, x19
        madd    x1, x27, x26, x20
        mov     x2, x21
        mov     x3, x22
        mov     x4, x24
        mov     x7, x27
        cmp     x27, x28
        b.hs    4f
        bl      rows
        add     x27, x27, #1
        b       5f
4:      bl      rows2
        add     x27, x27, #2
5:      cmp     x27, x25
        b.lo    2b
        mov     x22, x24
        b       1b
3:      ldp     d14, d15, [sp, #144]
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

// The tiles. The odd vector is in the first tile and is taken first, as above.
// This is linked after everything else (link.ld), so that writing it moved no
// kernel.
        .pushsection .late, "ax"
90:     and     x28, x25, #1
        add     x9, x21, x21, lsr #3            // a vector's bytes, and the batch's
        mul     x10, x9, x25
        mov     x11, #FIT
        tst     x21, #127
        ccmp    x10, x11, #0, eq
        b.ls    0b                              // it fits, or K is not in whole groups
        sub     sp, sp, #32
        mov     x10, #TILE                      // vectors in a tile: an even number
        udiv    x10, x10, x9
        and     x10, x10, #~1
        str     x10, [sp, #S_T]
        cmp     x22, x23
        b.hs    97f
91:     add     x9, x21, x21, lsr #4            // rows in a block
        mov     x10, #RBLOCK
        udiv    x10, x10, x9
        add     x10, x22, x10
        cmp     x10, x23
        csel    x10, x10, x23, lo
        stp     x22, x10, [sp, #S_B0]
        mov     x29, #0
92:     str     x29, [sp, #S_T0]                // the next tile of vectors
        ldr     x9, [sp, #S_T]
        add     x29, x29, x9
        orr     x29, x29, x28
        cmp     x29, x25
        csel    x29, x29, x25, lo
        ldr     x22, [sp, #S_B0]                // through the block's rows again
93:     add     x9, x21, x21, lsr #4            // rows in a chunk: at least one
        mov     x10, #CHUNK
        udiv    x24, x10, x9
        cmp     x24, #0
        cinc    x24, x24, eq
        add     x24, x22, x24
        ldr     x10, [sp, #S_B1]
        cmp     x24, x10
        csel    x24, x24, x10, lo
        ldr     x27, [sp, #S_T0]
94:     mov     x0, x19
        madd    x1, x27, x26, x20
        mov     x2, x21
        mov     x3, x22
        mov     x4, x24
        mov     x7, x27
        cmp     x27, x28
        b.hs    95f
        bl      rows
        add     x27, x27, #1
        b       96f
95:     bl      rows2
        add     x27, x27, #2
96:     cmp     x27, x29
        b.lo    94b
        mov     x22, x24                        // the block's next chunk
        ldr     x10, [sp, #S_B1]
        cmp     x22, x10
        b.lo    93b
        cmp     x29, x25                        // the next tile
        b.lo    92b
        cmp     x22, x23                        // the next block
        b.lo    91b
97:     add     sp, sp, #32
        b       3b
        .popsection

// ----------------------------------------------------------------------------
// void matmul_list(const void *W, float *out, u64 K, const u32 *list, u64 c0,
//                  u64 c1)
// x19 W, x20 out, x21 K, x22 c, x23 c1, x24 list.
// ----------------------------------------------------------------------------
fn matmul_list
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x24, x3
        mov     x22, x4
        mov     x23, x5
1:      cmp     x22, x23
        b.hs    2f
        ldr     w3, [x24, x22, lsl #2]
        add     x22, x22, #1
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        add     x4, x3, #1
        mov     x7, #0
        bl      rows
        b       1b
2:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// ----------------------------------------------------------------------------
// void dequant_x(float *out, u64 K)
// ----------------------------------------------------------------------------
fn dequant_x
        adrl    x9, g_xq
        add     x10, x9, x1
1:      ld1r    {v1.4s}, [x10], #4
        mov     w11, #2
2:      ldr     q0, [x9], #16
        sxtl    v2.8h, v0.8b
        sxtl2   v3.8h, v0.16b
        sxtl    v4.4s, v2.4h
        sxtl2   v5.4s, v2.8h
        sxtl    v6.4s, v3.4h
        sxtl2   v7.4s, v3.8h
        .irp    r, 4, 5, 6, 7
        scvtf   v\r\().4s, v\r\().4s
        fmul    v\r\().4s, v\r\().4s, v1.4s
        .endr
        stp     q4, q5, [x0], #32
        stp     q6, q7, [x0], #32
        subs    w11, w11, #1
        b.ne    2b
        subs    x1, x1, #32
        b.ne    1b
        ret

// rows: out x1 [r] = row r of W x0 . vector x7, for x3 <= r < x4; K x2.
// Uses x3-x17.
rows:   adrl    x9, g_xq
        add     x5, x2, x2, lsr #3
        madd    x7, x7, x5, x9                  // the vector's values and scales
        sub     x6, x4, x3                      // rows to do
        mov     x17, x30
        add     x1, x1, x3, lsl #2
        add     x10, x2, x2, lsr #4             // bytes between rows
        madd    x11, x3, x10, x0                // first row
        and     x8, x2, #~127                   // bytes in whole 128-byte groups
        adr     x3, k_magic
        ldr     q26, [x3]                       // x3, x4 are free from here
1:      mov     x12, x11                        // weights
        add     x15, x11, x2                    // their scales
        mov     x13, x7
        add     x16, x7, x2
        .irp    r, 0, 1, 2, 3, 20, 21, 22, 23
        movi    v\r\().2d, #0
        .endr
        add     x14, x11, x8
        cmp     x12, x14
        b.hs    3f
2:      add     x5, x12, x2                     // upstream's prefetch address
        prfm    pldl1keep, [x5]
        prfm    pldl1keep, [x5, #64]
        ldr     d24, [x15], #8
        fcvtl   v24.4s, v24.4h
        ldr     q25, [x16], #16
        fmul    v24.4s, v24.4s, v25.4s          // weight scale x activation scale
        ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x3]
        ld1     {v27.16b, v28.16b, v29.16b, v30.16b}, [x3]
        blk     0, 16, 17
        blk     1, 18, 19
        blk     2, 27, 28
        blk     3, 29, 30
        acc     0, 16, 17
        acc     1, 18, 19
        acc     2, 27, 28
        acc     3, 29, 30
        add     x12, x12, #128
        add     x13, x13, #128
        cmp     x12, x14
        b.lo    2b
3:      add     x14, x11, x2                    // blocks past the last group
4:      cmp     x12, x14                        // all go to accumulator 0
        b.hs    5f
        ldr     h24, [x15], #2
        fcvt    s24, h24
        ldr     s25, [x16], #4
        fmul    s24, s24, s25
        ld1     {v16.16b, v17.16b}, [x3]
        blk     0, 16, 17
        acc     0, 16, 17
        add     x12, x12, #32
        add     x13, x13, #32
        b       4b
5:      rsum    20, 21, 22, 23, 0, 1, 2, 3
        str     w5, [x1], #4
        add     x11, x11, x10
        subs    x6, x6, #1
        b.ne    1b
        ret     x17

// rows2: the same for vectors x7 and x7 + 1, the second's out x26 bytes after
// the first's; K a multiple of 128. Each vector's arithmetic is rows' own.
// No prefetch: a chunk a pair meets first comes as fast without (docs/RPI5.md).
// Uses x3-x17, v8-v15.
rows2:  adrl    x9, g_xq
        add     x17, x2, x2, lsr #3
        madd    x7, x7, x17, x9
        sub     x6, x4, x3
        add     x1, x1, x3, lsl #2
        add     x10, x2, x2, lsr #4
        madd    x11, x3, x10, x0
        adr     x3, k_magic
        ldr     q26, [x3]
1:      mov     x12, x11                        // weights
        add     x15, x11, x2                    // their scales
        mov     x13, x7
        add     x16, x7, x2
        add     x9, x7, x17                     // the second vector
        add     x4, x9, x2
        mov     x14, x15
        .irp    r, 0, 1, 2, 3, 20, 21, 22, 23, 8, 9, 10, 11, 12, 13, 14, 15
        movi    v\r\().2d, #0
        .endr
2:      ldr     d24, [x15], #8
        fcvtl   v24.4s, v24.4h
        ldr     q25, [x16], #16
        ldr     q31, [x4], #16
        fmul    v31.4s, v24.4s, v31.4s
        fmul    v24.4s, v24.4s, v25.4s
        ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x3]
        ld1     {v27.16b, v28.16b, v29.16b, v30.16b}, [x3]
        blk2    0, 16, 17, 27, 28
        blk2    1, 18, 19, 29, 30
        acc2    0, 16, 17, 27, 28, 8, 12
        acc2    1, 18, 19, 29, 30, 9, 13
        ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x3]
        ld1     {v27.16b, v28.16b, v29.16b, v30.16b}, [x3]
        blk2    2, 16, 17, 27, 28
        blk2    3, 18, 19, 29, 30
        acc2    2, 16, 17, 27, 28, 10, 14
        acc2    3, 18, 19, 29, 30, 11, 15
        add     x12, x12, #128
        add     x13, x13, #128
        add     x9, x9, #128
        cmp     x12, x14
        b.lo    2b
        rsum    8, 9, 10, 11, 12, 13, 14, 15
        str     w5, [x1, x26]
        rsum    20, 21, 22, 23, 0, 1, 2, 3
        str     w5, [x1], #4
        add     x11, x11, x10
        subs    x6, x6, #1
        b.ne    1b
        ret

// ----------------------------------------------------------------------------
// void dequant_row(const void *row, float *out, u64 K)      out = row as floats
// ----------------------------------------------------------------------------
fn dequant_row
        add     x9, x0, x2                      // scales
        lsr     x10, x2, #5
        cbz     x10, 3f
1:      ldr     h4, [x9], #2
        fcvt    s4, h4
        mov     w11, #8
2:      ldr     s0, [x0], #4
        sxtl    v0.8h, v0.8b
        sxtl    v0.4s, v0.4h
        scvtf   v0.4s, v0.4s
        fmul    v0.4s, v0.4s, v4.s[0]
        str     q0, [x1], #16
        subs    w11, w11, #1
        b.ne    2b
        subs    x10, x10, #1
        b.ne    1b
3:      ret

// ----------------------------------------------------------------------------
// void dot2_f32(const float *q0, const float *q1, const float *k,
//               float *s0, float *s1, u64 npos, u64 n, float scale)
// Attention's scores for two query heads that read one kv head: each row of
// k is loaded once for both. Each dot product is upstream's: eight
// accumulators of four lanes, a block of 32 floats to a turn, the low and
// high lanes' sums added before the lanes are; a NaN from overflow is given
// x86's sign. Uses x0-x10, v0-v7,
// v16-v29, v31.
// ----------------------------------------------------------------------------
.macro  dot2 n, a, b
        ldr     q4, [x7, #32 * \n]
        ldr     q5, [x7, #32 * \n + 16]
        ldr     q28, [x8, #32 * \n]
        ldr     q29, [x8, #32 * \n + 16]
        ldr     q6, [x2, #32 * \n]
        ldr     q7, [x2, #32 * \n + 16]
        fmla    v2\n\().4s, v4.4s, v6.4s
        fmla    v\n\().4s, v5.4s, v7.4s
        fmla    v\a\().4s, v28.4s, v6.4s
        fmla    v\b\().4s, v29.4s, v7.4s
.endm
// dsum: w7 = bits of the scaled sum of eight accumulators, a0-a3 the low
// lanes' and b0-b3 the high lanes'.
.macro  dsum a0, a1, a2, a3, b0, b1, b2, b3
        fadd    v\a0\().4s, v\a0\().4s, v\a1\().4s
        fadd    v\b0\().4s, v\b0\().4s, v\b1\().4s
        fadd    v\a2\().4s, v\a2\().4s, v\a3\().4s
        fadd    v\b2\().4s, v\b2\().4s, v\b3\().4s
        fadd    v\a0\().4s, v\a0\().4s, v\a2\().4s
        fadd    v\b0\().4s, v\b0\().4s, v\b2\().4s
        fadd    v\a0\().4s, v\a0\().4s, v\b0\().4s
        faddp   v\a0\().4s, v\a0\().4s, v\a0\().4s
        faddp   s\a0, v\a0\().2s
        fmul    s\a0, s\a0, s31
        fmov    w7, s\a0
        orr     w8, w7, #0x80000000
        cmp     w7, w9
        csel    w7, w8, w7, eq
.endm

fn dot2_f32
        mov     v31.16b, v0.16b
        mov     w9, #0x7fc00000
1:      mov     x7, x0
        mov     x8, x1
        mov     x10, x6
        .irp    r, 0, 1, 2, 3, 20, 21, 22, 23, 16, 17, 18, 19, 24, 25, 26, 27
        movi    v\r\().2d, #0
        .endr
2:      dot2    0, 24, 16
        dot2    1, 25, 17
        dot2    2, 26, 18
        dot2    3, 27, 19
        add     x7, x7, #128
        add     x8, x8, #128
        add     x2, x2, #128
        subs    x10, x10, #32
        b.ne    2b
        dsum    20, 21, 22, 23, 0, 1, 2, 3
        str     w7, [x3], #4
        dsum    24, 25, 26, 27, 16, 17, 18, 19
        str     w7, [x4], #4
        subs    x5, x5, #1
        b.ne    1b
        ret

// ----------------------------------------------------------------------------
// void saxpy2_f32(float *o0, float *o1, const float *v,
//                 const float *s0, const float *s1, u64 npos, u64 n)
// Attention's outputs for the same two heads: 32 floats of each output stay
// in registers while every row's part of v is added, so a row costs its
// loads and the multiply-adds and no stores. An element still takes the
// rows in order. Uses x0-x10, x17, v0-v7, v16-v29.
// ----------------------------------------------------------------------------
.macro  sx2 t, a, b
        fmla    v\a\().4s, v\t\().4s, v24.s[0]
        fmla    v\b\().4s, v\t\().4s, v25.s[0]
.endm
.macro  sx8 o, a0, a1, a2, a3, b0, b1, b2, b3
        ldr     q26, [x8, #\o]
        ldr     q27, [x8, #\o + 16]
        ldr     q28, [x8, #\o + 32]
        ldr     q29, [x8, #\o + 48]
        sx2     26, \a0, \b0
        sx2     27, \a1, \b1
        sx2     28, \a2, \b2
        sx2     29, \a3, \b3
.endm

fn saxpy2_f32
        lsl     x7, x6, #2                      // bytes in a row of v
1:      ldp     q0, q1, [x0]
        ldp     q2, q3, [x0, #32]
        ldp     q4, q5, [x0, #64]
        ldp     q6, q7, [x0, #96]
        ldp     q16, q17, [x1]
        ldp     q18, q19, [x1, #32]
        ldp     q20, q21, [x1, #64]
        ldp     q22, q23, [x1, #96]
        mov     x8, x2
        mov     x9, x3
        mov     x10, x4
        mov     x17, x5
2:      ldr     s24, [x9], #4
        ldr     s25, [x10], #4
        sx8     0, 0, 1, 2, 3, 16, 17, 18, 19
        sx8     64, 4, 5, 6, 7, 20, 21, 22, 23
        add     x8, x8, x7
        subs    x17, x17, #1
        b.ne    2b
        stp     q0, q1, [x0]
        stp     q2, q3, [x0, #32]
        stp     q4, q5, [x0, #64]
        stp     q6, q7, [x0, #96]
        stp     q16, q17, [x1]
        stp     q18, q19, [x1, #32]
        stp     q20, q21, [x1, #64]
        stp     q22, q23, [x1, #96]
        add     x0, x0, #128
        add     x1, x1, #128
        add     x2, x2, #128
        subs    x6, x6, #32
        b.ne    1b
        ret

        .section .rodata
        .balign 4
k_inv127:       .word   0x3c010204              // 1/127
        .balign 64
k_magic:        .fill   16, 4, 0x4b400000       // 1.5 x 2^23, for four registers

// g_xq's address is fixed, 0x740 after a multiple of 128 KiB: a decoded
// token's matmuls take their weights from memory on one core, and how fast
// they come depends on where the vector they are multiplied by lies. Not on
// what lies around it (docs/RPI5.md, 12 Dec 2026).
        .bss
        .balign 131072
        .space  0x740
g_xq:   .space  XQ_ROW * BATCH                  // per vector: K values, K/32 scales
