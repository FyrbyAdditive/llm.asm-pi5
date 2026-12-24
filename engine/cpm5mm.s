// ============================================================================
// engine/cpm5mm.s -- MiniCPM5's weights, the vendor's Q4_K and Q6_K rows, times
// quantised activation vectors; its embedding's rows; its rotation. Only in
// the images for MiniCPM5-1B and MiniCPM5-2B (MODEL=cpm5-1b, cpm5-2b;
// docs/DESIGN.md, D27), where engine/lfm3mm.s is in LFM3's, with that file's
// exports and two more; and in Qwen3.5's (assembled with Q35; D28), which
// have Q5_K rows besides and take a token's embedding from a 6-bit row. And
// in Qwen3-4B's (MODEL=4b; D30), whose file has MiniCPM5's two kinds of row:
// its embedding is the output layer's 6-bit rows too (an emb_row6 of its own
// for emb_row4), and its rotation is engine/lfm3x.s's.
//
// A 4-bit row is K/2 bytes of codes and then 16 bytes for each 256 weights:
// twelve of 6-bit scales sc and minima m, one of each for a sub-block of 32
// (the vendor's bytes), and two fp16, d and dmin. A weight is
// d x sc x code - dmin x m, and rows are K/2 + K/16 bytes apart (.asmbin v8,
// tools/cpm5_export.py). The codes lie as engine/lfm3mm.s's do, 64 bytes for
// each four sub-blocks: byte 16i + 4l + t, each of i, l and t 0 to 3, holds
// weight 8i + t of sub-block l in its low half and weight 8i + 4 + t of that
// sub-block in its high half.
//
// A 6-bit row is 3K/4 bytes of values, then 16 bytes of scales for each 256,
// one a sixteen, then K/256 fp16 d: a weight is d x sc x (q - 32), and rows
// are 3K/4 + K/16 + K/128 bytes apart. A value is q - 32 in six bits, and
// four sixteens of them, A, B, C and D, lie in three sixteens of bytes: a
// byte of the first is A's value over D's low two bits, of the second D's
// middle two bits over B's value, of the third D's top two over C's. A
// sixteen comes out of them as four times its values (six6), which a sum
// then is and the conversion to a float takes off. Sixteen m of a 128
// weights, m 0 to 7, has at 4l + t, l and t 0 to 3, weight 32l + 4m + t; the
// first four are packed together and then the last four. A 256's scales lie
// for each of its halves the four even sixteens' and then the four odd ones'.
// The output layer is 6-bit rows as any other's.
//
// A 5-bit row (Qwen3.5's, .asmbin v9, tools/q35_export.py) is 176 bytes for
// each 256 weights: 128 of the codes' low four bits, as a 4-bit row's 128
// lie; 32 of their top bits, each the other way up, the four bytes at 4i for
// the sixteen bytes of low bits at 16i: byte 4i + l has at bit t weight
// 8i + t of sub-block l and at bit 4 + t weight 8i + 4 + t; and the 4-bit
// row's 16 bytes. Rows are K/2 + K/8 + K/16 bytes apart. A sixteen of codes
// comes out as code - 16, a signed byte: the low half and, where the top bit
// lies the other way up, sixteen less; the sum is then short by 16 times the
// sub-block's sum of values, which the vector has, and that is added.
//
// The activation vector is quantised here (quant_x) into g_xt, a scale for
// each 256 values. One on its own, which a decoded token is and the last of a
// batch one more than fours, lies in the rows' order, 288 bytes for each 256
// values: for each half sixteen m, 0 to 7, holding values 32l + 4m to
// 32l + 4m + 3 of each of its four sub-blocks l in turn, so that each lane of
// a dot product is one sub-block; then the eight sub-blocks' sums of values,
// int16, the last four first; then the scale. The others lie four vectors
// together, where the first of them would: a sixteen for each four values in
// their order, four bytes of each vector, so that a lane is a vector. Their
// sub-blocks' sums are in g_xs, floats, sub-block j's for vector v at [j][v],
// and their scales in g_xd, 256 b's at [b][v].
//
// Exported (AAPCS64):
//   void  quant_x(const float *x, u64 v, u64 b0, u64 b1, u64 K, u64 n)
//                              the 256s b0 <= b < b1 of vector v, one of n
//   void  matmul4_range(const void *W, float *out, u64 K, u64 r0, u64 r1,
//                       u64 n, u64 stride)
//                              out[r] for r0 <= r < r1 of 4-bit rows, for
//                              vectors 0 .. n - 1; vector v's out is
//                              v * stride bytes after out
//   void  matmul6_range(the same)      for 6-bit rows
//   void  emb_row4(const void *row, float *out, u64 K)
//                              a row of the embedding, the vendor's Q4_K
//                              blocks, as floats
//   void  rope_pairs(float *vec, const float *cos, const float *sin, u64 heads)
//                              each head's 64 pairs turned by the position's
//                              angles
//   g_xt, g_xs, g_xd           as said
// and with Q35, in the place of the last two routines:
//   void  matmul5_range(the same as matmul4_range)    for 5-bit rows
//   void  emb_row6(const void *row, float *out, u64 K)
//                              a 6-bit row as floats: the embedding is the
//                              output layer
// (Qwen3-4B's image has an emb_row6 in their place and no 5-bit rows.)
// K is a multiple of 256, K <= MAX_K.
//
// Numerics: llama.cpp's on a CPU for these rows (D27). The vector as its
// Q8_K: per 256, iscale = 127 / the largest size, a value x iscale rounded
// to the nearest whole number once, the product not rounded first; the
// scale 1 / iscale. (llama.cpp has -127 over the first largest value as it is
// signed: where that is positive every value and the scale change sign, and
// no product here changes.) Per 256 of a 4-bit row, in order,
//   S = d x the vector's scale                                rounded
//   for each two sub-blocks j, j + 1:
//     I = sc_j x (the sum of code x value over j) + the same of j + 1
//     acc += float(I) x S                                     fused
//   acc -= float(the sum over j of m_j x (the sum of j's values))
//          x (dmin x the vector's scale)                      each rounded
// and of a 6-bit row
//   I = the sum over its sixteens of sc x (the sum of (q - 32) x value)
//   acc += float(I) x S, S as above                           fused,
// or the product rounded and then added: llama.cpp takes the vectors of a
// call four at a time and the two or three left over alone, and rounds the
// product for the fours. A vector here is one or the other by where it was in
// the call (g_ctx's CTX_TURN_I and CTX_TURN_N, engine/cpm5.s), and the pass
// has its vectors of the first kind in fours from its first. The 4-bit sums
// are exact in a float, so however they are taken the bits are llama.cpp's;
// the 6-bit sum I is exact as an integer. A 5-bit row's sums are a 4-bit
// row's with codes to 31 (ggml_gemv_q5_K_8x4_q8_K), and as exact.
//
// Origin: rewritten from llama.cpp (MIT) ggml/src/ggml-cpu/arch/arm/repack.cpp
// (ggml_gemv_q4_K_8x4_q8_K, ggml_gemm_q4_K_8x4_q8_K, ggml_gemv_q6_K_8x4_q8_K,
// ggml_gemm_q6_K_8x4_q8_K, and for Qwen3.5 ggml_gemv_q5_K_8x4_q8_K and
// ggml_gemm_q5_K_8x4_q8_K), ggml/src/ggml-cpu/repack.cpp
// (ggml_quantize_mat_q8_K_4x4), ggml/src/ggml-quants.c (dequantize_row_q4_K,
// quantize_row_q8_K_ref) and ggml/src/ggml-cpu/ops.cpp (the rotation of
// adjacent pairs), whose sums these are, taken this tree's way. The frame is
// engine/lfm3mm.s's: the rows in chunks for a batch, a chunk opened once on
// the stack for every vector, and the next chunk asked for while this one is
// used. See NOTICE.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "engine/constants.inc"

// CHUNK4: weights opened at a time for a batch, an even number of rows; no
// less than twice MAX_K. Two rows at a time for SMALL4 vectors or fewer.
// CHUNK6: 6-bit weights opened at a time, a byte each, no less than twice the
// model's widest row. FL4: a 256's floats in an opened chunk. SCR4: the
// chunk, no less than CHUNK4 + CHUNK4 / 256 * FL4, in whole 4 KiB, and SCR6
// likewise. PF4, PF6: how far ahead a row's bytes are asked for.
// The 2B's chunk is its own: a prompt at 69.75 tok/s with 16384, 68.45 with
// the 1B's, whose own prompt is 186.2 with 24576 and 182.5 with 16384
// (docs/RPI5.md, 21 Dec 2026). Qwen3-4B's rows are up to 9,728 wide, so
// both its chunks are 24,576, the least in whole 8,192s that holds two; not
// timed.
        .ifdef  Q3_4B
        .equ    MAX_K, 9728
        .else
        .ifdef  Q35
        .equ    MAX_K, 9216                     // (Qwen3.5-4B's feed-forward)
        .else
        .equ    MAX_K, 8192
        .endif
        .endif
        .ifdef  CPM5_2B
        .equ    CHUNK4, 16384
        .equ    SCR4, 24576
        .else
        .equ    CHUNK4, 24576
        .equ    SCR4, 32768
        .endif
        .equ    SMALL4, 6
        .ifdef  Q3_4B
        .equ    CHUNK6, 24576
        .equ    SCR6, 32768
        .else
        .ifdef  Q35_4B
        .equ    CHUNK6, 20480                   // (two of its feed-forward's rows)
        .equ    SCR6, 28672
        .else
        .ifdef  Q35_MTP
        .ifdef  Q35_2B
        .equ    CHUNK6, 12288                   // (with the head: two of the 2B's
        .equ    SCR6, 16384                     // widest rows,
        .else
        .equ    CHUNK6, 8192                    // and of the 0.8B's)
        .equ    SCR6, 12288
        .endif
        .else
        .equ    CHUNK6, 16384
        .equ    SCR6, 24576
        .endif
        .endif
        .endif
        .equ    FL6, 80
        .equ    XS_ROW, BATCH * 4
        .ifdef  Q3_4B                           // g_xs: Qwen3-4B's in whole 4 KiB, so that
        .equ    XS_SIZE, (MAX_K / 32 * XS_ROW + 4095) & ~4095   // one add finds g_xd from it
        .else
        .equ    XS_SIZE, MAX_K / 32 * XS_ROW
        .endif
        .equ    FL4, 80
        .equ    PF4, 3072
        .equ    EACH4, 16384                    // weights at a time for a decoded token and one guess
        .equ    PF6, 3072

// A batch, on the chunk open4 left on the stack: a row's codes a byte each, K
// bytes, and CHUNK4 on, for each of its 256s, FL4 bytes of floats: sc of its
// eight sub-blocks, m of the eight, d and dmin. rows4x4 and rows4x1: out
// x1 [r] for rows x3 <= r < x4 of the chunk, of which x3 is the first; K x2;
// a vector's out is x26 bytes after the one before's. At each row they
// prefetch the x29 bytes at x8 into the L2 cache and move x8 past them
// (matmul4_range).
//
// rows4x4: the four vectors from x7, a multiple of four, of which the first
// x13 are there, two at least. A sixteen of the chunk is four weights of
// each of four sub-blocks, so the dot product by element l is sub-block l's
// for the four vectors at once, a lane a vector. A sub-block's sum starts at
// the bits of 2^23 + 2^16 and one fsub then leaves the float (the sum is
// less than 2^16 either way): an scvtf has one pipe on the Cortex-A76. Two
// rows go at a time, this one and the next (a last odd row with itself), each
// sixteen of values read once for both.
// Sums v10-v13 and v24-v27, running sums v0 and v1, S v2 and v3, the rows'
// scales v28 and v29, the vectors' scale v16.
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
// chain4 acc, s, sc, a, b, c, e: four sub-blocks' sums a, b, c, e by their
// scales sc, two and two, each pair by S onto the running sum, in order.
.macro  chain4 acc, s, sc, a, b, c, e
        fsub    v\a\().4s, v\a\().4s, v7.4s
        fsub    v\b\().4s, v\b\().4s, v7.4s
        fsub    v\c\().4s, v\c\().4s, v7.4s
        fsub    v\e\().4s, v\e\().4s, v7.4s
        fmul    v4.4s, v\a\().4s, v\sc\().s[0]
        fmul    v30.4s, v\c\().4s, v\sc\().s[2]
        fmla    v4.4s, v\b\().4s, v\sc\().s[1]
        fmla    v30.4s, v\e\().4s, v\sc\().s[3]
        fmla    v\acc\().4s, v4.4s, v\s\().4s
        fmla    v\acc\().4s, v30.4s, v\s\().4s
.endm
// half4 o: four sub-blocks of both rows, their scales o bytes into the
// 256's floats.
.macro  half4 o
        ldr     q28, [x15, #\o]
        ldr     q29, [x12, #\o]
        mov     v10.16b, v7.16b
        mov     v11.16b, v7.16b
        mov     v12.16b, v7.16b
        mov     v13.16b, v7.16b
        mov     v24.16b, v7.16b
        mov     v25.16b, v7.16b
        mov     v26.16b, v7.16b
        mov     v27.16b, v7.16b
        step4   0
        step4   1
        step4   2
        step4   3
        step4   4
        step4   5
        step4   6
        step4   7
        add     x3, x3, #128
        add     x11, x11, #128
        add     x10, x10, #512
        chain4  0, 2, 28, 10, 11, 12, 13
        chain4  1, 3, 29, 24, 25, 26, 27
.endm
// out4 acc: the running sum's first x13 lanes to x5 and on, x26 apart.
.macro  out4 acc
        st1     {v\acc\().s}[0], [x5], x26
        cmp     x13, #2
        b.lo    7f
        st1     {v\acc\().s}[1], [x5], x26
        b.eq    7f
        st1     {v\acc\().s}[2], [x5], x26
        cmp     x13, #3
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
// scales4 r: the sixteen bytes v\r of a 256 of a 4-bit row, of which the
// first twelve are its scales and minima as the vendor packs them: v22 sc 0
// to 3 and m 0 to 3, v23 sc 4 to 7 in its low half, v24 m 4 to 7 in its low
// half, 16 bits each. v25 has 0x0f a byte and v26 0x3f. Uses v17-v21.
.macro  scales4 r
        and     v22.16b, v\r\().16b, v26.16b
        ushr    v17.16b, v\r\().16b, #6
        shl     v17.16b, v17.16b, #4            // the top two bits of sc 4-7 and m 4-7
        and     v18.16b, v\r\().16b, v25.16b
        ushr    v19.16b, v\r\().16b, #4
        ext     v20.16b, v17.16b, v17.16b, #8
        ext     v21.16b, v17.16b, v17.16b, #12
        orr     v18.16b, v18.16b, v20.16b
        orr     v19.16b, v19.16b, v21.16b
        uxtl    v22.8h, v22.8b
        uxtl2   v23.8h, v18.16b
        uxtl2   v24.8h, v19.16b
.endm

        .text

// ----------------------------------------------------------------------------
// void quant_x(const float *x, u64 v, u64 b0, u64 b1, u64 K, u64 n)
// llama.cpp's quantize_row_q8_K, sign apart (above). The product and the add
// that rounds it are one fused step, as GCC compiles llama.cpp's: the add of
// 1.5 x 2^23 leaves the whole number in the float's low bits.
// x15 is where the sub-block's first four values go, the next four 16 bytes
// on; x12 is 1 for a vector on its own, whose sub-block ends 124 bytes before
// the next one's place in its half, and 0 for one of four, whose next
// sub-block is where this one ends; x14 and x13 its place in g_xs and g_xd.
// ----------------------------------------------------------------------------
fn quant_x
        adrl    x15, g_xt
        add     x9, x4, x4, lsr #3
        .ifdef  Q35_MTP
        cmp     x5, #2                          // (and both rows of a decoded token
        b.ne    60f                             // with one guess: matmul4_range)
        adrl    x10, g_ctx
        ldr     x10, [x10, #CTX_S]
        tbnz    x10, #8, 6f
60:
        .endif
        sub     x10, x5, #1                     // on its own: the last of a count
        cmp     x1, x10                         // that is one more than fours
        and     x10, x5, #3
        ccmp    x10, #1, #0, eq
        b.eq    6f
        and     x10, x1, #~3                    // one of four: the four's sixteens,
        madd    x15, x10, x9, x15               // 1024 bytes a 256, and its lane
        add     x15, x15, x2, lsl #10
        and     x10, x1, #3
        add     x15, x15, x10, lsl #2
        mov     x12, #0
        b       7f
6:      madd    x15, x1, x9, x15
        mov     x10, #288
        madd    x15, x2, x10, x15
        mov     x12, #1
7:      adrl    x14, g_xs
        mov     x9, #XS_ROW
        lsl     x10, x2, #3
        madd    x14, x10, x9, x14
        add     x14, x14, x1, lsl #2
        adrl    x13, g_xd
        madd    x13, x2, x9, x13
        add     x13, x13, x1, lsl #2
        add     x0, x0, x2, lsl #10
        mov     w9, #127
        scvtf   s26, w9
        fmov    s27, #1.0
        mov     w9, #0x4b400000                 // 1.5 x 2^23, as a float and as its bits
        dup     v29.4s, w9
        subs    x10, x3, x2
        b.ls    9f
1:      movi    v16.2d, #0                      // the largest size of the 256
        movi    v17.2d, #0
        mov     x9, x0
        add     x11, x0, #1024
2:      ldp     q0, q1, [x9]
        ldp     q2, q3, [x9, #32]
        add     x9, x9, #64
        fabs    v0.4s, v0.4s
        fabs    v1.4s, v1.4s
        fabs    v2.4s, v2.4s
        fabs    v3.4s, v3.4s
        fmaxnm  v0.4s, v0.4s, v1.4s
        fmaxnm  v2.4s, v2.4s, v3.4s
        fmaxnm  v16.4s, v16.4s, v0.4s
        fmaxnm  v17.4s, v17.4s, v2.4s
        cmp     x9, x11
        b.lo    2b
        fmaxnm  v16.4s, v16.4s, v17.4s
        fmaxnmv s0, v16.4s
        movi    d30, #0                         // iscale, and the scale 1 / iscale:
        movi    d2, #0                          // both 0 for a 256 of zeros
        fcmp    s0, #0.0
        b.eq    3f
        fdiv    s30, s26, s0
        fdiv    s2, s27, s30
3:      add     x6, x15, #256                   // (on its own: where its sums go)
        mov     x5, #0                          // the sub-block
4:      movi    v18.2d, #0
        mov     w17, #8
5:      ldr     q0, [x0], #16
        mov     v1.16b, v29.16b
        fmla    v1.4s, v0.4s, v30.s[0]
        sub     v1.4s, v1.4s, v29.4s
        add     v18.4s, v18.4s, v1.4s
        sqxtn   v1.4h, v1.4s
        sqxtn   v1.8b, v1.8h
        str     s1, [x15], #16
        subs    w17, w17, #1
        b.ne    5b
        addv    s18, v18.4s
        cbnz    x12, 51f
        scvtf   s18, s18                        // one of four: the sum a float
        str     s18, [x14]
        add     x14, x14, #XS_ROW
        b       52f
51:     fmov    w9, s18                         // on its own: an int16, the last
        eor     x11, x5, #4                     // four sub-blocks' first
        strh    w9, [x6, x11, lsl #1]
        sub     x15, x15, #124                  // the next sub-block's lane,
        and     x11, x5, #3
        cmp     x11, #3
        b.ne    52f
        add     x15, x15, #112                  // or the next half
52:     add     x5, x5, #1
        cmp     x5, #8
        b.lo    4b
        cbnz    x12, 53f
        str     s2, [x13]
        add     x13, x13, #XS_ROW
        b       54f
53:     str     s2, [x6, #16]
        add     x15, x15, #32                   // past the sums and the scale
54:     subs    x10, x10, #1
        b.ne    1b
9:      ret

// ----------------------------------------------------------------------------
// void matmul4_range(const void *W, float *out, u64 K, u64 r0, u64 r1,
//                    u64 n, u64 stride)
// Reads g_xt. Rows are independent: any split of [0, M) into ranges gives the
// same bytes.
//
// One vector, which is what a decoded token is, takes each row as it lies
// (rows4). More take the rows a chunk at a time, CHUNK4 weights, or two rows
// for SMALL4 vectors or fewer: open4 writes the chunk to the stack, once, and
// the vectors go through that from the cache four at a time (two or three
// left over as four; rows4x4), and one left over on its own (rows4x1). While
// a chunk is used the next is asked for: each call, at each of its rows,
// prefetches its share of the next chunk's bytes into the L2 cache, so open4
// does not wait for memory. That runs past the range's last row at the end; a
// prefetch of what is not there does nothing.
// x19 W, x20 out, x21 K, x22 first row of the chunk, x23 r1, x24 its end,
// x25 n, x26 stride, x27 vector, x28 rows in a chunk, x29 the bytes of the
// next chunk a call asks for at each row, x8 where that has got to.
// ----------------------------------------------------------------------------
// range4 open, rows, five: matmul4_range's body, with the routine that opens
// a chunk and the one for a vector alone; five: 5-bit rows, K/8 bytes longer.
.macro  range4 open, rows, five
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
        .ifdef  Q35_MTP
        cmp     x25, #2                         // a decoded token and one guess:
        b.ne    76f                             // each as one alone (below)
        adrl    x9, g_ctx
        ldr     x9, [x9, #CTX_S]
        tbnz    x9, #8, 77f
76:
        .endif
        mov     x9, #CHUNK4
        udiv    x28, x9, x21                    // rows in a chunk, and two for a
        cmp     x25, #SMALL4                    // few vectors
        mov     x9, #2
        csel    x28, x28, x9, hi
        and     x28, x28, #~1                   // (rows4x4 takes them in twos)
        lsr     x9, x21, #1
        add     x9, x9, x21, lsr #4
        .if     \five
        add     x9, x9, x21, lsr #3
        .endif
        add     x10, x25, #3                    // the calls a chunk gets, one for
        lsr     x10, x10, #2                    // each four begun; a call's share at
        udiv    x29, x9, x10                    // each row, and one more so that
        add     x29, x29, #1                    // nothing is left over
        sub     sp, sp, #SCR4
1:      add     x24, x22, x28
        cmp     x24, x23
        csel    x24, x24, x23, lo
        lsr     x9, x21, #1
        add     x9, x9, x21, lsr #4
        .if     \five
        add     x9, x9, x21, lsr #3
        .endif
        madd    x0, x22, x9, x19
        sub     x1, x24, x22
        mov     x2, x21
        bl      \open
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
        .ifdef  Q35_MTP
        mov     x7, #0
        .endif
        bl      \rows
        b       5b
        .ifdef  Q35_MTP
77:     mov     x9, #EACH4                      // a decoded token and its one guess
        udiv    x28, x9, x21                    // (Qwen3.5 with the head, D29): EACH4
78:     add     x24, x22, x28                   // weights' rows at a time, each of
        cmp     x24, x23                        // the two through them as one alone
        csel    x24, x24, x23, lo               // goes, while they are in the core's
        mov     x27, #0                         // cache
79:     mov     x0, x19
        madd    x1, x27, x26, x20
        mov     x2, x21
        mov     x3, x22
        mov     x4, x24
        mov     x7, x27
        bl      \rows
        add     x27, x27, #1
        cmp     x27, x25
        b.lo    79b
        mov     x22, x24
        cmp     x22, x23
        b.lo    78b
        b       5b
        .endif
.endm

fn matmul4_range
        range4  open4, rows4, 0

        .ifdef  Q35
// matmul5_range: the same for 5-bit rows (Qwen3.5's; the header).
fn matmul5_range
        range4  open5, rows5, 1
        .endif

// rows4: out x1 [r] = row r of W x0 . vector 0, for x3 <= r < x4; K x2. The
// row as it lies: a sixteen's low halves are four weights of each of four
// sub-blocks against one sixteen of values, its high halves, shifted down,
// against the next, a lane a sub-block. The lanes by their scales, added two
// and two, are the 256's four pairs. x12 the row's codes, x15 its sixteens of
// scales, x13 the vector.
// Uses x3-x6, x8-x15, v0, v2-v7, v16-v28.
.macro  dot4 acc, lo, hi, off
        ldp     q4, q5, [x13, #\off]
        sdot    v\acc\().4s, v\lo\().16b, v4.16b
        sdot    v\acc\().4s, v\hi\().16b, v5.16b
.endm
.macro  halfr acc, w, x
        ldp     q6, q7, [x12, #\w]
        ldp     q2, q3, [x12, #\w + 32]
        and     v20.16b, v6.16b, v25.16b
        and     v21.16b, v7.16b, v25.16b
        and     v22.16b, v2.16b, v25.16b
        and     v23.16b, v3.16b, v25.16b
        ushr    v6.16b, v6.16b, #4
        ushr    v7.16b, v7.16b, #4
        ushr    v2.16b, v2.16b, #4
        ushr    v3.16b, v3.16b, #4
        dot4    \acc, 20, 6, \x
        dot4    \acc, 21, 7, \x+32
        dot4    \acc, 22, 2, \x+64
        dot4    \acc, 23, 3, \x+96
.endm
rows4:  adrl    x8, g_xt
        .ifdef  Q35_MTP
        add     x9, x2, x2, lsr #3
        madd    x8, x7, x9, x8                  // vector x7's values
        .endif
        sub     x6, x4, x3                      // rows to do
        add     x1, x1, x3, lsl #2
        lsr     x10, x2, #1
        add     x11, x10, x2, lsr #4            // bytes between rows
        madd    x12, x3, x11, x0                // the first row
        movi    v25.16b, #0x0f
        movi    v26.16b, #0x3f
1:      add     x15, x12, x10                   // the row's scales
        mov     x14, x15
        mov     x13, x8
        movi    v0.2d, #0
2:      prfm    pldl2keep, [x12, #PF4]
        prfm    pldl2keep, [x12, #PF4 + 64]
        movi    v27.2d, #0
        movi    v28.2d, #0
        halfr   27, 0, 0
        halfr   28, 64, 128
        ldr     q16, [x15], #16
        scales4 16
        uxtl    v2.4s, v22.4h                   // sc 0-3
        uxtl    v3.4s, v23.4h                   // sc 4-7
        mul     v27.4s, v27.4s, v2.4s
        mul     v28.4s, v28.4s, v3.4s
        addp    v27.4s, v27.4s, v28.4s          // the four pairs
        scvtf   v27.4s, v27.4s
        ldur    h4, [x15, #-4]
        ldur    h5, [x15, #-2]
        ldr     s18, [x13, #272]                // the vector's scale
        fcvt    s4, h4
        fcvt    s5, h5
        fmul    s4, s4, s18                     // S
        fmul    s5, s5, s18
        fmla    s0, s4, v27.s[0]
        fmla    s0, s4, v27.s[1]
        fmla    s0, s4, v27.s[2]
        fmla    s0, s4, v27.s[3]
        ldr     q17, [x13, #256]                // the sub-blocks' sums, 4-7 first
        smull2  v19.4s, v22.8h, v17.8h          // m 0-3 by theirs
        smlal   v19.4s, v24.4h, v17.4h          // m 4-7 by theirs
        addv    s19, v19.4s
        scvtf   s19, s19
        fmul    s19, s19, s5
        fsub    s0, s0, s19
        add     x12, x12, #128
        add     x13, x13, #288
        cmp     x12, x14
        b.lo    2b
        str     s0, [x1], #4
        add     x12, x12, x2, lsr #4            // past the scales: the next row
        subs    x6, x6, #1
        b.ne    1b
        ret

// open4: x1 rows of K x2 weights at x0, written to the stack for rows4x4 and
// rows4x1: a code a byte, K bytes a row, a byte's low half and then its high
// half, which is g_xt's order; then, CHUNK4 on, FL4 bytes of floats for each
// 256: sc 0 to 7, m 0 to 7, d, dmin. Leaves x0 after the rows.
// Uses x0, x1, x10, x11, x14, x15, v2-v4, v6, v7, v16-v26.
open4:  mov     x10, sp
        add     x11, x10, #CHUNK4
        movi    v25.16b, #0x0f
        movi    v26.16b, #0x3f
1:      add     x15, x0, x2, lsr #1             // the row's scales
        add     x14, x15, x2, lsr #4            // and its end
2:      ldp     q6, q7, [x0], #32               // four sub-blocks
        ldp     q20, q21, [x0], #32
        and     v2.16b, v6.16b, v25.16b
        and     v3.16b, v7.16b, v25.16b
        and     v22.16b, v20.16b, v25.16b
        and     v23.16b, v21.16b, v25.16b
        ushr    v6.16b, v6.16b, #4
        ushr    v7.16b, v7.16b, #4
        ushr    v20.16b, v20.16b, #4
        ushr    v21.16b, v21.16b, #4
        stp     q2, q6, [x10]
        stp     q3, q7, [x10, #32]
        stp     q22, q20, [x10, #64]
        stp     q23, q21, [x10, #96]
        add     x10, x10, #128
        cmp     x0, x15
        b.lo    2b
3:      ldr     q4, [x15], #16
        scales4 4
        uxtl    v2.4s, v22.4h
        uxtl2   v3.4s, v22.8h
        uxtl    v6.4s, v23.4h
        uxtl    v7.4s, v24.4h
        fcvtl2  v16.4s, v4.8h                   // d and dmin, its last two
        ucvtf   v2.4s, v2.4s
        ucvtf   v3.4s, v3.4s
        ucvtf   v6.4s, v6.4s
        ucvtf   v7.4s, v7.4s
        ext     v16.16b, v16.16b, v16.16b, #8
        stp     q2, q6, [x11]
        stp     q3, q7, [x11, #32]
        str     q16, [x11, #64]
        add     x11, x11, #FL4
        cmp     x15, x14
        b.lo    3b
        mov     x0, x14
        subs    x1, x1, #1
        b.ne    1b
        ret

        .ifdef  Q35
// rows5: rows4 for 5-bit rows, 176 bytes a 256: 128 of the codes' low four
// bits, as a 4-bit row's; 32 of their top bits, the other way up, four bytes
// for each sixteen of the low bits; and the sixteen of scales. A byte of top
// bits goes to its four places (tbl), its bits to all or none of each
// (cmtst), and those into the high half of the code's byte (sli): the code
// less 16, signed. So a sub-block's sum is 16 times its values' short, which
// the vector's sums of sub-blocks give back.
// Uses x3-x6, x8-x14, v0, v2-v7, v16-v31.
.macro  reg5 acc, c, h, p, x
        ldr     s16, [x12, #\p]
        tbl     v16.16b, {v16.16b}, v29.16b
        cmtst   v17.16b, v16.16b, v30.16b
        cmtst   v16.16b, v16.16b, v31.16b
        ushr    v\h\().16b, v\c\().16b, #4
        sli     v\c\().16b, v17.16b, #4
        sli     v\h\().16b, v16.16b, #4
        dot4    \acc, \c, \h, \x
.endm
.macro  half5 acc, w, p, x
        ldp     q6, q7, [x12, #\w]
        ldp     q2, q3, [x12, #\w + 32]
        reg5    \acc, 6, 20, \p, \x
        reg5    \acc, 7, 21, \p + 4, \x + 32
        reg5    \acc, 2, 22, \p + 8, \x + 64
        reg5    \acc, 3, 23, \p + 12, \x + 96
.endm
rows5:  adrl    x8, g_xt
        .ifdef  Q35_MTP
        add     x9, x2, x2, lsr #3
        madd    x8, x7, x9, x8                  // vector x7's values
        .endif
        sub     x6, x4, x3                      // rows to do
        add     x1, x1, x3, lsl #2
        lsr     x10, x2, #4
        mov     x11, #11
        mul     x11, x10, x11                   // bytes between rows
        madd    x12, x3, x11, x0                // the first row
        movi    v25.16b, #0x0f
        movi    v26.16b, #0x3f
        adr     x9, k_five
        ldp     q29, q30, [x9]
        ldr     q31, [x9, #32]
1:      add     x14, x12, x11                   // the row's end
        mov     x13, x8
        movi    v0.2d, #0
2:      prfm    pldl2keep, [x12, #PF4]
        prfm    pldl2keep, [x12, #PF4 + 64]
        prfm    pldl2keep, [x12, #PF4 + 128]
        movi    v27.2d, #0
        movi    v28.2d, #0
        half5   27, 0, 128, 0
        half5   28, 64, 144, 128
        ldr     q17, [x13, #256]                // the sub-blocks' sums, 4-7 first
        sshll2  v2.4s, v17.8h, #4
        sshll   v3.4s, v17.4h, #4
        add     v27.4s, v27.4s, v2.4s
        add     v28.4s, v28.4s, v3.4s
        ldr     q16, [x12, #160]
        scales4 16
        uxtl    v2.4s, v22.4h                   // sc 0-3
        uxtl    v3.4s, v23.4h                   // sc 4-7
        mul     v27.4s, v27.4s, v2.4s
        mul     v28.4s, v28.4s, v3.4s
        addp    v27.4s, v27.4s, v28.4s          // the four pairs
        scvtf   v27.4s, v27.4s
        ldr     h4, [x12, #172]
        ldr     h5, [x12, #174]
        ldr     s18, [x13, #272]                // the vector's scale
        fcvt    s4, h4
        fcvt    s5, h5
        fmul    s4, s4, s18                     // S
        fmul    s5, s5, s18
        fmla    s0, s4, v27.s[0]
        fmla    s0, s4, v27.s[1]
        fmla    s0, s4, v27.s[2]
        fmla    s0, s4, v27.s[3]
        ldr     q17, [x13, #256]
        smull2  v19.4s, v22.8h, v17.8h          // m 0-3 by theirs
        smlal   v19.4s, v24.4h, v17.4h          // m 4-7 by theirs
        addv    s19, v19.4s
        scvtf   s19, s19
        fmul    s19, s19, s5
        fsub    s0, s0, s19
        add     x12, x12, #176
        add     x13, x13, #288
        cmp     x12, x14
        b.lo    2b
        str     s0, [x1], #4
        subs    x6, x6, #1
        b.ne    1b
        ret

// open5: open4 for 5-bit rows: the chunk it leaves is open4's, the codes 0 to
// 31 (the code less 16 as rows5 has it, and 16).
// Uses x0, x1, x10, x11, x14, v2-v4, v6, v7, v16-v31.
.macro  o5 c, h, p
        ldr     s16, [x0, #\p]
        tbl     v16.16b, {v16.16b}, v29.16b
        cmtst   v17.16b, v16.16b, v30.16b
        cmtst   v16.16b, v16.16b, v31.16b
        ushr    v\h\().16b, v\c\().16b, #4
        sli     v\c\().16b, v17.16b, #4
        sli     v\h\().16b, v16.16b, #4
        add     v\c\().16b, v\c\().16b, v28.16b
        add     v\h\().16b, v\h\().16b, v28.16b
.endm
.macro  oh5 w, p
        ldp     q6, q7, [x0, #\w]
        ldp     q20, q21, [x0, #\w + 32]
        o5      6, 2, \p
        o5      7, 3, \p + 4
        o5      20, 22, \p + 8
        o5      21, 23, \p + 12
        stp     q6, q2, [x10, #2 * \w]
        stp     q7, q3, [x10, #2 * \w + 32]
        stp     q20, q22, [x10, #2 * \w + 64]
        stp     q21, q23, [x10, #2 * \w + 96]
.endm
open5:  mov     x10, sp
        add     x11, x10, #CHUNK4
        movi    v25.16b, #0x0f
        movi    v26.16b, #0x3f
        movi    v28.16b, #16
        adr     x14, k_five
        ldp     q29, q30, [x14]
        ldr     q31, [x14, #32]
        lsr     x14, x2, #8
        mul     x1, x1, x14                     // 256s to open
1:      oh5     0, 128
        oh5     64, 144
        add     x10, x10, #256
        ldr     q4, [x0, #160]
        scales4 4
        uxtl    v2.4s, v22.4h
        uxtl2   v3.4s, v22.8h
        uxtl    v6.4s, v23.4h
        uxtl    v7.4s, v24.4h
        fcvtl2  v16.4s, v4.8h                   // d and dmin, its last two
        ucvtf   v2.4s, v2.4s
        ucvtf   v3.4s, v3.4s
        ucvtf   v6.4s, v6.4s
        ucvtf   v7.4s, v7.4s
        ext     v16.16b, v16.16b, v16.16b, #8
        stp     q2, q6, [x11]
        stp     q3, q7, [x11, #32]
        str     q16, [x11, #64]
        add     x11, x11, #FL4
        add     x0, x0, #176
        subs    x1, x1, #1
        b.ne    1b
        ret
        .endif

// rows4x4: as said above. x3 and x11 the rows' codes, x15 and x12 their
// floats, x10 the values, x16 the vectors' sums of sub-blocks, x17 their
// scales. After a 256's eight sub-blocks its minima: the sum over them of m
// by the vectors' sums, v17 and v18, times dmin by the vectors' scale, off
// the running sum.
// Uses x0, x3-x7, x9-x12, x14-x17, v0-v31 (the caller has kept v8-v15); x8
// as said.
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
        mov     x3, sp                          // codes
        add     x15, x3, #CHUNK4                // floats
1:      lsr     x9, x2, #4                      // the second row, or the first again
        add     x9, x9, x9, lsl #2              // (FL4 a 256)
        add     x11, x3, x2
        add     x12, x15, x9
        cmp     x6, #1
        csel    x11, x3, x11, eq
        csel    x12, x15, x12, eq
        b.eq    2f
        pf4
2:      pf4
        mov     x10, x0
        add     x14, x3, x2
        mov     x16, x7
        add     x17, x7, #XS_SIZE >> 12, lsl #12                    // g_xd
        .if     XS_SIZE & 0xfff
        add     x17, x17, #XS_SIZE & 0xfff
        .endif
        movi    v0.2d, #0
        movi    v1.2d, #0
        .balign 64
3:      ldr     q16, [x17], #XS_ROW             // the four vectors' scale
        ldr     q4, [x15, #64]                  // the rows' d and dmin
        ldr     q30, [x12, #64]
        fmul    v2.4s, v16.4s, v4.s[0]          // S
        fmul    v3.4s, v16.4s, v30.s[0]
        half4   0
        half4   16
        ldr     q4, [x15, #64]
        ldr     q30, [x12, #64]
        fmul    v31.4s, v16.4s, v4.s[1]         // dmin by the vectors' scale
        fmul    v16.4s, v16.4s, v30.s[1]
        ldp     q8, q9, [x15, #32]              // the rows' minima
        ldp     q14, q15, [x12, #32]
        ldr     q19, [x16], #XS_ROW
        fmul    v17.4s, v19.4s, v8.s[0]
        fmul    v18.4s, v19.4s, v14.s[0]
        .irp    j, 1, 2, 3
        ldr     q19, [x16], #XS_ROW
        fmla    v17.4s, v19.4s, v8.s[\j]
        fmla    v18.4s, v19.4s, v14.s[\j]
        .endr
        .irp    j, 0, 1, 2, 3
        ldr     q19, [x16], #XS_ROW
        fmla    v17.4s, v19.4s, v9.s[\j]
        fmla    v18.4s, v19.4s, v15.s[\j]
        .endr
        fmul    v17.4s, v17.4s, v31.4s
        fmul    v18.4s, v18.4s, v16.4s
        fsub    v0.4s, v0.4s, v17.4s
        fsub    v1.4s, v1.4s, v18.4s
        add     x15, x15, #FL4
        add     x12, x12, #FL4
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
// vector on its own: a lane a sub-block.
// Uses x0, x3-x6, x9, x10, x14, x15, x17, v0, v2, v4-v7, v10, v11, v16-v20;
// x8 as said.
rows4x1:
        add     x17, x2, x2, lsr #3
        adrl    x9, g_xt
        madd    x0, x7, x17, x9                 // the vector's values
        sub     x6, x4, x3
        add     x1, x1, x3, lsl #2
        mov     x3, sp                          // codes
        add     x15, x3, #CHUNK4                // floats
1:      pf4
        mov     x10, x0
        add     x14, x3, x2
        movi    v0.2d, #0
3:      movi    v10.2d, #0
        movi    v11.2d, #0
        .irp    t, 0, 1, 2, 3, 4, 5, 6, 7
        ldr     q5, [x3, #16 * \t]
        ldr     q20, [x10, #16 * \t]
        sdot    v10.4s, v5.16b, v20.16b
        .endr
        .irp    t, 8, 9, 10, 11, 12, 13, 14, 15
        ldr     q5, [x3, #16 * \t]
        ldr     q20, [x10, #16 * \t]
        sdot    v11.4s, v5.16b, v20.16b
        .endr
        ldp     q6, q7, [x15]                   // sc
        scvtf   v10.4s, v10.4s
        scvtf   v11.4s, v11.4s
        fmul    v10.4s, v10.4s, v6.4s
        fmul    v11.4s, v11.4s, v7.4s
        faddp   v10.4s, v10.4s, v11.4s          // the four pairs
        ldr     q4, [x15, #64]                  // d, dmin
        ldr     s16, [x10, #272]                // the vector's scale
        fmul    s2, s4, s16                     // S
        fmla    s0, s2, v10.s[0]
        fmla    s0, s2, v10.s[1]
        fmla    s0, s2, v10.s[2]
        fmla    s0, s2, v10.s[3]
        ldr     q17, [x10, #256]                // the sub-blocks' sums, 4-7 first
        sxtl    v18.4s, v17.4h
        sxtl2   v19.4s, v17.8h
        scvtf   v18.4s, v18.4s
        scvtf   v19.4s, v19.4s
        ldp     q6, q7, [x15, #32]              // m
        fmul    v19.4s, v19.4s, v6.4s
        fmla    v19.4s, v18.4s, v7.4s
        faddp   v19.4s, v19.4s, v19.4s
        faddp   s19, v19.2s
        mov     s5, v4.s[1]
        fmul    s5, s5, s16
        fmul    s19, s19, s5
        fsub    s0, s0, s19
        add     x3, x3, #256
        add     x10, x10, #288
        add     x15, x15, #FL4
        cmp     x3, x14
        b.lo    3b
        str     s0, [x1], #4
        subs    x6, x6, #1
        b.ne    1b
        ret

// ----------------------------------------------------------------------------
// void matmul6_range(const void *W, float *out, u64 K, u64 r0, u64 r1,
//                    u64 n, u64 stride)
// As matmul4_range, for 6-bit rows. One vector takes each row as it lies, a
// lane a sixteen (rows6). More take CHUNK6 weights' rows at a time: open6
// writes them to the stack a byte a weight, once, asking as it goes for the
// next chunk's bytes, and the vectors go through that four at a time, a lane
// a vector (rows6x4), one left over as it would alone. x29: how many of the
// pass's vectors llama.cpp would have taken in fours, a multiple of four; a
// four past them, and a vector on its own, has the product fused into its
// sum.
// x19 W, x20 out, x21 K, x22 first row of the chunk, x23 r1, x24 its end,
// x25 n, x26 stride, x27 vector, x28 rows in a chunk.
// ----------------------------------------------------------------------------
fn matmul6_range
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
        adrl    x9, g_ctx
        .ifdef  Q35_MTP
        cmp     x25, #2                         // a decoded token and one guess, as
        b.ne    76f                             // matmul4_range's
        ldr     x10, [x9, #CTX_S]
        tbnz    x10, #8, 77f
76:
        .endif
        ldp     x10, x11, [x9, #CTX_TURN_I]
        and     x29, x11, #~3                   // the call's fours, and this pass's
        subs    x29, x29, x10                   // of them
        csel    x29, x29, xzr, hi
        mov     x9, #CHUNK6
        udiv    x28, x9, x21
        and     x28, x28, #~1                   // (rows6x4 takes them in twos)
        sub     sp, sp, #SCR6
1:      add     x24, x22, x28
        cmp     x24, x23
        csel    x24, x24, x23, lo
        mov     x0, x19
        mov     x2, x21
        mov     x3, x22
        bl      row6
        mov     x0, x12
        sub     x1, x24, x22
        mul     x9, x9, x28                     // a chunk's bytes
        bl      open6
        mov     x27, #0
3:      madd    x1, x27, x26, x20
        mov     x0, x19
        mov     x2, x21
        mov     x3, x22
        mov     x4, x24
        mov     x7, x27
        sub     x13, x25, x27
        cmp     x13, #1
        b.eq    32f
        mov     x9, #4
        cmp     x13, x9
        csel    x13, x13, x9, lo
        add     x9, x27, #4
        cmp     x9, x29
        cset    x17, hi                         // fused
        bl      rows6x4
        b       34f
32:     bl      rows6
34:     add     x27, x27, #4
        cmp     x27, x25
        b.lo    3b
        mov     x22, x24
        cmp     x22, x23
        b.lo    1b
        add     sp, sp, #SCR6
5:      ldp     d12, d13, [sp, #112]
        ldp     d10, d11, [sp, #96]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #128
        ret
6:      mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        mov     x3, x22
        mov     x4, x23
        mov     x7, #0
        bl      rows6
        b       5b
        .ifdef  Q35_MTP
77:     mov     x9, #EACH4
        udiv    x28, x9, x21
78:     add     x24, x22, x28
        cmp     x24, x23
        csel    x24, x24, x23, lo
        mov     x27, #0
79:     mov     x0, x19
        madd    x1, x27, x26, x20
        mov     x2, x21
        mov     x3, x22
        mov     x4, x24
        mov     x7, x27
        bl      rows6
        add     x27, x27, #1
        cmp     x27, x25
        b.lo    79b
        mov     x22, x24
        cmp     x22, x23
        b.lo    78b
        b       5b
        .endif

// row6: x12 = row x3 of the K x2 wide 6-bit rows at x0, x6 = x4 - x3, and
// x1 at out[x3]. Leaves in x9 the bytes between rows.
row6:   sub     x6, x4, x3
        add     x1, x1, x3, lsl #2
        lsr     x9, x2, #1
        add     x9, x9, x2, lsr #2
        add     x9, x9, x2, lsr #4
        add     x9, x9, x2, lsr #7
        madd    x12, x3, x9, x0
        ret

// six6 b, o: the three sixteens of bytes o on from b to four times the values
// of their four sixteens of weights, v17, v18, v19 and v16. v24 has 0xfc a byte and
// v25 0x0f. Two of its six steps run on either of the Cortex-A76's two
// vector pipes and four, the shifts, on one of them. Uses v6, v7.
.macro  six6 b, o
        ldr     q6, [\b, #\o]                   // A over D's low bits
        ldr     q7, [\b, #\o + 16]              // D's middle bits over B
        ldr     q16, [\b, #\o + 32]             // D's top bits over C
        and     v17.16b, v6.16b, v24.16b
        shl     v18.16b, v7.16b, #2
        shl     v19.16b, v16.16b, #2
        sri     v16.16b, v7.16b, #2
        shl     v6.16b, v6.16b, #2
        bit     v16.16b, v6.16b, v25.16b
.endm

// open6: x1 rows of K x2 weights at x0 to the stack for rows6x4, four times
// each value a byte, K bytes a row, in the order they come out; then, CHUNK6
// on, FL6 bytes for each 256: its sixteen scales as 32-bit numbers, each
// less the one that follows it for its sub-block's lane (the two halves'
// even ones and odd ones in turn; the last as it is), and d as a float. Asks
// for the bytes x9 on, the next chunk's, as it goes.
// Uses x0, x1, x10, x11, x13, x14, v4, v6, v7, v16-v19, v24, v25.
open6:  mov     x10, sp
        add     x11, x10, #CHUNK6
        movi    v24.16b, #0xfc
        movi    v25.16b, #0x0f
        movi    v4.2d, #0
1:      add     x14, x0, x2, lsr #1
        add     x14, x14, x2, lsr #2            // the row's scales
2:      prfm    pldl2keep, [x0, x9]
        six6    x0, 0
        stp     q17, q18, [x10]
        stp     q19, q16, [x10, #32]
        add     x0, x0, #48
        add     x10, x10, #64
        cmp     x0, x14
        b.lo    2b
        add     x14, x0, x2, lsr #4             // and its d
        mov     x13, x14
3:      prfm    pldl2keep, [x0, x9]
        ldr     q16, [x0], #16
        ext     v17.16b, v16.16b, v4.16b, #4
        ssubl   v18.8h, v16.8b, v17.8b
        ssubl2  v19.8h, v16.16b, v17.16b
        ssubl   v16.4s, v18.4h, v4.4h
        ssubl2  v17.4s, v18.8h, v4.8h
        ssubl   v18.4s, v19.4h, v4.4h
        ssubl2  v19.4s, v19.8h, v4.8h
        ldr     h6, [x13], #2
        fcvt    s6, h6
        stp     q16, q17, [x11]
        stp     q18, q19, [x11, #32]
        str     s6, [x11, #64]
        add     x11, x11, #FL6
        cmp     x0, x14
        b.lo    3b
        mov     x0, x13                         // past d: the next row
        subs    x1, x1, #1
        b.ne    1b
        ret

// rows6: out x1 [r] = row r of W x0 . vector x7, on its own, for
// x3 <= r < x4; K x2. Sixteen m of a half is four weights of each of its
// four sub-blocks, the first sixteen of each for m below 4 and the second
// from there: v2 and v4 the even sixteens' sums of the two halves, a lane
// each, v3 and v5 the odd ones', four times over.
// Uses x3, x6, x8, x9, x12-x16, v0, v2-v7, v16-v25.
// With GUESS_AHEAD (the head's images but the 4B's), rows6l too: the same for
// a row of the head's list (engine/q35.s, gl_range), after which the next row
// is not the one read.
// The bytes it asks for are x17 on from the ones it reads, the same place in
// a row further down the list, where rows6 asks for those PF6 on.
.macro  four6 acc, w, x
        six6    x12, \w
        ldr     q20, [x13, #\x]
        ldr     q21, [x13, #\x + 16]
        ldr     q22, [x13, #\x + 32]
        ldr     q23, [x13, #\x + 48]
        sdot    v\acc\().4s, v17.16b, v20.16b
        sdot    v\acc\().4s, v18.16b, v21.16b
        sdot    v\acc\().4s, v19.16b, v22.16b
        sdot    v\acc\().4s, v16.16b, v23.16b
.endm
.macro  rows6m list
        mov     x16, x30
        bl      row6
        mov     x30, x16
        add     x13, x2, x2, lsr #3
        adrl    x9, g_xt
        madd    x8, x7, x13, x9                 // the vector's values
        movi    v24.16b, #0xfc
        movi    v25.16b, #0x0f
1:      add     x15, x12, x2, lsr #1
        add     x15, x15, x2, lsr #2            // the row's scales
        add     x16, x15, x2, lsr #4            // and its d
        mov     x14, x15
        mov     x13, x8
        movi    d0, #0
2:
        .if     \list
        add     x9, x12, x17
        prfm    pldl2keep, [x9]
        prfm    pldl2keep, [x9, #64]
        prfm    pldl2keep, [x9, #128]
        .else
        prfm    pldl2keep, [x12, #PF6]
        prfm    pldl2keep, [x12, #PF6 + 64]
        prfm    pldl2keep, [x12, #PF6 + 128]
        .endif
        movi    v2.2d, #0
        movi    v3.2d, #0
        movi    v4.2d, #0
        movi    v5.2d, #0
        four6   2, 0, 0
        four6   3, 48, 64
        four6   4, 96, 128
        four6   5, 144, 192
        ldr     q16, [x15], #16                 // the sixteens' scales
        sxtl    v17.8h, v16.8b
        sxtl2   v18.8h, v16.16b
        sxtl    v19.4s, v17.4h
        sxtl2   v20.4s, v17.8h
        sxtl    v21.4s, v18.4h
        sxtl2   v22.4s, v18.8h
        mul     v2.4s, v2.4s, v19.4s
        mul     v4.4s, v4.4s, v21.4s
        mla     v2.4s, v3.4s, v20.4s
        mla     v4.4s, v5.4s, v22.4s
        add     v2.4s, v2.4s, v4.4s
        addv    s2, v2.4s
        scvtf   s2, s2, #2                      // (a quarter of it)
        ldr     h3, [x16], #2
        ldr     s4, [x13, #272]                 // the vector's scale
        fcvt    s3, h3
        fmul    s3, s3, s4                      // S
        fmadd   s0, s2, s3, s0
        add     x12, x12, #192
        add     x13, x13, #288
        cmp     x12, x14
        b.lo    2b
        str     s0, [x1], #4
        mov     x12, x16                        // past d: the next row
        subs    x6, x6, #1
        b.ne    1b
        ret
.endm
        .ifdef  GUESS_AHEAD
        .globl  rows6                           // (gl_range's too, for rows that follow one another)
        .endif
rows6:
        rows6m  0
        .ifdef  GUESS_AHEAD
fn rows6l
        rows6m  1
        .endif

// rows6x4: the same for the four vectors from x7, of which the first x13 are
// there; a vector's out is x26 bytes after the one before's. x17: the
// product fused into the sum, or rounded first (0). The rows are the opened
// chunk's, on the stack, of which x3 is the first: two at a time, this one
// and the next (a last odd row with itself), each sixteen of values read once
// for both. A sixteen of a row by element l is four weights of sub-block l
// against the four vectors' values there, a lane a vector. A lane's sum runs
// on through the four sixteens that come to it in a 256, v10-v13 the first
// row's and v24-v27 the second's, and after each goes by that sixteen's
// scale less the next one's into the 256's sum, which is in four parts: v2,
// v3, v30, v31 and v6, v7, v28, v29.
// Uses x0, x1, x3, x5-x7, x9-x12, x14-x16, v0-v7, v10-v13, v16-v31.
.macro  dot6 w, x
        ldr     q5, [x3, #\w]
        ldr     q4, [x11, #\w]
        ldr     q20, [x10, #\x]
        ldr     q21, [x10, #\x + 128]
        ldr     q22, [x10, #\x + 256]
        ldr     q23, [x10, #\x + 384]
        sdot    v10.4s, v20.16b, v5.4b[0]
        sdot    v11.4s, v21.16b, v5.4b[1]
        sdot    v12.4s, v22.16b, v5.4b[2]
        sdot    v13.4s, v23.16b, v5.4b[3]
        sdot    v24.4s, v20.16b, v4.4b[0]
        sdot    v25.4s, v21.16b, v4.4b[1]
        sdot    v26.4s, v22.16b, v4.4b[2]
        sdot    v27.4s, v23.16b, v4.4b[3]
.endm
rows6x4:
        sub     x6, x4, x3
        add     x1, x1, x3, lsl #2
        add     x9, x2, x2, lsr #3
        adrl    x10, g_xt
        madd    x0, x7, x9, x10                 // the four's values
        adrl    x9, g_xd
        add     x7, x9, x7, lsl #2              // and their scales
        mov     x3, sp                          // the rows' values
        add     x15, x3, #CHUNK6                // and their scales
1:      lsr     x9, x2, #4                      // the second row, or the first again
        add     x9, x9, x9, lsl #2              // (FL6 a 256)
        add     x11, x3, x2
        add     x12, x15, x9
        cmp     x6, #1
        csel    x11, x3, x11, eq
        csel    x12, x15, x12, eq
        add     x14, x3, x2
        mov     x10, x0
        mov     x9, x7
        movi    v0.2d, #0
        movi    v1.2d, #0
2:      movi    v10.2d, #0
        movi    v11.2d, #0
        movi    v12.2d, #0
        movi    v13.2d, #0
        movi    v24.2d, #0
        movi    v25.2d, #0
        movi    v26.2d, #0
        movi    v27.2d, #0
        movi    v2.2d, #0
        movi    v3.2d, #0
        movi    v30.2d, #0
        movi    v31.2d, #0
        movi    v6.2d, #0
        movi    v7.2d, #0
        movi    v28.2d, #0
        movi    v29.2d, #0
        mov     x16, #64                        // a half's even sixteens' values, its
        mov     w5, #4                          // odd ones' 64 on, the next half's 448
20:     dot6    0, 0
        dot6    16, 16
        dot6    32, 32
        dot6    48, 48
        ldr     q16, [x15], #16                 // the scales, less the next
        ldr     q17, [x12], #16
        mla     v2.4s, v10.4s, v16.s[0]
        mla     v3.4s, v11.4s, v16.s[1]
        mla     v30.4s, v12.4s, v16.s[2]
        mla     v31.4s, v13.4s, v16.s[3]
        mla     v6.4s, v24.4s, v17.s[0]
        mla     v7.4s, v25.4s, v17.s[1]
        mla     v28.4s, v26.4s, v17.s[2]
        mla     v29.4s, v27.4s, v17.s[3]
        add     x3, x3, #64
        add     x11, x11, #64
        add     x10, x10, x16
        eor     x16, x16, #384
        subs    w5, w5, #1
        b.ne    20b
        add     v2.4s, v2.4s, v3.4s
        add     v30.4s, v30.4s, v31.4s
        add     v6.4s, v6.4s, v7.4s
        add     v28.4s, v28.4s, v29.4s
        add     v2.4s, v2.4s, v30.4s
        add     v6.4s, v6.4s, v28.4s
        scvtf   v2.4s, v2.4s, #2                // (a quarter of it)
        scvtf   v6.4s, v6.4s, #2
        ldr     q18, [x9], #XS_ROW              // the vectors' scale
        ldr     s16, [x15], #16                 // the rows' d
        ldr     s17, [x12], #16
        fmul    v16.4s, v18.4s, v16.s[0]        // S
        fmul    v17.4s, v18.4s, v17.s[0]
        cbz     x17, 3f
        fmla    v0.4s, v2.4s, v16.4s
        fmla    v1.4s, v6.4s, v17.4s
        b       4f
3:      fmul    v2.4s, v2.4s, v16.4s
        fmul    v6.4s, v6.4s, v17.4s
        fadd    v0.4s, v0.4s, v2.4s
        fadd    v1.4s, v1.4s, v6.4s
4:      cmp     x3, x14
        b.lo    2b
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

        .ifdef  Q3_4B
// ----------------------------------------------------------------------------
// void emb_row6(const void *row, float *out, u64 K)
// llama.cpp's dequantize_row_q6_K: a weight is (d x sc) x (q - 32), each
// product rounded. Three sixteens of the row's bytes are four sixteens of
// weights (six6), sixteen m of them weights 32l + 4m + t at 4l + t, with
// sub-block l's scale; the first four sixteens of a half have its even
// scales and the last four its odd ones, and a 256 is two halves.
// x9 the row's scales, x10 its d, x11 the fours of sixteens to go.
// ----------------------------------------------------------------------------
.macro  emb6 r, o
        sxtl    v2.8h, v\r\().8b
        sxtl2   v3.8h, v\r\().16b
        sxtl    v4.4s, v2.4h
        sxtl2   v5.4s, v2.8h
        sxtl    v20.4s, v3.4h
        sxtl2   v21.4s, v3.8h
        scvtf   v4.4s, v4.4s, #2                // (four times the value)
        scvtf   v5.4s, v5.4s, #2
        scvtf   v20.4s, v20.4s, #2
        scvtf   v21.4s, v21.4s, #2
        fmul    v4.4s, v4.4s, v1.s[0]
        fmul    v5.4s, v5.4s, v1.s[1]
        fmul    v20.4s, v20.4s, v1.s[2]
        fmul    v21.4s, v21.4s, v1.s[3]
        str     q4, [x1, #\o]
        str     q5, [x1, #\o + 128]
        str     q20, [x1, #\o + 256]
        str     q21, [x1, #\o + 384]
.endm
fn emb_row6
        add     x9, x0, x2, lsr #1
        add     x9, x9, x2, lsr #2
        add     x10, x9, x2, lsr #4
        lsr     x11, x2, #6
        movi    v24.16b, #0xfc
        movi    v25.16b, #0x0f
1:      tst     x11, #3
        b.ne    2f
        ldr     h0, [x10], #2                   // the 256's d
        fcvt    s0, h0
2:      ldr     s1, [x9], #4                    // four sub-blocks' scales
        sxtl    v1.8h, v1.8b
        sxtl    v1.4s, v1.4h
        scvtf   v1.4s, v1.4s
        fmul    v1.4s, v1.4s, v0.s[0]           // d sc
        six6    x0, 0
        add     x0, x0, #48
        emb6    17, 0
        emb6    18, 16
        emb6    19, 32
        emb6    16, 48
        add     x1, x1, #64                     // the half's last four sixteens,
        tbz     x11, #0, 3f                     // or the next half
        add     x1, x1, #384
3:      subs    x11, x11, #1
        b.ne    1b
        ret

        .else
        .ifdef  Q35
// ----------------------------------------------------------------------------
// void emb_row6(const void *row, float *out, u64 K)
// A 6-bit row as floats, as llama.cpp's dequantize_row_q6_K has a weight:
// (d x sc) x (q - 32), each product rounded. Qwen3.5's embedding is its
// output layer, whose rows these are. (Qwen3-4B's image has the routine
// above, written on its branch before this one was known to it: the same
// floats in fewer bytes, and not yet tried in these images.)
// ----------------------------------------------------------------------------
// e6 r, m: sixteen m of the half from v\r, by its sub-blocks' scales v26-v29.
.macro  e6 r, m
        sxtl    v20.8h, v\r\().8b
        sxtl2   v21.8h, v\r\().16b
        sxtl    v22.4s, v20.4h
        sxtl2   v23.4s, v20.8h
        sxtl    v20.4s, v21.4h
        sxtl2   v21.4s, v21.8h
        scvtf   v22.4s, v22.4s, #2              // (four times the value)
        scvtf   v23.4s, v23.4s, #2
        scvtf   v20.4s, v20.4s, #2
        scvtf   v21.4s, v21.4s, #2
        fmul    v22.4s, v22.4s, v26.4s
        fmul    v23.4s, v23.4s, v27.4s
        fmul    v20.4s, v20.4s, v28.4s
        fmul    v21.4s, v21.4s, v29.4s
        str     q22, [x1, #16 * (\m)]
        str     q23, [x1, #16 * (\m) + 128]
        str     q20, [x1, #16 * (\m) + 256]
        str     q21, [x1, #16 * (\m) + 384]
.endm
// e6x4 m: the four sixteens from m, packed at x0, by the four scales at x12.
.macro  e6x4 m
        ld1r    {v26.4s}, [x12], #4
        ld1r    {v27.4s}, [x12], #4
        ld1r    {v28.4s}, [x12], #4
        ld1r    {v29.4s}, [x12], #4
        six6    x0, 0
        add     x0, x0, #48
        e6      17, \m
        e6      18, \m + 1
        e6      19, \m + 2
        e6      16, \m + 3
.endm
fn emb_row6
        sub     sp, sp, #32
        add     x9, x0, x2, lsr #1
        add     x9, x9, x2, lsr #2              // the row's scales
        add     x10, x9, x2, lsr #4             // and its d
        movi    v24.16b, #0xfc
        movi    v25.16b, #0x0f
        lsr     x2, x2, #7
1:      ldr     h0, [x10]
        fcvt    s0, h0
        ldr     d1, [x9], #8                    // a half's even sixteens' scales, its odd ones'
        sxtl    v1.8h, v1.8b
        sxtl    v2.4s, v1.4h
        sxtl2   v3.4s, v1.8h
        scvtf   v2.4s, v2.4s
        scvtf   v3.4s, v3.4s
        fmul    v2.4s, v2.4s, v0.s[0]           // d sc
        fmul    v3.4s, v3.4s, v0.s[0]
        stp     q2, q3, [sp]
        mov     x12, sp
        e6x4    0
        e6x4    4
        add     x1, x1, #512
        sub     x2, x2, #1
        tst     x2, #1                          // the 256's second half: the same d
        cinc    x10, x10, eq
        cinc    x10, x10, eq
        cbnz    x2, 1b
        add     sp, sp, #32
        ret
        .else
// ----------------------------------------------------------------------------
// void emb_row4(const void *row, float *out, u64 K)
// llama.cpp's dequantize_row_q4_K: a weight is (d x sc) x code - (dmin x m).
// Each product is exact, so it is the same fused or not. A block is d, dmin,
// twelve bytes of scales and 128 of codes, a byte's low half a weight of one
// sub-block and its high half of the next.
// ----------------------------------------------------------------------------
.macro  emb16 r
        uxtl    v16.8h, v\r\().8b
        uxtl2   v17.8h, v\r\().16b
        uxtl    v18.4s, v16.4h
        uxtl2   v19.4s, v16.8h
        uxtl    v20.4s, v17.4h
        uxtl2   v21.4s, v17.8h
        ucvtf   v18.4s, v18.4s
        mov     v22.16b, v31.16b
        fmla    v22.4s, v18.4s, v30.4s
        str     q22, [x1], #16
        ucvtf   v19.4s, v19.4s
        mov     v22.16b, v31.16b
        fmla    v22.4s, v19.4s, v30.4s
        str     q22, [x1], #16
        ucvtf   v20.4s, v20.4s
        mov     v22.16b, v31.16b
        fmla    v22.4s, v20.4s, v30.4s
        str     q22, [x1], #16
        ucvtf   v21.4s, v21.4s
        mov     v22.16b, v31.16b
        fmla    v22.4s, v21.4s, v30.4s
        str     q22, [x1], #16
.endm
fn emb_row4
        sub     sp, sp, #64
        movi    v25.16b, #0x0f
        movi    v26.16b, #0x3f
        lsr     x2, x2, #8
1:      ldr     h0, [x0]
        ldr     h1, [x0, #2]
        ldur    q4, [x0, #4]
        fcvt    s0, h0
        fcvt    s1, h1
        scales4 4
        uxtl    v2.4s, v22.4h
        uxtl2   v3.4s, v22.8h
        uxtl    v6.4s, v23.4h
        uxtl    v7.4s, v24.4h
        ucvtf   v2.4s, v2.4s
        ucvtf   v3.4s, v3.4s
        ucvtf   v6.4s, v6.4s
        ucvtf   v7.4s, v7.4s
        fmul    v2.4s, v2.4s, v0.s[0]           // d sc
        fmul    v6.4s, v6.4s, v0.s[0]
        fmul    v3.4s, v3.4s, v1.s[0]           // dmin m
        fmul    v7.4s, v7.4s, v1.s[0]
        fneg    v3.4s, v3.4s
        fneg    v7.4s, v7.4s
        stp     q2, q6, [sp]
        stp     q3, q7, [sp, #32]
        add     x0, x0, #16
        mov     x9, sp
        mov     x10, #4
2:      ldp     q6, q7, [x0], #32               // two sub-blocks
        and     v2.16b, v6.16b, v25.16b
        and     v3.16b, v7.16b, v25.16b
        ushr    v6.16b, v6.16b, #4
        ushr    v7.16b, v7.16b, #4
        add     x11, x9, #32
        ld1r    {v30.4s}, [x9], #4
        ld1r    {v31.4s}, [x11], #4
        emb16   2
        emb16   3
        ld1r    {v30.4s}, [x9], #4
        ld1r    {v31.4s}, [x11]
        emb16   6
        emb16   7
        subs    x10, x10, #1
        b.ne    2b
        subs    x2, x2, #1
        b.ne    1b
        add     sp, sp, #64
        ret

// ----------------------------------------------------------------------------
// void rope_pairs(float *vec, const float *cos, const float *sin, u64 heads)
// llama.cpp's rotation of a head of 128: values 2i and 2i + 1, a and b, by
// angle i: a cos - b sin with a cos rounded and the rest fused; b cos + a sin
// with b cos rounded.
// ----------------------------------------------------------------------------
fn rope_pairs
1:      cbz     x3, 4f
        mov     x11, #0
2:      ld2     {v0.4s, v1.4s}, [x0]
        ldr     q2, [x1, x11]
        ldr     q3, [x2, x11]
        fmul    v4.4s, v0.4s, v2.4s
        fmul    v5.4s, v1.4s, v2.4s
        fmls    v4.4s, v1.4s, v3.4s
        fmla    v5.4s, v0.4s, v3.4s
        st2     {v4.4s, v5.4s}, [x0], #32
        add     x11, x11, #16
        cmp     x11, #256
        b.lo    2b
        sub     x3, x3, #1
        b       1b
4:      ret
        .endif
        .endif

        .balign 16
k_magic:
        .rept   4
        .ifdef  Q35
        .long   0x4b020000                      // 2^23 + 2^17: a 5-bit row's sum is below 2^17
        .else
        .long   0x4b010000                      // 2^23 + 2^16, as a float and as its bits
        .endif
        .endr
        .ifdef  Q35
// tbl's order for four bytes of top bits, each to its four weights; and the
// bits of a byte's low four weights and of its high four.
k_five: .byte   0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3
        .byte   1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8
        .byte   16, 32, 64, 128, 16, 32, 64, 128, 16, 32, 64, 128, 16, 32, 64, 128
        .endif

        .bss
        .balign 131072
        .space  0x840
        .global g_xt
g_xt:   .space  (MAX_K + MAX_K / 8) * (BATCH + 4)
        .global g_xs
g_xs:   .space  XS_SIZE
        .global g_xd
g_xd:   .space  MAX_K / 256 * XS_ROW
