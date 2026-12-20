// ============================================================================
// engine/math.s -- float math for the transformer. No libm.
//
// Exported (AAPCS64; none of them touches a callee-saved register):
//   void   rope_init(double *out, u64 head_dim, float theta)
//   void   rope_cs(float *cos, float *sin, const double *inv_freq,
//                  u64 half_dim, u64 pos)
//   void   rope_apply(float *vec, const float *cos, const float *sin,
//                     u64 n_heads, u64 head_dim)
//   void   rmsnorm(float *out, const float *x, const float *w, u64 n, float eps)
//                                              n a multiple of 32; out may be x
//   void   softmax(float *x, u64 n)            n >= 1
//   void   silu_mul(float *gate, const float *up, u64 n)   n a multiple of 8
//   void   vec_add(float *dst, const float *src, u64 n)    n a multiple of 8
//   u64    argmax(const float *x, u64 n)       first index of the maximum
//   u64    sample_top_p(const float *logits, float *probs, u64 vocab,
//                       float temp, float topp, u64 *rng)
//
// File-private helpers, each with its own contract (stated at the routine):
//   expf16, expf8, expf4, expf1, sincos64, log64, exp64, poly64
// Callers in this file keep live values in x13-x15 and v16-v23, which no
// helper touches.
//
// Numerics: every routine performs the same floating-point operations in the
// same order as upstream's x86 code, so results are bit-identical to it:
// fused where upstream fuses, separate where it does not, and compare-and-
// select wherever x86 min/max semantics (second operand on NaN or equal
// zeros) differ from fmin/fmax.
//
// Origin: alesha-pro/llm.asm shared/math.asm (algorithms and constants) and
// its A64 translation jpr5/llm.asm aarch64/math.s @251f38d, both MIT.
// Rewritten here: the exp kernel for two and for four vectors of four lanes
// a call, fed as the Cortex-A76 takes it fastest (D16); table-driven Horner
// loops for the doubles; no callee-saved state. See NOTICE.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"

        .text

// ----------------------------------------------------------------------------
// The exponential: v\x = exp(v\x), 4 x f32, for each vector a call names by
// its registers: x the value, s its lanes' scale, t and u work.
// Input below -87.34, or NaN, gives +0. Input above 88.38 is clamped, by
// expf8 and its entries; expf16 is for values that are never above it.
// Cody-Waite reduction by ln 2, degree-6 polynomial, scale by 2^k: upstream's
// operations on each lane, in upstream's order, and every float gives the
// bits it gave before. What is this core's is how they are fed (docs/RPI5.md,
// 13 Dec 2026): constants come as whole registers (ld1r is a vector operation
// here); k is rounded by adding 1.5 x 2^23 and taking it off again (frintn
// and fcvtns are two operations each, on one pipe); the clamps are fmaxnm and
// fminnm (a NaN's lane is cleared whatever it holds); each polynomial step
// adds into a constant loaded for it (no register copies); a cleared lane is
// a scale of zero. Several vectors a call, because one vector's chain of
// multiply-adds is longer than the core can see past: four for the body of a
// softmax or a SiLU, two for what is left (D16).
// ----------------------------------------------------------------------------
.macro  e_clamp x, s, t, u, a
        fcmge   v\s\().4s, v\x\().4s, v4.4s     // lanes that keep a result
        fmaxnm  v\x\().4s, v\x\().4s, v4.4s
        fminnm  v\x\().4s, v\x\().4s, v5.4s
.endm
// e_floor: e_clamp for values that are never above the upper clamp.
.macro  e_floor x, s, t, u, a
        fcmge   v\s\().4s, v\x\().4s, v4.4s
        fmaxnm  v\x\().4s, v\x\().4s, v4.4s
.endm
.macro  e_red x, s, t, u, a
        fmul    v\t\().4s, v\x\().4s, v6.s[0]
        fadd    v\t\().4s, v\t\().4s, v4.4s     // k, on the bits of 1.5 x 2^23
        sub     v7.4s, v\t\().4s, v5.4s         // k + 127
        shl     v7.4s, v7.4s, #23               // 2^k as a float
        and     v\s\().16b, v7.16b, v\s\().16b
        fsub    v\t\().4s, v\t\().4s, v4.4s     // k
        fmls    v\x\().4s, v\t\().4s, v6.s[1]
        fmls    v\x\().4s, v\t\().4s, v6.s[2]   // r = x - k ln2
.endm
.macro  e_p1 x, s, t, u, a
        ldr     q\t, [x9, #80]
        fmla    v\t\().4s, v\x\().4s, v6.s[3]   // p = c6 r + c5
.endm
.macro  e_pu x, s, t, u, a
        ldr     q\u, [x9, #\a]
        fmla    v\u\().4s, v\t\().4s, v\x\().4s // p = p r + c
.endm
.macro  e_pt x, s, t, u, a
        ldr     q\t, [x9, #\a]
        fmla    v\t\().4s, v\u\().4s, v\x\().4s
.endm
.macro  e_scale x, s, t, u, a
        fmul    v\x\().4s, v\u\().4s, v\s\().4s
.endm
.macro  each2 step, a
        \step   0, 24, 28, 4, \a
        \step   1, 25, 29, 5, \a
.endm
.macro  each4 step, a
        each2   \step, \a
        \step   2, 26, 30, 6, \a
        \step   3, 27, 31, 7, \a
.endm
.macro  expbody each, clamp
        adr     x9, k_expf
        ldp     q4, q5, [x9]                    // lowest input, highest
        \each   \clamp
        ldp     q4, q5, [x9, #32]               // 1.5 x 2^23; its bits less 127
        ldr     q6, [x9, #64]                   // log2(e), ln2 high, ln2 low, c6
        \each   e_red
        \each   e_p1
        \each   e_pu, 96
        \each   e_pt, 112
        \each   e_pu, 128
        \each   e_pt, 144
        \each   e_pu, 144
        \each   e_scale
        ret
.endm

// expf16: v0-v3 = exp of each, for values not above 88.38: it has no upper
// clamp. (The clamp also made a signalling NaN's lane +0; here that lane
// comes out a NaN.) Softmax's values are x - max: none is above zero, and
// none is a NaN unless one is among x, when it calls expf8 instead. SiLU's
// are -|x|, and for a NaN x its result is that NaN whatever comes back.
// Clobbers x9, v4-v7, v24-v31.
expf16: expbody each4, e_floor

// expf8: v0, v1 = exp(v0), exp(v1). Clobbers x9, v4-v7, v24, v25, v28, v29.
// expf4: v0 = exp(v0). expf1: s0 = exp(s0). The same clobbers.
expf1:  dup     v0.4s, v0.s[0]
expf4:  mov     v1.16b, v0.16b
expf8:  expbody each2, e_clamp

        .ifndef LFM3                            // (LFM3 has its own: engine/lfm3x.s)
// ----------------------------------------------------------------------------
// poly64: d3 = Horner polynomial in d2.   Clobbers x9, w10, d4.
// x9 = coefficients, highest first, w10 = degree. Leaves x9 after the last.
// ----------------------------------------------------------------------------
poly64:
        ldr     d3, [x9], #8
1:      ldr     d4, [x9], #8
        fmadd   d3, d3, d2, d4
        subs    w10, w10, #1
        b.ne    1b
        ret

// ----------------------------------------------------------------------------
// sincos64: d0 = sin(d0), d1 = cos(d0).   Clobbers x9-x12, v2-v5.
// Reduction by pi/2 in two parts, then degree-11 and degree-10 polynomials.
// ----------------------------------------------------------------------------
sincos64:
        mov     x12, x30
        ldr     d1, k_2_pi
        fmul    d1, d0, d1
        frintn  d1, d1                          // quadrant count
        fcvtns  x11, d1                         // as x86 cvtsd2si: too large
        cmn     x11, #1                         // gives INT64_MIN, not MAX
        cinc    x11, x11, vs
        ldr     d2, k_pio2_hi
        fmsub   d0, d1, d2, d0
        ldr     d2, k_pio2_lo
        fmsub   d0, d1, d2, d0                  // r
        fmul    d2, d0, d0
        adr     x9, k_sin
        mov     w10, #5
        bl      poly64
        fmul    d5, d3, d0                      // sin r
        mov     w10, #5
        bl      poly64                          // d3 = cos r; k_cos follows k_sin
        tbz     x11, #0, 1f                     // odd quadrant: (s, c) -> (c, -s)
        fmov    d4, d5
        fmov    d5, d3
        fneg    d3, d4
1:      tbz     x11, #1, 2f                     // quadrants 2, 3: negate both
        fneg    d5, d5
        fneg    d3, d3
2:      fmov    d0, d5
        fmov    d1, d3
        ret     x12

// ----------------------------------------------------------------------------
// log64: d0 = ln(d0), d0 > 0.             Clobbers x9-x12, v1-v4.
// x = m 2^e with m in [sqrt(1/2), sqrt 2); ln m = 2u(1 + u^2/3 + .. + u^12/13),
// u = (m - 1)/(m + 1).
// ----------------------------------------------------------------------------
log64:
        mov     x12, x30
        fmov    x9, d0
        ubfx    x11, x9, #52, #11
        sub     x11, x11, #1023                 // e
        and     x9, x9, #0x000fffffffffffff
        orr     x9, x9, #0x3ff0000000000000
        fmov    d0, x9                          // m in [1, 2)
        ldr     d1, k_sqrt2
        fcmp    d0, d1
        b.lt    1f
        fmov    d1, #0.5
        fmul    d0, d0, d1
        add     x11, x11, #1
1:      fmov    d1, #1.0
        fsub    d2, d0, d1
        fadd    d3, d0, d1
        fdiv    d0, d2, d3                      // u
        fmul    d2, d0, d0
        adr     x9, k_log
        mov     w10, #6
        bl      poly64
        fmul    d3, d3, d0
        fadd    d3, d3, d3                      // ln m
        scvtf   d4, x11
        ldr     d1, k_ln2
        fmadd   d0, d4, d1, d3
        ret     x12

// ----------------------------------------------------------------------------
// exp64: d0 = exp(d0).                    Clobbers x9-x12, v1-v4.
// Reduction by ln 2, degree-10 polynomial, scale by 2^k.
// ----------------------------------------------------------------------------
exp64:
        mov     x12, x30
        ldr     d1, k_log2e
        fmul    d1, d0, d1
        frintn  d1, d1                          // k
        fcvtns  x11, d1                         // as x86 cvtsd2si: too large
        cmn     x11, #1                         // gives INT64_MIN, not MAX
        cinc    x11, x11, vs
        ldr     d2, k_ln2
        fmsub   d0, d1, d2, d0
        movi    d2, #0                          // upstream's low part of ln2 is 0.0
        fmsub   d2, d1, d2, d0                  // r
        adr     x9, k_exp
        mov     w10, #10
        bl      poly64
        add     x11, x11, #1023
        lsl     x11, x11, #52
        fmov    d2, x11                         // 2^k
        fmul    d0, d3, d2
        // Input near DBL_MAX gives inf * 0 above: the default NaN, which is
        // negative on x86 and positive here. Match x86.
        fmov    x9, d0
        mov     x10, #0x7ff8000000000000
        cmp     x9, x10
        b.ne    1f
        fneg    d0, d0
1:      ret     x12

// ----------------------------------------------------------------------------
// void rope_init(double *out, u64 head_dim, float theta)
// out[i] = exp(-ln(theta) 2i / head_dim), i < head_dim / 2
// ----------------------------------------------------------------------------
fn rope_init
        push2   x29, x30
        fcvt    d0, s0
        bl      log64
        scvtf   d1, x1
        fdiv    d0, d0, d1
        fneg    d16, d0                         // -ln(theta) / head_dim
        lsr     x13, x1, #1
        mov     x14, #0
1:      cmp     x14, x13
        b.hs    2f
        lsl     x15, x14, #1
        scvtf   d0, x15
        fmul    d0, d0, d16
        bl      exp64
        str     d0, [x0, x14, lsl #3]
        add     x14, x14, #1
        b       1b
2:      pop2    x29, x30
        ret

// ----------------------------------------------------------------------------
// void rope_cs(float *cos, float *sin, const double *inv_freq,
//              u64 half_dim, u64 pos)
// cos[i], sin[i] of pos * inv_freq[i]
// ----------------------------------------------------------------------------
fn rope_cs
        push2   x29, x30
        scvtf   d16, x4
        mov     x13, #0
1:      cmp     x13, x3
        b.hs    2f
        ldr     d0, [x2, x13, lsl #3]
        fmul    d0, d16, d0
        bl      sincos64
        fcvt    s0, d0
        fcvt    s1, d1
        str     s0, [x1, x13, lsl #2]
        str     s1, [x0, x13, lsl #2]
        add     x13, x13, #1
        b       1b
2:      pop2    x29, x30
        ret

// ----------------------------------------------------------------------------
// void rope_apply(float *vec, const float *cos, const float *sin,
//                 u64 n_heads, u64 head_dim)
// Split-half rotation of each head: with a, b the two halves,
//   a' = a cos - b sin,  b' = b cos + a sin
// ----------------------------------------------------------------------------
fn rope_apply
        lsl     x9, x4, #1                      // bytes in half a head
1:      cbz     x3, 4f
        add     x10, x0, x9                     // second half
        mov     x11, #0
2:      cmp     x11, x9
        b.hs    3f
        ldr     q0, [x0, x11]
        ldr     q1, [x10, x11]
        ldr     q2, [x1, x11]
        ldr     q3, [x2, x11]
        fmul    v4.4s, v0.4s, v2.4s
        fmls    v4.4s, v1.4s, v3.4s
        fmul    v5.4s, v1.4s, v2.4s
        fmla    v5.4s, v0.4s, v3.4s
        str     q4, [x0, x11]
        str     q5, [x10, x11]
        add     x11, x11, #16
        b       2b
3:      add     x0, x10, x9
        sub     x3, x3, #1
        b       1b
4:      ret

// ----------------------------------------------------------------------------
// void rmsnorm(float *out, const float *x, const float *w, u64 n, float eps)
// out = x w / sqrt(mean(x^2) + eps)
// The sum of squares runs in four 8-lane accumulators, as upstream:
// (v16,v17) (v18,v19) (v20,v21) (v22,v23), low lanes first.
// ----------------------------------------------------------------------------
fn rmsnorm
        fmov    s24, s0
        .irp    r, 16, 17, 18, 19, 20, 21, 22, 23
        movi    v\r\().2d, #0
        .endr
        mov     x9, x1
        add     x10, x1, x3, lsl #2
1:      cmp     x9, x10
        b.hs    2f
        ldp     q0, q1, [x9], #32
        fmla    v16.4s, v0.4s, v0.4s
        fmla    v17.4s, v1.4s, v1.4s
        ldp     q0, q1, [x9], #32
        fmla    v18.4s, v0.4s, v0.4s
        fmla    v19.4s, v1.4s, v1.4s
        ldp     q0, q1, [x9], #32
        fmla    v20.4s, v0.4s, v0.4s
        fmla    v21.4s, v1.4s, v1.4s
        ldp     q0, q1, [x9], #32
        fmla    v22.4s, v0.4s, v0.4s
        fmla    v23.4s, v1.4s, v1.4s
        b       1b
2:      fadd    v16.4s, v16.4s, v18.4s          // (a0 + a1) + (a2 + a3)
        fadd    v17.4s, v17.4s, v19.4s
        fadd    v20.4s, v20.4s, v22.4s
        fadd    v21.4s, v21.4s, v23.4s
        fadd    v16.4s, v16.4s, v20.4s
        fadd    v17.4s, v17.4s, v21.4s
        fadd    v16.4s, v16.4s, v17.4s          // low + high lanes
        faddp   v16.4s, v16.4s, v16.4s
        faddp   s16, v16.2s
        scvtf   s2, x3
        fdiv    s1, s16, s2
        fadd    s1, s1, s24
        fsqrt   s1, s1
        fmov    s2, #1.0
        fdiv    s1, s2, s1                      // 1 / rms
        cbz     x3, 4f
3:      ldr     q2, [x1], #16
        ldr     q3, [x2], #16
        fmul    v2.4s, v2.4s, v1.s[0]
        fmul    v2.4s, v2.4s, v3.4s
        str     q2, [x0], #16
        subs    x3, x3, #4
        b.ne    3b
4:      ret

        .endif

// ----------------------------------------------------------------------------
// void softmax(float *x, u64 n)
// Sums exp(x - max) eight lanes at a time, v17 the low four and v18 the high
// four, then the remaining elements one by one, as upstream. The max is
// upstream's one-by-one scan when a NaN is among the values; otherwise the
// largest is the same value however it is found (a zero's sign aside, which
// exp of x - max does not see), and it is found eight values at a time in
// two running maxima: one is a chain of fmax, two cycles each on this core.
// Found that way no x - max is above zero, and the sixteens go through
// expf16. Found one by one (x10 not zero: a NaN, or fewer than four values)
// all go by eights, through expf8 and its clamp, in the same order.
// ----------------------------------------------------------------------------
fn softmax
        push2   x29, x30
        subs    x11, x1, #4                     // the largest, eight at a time in
        b.lo    12f                             // two running maxima, then four,
        mov     x12, x0                         // then the last four
        add     x13, x0, x11, lsl #2
        ldr     q16, [x13]
        mov     v17.16b, v16.16b
        sub     x11, x13, #16
11:     cmp     x12, x11
        b.hi    13f
        ldp     q0, q1, [x12], #32
        fmax    v16.4s, v16.4s, v0.4s
        fmax    v17.4s, v17.4s, v1.4s
        b       11b
13:     cmp     x12, x13
        b.hs    14f
        ldr     q0, [x12]
        fmax    v16.4s, v16.4s, v0.4s
14:     fmax    v16.4s, v16.4s, v17.4s
        fmaxv   s16, v16.4s
        mov     x10, #0
        fcmp    s16, s16                        // a NaN among them: upstream's order
        b.vc    2f                              // decides, one by one, and x10 says so
12:     ldr     s16, [x0]
        mov     x10, #1
1:      cmp     x10, x1
        b.hs    2f
        ldr     s1, [x0, x10, lsl #2]
        fcmp    s16, s1
        fcsel   s16, s16, s1, gt                // max, x86 maxss operand order
        add     x10, x10, #1
        b       1b
2:      dup     v16.4s, v16.s[0]
        movi    v17.2d, #0
        movi    v18.2d, #0
        mov     x11, #0
        mov     x12, x0
        cbnz    x10, 31f                        // then x - max may be above zero
3:      add     x13, x11, #16                   // sixteen at a time,
        cmp     x13, x1
        b.hi    31f
        ldp     q0, q1, [x12]
        ldp     q2, q3, [x12, #32]
        fsub    v0.4s, v0.4s, v16.4s
        fsub    v1.4s, v1.4s, v16.4s
        fsub    v2.4s, v2.4s, v16.4s
        fsub    v3.4s, v3.4s, v16.4s
        bl      expf16
        stp     q0, q1, [x12], #32
        stp     q2, q3, [x12], #32
        fadd    v17.4s, v17.4s, v0.4s
        fadd    v18.4s, v18.4s, v1.4s
        fadd    v17.4s, v17.4s, v2.4s
        fadd    v18.4s, v18.4s, v3.4s
        mov     x11, x13
        b       3b
31:     add     x13, x11, #8                    // eight,
        cmp     x13, x1
        b.hi    4f
        ldp     q0, q1, [x12]
        fsub    v0.4s, v0.4s, v16.4s
        fsub    v1.4s, v1.4s, v16.4s
        bl      expf8
        stp     q0, q1, [x12], #32
        fadd    v17.4s, v17.4s, v0.4s
        fadd    v18.4s, v18.4s, v1.4s
        mov     x11, x13
        b       31b
4:      fadd    v17.4s, v17.4s, v18.4s
        faddp   v17.4s, v17.4s, v17.4s
        faddp   s17, v17.2s
5:      cmp     x11, x1
        b.hs    6f
        ldr     s0, [x12]
        fsub    s0, s0, s16
        bl      expf1
        str     s0, [x12], #4
        fadd    s17, s17, s0
        add     x11, x11, #1
        b       5b
6:      fmov    s0, #1.0
        fdiv    s17, s0, s17                    // 1 / sum
        mov     x12, x0
        mov     x11, x1
7:      subs    x11, x11, #4
        b.lo    8f
        ldr     q0, [x12]
        fmul    v0.4s, v0.4s, v17.s[0]
        str     q0, [x12], #16
        b       7b
8:      adds    x11, x11, #4
        b.eq    10f
9:      ldr     s0, [x12]
        fmul    s0, s0, s17
        str     s0, [x12], #4
        subs    x11, x11, #1
        b.ne    9b
10:     pop2    x29, x30
        ret

        .ifndef LFM3
// ----------------------------------------------------------------------------
// void silu_mul(float *gate, const float *up, u64 n)
// gate = silu(gate) * up, without overflow: with e = exp(-|x|),
//   silu(x) = (x < 0 ? e : 1) x / (1 + e)
// ----------------------------------------------------------------------------
fn silu_mul
        cbz     x2, 2f
        push2   x29, x30
        fmov    v19.4s, #1.0
1:      cmp     x2, #16                         // sixteen at a time, then eight
        b.lo    3f
        ldp     q20, q21, [x0]
        ldp     q22, q23, [x0, #32]
        fabs    v0.4s, v20.4s
        fabs    v1.4s, v21.4s
        fabs    v2.4s, v22.4s
        fabs    v3.4s, v23.4s
        fneg    v0.4s, v0.4s
        fneg    v1.4s, v1.4s
        fneg    v2.4s, v2.4s
        fneg    v3.4s, v3.4s
        bl      expf16
        cmlt    v4.4s, v20.4s, #0               // sign bit of x
        bsl     v4.16b, v0.16b, v19.16b
        fadd    v0.4s, v0.4s, v19.4s
        fmul    v4.4s, v4.4s, v20.4s
        fdiv    v4.4s, v4.4s, v0.4s
        cmlt    v5.4s, v21.4s, #0               // sign bit of x
        bsl     v5.16b, v1.16b, v19.16b
        fadd    v1.4s, v1.4s, v19.4s
        fmul    v5.4s, v5.4s, v21.4s
        fdiv    v5.4s, v5.4s, v1.4s
        cmlt    v6.4s, v22.4s, #0               // sign bit of x
        bsl     v6.16b, v2.16b, v19.16b
        fadd    v2.4s, v2.4s, v19.4s
        fmul    v6.4s, v6.4s, v22.4s
        fdiv    v6.4s, v6.4s, v2.4s
        cmlt    v7.4s, v23.4s, #0               // sign bit of x
        bsl     v7.16b, v3.16b, v19.16b
        fadd    v3.4s, v3.4s, v19.4s
        fmul    v7.4s, v7.4s, v23.4s
        fdiv    v7.4s, v7.4s, v3.4s
        ldp     q24, q25, [x1], #32
        ldp     q26, q27, [x1], #32
        fmul    v4.4s, v4.4s, v24.4s
        fmul    v5.4s, v5.4s, v25.4s
        fmul    v6.4s, v6.4s, v26.4s
        fmul    v7.4s, v7.4s, v27.4s
        stp     q4, q5, [x0], #32
        stp     q6, q7, [x0], #32
        subs    x2, x2, #16
        b.ne    1b
        b       4f
3:      ldp     q20, q21, [x0]
        fabs    v0.4s, v20.4s
        fabs    v1.4s, v21.4s
        fneg    v0.4s, v0.4s
        fneg    v1.4s, v1.4s
        bl      expf8
        cmlt    v4.4s, v20.4s, #0               // sign bit of x
        bsl     v4.16b, v0.16b, v19.16b
        fadd    v0.4s, v0.4s, v19.4s
        fmul    v4.4s, v4.4s, v20.4s
        fdiv    v4.4s, v4.4s, v0.4s
        cmlt    v5.4s, v21.4s, #0               // sign bit of x
        bsl     v5.16b, v1.16b, v19.16b
        fadd    v1.4s, v1.4s, v19.4s
        fmul    v5.4s, v5.4s, v21.4s
        fdiv    v5.4s, v5.4s, v1.4s
        ldp     q24, q25, [x1], #32
        fmul    v4.4s, v4.4s, v24.4s
        fmul    v5.4s, v5.4s, v25.4s
        stp     q4, q5, [x0], #32
4:      pop2    x29, x30
2:      ret

        .endif

// ----------------------------------------------------------------------------
// void vec_add(float *dst, const float *src, u64 n)        dst += src
// ----------------------------------------------------------------------------
fn vec_add
        cbz     x2, 2f
1:      ldp     q0, q1, [x0]
        ldp     q2, q3, [x1], #32
        fadd    v0.4s, v0.4s, v2.4s
        fadd    v1.4s, v1.4s, v3.4s
        stp     q0, q1, [x0], #32
        subs    x2, x2, #8
        b.ne    1b
2:      ret

// ----------------------------------------------------------------------------
// u64 argmax(const float *x, u64 n)
// Upstream's scan, kept exactly so that ties and NaN resolve the same way:
// eight running maxima, lane i over x[i], x[i+8], .. with a strict compare,
// then the lanes reduced in order, an equal value winning only with a
// smaller index. The last n mod 8 elements are compared one by one.
// ----------------------------------------------------------------------------
fn argmax
        mov     x9, #0                          // best index
        ldr     s0, [x0]                        // best value
        mov     x10, #1
        cmp     x1, #8
        b.lo    6f
        sub     sp, sp, #64                     // 8 values, 8 indices
        ldp     q0, q1, [x0]
        ldr     q2, k_iota4
        movi    v4.4s, #4
        add     v3.4s, v2.4s, v4.4s             // indices 0..7 in (v2, v3)
        movi    v4.4s, #8
        add     v5.4s, v2.4s, v4.4s             // indices of the next eight
        add     v6.4s, v3.4s, v4.4s
        mov     x10, #8
        and     x11, x1, #~7
1:      cmp     x10, x11
        b.hs    2f
        add     x12, x0, x10, lsl #2
        ldp     q16, q17, [x12]
        fcmgt   v18.4s, v16.4s, v0.4s
        fcmgt   v19.4s, v17.4s, v1.4s
        bit     v0.16b, v16.16b, v18.16b
        bit     v1.16b, v17.16b, v19.16b
        bit     v2.16b, v5.16b, v18.16b
        bit     v3.16b, v6.16b, v19.16b
        add     v5.4s, v5.4s, v4.4s
        add     v6.4s, v6.4s, v4.4s
        add     x10, x10, #8
        b       1b
2:      stp     q0, q1, [sp]
        stp     q2, q3, [sp, #32]
        ldr     s0, [sp]
        ldr     w9, [sp, #32]
        mov     x12, #1
3:      ldr     s1, [sp, x12, lsl #2]
        add     x13, sp, #32
        ldr     w13, [x13, x12, lsl #2]
        fcmp    s1, s0
        b.gt    4f
        b.lt    5f                              // less, or unordered
        cmp     x13, x9
        b.hs    5f
4:      fmov    s0, s1
        mov     x9, x13
5:      add     x12, x12, #1
        cmp     x12, #8
        b.lo    3b
        add     sp, sp, #64
6:      cmp     x10, x1                         // one by one from x10
        b.hs    8f
        ldr     s1, [x0, x10, lsl #2]
        fcmp    s1, s0
        b.le    7f                              // not greater, or unordered
        fmov    s0, s1
        mov     x9, x10
7:      add     x10, x10, #1
        b       6b
8:      mov     x0, x9
        ret

// ----------------------------------------------------------------------------
// u64 sample_top_p(const float *logits, float *probs, u64 vocab,
//                  float temp, float topp, u64 *rng)
// probs = softmax(logits / temp). Draws u in [0, 1) from xorshift64*, then
// walks the cumulative sum of the tokens whose probability is at least
// max_p (1 - topp); with 1 - topp <= 1e-5, of all tokens. The scaling by
// 1 / temp and the search for max_p go four values at a time. The two sums
// are in upstream's order, one value at a time, but pass every sixteen
// values none of which is kept (kept); beside a kept one the others add
// -0.0, which changes no sum, so that nothing branches on which are kept.
// What this added is in .late, and the routine is as long here as it was.
// ----------------------------------------------------------------------------
fn sample_top_p
        push2   x29, x30
        fmov    s20, s1                         // topp
        mov     x14, x1                         // probs
        mov     x15, x2                         // vocab
        fmov    s2, #1.0
        fdiv    s2, s2, s0                      // 1 / temp
        mov     x9, x14
        subs    x10, x15, #4                    // four at a time, then the rest
        b.lo    12f
11:     ldr     q3, [x0], #16
        fmul    v3.4s, v3.4s, v2.s[0]
        str     q3, [x9], #16
        subs    x10, x10, #4
        b.hs    11b
12:     adds    x10, x10, #4
        b.eq    2f
1:      ldr     s3, [x0], #4
        fmul    s3, s3, s2
        str     s3, [x9], #4
        subs    x10, x10, #1
        b.ne    1b
2:      mov     x0, x14
        mov     x1, x15
        bl      softmax

        ldr     x9, [x3]                        // xorshift64*
        eor     x9, x9, x9, lsr #12
        eor     x9, x9, x9, lsl #25
        eor     x9, x9, x9, lsr #27
        str     x9, [x3]
        ldr     x10, k_xorshift
        mul     x9, x9, x10
        lsr     x9, x9, #40
        ucvtf   s0, w9, #24                     // u = top 24 bits / 2^24

        fmov    s5, #1.0
        fsub    s5, s5, s20                     // 1 - topp
        movi    d6, #0                          // running sum
        mov     x0, #0
        ldr     s1, k_1e_5
        fcmp    s5, s1
        b.le    7f                              // also when unordered

        subs    x11, x15, #4                    // max probability: four at a time,
        b.lo    32f                             // as softmax finds its largest
        mov     x12, x14
        add     x13, x14, x11, lsl #2
        ldr     q3, [x13]
31:     cmp     x12, x13
        b.hs    33f
        ldr     q1, [x12], #16
        fmax    v3.4s, v3.4s, v1.4s
        b       31b
33:     fmaxv   s3, v3.4s
        fcmp    s3, s3
        b.vc    4f
32:     ldr     s3, [x14]
        mov     x9, #1
3:      cmp     x9, x15
        b.hs    4f
        ldr     s1, [x14, x9, lsl #2]
        fcmp    s3, s1
        fcsel   s3, s3, s1, gt
        add     x9, x9, #1
        b       3b
4:      fmul    s3, s3, s5                      // threshold
        movi    v5.4s, #0x80, lsl #24           // -0.0
        mov     x9, #0
5:      bl      kept                            // sum of the kept tokens
        b.hs    6f
51:     ldr     s7, [x14, x9, lsl #2]
        add     x9, x9, #1
        fcmp    s7, s3
        fcsel   s7, s7, s5, ge
        fadd    s6, s6, s7
        cmp     x9, x11
        b.lo    51b
        b       5b
6:      fmul    s0, s0, s6                      // target
        movi    d6, #0
        mov     x10, #0                         // last kept token
        mov     x9, #0
61:     bl      kept
        b.hs    63f
62:     ldr     s7, [x14, x9, lsl #2]
        fcmp    s7, s3
        fcsel   s7, s7, s5, ge
        csel    x10, x9, x10, ge
        fadd    s6, s6, s7
        fccmp   s6, s0, #8, ge                  // only a kept token ends it
        b.ge    63f
        add     x9, x9, #1
        cmp     x9, x11
        b.lo    62b
        b       61b
        nop                                     // two unused: the routine's
        nop                                     // length is what it was
8:      sub     x0, x15, #1                     // all tokens, and u not reached
        b       9f
63:     mov     x0, x10
9:      pop2    x29, x30
        ret

// The rest of sample_top_p is linked after everything else (link.ld), so
// that writing it moved no other instruction: where the kernels lie changes
// a prompt's rate by tenths of a percent (docs/RPI5.md, 13 Dec 2026).
        .section .late, "ax"
7:      cmp     x0, x15                         // all tokens
        b.hs    8b
        ldr     s7, [x14, x0, lsl #2]
        fadd    s6, s6, s7
        fcmp    s6, s0
        b.ge    9b
        add     x0, x0, #1
        b       7b

// kept: x9, a place in the probabilities, moved past every 16 of them whose
// largest is under the threshold s3 (a NaN is not a largest: softmax leaves
// only quiet ones). x11 = where the ones to take one by one then end: 16 on,
// or the vocabulary's end when fewer are left. Flags: hs when none is left.
// Uses x12, v1, v2, v4, v7.
kept:   add     x11, x9, #16
        cmp     x11, x15
        b.hi    1f
        add     x12, x14, x9, lsl #2
        ldp     q1, q2, [x12]
        ldp     q4, q7, [x12, #32]
        fmaxnm  v1.4s, v1.4s, v2.4s
        fmaxnm  v4.4s, v4.4s, v7.4s
        fmaxnm  v1.4s, v1.4s, v4.4s
        fmaxnmv s1, v1.4s
        fcmp    s1, s3
        b.ge    2f
        mov     x9, x11
        b       kept
1:      mov     x11, x15
2:      cmp     x9, x15
        ret

// ============================================================================
// Constants: upstream's bit patterns. Tables are in the order they are read.
// ============================================================================
        .section .rodata
        .balign 8
k_xorshift:     .quad   0x2545f4914f6cdd1d
k_sqrt2:        .quad   0x3ff6a09e667f3bcd
k_ln2:          .quad   0x3fe62e42fefa39ef
k_log2e:        .quad   0x3ff71547652b82fe
k_2_pi:         .quad   0x3fe45f306dc9c883
k_pio2_hi:      .quad   0x3ff921fb54400000
k_pio2_lo:      .quad   0x3dd0b4611a626331
k_sin:          .quad   0xbe5ae64567f542dc      // -1/11!
                .quad   0x3ec71de3a556c736      //  1/9!
                .quad   0xbf2a01a01a01a01a      // -1/7!
                .quad   0x3f81111111111111      //  1/5!
                .quad   0xbfc5555555555555      // -1/3!
                .quad   0x3ff0000000000000
k_cos:          .quad   0xbe927e4fb7789f71      // -1/10!
                .quad   0x3efa01a01a01a01a      //  1/8!
                .quad   0xbf56c16c16c16c17      // -1/6!
                .quad   0x3fa5555555555555      //  1/4!
                .quad   0xbfe0000000000000      // -1/2!
                .quad   0x3ff0000000000000
k_log:          .quad   0x3fb3b13b13b13b14      // 1/13
                .quad   0x3fb745d1745d1746      // 1/11
                .quad   0x3fbc71c71c71c71c      // 1/9
                .quad   0x3fc2492492492492      // 1/7
                .quad   0x3fc999999999999a      // 1/5
                .quad   0x3fd5555555555555      // 1/3
                .quad   0x3ff0000000000000
k_exp:          .quad   0x3e927e4fb7789f71      // 1/10!
                .quad   0x3ec71de3a556c736      // 1/9!
                .quad   0x3efa01a01a01a01a      // 1/8!
                .quad   0x3f2a01a01a01a01a      // 1/7!
                .quad   0x3f56c16c16c16c17      // 1/6!
                .quad   0x3f81111111111111      // 1/5!
                .quad   0x3fa5555555555555      // 1/4!
                .quad   0x3fc5555555555555      // 1/3!
                .quad   0x3fe0000000000000      // 1/2!
                .quad   0x3ff0000000000000
                .quad   0x3ff0000000000000
k_iota4:        .word   0, 1, 2, 3
        .balign 16
k_expf:
                .word   0xc2aeac50, 0xc2aeac50, 0xc2aeac50, 0xc2aeac50    // -87.3365447504
                .word   0x42b0c0a5, 0x42b0c0a5, 0x42b0c0a5, 0x42b0c0a5    // 88.3762626647949
                .word   0x4b400000, 0x4b400000, 0x4b400000, 0x4b400000    // 1.5 x 2^23
                .word   0x4b3fff81, 0x4b3fff81, 0x4b3fff81, 0x4b3fff81    // its bits less 127
                .word   0x3fb8aa3b, 0x3f318000, 0xb95e8083, 0x3ab60b61  // log2(e); ln2, high and low; 1/6!
                .word   0x3c088889, 0x3c088889, 0x3c088889, 0x3c088889    // 1/5!
                .word   0x3d2aaaab, 0x3d2aaaab, 0x3d2aaaab, 0x3d2aaaab    // 1/4!
                .word   0x3e2aaaab, 0x3e2aaaab, 0x3e2aaaab, 0x3e2aaaab    // 1/3!
                .word   0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000    // 1/2!
                .word   0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000    // 1, twice
k_1e_5:         .word   0x3727c5ac
