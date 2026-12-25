// ============================================================================
// tests/kt.s -- kernel vector driver (Linux, test-time only).
//
// Reads a stream of records on stdin, calls one engine routine per record and
// writes each record's output bytes to stdout. tests/kernels.py compares that
// with the oracle's bytes; op 40 is this tree's own, for tests/head2.py, and
// with LFM3 ops 9, 10, 12, 26 to 30 and 41 on are its routines, which
// tests/lfm3_kernel.py holds to NumPy (46 is its output layer in two stages;
// 47 to 56 are Qwen3.5's, for tests/q35_kernel.py; 57 is MiniCPM5-1B's table
// of likely next tokens, for tests/ngram.py). The
// record layout is the one the vectors in
// tests/expected/kernels were recorded with (jpr5/llm.asm aarch64/tests):
//
//   +0  u64 op        +8  u64 record length    +16 u64 offset of the output
//   +24 u64 output length                      +32 u64 a[12] arguments
//
// An argument that names a buffer is an offset from the record start. The
// routine writes into the output area of the record itself.
//
// Every call goes through `checked`, which fills the callee-saved registers
// with known values and exits with status 3 if the routine changes any, or sp.
// Exit status: 0 done, 2 unknown op, 3 register contract broken, 4 input too big.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .ifdef  LFM3
        .include "engine/constants.inc"
        .endif

        .equ    SYS_READ, 63
        .equ    SYS_WRITE, 64
        .equ    SYS_EXIT, 94
        .equ    IN_MAX, 96 << 20
        .equ    OUT_OFF, 16
        .equ    OUT_LEN, 24
        .equ    A0, 32
        .equ    A1, 40
        .equ    A2, 48
        .equ    A3, 56
        .equ    A4, 64
        .equ    A5, 72
        .equ    A6, 80
        .equ    A8, 96

// buf reg, field: reg = address of the buffer an argument names (x19 = record)
.macro  buf reg, field
        ldr     \reg, [x19, #\field]
        add     \reg, \reg, x19
.endm

.macro  op number, handler                      // one dispatch table entry
        .word   \number, \handler - ops
.endm

.macro  call routine
        adr     x16, \routine
        bl      checked
.endm

        .text
        .global _start
_start:
        adrl    x20, inbuf
        mov     x21, #0
1:      mov     x0, #0                          // read all of stdin
        add     x1, x20, x21
        mov     x2, #IN_MAX
        subs    x2, x2, x21
        b.eq    too_big
        mov     x8, #SYS_READ
        svc     #0
        cmp     x0, #0
        b.le    2f
        add     x21, x21, x0
        b       1b
2:      add     x21, x20, x21                   // end of input
        mov     x19, x20
next:   cmp     x19, x21
        b.hs    done
        ldr     x9, [x19]
        adr     x10, ops
5:      ldp     w11, w12, [x10], #8             // (op, handler - ops) pairs
        cbz     w11, bad_op
        cmp     x11, x9
        b.ne    5b
        adr     x10, ops
        add     x10, x10, w12, sxtw
        br      x10
after:  ldr     x2, [x19, #OUT_LEN]             // write the output area
        buf     x1, OUT_OFF
3:      cbz     x2, 4f
        mov     x0, #1
        mov     x8, #SYS_WRITE
        svc     #0
        cmp     x0, #0
        b.le    bad_op
        add     x1, x1, x0
        sub     x2, x2, x0
        b       3b
4:      ldr     x9, [x19, #8]
        add     x19, x19, x9
        b       next

done:   mov     x0, #0
        b       exit
bad_op: mov     x0, #2
        b       exit
too_big:
        mov     x0, #4
exit:   mov     x8, #SYS_EXIT
        svc     #0

// checked: call x16 with x0-x7, v0-v7 as set; verify x19-x28, d8-d15 and sp.
checked:
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x9, sp
        str     x9, [sp, #96]
        mov     x9, #0x5555555555555555
        .irp    r, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28
        add     x\r, x9, #\r
        .endr
        .irp    r, 8, 9, 10, 11, 12, 13, 14, 15
        add     x10, x9, #\r
        fmov    d\r, x10
        .endr
        blr     x16
        mov     x9, #0x5555555555555555
        .irp    r, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28
        add     x10, x9, #\r
        cmp     x10, x\r
        b.ne    broken
        .endr
        .irp    r, 8, 9, 10, 11, 12, 13, 14, 15
        add     x10, x9, #\r
        fmov    x11, d\r
        cmp     x10, x11
        b.ne    broken
        .endr
        mov     x10, sp
        ldr     x11, [sp, #96]
        cmp     x10, x11
        b.ne    broken
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret
broken: mov     x0, #3
        b       exit

// ------------------------------------------------------------------ math ----
h_expf8:                                        // 8 floats: two expf4 calls
        buf     x9, A0
        buf     x22, OUT_OFF
        ldp     q0, q21, [x9]
        bl      expf4
        str     q0, [x22]
        mov     v0.16b, v21.16b
        bl      expf4
        str     q0, [x22, #16]
        b       after
h_expf1:
        ldr     s0, [x19, #A0]
        bl      expf1
        buf     x9, OUT_OFF
        str     s0, [x9]
        b       after
        .ifndef LFM3
h_sincos64:
        ldr     d0, [x19, #A0]
        bl      sincos64
        buf     x9, OUT_OFF
        stp     d0, d1, [x9]
        b       after
h_log64:
        ldr     d0, [x19, #A0]
        bl      log64
        b       put_d0
h_exp64:
        ldr     d0, [x19, #A0]
        bl      exp64
put_d0: buf     x9, OUT_OFF
        str     d0, [x9]
        b       after
h_rope_init:
        buf     x0, OUT_OFF
        ldr     x1, [x19, #A0]
        ldr     s0, [x19, #A1]
        call    rope_init
        b       after
h_rope_cs:
        buf     x0, OUT_OFF
        buf     x1, A3
        buf     x2, A0
        ldr     x3, [x19, #A1]
        ldr     x4, [x19, #A2]
        call    rope_cs
        b       after
        .endif
h_rope_apply:
        .ifdef  Q35                             // a0 heads of 256, a1 32 cosines and 32 sines, a3 heads
        buf     x0, OUT_OFF
        buf     x1, A0
        ldr     x2, [x19, #A3]
        lsl     x2, x2, #10
        bl      copy
        buf     x0, OUT_OFF
        buf     x1, A1
        ldr     x2, [x19, #A3]
        call    rope32
        b       after
        .endif
        .ifdef  MC5                             // a0 heads of 128, a1 cos, a2 sin, a3 heads
        buf     x0, OUT_OFF
        buf     x1, A0
        ldr     x2, [x19, #A3]
        lsl     x2, x2, #9
        bl      copy
        buf     x0, OUT_OFF
        buf     x1, A1
        buf     x2, A2
        ldr     x3, [x19, #A3]
        .ifndef Q35
        call    rope_pairs
        .endif
        .else
        buf     x0, OUT_OFF
        buf     x1, A0
        buf     x2, A1
        ldr     x3, [x19, #A2]
        ldr     x4, [x19, #A3]
        call    rope_apply
        .endif
        b       after
h_rmsnorm:
        buf     x0, OUT_OFF
        buf     x1, A0
        buf     x2, A1
        ldr     x3, [x19, #A2]
        ldr     s0, [x19, #A3]
        call    rmsnorm
        b       after
h_softmax:
        buf     x0, OUT_OFF
        ldr     x1, [x19, #A0]
        call    softmax
        b       after
h_silu_mul:
        buf     x0, OUT_OFF
        buf     x1, A0
        ldr     x2, [x19, #A1]
        call    silu_mul
        b       after
h_vec_add:
        buf     x0, OUT_OFF
        buf     x1, A0
        ldr     x2, [x19, #A1]
        call    vec_add
        b       after
h_argmax:
        buf     x0, A0
        ldr     x1, [x19, #A1]
        call    argmax
put_x0: buf     x9, OUT_OFF
        str     x0, [x9]
        b       after
h_sample:                                       // output: token, rng, probs
        buf     x0, A0
        buf     x1, OUT_OFF
        add     x3, x1, #8
        add     x1, x1, #16
        ldr     x2, [x19, #A1]
        ldr     s0, [x19, #A2]
        ldr     s1, [x19, #A3]
        call    sample_top_p
        b       put_x0

// ---------------------------------------------------------------- matmul ----
        .ifndef LFM3
h_quant:                                        // output: g_xq: K values, K/32 scales
        buf     x0, A0
        mov     x1, #0
        mov     x2, #0
        ldr     x4, [x19, #A1]
        lsr     x3, x4, #5
        call    quant_x
        buf     x0, OUT_OFF
        adrl    x1, g_xq
        ldr     x2, [x19, #A1]
        bl      copy
        adrl    x1, g_xq
        ldr     x2, [x19, #A1]
        add     x1, x1, x2                      // the scales follow the values
        lsr     x2, x2, #3
        bl      copy
        b       after
        .endif
        .ifdef  Q4K
h_quant4:                                       // output: K values, K/32 scales, K/32 sums;
                                                // with LFM3 the vector as g_xt has it
        buf     x0, A0
        mov     x1, #0
        mov     x2, #0
        ldr     x4, [x19, #A1]
        .ifdef  CPM5
        lsr     x3, x4, #8
        .else
        lsr     x3, x4, #5
        .endif
        mov     x5, #1
        call    quant_x
        buf     x0, OUT_OFF
        ldr     x2, [x19, #A1]
        .ifdef  Q35_Q8                          // (8-bit rows' image: K values, K/32 scales as floats)
        adrl    x1, g_xt
        bl      copy
        ldr     x2, [x19, #A1]
        adrl    x1, g_xd
        lsr     x2, x2, #3
        .else
        .ifdef  LFM3
        adrl    x1, g_xt
        add     x2, x2, x2, lsr #3
        .else
        adrl    x1, g_xq
        add     x2, x2, x2, lsr #3
        bl      copy
        ldr     x2, [x19, #A1]
        adrl    x1, g_xsum
        lsr     x2, x2, #3
        .endif
        .endif
        bl      copy
        b       after
h_matmul4:                                      // a0: 2, Q4_K rows
        buf     x0, A2
        mov     x1, #0
        mov     x2, #0
        ldr     x4, [x19, #A3]
        .ifdef  CPM5
        lsr     x3, x4, #8
        .else
        lsr     x3, x4, #5
        .endif
        mov     x5, #1
        call    quant_x
        buf     x0, A1
        buf     x1, OUT_OFF
        ldr     x2, [x19, #A3]
        ldr     x3, [x19, #A4]
        ldr     x4, [x19, #A5]
        mov     x5, #1
        mov     x6, #0
        .ifdef  Q35_Q8                          // (8-bit rows, whatever a0)
        call    matmul8_range
        .else
        .ifdef  CPM5
        ldr     x9, [x19, #A0]                  // a0 6: 6-bit rows
        tbz     x9, #2, 1f
        call    matmul6_range
        b       after
1:
        .ifdef  Q35
        tbz     x9, #4, 2f                      // a0 18: 5-bit rows
        call    matmul5_range
        b       after
2:
        .endif
        .endif
        call    matmul4_range
        .endif
        b       after
        .ifdef  LFM3
h_matmul4n:                                     // a0 vectors of K, one after another;
        mov     x22, #0                         // each one's out is 4 a5 bytes on
1:      buf     x0, A2
        ldr     x4, [x19, #A3]
        mul     x9, x22, x4
        add     x0, x0, x9, lsl #2
        mov     x1, x22
        mov     x2, #0
        .ifdef  CPM5
        lsr     x3, x4, #8
        .else
        lsr     x3, x4, #5
        .endif
        ldr     x5, [x19, #A0]
        call    quant_x
        add     x22, x22, #1
        ldr     x9, [x19, #A0]
        cmp     x22, x9
        b.lo    1b
        buf     x0, A1
        buf     x1, OUT_OFF
        ldr     x2, [x19, #A3]
        ldr     x3, [x19, #A4]
        ldr     x4, [x19, #A5]
        ldr     x5, [x19, #A0]
        lsl     x6, x4, #2
        .ifdef  CPM5
        adrl    x9, g_ctx                       // a7 and a8 the turn; a6 1: 6-bit rows
        ldp     x10, x11, [x19, #A6 + 8]
        stp     x10, x11, [x9, #CTX_TURN_I]
        .ifndef Q35_Q8
        ldr     x9, [x19, #A6]
        cbz     x9, 2f
        .ifdef  Q35
        cmp     x9, #2                          // a6 2: 5-bit rows
        b.ne    3f
        call    matmul5_range
        b       after
3:
        .endif
        call    matmul6_range
        b       after
2:
        .endif
        .endif
        .ifdef  Q35_Q8                          // (8-bit rows, whatever a6)
        call    matmul8_range
        .else
        call    matmul4_range
        .endif
        b       after
        .endif
        .endif
        .ifdef  LFM3
// --------------------------------------------------- LFM3's own routines ----
h_expf:                                         // a0 floats, a1 how many: ll_expf of each
        buf     x22, A0
        buf     x23, OUT_OFF
        ldr     x24, [x19, #A1]
1:      ldr     s0, [x22], #4
        bl      ll_expf
        str     s0, [x23], #4
        subs    x24, x24, #1
        b.ne    1b
        b       after
        .ifndef CPM5
h_sigm:                                         // the same, sigm
        buf     x22, A0
        buf     x23, OUT_OFF
        ldr     x24, [x19, #A1]
1:      ldr     s0, [x22], #4
        call    sigm
        str     s0, [x23], #4
        subs    x24, x24, #1
        b.ne    1b
        b       after
        .endif
h_emb:                                          // a0 a row, a1 K
        buf     x0, A0
        buf     x1, OUT_OFF
        ldr     x2, [x19, #A1]
        .ifdef  Q35_Q8
        call    emb_row8
        .else
        .ifdef  EMB6
        call    emb_row6
        .else
        .ifdef  CPM5
        call    emb_row4
        .else
        call    emb_row
        .endif
        .endif
        .endif
        b       after
        .ifdef  NGRAM
h_ngram:                                        // a0 the table as the file has it, a1 how many questions; the
        adrl    x9, g_ctx                       // output area is a question each 32 bytes: how many tokens
        buf     x10, A0                         // there are, a u64, which becomes the answer; the last three
        str     x10, [x9, #CTX_TOK_EMB]         // tokens; two more, which become the guesses; four bytes
        str     xzr, [x9, #CTX_VOCAB]           // (no embedding before the table)
        buf     x22, OUT_OFF
        ldr     x23, [x19, #A1]
1:      cbz     x23, after
        add     x0, x22, #16
        ldr     x1, [x22]
        call    ngram_guess
        str     x0, [x22], #32
        sub     x23, x23, #1
        b       1b
        .endif
        .ifndef CPM5                            // (MiniCPM5's is 6-bit rows as a layer's)
h_out:                                          // a0 rows, a1 x, a2 K, a3 N; out [N], then g_x8
        adrl    x9, g_ctx
        ldr     x10, [x19, #A2]
        str     x10, [x9, #CTX_DIM]
        buf     x0, A1
        ldr     x1, [x19, #A2]
        call    out_quant
        buf     x0, A0                          // in two shares
        buf     x1, OUT_OFF
        mov     x2, #0
        ldr     x3, [x19, #A3]
        lsr     x3, x3, #1
        call    out_range
        buf     x0, A0
        buf     x1, OUT_OFF
        ldr     x3, [x19, #A3]
        lsr     x2, x3, #1
        call    out_range
        buf     x0, OUT_OFF
        ldr     x9, [x19, #A3]
        add     x0, x0, x9, lsl #2
        adrl    x1, g_x8
        ldr     x2, [x19, #A2]
        add     x2, x2, x2, lsr #6
        bl      copy
        b       after
        .endif
h_attn:                                         // a0 keys, a1 values (one kv head's cells), a2 q [n][4 heads],
        adrl    x9, g_ctx                       // a3 pos, a4 n, a5 window, a6 and a7 the turn, a8 cells
        buf     x10, A0
        buf     x11, A1
        stp     x10, x11, [x9, #CTX_K_CACHE]
        buf     x10, A2
        str     x10, [x9, #CTX_Q]
        buf     x10, OUT_OFF
        str     x10, [x9, #CTX_ATT_OUT]
        mov     x10, #2048                      // four heads of 128 floats a token
        .ifdef  CPM5
        ldr     x11, [x19, #A8 + 8]             // (MiniCPM5: a9 fours of heads)
        mul     x10, x10, x11
        .endif
        .ifdef  Q35                             // (Qwen3.5: a9 kv heads, each four heads of 256)
        str     x11, [x9, #CTX_N_KV_HEADS]
        lsl     x10, x10, #1
        .endif
        str     x10, [x9, #CTX_ROW]
        ldr     x10, [x19, #A5]
        str     x10, [x9, #CTX_WIN]
        ldp     x10, x11, [x19, #A6]
        stp     x10, x11, [x9, #CTX_TURN_I]
        ldr     x10, [x19, #A8]
        str     x10, [x9, #CTX_MAX_SEQ]
        mov     x0, #0
        ldr     x1, [x19, #A3]
        mov     x2, #0
        .ifdef  CPM5
        ldr     x3, [x19, #A8 + 8]
        .else
        mov     x3, #1
        .endif
        ldr     x4, [x19, #A4]
        .ifdef  Q35                             // (every token's kv heads)
        mul     x3, x3, x4
        .endif
        call    attn_range
        b       after
        .ifndef CPM5                            // (MiniCPM5's output layer is one pass)
h_out2:                                         // a0 rows, a1 gain, a2 x, a3 N, a4 K, a5 shares;
        adrl    x9, g_ctx                       // out [N], lower limit, rows redone
        ldr     x10, [x19, #A4]
        str     x10, [x9, #CTX_DIM]
        adrl    x0, spare                       // the gains in the rows' order
        buf     x1, A1
        ldr     x2, [x19, #A4]
        call    out_gain
        buf     x0, A0
        adrl    x1, spare
        ldr     x2, [x19, #A3]
        ldr     x3, [x19, #A4]
        adrl    x4, h2mem
        call    head2_init
        mov     x0, #0                          // the coarse copy in two shares
        ldr     x1, [x19, #A3]
        lsr     x1, x1, #3
        mov     x2, #0
        mov     x3, #0
        call    head2_rows
        ldr     x0, [x19, #A3]
        lsr     x1, x0, #2
        lsr     x0, x0, #3
        mov     x2, #1
        mov     x3, #0
        call    head2_rows
        .ifdef  OUT_ROWS                        // a6: which row of a pass the vector is, a7:
        ldr     x23, [x19, #A4]                 // the pass's rows; the other rows are the
        adrl    x9, h2x                         // vector's negative
        buf     x10, A2
        mov     x11, #0
10:     ldr     s0, [x10, x11, lsl #2]
        fneg    s0, s0
        str     s0, [x9, x11, lsl #2]
        add     x11, x11, #1
        cmp     x11, x23
        b.lo    10b
        mov     x22, #0
11:     adrl    x0, h2x
        buf     x1, A2
        ldr     x9, [x19, #A6]
        cmp     x22, x9
        csel    x0, x1, x0, eq
        ldr     x1, [x19, #A4]
        call    out_quant
        mov     x0, x22
        call    head2_prep
        add     x22, x22, #1
        ldr     x9, [x19, #A6 + 8]
        cmp     x22, x9
        b.lo    11b
        buf     x0, A2                          // (what the listed rows are read with)
        ldr     x1, [x19, #A4]
        call    out_quant
        mov     x22, #0
1:      adrl    x0, h2o
        .else
        buf     x0, A2
        ldr     x1, [x19, #A4]
        call    out_quant
        call    head2_prep
        mov     x22, #0
1:      buf     x0, OUT_OFF
        .endif
        ldr     x9, [x19, #A3]
        lsr     x9, x9, #2                      // fours of rows, in a5 shares
        ldr     x10, [x19, #A5]
        mul     x1, x22, x9
        udiv    x1, x1, x10
        add     x2, x22, #1
        mul     x2, x2, x9
        udiv    x2, x2, x10
        mov     x3, x22
        mov     x4, #0
        call    head2_range
        add     x22, x22, #1
        ldr     x9, [x19, #A5]
        cmp     x22, x9
        b.lo    1b
        .ifdef  OUT_ROWS                        // the row's own out, where the record's is
        adrl    x9, h2o
        ldr     x10, [x19, #A3]
        ldr     x11, [x19, #A6]
        mul     x11, x11, x10
        add     x9, x9, x11, lsl #2
        buf     x12, OUT_OFF
        mov     x11, #0
12:     ldr     w13, [x9, x11, lsl #2]
        str     w13, [x12, x11, lsl #2]
        add     x11, x11, #1
        cmp     x11, x10
        b.lo    12b
        ldr     x1, [x19, #A6]
        .endif
        buf     x0, OUT_OFF
        call    head2_scan
        mov     x22, x0
        buf     x0, A0                          // the listed rows, in two shares
        buf     x1, OUT_OFF
        adrl    x9, g_h2
        ldr     x2, [x9, #24]
        mov     x3, #0
        lsr     x4, x22, #1
        call    out_list
        buf     x0, A0
        buf     x1, OUT_OFF
        adrl    x9, g_h2
        ldr     x2, [x9, #24]
        lsr     x3, x22, #1
        mov     x4, x22
        call    out_list
        buf     x9, OUT_OFF
        ldr     x10, [x19, #A3]
        add     x9, x9, x10, lsl #2
        str     w22, [x9, #4]
        adrl    x10, g_h2l
        .ifdef  OUT_ROWS
        ldr     x11, [x19, #A6]
        add     x10, x10, x11, lsl #9
        .endif
        ldr     s0, [x10]
        mov     x11, #1
3:      ldr     s1, [x10, #64]!
        fmaxnm  s0, s0, s1
        add     x11, x11, #1
        cmp     x11, #8
        b.lo    3b
        str     s0, [x9]
        b       after
        .endif
        .else
h_dequant:                                      // a0: scale format, fp16 only
        buf     x0, A1
        buf     x1, OUT_OFF
        ldr     x2, [x19, #A2]
        call    dequant_row
        b       after
h_matmul:                                       // a0: scale format, fp16 only
        buf     x0, A2
        mov     x1, #0
        mov     x2, #0
        ldr     x4, [x19, #A3]
        lsr     x3, x4, #5
        call    quant_x
        buf     x0, A1
        buf     x1, OUT_OFF
        ldr     x2, [x19, #A3]
        ldr     x3, [x19, #A4]
        ldr     x4, [x19, #A5]
        mov     x5, #1
        mov     x6, #0
        call    matmul_range
        b       after
h_dot:                                          // both heads the same q
        buf     x0, A0
        mov     x1, x0
        buf     x2, A1
        buf     x3, OUT_OFF
        mov     x4, x3
        mov     x5, #1
        ldr     x6, [x19, #A2]
        fmov    s0, #1.0
        call    dot2_f32
        b       after
h_saxpy:                                        // the second output is not looked at
        buf     x0, OUT_OFF
        adrl    x1, spare
        buf     x2, A0
        add     x3, x19, #A2
        mov     x4, x3
        mov     x5, #1
        ldr     x6, [x19, #A1]
        call    saxpy2_f32
        b       after

h_head2:                                        // a0 E, a1 gain, a2 x, a3 N, a4 K, a5 shares; out [N], lower limit, rows redone
        buf     x0, A0
        buf     x1, A1
        ldr     x2, [x19, #A3]
        ldr     x3, [x19, #A4]
        adrl    x4, h2mem
        call    head2_init
        mov     x0, #0                          // the coarse copy in two shares
        ldr     x1, [x19, #A3]
        lsr     x1, x1, #3
        mov     x2, #0
        mov     x3, #0
        call    head2_rows
        ldr     x0, [x19, #A3]
        lsr     x1, x0, #2
        lsr     x0, x0, #3
        mov     x2, #1
        mov     x3, #0
        call    head2_rows
        buf     x0, A2                          // quantised as for the kernel,
        mov     x1, #0
        mov     x2, #0
        ldr     x4, [x19, #A4]
        lsr     x3, x4, #5
        call    quant_x
        call    head2_prep                      // and from that to 15 bits
        mov     x22, #0
1:      buf     x0, OUT_OFF
        ldr     x9, [x19, #A3]
        lsr     x9, x9, #2                      // fours of rows, in a5 shares
        ldr     x10, [x19, #A5]
        mul     x1, x22, x9
        udiv    x1, x1, x10
        add     x2, x22, #1
        mul     x2, x2, x9
        udiv    x2, x2, x10
        mov     x3, x22
        mov     x4, #0
        call    head2_range
        add     x22, x22, #1
        ldr     x9, [x19, #A5]
        cmp     x22, x9
        b.lo    1b
        buf     x0, OUT_OFF
        call    head2_scan
        mov     x22, x0
        buf     x0, A0                          // the listed rows, in two shares
        buf     x1, OUT_OFF
        ldr     x2, [x19, #A4]
        adrl    x9, g_h2
        ldr     x3, [x9, #24]
        mov     x4, #0
        lsr     x5, x22, #1
        call    matmul_list
        buf     x0, A0
        buf     x1, OUT_OFF
        ldr     x2, [x19, #A4]
        adrl    x9, g_h2
        ldr     x3, [x9, #24]
        lsr     x4, x22, #1
        mov     x5, x22
        call    matmul_list
        buf     x9, OUT_OFF
        ldr     x10, [x19, #A3]
        add     x9, x9, x10, lsl #2
        str     w22, [x9, #4]
        adrl    x10, g_h2l
        ldr     s0, [x10]
        mov     x11, #1
3:      ldr     s1, [x10, #64]!
        fmaxnm  s0, s0, s1
        add     x11, x11, #1
        cmp     x11, #8
        b.lo    3b
        str     s0, [x9]
        b       after
        .endif

        .ifdef  Q35
// ------------------------------------------------- Qwen3.5's own routines ----
h_sigm:                                         // a0 floats, a1 how many: sigm of each
        buf     x22, A0
        buf     x23, OUT_OFF
        ldr     x24, [x19, #A1]
1:      ldr     s0, [x22], #4
        call    sigm
        str     s0, [x23], #4
        subs    x24, x24, #1
        b.ne    1b
        b       after
h_soft:                                         // a0 floats, a1 how many, a2 as many a: soft_eg of each
        buf     x22, A0
        buf     x23, OUT_OFF
        ldr     x24, [x19, #A1]
        buf     x25, A2
1:      ldr     s0, [x22], #4
        ldr     s1, [x25], #4
        call    soft_eg
        str     s0, [x23], #4
        subs    x24, x24, #1
        b.ne    1b
        b       after
h_gdn:                                          // a0 a head's state, a1 q, a2 k, a3 v, a4 beta, a5 eg,
        buf     x0, OUT_OFF                     // a6 0: the state in place; out [128], then the state
        add     x0, x0, #512
        buf     x1, A0
        ldr     x9, [x19, #A6]
        cbnz    x9, 1f
        mov     x2, #65536
        bl      copy
        buf     x0, OUT_OFF
        add     x0, x0, #512
        mov     x1, x0
        b       2f
1:      mov     x9, x0
        mov     x0, x1
        mov     x1, x9
2:      buf     x2, A1
        buf     x3, A2
        buf     x4, A3
        buf     x5, OUT_OFF
        ldr     s0, [x19, #A4]
        ldr     s1, [x19, #A5]
        call    gdn
        b       after
h_conv4:                                        // a0 the taps [4][n], a1 to a4 four positions' n, a5 n
        buf     x0, OUT_OFF
        buf     x1, A0
        buf     x2, A1
        buf     x3, A2
        buf     x4, A3
        buf     x5, A4
        ldr     x6, [x19, #A5]
        call    conv4
        b       after
h_silu_n:                                       // a0 floats, a1 how many
        buf     x0, OUT_OFF
        buf     x1, A0
        ldr     x2, [x19, #A1]
        lsl     x2, x2, #2
        bl      copy
        buf     x0, OUT_OFF
        ldr     x1, [x19, #A1]
        call    silu_n
        b       after
h_l2n:                                          // a0 128 floats, a1 eps
        buf     x0, OUT_OFF
        buf     x1, A0
        mov     x2, #512
        bl      copy
        buf     x0, OUT_OFF
        ldr     s0, [x19, #A1]
        call    l2n
        b       after
        .ifndef Q35_MTP
        .ifndef Q35_Q8                          // (its 8-bit rows are h_matmul4's)
h_q8:                                           // a0 rows, a1 x, a2 how many rows, a3 K, a4 fused
        buf     x0, A0
        buf     x1, A1
        buf     x2, OUT_OFF
        ldr     x3, [x19, #A2]
        ldr     x4, [x19, #A3]
        ldr     x5, [x19, #A4]
        call    q8_rows
        b       after
        .endif
        .else
        .ifndef Q35_Q8                          // (8-bit rows with the head: h_matmul4's too)
h_q8v:                                          // a0 x, a1 K
        buf     x0, A0
        buf     x1, OUT_OFF
        ldr     x2, [x19, #A1]
        call    q8v
        b       after
h_q8d:                                          // a0 rows, a1 vectors as q8v leaves them, a2 how many rows,
        buf     x0, A0                          // a3 K, a4 vectors, a5 bytes from one to the next
        buf     x1, A1
        buf     x2, OUT_OFF
        ldr     x3, [x19, #A2]
        ldr     x4, [x19, #A3]
        ldr     x5, [x19, #A4]
        ldr     x6, [x19, #A5]
        call    q8_dots
        b       after
h_f32:                                          // a0 rows, a1 x, a2 how many rows, a3 K, a4 alone
        buf     x0, A0
        buf     x1, A1
        buf     x2, OUT_OFF
        ldr     x3, [x19, #A2]
        ldr     x4, [x19, #A3]
        ldr     x5, [x19, #A4]
        call    f32_rows
        b       after
        .endif
        .endif
h_gate_mul:                                     // a0 floats, a1 as many gates, a2 how many
        buf     x0, OUT_OFF
        buf     x1, A0
        ldr     x2, [x19, #A2]
        lsl     x2, x2, #2
        bl      copy
        buf     x0, OUT_OFF
        buf     x1, A1
        ldr     x2, [x19, #A2]
        call    gate_mul
        b       after
        .endif

copy:   cbz     x2, 2f                          // x0 = dst (advanced), x1 = src, x2 = bytes
1:      ldrb    w9, [x1], #1
        strb    w9, [x0], #1
        subs    x2, x2, #1
        b.ne    1b
2:      ret

        .balign 8
ops:
        op      1, h_expf8
        op      2, h_expf1
        .ifndef LFM3
        op      3, h_sincos64
        op      5, h_log64
        op      6, h_exp64
        op      7, h_rope_init
        op      8, h_rope_cs
        .endif
        op      9, h_rope_apply
        op      10, h_rmsnorm
        op      11, h_softmax
        op      12, h_silu_mul
        op      13, h_vec_add
        op      14, h_argmax
        op      15, h_sample
        .ifndef LFM3
        op      17, h_quant
        op      18, h_dequant
        op      19, h_matmul
        op      20, h_dot
        op      21, h_saxpy
        op      40, h_head2
        .endif
        .ifdef  Q4K
        op      26, h_quant4
        op      28, h_matmul4
        .ifdef  LFM3
        op      30, h_matmul4n
        op      41, h_expf
        .ifndef CPM5
        op      42, h_sigm
        .endif
        op      43, h_emb
        op      45, h_attn
        .ifdef  NGRAM
        op      57, h_ngram
        .endif
        .ifdef  Q35
        op      42, h_sigm
        op      47, h_gdn
        op      48, h_conv4
        op      49, h_silu_n
        op      50, h_l2n
        op      52, h_soft
        op      53, h_gate_mul
        .ifdef  Q35_MTP
        .ifndef Q35_Q8
        op      54, h_f32
        op      55, h_q8v
        op      56, h_q8d
        .endif
        .else
        .ifndef Q35_Q8
        op      51, h_q8
        .endif
        .endif
        .endif
        .ifndef CPM5
        op      44, h_out
        op      46, h_out2
        .endif
        .endif
        .endif
        .word   0, 0

        .bss
        .balign 64
inbuf:  .space  IN_MAX
spare:  .space  16384
h2mem:  .space  32 << 20                        // head2_init's memory
        .ifdef  OUT_ROWS
h2x:    .space  4 * 4096                        // a vector's negative
h2o:    .space  OUT_ROWS * 4 * 4096             // a pass's rows' out
        .endif
        .ifdef  LFM3
        .global g_ctx
g_ctx:  .space  CTX_SIZE                        // what out_range and attn_range read of it
        .endif
