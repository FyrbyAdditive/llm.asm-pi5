// ============================================================================
// engine/lfm3.s -- LFM3 forward pass on an .asmbin v6 model. Only in the
// image for LFM3-1.7B (MODEL=lfm3; docs/DESIGN.md, D22), in the place of
// engine/transformer.s, with the same exports.
//
// Exported (AAPCS64):
//   u64  model_init(const void *model, u64 bytes, u64 max_seq)
//                  bind the model where it lies and allocate every buffer.
//                  max_seq 0 takes the model's own limit. Returns 0, or 1 if
//                  this is not a complete .asmbin v6 model.
//   void forward(u64 token, u64 pos, u64 want_logits)
//   u64  forward_n(const u32 *tokens, u64 n, u64 pos, u64 want_logits)
//   void row_logits(u64 row, u64 want_logits)
//                  as engine/transformer.s's, argument for argument
//   void attn_range(u64 kv_base, u64 pos, u64 g0, u64 g1, u64 n)
//                  attention for kv heads g0 <= g < g1 of the layer in hand.
//                  Called through par_attn, on any core.
//   void each_range(const u64 *regs, void (*routine)(void), u64, u64 r0, u64 r1)
//                  a batch's rows r0 <= r < r1 through one of forward_n's
//                  steps. Called through par_rows, on any core.
//   g_ctx          the context struct (engine/constants.inc)
//
// Imports: arena_alloc, par_matmul, par_matmul4, par_gu, par_attn, par_rows, par_silu,
// par_head2, par_head2_rows; from the engine rmsnorm, rope_init, rope_cs,
// rope_apply, softmax, vec_add, dequant_row, dot2_f32, saxpy2_f32,
// head2_size, head2_init.
//
// A layer is one of two operators and then a feed-forward block, each added
// to the stream through a norm of its own:
//   xb = rmsnorm(x, norm 0)
//   convolution (KIND_CONV):
//     b|c|u = W_in xb                 (one matmul, 3 dim rows)
//     u = b * u, kept for this position
//     z = the sum over the TAPS newest positions of tap * u, the newest
//         last; a position before the conversation's first counts nothing
//     y = W_out (c * z)
//   attention (KIND_FULL, KIND_NEAR):
//     q|k|v|g = W xb                  (one matmul: g is a row per head)
//     rmsnorm each head of q and k    rotate q and k by position
//     append k, v to the cache        att = attention over the cache,
//                                       KIND_NEAR over the last WINDOW of it
//     each head of att times the first of softmax(its g, 0), which is
//       1 / (1 + exp(-g))
//     y = W_o att
//   x += rmsnorm(y, norm 1)           xb = rmsnorm(x, norm 2)
//   gate|up = W_gu xb                 y = W_down (silu(gate) * up)
//   x += rmsnorm(y, norm 3)
// KIND_FULL rotates the first ROTATED pairs of a head by the file's base and
// leaves the rest; KIND_NEAR rotates all of them by NEAR_THETA.
//
// A layer in the file starts on a 64-byte boundary with its kind, a u32,
// and 60 bytes of zeros; then four norm vectors [dim] and, with attention,
// q's and k's [head_dim]; then, each on a 64-byte boundary, its matrices in
// the order they are used, 4-bit rows (engine/lfm3mm.s) but for the taps,
// which are [TAPS][dim] floats. The layers are not of one size: the cursor
// that walks a layer's matrices ends at the next layer.
//
// The cache is [layer][kv head][position][head_dim] floats, K and V apart,
// with room for every layer; a convolution's u is [layer][RING][dim], the
// position's low bits its place, so that a position done again (a guess
// that was wrong) finds what was there before it: RING is no less than
// TAPS - 1 and a decoded token's rows.
//
// Origin: the frame is engine/transformer.s's (model_init's buffers, the
// rows of a batch, attn_range's walk), which see for its own. The model is
// Liquid AI's LFM3-1.7B; its arithmetic was taken from the vendor's
// description of it and checked, token for token, against llama.cpp's
// output on the vendor's file (tests/lfm3_ref.py is that arithmetic in
// NumPy). No code of either is here. See NOTICE.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "engine/constants.inc"

        .equ    RING, 16                        // positions of u a layer keeps
        .equ    RING_SHIFT, 4

        .text

// ----------------------------------------------------------------------------
// u64 model_init(const void *model, u64 bytes, u64 max_seq)
// ----------------------------------------------------------------------------
fn model_init
        push2   x29, x30
        push2   x19, x20
        push2   x21, x22
        push2   x23, x24
        mov     x19, x0
        mov     x21, x2
        mov     x0, #1
        cmp     x1, #ASMBIN_HEADER
        b.lo    9f
        ldp     w9, w10, [x19, #HDR_MAGIC]
        ldr     w11, k_magic
        cmp     w9, w11
        ccmp    w10, #ASMBIN_VERSION, #0, eq
        ldr     w9, [x19, #HDR_FLAGS]
        mov     w10, #ASMBIN_FLAGS
        ccmp    w9, w10, #0, eq
        ldr     x9, [x19, #HDR_FILE_SIZE]
        ccmp    x9, x1, #2, eq                  // all of it must be here
        b.hi    9f
        ldr     w9, [x19, #HDR_HT_MASK]
        mov     w10, #HT_MASK
        ldr     x11, [x19, #HDR_OFF_LM_HEAD]
        cmp     w9, w10
        ccmp    x11, #0, #0, eq
        b.ne    9f

        adrl    x20, g_ctx
        add     x11, x19, #HDR_DIM
        mov     x9, #0
1:      ldr     w10, [x11, x9, lsl #2]          // the eight shape fields
        str     x10, [x20, x9, lsl #3]
        add     x9, x9, #1
        cmp     x9, #8
        b.lo    1b
        cbz     x21, 2f                         // context limit
        cmp     x21, x10
        csel    x10, x21, x10, lo
        str     x10, [x20, #CTX_MAX_SEQ]
2:      ldp     x9, x10, [x20, #CTX_N_HEADS]
        udiv    x11, x9, x10                    // attention takes the query heads
        tbnz    x11, #0, 9f                     // of a kv head two at a time
        ldr     x11, [x20, #CTX_HEAD_DIM]
        mul     x9, x9, x11
        mul     x10, x10, x11
        stp     x9, x10, [x20, #CTX_Q_DIM]
        ldp     w9, w10, [x19, #HDR_EOS_1]
        stp     x9, x10, [x20, #CTX_EOS_1]
        ldr     x9, [x19, #HDR_RMS_EPS]         // eps and theta together
        str     x9, [x20, #CTX_RMS_EPS]

        ldr     x9, [x19, #HDR_OFF_TOKENIZER]
        add     x9, x9, x19
        add     x11, x20, #CTX_B2T
        mov     x12, #0
3:      ldr     x10, [x9, x12, lsl #3]          // the tokenizer's tables: four as
        add     x10, x10, x9                    // Qwen3's, and two more
        str     x10, [x11, x12, lsl #3]
        add     x12, x12, #1
        cmp     x12, #4
        b.lo    3b
        ldp     x10, x11, [x9, #TOKH_CLS]
        add     x10, x10, x9
        add     x11, x11, x9
        stp     x10, x11, [x20, #CTX_CLS]
        ldp     x9, x10, [x19, #HDR_OFF_EMBED]
        add     x9, x9, x19
        add     x10, x10, x19
        stp     x9, x10, [x20, #CTX_EMB]
        ldr     x9, [x19, #HDR_OFF_FINAL_NORM]
        add     x9, x9, x19
        str     x9, [x20, #CTX_FINAL_NORM]

        // Buffers, in the order of the CTX_ slots. x22 walks the slots. First
        // one token's nine, as offsets into its row, x23 the row's size so far.
        add     x22, x20, #CTX_X
        mov     x23, #0
        ldr     x19, [x20, #CTX_DIM]
        lsl     x0, x19, #2
        bl      carve                           // x
        lsl     x0, x19, #2
        bl      carve                           // xb
        add     x0, x19, x19, lsl #1            // b|c|u, or q with k, v and the
        lsl     x0, x0, #2                      // gates behind it
        bl      carve
        ldp     x9, x10, [x20, #CTX_Q_DIM]
        add     x0, x0, x9, lsl #2
        add     x9, x0, x10, lsl #2
        stp     x0, x9, [x22], #16
        ldr     x9, [x20, #CTX_Q_DIM]
        lsl     x0, x9, #2
        bl      carve                           // att_out
        ldr     x9, [x20, #CTX_N_HEADS]
        ldr     x21, [x20, #CTX_MAX_SEQ]
        mul     x0, x9, x21
        lsl     x0, x0, #2
        bl      carve                           // att_scr
        ldr     x19, [x20, #CTX_HIDDEN]
        lsl     x0, x19, #3
        bl      carve                           // gate, with up behind it
        add     x0, x0, x19, lsl #2
        str     x0, [x22], #8
        str     x23, [x20, #CTX_ROW]            // then BATCH rows, and the nine
        mov     x9, #BATCH                      // point into the first
        mul     x0, x23, x9
        bl      arena_alloc
        add     x9, x20, #CTX_X
21:     ldr     x10, [x9]
        add     x10, x10, x0
        str     x10, [x9], #8
        cmp     x9, x22
        b.lo    21b
        ldr     x19, [x20, #CTX_VOCAB]
        lsl     x0, x19, #2
        bl      alloc                           // logits
        lsl     x0, x19, #2
        bl      alloc                           // probs
        ldr     x19, [x20, #CTX_HEAD_DIM]
        lsl     x0, x19, #2
        bl      alloc                           // inv_freq
        mul     x23, x19, x21
        lsl     x0, x23, #1
        bl      alloc                           // cos, for every position
        lsl     x0, x23, #1
        bl      alloc                           // sin
        mov     x0, #MAX_TOKENS * 4
        bl      alloc                           // prompt
        mov     x0, #MAX_TOKENS * 4
        bl      alloc                           // gen
        lsl     x0, x21, #2
        add     x0, x0, #8
        bl      alloc                           // history
        ldr     x9, [x20, #CTX_N_LAYERS]
        ldr     x10, [x20, #CTX_KV_DIM]
        mul     x19, x9, x21
        mul     x19, x19, x10
        lsl     x19, x19, #2
        mov     x0, x19
        bl      alloc                           // k cache
        mov     x0, x19
        bl      alloc                           // v cache
        add     x22, x20, #CTX_COS2
        lsl     x0, x23, #1
        bl      alloc                           // KIND_NEAR's cos
        lsl     x0, x23, #1
        bl      alloc                           // and sin
        add     x22, x20, #CTX_RING
        ldr     x9, [x20, #CTX_N_LAYERS]
        ldr     x10, [x20, #CTX_DIM]
        mul     x0, x9, x10
        lsl     x0, x0, #RING_SHIFT + 2
        bl      alloc                           // the convolutions' u

        ldr     x0, [x20, #CTX_INV_FREQ]        // each position's rotation, once:
        ldr     x1, [x20, #CTX_HEAD_DIM]        // KIND_FULL's, of which only the
        ldr     s0, [x20, #CTX_ROPE_THETA]      // first ROTATED pairs turn,
        bl      rope_init
        ldr     x9, [x20, #CTX_INV_FREQ]
        ldr     x10, [x20, #CTX_HEAD_DIM]
        lsr     x10, x10, #1
        mov     x11, #ROTATED
6:      cmp     x11, x10
        b.hs    61f
        str     xzr, [x9, x11, lsl #3]
        add     x11, x11, #1
        b       6b
61:     add     x24, x20, #CTX_COS
        bl      tables
        ldr     x0, [x20, #CTX_INV_FREQ]        // and KIND_NEAR's
        ldr     x1, [x20, #CTX_HEAD_DIM]
        ldr     s0, k_near
        bl      rope_init
        add     x24, x20, #CTX_COS2
        bl      tables

        ldr     x0, [x20, #CTX_VOCAB]           // the output layer's coarse copy
        ldr     x1, [x20, #CTX_DIM]
        bl      head2_size
        adrl    x9, g_room                      // the caller's room for it, or ours
        ldr     x4, [x9]
        cbnz    x4, 8f
        bl      arena_alloc
        mov     x4, x0
8:
        ldr     x0, [x20, #CTX_EMB]
        ldr     x1, [x20, #CTX_FINAL_NORM]
        ldr     x2, [x20, #CTX_VOCAB]
        ldr     x3, [x20, #CTX_DIM]
        bl      head2_init
        bl      par_head2_rows
        mov     x0, #0
9:      pop2    x23, x24
        pop2    x21, x22
        pop2    x19, x20
        pop2    x29, x30
        ret

// carve: x0 = bytes, next in the row. Stores its offset in the slot at x22
// and steps x22 on; returns the offset in x0.
carve:  str     x23, [x22], #8
        mov     x9, x23
        add     x23, x23, x0
        add     x23, x23, #63
        and     x23, x23, #~63
        mov     x0, x9
        ret

// alloc: x0 = bytes. Stores the buffer in the slot at x22 and steps x22 on;
// returns the buffer in x0.
alloc:  push2   x29, x30
        bl      arena_alloc
        str     x0, [x22], #8
        pop2    x29, x30
        ret

// tables: the cos and sin at x24's two slots for positions 0 to x21 - 1, by
// CTX_INV_FREQ. Uses x23.
tables: push2   x29, x30
        mov     x23, #0
1:      ldp     x0, x1, [x24]
        ldr     x3, [x20, #CTX_HEAD_DIM]
        mul     x9, x23, x3
        add     x0, x0, x9, lsl #1
        add     x1, x1, x9, lsl #1
        ldr     x2, [x20, #CTX_INV_FREQ]
        lsr     x3, x3, #1
        mov     x4, x23
        bl      rope_cs
        add     x23, x23, #1
        cmp     x23, x21
        b.lo    1b
        pop2    x29, x30
        ret

// ----------------------------------------------------------------------------
// void forward(u64 token, u64 pos, u64 want_logits)
// ----------------------------------------------------------------------------
fn forward
        stp     x29, x30, [sp, #-32]!
        str     w0, [sp, #16]
        add     x0, sp, #16
        mov     x3, x2
        mov     x2, x1
        mov     x1, #1
        bl      forward_n
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// u64 forward_n(const u32 *tokens, u64 n, u64 pos, u64 want_logits)
// Each matrix is read once for the whole batch; everything else is done a
// token at a time, in order, on that token's own set of buffers (its row).
// What a layer keeps of a token, its k and v or its u, is kept for every row
// before any row reads it, and a row reads only up to its own position.
// The last layer keeps that for every row; of the rest of it only the logits
// are ever read, so only the row they come from goes on from there, and none
// when no logits are wanted. Unless want_logits is 4: then every row goes
// on, and row_logits does the tail below for one of them at a time
// (want_logits bit 3 here).
// x19 ctx, x20 position of the row in hand, x21 rows, x22 layer, x23 the
// layer's norms, x24 cursor through its matrices, x25 dim, x26 bytes in a
// head, x29 frame: the tokens at F_TOKENS, want_logits at F_WANT, the rows
// taken at F_ROWS, the layer's kind at F_KIND.
// ----------------------------------------------------------------------------
        .equ    F_TOKENS, 96                    // less 4 pos: indexed by position
        .equ    F_WANT, 104
        .equ    F_ROWS, 112
        .equ    F_KIND, 120

fn row_logits
        orr     x3, x1, #8
        add     x1, x0, #1
        // falls through: the pass skipped, the tail on that row
fn forward_n
        stp     x29, x30, [sp, #-128]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        adrl    x19, g_ctx
        mov     x20, x2
        add     x9, x1, #BATCH - 1              // the passes left, and an even
        mov     x10, #BATCH                     // share of the tokens for this one:
        udiv    x9, x9, x10                     // a pass of a few tokens costs a
        add     x21, x1, x9                     // read of all the weights
        sub     x21, x21, #1
        udiv    x21, x21, x9
        cmp     x1, x21
        csel    x3, x3, xzr, ls                 // logits only if this is the last batch
        sub     x0, x0, x20, lsl #2
        stp     x0, x3, [x29, #F_TOKENS]
        str     x21, [x29, #F_ROWS]
        ldr     x25, [x19, #CTX_DIM]
        ldr     x26, [x19, #CTX_HEAD_DIM]
        lsl     x26, x26, #2
        tbnz    x3, #3, 40f                     // row_logits: no pass
        adr     x9, r_embed
        bl      each

        ldr     x24, [x19, #CTX_LAYERS]
        mov     x22, #0
1:      ldr     x9, [x19, #CTX_N_LAYERS]
        cmp     x22, x9
        b.hs    4f
        ldr     w9, [x24]                       // the layer: its kind, its norms,
        str     x9, [x29, #F_KIND]              // its matrices
        add     x23, x24, #64
        add     x24, x23, x25, lsl #4
        cbz     x9, 11f
        add     x24, x24, x26, lsl #1
11:     add     x24, x24, #63
        and     x24, x24, #~63
        adr     x9, r_norm_in
        bl      each
        ldr     x9, [x29, #F_KIND]
        cbnz    x9, 2f

        ldr     x1, [x19, #CTX_XB]              // a convolution: b|c|u = W xb
        ldr     x2, [x19, #CTX_Q]
        add     x3, x25, x25, lsl #1
        mov     x4, x25
        bl      matmul
        adr     x9, r_u                         // row after row: each takes the
        bl      each1                           // u of the rows before it
        bl      kept
        cbz     x0, 5f
        mov     x9, #TAPS * 4                   // past the taps
        madd    x24, x9, x25, x24
        add     x24, x24, #63
        and     x24, x24, #~63
        b       3f

2:      ldr     x1, [x19, #CTX_XB]              // attention: q|k|v|g = W xb
        ldr     x2, [x19, #CTX_Q]
        ldp     x3, x9, [x19, #CTX_Q_DIM]
        add     x3, x3, x9, lsl #1
        ldr     x9, [x19, #CTX_N_HEADS]
        add     x3, x3, x9
        mov     x4, x25
        bl      matmul
        adr     x9, r_qk
        bl      each
        bl      kept
        cbz     x0, 5f
        bl      r_attn
        adr     x9, r_gate
        bl      each

3:      ldr     x1, [x19, #CTX_ATT_OUT]         // xb = W att_out, either's
        ldr     x2, [x19, #CTX_XB]
        mov     x3, x25
        ldr     x4, [x19, #CTX_Q_DIM]
        bl      matmul
        adr     x9, r_mid
        bl      each
        ldr     x1, [x19, #CTX_XB]              // gate|up = W xb
        ldr     x2, [x19, #CTX_GATE]
        ldr     x3, [x19, #CTX_HIDDEN]
        mov     x4, x25
        bl      gu                              // and gate = silu(gate) * up
        ldr     x1, [x19, #CTX_GATE]            // xb = W_down gate
        ldr     x2, [x19, #CTX_XB]
        mov     x3, x25
        ldr     x4, [x19, #CTX_HIDDEN]
        bl      matmul
        adr     x9, r_post2
        bl      each
        add     x22, x22, #1
        b       1b

4:      ldr     x9, [x29, #F_WANT]
        tst     x9, #3
        b.eq    5f
40:     bl      last                            // (there already, given a layer)
        ldr     x0, [x19, #CTX_X]               // logits = E rmsnorm(x, final norm)
        mov     x1, x0
        ldr     x2, [x19, #CTX_FINAL_NORM]
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ldr     x9, [x29, #F_WANT]              // 2: only the largest is wanted
        tbz     x9, #1, 41f
        ldr     x0, [x19, #CTX_X]
        ldr     x1, [x19, #CTX_LOGITS]
        bl      par_head2
        b       42f
41:     ldr     x0, [x19, #CTX_EMB]
        ldr     x1, [x19, #CTX_X]
        ldr     x2, [x19, #CTX_LOGITS]
        ldr     x3, [x19, #CTX_VOCAB]
        mov     x4, x25
        mov     x5, #1
        mov     x6, #0
        bl      par_matmul
42:     ldr     x9, [x29, #F_ROWS]              // back to the first row
        ldr     x0, [x19, #CTX_ROW]
        sub     x9, x9, #1
        mneg    x0, x0, x9
        bl      shift
5:      ldr     x0, [x29, #F_ROWS]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #128
        ret

// The helpers below belong to forward_n and use its registers.

// kept: the layer has kept what it keeps of every row. Unless it is the
// last layer, or want_logits is 4, x0 is 1 and nothing else is done. At the
// last layer: x0 0 if no logits are wanted, and otherwise only the last row
// goes on (last).
kept:   mov     x0, #1
        ldr     x9, [x19, #CTX_N_LAYERS]
        sub     x9, x9, #1
        cmp     x22, x9
        b.ne    1f
        ldr     x9, [x29, #F_WANT]
        tbnz    x9, #2, 1f
        mov     x0, #0
        cbz     x9, 1f
        mov     x28, x30
        bl      last
        mov     x30, x28
        mov     x0, #1
1:      ret

// last: only the last of the rows from here on: the context's buffers and
// x20 at it, x21 1.
last:   ldr     x0, [x19, #CTX_ROW]
        sub     x9, x21, #1
        add     x20, x20, x9
        mov     x21, #1
        mul     x0, x0, x9
        b       shift

// each: call x9 once for every row, with the context's buffers and x20 set
// for that row; then both are back at the first row. A batch's rows are the
// pool's (each_range), which has what a routine reads of this frame's
// registers from the stack; each1 is the calling core alone, row after row.
each:   cmp     x21, #1
        b.eq    each1
        stp     x29, x30, [sp, #-80]!
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        str     x26, [sp, #64]
        mov     x0, sp
        mov     x1, x9
        mov     x2, x21
        bl      par_rows
        ldp     x29, x30, [sp], #80
        ret
each1:  stp     x29, x30, [sp, #-32]!
        stp     x9, x21, [sp, #16]              // the routine, rows to go
1:      ldr     x9, [sp, #16]
        blr     x9
        ldr     x0, [x19, #CTX_ROW]
        bl      shift
        add     x20, x20, #1
        ldr     x9, [sp, #24]
        subs    x9, x9, #1
        str     x9, [sp, #24]
        b.ne    1b
        ldr     x0, [x19, #CTX_ROW]
        mneg    x0, x0, x21
        sub     x20, x20, x21
        ldp     x29, x30, [sp], #32
        // falls through
// shift: move the context's nine row buffers on by x0 bytes.
shift:  add     x9, x19, #CTX_X
        mov     x10, #9
1:      ldr     x11, [x9]
        add     x11, x11, x0
        str     x11, [x9], #8
        subs    x10, x10, #1
        b.ne    1b
        ret

// r_embed: x = the embedding row of the token at this position.
r_embed:
        ldr     x9, [x29, #F_TOKENS]
        ldr     w0, [x9, x20, lsl #2]
        ldr     x9, [x19, #CTX_HIST]
        str     w0, [x9, x20, lsl #2]
        add     x9, x25, x25, lsr #4
        ldr     x10, [x19, #CTX_EMB]
        madd    x0, x0, x9, x10
        ldr     x1, [x19, #CTX_X]
        mov     x2, x25
        b       dequant_row

// r_norm_in, r_norm_ffn: xb = rmsnorm(x) with the layer's first norm, and
// with its third.
r_norm_ffn:
        add     x2, x23, x25, lsl #3
        b       norm_x
r_norm_in:
        mov     x2, x23
        // falls through
// norm_x: xb = rmsnorm(x, weights x2).
norm_x: ldp     x1, x0, [x19, #CTX_X]
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        b       rmsnorm

// r_mid: r_post and then r_norm_ffn.
r_mid:  mov     x28, x30
        bl      r_post
        mov     x30, x28
        b       r_norm_ffn

// r_post, r_post2: x += rmsnorm(xb) with the layer's second norm, and with
// its fourth.
r_post2:
        add     x2, x23, x25, lsl #3
        add     x2, x2, x25, lsl #2
        b       post
r_post: add     x2, x23, x25, lsl #2
post:   push2   x29, x30
        ldr     x0, [x19, #CTX_XB]
        mov     x1, x0
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ldp     x0, x1, [x19, #CTX_X]
        mov     x2, x25
        bl      vec_add
        pop2    x29, x30
        ret

// ring: x11 = the layer's u for the position in x12. Uses x12.
ring:   and     x12, x12, #RING - 1
        add     x12, x12, x22, lsl #RING_SHIFT
        mul     x12, x12, x25
        ldr     x11, [x19, #CTX_RING]
        add     x11, x11, x12, lsl #2
        ret

// r_u: the convolution's u = b * u, kept for this position, and then
// att_out = c * the taps' sum over the u of this position and the TAPS - 1
// before it. The taps are at the cursor. A row's sum is taken before the
// next row's u is kept: a pass has more rows than a layer keeps positions.
r_u:    mov     x17, x30
        mov     x12, x20
        bl      ring
        ldr     x9, [x19, #CTX_Q]
        add     x10, x9, x25, lsl #3
        lsl     x13, x25, #2
        mov     x12, #0
1:      ldr     q0, [x9, x12]
        ldr     q1, [x10, x12]
        fmul    v0.4s, v0.4s, v1.4s
        str     q0, [x11, x12]
        add     x12, x12, #16
        cmp     x12, x13
        b.lo    1b
        ldr     x10, [x19, #CTX_ATT_OUT]
        lsl     x13, x25, #2
        movi    v0.2d, #0
        mov     x12, #0
1:      str     q0, [x10, x12]
        add     x12, x12, #16
        cmp     x12, x13
        b.lo    1b
        mov     x15, #0                         // tap
2:      add     x12, x20, x15
        subs    x12, x12, #TAPS - 1
        b.lo    4f                              // before the first position
        bl      ring
        madd    x16, x15, x13, x24
        mov     x12, #0
3:      ldr     q0, [x10, x12]
        ldr     q1, [x11, x12]
        ldr     q2, [x16, x12]
        fmla    v0.4s, v1.4s, v2.4s
        str     q0, [x10, x12]
        add     x12, x12, #16
        cmp     x12, x13
        b.lo    3b
4:      add     x15, x15, #1
        cmp     x15, #TAPS
        b.lo    2b
        ldr     x9, [x19, #CTX_Q]
        add     x9, x9, x13
        mov     x12, #0
5:      ldr     q0, [x10, x12]
        ldr     q1, [x9, x12]
        fmul    v0.4s, v0.4s, v1.4s
        str     q0, [x10, x12]
        add     x12, x12, #16
        cmp     x12, x13
        b.lo    5b
        ret     x17

// r_qk: norm each head of q and of k, rotate both by the position, and
// append k and v to the cache.
r_qk:   push2   x29, x30
        add     x0, x23, x25, lsl #4
        ldr     x27, [x19, #CTX_Q]
        ldr     x28, [x19, #CTX_N_HEADS]
        bl      norm_heads
        add     x0, x23, x25, lsl #4
        add     x0, x0, x26
        ldr     x28, [x19, #CTX_N_KV_HEADS]
        bl      norm_heads
        ldr     x0, [x19, #CTX_Q]               // q and k are adjacent
        ldr     x9, [x29, #F_KIND]              // the rotation for this kind and
        add     x10, x19, #CTX_COS              // position
        add     x11, x19, #CTX_COS2
        cmp     x9, #KIND_NEAR
        csel    x10, x11, x10, eq
        ldp     x1, x2, [x10]
        mul     x10, x20, x26
        add     x1, x1, x10, lsr #1
        add     x2, x2, x10, lsr #1
        ldp     x3, x9, [x19, #CTX_N_HEADS]
        add     x3, x3, x9
        lsr     x4, x26, #2
        bl      rope_apply
        bl      kv_layer
        mul     x11, x9, x26                    // bytes between kv heads
        madd    x12, x20, x26, x27
        ldp     x0, x1, [x19, #CTX_K_CACHE]
        add     x0, x0, x12
        add     x1, x1, x12
        ldp     x2, x3, [x19, #CTX_K]
        ldr     x4, [x19, #CTX_N_KV_HEADS]
2:      mov     x5, #0
3:      ldr     q0, [x2, x5]
        ldr     q1, [x3, x5]
        str     q0, [x0, x5]
        str     q1, [x1, x5]
        add     x5, x5, #16
        cmp     x5, x26
        b.lo    3b
        add     x2, x2, x26
        add     x3, x3, x26
        add     x0, x0, x11
        add     x1, x1, x11
        subs    x4, x4, #1
        b.ne    2b
        pop2    x29, x30
        ret

// r_attn: every row's att_out = attention over the cache, up to its
// position and, for KIND_NEAR, from WINDOW - 1 before it.
r_attn: mov     x28, x30
        ldr     x9, [x29, #F_KIND]
        mov     x10, #WINDOW
        mov     x11, #1 << 40                   // KIND_FULL: every position
        cmp     x9, #KIND_NEAR
        csel    x10, x10, x11, eq
        str     x10, [x19, #CTX_WIN]
        bl      kv_layer
        mov     x30, x28
        mov     x0, x27
        mov     x1, x20
        ldr     x2, [x19, #CTX_N_KV_HEADS]
        mov     x3, x21
        b       par_attn

// kv_layer: x27 = this layer's part of the cache, x9 = max_seq.
kv_layer:
        ldr     x9, [x19, #CTX_MAX_SEQ]
        ldr     x10, [x19, #CTX_KV_DIM]
        mul     x27, x22, x9
        mul     x27, x27, x10
        lsl     x27, x27, #2
        ret

// r_gate: each head of att_out times its gate. The gates are behind v, a
// float a head, and softmax(g, 0)'s first is 1 / (1 + exp(-g)).
r_gate: stp     x29, x30, [sp, #-32]!
        ldr     x27, [x19, #CTX_V]
        ldr     x9, [x19, #CTX_KV_DIM]
        add     x27, x27, x9, lsl #2
        mov     x28, #0
1:      ldr     w9, [x27, x28, lsl #2]
        stp     w9, wzr, [sp, #16]
        add     x0, sp, #16
        mov     x1, #2
        bl      softmax
        ldr     s0, [sp, #16]
        ldr     x9, [x19, #CTX_ATT_OUT]
        madd    x9, x28, x26, x9
        mov     x10, #0
2:      ldr     q1, [x9, x10]
        fmul    v1.4s, v1.4s, v0.s[0]
        str     q1, [x9, x10]
        add     x10, x10, #16
        cmp     x10, x26
        b.lo    2b
        add     x28, x28, #1
        ldr     x9, [x19, #CTX_N_HEADS]
        cmp     x28, x9
        b.lo    1b
        ldp     x29, x30, [sp], #32
        ret

// gu: matmul for the feed-forward's first matrix, 2 x3 rows, and then
// gate = silu(gate) * up. A batch's is one job, in which a core does both to
// its own rows (smp.s, par_gu). A decoded token alone waits for memory: its
// matmul is as any other and its activation is shared out after.
gu:     push2   x29, x30
        cmp     x21, #1
        b.ne    1f
        lsl     x3, x3, #1
        bl      matmul
        ldp     x0, x1, [x19, #CTX_GATE]
        ldr     x2, [x19, #CTX_HIDDEN]
        pop2    x29, x30
        b       par_silu
1:      mov     x0, x24
        lsl     x27, x3, #1
        mov     x28, x4
        mov     x5, x21
        ldr     x6, [x19, #CTX_ROW]
        bl      par_gu
        b       9f

// matmul: for every row, out x2 = W x1 (both the first row's), W the M x K
// matrix (x3, x4) of 4-bit rows at the cursor x24, which moves on to the
// next matrix. Uses x27, x28.
matmul: push2   x29, x30
        mov     x0, x24
        mov     x27, x3
        mov     x28, x4
        mov     x5, x21
        ldr     x6, [x19, #CTX_ROW]
        bl      par_matmul4
9:      lsr     x9, x28, #1                     // K/2 + K/16 bytes a row
        add     x9, x9, x28, lsr #4
        madd    x24, x27, x9, x24
        add     x24, x24, #63
        and     x24, x24, #~63
        pop2    x29, x30
        ret

// norm_heads: rmsnorm in place, weights x0, each of x28 heads starting at
// x27, which is left after the last one.
norm_heads:
        stp     x29, x30, [sp, #-32]!
        str     x0, [sp, #16]
1:      mov     x0, x27
        mov     x1, x27
        ldr     x2, [sp, #16]
        lsr     x3, x26, #2
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x27, x27, x26
        subs    x28, x28, #1
        b.ne    1b
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// void each_range(const u64 *regs, void (*routine)(void), u64, u64 r0, u64 r1)
// A thread's part of each's job: the routine for rows r0 <= r < r1 of the
// batch, as each1 calls it, with forward_n's x20 to x26 and x29, which each
// left at regs, and a copy of the context on this core's stack, whose row
// buffers are this core's to move.
// ----------------------------------------------------------------------------
fn each_range
        sub     sp, sp, #112 + 384
        stp     x29, x30, [sp]
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        str     x1, [sp, #96]
        add     x19, sp, #112                   // a context of this core's own
        adrl    x9, g_ctx
        mov     x10, #CTX_SIZE - 8
1:      ldr     x11, [x9, x10]
        str     x11, [x19, x10]
        subs    x10, x10, #8
        b.pl    1b
        ldr     x29, [x0]
        ldp     x20, x21, [x0, #16]
        ldp     x22, x23, [x0, #32]
        ldp     x24, x25, [x0, #48]
        ldr     x26, [x0, #64]
        add     x20, x20, x3
        sub     x21, x4, x3
        ldr     x0, [x19, #CTX_ROW]
        mul     x0, x0, x3
        bl      shift
2:      ldr     x9, [sp, #96]
        blr     x9
        ldr     x0, [x19, #CTX_ROW]
        bl      shift
        add     x20, x20, #1
        subs    x21, x21, #1
        b.ne    2b
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp]
        add     sp, sp, #112 + 384
        ret

// ----------------------------------------------------------------------------
// void attn_range(u64 kv_base, u64 pos, u64 g0, u64 g1, u64 n)
// engine/transformer.s's, which see, with a first position: a token attends
// to the CTX_WIN positions that end at its own. The blocks of the walk start
// at the first token's first position, and a token's scores lie at their
// positions' places in its row, so the softmax is over the part of the row
// from its first.
// x19 ctx, x20 kv_base, x21 pos, x22 kv head, x23 g1, x24 bytes in a head,
// x25 n, x26 the head's position 0 in the cache, x27 the block's first
// position, x28 token, x29 0 for the scores or 1 for the outputs, s8 scale;
// across dot2_f32 and saxpy2_f32 x11 and x12 the pair of heads' q or output
// and their scores, x13 max_seq, x14 pairs to go, x15 the cache at the
// block's first position for this token, x16 its positions there. The
// frame's last slots keep walk's return and a token's count of positions.
// ----------------------------------------------------------------------------
        .equ    ATT_BLOCK, 32                   // positions: 16 KiB of a kv head

fn attn_range
        stp     x29, x30, [sp, #-128]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        str     d8, [sp, #96]
        adrl    x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        mov     x23, x3
        mov     x25, x4
        ldr     x24, [x19, #CTX_HEAD_DIM]
        scvtf   s8, x24
        fsqrt   s8, s8
        fmov    s0, #1.0
        fdiv    s8, s0, s8
        lsl     x24, x24, #2
1:      cmp     x22, x23
        b.hs    9f
        mov     x29, #0
        bl      walk
        mov     x28, #0
2:      mov     x29, #1                         // each token: clear its outputs,
        bl      group                           // softmax its heads' scores
        mul     x10, x14, x24
        movi    v0.2d, #0
3:      subs    x10, x10, #16
        str     q0, [x11, x10]
        b.ne    3b
        add     x16, x21, x28
        bl      first
        sub     x9, x16, x17
        add     x9, x9, #1
        str     x9, [sp, #112]
        add     x26, x12, x17, lsl #2
        mov     x27, x14
4:      mov     x0, x26
        ldr     x1, [sp, #112]
        bl      softmax
        ldr     x13, [x19, #CTX_MAX_SEQ]
        add     x26, x26, x13, lsl #2
        subs    x27, x27, #1
        b.ne    4b
        add     x28, x28, #1
        cmp     x28, x25
        b.lo    2b
        bl      walk
        add     x22, x22, #1
        b       1b
9:      ldr     d8, [sp, #96]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #128
        ret

// first: x17 = the first position the token at position x16 attends to.
// Uses x9.
first:  ldr     x9, [x19, #CTX_WIN]
        subs    x17, x16, x9
        add     x17, x17, #1
        csel    x17, x17, xzr, ge
        ret

// walk: kv head x22's k (x29 0: score = q . k * scale) or v (1: output +=
// score * v), for every block of positions, every token that reaches it,
// each pair of query heads, the block's positions from the token's first up
// to its own.
walk:   str     x30, [sp, #104]
        add     x9, x19, x29, lsl #3
        ldr     x9, [x9, #CTX_K_CACHE]
        ldr     x10, [x19, #CTX_MAX_SEQ]
        mul     x10, x10, x24
        madd    x10, x22, x10, x20
        add     x26, x9, x10
        mov     x16, x21
        bl      first
        mov     x27, x17
1:      mov     x28, #0
2:      add     x16, x21, x28                   // the token's own position
        cmp     x16, x27
        b.lo    7f
        bl      first
        add     x9, x27, #ATT_BLOCK - 1
        cmp     x16, x9
        csel    x9, x16, x9, lo                 // the last of the block it reads,
        cmp     x17, x27
        csel    x17, x17, x27, hi               // and the first
        subs    x16, x9, x17
        b.lo    7f
        add     x16, x16, #1
        bl      group
        add     x12, x12, x17, lsl #2
        madd    x15, x17, x24, x26
        lsr     x14, x14, #1
3:      mov     x0, x11                         // two query heads at a time
        add     x1, x11, x24
        mov     x2, x15
        mov     x3, x12
        add     x4, x12, x13, lsl #2
        mov     x5, x16
        lsr     x6, x24, #2
        cbnz    x29, 5f
        fmov    s0, s8
        bl      dot2_f32
        b       6f
5:      bl      saxpy2_f32
6:      add     x11, x11, x24, lsl #1
        add     x12, x12, x13, lsl #3
        subs    x14, x14, #1
        b.ne    3b
7:      add     x28, x28, #1
        cmp     x28, x25
        b.lo    2b
        add     x27, x27, #ATT_BLOCK
        add     x9, x21, x25
        cmp     x27, x9
        b.lo    1b
        ldr     x30, [sp, #104]
        ret

// group: for kv head x22's query heads and token x28: x14 = how many, x11 =
// the first one's q (x29 0) or output (1), x12 = its row of scores; x13 =
// max_seq. Uses x9, x10.
group:  ldp     x9, x10, [x19, #CTX_N_HEADS]
        udiv    x14, x9, x10
        mul     x9, x22, x14
        ldr     x13, [x19, #CTX_MAX_SEQ]
        ldr     x10, [x19, #CTX_ROW]
        mul     x10, x10, x28
        ldr     x11, [x19, #CTX_Q]
        ldr     x12, [x19, #CTX_ATT_OUT]
        cmp     x29, #0
        csel    x11, x11, x12, eq
        madd    x11, x9, x24, x11
        add     x11, x11, x10
        mul     x9, x9, x13
        ldr     x12, [x19, #CTX_ATT_SCR]
        add     x12, x12, x10
        add     x12, x12, x9, lsl #2
        ret

        .section .rodata
        .balign 4
k_magic:        .word   ASMBIN_MAGIC
k_near:         .word   NEAR_THETA

        .bss
        .balign 64
        .global g_ctx
g_ctx:  .space  CTX_SIZE
