// ============================================================================
// engine/lfm3.s -- LFM3 forward pass on an .asmbin v7 model. Only in the
// image for LFM3-1.7B (MODEL=lfm3; docs/DESIGN.md, D22), in the place of
// engine/transformer.s, with the same exports; and, assembled with LFM3_MTP,
// in the image for that model with our head for multi-token prediction
// (MODEL=lfm3-mtp; D31), on an .asmbin v12 model.
//
// Exported (AAPCS64):
//   u64  model_init(const void *model, u64 bytes, u64 max_seq)
//                  bind the model where it lies and allocate every buffer.
//                  max_seq 0 takes the model's own limit. Returns 0, or 1 if
//                  this is not a complete .asmbin v7 model.
//   void forward(u64 token, u64 pos, u64 want_logits)
//   u64  forward_n(const u32 *tokens, u64 n, u64 pos, u64 want_logits, u64 done)
//   void row_logits(u64 row, u64 want_logits)
//                  as engine/transformer.s's, argument for argument, but for
//                  done: how many tokens of this turn's prompt went before
//                  these, which with n is all the rest of it. The oracle
//                  takes a prompt in one call, and how it sums a token's
//                  attention goes by the call's size (engine/lfm3x.s)
//   void each_range(const u64 *regs, void (*routine)(void), u64, u64 r0, u64 r1)
//                  a batch's rows r0 <= r < r1 through one of forward_n's
//                  steps. Called through par_rows, on any core.
//   u64  head_n(u64 pos, u64 n, u64 flags)
//                  with LFM3_MTP: the head's guesses of the tokens after a
//                  decoded one, which generate sends through forward_n with
//                  it (kernel.s)
//   g_ctx          the context struct (engine/constants.inc)
//
// Imports: arena_alloc, par_matmul4, par_gu, par_attn, par_rows, par_silu,
// par_out, par_head2, par_head2_rows; from the engine rmsnorm, rope_apply,
// sigm (lfm3x.s), emb_row, out_quant, out_gain (lfm3out.s), head2_size,
// head2_init, vec_add; with LFM3_MTP par_list, but with GUESS_ALL.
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
//     each head of att times 1 / (1 + exp(-g)), g its own
//     y = W_o att
//   x += rmsnorm(y, norm 1)           xb = rmsnorm(x, norm 2)
//   gate|up = W_gu xb                 y = W_down (silu(gate) * up)
//   x += rmsnorm(y, norm 3)
// The rotations are the file's: for each of the two kinds, a position's
// cosines and sines (tools/lfm3_export.py).
//
// A layer in the file starts on a 64-byte boundary with its kind, a u32,
// and 60 bytes of zeros; then four norm vectors [dim] and, with attention,
// q's and k's [head_dim]; then, each on a 64-byte boundary, its matrices in
// the order they are used, 4-bit rows (engine/lfm3mm.s) but for the taps,
// which are [TAPS][dim] floats. The layers are not of one size: the cursor
// that walks a layer's matrices ends at the next layer.
//
// The cache is [layer][kv head][position][head_dim] half-precision floats,
// K and V apart, with room for every layer; a convolution's u is
// [layer][RING + TAPS - 1][dim] floats. A turn's positions go round RING of
// those places, so that a position done again (a guess that was wrong) finds
// what was there before it: RING is no less than TAPS - 1 and a decoded
// token's rows. A prompt has more positions than that, and one that is
// stopped leaves the turn as if never begun (generate, kernel.s): so the
// TAPS - 1 positions before a turn keep their places while the turn has the
// others. CTX_RMAP is which place is whose, a byte each: the TAPS - 1
// before the turn, then the turn's RING. CTX_TPOS is the turn's first
// position; a turn's first pass brings the places of those before it to the
// table's head, unless it comes at the position the last one came at, which
// is how a turn begins again. Nothing is copied.
//
// The head (LFM3_MTP) is in the file after the rotations: a list of tokens,
// three norms, a matrix eh_proj [dim x 2 dim] of 4-bit rows, and two blocks,
// each laid out as a convolution layer, so that the layers' loop above runs
// them as layers N_LAYERS and N_LAYERS + 1, with places of u for two layers
// more. A row of the head is for a position and its token:
//   x = eh_proj (rmsnorm(the token's embedding, norm 0) |
//                rmsnorm(the stream the token was picked from, norm 1))
//   the two blocks                    out = rmsnorm(x, norm 2)
// and its guess of the next token is the largest of the output layer's
// logits of out. The guess after that is a row for the next position and
// the guess, on out as its stream, GUESSES at most. The first block's
// convolution reads the u of the reply's rows, back to the reply's first
// token and no further (CTX_HFLOOR): so every token of a reply has a row,
// and the ones generate got from a pass with guesses have theirs made before
// the next guesses, as far as u. The second block's reads the u of the rows
// made at this position and no other (F_Q). A guess is sent only where its
// logit leads the second largest by LEAD_FIRST eighths, or LEAD_NEXT for
// those after a pass's first: a guess that is not the token that came costs
// a pass its rows and no token. Its logits are read from GUESS_ROWS rows of
// the output layer, the tokens the file lists first, which are the ones the
// model picked most often in the replies the head was trained on; with
// GUESS_ALL from every row, in two stages (engine/head2.s). No guess changes
// a token: generate keeps one only where the model's own pick is the same.
//
// Origin: the frame is engine/transformer.s's (model_init's buffers, the
// rows of a batch, attn_range's walk), which see for its own. The model is
// Liquid AI's LFM3-1.7B; its arithmetic is llama.cpp's on the vendor's file,
// operation for operation (docs/DESIGN.md, D26): the files named above say
// what was rewritten from where, and here it is a convolution's sum, as GCC
// compiled llama.cpp's loop for the oracle's build (r_u). The head is this
// project's own, trained on LFM3's streams, and so a derivative of that
// model under its licence: what a row computes is written from the head's
// repository's description of it (docs/HEAD.md there), and its 4-bit rows
// are rounded as llama.cpp's quantize_row_q4_0_ref rounds (in
// tools/lfm3_export.py). See NOTICE.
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
        mov     x24, x0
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
        .ifdef  LFM3_MTP
        ldr     w9, [x19, #HDR_OFF_HEAD]        // the head: its list of tokens, and after
        add     x9, x19, x9, lsl #6             // that its norms and matrices
        ldr     w10, [x9]
        mov     x0, #1
        mov     x11, #GUESS_ROWS
        cmp     x10, x11
        b.lo    9f
        lsl     x10, x10, #2
        add     x10, x10, #64 + 63
        and     x10, x10, #~63
        add     x10, x9, x10
        str     x10, [x20, #CTX_HEAD]
        .endif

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
        ldr     x21, [x20, #CTX_MAX_SEQ]
        str     xzr, [x22], #8                  // (a slot Qwen3's engine fills)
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
        add     x22, x22, #24                   // (three slots Qwen3's engine fills)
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
        lsl     x19, x19, #1                    // half precision
        mov     x0, x19
        bl      alloc                           // k cache
        mov     x0, x19
        bl      alloc                           // v cache
        add     x22, x20, #CTX_RING
        ldr     x9, [x20, #CTX_N_LAYERS]
        .ifdef  LFM3_MTP
        add     x9, x9, #2                      // (and the head's two blocks')
        .endif
        ldr     x10, [x20, #CTX_DIM]
        mul     x0, x9, x10
        mov     x11, #(RING + TAPS - 1) * 4
        mul     x0, x0, x11
        bl      alloc                           // the convolutions' u
        add     x11, x20, #CTX_RMAP             // a place each, in any order
        mov     x12, #0
1:      strb    w12, [x11, x12]
        add     x12, x12, #1
        cmp     x12, #RING + TAPS - 1
        b.lo    1b
        .ifdef  LFM3_MTP
        add     x22, x20, #CTX_HP
        ldr     x0, [x20, #CTX_DIM]
        lsl     x0, x0, #2
        bl      alloc                           // the stream the head's next row takes
        .ifndef GUESS_ALL
        add     x22, x20, #CTX_GL
        ldr     x0, [x20, #CTX_VOCAB]
        lsl     x0, x0, #2
        bl      alloc                           // a guess's logits
        mov     x0, #GUESS_ROWS * 4
        bl      alloc                           // and the rows they are of: the list's
        ldr     x11, [x20, #CTX_GL]             // first GUESS_ROWS, in the rows' order.
        ldr     x12, [x20, #CTX_VOCAB]          // No other row's logit is ever written:
        mov     w13, #0xff800000                // it stays the least there is
        mov     x14, #0
1:      str     w13, [x11, x14, lsl #2]
        add     x14, x14, #1
        cmp     x14, x12
        b.lo    1b
        ldr     w9, [x24, #HDR_OFF_HEAD]
        add     x15, x24, x9, lsl #6
        add     x15, x15, #64
        mov     x14, #0
        mov     x0, #1
2:      ldr     w16, [x15, x14, lsl #2]         // marked,
        cmp     x16, x12
        b.hs    9f
        str     wzr, [x11, x16, lsl #2]
        add     x14, x14, #1
        cmp     x14, #GUESS_ROWS
        b.lo    2b
        ldr     x15, [x20, #CTX_GLIST]          // and listed in order
        mov     x14, #0
        mov     x16, #0
3:      ldr     w17, [x11, x14, lsl #2]
        cbnz    w17, 4f
        str     w13, [x11, x14, lsl #2]
        str     w14, [x15, x16, lsl #2]
        add     x16, x16, #1
4:      add     x14, x14, #1
        cmp     x14, x12
        b.lo    3b
        cmp     x16, #GUESS_ROWS                // (each of them once)
        b.ne    9f
        .endif
        .endif

        ldr     x9, [x24, #HDR_OFF_ROT]         // each position's rotations: the
        add     x9, x9, x24                     // file's, KIND_FULL's and then
        ldr     w10, [x24, #HDR_MAX_SEQ]        // KIND_NEAR's
        ldr     x11, [x20, #CTX_HEAD_DIM]
        mul     x10, x10, x11
        add     x10, x9, x10, lsl #2
        str     x9, [x20, #CTX_COS]
        str     x10, [x20, #CTX_COS2]

        ldr     x0, [x20, #CTX_VOCAB]           // the output layer's coarse copy
        ldr     x1, [x20, #CTX_DIM]
        bl      head2_size
        adrl    x9, g_room                      // the caller's room for it, or ours
        ldr     x19, [x9]
        cbnz    x19, 8f
        bl      arena_alloc
        mov     x19, x0
8:      ldr     x2, [x20, #CTX_DIM]             // its columns are the rows' bytes,
        sub     sp, sp, x2, lsl #2              // and the gains go in that order
        mov     x0, sp
        ldr     x1, [x20, #CTX_FINAL_NORM]
        bl      out_gain
        ldr     x0, [x20, #CTX_EMB]
        mov     x1, sp
        ldr     x2, [x20, #CTX_VOCAB]
        ldr     x3, [x20, #CTX_DIM]
        mov     x4, x19
        bl      head2_init
        ldr     x2, [x20, #CTX_DIM]
        add     sp, sp, x2, lsl #2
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
        mov     x4, #0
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
        .ifdef  LFM3_MTP                        // the head's rows (head_n):
        .equ    F_FLOOR, 128                    // the first position a convolution reads
        .equ    F_G, 136                        // guesses to make at most
        .equ    F_LEFT, 144                     // rows to come of the tokens the picks agreed to
        .equ    F_HPTR, 152                     // the stream the row in hand takes
        .equ    F_Q, 160                        // the position the guesses are made from
        .equ    F_SIZE, 176
        .else
        .equ    F_SIZE, 128
        .endif

        .ifdef  LFM3_MTP
// ----------------------------------------------------------------------------
// u64 head_n(u64 pos, u64 n, u64 flags)
// The head's rows at positions pos to pos + n - 1, their tokens the
// history's, and with flags bit 0 its guesses after the last, GUESSES or as
// many as the context has room for, into the history after it; returns how
// many. Without bit 0 nothing is done: the head keeps nothing from one reply
// to the next. Bit 1: this is not the reply's first token. The last row's
// stream is the one the last logits were of (CTX_HP); the rows before it take
// the last pass's rows', from its first. (want_logits bits 8 and 9 in
// forward_n, and bit 4 for the call.)
// ----------------------------------------------------------------------------
fn head_n
        lsl     x3, x2, #8
        orr     x3, x3, #16
        mov     x2, x0
        mov     x4, #0
        b       forward_n
        .endif

fn row_logits
        orr     x3, x1, #8
        add     x1, x0, #1
        // falls through: the pass skipped, the tail on that row
fn forward_n
        stp     x29, x30, [sp, #-F_SIZE]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        adrl    x19, g_ctx
        mov     x20, x2
        .ifdef  LFM3_MTP
        str     xzr, [x29, #F_FLOOR]            // (a layer of the model's reads every position)
        tbnz    x3, #4, head
        .endif
        add     x9, x4, x1                      // the turn: where this pass is in it,
        tst     x3, #4                          // and its tokens; a decoded token and
        csel    x9, x9, xzr, eq                 // its guesses are each alone
        stp     x4, x9, [x19, #CTX_TURN_I]
        tst     x3, #12                         // a turn's first pass (no decoded
        ccmp    x4, #0, #0, eq                  // token's, nor row_logits): the
        b.ne    5f                              // TAPS - 1 positions before it keep
        ldr     x9, [x19, #CTX_TPOS]            // their places, and the turn has the
        str     x20, [x19, #CTX_TPOS]           // RING others. At the position the
        subs    x10, x20, x9                    // last one began at, it begins again,
        b.ls    5f                              // as it was; further back, a
        add     x11, x19, #CTX_RMAP             // conversation begins, with none
        mov     x12, #0                         // before it
1:      add     x15, x10, x12                   // position pos - 6 + j, as the last
        subs    x16, x15, #TAPS - 1             // turn had it: before its first by
        and     x16, x16, #RING - 1             // up to 5, or the turn's own
        add     x16, x16, #TAPS - 1
        csel    x15, x15, x16, mi
        ldrb    w16, [x11, x15]                 // its place for j's, which a later
        ldrb    w17, [x11, x12]                 // one's is never
        strb    w17, [x11, x15]
        strb    w16, [x11, x12]
        add     x12, x12, #1
        cmp     x12, #TAPS - 1
        b.lo    1b
5:      add     x9, x1, #BATCH - 1              // the passes left, and an even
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
l_layer:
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
        .ifdef  LFM3_MTP
        ldr     x9, [x19, #CTX_N_LAYERS]        // (the head's first block, on a row before
        cmp     x22, x9                         // the last: its u is all that is wanted)
        b.ne    16f
        ldr     x9, [x29, #F_LEFT]
        cmp     x9, #1
        b.hi    h_next
16:
        .endif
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

4:
        .ifdef  LFM3_MTP
        ldr     x9, [x19, #CTX_N_LAYERS]
        cmp     x22, x9
        b.hi    h_blk                           // (that was a block of the head's)
        .endif
        ldr     x9, [x29, #F_WANT]
        tst     x9, #3
        b.eq    5f
40:     bl      last                            // (there already, given a layer)
        ldr     x0, [x19, #CTX_X]               // logits = E rmsnorm(x, final norm)
        mov     x1, x0
        ldr     x2, [x19, #CTX_FINAL_NORM]
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        .ifdef  LFM3_MTP
        ldr     x9, [x19, #CTX_X]               // kept for the head's next row
        ldr     x10, [x19, #CTX_HP]
        mov     x11, x25
43:     ldp     q0, q1, [x9], #32
        stp     q0, q1, [x10], #32
        subs    x11, x11, #8
        b.ne    43b
        .endif
        ldr     x0, [x19, #CTX_X]
        mov     x1, x25
        bl      out_quant
        ldr     x1, [x19, #CTX_LOGITS]
        ldr     x9, [x29, #F_WANT]              // 2: only the largest is wanted
        tbz     x9, #1, 41f
        bl      par_head2
        b       42f
41:     ldr     x0, [x19, #CTX_EMB]
        ldr     x2, [x19, #CTX_VOCAB]
        bl      par_out
42:
        ldr     x9, [x29, #F_ROWS]              // back to the first row
        ldr     x0, [x19, #CTX_ROW]
        sub     x9, x9, #1
        mneg    x0, x0, x9
        bl      shift
5:
l_out:  ldr     x0, [x29, #F_ROWS]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #F_SIZE
        ret

        .ifdef  LFM3_MTP
// head: head_n's rows. Each is a row of one, in the buffers KEEP rows after
// the first, which the last pass's rows are not in: x20 its position, F_ROWS
// the guesses made.
head:   ldr     x25, [x19, #CTX_DIM]
        str     xzr, [x29, #F_ROWS]
        tbz     x3, #8, l_out
        ldr     x9, [x19, #CTX_MAX_SEQ]         // GUESSES, or as many as the context has
        add     x10, x20, x1                    // room for
        subs    x9, x9, x10
        b.ls    l_out
        mov     x10, #GUESSES
        cmp     x9, x10
        csel    x9, x9, x10, lo
        str     x9, [x29, #F_G]
        tbnz    x3, #9, 1f
        str     x20, [x19, #CTX_HFLOOR]         // the reply's first: no row is before it
1:      str     x1, [x29, #F_LEFT]
        ldr     x9, [x19, #CTX_X]
        str     x9, [x29, #F_HPTR]
        ldr     x0, [x19, #CTX_ROW]
        mov     x9, #KEEP
        mul     x0, x0, x9
        bl      shift
        mov     x21, #1
h_row:  ldr     x9, [x19, #CTX_HFLOOR]          // the first block reads the reply's rows
        str     x9, [x29, #F_FLOOR]
        ldr     x9, [x29, #F_LEFT]
        cmp     x9, #1
        b.ne    2f
        ldr     x10, [x19, #CTX_HP]             // the last of the picks' rows: on the
        str     x10, [x29, #F_HPTR]             // kept stream, and the guesses are made
        str     x20, [x29, #F_Q]                // from here
2:      bl      r_hcat
        ldr     x22, [x19, #CTX_N_LAYERS]
        b       l_layer
h_next: sub     x9, x9, #1                      // the next of them: on the stream of the
        str     x9, [x29, #F_LEFT]              // pass's next row
        add     x20, x20, #1
        ldr     x9, [x29, #F_HPTR]
        ldr     x10, [x19, #CTX_ROW]
        add     x9, x9, x10
        str     x9, [x29, #F_HPTR]
        b       h_row
h_blk:  add     x9, x9, #1
        cmp     x22, x9
        b.hi    h_tail
        ldr     x9, [x29, #F_Q]                 // the second block reads the rows of this
        str     x9, [x29, #F_FLOOR]             // position's guesses and no other
        b       l_layer
h_tail: str     xzr, [x29, #F_LEFT]
        ldr     x0, [x19, #CTX_X]               // out = rmsnorm(x, the head's last norm),
        mov     x1, x0                          // where it lies
        ldr     x2, [x19, #CTX_HEAD]
        add     x2, x2, x25, lsl #3
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ldr     x0, [x19, #CTX_X]
        mov     x1, x25
        bl      out_quant
        .ifdef  GUESS_ALL
        bl      bound                           // every row: the output layer in two
        adrl    x9, g_h2                        // stages, with the logit of each row
        str     s1, [x9, #H2_MARGIN]            // that is within the bound of the largest
        ldr     x27, [x19, #CTX_PROBS]
        mov     x1, x27
        bl      par_head2
        adrl    x9, g_h2
        str     wzr, [x9, #H2_MARGIN]
        .else
        adrl    x9, g_h2                        // the listed rows, through the pool's job
        ldr     x27, [x9, #24]                  // for a pick's listed rows
        ldr     x10, [x19, #CTX_GLIST]
        str     x10, [x9, #24]
        ldr     x0, [x19, #CTX_GL]
        mov     x1, #GUESS_ROWS
        bl      par_list
        adrl    x9, g_h2
        str     x27, [x9, #24]
        ldr     x27, [x19, #CTX_GL]
        .endif
        mov     x0, x27
        ldr     x1, [x19, #CTX_VOCAB]
        bl      argmax
        mov     x28, x0                         // the guess, and its lead over the second
        ldr     w26, [x27, x28, lsl #2]         // largest: under the bound it is not sent,
        mov     w9, #0xff800000                 // and no more are made
        str     w9, [x27, x28, lsl #2]
        mov     x0, x27
        ldr     x1, [x19, #CTX_VOCAB]
        bl      argmax
        ldr     s2, [x27, x0, lsl #2]
        fmov    s0, w26
        fsub    s0, s0, s2
        bl      bound
        fcmp    s0, s1
        b.lt    3f
        add     x20, x20, #1                    // the next position's token
        ldr     x10, [x19, #CTX_HIST]
        str     w28, [x10, x20, lsl #2]
        ldr     x9, [x29, #F_ROWS]
        add     x9, x9, #1
        str     x9, [x29, #F_ROWS]
        ldr     x10, [x29, #F_G]
        cmp     x9, x10
        b.hs    3f
        ldr     x9, [x19, #CTX_X]               // the one after it: a row at the guess's
        str     x9, [x29, #F_HPTR]              // position, on the head's own stream
        b       h_row
3:      ldr     x0, [x19, #CTX_ROW]
        mov     x9, #KEEP
        mneg    x0, x0, x9
        bl      shift
        b       l_out

// bound: s1 = the lead a guess is sent with: LEAD_FIRST eighths for a pass's
// first, which costs a pass of more rows than one, and LEAD_NEXT after. Uses
// x9, x10.
bound:  ldr     x9, [x29, #F_ROWS]
        cmp     x9, #0
        mov     w9, #LEAD_FIRST
        mov     w10, #LEAD_NEXT
        csel    w9, w9, w10, eq
        scvtf   s1, w9, #3
        ret

// r_hcat: the head's row begins: x = eh_proj (rmsnorm(the embedding of this
// position's token, enorm) | rmsnorm(the stream at F_HPTR, hnorm)). The
// cursor is left at the head's first block.
r_hcat: push2   x29, x30
        ldr     x9, [x19, #CTX_HIST]
        ldr     w0, [x9, x20, lsl #2]
        add     x9, x25, x25, lsr #4
        add     x9, x9, x25, lsr #7
        ldr     x10, [x19, #CTX_EMB]
        madd    x0, x0, x9, x10
        ldr     x1, [x19, #CTX_Q]
        mov     x2, x25
        bl      emb_row
        ldr     x0, [x19, #CTX_Q]
        mov     x1, x0
        ldr     x2, [x19, #CTX_HEAD]
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ldr     x0, [x19, #CTX_Q]
        add     x0, x0, x25, lsl #2
        ldr     x1, [x29, #F_HPTR]
        ldr     x2, [x19, #CTX_HEAD]
        add     x2, x2, x25, lsl #2
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ldr     x24, [x19, #CTX_HEAD]
        add     x9, x25, x25, lsl #1
        add     x24, x24, x9, lsl #2
        add     x24, x24, #63
        and     x24, x24, #~63
        ldr     x1, [x19, #CTX_Q]
        ldr     x2, [x19, #CTX_X]
        mov     x3, x25
        lsl     x4, x25, #1
        pop2    x29, x30
        b       matmul
        .endif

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
        add     x9, x9, x25, lsr #7
        ldr     x10, [x19, #CTX_EMB]
        madd    x0, x0, x9, x10
        ldr     x1, [x19, #CTX_X]
        mov     x2, x25
        b       emb_row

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

// ring: x11 = the layer's u for the position in x12, which is no more than
// TAPS - 1 before the turn's first. Uses x12.
ring:   ldr     x11, [x19, #CTX_TPOS]
        subs    x11, x12, x11
        and     x12, x11, #RING - 1
        add     x12, x12, #TAPS - 1
        add     x11, x11, #TAPS - 1
        csel    x12, x11, x12, mi
        add     x11, x19, #CTX_RMAP
        ldrb    w12, [x11, x12]
        mov     x11, #RING + TAPS - 1
        madd    x12, x22, x11, x12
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
        .ifdef  LFM3_MTP
        ldr     x9, [x29, #F_FLOOR]             // (or the first there is a row of the
        cmp     x12, x9                         // head's for)
        b.lo    4f
        .endif
        bl      ring
        madd    x16, x15, x13, x24
        mov     x12, #0
        cmp     x15, #4
        b.hs    3f
31:     ldr     q0, [x10, x12]                  // the four oldest: the product
        ldr     q1, [x11, x12]                  // rounded, then added
        ldr     q2, [x16, x12]
        fmul    v1.4s, v1.4s, v2.4s
        fadd    v0.4s, v0.4s, v1.4s
        str     q0, [x10, x12]
        add     x12, x12, #16
        cmp     x12, x13
        b.lo    31b
        b       4f
3:      ldr     q0, [x10, x12]                  // the three newest: fused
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
        ldr     x1, [x10]
        madd    x1, x20, x26, x1                // a position's cosines, then sines
        add     x2, x1, x26, lsr #1
        ldp     x3, x9, [x19, #CTX_N_HEADS]
        add     x3, x3, x9
        lsr     x4, x26, #2
        bl      rope_apply
        bl      kv_layer
        lsr     x13, x26, #1                    // a head in the cache: half precision
        mul     x11, x9, x13                    // bytes between kv heads
        madd    x12, x20, x13, x27
        ldp     x0, x1, [x19, #CTX_K_CACHE]
        add     x0, x0, x12
        add     x1, x1, x12
        ldp     x2, x3, [x19, #CTX_K]
        ldr     x4, [x19, #CTX_N_KV_HEADS]
2:      mov     x5, #0
3:      ldr     q0, [x2, x5]
        ldr     q1, [x3, x5]
        fcvtn   v0.4h, v0.4s
        fcvtn   v1.4h, v1.4s
        lsr     x6, x5, #1
        str     d0, [x0, x6]
        str     d1, [x1, x6]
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
        lsl     x27, x27, #1
        ret

// r_gate: each head of att_out times its gate. The gates are behind v, a
// float a head, and a gate is 1 / (1 + exp(-g)).
r_gate: stp     x29, x30, [sp, #-32]!
        ldr     x27, [x19, #CTX_V]
        ldr     x9, [x19, #CTX_KV_DIM]
        add     x27, x27, x9, lsl #2
        mov     x28, #0
1:      ldr     s0, [x27, x28, lsl #2]
        bl      sigm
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
        sub     sp, sp, #112 + ((CTX_SIZE + 15) & ~15)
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
        add     sp, sp, #112 + ((CTX_SIZE + 15) & ~15)
        ret

        .section .rodata
        .balign 4
k_magic:        .word   ASMBIN_MAGIC

        .bss
        .balign 64
        .global g_ctx
g_ctx:  .space  CTX_SIZE
