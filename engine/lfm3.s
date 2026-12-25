// ============================================================================
// engine/lfm3.s -- LFM3 forward pass on an .asmbin v7 model. Only in the
// image for LFM3-1.7B (MODEL=lfm3; docs/DESIGN.md, D22), in the place of
// engine/transformer.s, with the same exports; and, assembled with LFM3_MTP,
// in the image for that model with our head for multi-token prediction
// (MODEL=lfm3-mtp; D31, and D36 for the head's version 2.3), on an .asmbin
// v15 model.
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
// head2_init, vec_add; with LFM3_MTP silu_mul and ll_expf (lfm3x.s); with
// OUT_ROWS head2_prep, par_head2a and par_head2b in par_head2's place.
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
// The head (LFM3_MTP; its version 2.3) is in the file after the rotations
// (tools/lfm3_export.py has its parts). It guesses from one position: the
// newest token of the conversation, the model's streams at the row that
// token was picked from (after the final norm, CTX_HP, and after layers
// TAP_A and TAP_B, CTX_HTAP: every row of a decoded token's pass keeps those
// two until the picks say which row it is, and a prompt its last row's), and
// the copy candidate, the token that
// followed the longest earlier run of the conversation that ends as the
// conversation now ends (scan: RUN_MAX at most, the latest of the longest).
//   c   = rmsnorm(the candidate's embedding, the norm of its run's class),
//         or zeros without one
//   x   = eh_proj (rmsnorm(the token's embedding) | rmsnorm(CTX_HP) | c)
//         + a matrix times each of the two layers' streams, normed
//   one block: a convolution layer as above with no row before this one
//         (its floor is this position, so only the newest tap counts) and a
//         feed-forward HEAD_FFN wide, run by the layers' loop as layer
//         N_LAYERS, with a place of u for one layer more
//   out = rmsnorm(x, the head's last norm), rounded to 8 bits a value as a
//         matrix rounds what it takes, once
// A guess is read from out in two steps. The head's narrow table scores the
// HEAD_ROWS tokens the file lists (two matrices: out to HEAD_RANK, then a row
// a token); the HEAD_KEPT scored highest, the smaller place first among
// equals, have their rows of the model's output layer read, as floats times
// the rounded out (r_slot), and so has the candidate; "none of the listed" is
// a vector of the head's. What the head says of the candidate's class is
// added to the candidate's logit. The guess is the largest; if that is "none
// of the listed" there is none and no more are made. A guess is sent where
// its share of the softmax over what was read is SHARE_FIRST hundredths, or
// SHARE_NEXT for those after a pass's first: a guess that is not the token
// that came costs a pass its row and no token.
// The guess after it does not run the block again: with the conversation and
// the guess, m = in (rmsnorm(the guess's embedding) | rmsnorm(x) | c), then
// x += rmsnorm(out silu(m)), two matrices HEAD_MID wide, and out is read as
// before; GUESSES at most.
// The head keeps nothing from one pass to the next, and no guess changes a
// token: generate keeps one only where the model's own pick is the same.
//
// Origin: the frame is engine/transformer.s's (model_init's buffers, the
// rows of a batch, attn_range's walk), which see for its own. The model is
// Liquid AI's LFM3-1.7B; its arithmetic is llama.cpp's on the vendor's file,
// operation for operation (docs/DESIGN.md, D26): the files named above say
// what was rewritten from where, and here it is a convolution's sum, as GCC
// compiled llama.cpp's loop for the oracle's build (r_u). The head is this
// project's own, trained on LFM3's streams, and so a derivative of that
// model under its licence: what it computes is written from its release's
// card (FyrbyAdditive/LFM3-1.7B-MTP-head-edge on Hugging Face, the tag v2.3),
// its 4-bit rows are rounded as llama.cpp's quantize_row_q4_0_ref rounds (in
// tools/lfm3_export.py), and h_q8 is llama.cpp's quantize_row_q8_0 as
// engine/lfm3mm.s has it. See NOTICE.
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
        ldr     w9, [x19, #HDR_OFF_HEAD]        // the head: its eight sizes are the ones
        add     x9, x19, x9, lsl #6             // this was assembled for; then its list
        adr     x11, k_head                     // of tokens, and after that its vectors
        mov     x12, #0
        mov     x0, #1
31:     ldr     w10, [x9, x12, lsl #2]
        ldr     w13, [x11, x12, lsl #2]
        cmp     w10, w13
        b.ne    9f
        add     x12, x12, #1
        cmp     x12, #8
        b.lo    31b
        add     x9, x9, #64
        add     x9, x9, #HEAD_ROWS * 4
        str     x9, [x20, #CTX_HEAD]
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
        .ifdef  OUT_ROWS
        mov     x9, #OUT_ROWS                   // (a place for each row of a decoded token's
        mul     x0, x0, x9                      // pass)
        .endif
        bl      alloc                           // logits
        .ifdef  OUT_ROWS
        str     x0, [x20, #CTX_LOG0]
        .endif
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
        add     x9, x9, #1                      // (and the head's block's)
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
        bl      alloc                           // the stream the head takes,
        ldr     x0, [x20, #CTX_DIM]
        mov     x9, #BATCH * 8
        mul     x0, x0, x9
        bl      alloc                           // a pass's rows' two streams each,
        mov     x0, #HK_SIZE
        bl      alloc                           // and what a guess is read from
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
// (want_logits bit 3 here). With OUT_ROWS (engine/constants.inc: the image
// with our head) a decoded token's pass with guesses does the tail's first
// part for all its rows at its end, in one read of the output layer's coarse
// copy (outs), and row_logits the rest for the row asked for.
// x19 ctx, x20 position of the row in hand, x21 rows, x22 layer, x23 the
// layer's norms, x24 cursor through its matrices, x25 dim, x26 bytes in a
// head, x29 frame: the tokens at F_TOKENS, want_logits at F_WANT, the rows
// taken at F_ROWS, the layer's kind at F_KIND.
//
// With the head the frame's fields are in .bss (g_fr) and the stack has the
// plain image's 128 bytes, F_STACK: the head's fields would put everything
// the calling core has under a pass 80 bytes deeper, the matmul's opened
// chunk among it (engine/lfm3mm.s: on its core's stack), and a prompt's rows
// were 1% slower for that on the boards (docs/RPI5.md, 24 Dec 2026). A pass
// of KEEP rows or fewer, a decoded token and its guesses, was not: its
// matmuls run MM_DEEP deeper (matmul, gu), where they were timed.
// ----------------------------------------------------------------------------
        .equ    F_TOKENS, 96                    // less 4 pos: indexed by position
        .equ    F_WANT, 104
        .equ    F_ROWS, 112
        .equ    F_KIND, 120
        .ifdef  LFM3_MTP                        // the head (head_n):
        .equ    F_FLOOR, 128                    // the first position a convolution reads
        .equ    F_G, 136                        // guesses to make at most
        .equ    F_PRE, 144                      // the narrow table's two matrices
        .equ    F_DEPTH, 152                    // the next guess's part of the file
        .equ    F_CAND, 160                     // two u32: the copy candidate, or -1, and its class
        .equ    F_SLOT, 168                     // u32: which of the tokens read it is
        .equ    F_HID, 176                      // the model's CTX_HIDDEN and CTX_UP, while the
        .equ    F_UP, 184                       // head's block has its own
        .equ    F_POS, 192                      // the position, while the rows are read
        .equ    F_SIZE, 208
        .equ    F_STACK, 128
        .equ    MM_DEEP, F_SIZE - F_STACK
        .else
        .equ    F_SIZE, 128
        .equ    F_STACK, F_SIZE
        .endif

        .ifdef  LFM3_MTP
// ----------------------------------------------------------------------------
// u64 head_n(u64 pos, u64 n, u64 flags)
// The head's guesses of the tokens after the one at position pos + n - 1,
// the newest of the history (generate counts from the last pass's first row
// that the picks agreed to), written into the history after it; returns how
// many: GUESSES or as many as the context has room for, fewer where a guess's
// share is under its bound, none without flags bit 0 (the pick is not
// greedy). The streams are those of the row the last logits were of (CTX_HP,
// CTX_HTAP). Bit 3 is tests/lfm3_head.py's: every guess whatever its share,
// and the head whatever the run. (want_logits bits 8 and 11 in forward_n, and
// bit 4 for the call.)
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
        stp     x29, x30, [sp, #-F_STACK]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        .ifdef  LFM3_MTP
        adrl    x29, g_fr
        .else
        mov     x29, sp
        .endif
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
        .ifdef  OUT_ROWS
        str     xzr, [x19, #CTX_OUTN]
        .endif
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
        .ifdef  LFM3_MTP
        cmp     x22, #TAP_A                     // (the head takes the stream as it is after
        ccmp    x22, #TAP_B, #4, ne             // two of the layers)
        b.ne    17f
        bl      taps
17:
        .endif
        add     x22, x22, #1
        b       1b

4:
        .ifdef  LFM3_MTP
        ldr     x9, [x19, #CTX_N_LAYERS]
        cmp     x22, x9
        b.hi    h_blk                           // (that was the head's block)
        .endif
        ldr     x9, [x29, #F_WANT]
        tst     x9, #3
        .ifdef  OUT_ROWS
        b.ne    40f
        tbz     x9, #2, 5f                      // a decoded token's pass with guesses: the
        cmp     x21, #1                         // final norm of every row and the output
        ccmp    x21, #OUT_ROWS, #2, hi          // layer's first stage for them all, in one
        b.hi    5f                              // read of its coarse copy (outs)
        bl      outs
        b       5f
        .else
        b.eq    5f
        .endif
40:     bl      last                            // (there already, given a layer)
        .ifdef  OUT_ROWS
        ldr     x9, [x19, #CTX_OUTN]            // a row outs has done has its norm, and its
        ldr     x23, [x29, #F_ROWS]             // logits a place of their own: x23 the row
        ldr     x24, [x19, #CTX_LOG0]           // and one, or 0; x24 the place
        cmp     x23, x9
        csel    x23, x23, xzr, ls
        cbz     x23, 44f
        sub     x9, x23, #1
        ldr     x10, [x19, #CTX_VOCAB]
        mul     x9, x9, x10
        add     x24, x24, x9, lsl #2
        b       45f
44:
        .endif
        ldr     x0, [x19, #CTX_X]               // logits = E rmsnorm(x, final norm)
        mov     x1, x0
        ldr     x2, [x19, #CTX_FINAL_NORM]
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        .ifdef  OUT_ROWS
45:     str     x24, [x19, #CTX_LOGITS]
        .endif
        .ifdef  LFM3_MTP
        ldr     x9, [x19, #CTX_X]               // kept for the head, and with it which of
        ldr     x10, [x19, #CTX_HP]             // the pass's rows this is, for its two
        mov     x11, x25                        // streams of before
43:     ldp     q0, q1, [x9], #32
        stp     q0, q1, [x10], #32
        subs    x11, x11, #8
        b.ne    43b
        ldr     x9, [x29, #F_ROWS]
        sub     x9, x9, #1
        mul     x9, x9, x25
        ldr     x10, [x19, #CTX_TAPS]
        add     x10, x10, x9, lsl #3
        str     x10, [x19, #CTX_HTAP]
        .endif
        ldr     x0, [x19, #CTX_X]
        mov     x1, x25
        bl      out_quant
        ldr     x1, [x19, #CTX_LOGITS]
        ldr     x9, [x29, #F_WANT]              // 2: only the largest is wanted
        tbz     x9, #1, 41f
        .ifdef  OUT_ROWS
        cbnz    x23, 46f
        mov     x0, #0                          // a row alone: both stages now
        bl      head2_prep
        mov     x0, x24
        bl      par_head2a
46:     mov     x0, x24                         // the second stage: the rows the first left
        subs    x1, x23, #1                     // to it, by the kernel
        csel    x1, x1, xzr, hs
        bl      par_head2b
        .else
        bl      par_head2
        .endif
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
        ldp     x29, x30, [sp], #F_STACK
        ret

        .ifdef  LFM3_MTP
// head: head_n. x20 becomes the position of the newest token, and then of
// each guess; the head's one row is in the first row's buffers, which no
// pass's row is read from again: x the stream, xb what the output layer is
// given. F_ROWS is the guesses made.
head:   ldr     x25, [x19, #CTX_DIM]
        str     xzr, [x29, #F_ROWS]
        tbz     x3, #8, l_out
        add     x20, x20, x1
        sub     x20, x20, #1
        ldr     x9, [x19, #CTX_MAX_SEQ]         // GUESSES, or as many as the context has
        sub     x9, x9, x20                     // room for
        subs    x9, x9, #1
        b.ls    l_out
        mov     x10, #GUESSES
        cmp     x9, x10
        csel    x9, x9, x10, lo
        str     x9, [x29, #F_G]
        str     x3, [x29, #F_WANT]
        str     xzr, [x29, #F_DEPTH]
        mov     x21, #1
        bl      scan
        ldr     x23, [x19, #CTX_HEAD]           // x = eh_proj (the token | the stream | the
        ldr     x2, [x19, #CTX_HP]              // candidate)
        bl      h_cat
        mov     x9, #HV_BIAS * 4
        madd    x24, x9, x25, x23
        add     x24, x24, #28 + 63
        and     x24, x24, #~63
        ldr     x1, [x19, #CTX_Q]
        ldr     x2, [x19, #CTX_X]
        mov     x3, x25
        add     x4, x25, x25, lsl #1
        bl      matmul
        ldr     x26, [x19, #CTX_HTAP]           // and for each of the two layers' streams
        mov     x22, #HV_TAP                    // x += its matrix times rmsnorm(the stream)
3:      ldr     x0, [x19, #CTX_XB]
        mov     x1, x26
        mul     x9, x22, x25
        add     x2, x23, x9, lsl #2
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ldr     x1, [x19, #CTX_XB]
        ldr     x2, [x19, #CTX_ATT_OUT]
        mov     x3, x25
        mov     x4, x25
        bl      matmul
        ldr     x0, [x19, #CTX_X]
        ldr     x1, [x19, #CTX_ATT_OUT]
        mov     x2, x25
        bl      vec_add
        add     x26, x26, x25, lsl #2
        add     x22, x22, #1
        cmp     x22, #HV_TAP + 2
        b.lo    3b
        str     x20, [x29, #F_FLOOR]            // the block: a layer with no row before this
        ldr     x9, [x19, #CTX_HIDDEN]          // one, and a feed-forward of its own width
        ldr     x10, [x19, #CTX_UP]
        stp     x9, x10, [x29, #F_HID]
        mov     x9, #HEAD_FFN
        str     x9, [x19, #CTX_HIDDEN]
        ldr     x10, [x19, #CTX_GATE]
        add     x10, x10, x9, lsl #2
        str     x10, [x19, #CTX_UP]
        ldr     x22, [x19, #CTX_N_LAYERS]
        b       l_layer
h_blk:  ldp     x9, x10, [x29, #F_HID]
        str     x9, [x19, #CTX_HIDDEN]
        str     x10, [x19, #CTX_UP]
        str     x24, [x29, #F_PRE]
h_read: ldr     x0, [x19, #CTX_XB]              // out = rmsnorm(x, the head's last norm),
        ldr     x1, [x19, #CTX_X]               // rounded as a matrix would round it
        ldr     x2, [x19, #CTX_HEAD]
        mov     x9, #HV_LAST * 4
        madd    x2, x9, x25, x2
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        bl      h_q8
        ldr     x24, [x29, #F_PRE]              // the narrow table: every listed token's
        ldr     x1, [x19, #CTX_XB]              // score
        ldr     x2, [x19, #CTX_ATT_OUT]
        mov     x3, #HEAD_RANK
        mov     x4, x25
        bl      matmul
        ldr     x1, [x19, #CTX_ATT_OUT]
        ldr     x2, [x19, #CTX_PROBS]
        mov     x3, #HEAD_ROWS
        mov     x4, #HEAD_RANK
        bl      matmul
        ldr     x9, [x29, #F_DEPTH]             // (the second guess's part is after it)
        cmp     x9, #0
        csel    x9, x24, x9, eq
        str     x9, [x29, #F_DEPTH]
        bl      h_top                           // the tokens scored highest,
        mov     x26, #HEAD_KEPT
        ldr     x11, [x19, #CTX_HK]
        ldr     w0, [x29, #F_CAND]              // and the candidate: one of them, or one
        tbnz    w0, #31, 3f                     // more
        mov     x10, #0
1:      add     x13, x11, x10, lsl #2
        ldr     w12, [x13, #HK_TOK]
        cmp     w12, w0
        b.eq    2f
        add     x10, x10, #1
        cmp     x10, #HEAD_KEPT
        b.lo    1b
        str     w0, [x13, #HK_TOK + 4]
        add     x26, x26, #1
2:      str     w10, [x29, #F_SLOT]
3:      str     x20, [x29, #F_POS]              // their rows of the output layer times out,
        mov     x20, #0                         // each core its share
        mov     x21, x26
        adr     x9, r_slot
        bl      each
        ldr     x20, [x29, #F_POS]
        mov     x21, #1
        ldr     x9, [x19, #CTX_HEAD]            // "none of the listed": a vector of the
        mov     x10, #HV_OTHER * 4              // head's
        madd    x0, x10, x25, x9
        ldr     x1, [x19, #CTX_XB]
        bl      h_dot
        ldr     x11, [x19, #CTX_HK]
        add     x12, x11, x26, lsl #2
        str     s0, [x12, #HK_VAL]
        mov     w9, #-1
        str     w9, [x12, #HK_TOK]
        add     x26, x26, #1
        str     w26, [x11]
        ldp     w9, w10, [x29, #F_CAND]         // the candidate's logit has added what the
        tbnz    w9, #31, 4f                     // head says of its run's class: that
        ldr     x12, [x19, #CTX_HEAD]           // class's vector times out, and its bias
        add     x13, x10, #HV_CGATE
        mul     x13, x13, x25
        add     x0, x12, x13, lsl #2
        ldr     x1, [x19, #CTX_XB]
        bl      h_dot
        ldr     w10, [x29, #F_CAND + 4]
        ldr     x12, [x19, #CTX_HEAD]
        mov     x13, #HV_BIAS * 4
        madd    x12, x13, x25, x12
        ldr     s1, [x12, x10, lsl #2]
        fadd    s0, s0, s1
        ldr     w13, [x29, #F_SLOT]
        ldr     x11, [x19, #CTX_HK]
        add     x12, x11, x13, lsl #2
        ldr     s1, [x12, #HK_VAL]
        fadd    s1, s1, s0
        str     s1, [x12, #HK_VAL]
4:      ldr     x12, [x19, #CTX_HK]             // the largest, the first of equals, and the
        add     x12, x12, #HK_VAL               // sum of exp(each less the largest), which
        ldr     s16, [x12]                      // the guess's share is one over
        mov     x13, #0
        mov     x14, #1
5:      ldr     s0, [x12, x14, lsl #2]
        fcmp    s0, s16
        b.le    6f
        fmov    s16, s0
        mov     x13, x14
6:      add     x14, x14, #1
        cmp     x14, x26
        b.lo    5b
        movi    d17, #0
        mov     x14, #0
7:      ldr     s0, [x12, x14, lsl #2]
        fsub    s0, s0, s16
        bl      ll_expf
        fadd    s17, s17, s0
        add     x14, x14, #1
        cmp     x14, x26
        b.lo    7b
        ldr     x12, [x19, #CTX_HK]
        add     x12, x12, x13, lsl #2
        ldr     w28, [x12, #HK_TOK]
        tbnz    w28, #31, l_out                 // none of the listed: no guess, and no more
        ldr     x9, [x29, #F_WANT]
        tbnz    x9, #11, 8f
        ldr     x9, [x29, #F_ROWS]              // sent where its share is the bound or more:
        cmp     x9, #0                          // the sum times the bound's hundredths is
        mov     w9, #SHARE_FIRST                // 100 at most
        mov     w10, #SHARE_NEXT
        csel    w9, w9, w10, eq
        scvtf   s1, w9
        fmul    s1, s17, s1
        mov     w9, #100
        scvtf   s2, w9
        fcmp    s1, s2
        b.hi    l_out
8:      add     x20, x20, #1                    // the next position's token
        ldr     x10, [x19, #CTX_HIST]
        str     w28, [x10, x20, lsl #2]
        ldr     x9, [x29, #F_ROWS]
        add     x9, x9, #1
        str     x9, [x29, #F_ROWS]
        ldr     x10, [x29, #F_G]
        cmp     x9, x10
        b.hs    l_out
        ldr     x23, [x29, #F_DEPTH]            // the one after it, from the stream and the
        bl      scan                            // guess: m = in (the guess | the stream |
        ldr     x2, [x19, #CTX_X]               // the candidate there is now),
        bl      h_cat
        mov     x9, #HD_END * 4
        madd    x24, x9, x25, x23
        add     x24, x24, #63
        and     x24, x24, #~63
        ldr     x1, [x19, #CTX_Q]
        ldr     x2, [x19, #CTX_GATE]
        mov     x3, #HEAD_MID
        add     x4, x25, x25, lsl #1
        bl      matmul
        ldr     x9, [x19, #CTX_UP]              // silu(m): the feed-forward's gated product
        fmov    v0.4s, #1.0                     // with ones for its other half,
        mov     x10, #HEAD_MID
91:     stp     q0, q0, [x9], #32
        subs    x10, x10, #8
        b.ne    91b
        ldp     x0, x1, [x19, #CTX_GATE]
        mov     x2, #HEAD_MID
        bl      silu_mul
        ldr     x1, [x19, #CTX_GATE]            // and x += rmsnorm(out silu(m))
        ldr     x2, [x19, #CTX_ATT_OUT]
        mov     x3, x25
        mov     x4, #HEAD_MID
        bl      matmul
        str     x24, [x29, #F_DEPTH]
        ldr     x0, [x19, #CTX_ATT_OUT]
        mov     x1, x0
        mov     x9, #HD_POST * 4
        madd    x2, x9, x25, x23
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ldr     x0, [x19, #CTX_X]
        ldr     x1, [x19, #CTX_ATT_OUT]
        mov     x2, x25
        bl      vec_add
        b       h_read

// scan: the copy candidate. x0 = the length, RUN_MAX at most, of the longest
// earlier run of the history that ends as the history ends at position x20,
// 0 if that token has not come before, and x1 = the position of that run's
// last token, the latest of the longest. Uses x9-x15.
scan:   ldr     x9, [x19, #CTX_HIST]
        ldr     w10, [x9, x20, lsl #2]
        mov     x0, #0
        mov     x1, #0
        mov     x11, x20
1:      subs    x11, x11, #1
        b.lo    4f
        ldr     w12, [x9, x11, lsl #2]
        cmp     w12, w10
        b.ne    1b
        mov     x13, #1
2:      cmp     x13, #RUN_MAX
        b.hs    3f
        subs    x14, x11, x13
        b.lo    3f
        sub     x15, x20, x13
        ldr     w14, [x9, x14, lsl #2]
        ldr     w15, [x9, x15, lsl #2]
        cmp     w14, w15
        b.ne    3f
        add     x13, x13, #1
        b       2b
3:      cmp     x13, x0
        b.ls    1b
        mov     x0, x13
        mov     x1, x11
        cmp     x13, #RUN_MAX
        b.lo    1b
4:      ret

// h_cat: what a guess's first matrix takes, at CTX_Q: rmsnorm(the embedding
// of the token at x20) | rmsnorm(the stream at x2) | rmsnorm(the candidate's
// embedding, with its class's weights), or zeros without one. x0, x1: scan's.
// x23: the part's vectors, the two norms and then the classes'. Leaves the
// candidate, -1 for none, and its class at F_CAND. Uses x27, x28.
h_cat:  mov     x28, x30
        mov     x27, x2
        mov     w9, #-1
        mov     x10, #0
        cbz     x0, 1f
        ldr     x11, [x19, #CTX_HIST]
        add     x11, x11, x1, lsl #2
        ldr     w9, [x11, #4]
        adr     x11, k_class
        ldrb    w10, [x11, x0]
1:      stp     w9, w10, [x29, #F_CAND]
        ldr     x9, [x19, #CTX_HIST]
        ldr     w0, [x9, x20, lsl #2]
        ldr     x1, [x19, #CTX_Q]
        mov     x2, x23
        bl      h_emb
        ldr     x0, [x19, #CTX_Q]
        add     x0, x0, x25, lsl #2
        mov     x1, x27
        add     x2, x23, x25, lsl #2
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ldr     x1, [x19, #CTX_Q]
        add     x1, x1, x25, lsl #3
        ldp     w0, w9, [x29, #F_CAND]
        tbnz    w0, #31, 2f
        add     x9, x9, #HV_CNORM
        mul     x9, x9, x25
        add     x2, x23, x9, lsl #2
        mov     x30, x28
        b       h_emb
2:      movi    v0.2d, #0
        mov     x9, x25
3:      stp     q0, q0, [x1], #32
        subs    x9, x9, #8
        b.ne    3b
        ret     x28

// h_emb: x1 = rmsnorm(the embedding row of token w0, weights x2).
h_emb:  stp     x29, x30, [sp, #-32]!
        stp     x1, x2, [sp, #16]
        add     x9, x25, x25, lsr #4
        add     x9, x9, x25, lsr #7
        ldr     x10, [x19, #CTX_EMB]
        madd    x0, x0, x9, x10
        mov     x2, x25
        bl      emb_row
        ldp     x0, x2, [sp, #16]
        mov     x1, x0
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        ldp     x29, x30, [sp], #32
        b       rmsnorm

// h_q8: xb as a matrix would take it, in place: llama.cpp's Q8_0 as quant_x
// has it (engine/lfm3mm.s), per 32 d = max|x| / 127 and a value round(x (1 /
// d)), to even, and then back to a float, the value times d as a
// half-precision float. A matrix given this rounds it to the same numbers.
h_q8:   ldr     x0, [x19, #CTX_XB]
        mov     x1, x25
        mov     w9, #127
        scvtf   s26, w9
        fmov    s27, #1.0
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
        mov     w9, #8
3:      ldr     q0, [x0]
        fmul    v0.4s, v0.4s, v30.s[0]
        fcvtns  v0.4s, v0.4s
        scvtf   v0.4s, v0.4s
        fmul    v0.4s, v0.4s, v2.s[0]
        str     q0, [x0], #16
        subs    w9, w9, #1
        b.ne    3b
        subs    x1, x1, #32
        b.ne    1b
        ret

// h_top: the HEAD_KEPT largest of the HEAD_ROWS scores at CTX_PROBS, the
// smaller place first among equals: their tokens, the largest's first, into
// CTX_HK. The scores kept and their places are on the stack, in order; a
// score goes in after every one that is no less.
h_top:  sub     sp, sp, #HEAD_KEPT * 8
        mov     w9, #0xff800000
        mov     x10, #0
1:      str     w9, [sp, x10, lsl #2]
        add     x10, x10, #1
        cmp     x10, #HEAD_KEPT
        b.lo    1b
        ldr     x11, [x19, #CTX_PROBS]
        add     x15, sp, #HEAD_KEPT * 4
        add     x17, sp, #(HEAD_KEPT - 1) * 4
        dup     v1.4s, w9                       // the least of those kept
        mov     x10, #0
2:      add     x16, x11, x10, lsl #2           // four at a time: is any more than it?
        ldr     q0, [x16]
        fcmgt   v2.4s, v0.4s, v1.4s
        umaxv   s2, v2.4s
        fmov    w12, s2
        cbz     w12, 7f
        mov     x12, x10
3:      ldr     s0, [x11, x12, lsl #2]
        ldr     s3, [x17]
        fcmp    s0, s3
        b.le    6f
        mov     x13, #HEAD_KEPT - 1
4:      cbz     x13, 5f
        sub     x14, x13, #1
        ldr     s3, [sp, x14, lsl #2]
        fcmp    s3, s0
        b.ge    5f
        str     s3, [sp, x13, lsl #2]
        ldr     w16, [x15, x14, lsl #2]
        str     w16, [x15, x13, lsl #2]
        mov     x13, x14
        b       4b
5:      str     s0, [sp, x13, lsl #2]
        str     w12, [x15, x13, lsl #2]
        ld1r    {v1.4s}, [x17]
6:      add     x12, x12, #1
        tst     x12, #3
        b.ne    3b
7:      add     x10, x10, #4
        cmp     x10, #HEAD_ROWS
        b.lo    2b
        ldr     x9, [x19, #CTX_HEAD]            // a place's token: the file's list, which is
        sub     x9, x9, #HEAD_ROWS * 4          // before the vectors
        ldr     x11, [x19, #CTX_HK]
        mov     x10, #0
8:      ldr     w12, [x15, x10, lsl #2]
        ldr     w12, [x9, x12, lsl #2]
        add     x13, x11, x10, lsl #2
        str     w12, [x13, #HK_TOK]
        add     x10, x10, #1
        cmp     x10, #HEAD_KEPT
        b.lo    8b
        add     sp, sp, #HEAD_KEPT * 8
        ret

// r_slot: one of the tokens read, x20 which: its logit = its row of the
// output layer, as floats (emb_row, on this core's stack), times out. each's
// routine, with the pool's rows the tokens: a core's copy of the context has
// its row buffers moved on, so out is taken from the context itself.
r_slot: mov     x28, x30
        ldr     x9, [x19, #CTX_HK]
        add     x9, x9, x20, lsl #2
        ldr     w0, [x9, #HK_TOK]
        add     x9, x25, x25, lsr #4
        add     x9, x9, x25, lsr #7
        ldr     x10, [x19, #CTX_EMB]
        madd    x0, x0, x9, x10
        sub     sp, sp, x25, lsl #2
        mov     x1, sp
        mov     x2, x25
        bl      emb_row
        mov     x0, sp
        adrl    x9, g_ctx
        ldr     x1, [x9, #CTX_XB]
        bl      h_dot
        add     sp, sp, x25, lsl #2
        ldr     x9, [x19, #CTX_HK]
        add     x9, x9, x20, lsl #2
        str     s0, [x9, #HK_VAL]
        ret     x28

// h_dot: s0 = the vectors at x0 and x1 multiplied, dim long: sixteen values a
// step into four sums of four lanes, each step fused; the four sums added in
// pairs, then the lanes in pairs. Uses x9, v0-v7, v16-v19.
h_dot:  movi    v0.2d, #0
        movi    v1.2d, #0
        movi    v2.2d, #0
        movi    v3.2d, #0
        mov     x9, x25
1:      ldp     q4, q5, [x0], #32
        ldp     q6, q7, [x0], #32
        ldp     q16, q17, [x1], #32
        ldp     q18, q19, [x1], #32
        fmla    v0.4s, v4.4s, v16.4s
        fmla    v1.4s, v5.4s, v17.4s
        fmla    v2.4s, v6.4s, v18.4s
        fmla    v3.4s, v7.4s, v19.4s
        subs    x9, x9, #16
        b.ne    1b
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v0.4s, v0.4s, v2.4s
        faddp   v0.4s, v0.4s, v0.4s
        faddp   s0, v0.2s
        ret

// taps: after layer TAP_A or TAP_B, the stream as it is, for the head, where
// the pass's rows keep theirs in CTX_TAPS. Of every row of a decoded token's
// pass (want_logits 4), since which row the last pick is of is known after;
// of any other pass that logits are wanted of, its last row's alone, which is
// the row they are of: a prompt's other rows are never guessed from.
taps:   ldr     x9, [x29, #F_WANT]
        cbz     x9, 3f
        ldr     x10, [x19, #CTX_TAPS]
        add     x11, x10, x25, lsl #2
        cmp     x22, #TAP_B
        csel    x10, x11, x10, eq
        ldr     x11, [x19, #CTX_X]
        ldr     x12, [x19, #CTX_ROW]
        mov     x13, x21
        tbnz    x9, #2, 1f
        sub     x14, x21, #1
        madd    x11, x12, x14, x11
        mul     x14, x14, x25
        add     x10, x10, x14, lsl #3
        mov     x13, #1
1:      mov     x14, x25
        mov     x15, x11
        mov     x16, x10
2:      ldp     q0, q1, [x15], #32
        stp     q0, q1, [x16], #32
        subs    x14, x14, #8
        b.ne    2b
        add     x11, x11, x12
        add     x10, x10, x25, lsl #3
        subs    x13, x13, #1
        b.ne    1b
3:      ret
        .endif

        .ifdef  OUT_ROWS
// outs: a decoded token's pass of x21 rows, every row through the last layer.
// Each row's final norm, where it lies, and its part of the output layer's
// first stage (head2_prep); then that stage for all of them in one read of
// the coarse copy, each row's limits in its own place of CTX_LOG0. A row
// whose pick is wanted has only the second stage left (row_logits): a pick
// that agrees to a guess had the whole read again before. Uses x27, x28.
outs:   mov     x28, x30
        mov     x27, #0
1:      ldr     x0, [x19, #CTX_X]
        mov     x1, x0
        ldr     x2, [x19, #CTX_FINAL_NORM]
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ldr     x0, [x19, #CTX_X]
        mov     x1, x25
        bl      out_quant
        mov     x0, x27
        bl      head2_prep
        ldr     x0, [x19, #CTX_ROW]
        bl      shift
        add     x27, x27, #1
        cmp     x27, x21
        b.lo    1b
        ldr     x0, [x19, #CTX_ROW]
        mneg    x0, x0, x21
        bl      shift
        str     x21, [x19, #CTX_OUTN]
        ldr     x0, [x19, #CTX_LOG0]
        mov     x30, x28
        b       par_head2a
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
        .ifdef  LFM3_MTP
        cmp     x21, #KEEP
        b.hi    7f
        sub     sp, sp, #MM_DEEP
        bl      par_gu
        add     sp, sp, #MM_DEEP
        b       9f
        .endif
7:      bl      par_gu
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
        .ifdef  LFM3_MTP
        cmp     x21, #KEEP
        b.hi    8f
        sub     sp, sp, #MM_DEEP
        bl      par_matmul4
        add     sp, sp, #MM_DEEP
        b       9f
        .endif
8:      bl      par_matmul4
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
// Where a pass's rows share a read of the output layer (OUT_ROWS) the context
// is two words longer and the frame 64 bytes more, not 16: its foot, the copy
// and the routines' stack under it keep their place in a line of 64 bytes,
// where a prompt's rows were timed.
// ----------------------------------------------------------------------------
        .ifdef  OUT_ROWS
        .equ    EACH_FRAME, 112 + ((CTX_SIZE - 16 + 15) & ~15) + 64
        .else
        .equ    EACH_FRAME, 112 + ((CTX_SIZE + 15) & ~15)
        .endif
fn each_range
        sub     sp, sp, #EACH_FRAME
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
        add     sp, sp, #EACH_FRAME
        ret

        .section .rodata
        .balign 4
k_magic:        .word   ASMBIN_MAGIC
        .ifdef  LFM3_MTP
k_head:         .word   HEAD_ROWS, HEAD_RANK, HEAD_FFN, HEAD_MID, TAP_A, TAP_B, 7, GUESSES
k_class:        .byte   0, 1, 2, 3, 4, 5, 5, 5, 6       // of a run's length
        .endif

        .bss
        .balign 64
        .global g_ctx
g_ctx:  .space  CTX_SIZE
        .ifdef  LFM3_MTP
        .balign 64
g_fr:   .space  F_SIZE                          // forward_n's fields, from F_TOKENS on
        .endif
