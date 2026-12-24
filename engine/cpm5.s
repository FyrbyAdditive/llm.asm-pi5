// ============================================================================
// engine/cpm5.s -- MiniCPM5's forward pass on an .asmbin v8 model. Only in the
// images for MiniCPM5-1B and MiniCPM5-2B (MODEL=cpm5-1b, cpm5-2b;
// docs/DESIGN.md, D27), in the place of engine/lfm3.s, with the same exports.
// Assembled with Q3_4B as well (MODEL=4b; D30) it is Qwen3-4B's on an .asmbin
// v11 model, the same pass but for what "Qwen3-4B" says below.
//
// Exported (AAPCS64):
//   u64  model_init(const void *model, u64 bytes, u64 max_seq)
//   void forward(u64 token, u64 pos, u64 want_logits)
//   u64  forward_n(const u32 *tokens, u64 n, u64 pos, u64 want_logits, u64 done)
//   void row_logits(u64 row, u64 want_logits)
//   void each_range(const u64 *regs, void (*routine)(void), u64, u64 r0, u64 r1)
//   g_ctx
//                  each as engine/lfm3.s's, argument for argument
//
// Imports: arena_alloc, par_matmul4, par_gu, par_attn, par_rows, par_silu;
// from the engine rmsnorm (lfm3x.s), emb_row4, rope_pairs (cpm5mm.s),
// vec_add. Qwen3-4B: emb_row6 (cpm5mm.s) and rope_apply (lfm3x.s) for those
// two, and with RAM8 g_arena, for where the arena is.
//
// The output layer is every row for every token. The other images find a
// greedy pick's largest logit in two stages (engine/head2.s), a coarse copy
// of the rows first; for this model that copy's limits are as wide as its
// logits are spread, 25,000 to 90,000 of the 130,560 rows were done again
// each token, and a reply is written at 24.89 tok/s without it, 21.41 with
// (docs/RPI5.md, 21 Dec 2026). So these images have none of it.
//
// A layer is attention and then a feed-forward block, each added to the
// stream:
//   xb = rmsnorm(x, norm 0)
//   q|k = W_qk xb          v = W_v xb
//   rotate q and k by position; append k, v to the cache
//   att = attention over the cache      x += W_o att
//   xb = rmsnorm(x, norm 1)
//   gate|up = W_gu xb                   x += W_down (silu(gate) * up)
// The rotations are the file's: a position's cosines and sines
// (tools/cpm5_export.py).
//
// A layer in the file starts on a 64-byte boundary with a u32, bit 0 set if
// v's rows are 6-bit and bit 1 if down's are, and 60 bytes of zeros; then the
// two norm vectors [dim]; then, each on a 64-byte boundary, its five matrices
// in the order they are used (engine/cpm5mm.s has the rows). The layers are
// not of one size: the cursor that walks a layer's matrices ends at the next
// layer.
//
// The cache is [layer][kv head][position][head_dim] half-precision floats, K
// and V apart. A kv head has eight query heads, which attention takes four at
// a time (engine/lfm3x.s).
//
// Qwen3-4B: each head of q and of k is normed before it is rotated, by two
// vectors of a head's size that follow the layer's two norms in the file; the
// rotation turns a head's two halves against each other, as LFM3's does; a
// kv head has four query heads; and the embedding is the output layer, whose
// 6-bit row is made floats for a token.
// Its image for the Pi 5 with 8 GB (RAM8; D30) takes Qwen3.5's rule for where
// a pass's buffers lie (engine/q35.s, which see): SPLIT of the BATCH rows
// below a line of RAM's addresses, every 1 GiB on that board, and the others
// above it. Qwen3.5-4B, on these kernels and with its file and one copy laid
// as this model's, reads a prompt 3.7% faster for it on that board and
// decodes 1.5% faster (docs/RPI5.md, 23 Dec 2026); this model there, 3.7% of
// a prompt and a reply level (the same day). It is not in the 16 GB board's
// image, whose constants are to be timed there.
//
// llama.cpp is given a prompt in one call, and how it sums a token's
// attention and a 6-bit row goes by the call's size and the token's place in
// it (engine/lfm3x.s, engine/cpm5mm.s): CTX_TURN_I and CTX_TURN_N say them,
// and a pass that is not a turn's last has a multiple of four tokens, so that
// llama.cpp's fours are this engine's.
//
// Origin: the frame is engine/lfm3.s's, which see. The model is OpenBMB's
// MiniCPM5; its arithmetic is llama.cpp's on the vendor's file, operation for
// operation (docs/DESIGN.md, D27), and the files named above say what was
// rewritten from where. See NOTICE.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "engine/constants.inc"

        .ifdef  Q3_4B
        .ifdef  RAM8
        .equ    SPLIT, 20
        .equ    LINE, 0x3fffffff
        .endif
        .endif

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
        cmp     w9, w10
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
        .ifdef  Q3_4B
        cmp     x9, x10, lsl #2                 // (Qwen3-4B: four)
        .else
        cmp     x9, x10, lsl #3                 // eight query heads to a kv head
        .endif
        b.ne    9f
        ldr     x11, [x20, #CTX_HEAD_DIM]
        mul     x9, x9, x11
        mul     x10, x10, x11
        stp     x9, x10, [x20, #CTX_Q_DIM]
        ldp     w9, w10, [x19, #HDR_EOS_1]
        stp     x9, x10, [x20, #CTX_EOS_1]
        ldr     x9, [x19, #HDR_RMS_EPS]         // eps and theta together
        str     x9, [x20, #CTX_RMS_EPS]
        mov     x9, #1 << 40                    // attention is over every position
        str     x9, [x20, #CTX_WIN]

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
        ldp     x9, x10, [x19, #HDR_OFF_EMBED]  // the output layer's rows, the layers
        add     x9, x9, x19
        add     x10, x10, x19
        stp     x9, x10, [x20, #CTX_EMB]
        ldr     x9, [x19, #HDR_OFF_FINAL_NORM]
        add     x9, x9, x19
        str     x9, [x20, #CTX_FINAL_NORM]
        .ifndef Q3_4B                           // (Qwen3-4B's are the output layer's)
        ldr     x9, [x19, #HDR_OFF_LM_HEAD]     // the embedding's rows
        add     x9, x9, x19
        str     x9, [x20, #CTX_TOK_EMB]
        .endif
        ldr     x9, [x19, #HDR_OFF_ROT]         // each position's rotations
        add     x9, x9, x19
        str     x9, [x20, #CTX_COS]

        // Buffers, in the order of the CTX_ slots. x22 walks the slots. First
        // one token's nine, as offsets into its row, x23 the row's size so far.
        add     x22, x20, #CTX_X
        mov     x23, #0
        ldr     x19, [x20, #CTX_DIM]
        lsl     x0, x19, #2
        bl      carve                           // x
        lsl     x0, x19, #2
        bl      carve                           // xb
        ldp     x9, x10, [x20, #CTX_Q_DIM]
        add     x0, x9, x10, lsl #1
        lsl     x0, x0, #2
        bl      carve                           // q, with k and v behind it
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
        .ifdef  SPLIT                           // point into the first. (Qwen3-4B
        adrl    x9, g_arena                     // with RAM8: SPLIT of the rows lie
        ldp     x10, x11, [x9]                  // below a line of RAM's addresses
        mov     x12, #SPLIT                     // and the rest above it, where the
        mul     x14, x12, x23                   // arena has a line with 512 MiB
        add     x12, x10, x14                   // after it: engine/q35.s's rule)
        mov     x13, #LINE
        add     x12, x12, x13
        bic     x12, x12, x13
        mov     x13, #0x20000000
        add     x13, x12, x13
        cmp     x13, x11
        b.hi    20f
        sub     x12, x12, x14
        sub     x0, x12, x10                    // (whole pages: the buffers' place
        and     x0, x0, #~4095                  // in a page stays)
        bl      arena_alloc
20:
        .endif
        mov     x9, #BATCH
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
// u64 forward_n(const u32 *tokens, u64 n, u64 pos, u64 want_logits, u64 done)
// As engine/lfm3.s's: each matrix is read once for the whole batch, and
// everything else is done a token at a time on that token's own row of
// buffers. The last layer keeps its k and v for every row; of the rest of it
// only the logits are ever read, so only the row they come from goes on from
// there, and none when no logits are wanted. Unless want_logits is 4: then
// every row goes on, and row_logits does the tail for one of them at a time
// (want_logits bit 3 here).
// x19 ctx, x20 position of the row in hand, x21 rows, x22 layer, x23 the
// layer's norms, x24 cursor through its matrices, x25 dim, x26 bytes in a
// head, x29 frame: the tokens at F_TOKENS, want_logits at F_WANT, the rows
// taken at F_ROWS, the layer's flags at F_KIND.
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
        add     x9, x4, x1                      // the turn: where this pass is in it,
        tst     x3, #4                          // and its tokens; a decoded token and
        csel    x9, x9, xzr, eq                 // its guesses are each alone
        stp     x4, x9, [x19, #CTX_TURN_I]
        add     x9, x1, #BATCH - 1              // the passes left, and an even
        mov     x10, #BATCH                     // share of the tokens for this one,
        udiv    x9, x9, x10                     // up to a multiple of four: a pass
        add     x21, x1, x9                     // of a few tokens costs a read of
        sub     x21, x21, #1                    // all the weights
        udiv    x21, x21, x9
        add     x21, x21, #3
        and     x21, x21, #~3
        cmp     x21, x1
        csel    x21, x21, x1, lo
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
        ldr     w9, [x24]                       // the layer: its flags, its norms,
        str     x9, [x29, #F_KIND]              // its matrices
        add     x23, x24, #64
        add     x24, x23, x25, lsl #3
        .ifdef  Q3_4B
        add     x24, x24, x26, lsl #1           // (and a head's two)
        .endif
        add     x24, x24, #63
        and     x24, x24, #~63
        adr     x9, r_norm_in
        bl      each

        ldr     x1, [x19, #CTX_XB]              // q|k = W xb
        ldr     x2, [x19, #CTX_Q]
        ldp     x3, x9, [x19, #CTX_Q_DIM]
        add     x3, x3, x9
        mov     x4, x25
        mov     x5, #0
        bl      matmul
        ldr     x1, [x19, #CTX_XB]              // v = W xb, the vectors as they
        ldr     x2, [x19, #CTX_V]               // were quantised for q|k
        ldr     x3, [x19, #CTX_KV_DIM]
        mov     x4, x25
        ldr     x5, [x29, #F_KIND]
        ubfiz   x5, x5, #2, #1
        orr     x5, x5, #8
        bl      matmul
        adr     x9, r_qk
        bl      each
        bl      kept
        cbz     x0, 5f
        bl      kv_layer
        mov     x0, x27
        mov     x1, x20
        ldr     x2, [x19, #CTX_N_HEADS]
        lsr     x2, x2, #2
        mov     x3, x21
        bl      par_attn

        ldr     x1, [x19, #CTX_ATT_OUT]         // xb = W att_out
        ldr     x2, [x19, #CTX_XB]
        mov     x3, x25
        ldr     x4, [x19, #CTX_Q_DIM]
        mov     x5, #0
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
        ldr     x5, [x29, #F_KIND]
        ubfx    x5, x5, #1, #1
        lsl     x5, x5, #2
        bl      matmul
        adr     x9, r_add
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
        ldr     x0, [x19, #CTX_EMB]             // every row, also when only the
        ldr     x1, [x19, #CTX_X]               // largest is wanted (the header):
        ldr     x2, [x19, #CTX_LOGITS]          // 6-bit rows as a layer's
        ldr     x3, [x19, #CTX_VOCAB]
        orr     x4, x25, #4
        mov     x5, #1
        bl      par_matmul4
        ldr     x9, [x29, #F_ROWS]              // back to the first row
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
// x20 at it, x21 1, and its place in the turn.
last:   ldr     x0, [x19, #CTX_ROW]
        sub     x9, x21, #1
        add     x20, x20, x9
        ldr     x10, [x19, #CTX_TURN_I]
        add     x10, x10, x9
        str     x10, [x19, #CTX_TURN_I]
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
        lsr     x9, x25, #1                     // 144 bytes for each 256 weights
        add     x9, x9, x25, lsr #4
        .ifdef  Q3_4B
        add     x9, x9, x25, lsr #2             // (Qwen3-4B: a 6-bit row of the
        add     x9, x9, x25, lsr #7             // output layer, 210)
        ldr     x10, [x19, #CTX_EMB]
        .else
        ldr     x10, [x19, #CTX_TOK_EMB]
        .endif
        madd    x0, x0, x9, x10
        ldr     x1, [x19, #CTX_X]
        mov     x2, x25
        .ifdef  Q3_4B
        b       emb_row6
        .else
        b       emb_row4
        .endif

// r_norm_in: xb = rmsnorm(x) with the layer's first norm.
r_norm_in:
        mov     x2, x23
        // falls through
// norm_x: xb = rmsnorm(x, weights x2).
norm_x: ldp     x1, x0, [x19, #CTX_X]
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        b       rmsnorm

// r_mid: x += xb, and then xb = rmsnorm(x) with the layer's second norm.
r_mid:  mov     x28, x30
        bl      r_add
        mov     x30, x28
        add     x2, x23, x25, lsl #2
        b       norm_x

// r_add: x += xb.
r_add:  ldp     x0, x1, [x19, #CTX_X]
        mov     x2, x25
        b       vec_add

// r_qk: rotate q and k by the position, and append k and v to the cache.
r_qk:   push2   x29, x30
        .ifdef  Q3_4B
        ldr     x27, [x19, #CTX_Q]              // Qwen3-4B: each head of q normed
        mov     x28, #0                         // by the layer's third vector, and
1:      mov     x0, x27                         // of k by its fourth
        mov     x1, x27
        ldr     x9, [x19, #CTX_N_HEADS]
        add     x2, x23, x25, lsl #3
        cmp     x28, x9
        add     x10, x2, x26
        csel    x2, x2, x10, lo
        lsr     x3, x26, #2
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x27, x27, x26
        add     x28, x28, #1
        ldp     x9, x10, [x19, #CTX_N_HEADS]
        add     x9, x9, x10
        cmp     x28, x9
        b.lo    1b
        .endif
        ldr     x0, [x19, #CTX_Q]               // q and k are adjacent
        ldr     x1, [x19, #CTX_COS]
        madd    x1, x20, x26, x1                // a position's cosines, then sines
        add     x2, x1, x26, lsr #1
        ldp     x3, x9, [x19, #CTX_N_HEADS]
        add     x3, x3, x9
        .ifdef  Q3_4B
        lsr     x4, x26, #2
        bl      rope_apply
        .else
        bl      rope_pairs
        .endif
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

// kv_layer: x27 = this layer's part of the cache, x9 = max_seq.
kv_layer:
        ldr     x9, [x19, #CTX_MAX_SEQ]
        ldr     x10, [x19, #CTX_KV_DIM]
        mul     x27, x22, x9
        mul     x27, x27, x10
        lsl     x27, x27, #1
        ret

// gu: matmul for the feed-forward's first matrix, 2 x3 rows, and then
// gate = silu(gate) * up. A batch's is one job, in which a core does both to
// its own rows (smp.s, par_gu). A decoded token alone waits for memory: its
// matmul is as any other and its activation is shared out after.
gu:     push2   x29, x30
        cmp     x21, #1
        b.ne    1f
        lsl     x3, x3, #1
        mov     x5, #0
        bl      matmul
        ldp     x0, x1, [x19, #CTX_GATE]
        ldr     x2, [x19, #CTX_HIDDEN]
        pop2    x29, x30
        b       par_silu
1:      mov     x0, x24
        lsr     x9, x4, #1
        add     x9, x9, x4, lsr #4
        mul     x27, x3, x9
        lsl     x27, x27, #1
        mov     x5, x21
        ldr     x6, [x19, #CTX_ROW]
        bl      par_gu
        b       9f

// matmul: for every row, out x2 = W x1 (both the first row's), W the M x K
// matrix (x3, x4) at the cursor x24, which moves on to the next matrix.
// x5: 4 if its rows are 6-bit, and 8 more if the vectors lie quantised
// already, as the matmul before left them. Uses x27.
matmul: push2   x29, x30
        mov     x0, x24
        lsr     x9, x4, #1                      // a row's bytes: K/2 + K/16, or
        add     x9, x9, x4, lsr #4              // 3K/4 + K/16 + K/128
        tbz     x5, #2, 1f
        add     x9, x9, x4, lsr #2
        add     x9, x9, x4, lsr #7
1:      mul     x27, x3, x9
        orr     x4, x4, x5
        mov     x5, x21
        ldr     x6, [x19, #CTX_ROW]
        bl      par_matmul4
9:      add     x24, x24, x27
        add     x24, x24, #63
        and     x24, x24, #~63
        pop2    x29, x30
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
