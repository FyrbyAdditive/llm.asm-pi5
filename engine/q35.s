// ============================================================================
// engine/q35.s -- Qwen3.5's forward pass on an .asmbin v9 model. Only in the
// images for Qwen3.5-0.8B, -2B and -4B (MODEL=q35-0.8b, q35-2b, q35-4b;
// docs/DESIGN.md, D28), in the place of engine/cpm5.s, with the same exports.
//
// Exported (AAPCS64):
//   u64  model_init(const void *model, u64 bytes, u64 max_seq)
//   void forward(u64 token, u64 pos, u64 want_logits)
//   u64  forward_n(const u32 *tokens, u64 n, u64 pos, u64 want_logits, u64 done)
//   void row_logits(u64 row, u64 want_logits)
//   void each_range(const u64 *regs, void (*routine)(void), u64, u64 r0, u64 r1)
//   void gdn_range(const u64 *regs, u64, u64, u64 h0, u64 h1)
//   g_ctx
//                  the first five as engine/cpm5.s's, argument for argument
//
// Imports: arena_alloc, par_matmul4, par_gu, par_attn, par_rows, par_gdn,
// par_silu; from the engine rmsnorm, silu_mul (lfm3x.s), emb_row6
// (cpm5mm.s), gdn, conv4, silu_n, l2n, q8_rows, soft_eg, sigm, gate_mul,
// rope32 (q35x.s), vec_add.
// For a file with the head (MODEL=q35-2b-mtp, q35-4b-mtp; D29) besides:
//   u64  head_n(u64 pos, u64 n, u64 flags)
//   void eh_range(const u64 *regs, u64, u64, u64 r0, u64 r1)
// and it imports par_eh, argmax, f32_rows, q8v and q8_dots, not q8_rows.
// For the file of 8-bit rows (MODEL=q35-0.8b-q8; D32, .asmbin v12) every
// matrix is a matmul of one kind of row, beta|alpha too, and the embedding's
// row is emb_row8's (q35q8.s): no emb_row6 and no q8_rows. That file with
// the head (MODEL=q35-0.8b-mtp-q8, .asmbin v14) is both: head_n, par_gl and
// argmax as the other files with the head, and of the rest none, since the
// head's first matrix is a matmul of the same rows too (eh).
//
// Three layers of four are recurrent (a Gated DeltaNet) and the fourth is
// attention; each is followed by a feed-forward block, and both are added to
// the stream:
//   xb = rmsnorm(x, norm 0)
//   recurrent:  c = W_qkv xb     z = W_z xb     beta|alpha = W_ba xb
//               c = silu(the convolution over c and the three positions before)
//               q | k | v = c, q and k each head to unit length
//               out = the state through the token (engine/q35x.s, gdn), a
//                     value head at a time, with beta and exp(softplus(alpha
//                     + dt) a) of its head
//               x += W_out (silu(z) * rmsnorm(out, a head at a time))
//   attention:  q|gate|k = W xb      v = W_v xb
//               q and k each head rmsnorm'd, then rotated by position; k and
//               v appended to the cache
//               x += W_o (attention * sigmoid(gate))
//   xb = rmsnorm(x, norm 1)
//   gate|up = W_gu xb                x += W_down (silu(gate) * up)
// The rotations are the file's: a position's cosines and sines
// (tools/q35_export.py).
//
// A layer in the file starts on a 64-byte boundary with a u32, bit 0 set if
// v's rows are 6-bit, bit 1 if down's are and bit 2 for a recurrent layer,
// and 60 bytes of zeros; then the two norm vectors [dim]; then for attention
// the q and k norms [256], and for a recurrent layer its out norm [128], a
// and dt [value heads] and the convolution's taps [4][channels]; then, each
// on a 64-byte boundary, its matrices in the order they are used
// (engine/cpm5mm.s and engine/q35x.s have the rows). The layers are not of
// one size: the cursor that walks a layer's matrices ends at the next layer.
//
// The cache is [attention layer][kv head][position][256] half-precision
// floats, K and V apart. A kv head has four query heads (engine/lfm3x.s).
//
// A recurrent layer's state is [value head][128][128] floats, and there are
// two of each: the state in hand, and the state where the turn began, for a
// prompt that is stopped leaves the turn as if never begun. CTX_S has which
// buffer the turn's start is (bit 0) and whether the last pass was a decoded
// token's (bit 8), CTX_S_POS0 and CTX_S_N the pass, and CTX_S_TPOS the
// turn's first position. generate (kernel.s) takes a decoded token's pass
// with guessed tokens after it and goes on from whichever row the picks
// agree to. So of that pass only the token's own row goes to the state in
// hand: a guess's rows go through a state of the core's own (CTX_SSCR),
// which is not kept, and what the state took of each guess is (CTX_SV: its
// q, k and v, its beta and its decay). The next pass does the guesses that
// stood again from those, before its own rows. A pass begins from the state
// in hand if the last pass was a decoded token's and had the row before its
// position, or was a prompt's and ended there; from nothing at position 0;
// and otherwise from the turn's start. A turn begins at a pass that is not a
// decoded token's and has none of the turn done: the state in hand is then
// its start, and the other buffer is written. No state is copied: a row
// reads one buffer and writes the other, or the same one, a head's 64 KiB at
// a time in its core's cache.
// The convolution's inputs are kept by position, eight of them
// ([recurrent layer][position & 7][channels]); the three before a turn's
// first position are saved when it begins and put back when it begins again.
//
// llama.cpp is given a prompt in one call, and how it sums a token's
// attention, a 6-bit row and an 8-bit row goes by the call's size and the
// token's place in it (engine/lfm3x.s, engine/cpm5mm.s, engine/q35x.s):
// CTX_TURN_I and CTX_TURN_N say them, and a pass that is not a turn's last
// has a multiple of four tokens, so that llama.cpp's fours are this engine's.
//
// The head (D29; a file with it is .asmbin v10) is one more layer of
// attention, after the trunk's in the file behind three norms [dim] and a
// matrix of 8-bit rows [dim][2 dim], and with a part of the cache of its own.
// It guesses the tokens after a decoded one, which generate (kernel.s) sends
// through the trunk with it, in the place of the two it otherwise finds in
// the conversation; a guess is only ever a token to try, so the reply is the
// same tokens with any head. At position p its row is
//   x = eh_proj (rmsnorm(embedding of p's token, enorm) |
//                rmsnorm(the trunk's stream after its final norm at p - 1, hnorm))
// through the layer; the last row's rmsnorm(x, shared_head_norm) through the
// output layer is the guess for p + 1, and stands for the trunk's stream in
// the row after, for p + 2. Every position's keys and values are made from
// the trunk's own stream: a pass that is not a decoded token's makes its
// rows' at its end, and head_n those of the rows the picks agreed to, before
// it guesses. So in these images every row goes on through the last layer
// and the final norm, where it lies; CTX_HP keeps the newest for the row
// after it, and where the turn began for a turn that begins again. And a
// decoded token's pass takes the logits of all its rows in one read of the
// output layer, each behind a copy of its row's stream (CTX_LOG0), where the
// other images read it once for each row a pick agrees to: row_logits only
// says whose are in hand.
// A guess is the largest of fewer logits than a pick: the output layer's
// first GUESS_ROWS rows, and of the rows after them those whose tokens are
// of a script the conversation has (gscan, gclass: CTX_GLIST, through
// par_gl). And it is sent only where it leads the second largest by 1.25,
// or 0.5 for a guess after the first; a pass's guesses end at the first that
// does not, GUESSES at most.
//
// Origin: the frame is engine/cpm5.s's, which is engine/lfm3.s's. The model
// is Alibaba's Qwen3.5; its arithmetic is llama.cpp's on unsloth's file,
// operation for operation (docs/DESIGN.md, D28): the graph from llama.cpp
// (MIT) src/models/qwen35.cpp and src/models/delta-net-base.cpp, and the
// files named above say what was rewritten from where; the head's graph from
// qwen35.cpp's graph_mtp, and when its rows are made from
// common/speculative.cpp. See NOTICE.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "engine/constants.inc"

// SPLIT of a pass's BATCH rows of buffers lie below a line of RAM's addresses
// and the others above it. The lines are the ones within which two streams
// of weights hold each other up (board.inc): every 2 GiB on the Pi 5 with
// 16 GB, every 1 GiB on the one with 8 GB. With every row on one side of a
// line the 0.8B reads a 711-token prompt at 188.4 tok/s and decodes at 19.25,
// with 20 or 24 of the 48 below it at 208.7 and 210.6 and 19.6; 34 tokens:
// 163.2, 179.2 and 178.6 (docs/RPI5.md, 23 Dec 2026, on the 16 GB board).
        .equ    SPLIT, 20
        .ifdef  RAM8
        .equ    LINE, 0x3fffffff
        .else
        .equ    LINE, 0x7fffffff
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
        cmp     x9, x10, lsl #2                 // four query heads to a kv head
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
        ldp     w9, w10, [x19, #HDR_SSM]        // the recurrent layers' value heads
        stp     x9, x10, [x20, #CTX_SSM_H]      // and key heads; channels and the
        add     x11, x9, x10, lsl #1            // values' width from them
        lsl     x11, x11, #7
        lsl     x12, x9, #7
        stp     x11, x12, [x20, #CTX_CHAN]
        ldr     x9, [x20, #CTX_N_LAYERS]        // and how many they are
        sub     x9, x9, x9, lsr #2
        str     x9, [x20, #CTX_RLN]

        ldr     x9, [x19, #HDR_OFF_TOKENIZER]
        add     x9, x9, x19
        add     x11, x20, #CTX_B2T
        mov     x12, #0
3:      ldr     x10, [x9, x12, lsl #3]          // the tokenizer's tables: four as
        add     x10, x10, x9                    // Qwen3's, and the classes
        str     x10, [x11, x12, lsl #3]
        add     x12, x12, #1
        cmp     x12, #4
        b.lo    3b
        ldr     x10, [x9, #TOKH_CLS]
        add     x10, x10, x9
        str     x10, [x20, #CTX_CLS]
        ldp     x9, x10, [x19, #HDR_OFF_EMBED]  // the output layer's rows, which the
        add     x9, x9, x19                     // embedding's are too; the layers
        add     x10, x10, x19
        stp     x9, x10, [x20, #CTX_EMB]
        ldr     x9, [x19, #HDR_OFF_FINAL_NORM]
        add     x9, x9, x19
        str     x9, [x20, #CTX_FINAL_NORM]
        ldr     x9, [x19, #HDR_OFF_ROT]         // each position's rotations
        add     x9, x9, x19
        str     x9, [x20, #CTX_COS]
        .ifdef  Q35_MTP
        ldr     w9, [x19, #HDR_OFF_HEAD]        // the head
        add     x9, x19, x9, lsl #6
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
        ldp     x9, x10, [x20, #CTX_Q_DIM]      // q, its gate, k and v, or a
        add     x0, x9, x10                     // recurrent layer's channels
        lsl     x0, x0, #1
        ldr     x11, [x20, #CTX_CHAN]
        cmp     x0, x11
        csel    x0, x0, x11, hi
        lsl     x0, x0, #2
        bl      carve
        ldp     x9, x10, [x20, #CTX_Q_DIM]
        add     x0, x0, x9, lsl #3
        add     x9, x0, x10, lsl #2
        stp     x0, x9, [x22], #16
        ldr     x0, [x20, #CTX_Q_DIM]           // att_out, or the state's out
        ldr     x10, [x20, #CTX_VDIM]
        cmp     x0, x10
        csel    x0, x0, x10, hi
        lsl     x0, x0, #2
        bl      carve
        ldr     x0, [x20, #CTX_CHAN]            // the convolution's out
        lsl     x0, x0, #2
        bl      carve
        ldr     x21, [x20, #CTX_MAX_SEQ]
        ldr     x19, [x20, #CTX_HIDDEN]
        lsl     x0, x19, #3
        bl      carve                           // gate, with up behind it
        add     x0, x0, x19, lsl #2
        str     x0, [x22], #8
        str     x23, [x20, #CTX_ROW]            // then BATCH rows, and the nine
        adrl    x9, g_arena                     // point into the first. SPLIT of
        ldp     x10, x11, [x9]                  // the rows lie below a line of
        mov     x12, #SPLIT                     // RAM's addresses and the rest
        mul     x14, x12, x23                   // above it, where the arena has a
        add     x12, x10, x14                   // line with 512 MiB after it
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
20:     mov     x9, #BATCH
        mul     x0, x23, x9
        bl      arena_alloc
        add     x9, x20, #CTX_X
21:     ldr     x10, [x9]
        add     x10, x10, x0
        str     x10, [x9], #8
        cmp     x9, x22
        b.lo    21b
        ldr     x19, [x20, #CTX_VOCAB]
        .ifdef  Q35_MTP
        ldr     x9, [x20, #CTX_DIM]             // logits: a decoded token's pass's
        add     x9, x9, x19                     // rows', each behind its stream
        mov     x0, #(GUESSES + 1) * 4
        mul     x0, x0, x9
        bl      alloc
        ldr     x9, [x20, #CTX_DIM]
        add     x0, x0, x9, lsl #2
        str     x0, [x22, #-8]
        str     x0, [x20, #CTX_LOG0]
        .else
        lsl     x0, x19, #2
        bl      alloc                           // logits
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
        lsr     x9, x9, #2                      // the attention layers
        .ifdef  Q35_MTP
        add     x9, x9, #1                      // (and the head)
        .endif
        ldr     x10, [x20, #CTX_KV_DIM]
        mul     x19, x9, x21
        mul     x19, x19, x10
        lsl     x19, x19, #1                    // half precision
        mov     x0, x19
        bl      alloc                           // k cache
        mov     x0, x19
        bl      alloc                           // v cache
        ldr     x9, [x20, #CTX_RLN]             // two states of every recurrent
        ldr     x10, [x20, #CTX_SSM_H]          // layer,
        mul     x0, x9, x10
        lsl     x0, x0, #17
        bl      arena_alloc
        str     x0, [x20, #CTX_STATE]
        ldp     x10, x11, [x20, #CTX_SSM_H]     // what a state takes of a guess (svp),
        add     x9, x10, x11, lsl #1
        lsl     x9, x9, #9
        add     x9, x9, x10, lsl #3
        ldr     x10, [x20, #CTX_RLN]
        mul     x0, x9, x10
        mov     x9, #KEEP - 1
        mul     x0, x0, x9
        bl      arena_alloc
        str     x0, [x20, #CTX_SV]
        ldr     x0, [x20, #CTX_SSM_H]           // and a state and an out for each core
        lsl     x0, x0, #17                     // (by its first head)
        bl      arena_alloc
        str     x0, [x20, #CTX_SSCR]
        .ifdef  Q35_MTP
        ldr     x0, [x20, #CTX_VOCAB]
        lsl     x0, x0, #2
        bl      arena_alloc
        str     x0, [x20, #CTX_GLIST]
        .endif
        ldr     x9, [x20, #CTX_RLN]             // eight positions' inputs to its
        ldr     x10, [x20, #CTX_CHAN]           // convolution,
        mul     x19, x9, x10
        lsl     x0, x19, #5
        bl      arena_alloc
        str     x0, [x20, #CTX_SRING]
        add     x0, x19, x19, lsl #1            // and the three kept for a turn
        lsl     x0, x0, #2
        bl      arena_alloc
        str     x0, [x20, #CTX_CSAVE]
        .ifdef  Q35_MTP
        ldr     x0, [x20, #CTX_DIM]
        lsl     x0, x0, #3
        bl      arena_alloc
        str     x0, [x20, #CTX_HP]
        .endif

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
// As engine/cpm5.s's: each matrix is read once for the whole batch, and
// everything else is done a token at a time on that token's own row of
// buffers, but a recurrent layer's state, which is done a head at a time
// through the batch's tokens in turn. The last layer, which is attention,
// keeps its k and v for every row; of the rest of it only the logits are
// ever read, so only the row they come from goes on from there, and none
// when no logits are wanted. Unless want_logits is 4: then every row goes
// on, and row_logits does the tail for one of them at a time (want_logits
// bit 3 here).
// x19 ctx, x20 position of the row in hand, x21 rows, x22 layer, x23 the
// layer's norms, x24 cursor through its matrices, x25 dim, x26 bytes in a
// head, x29 frame: the tokens at F_TOKENS, want_logits at F_WANT, the rows
// taken at F_ROWS, the layer's flags at F_KIND, and the rest below.
// ----------------------------------------------------------------------------
        .equ    F_TOKENS, 96                    // less 4 pos: indexed by position
        .equ    F_WANT, 104
        .equ    F_ROWS, 112
        .equ    F_KIND, 120
        .equ    F_FUSE, 128                     // the position from which llama.cpp takes a
                                                // token alone: its 8-bit rows' sums fused
        .equ    F_POS0, 136                     // the pass's first position
        .equ    F_SIN, 144                      // the state's buffer the pass begins from,
        .equ    F_SF, 152                       // and a byte each the three it writes
        .equ    F_LW, 160                       // the layer's vectors after its two norms
        .equ    F_BA, 168                       // a recurrent layer's 8-bit rows
        .ifdef  Q35_MTP
        .equ    NOPASS, 16
        .else
        .equ    NOPASS, 8
        .endif
        .ifdef  Q35_MTP
        .equ    F_SHIFT, 176                    // how far the row buffers are from the first row
        .equ    F_HP0, 184                      // the head: the position whose row takes the
        .equ    F_HPTR, 192                     // stream before it from here, not the row before
        .equ    F_G, 200                        // guesses to come
        .equ    F_SIZE, 208
        .else
        .equ    F_SIZE, 176
        .endif

        .ifdef  Q35_MTP
// ----------------------------------------------------------------------------
// u64 head_n(u64 pos, u64 n, u64 flags)
// The head's rows at positions pos to pos + n - 1, their tokens the
// history's: their keys and values, and with flags bit 0 the guesses after
// the last, GUESSES or as many as the context has room for, to the history
// after it; returns how many. Bit 1: the rows' streams are the last pass's
// rows', from its first; without it there is one row and its stream is the
// kept one. Bit 2: the last of those streams is kept. (want_logits bits 8 to
// 10 in forward_n, and bit 4 for the call.)
// ----------------------------------------------------------------------------
fn head_n
        lsl     x3, x2, #8
        add     x3, x3, #4 + 16
        mov     x2, x0
        mov     x4, #0
        b       forward_n
        .endif

        .ifdef  Q35_MTP
fn row_logits                                   // (the pass left every row's: this
        adrl    x9, g_ctx                       // row's are the ones in hand)
        ldr     x10, [x9, #CTX_VOCAB]
        ldr     x11, [x9, #CTX_DIM]
        ldr     x12, [x9, #CTX_LOG0]
        add     x10, x10, x11
        lsl     x10, x10, #2
        madd    x10, x0, x10, x12
        str     x10, [x9, #CTX_LOGITS]
        ret
        .else
fn row_logits
        orr     x3, x1, #8
        add     x1, x0, #1
        // falls through: the pass skipped, the tail on that row
        .endif
fn forward_n
        stp     x29, x30, [sp, #-F_SIZE]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        .ifdef  Q35_MTP
        str     xzr, [x29, #F_SHIFT]
        .endif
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
        ldr     x0, [x19, #CTX_S_N]             // the rows it takes of the BATCH: the
        tst     x3, #NOPASS                     // last pass's, if this is none
        csel    x0, x0, x21, ne
        bl      mid
        bl      shift
        .ifdef  Q35_MTP
        tbnz    x3, #4, 60f                     // head_n: the head's rows alone
        .else
        tbnz    x3, #3, 40f                     // row_logits: no pass
        .endif
        ldp     x10, x11, [x19, #CTX_TURN_I]    // the call's fours, and where this
        and     x11, x11, #~3                   // pass's of them end
        subs    x11, x11, x10
        csel    x11, x11, xzr, hi
        add     x11, x11, x20
        stp     x11, x20, [x29, #F_FUSE]
        bl      state_in
        adr     x9, r_embed
        bl      each

        ldr     x24, [x19, #CTX_LAYERS]
        mov     x22, #0
1:      ldr     x9, [x19, #CTX_N_LAYERS]
        cmp     x22, x9
        b.hs    4f
15:     ldr     w9, [x24]                       // the layer: its flags, its norms,
        str     x9, [x29, #F_KIND]              // its other vectors, its matrices
        add     x23, x24, #64
        add     x24, x23, x25, lsl #3
        str     x24, [x29, #F_LW]
        add     x24, x24, #2048                 // (attention: two norms of 256)
        tbz     x9, #2, 11f
        ldp     x10, x11, [x19, #CTX_SSM_H]     // (recurrent: 128, two of the value
        ldr     x12, [x19, #CTX_CHAN]           // heads, four of the channels)
        add     x10, x10, x12, lsl #1
        add     x24, x24, x10, lsl #3
        sub     x24, x24, #2048 - 512
11:     add     x24, x24, #63
        and     x24, x24, #~63
        adr     x9, r_norm_in
        bl      each
        ldr     x9, [x29, #F_KIND]
        tbnz    x9, #2, 2f

        ldr     x1, [x19, #CTX_XB]              // q|gate|k = W xb
        ldr     x2, [x19, #CTX_Q]
        ldp     x3, x9, [x19, #CTX_Q_DIM]
        add     x3, x9, x3, lsl #1
        mov     x4, x25
        mov     x5, #0
        bl      matmul
        ldr     x1, [x19, #CTX_XB]              // v = W xb, the vectors as they
        ldr     x2, [x19, #CTX_V]               // were quantised for q|gate|k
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
        ldr     x2, [x19, #CTX_N_KV_HEADS]      // each token's kv heads
        mul     x2, x2, x21
        mov     x3, x21
        bl      par_attn
        .ifdef  Q35_MTP
        ldr     x9, [x19, #CTX_N_LAYERS]        // the last layer from here on: llama.cpp
        ldr     x10, [x19, #CTX_TURN_N]         // has only the call's last token in it,
        sub     x9, x9, #1                      // alone, so that token's four is not one
        cmp     x22, x9                         // of the call's fours
        ccmp    x10, #0, #4, eq
        cset    x9, ne
        sub     x10, x10, x9
        str     x10, [x19, #CTX_TURN_N]
        .endif
        adr     x9, r_gate
        bl      each
        ldr     x1, [x19, #CTX_ATT_OUT]         // xb = W att_out
        ldr     x2, [x19, #CTX_XB]
        mov     x3, x25
        ldr     x4, [x19, #CTX_Q_DIM]
        mov     x5, #0
        bl      matmul
        b       3f

2:      ldr     x1, [x19, #CTX_XB]              // the channels = W xb
        ldr     x2, [x19, #CTX_Q]
        ldr     x3, [x19, #CTX_CHAN]
        mov     x4, x25
        .ifdef  Q35_MTP
        ldr     x5, [x29, #F_KIND]              // (6-bit rows or 4-bit, by the layer)
        ubfx    x5, x5, #3, #1
        lsl     x5, x5, #2
        .else
        mov     x5, #16
        .endif
        bl      matmul
        ldr     x1, [x19, #CTX_XB]              // z = W xb, the vectors as they lie
        ldr     x2, [x19, #CTX_GATE]
        ldr     x3, [x19, #CTX_VDIM]
        mov     x4, x25
        mov     x5, #8
        bl      matmul
        .ifdef  Q35_Q8
        ldr     x1, [x19, #CTX_XB]              // beta|alpha = W xb, where up is: rows
        ldr     x2, [x19, #CTX_UP]              // as the others there
        ldr     x3, [x19, #CTX_SSM_H]
        lsl     x3, x3, #1
        mov     x4, x25
        mov     x5, #8
        bl      matmul
        .else
        str     x24, [x29, #F_BA]               // beta|alpha's rows, a row's own
        ldr     x9, [x19, #CTX_SSM_H]
        .ifdef  Q35_MTP
        mul     x9, x9, x25                     // (floats)
        add     x24, x24, x9, lsl #3
        .else
        add     x10, x25, x25, lsr #4
        mul     x9, x9, x10
        add     x24, x24, x9, lsl #1
        .endif
        add     x24, x24, #63
        and     x24, x24, #~63
        .endif
        adr     x9, r_dn1
        bl      each
        bl      ring_save
        stp     x29, x30, [sp, #-48]!           // the state, a head at a time
        stp     x20, x21, [sp, #16]
        str     x22, [sp, #32]
        mov     x0, sp
        ldr     x1, [x19, #CTX_SSM_H]
        bl      par_gdn
        ldp     x29, x30, [sp], #48
        ldr     x9, [x29, #F_WANT]              // a decoded token's guesses: what the
        tbz     x9, #2, 52f                     // state takes of each is kept, for the
        mov     x13, #1                         // pass that knows which stood
50:     cmp     x13, x21
        b.hs    52f
        sub     x0, x13, #1
        sub     x1, x22, x22, lsr #2
        bl      svp
        ldr     x10, [x19, #CTX_ROW]
        mul     x10, x10, x13
        ldr     x11, [x19, #CTX_ATT_SCR]
        add     x11, x11, x10
51:     ldp     q0, q1, [x11], #32
        stp     q0, q1, [x0], #32
        subs    x9, x9, #32
        b.ne    51b
        ldr     x11, [x19, #CTX_UP]
        add     x11, x11, x10
        ldr     x9, [x19, #CTX_SSM_H]
53:     ldp     q0, q1, [x11], #32
        stp     q0, q1, [x0], #32
        subs    x9, x9, #4
        b.ne    53b
        add     x13, x13, #1
        b       50b
52:
        adr     x9, r_dn2
        bl      each
        ldr     x1, [x19, #CTX_GATE]            // xb = W (silu(z) * out)
        ldr     x2, [x19, #CTX_XB]
        mov     x3, x25
        ldr     x4, [x19, #CTX_VDIM]
        mov     x5, #16
        bl      matmul

3:      adr     x9, r_mid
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

        .ifdef  Q35_MTP
4:      ldr     x9, [x19, #CTX_N_LAYERS]
        cmp     x22, x9
        b.hi    7f                              // (that was the head's layer)
        adr     x9, r_final                     // every row's stream through the final
        bl      each                            // norm, where it lies
        ldr     x9, [x29, #F_WANT]
        tbnz    x9, #2, 42f
        tst     x9, #3
        b.eq    41f
        bl      last
        ldr     x3, [x19, #CTX_VOCAB]           // logits = E x: every row, also when only
        bl      out                             // the largest is wanted (engine/cpm5.s)
        bl      home
41:     ldr     x20, [x29, #F_POS0]             // the pass's rows' part of the head: their
        ldr     x21, [x29, #F_ROWS]             // keys and values, the first's stream the
        mov     x9, #1 << 10                    // kept one, and the last's kept for the
        str     x9, [x29, #F_WANT]              // next
        b       61f

60:     ldr     x9, [x19, #CTX_MAX_SEQ]         // head_n: its guesses
        add     x10, x20, x21
        sub     x9, x9, x10
        mov     x10, #GUESSES
        cmp     x9, x10
        csel    x9, x9, x10, lo
        ldr     x10, [x29, #F_WANT]
        tst     x10, #1 << 8
        csel    x9, x9, xzr, ne
        cbnz    x9, 600f
        and     x10, x10, #~(1 << 8)
        str     x10, [x29, #F_WANT]
600:    str     x9, [x29, #F_G]
        str     x9, [x29, #F_ROWS]
61:     ldr     x9, [x29, #F_WANT]
        ubfx    x10, x9, #9, #1                 // the rows' buffers: from the pass's second
        sub     x11, x20, x10                   // row if its rows' streams are the ones
        ldr     x12, [x19, #CTX_HP]
        stp     x11, x12, [x29, #F_HP0]
        ldr     x0, [x19, #CTX_ROW]
        mul     x0, x0, x10
        str     x0, [x29, #F_SHIFT]
        bl      shift
        adr     x9, r_hcat
        bl      each
        ldr     x9, [x29, #F_WANT]
        tbz     x9, #10, 62f
        ubfx    x10, x9, #9, #1                 // keep the pass's stream at the last row's
        sub     x10, x21, x10                   // position, or the one before it
        sub     x10, x10, #1
        ldr     x11, [x19, #CTX_ROW]
        ldr     x12, [x19, #CTX_X]
        madd    x12, x10, x11, x12
        ldr     x13, [x19, #CTX_HP]
        mov     x11, x25
63:     ldp     q0, q1, [x12], #32
        stp     q0, q1, [x13], #32
        subs    x11, x11, #8
        b.ne    63b
62:     bl      eh
        .ifndef Q35_Q8                          // (there the matmul left the cursor at it)
        ldr     x24, [x19, #CTX_HEAD]           // the head's layer, behind its norms and
        add     x9, x25, x25, lsl #1            // first matrix
        add     x24, x24, x9, lsl #2
        add     x9, x25, x25, lsr #4
        mul     x9, x9, x25
        add     x24, x24, x9, lsl #1
        .endif
        ldr     x22, [x19, #CTX_N_LAYERS]
        b       15b

7:      ldr     x0, [x19, #CTX_X]               // the head's stream through its norm, where
        mov     x1, x0                          // it lies
        ldr     x2, [x19, #CTX_HEAD]
        add     x2, x2, x25, lsl #3
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ldr     x9, [x29, #F_ROWS]
        ldr     x10, [x29, #F_G]
        cmp     x9, x10
        b.ne    71f
        bl      gscan                           // (at the first guess: its tokens are the true ones)
71:     mov     x3, #GUESS_ROWS
        bl      out
        ldr     x1, [x19, #CTX_GN]
        cbz     x1, 72f
        mov     x0, #0
        bl      par_gl
72:     ldr     x0, [x19, #CTX_LOGITS]
        ldr     x1, [x19, #CTX_GN]
        mov     x11, #GUESS_ROWS
        add     x1, x1, x11
        bl      argmax
        ldr     x9, [x19, #CTX_LOGITS]          // the guess, and its lead over the second
        ldr     w10, [x9, x0, lsl #2]           // largest: under 1.25 it is not sent, and
        mov     w11, #0xff800000                // no more are made
        str     w11, [x9, x0, lsl #2]
        stp     x0, x10, [sp, #-16]!
        mov     x0, x9
        ldr     x1, [x19, #CTX_GN]
        mov     x11, #GUESS_ROWS
        add     x1, x1, x11
        bl      argmax
        ldr     x9, [x19, #CTX_LOGITS]
        ldr     s1, [x9, x0, lsl #2]
        ldp     x0, x10, [sp], #16
        fmov    s0, w10
        fsub    s0, s0, s1
        ldr     x10, [x29, #F_ROWS]
        ldr     x11, [x29, #F_G]
        fmov    s1, #1.25                       // (1.25 for the first guess, 0.5 after)
        fmov    s2, #0.5
        cmp     x10, x11
        fcsel   s1, s1, s2, eq
        fcmp    s0, s1
        b.ge    70f
        sub     x10, x10, x11
        str     x10, [x29, #F_ROWS]
        b       5f
70:     mov     x10, #GUESS_ROWS                // (a listed row's token)
        subs    x9, x0, x10
        b.lo    73f
        ldr     x10, [x19, #CTX_GLIST]
        ldr     w0, [x10, x9, lsl #2]
73:     add     x20, x20, #1                    // the next position's token
        ldr     x9, [x19, #CTX_HIST]
        str     w0, [x9, x20, lsl #2]
        ldr     x9, [x29, #F_G]
        subs    x9, x9, #1
        str     x9, [x29, #F_G]
        b.eq    5f
        ldr     x9, [x19, #CTX_X]               // the one after it: a row at the guess's
        stp     x20, x9, [x29, #F_HP0]          // position, on the head's own stream
        bl      r_hcat
        b       62b
42:     ldr     x2, [x19, #CTX_LOG0]            // a decoded token's pass: the logits of
        ldr     x9, [x19, #CTX_X]               // every row in one read of the output
        ldr     x10, [x19, #CTX_ROW]            // layer, each behind a copy of its
        ldr     x6, [x19, #CTX_VOCAB]           // stream; row_logits says whose are in
        add     x6, x6, x25                     // hand, and head_n comes after
        lsl     x6, x6, #2
        sub     x1, x2, x25, lsl #2
        mov     x11, x1
        mov     x12, x21
43:     mov     x13, #0
44:     ldr     q0, [x9, x13]
        str     q0, [x11, x13]
        add     x13, x13, #16
        cmp     x13, x25, lsl #2
        b.lo    44b
        add     x9, x9, x10
        add     x11, x11, x6
        subs    x12, x12, #1
        b.ne    43b
        ldr     x3, [x19, #CTX_VOCAB]
        mov     x5, x21
        bl      outs
5:      bl      home
        .else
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
        ldr     x1, [x19, #CTX_X]               // largest is wanted (engine/cpm5.s):
        ldr     x2, [x19, #CTX_LOGITS]          // 6-bit rows as a layer's
        ldr     x3, [x19, #CTX_VOCAB]
        .ifdef  Q35_Q8
        mov     x4, x25                         // (8-bit rows there)
        .else
        orr     x4, x25, #4
        .endif
        mov     x5, #1
        bl      par_matmul4
        ldr     x9, [x29, #F_ROWS]              // back to the first row
        ldr     x0, [x19, #CTX_ROW]
        sub     x9, x9, #1
        mneg    x0, x0, x9
        bl      shift
5:
        .endif
        ldr     x0, [x19, #CTX_S_N]             // and the buffers back at the first
        bl      mid                             // of the BATCH
        neg     x0, x0
        bl      shift
        ldr     x0, [x29, #F_ROWS]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #F_SIZE
        ret

// The helpers below belong to forward_n and use its registers.

// state_in: which state the pass at x20 begins from, and which buffers its x21
// rows write (the header): F_SIN and F_SF, and the context's record of it.
// x12 CTX_S, x13 whether a turn begins here, x14 the buffer to begin from.
state_in:
        mov     x28, x30
        ldr     x12, [x19, #CTX_S]
        ldr     x9, [x29, #F_WANT]
        ldr     x10, [x19, #CTX_TURN_I]
        tst     x9, #4
        ccmp    x10, #0, #0, eq
        cset    x13, eq
        mov     x15, #0
        cbnz    x20, 1f
        mov     x12, #0                         // position 0: from nothing, in
        mov     x14, #0                         // buffer 0
        str     xzr, [x19, #CTX_S_TPOS]
        ldr     x0, [x19, #CTX_STATE]
        ldr     x9, [x19, #CTX_RLN]
        ldr     x10, [x19, #CTX_SSM_H]
        mul     x1, x9, x10
        lsl     x1, x1, #16
        bl      zero
        ldr     x0, [x19, #CTX_SRING]
        ldr     x9, [x19, #CTX_RLN]
        ldr     x10, [x19, #CTX_CHAN]
        mul     x1, x9, x10
        lsl     x1, x1, #5
        bl      zero
        .ifdef  Q35_MTP
        ldr     x0, [x19, #CTX_HP]              // and no stream before it
        lsl     x1, x25, #2
        bl      zero
        .endif
        b       4f
1:      ldp     x10, x11, [x19, #CTX_S_POS0]
        sub     x10, x20, x10
        sub     x10, x10, #1                    // the last pass's rows after its first
        cmp     x10, x11                        // and before here
        b.hs    2f
        tbnz    x12, #8, 30f                    // (a decoded token's guesses: redone)
        sub     x11, x11, #1                    // a prompt is gone on from at its end
        cmp     x10, x11
        b.ne    2f
        mov     x10, #0
30:     mov     x15, x10
        and     x14, x12, #1                    // from the state in hand
        eor     x14, x14, #1
        cbz     x13, 4f
        mov     x12, x14                        // a turn begins: its start is this
        str     x20, [x19, #CTX_S_TPOS]         // state, and the other is written
        mov     x0, #0
        bl      taps
        b       4f
2:      and     x14, x12, #1                    // the turn begins again
        mov     x0, #1
        bl      taps
4:      and     x12, x12, #1
        eor     x9, x12, #1                     // written: the one that is not its start
        orr     x9, x9, x15, lsl #8
        stp     x14, x9, [x29, #F_SIN]
        ldr     x9, [x29, #F_WANT]
        and     x9, x9, #4
        orr     x12, x12, x9, lsl #6
        str     x12, [x19, #CTX_S]
        stp     x20, x21, [x19, #CTX_S_POS0]
        ret     x28

// zero: x1 bytes at x0, a multiple of 64.
zero:   movi    v0.2d, #0
1:      stp     q0, q0, [x0]
        stp     q0, q0, [x0, #32]
        add     x0, x0, #64
        subs    x1, x1, #64
        b.ne    1b
        ret

// taps: the convolution's inputs at the three positions before x20, every
// recurrent layer's: kept for the turn (x0 0), or put back. With the head,
// the stream it keeps too.
// Uses x0-x11, v0, v1.
taps:   ldr     x1, [x19, #CTX_CHAN]
        lsl     x1, x1, #2
        ldr     x2, [x19, #CTX_RLN]
        ldp     x3, x4, [x19, #CTX_SRING]
        mov     x5, #0
1:      mov     x6, #0
2:      add     x7, x20, x6
        sub     x7, x7, #3
        and     x7, x7, #7
        add     x7, x7, x5, lsl #3
        madd    x7, x7, x1, x3
        cmp     x0, #0
        csel    x9, x7, x4, eq
        csel    x10, x4, x7, eq
        mov     x11, x1
3:      ldp     q0, q1, [x9], #32
        stp     q0, q1, [x10], #32
        subs    x11, x11, #32
        b.ne    3b
        add     x4, x4, x1
        add     x6, x6, #1
        cmp     x6, #3
        b.lo    2b
        add     x5, x5, #1
        cmp     x5, x2
        b.lo    1b
        .ifdef  Q35_MTP
        ldr     x1, [x19, #CTX_HP]
        add     x2, x1, x25, lsl #2
        cmp     x0, #0
        csel    x9, x1, x2, eq
        csel    x10, x2, x1, eq
        mov     x11, x25
4:      ldp     q0, q1, [x9], #32
        stp     q0, q1, [x10], #32
        subs    x11, x11, #8
        b.ne    4b
        .endif
        ret

// ring_save: the pass's last KEEP rows' inputs to this layer's convolution,
// kept by position for the passes to come.
ring_save:
        subs    x9, x21, #KEEP
        csel    x9, x9, xzr, hs
1:      cmp     x9, x21
        b.hs    9f
        add     x10, x20, x9
        and     x10, x10, #7
        sub     x11, x22, x22, lsr #2
        add     x10, x10, x11, lsl #3
        ldr     x11, [x19, #CTX_CHAN]
        mul     x10, x10, x11
        ldr     x12, [x19, #CTX_SRING]
        add     x10, x12, x10, lsl #2
        ldr     x12, [x19, #CTX_Q]
        ldr     x13, [x19, #CTX_ROW]
        madd    x12, x13, x9, x12
        lsl     x11, x11, #2
2:      ldp     q0, q1, [x12], #32
        stp     q0, q1, [x10], #32
        subs    x11, x11, #32
        b.ne    2b
        add     x9, x9, #1
        b       1b
9:      ret

// kept: the layer has kept what it keeps of every row. Unless it is the
// last layer, or want_logits is 4, x0 is 1 and nothing else is done. At the
// last layer: x0 0 if no logits are wanted, and otherwise only the last row
// goes on (last).
kept:   mov     x0, #1
        ldr     x9, [x19, #CTX_N_LAYERS]
        .ifdef  Q35_MTP                         // (with the head: every row goes on in the
        cmp     x22, x9                         // trunk, and in the head's layer the last
        b.ne    1f                              // one if it is to guess)
        ldr     x9, [x29, #F_WANT]
        mov     x0, #0
        tbz     x9, #8, 1f
        .else
        sub     x9, x9, #1
        cmp     x22, x9
        b.ne    1f
        ldr     x9, [x29, #F_WANT]
        tbnz    x9, #2, 1f
        mov     x0, #0
        cbz     x9, 1f
        .endif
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
        .ifdef  Q35_MTP
        ldr     x9, [x29, #F_SHIFT]
        add     x9, x9, x0
        str     x9, [x29, #F_SHIFT]
        .endif
        b       shift

        .ifdef  Q35_MTP
// home: the row buffers back at the first row.
home:   ldr     x0, [x29, #F_SHIFT]
        str     xzr, [x29, #F_SHIFT]
        neg     x0, x0
        b       shift

// out: the logits of the row in hand's stream as it lies, from the output
// layer's first x3 rows: 6-bit rows as a layer's.
out:    ldr     x1, [x19, #CTX_X]
        ldr     x2, [x19, #CTX_LOGITS]
        mov     x5, #1
outs:   ldr     x0, [x19, #CTX_EMB]             // (x5 vectors from x1, x6 apart, to x2)
        .ifdef  Q35_Q8
        mov     x4, x25                         // (8-bit rows there)
        .else
        orr     x4, x25, #4
        .endif
        b       par_matmul4

        .ifdef  Q35_MTP
// gscan: the scripts of the tokens at positions 0 to x20, a bit each, and where
// they are not the ones the list was made for, the list again: the rows past
// the first GUESS_ROWS whose tokens are of those scripts. Uses x0-x4, x9-x17.
gscan:  push2   x29, x30
        ldr     x13, [x19, #CTX_HIST]
        mov     x14, #0
        mov     x15, x20
1:      ldr     w0, [x13, x15, lsl #2]
        bl      gclass
        orr     x14, x14, x0
        subs    x15, x15, #1
        b.pl    1b
        ldr     x9, [x19, #CTX_GMASK]
        cmp     x9, x14
        b.eq    9f
        str     x14, [x19, #CTX_GMASK]
        ldr     x16, [x19, #CTX_GLIST]
        mov     x15, #GUESS_ROWS
        mov     x17, #0
2:      mov     x0, x15
        bl      gclass
        tst     x0, x14
        b.eq    3f
        str     w15, [x16, x17, lsl #2]
        add     x17, x17, #1
3:      add     x15, x15, #1
        ldr     x9, [x19, #CTX_VOCAB]
        cmp     x15, x9
        b.lo    2b
        str     x17, [x19, #CTX_GN]
9:      pop2    x29, x30
        ret

// gclass: x0 = the bit of token x0's script, or 0: by the first byte of its
// first character that is not ASCII, C2 to DF in fours, E0 to EF each, F0 on.
// Uses x1-x4, x9-x12.
gclass: str     x30, [sp, #-16]!
        bl      tok_bytes
        mov     x2, #0
1:      cbz     x1, 9f
        ldrb    w3, [x0], #1
        sub     x1, x1, #1
        tbz     w3, #7, 1b
        cmp     w3, #0xc2
        b.lo    9f
        sub     w4, w3, #0xc0
        lsr     w4, w4, #2
        cmp     w3, #0xe0
        b.lo    2f
        and     w4, w3, #15
        add     w4, w4, #8
        cmp     w3, #0xf0
        b.lo    2f
        mov     w4, #24
2:      mov     x2, #1
        lsl     x2, x2, x4
9:      mov     x0, x2
        ldr     x30, [sp], #16
        ret
        .endif

// r_final: x = rmsnorm(x, final norm), where it lies.
r_final:
        ldr     x0, [x19, #CTX_X]
        mov     x1, x0
        ldr     x2, [x19, #CTX_FINAL_NORM]
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        b       rmsnorm

// r_hcat: the head's input for the row in hand, where gate is: its token's
// embedding through enorm, then through hnorm the stream before it, the row
// before's or the kept one; and both as eh_proj takes them, behind (the
// file of 8-bit rows: not that, eh's matmul does it).
r_hcat: push2   x29, x30
        ldr     x9, [x19, #CTX_HIST]
        ldr     w0, [x9, x20, lsl #2]
        .ifdef  Q35_Q8
        add     x9, x25, x25, lsr #4
        .else
        lsr     x9, x25, #1
        add     x9, x9, x25, lsr #2
        add     x9, x9, x25, lsr #4
        add     x9, x9, x25, lsr #7
        .endif
        ldr     x10, [x19, #CTX_EMB]
        madd    x0, x0, x9, x10
        ldr     x1, [x19, #CTX_GATE]
        mov     x2, x25
        .ifdef  Q35_Q8
        bl      emb_row8
        .else
        bl      emb_row6
        .endif
        ldr     x0, [x19, #CTX_GATE]
        mov     x1, x0
        ldr     x2, [x19, #CTX_HEAD]
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ldr     x0, [x19, #CTX_GATE]
        add     x0, x0, x25, lsl #2
        ldr     x1, [x19, #CTX_X]
        ldr     x9, [x19, #CTX_ROW]
        sub     x1, x1, x9
        ldp     x10, x11, [x29, #F_HP0]
        cmp     x20, x10
        csel    x1, x11, x1, eq
        ldr     x2, [x19, #CTX_HEAD]
        add     x2, x2, x25, lsl #2
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        .ifdef  Q35_Q8
        pop2    x29, x30
        b       rmsnorm
        .else
        bl      rmsnorm
        ldr     x0, [x19, #CTX_GATE]
        add     x1, x0, x25, lsl #3
        lsl     x2, x25, #1
        pop2    x29, x30
        b       q8v
        .endif

// eh: every row's x = eh_proj on its input as r_hcat left it: the pool's, a
// share of the matrix's rows a core (eh_range). In the file of 8-bit rows it
// is a matmul as any other, dim rows of 2 dim, the cursor at it.
        .ifdef  Q35_Q8
eh:     ldr     x24, [x19, #CTX_HEAD]
        add     x9, x25, x25, lsl #1
        add     x24, x24, x9, lsl #2
        ldr     x1, [x19, #CTX_GATE]
        ldr     x2, [x19, #CTX_X]
        mov     x3, x25
        lsl     x4, x25, #1
        mov     x5, #0
        b       matmul
        .else
eh:     stp     x29, x30, [sp, #-32]!
        ldr     x9, [x19, #CTX_HEAD]
        add     x10, x25, x25, lsl #1
        add     x9, x9, x10, lsl #2
        stp     x9, x21, [sp, #16]
        add     x0, sp, #16
        mov     x1, x25
        bl      par_eh
        ldp     x29, x30, [sp], #32
        ret
        .endif
        .endif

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

// mid: where a pass of x0 rows lies among the BATCH, as bytes from the first
// row's buffers to its first's. A prompt's pass of SPLIT rows or fewer would
// lie wholly below the line (model_init): it takes the rows of which
// (9 x0 + 28) / 16 lie below it. A decoded token's pass (KEEP rows at most)
// and a longer one lie from the first row.
mid:    sub     x9, x0, #KEEP + 1
        cmp     x9, #SPLIT - KEEP - 1
        add     x0, x0, x0, lsl #3
        add     x0, x0, #28
        mov     x10, #SPLIT
        sub     x0, x10, x0, lsr #4
        csel    x0, x0, xzr, ls
        ldr     x9, [x19, #CTX_ROW]
        mul     x0, x0, x9
        ret

// r_embed: x = the embedding row of the token at this position: the output
// layer's row.
r_embed:
        ldr     x9, [x29, #F_TOKENS]
        ldr     w0, [x9, x20, lsl #2]
        ldr     x9, [x19, #CTX_HIST]
        str     w0, [x9, x20, lsl #2]
        .ifdef  Q35_Q8
        add     x9, x25, x25, lsr #4            // K + K/16 bytes a row
        .else
        lsr     x9, x25, #1                     // 3K/4 + K/16 + K/128 bytes a row
        add     x9, x9, x25, lsr #2
        add     x9, x9, x25, lsr #4
        add     x9, x9, x25, lsr #7
        .endif
        ldr     x10, [x19, #CTX_EMB]
        madd    x0, x0, x9, x10
        ldr     x1, [x19, #CTX_X]
        mov     x2, x25
        .ifdef  Q35_Q8
        b       emb_row8
        .else
        b       emb_row6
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

// norms: rmsnorm in place, weights x2, of each of the x28 vectors of x13
// values from x27.
norms:  mov     x12, x30
        mov     x11, x2
1:      mov     x0, x27
        mov     x1, x27
        mov     x2, x11
        mov     x3, x13
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x27, x27, x13, lsl #2
        subs    x28, x28, #1
        b.ne    1b
        ret     x12

// r_qk: q's and k's heads through their norms, rotated by the position, and
// k and v appended to the cache.
r_qk:   push2   x29, x30
        ldr     x27, [x19, #CTX_Q]
        ldr     x28, [x19, #CTX_N_HEADS]
        ldr     x2, [x29, #F_LW]
        mov     x13, #256
        bl      norms
        ldr     x27, [x19, #CTX_K]
        ldr     x28, [x19, #CTX_N_KV_HEADS]
        ldr     x2, [x29, #F_LW]
        add     x2, x2, #1024
        bl      norms
        ldr     x0, [x19, #CTX_Q]
        ldr     x1, [x19, #CTX_COS]
        add     x1, x1, x20, lsl #8             // a position's 32 cosines, 32 sines
        ldr     x2, [x19, #CTX_N_HEADS]
        bl      rope32
        ldr     x0, [x19, #CTX_K]
        ldr     x2, [x19, #CTX_N_KV_HEADS]
        bl      rope32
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
        lsr     x27, x22, #2
        mul     x27, x27, x9
        mul     x27, x27, x10
        lsl     x27, x27, #1
        ret

// r_gate: att_out times the sigmoid of q's gate.
r_gate: ldr     x0, [x19, #CTX_ATT_OUT]
        ldr     x1, [x19, #CTX_Q]
        ldr     x2, [x19, #CTX_Q_DIM]
        add     x1, x1, x2, lsl #2
        b       gate_mul

// r_dn1: a recurrent layer's row before its state: beta and what the state
// decays by, a value head each, where up is; the convolution over this
// position's channels and the three before, a batch's row's or the kept
// ones; silu; q's and k's heads to unit length.
r_dn1:  push2   x29, x30
        .ifndef Q35_Q8                          // (the file of 8-bit rows: there already, a matmul's)
        ldr     x0, [x29, #F_BA]
        ldr     x1, [x19, #CTX_XB]
        ldr     x2, [x19, #CTX_UP]
        ldr     x3, [x19, #CTX_SSM_H]
        lsl     x3, x3, #1
        mov     x4, x25
        .ifdef  Q35_MTP
        ldr     x9, [x19, #CTX_TURN_N]          // llama.cpp's sum for a call of fewer
        cmp     x9, #4                          // than four tokens, or its other
        cset    x5, lo
        bl      f32_rows
        .else
        ldr     x9, [x29, #F_FUSE]
        cmp     x20, x9
        cset    x5, hs
        bl      q8_rows
        .endif
        .endif
        ldr     x27, [x19, #CTX_UP]
        ldr     x28, [x19, #CTX_SSM_H]
        ldr     x14, [x29, #F_LW]
        add     x14, x14, #512                  // a, and the value heads on dt
        lsl     x15, x28, #2
1:      ldr     s0, [x27]
        bl      sigm
        str     s0, [x27]
        ldr     s0, [x27, x15]
        ldr     s1, [x14, x15]
        fadd    s0, s0, s1
        ldr     s1, [x14], #4
        bl      soft_eg
        str     s0, [x27, x15]
        add     x27, x27, #4
        subs    x28, x28, #1
        b.ne    1b
        mov     x9, #3
        bl      tap
        mov     x16, x0
        mov     x9, #2
        bl      tap
        mov     x17, x0
        mov     x9, #1
        bl      tap
        mov     x4, x0
        mov     x3, x17
        mov     x2, x16
        ldr     x0, [x19, #CTX_ATT_SCR]
        add     x1, x14, x15                    // past a and dt: the taps
        ldr     x5, [x19, #CTX_Q]
        ldr     x6, [x19, #CTX_CHAN]
        bl      conv4
        ldr     x0, [x19, #CTX_ATT_SCR]
        ldr     x1, [x19, #CTX_CHAN]
        bl      silu_n
        ldr     x27, [x19, #CTX_ATT_SCR]
        ldr     x28, [x19, #CTX_SSM_KH]
        lsl     x28, x28, #1
2:      mov     x0, x27
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      l2n
        add     x27, x27, #512
        subs    x28, x28, #1
        b.ne    2b
        pop2    x29, x30
        ret

// tap: x0 = this layer's convolution's input x9 positions before x20: a row
// of the batch, or what was kept. Uses x10, x11.
tap:    sub     x10, x20, x9
        ldr     x11, [x29, #F_POS0]
        cmp     x10, x11
        b.lt    1f
        ldr     x0, [x19, #CTX_Q]
        ldr     x11, [x19, #CTX_ROW]
        msub    x0, x11, x9, x0
        ret
1:      and     x10, x10, #7
        sub     x11, x22, x22, lsr #2
        add     x10, x10, x11, lsl #3
        ldr     x11, [x19, #CTX_CHAN]
        mul     x10, x10, x11
        ldr     x0, [x19, #CTX_SRING]
        add     x0, x0, x10, lsl #2
        ret

// r_dn2: a recurrent layer's row after its state: each value head's out
// through the layer's norm, and z = silu(z) times it.
r_dn2:  push2   x29, x30
        ldr     x27, [x19, #CTX_ATT_OUT]
        ldr     x28, [x19, #CTX_SSM_H]
        ldr     x2, [x29, #F_LW]
        mov     x13, #128
        bl      norms
        ldr     x0, [x19, #CTX_GATE]
        ldr     x1, [x19, #CTX_ATT_OUT]
        ldr     x2, [x19, #CTX_VDIM]
        pop2    x29, x30
        b       silu_mul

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
        .ifdef  Q35_Q8
        add     x9, x4, x4, lsr #4
        .else
        lsr     x9, x4, #1
        add     x9, x9, x4, lsr #4
        .endif
        mul     x27, x3, x9
        lsl     x27, x27, #1
        mov     x5, x21
        ldr     x6, [x19, #CTX_ROW]
        bl      par_gu
        b       9f

// matmul: for every row, out x2 = W x1 (both the first row's), W the M x K
// matrix (x3, x4) at the cursor x24, which moves on to the next matrix.
// x5: 4 if its rows are 6-bit, 16 if 5-bit, and 8 more if the vectors lie
// quantised already, as the matmul before left them. Uses x27. (The file of
// 8-bit rows has the one kind, and of x5 only the 8 says anything.)
matmul: push2   x29, x30
        mov     x0, x24
        .ifdef  Q35_Q8
        add     x9, x4, x4, lsr #4              // a row's bytes: K + K/16
        and     x5, x5, #8
        .else
        lsr     x9, x4, #1                      // a row's bytes: K/2 + K/16, or
        add     x9, x9, x4, lsr #4              // 3K/4 + K/16 + K/128, or
        tbz     x5, #2, 1f                      // K/2 + K/8 + K/16
        add     x9, x9, x4, lsr #2
        add     x9, x9, x4, lsr #7
1:      tbz     x5, #4, 2f
        add     x9, x9, x4, lsr #3
        .endif
2:      mul     x27, x3, x9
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
// The 0.8B's and the 2B's images on their 4-bit files put the frame's foot on
// a line of 64 bytes, and the caller's sp at its 104: from one place in four
// of a line a prompt's rows are slower there, and it is where the caller's
// stack leaves the frame. The 4B's images gain nothing by it and the file of
// 8-bit rows was not timed with it: theirs is where the caller's stack is.
// ----------------------------------------------------------------------------
        .ifndef Q35_4B
        .ifndef Q35_Q8
        .equ    EACH_LINE, 1
        .endif
        .endif
fn each_range
        .ifdef  EACH_LINE
        mov     x9, sp
        sub     x10, x9, #112 + CTX_SIZE
        and     x10, x10, #~63
        mov     sp, x10
        .else
        sub     sp, sp, #112 + CTX_SIZE
        .endif
        stp     x29, x30, [sp]
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        str     x1, [sp, #96]
        .ifdef  EACH_LINE
        str     x9, [sp, #104]
        .endif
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
        .ifdef  EACH_LINE
        ldr     x9, [sp, #104]
        mov     sp, x9
        .else
        add     sp, sp, #112 + CTX_SIZE
        .endif
        ret

        .ifdef  Q35_MTP
// ----------------------------------------------------------------------------
// void gl_range(-, -, -, u64 r0, u64 r1)
// A thread's part of a guess's listed rows: the output layer's rows that
// CTX_GLIST's entries r0 <= r < r1 name, on the head's stream, each to its
// entry's place behind the first GUESS_ROWS logits.
// With GUESS_AHEAD (engine/constants.inc: the 0.8B's and the 2B's images on
// their 4-bit files), entries that are rows one after another in the file,
// and go on so for GUESS_AHEAD more, are read in one call as the first
// GUESS_ROWS are (rows6, which asks for the bytes PF6 on). The others lie
// apart: the bytes asked for as one of those is read are the ones of the
// entry GUESS_AHEAD on (rows6l, engine/cpm5mm.s; its scales and d from here),
// not the ones that follow it in the file, which nothing reads.
// Without it (the 4B's image, the file of 8-bit rows), a row a call.
// ----------------------------------------------------------------------------
fn gl_range
        .ifdef  GUESS_AHEAD
        stp     x29, x30, [sp, #-80]!
        stp     x25, x26, [sp, #64]
        .else
        stp     x29, x30, [sp, #-64]!
        .endif
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        adrl    x19, g_ctx
        ldr     x20, [x19, #CTX_EMB]
        add     x20, x20, x15
        ldr     x21, [x19, #CTX_GLIST]
        mov     x22, x3
        mov     x23, x4
        ldr     x24, [x19, #CTX_LOGITS]
        mov     x9, #GUESS_ROWS
        add     x24, x24, x9, lsl #2
        .ifndef GUESS_AHEAD
1:      cmp     x22, x23
        b.hs    9f
        ldr     w3, [x21, x22, lsl #2]
        add     x4, x3, #1
        add     x1, x24, x22, lsl #2
        sub     x1, x1, x3, lsl #2
        mov     x0, x20
        ldr     x2, [x19, #CTX_DIM]
        mov     x5, #1
        mov     x6, #0
        .ifdef  Q35_Q8
        bl      matmul8_range
        .else
        bl      matmul6_range
        .endif
        add     x22, x22, #1
        b       1b
        .else
        ldr     x26, [x19, #CTX_DIM]
        lsr     x25, x26, #1                    // a row's bytes (as row6's)
        add     x25, x25, x26, lsr #2
        add     x25, x25, x26, lsr #4
        add     x25, x25, x26, lsr #7
1:      cmp     x22, x23
        b.hs    9f
        ldr     w3, [x21, x22, lsl #2]
        add     x1, x24, x22, lsl #2
        sub     x1, x1, x3, lsl #2
        mov     x0, x20
        mov     x2, x26
        mov     x7, #0
        mov     x4, x3
        mov     x17, #0                         // (the thread's last: their own)
3:      add     x9, x22, #GUESS_AHEAD           // x4: the row of entry x22
        cmp     x9, x23
        b.hs    5f
        ldr     w9, [x21, x9, lsl #2]
        add     x10, x4, #GUESS_AHEAD
        cmp     x9, x10
        b.ne    4f
        add     x10, x22, #1
        ldr     w11, [x21, x10, lsl #2]
        add     x12, x4, #1
        cmp     x11, x12
        b.ne    4f
        mov     x22, x10
        mov     x4, x12
        b       3b
4:      cmp     x4, x3
        b.hi    6f
        sub     x9, x9, x3
        mul     x17, x9, x25                    // from this row's bytes to that one's
        madd    x10, x3, x25, x20
        add     x10, x10, x17
        add     x11, x10, x26, lsr #1
        add     x11, x11, x26, lsr #2           // that one's scales and d, to its
        prfm    pldl2keep, [x11]                // last byte
        prfm    pldl2keep, [x11, #64]
        prfm    pldl2keep, [x11, #128]
        add     x10, x10, x25
        sub     x10, x10, #1
        prfm    pldl2keep, [x10]
        b       7f
5:      cmp     x4, x3
        b.hi    6f
7:      add     x4, x3, #1
        bl      rows6l
        add     x22, x22, #1
        b       1b
6:      bl      rows6                           // rows x3 <= r < x4, entries up to x22
        b       1b
        .endif
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        .ifdef  GUESS_AHEAD
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #80
        .else
        ldp     x29, x30, [sp], #64
        .endif
        ret

        .ifndef Q35_Q8
// ----------------------------------------------------------------------------
// void eh_range(const u64 *regs, u64, u64, u64 r0, u64 r1)
// A thread's part of eh: rows r0 <= r < r1 of the head's first matrix on
// every row of the pass. regs: the matrix, and the pass's rows.
// ----------------------------------------------------------------------------
fn eh_range
        adrl    x9, g_ctx
        ldp     x10, x5, [x0]
        ldr     x11, [x9, #CTX_DIM]
        lsl     x12, x11, #1                    // its rows are of twice the width
        add     x13, x12, x11, lsr #3
        madd    x0, x3, x13, x10
        ldr     x1, [x9, #CTX_GATE]
        add     x1, x1, x11, lsl #3
        ldr     x2, [x9, #CTX_X]
        add     x2, x2, x3, lsl #2
        ldr     x6, [x9, #CTX_ROW]
        sub     x3, x4, x3
        mov     x4, x12
        b       q8_dots
        .endif
        .endif

// ----------------------------------------------------------------------------
// void gdn_range(const u64 *regs, u64, u64, u64 h0, u64 h1)
// A thread's part of a recurrent layer's state: value heads h0 <= h < h1
// through the pass's rows in turn. regs: forward_n's x29, then at 16 its x20
// and x21, at 32 its x22.
// x21 rows, x22 the recurrent layer, x23 the head, x24 h1, x25 the row,
// x26 the buffer it reads, x27 the one it writes.
// ----------------------------------------------------------------------------
fn gdn_range
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        adrl    x19, g_ctx
        ldr     x29, [x0]
        ldr     x21, [x0, #24]
        ldr     x22, [x0, #32]
        sub     x22, x22, x22, lsr #2
        mov     x23, x3
        mov     x24, x4
        ldr     x28, [x19, #CTX_SSCR]
        add     x28, x28, x3, lsl #17
1:      cmp     x23, x24
        b.hs    9f
        ldr     x0, [x29, #F_SIN]
        bl      sbuf
        mov     x26, x0
        ldrb    w0, [x29, #F_SF]
        bl      sbuf
        mov     x20, x0
        ldrb    w25, [x29, #F_SF + 1]
        neg     x25, x25
2:      ldr     x9, [x19, #CTX_ROW]             // the row's buffers
        mul     x9, x9, x25
        ldr     x10, [x19, #CTX_ATT_SCR]
        add     x10, x10, x9
        ldr     x5, [x19, #CTX_ATT_OUT]
        add     x5, x5, x9
        add     x5, x5, x23, lsl #9
        ldr     x14, [x19, #CTX_UP]
        add     x14, x14, x9
        mov     x27, x20                        // the pass's first row, and a prompt's
        cmp     x25, #0                         // others: to the state in hand
        b.eq    4f
        b.gt    3f
        ldrb    w0, [x29, #F_SF + 1]            // a guess that stood, again: where it
        add     x0, x0, x25                     // began from, with what was kept of
        mov     x1, x22                         // it, and its out to nobody
        bl      svp
        mov     x10, x0
        add     x14, x0, x9
        add     x5, x28, #1 << 16
        mov     x27, x26
        b       4f
3:      ldr     x9, [x29, #F_WANT]              // a decoded token's guesses: in the
        tst     x9, #4                          // core's own
        csel    x27, x28, x20, ne
4:      ldp     x11, x12, [x19, #CTX_SSM_H]
        udiv    x13, x23, x12                   // its key head
        msub    x13, x13, x12, x23
        add     x2, x10, x13, lsl #9
        add     x3, x2, x12, lsl #9
        add     x4, x23, x12, lsl #1
        add     x4, x10, x4, lsl #9
        ldr     s0, [x14, x23, lsl #2]
        add     x14, x14, x11, lsl #2
        ldr     s1, [x14, x23, lsl #2]
        mov     x0, x26
        mov     x1, x27
        bl      gdn
        mov     x26, x27
        add     x25, x25, #1
        cmp     x25, x21
        b.lt    2b
        add     x23, x23, #1
        b       1b
9:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// svp: x0 = where recurrent layer x1's guess x0 has its vectors kept, x9
// their bytes; its beta and eg lie after them. Uses x10-x12.
svp:    ldp     x11, x12, [x19, #CTX_SSM_H]
        add     x9, x11, x12, lsl #1
        lsl     x9, x9, #9
        add     x10, x9, x11, lsl #3
        mov     x12, #KEEP - 1
        madd    x0, x1, x12, x0
        ldr     x12, [x19, #CTX_SV]
        madd    x0, x0, x10, x12
        ret

// sbuf: x0 = head x23's state in buffer x0 of recurrent layer x22. Uses x9.
sbuf:   ldr     x9, [x19, #CTX_RLN]
        madd    x0, x0, x9, x22
        ldr     x9, [x19, #CTX_SSM_H]
        madd    x0, x0, x9, x23
        ldr     x9, [x19, #CTX_STATE]
        add     x0, x9, x0, lsl #16
        ret

        .section .rodata
        .balign 4
k_magic:        .word   ASMBIN_MAGIC

        .bss
        .balign 64
        .global g_ctx
g_ctx:  .space  CTX_SIZE
