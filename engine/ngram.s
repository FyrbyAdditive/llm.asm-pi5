// ============================================================================
// engine/ngram.s -- MiniCPM5-1B's table of likely next tokens. Only in the
// image for MiniCPM5-1B (MODEL=cpm5-1b; docs/DESIGN.md, D33).
//
// A greedy reply's next tokens can often be told from its last three: the
// model's own habits, counted from its replies to prompts of ours
// (tools/ngram_corpus.py, tools/ngram_table.py). generate (kernel.s) asks
// here where the conversation has not had the last two tokens together
// before, and what it is given goes through the model with the token, as a
// repeat's guesses do: a guess stands only if it is the token the model
// picks, so no token of a reply changes.
//
// The table is in the model's file (.asmbin v13, tools/cpm5_export.py),
// behind the embedding's rows, which are the file's last part in v8: a u32,
// its entries, and twelve bytes of zeros; then the entries, 16 bytes each, in
// rising order of their keys:
//   u64 key    the context: how many tokens it is (1 to 3) in the top four
//              bits, and the tokens 17 bits each, the newest lowest
//   u32, u32   the two tokens to try after it; the second 0 where there is
//              only one worth a row, and both 0 where a shorter context's
//              guess is wrong after this one: nothing to try
// A context of three is looked for first, then its last two, then its last,
// and the first that is in the table answers.
//
// Exported (AAPCS64):
//   u64 ngram_guess(u32 *at, u64 have)
//                  at: the newest token, with those before it below it;
//                  have: how many tokens there are, the newest among them.
//                  Returns how many guesses there are, 0 to 2: 0 with
//                  nothing written, else at[1] the first and at[2] the
//                  second, or 0 for it. Reads g_ctx for where the
//                  embedding's rows are and how many bytes they take
//                  (CTX_TOK_EMB, CTX_VOCAB, CTX_DIM: a row is dim/256 blocks
//                  of 144 bytes).
//
// Origin: ours.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "engine/constants.inc"

        .equ    NG_ORDER, 3                     // a context's tokens at most
        .equ    NG_BITS, 17                     // a token in a key (MiniCPM5 has 130,560)
        .equ    NG_HEAD, 16                     // bytes before the first entry

        .section .late, "ax"

fn ngram_guess
        cmp     x1, #NG_ORDER
        b.lo    9f                              // the turn's first tokens: no guess
        adrl    x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        ldr     x11, [x9, #CTX_VOCAB]
        ldr     x12, [x9, #CTX_TOK_EMB]
        mul     x10, x10, x11                   // the embedding is vocab x dim x 144/256
        add     x10, x10, x10, lsl #3           // bytes, and the table follows it
        add     x10, x12, x10, lsr #4
        ldr     w11, [x10], #NG_HEAD            // x10 the entries, x11 how many
        ldp     w13, w14, [x0, #-8]
        ldr     w15, [x0]
        orr     x15, x15, x14, lsl #NG_BITS
        orr     x15, x15, x13, lsl #2 * NG_BITS // x15 the three tokens
        mov     x12, #NG_ORDER                  // x12 the context's length
1:      orr     x16, x15, x12, lsl #60          // its key
        mov     x2, #0                          // the entry is at x2 or after and
        mov     x3, x11                         // before x3, if it is there
2:      cmp     x2, x3
        b.hs    4f
        add     x4, x2, x3
        lsr     x4, x4, #1
        add     x5, x10, x4, lsl #4
        ldr     x6, [x5]
        cmp     x6, x16
        b.eq    5f
        csinc   x2, x2, x4, hi                  // the middle one is past it, or before
        csel    x3, x4, x3, hi
        b       2b
4:      subs    x12, x12, #1                    // not there: without the oldest token
        b.eq    9f
        add     x17, x12, x12, lsl #4           // (NG_BITS a token)
        mov     x7, #-1
        lsl     x7, x7, x17
        bic     x15, x15, x7
        b       1b
5:      ldp     w6, w7, [x5, #8]                // there: its guesses
        cbz     w6, 9f                          // none: it says there is nothing to try
        stp     w6, w7, [x0, #4]
        cmp     w7, #0
        mov     x0, #1
        cinc    x0, x0, ne                      // one guess, or two
        ret
9:      mov     x0, #0
        ret
