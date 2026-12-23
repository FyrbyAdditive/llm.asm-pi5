// ============================================================================
// engine/tokenizer.s -- byte-level BPE on the model's own tables.
//
// Exported (AAPCS64; no callee-saved register is touched except by tok_chat,
// which saves what it uses; tok_encode and tok_bytes use no stack):
//   u64  tok_encode(const u8 *text, u64 len, u32 *out, u64 max) -> tokens
//   u64  tok_chat(const u8 *text, u64 len, u32 *out, u64 max, u64 think)
//                 the text wrapped as one user turn of the Qwen3 chat template,
//                 ready for the assistant to answer; max >= 16
//   (ptr, len) tok_bytes(u64 id)         a token's bytes in x0, x1; len 0 for
//                                        an id outside the vocabulary
//
// The merge table is the hash table the exporter built: key = left << 32 |
// right, value = merged token and rank. Encoding repeatedly applies the
// lowest-ranked merge present anywhere in the sequence, as upstream does, and
// gives upstream's tokens; how the lowest is found is ours (tok_encode).
//
// Origin: alesha-pro/llm.asm shared/tokenizer.asm and its A64 translation
// jpr5/llm.asm aarch64/tokenizer.s @251f38d, both MIT. Rewritten here without
// the pre-tokenizer, with lengths passed instead of C strings, with each
// pair's rank kept from one merge to the next, and with tok_bytes returning
// the bytes instead of writing them. See NOTICE.
//
// Assembled with LFM3 (MODEL=lfm3; docs/DESIGN.md, D22) the tokenizer is that
// model's: tok_encode first splits the text into pieces by the vendor's rule,
// a class for each code point from a table in the file, takes a piece that
// is a token whole, and merges the others with the loop above, a piece at a
// time; tok_chat writes that model's turn, the conversation's first token
// before it. Those parts are ours, from the vendor's tokenizer.json read as
// a description; the other images have no byte of them.
//
// Assembled with Q35 as well (MODEL=q35-0.8b, q35-2b, q35-4b; D28) it is
// Qwen3.5's: LFM3's pieces, but a number is a piece of its own, a mark
// (Unicode's M) is a letter, which the file's table has it as, the long s is
// no s after an apostrophe, and no piece is looked up whole; tok_chat writes
// Qwen3's turn, which has no token before it, with Qwen3.5's tokens.
// Assembled with Q3_4B (MODEL=4b; D30) it is Qwen3's as llama.cpp has it,
// which that image's tokens are held to: the same pieces but for the marks,
// and Qwen3's turn with Qwen3's tokens. Q3TOK (engine/constants.inc) is
// either.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "engine/constants.inc"

        .text

// ----------------------------------------------------------------------------
// u64 tok_encode(const u8 *text, u64 len, u32 *out, u64 max)
// Text longer than max bytes is cut at max.
// Upstream looks every pair up again for every merge. Here each pair's rank
// is looked up once and kept in g_key beside the tokens, as rank << 13 | the
// pair's place, so that the lowest of the keys is the lowest rank at the
// first place it occurs, which is the pair upstream merges. A pair that does
// not merge keeps the table's empty rank and has its top bit set: a rank is
// under 2^18. LFM3 has 293,320 merges, so there a rank is the key's 19 bits,
// and all of them set is the empty rank. A merge
// moves the tokens and keys after it down one, the keys counting one less,
// and looks up the two pairs the new token is in.
// x2 tokens, x3 a pair's place, x10 the table, x11 keys, x12 n, x16 the
// hash's multiplier, x17 the return address, v7 all ones.
// ----------------------------------------------------------------------------
        .if     MAX_TOKENS > 1 << 13
        .error  "a pair's place is 13 bits of its key"
        .endif
        .ifdef  LFM3
        .ifndef CPM5
        .set    RANK19, 1                       // LFM3 alone (tools/lfm3_export.py)
        .endif
        .endif
        .ifdef  LFM3
bpe:                                            // one piece's: tok_encode is below
        .else
fn tok_encode
        .endif
        cmp     x1, x3
        csel    x12, x1, x3, ls                 // n
        cbz     x12, 9f
        mov     x17, x30
        adrl    x8, g_ctx
        ldr     x9, [x8, #CTX_B2T]
        ldr     x10, [x8, #CTX_HT]
        ldr     x16, k_ht_mult
        adrl    x11, g_key
        mov     x3, #0
1:      ldrb    w4, [x0, x3]                    // one token per byte
        ldr     w4, [x9, x4, lsl #2]
        str     w4, [x2, x3, lsl #2]
        add     x3, x3, #1
        cmp     x3, x12
        b.lo    1b
        mov     x3, #0                          // every pair's key
        sub     x5, x12, #1
2:      cmp     x3, x5
        b.hs    3f
        bl      look
        add     x3, x3, #1
        b       2b
3:      movi    v7.2d, #0xffffffffffffffff      // and eight that are no pair's
        add     x6, x11, x5, lsl #2
        stp     q7, q7, [x6]

4:      subs    x5, x12, #1                     // the lowest key, eight at a time
        b.eq    8f
        mov     x6, x11
        add     x7, x11, x5, lsl #2
        mov     v4.16b, v7.16b
        mov     v5.16b, v7.16b
5:      ldp     q0, q1, [x6], #32
        umin    v4.4s, v4.4s, v0.4s
        umin    v5.4s, v5.4s, v1.4s
        cmp     x6, x7
        b.lo    5b
        umin    v4.4s, v4.4s, v5.4s
        uminv   s4, v4.4s
        fmov    w13, s4
        .ifdef  RANK19
        cmn     w13, #1 << 13                   // nothing left to merge
        b.hs    8f
        .else
        tbnz    w13, #31, 8f
        .endif
        and     x3, x13, #0x1fff                // where
        bl      look                            // what
        add     x4, x2, x3, lsl #2
        add     x7, x11, x3, lsl #2
        str     w15, [x4], #4
        add     x7, x7, #4
        sub     x12, x12, #1
        sub     x5, x12, x3                     // close the gap: n - 1 - where
        sub     x5, x5, #1                      // tokens and keys move
6:      subs    x5, x5, #4
        b.lo    7f
        ldur    q0, [x4, #4]
        ldur    q1, [x7, #4]
        add     v1.4s, v1.4s, v7.4s             // a place less
        str     q0, [x4], #16
        str     q1, [x7], #16
        b       6b
7:      adds    x5, x5, #4
        b.eq    72f
71:     ldr     w9, [x4, #4]
        ldr     w8, [x7, #4]
        sub     w8, w8, #1
        str     w9, [x4], #4
        str     w8, [x7], #4
        subs    x5, x5, #1
        b.ne    71b
72:     str     s7, [x11, x3, lsl #2]           // the pair the new token begins,
        add     x9, x3, #1                      // if a token follows it,
        cmp     x9, x12
        b.hs    73f
        bl      look
73:     subs    x3, x3, #1                      // and the pair it ends
        b.lo    4b
        bl      look
        b       4b
8:      mov     x30, x17
9:      mov     x0, x12
        ret

// look: the pair at place x3: its key into g_key, and w15 = what it merges
// to, if it merges. Uses x1, x4, x6-x8.
look:   add     x6, x2, x3, lsl #2
        ldp     w7, w8, [x6]
        orr     x7, x8, x7, lsl #32             // the table's key
        mul     x4, x7, x16
        lsr     x4, x4, #HT_SHIFT
1:      add     x1, x10, x4, lsl #4             // probe
        ldr     w8, [x1, #HT_RANK]
        cmn     w8, #1
        b.eq    2f                              // empty: no such merge
        ldr     x15, [x1, #HT_KEY]
        add     x4, x4, #1
        and     x4, x4, #HT_MASK
        cmp     x15, x7
        b.ne    1b
        ldr     w15, [x1, #HT_MERGED]
2:      orr     w8, w3, w8, lsl #13
        str     w8, [x11, x3, lsl #2]
        ret

        .ifdef  LFM3
// ----------------------------------------------------------------------------
// u64 tok_encode(const u8 *text, u64 len, u32 *out, u64 max)       with LFM3
// LFM3's tokenizer cuts the text into pieces first, and merges within a
// piece only; a piece that is a token is that token, whatever its merges
// would give. A piece is the first of these that fits where the last ended:
//   an apostrophe and s, t, m, d, re, ve or ll, in either case
//   letters, with one character before them that is no letter, number,
//     CR or LF
//   one to three numbers
//   marks (what is no letter, number or white space), a space before them,
//     the CRs and LFs after them
//   white space through its last CR or LF
//   white space but for its last character, when text follows
//   white space
// which is the model's own rule (its tokenizer.json), by the classes of the
// file's table. What the file's makers also do and this does not: the
// model's tags written out in the text (<think>, <tool_call> and ten more)
// are their characters here, not the tags' own tokens.
// x19 the text from here, x20 its end, x21 the tokens' next, x22 their end,
// x23 ctx, x24 the piece, x25 the tokens' start, x26 the piece's end, w27 and
// w28 the classes of its first two characters (5: no second), w29 a letter.
// ----------------------------------------------------------------------------
fn tok_encode
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        adrl    x23, g_ctx
        mov     x19, x0
        add     x20, x0, x1
        mov     x21, x2
        mov     x25, x2
        add     x22, x2, x3, lsl #2
.Lpiece:
        cmp     x19, x20                        // until the text or the room ends
        ccmp    x21, x22, #2, lo
        b.hs    .Lend
        mov     x24, x19
        mov     x9, x19
        bl      chr
        mov     w27, w10
        add     x26, x19, x11
        mov     w28, #5
        cmp     x26, x20
        b.hs    .Lclass
        mov     w29, w12
        mov     x9, x26
        bl      chr
        mov     w28, w10
        cmp     w29, #0x27                      // an apostrophe: s, t, m or d?
        b.ne    .Lclass
        bl      low
        add     x9, x26, x11
        sub     w13, w12, #'a'                  // (letters as their place after a)
        cmp     w13, #'s' - 'a'
        ccmp    w13, #'t' - 'a', #4, ne
        ccmp    w13, #'m' - 'a', #4, ne
        ccmp    w13, #'d' - 'a', #4, ne
        b.eq    .Lapos
        cmp     x9, x20                         // re, ve or ll?
        b.hs    .Lclass
        mov     w29, w13
        bl      chr
        bl      low
        mov     w13, #'e'
        mov     w14, #'l'
        cmp     w29, #'l' - 'a'
        csel    w13, w14, w13, eq
        ccmp    w29, #'r' - 'a', #4, ne
        ccmp    w29, #'v' - 'a', #4, ne
        ccmp    w12, w13, #0, eq
        b.ne    .Lclass
        add     x9, x9, x11
.Lapos: mov     x26, x9
        b       .Lemit
.Lclass:
        cmp     w27, #C_LETTER
        b.eq    .Lletters
        cmp     w27, #C_NUMBER
        b.eq    .Lnumbers
        cmp     w27, #C_NEWLINE
        b.eq    .Lwhite
        cmp     w28, #C_LETTER                  // one before the letters
        b.eq    .Lletters
        cbz     w27, .Lmarks
        ldrb    w9, [x24]                       // a space before the marks
        cmp     w9, #' '
        ccmp    w28, #C_OTHER, #0, eq
        b.ne    .Lwhite
.Lmarks:
        mov     w16, #C_OTHER
        bl      span
        mov     w16, #C_NEWLINE
        bl      span
        b       .Lemit
.Lletters:
        mov     w16, #C_LETTER
        bl      span
        b       .Lemit
.Lnumbers:
        .ifdef  Q3TOK                           // (Qwen3.5, Qwen3-4B: one number a piece)
        b       .Lemit
        .endif
        mov     w16, #2                         // two more at most
        mov     x9, x26
1:      cmp     x9, x20
        b.hs    2f
        bl      chr
        cmp     w10, #C_NUMBER
        b.ne    2f
        add     x9, x9, x11
        subs    w16, w16, #1
        b.ne    1b
2:      mov     x26, x9
        b       .Lemit
.Lwhite:
        mov     x9, x24                         // x26 after its last CR or LF,
        mov     x26, #0                         // x16 its last character
        mov     x16, #0
1:      cmp     x9, x20
        b.hs    2f
        bl      chr
        cmp     w10, #C_WHITE
        b.lo    2f
        mov     x16, x9
        add     x9, x9, x11
        cmp     w10, #C_NEWLINE
        csel    x26, x9, x26, eq
        b       1b
2:      cbnz    x26, .Lemit
        mov     x26, x9
        cmp     x9, x20
        b.hs    .Lemit
        .ifdef  CPM5_2B                         // (MiniCPM5-2B's file has the numbers cut
        cmp     w10, #C_NUMBER                  // out first: white space before one is
        b.eq    .Lemit                          // whole. tools/cpm5_export.py)
        .endif
        cmp     x16, x24
        csel    x26, x16, x9, hi

        .ifdef  Q3TOK                           // (Qwen3.5, Qwen3-4B: every piece is merged)
.Lemit: sub     x16, x26, x24
        .else
.Lemit: mov     w9, #0x9dc5                     // is the piece a token? FNV-1a
        movk    w9, #0x811c, lsl #16
        mov     w10, #0x0193
        movk    w10, #0x0100, lsl #16
        mov     x11, x24
1:      ldrb    w12, [x11], #1
        eor     w9, w9, w12
        mul     w9, w9, w10
        cmp     x11, x26
        b.lo    1b
        eor     w9, w9, w9, lsr #16
        and     w9, w9, #VT_MASK
        ldr     x13, [x23, #CTX_VT]
        ldr     x14, [x23, #CTX_TOK_OFFS]
        ldr     x15, [x23, #CTX_TOK_BYTES]
        sub     x16, x26, x24
2:      ldr     w0, [x13, x9, lsl #2]           // probe
        cmn     w0, #1
        b.eq    5f
        add     x1, x14, x0, lsl #2
        ldp     w2, w3, [x1]
        sub     w3, w3, w2
        cmp     x3, x16
        b.ne    4f
        add     x2, x15, x2
        mov     x4, #0
3:      ldrb    w5, [x2, x4]
        ldrb    w6, [x24, x4]
        cmp     w5, w6
        b.ne    4f
        add     x4, x4, #1
        cmp     x4, x16
        b.lo    3b
        str     w0, [x21], #4
        b       6f
4:      add     w9, w9, #1
        and     w9, w9, #VT_MASK
        b       2b
        .endif
5:      mov     x0, x24                         // no: its bytes, merged
        mov     x1, x16
        mov     x2, x21
        sub     x3, x22, x21
        lsr     x3, x3, #2
        bl      bpe
        add     x21, x21, x0, lsl #2
6:      mov     x19, x26
        b       .Lpiece
.Lend:  sub     x0, x21, x25
        lsr     x0, x0, #2
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// span: x26 on past every character of class w16. Uses x9-x15, x17.
span:   mov     x17, x30
        mov     x9, x26
1:      cmp     x9, x20
        b.hs    2f
        bl      chr
        cmp     w10, w16
        b.ne    2f
        add     x9, x9, x11
        b       1b
2:      mov     x26, x9
        ret     x17

// chr: the character at x9, which is below x20: w10 its class, x11 its
// bytes, w12 its code point. A byte that is not UTF-8's is a character of its
// own, of class C_OTHER and no code point. Uses x13-x15.
chr:    ldrb    w12, [x9]
        mov     x11, #1
        cmp     w12, #0x80
        b.lo    3f
        sub     w13, w12, #0xc0
        cmp     w13, #0x38
        b.hs    4f
        mov     x11, #2
        and     w14, w12, #0x1f
        cmp     w12, #0xe0
        b.lo    1f
        mov     x11, #3
        and     w14, w12, #0x0f
        cmp     w12, #0xf0
        b.lo    1f
        mov     x11, #4
        and     w14, w12, #0x07
1:      add     x13, x9, x11
        cmp     x13, x20
        b.hi    4f
        mov     x13, #1
2:      ldrb    w15, [x9, x13]
        and     w12, w15, #0xc0
        cmp     w12, #0x80
        b.ne    4f
        and     w15, w15, #0x3f
        orr     w14, w15, w14, lsl #6
        add     x13, x13, #1
        cmp     x13, x11
        b.lo    2b
        mov     w12, w14
        mov     w10, #C_OTHER
        lsr     w13, w12, #16
        cmp     w13, #0x11
        b.hs    5f
3:      ldr     x13, [x23, #CTX_CLS]            // its page, then its byte there
        lsr     w14, w12, #8
        ldrh    w14, [x13, x14, lsl #1]
        add     x13, x13, #CLS_PAGES & 0xfff000
        add     x13, x13, #CLS_PAGES & 0xfff
        add     x13, x13, x14, lsl #8
        and     w14, w12, #0xff
        ldrb    w10, [x13, x14]
5:      ret
4:      mov     x11, #1
        mov     w10, #C_OTHER
        mov     w12, #0x110000
        ret

// low: w12 a letter of either case to its small one; the long s is an s.
// Uses x13.
low:
        .ifndef Q3TOK                           // (Qwen3.5, Qwen3-4B: it is not)
        cmp     w12, #0x17f
        b.ne    1f
        mov     w12, #'s'
        ret
        .endif
1:      sub     w13, w12, #'A'
        cmp     w13, #25
        b.hi    2f
        orr     w12, w12, #0x20
2:      ret
        .endif

        .ifdef  TOK_BOS
// ----------------------------------------------------------------------------
// u64 tok_chat(const u8 *text, u64 len, u32 *out, u64 max, u64 think)
//   <|startoftext|><|im_start|>user\n TEXT <|im_end|>\n<|im_start|>assistant\n<think>
// followed, unless think is set, by </think>. The first token is a
// conversation's first; the caller drops it from a later turn.
// ----------------------------------------------------------------------------
fn tok_chat
        push2   x29, x30
        push2   x19, x20
        mov     x19, x2
        mov     x20, x4
        adr     x9, k_chat
        ldp     w10, w11, [x9]                  // the four tokens before the text
        stp     w10, w11, [x2]
        ldp     w10, w11, [x9, #8]
        stp     w10, w11, [x2, #8]
        add     x2, x2, #16
        sub     x3, x3, #16
        bl      tok_encode
        add     x0, x0, #4
        add     x10, x19, x0, lsl #2
        adr     x9, k_chat + 16
        .ifdef  CPM5                            // (MiniCPM5: <think> and a new line, or
        mov     w11, #7                         // an empty <think>\n\n</think>\n\n block)
        cbnz    x20, 1f
        mov     w11, #9
        add     x9, x9, #28
        .else
        mov     w11, #6                         // the six after it
        cbnz    x20, 1f
        mov     w11, #7                         // and the end of thinking
        .endif
1:      add     x0, x0, x11
2:      ldr     w12, [x9], #4
        str     w12, [x10], #4
        subs    w11, w11, #1
        b.ne    2b
        pop2    x19, x20
        pop2    x29, x30
        ret
        .else
// ----------------------------------------------------------------------------
// u64 tok_chat(const u8 *text, u64 len, u32 *out, u64 max, u64 think)
//   <|im_start|>user\n TEXT <|im_end|>\n<|im_start|>assistant\n
// followed, unless think is set, by an empty <think>\n\n</think>\n\n block
// (Qwen3.5: and by <think>\n if it is).
// ----------------------------------------------------------------------------
fn tok_chat
        push2   x29, x30
        push2   x19, x20
        mov     x19, x2
        mov     x20, x4
        adr     x9, k_chat
        ldp     w10, w11, [x9]                  // the three tokens before the text
        stp     w10, w11, [x2]
        ldr     w10, [x9, #8]
        str     w10, [x2, #8]
        add     x2, x2, #12
        sub     x3, x3, #16
        bl      tok_encode
        add     x0, x0, #3
        add     x10, x19, x0, lsl #2
        adr     x9, k_chat + 12
        .ifdef  Q35
        mov     w11, #7
        cbnz    x20, 1f
        mov     w11, #9
        add     x9, x9, #28
        .else
        mov     w11, #5                         // the five after it
        cbnz    x20, 1f
        mov     w11, #9                         // and the empty think block
        .endif
1:      add     x0, x0, x11
2:      ldr     w12, [x9], #4
        str     w12, [x10], #4
        subs    w11, w11, #1
        b.ne    2b
        pop2    x19, x20
        pop2    x29, x30
        ret
        .endif

// ----------------------------------------------------------------------------
// (const u8 *ptr, u64 len) tok_bytes(u64 id)
// ----------------------------------------------------------------------------
fn tok_bytes
        adrl    x9, g_ctx
        ldr     x10, [x9, #CTX_VOCAB]
        mov     x1, #0
        cmp     x0, x10
        b.hs    1f
        ldr     x10, [x9, #CTX_TOK_OFFS]
        add     x10, x10, x0, lsl #2
        ldp     w11, w12, [x10]
        sub     x1, x12, x11
        ldr     x0, [x9, #CTX_TOK_BYTES]
        add     x0, x0, x11
1:      ret

        .section .rodata
        .balign 8
k_ht_mult:      .quad   HT_MULT
        .ifdef  TOK_BOS
k_chat:         .word   TOK_BOS, TOK_IM_START, TOK_USER, TOK_NL
                .word   TOK_IM_END, TOK_NL, TOK_IM_START, TOK_ASSISTANT, TOK_NL
        .ifdef  CPM5
                .word   TOK_THINK_START, TOK_NL
                .word   TOK_IM_END, TOK_NL, TOK_IM_START, TOK_ASSISTANT, TOK_NL
                .word   TOK_THINK_START, TOK_NL2, TOK_THINK_END, TOK_NL2
        .else
                .word   TOK_THINK_START, TOK_THINK_END
        .endif
        .else
k_chat:         .word   TOK_IM_START, TOK_USER, TOK_NL
                .word   TOK_IM_END, TOK_NL, TOK_IM_START, TOK_ASSISTANT, TOK_NL
        .ifdef  Q35
                .word   TOK_THINK_START, TOK_NL
                .word   TOK_IM_END, TOK_NL, TOK_IM_START, TOK_ASSISTANT, TOK_NL
        .endif
                .word   TOK_THINK_START, TOK_NL2, TOK_THINK_END, TOK_NL2
        .endif

        .bss
        .balign 64
g_key:  .space  4 * MAX_TOKENS + 32             // a key for each pair, and eight more
