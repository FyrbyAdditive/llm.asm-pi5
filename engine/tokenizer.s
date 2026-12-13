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
// not merge keeps the table's empty rank and has its top bit set. A merge
// moves the tokens and keys after it down one, the keys counting one less,
// and looks up the two pairs the new token is in.
// x2 tokens, x3 a pair's place, x10 the table, x11 keys, x12 n, x16 the
// hash's multiplier, x17 the return address, v7 all ones.
// ----------------------------------------------------------------------------
        .if     MAX_TOKENS > 1 << 13
        .error  "a pair's place is 13 bits of its key"
        .endif
fn tok_encode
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
        tbnz    w13, #31, 8f                    // nothing left to merge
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

// ----------------------------------------------------------------------------
// u64 tok_chat(const u8 *text, u64 len, u32 *out, u64 max, u64 think)
//   <|im_start|>user\n TEXT <|im_end|>\n<|im_start|>assistant\n
// followed, unless think is set, by an empty <think>\n\n</think>\n\n block.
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
        mov     w11, #5                         // the five after it
        cbnz    x20, 1f
        mov     w11, #9                         // and the empty think block
1:      add     x0, x0, x11
2:      ldr     w12, [x9], #4
        str     w12, [x10], #4
        subs    w11, w11, #1
        b.ne    2b
        pop2    x19, x20
        pop2    x29, x30
        ret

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
k_chat:         .word   TOK_IM_START, TOK_USER, TOK_NL
                .word   TOK_IM_END, TOK_NL, TOK_IM_START, TOK_ASSISTANT, TOK_NL
                .word   TOK_THINK_START, TOK_NL2, TOK_THINK_END, TOK_NL2

        .bss
        .balign 64
g_key:  .space  4 * MAX_TOKENS + 32             // a key for each pair, and eight more
