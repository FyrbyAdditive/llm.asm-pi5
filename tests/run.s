// ============================================================================
// tests/run.s -- the engine as a Linux program (test-time only).
//
//   run MODEL THREADS MAX_TOKENS THINK PROMPT
//
// One greedy chat turn, as upstream's run_inference does it: the reply's
// bytes and a newline on stdout; on stderr the token ids, in the oracle's
// format, for tests/parity.py:
//   PROMPT_TOKENS:1,2,3
//   GEN_TOKENS:4,5,6
// Exit status 0, or 1 for a bad command line or model.
//
// With MAX_TOKENS 0, the prompt both ways instead: through forward_n in
// batches, then a token at a time through forward. forward_n has to take
// what it says it takes, a batch at most, and leave the context's buffers
// where they were; the logits after the last token and every byte of the
// key and value cache have to come out the same both ways. On stderr SAME or
// DIFFERENT after the prompt's tokens; exit status 0 or 1.
//
// With THINK 2 or 3, PROMPT is token ids with commas between them, a
// conversation up to where a reply starts: they go as they are, no tokenizer.
// A slash in the place of a comma starts a new part, and the parts go in
// turn as a prompt does, through forward_n in batches, and a token at a time
// through forward: THINK 3 starts with a prompt, THINK 2 with single tokens
// (tests/lfm3_record.py), and every logit is asked for, where a greedy pick
// otherwise asks for the largest alone. Then a third line on stderr, a
// number for each time logits were taken, the same for the same bits: after
// each prompt, after each token that went alone, and at each pick of the
// reply:
//   LOGITS:7,8,9
// Assembled with MTP (the images for a file with a head, D29 and D31), the
// reply is decoded as generate does it there, a token with the head's
// guesses a pass, and a line more says how many guesses were made and how
// many were the token that came:
//   GUESSES:10,7
// Assembled with NGRAM (MiniCPM5-1B's image, D33), the reply is decoded as
// generate does it there as well: a token with the two that followed it and
// the one before it the last time, or else with what its table has, one
// guess or two or none (engine/ngram.s), and the same line more.
// With THINK 4, in the build for LFM3 with our head (LFM3_MTP; D31, D36),
// the head alone, for tests/lfm3_head.py: PROMPT names a file of records,
// each two u32, how many tokens and flags, then the tokens, a conversation
// whose last token is the newest pick; and then three streams of dim floats,
// the model's at the row that token was picked from: after its final norm
// and after the two layers the head takes. With bit 31 of the flags there
// are no streams: the tokens but the last go through the model as a prompt,
// and the streams are what the engine kept of that. head_n is called with
// the flags' low byte, and a line on stderr for each record has how many
// guesses it made, how many tokens the last guess was read from, the
// guesses, the first four values' bits of the last vector the head gave the
// output layer, those tokens and their logits' bits, and the first sixteen
// values' bits of each of the three streams:
//   HEAD:2,66,11,12,1065353216,...
// An exclamation mark in the place of a slash ends a prompt that is taken
// back, as generate (kernel.s) takes back one that is stopped: it goes in, in
// batches, and the part after it starts at the position it started at. No
// logits are taken after it, and it is no part in the count of parts.
//
// This file supplies what the image gets from its platform: arena_alloc,
// cpu_off, and thread start; and g_arena, of which Qwen3.5's model_init
// reads where the arena is for a line of RAM's addresses (engine/q35.s):
// here it has no end, so no line. Buffers are filled with 0xff before use, so an
// engine that read memory it had not written would not get zeros by luck.
// The threads run smp.s's own worker loop.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "engine/constants.inc"

        .equ    SYS_OPENAT, 56
        .equ    SYS_WRITE, 64
        .equ    SYS_FSTAT, 80
        .equ    SYS_EXIT, 93
        .equ    SYS_EXIT_GROUP, 94
        .equ    SYS_CLONE, 220
        .equ    SYS_MMAP, 222
        .equ    CLONE_THREAD_FLAGS, 0x50f00     // VM FS FILES SIGHAND THREAD SYSVSEM
        .equ    STACK, 1 << 16
        .equ    CONTEXT, 2048                   // the oracle's default
        .equ    POOL_THREADS, 8                 // smp.s

        .text
        .global _start
_start: ldr     x9, [sp]
        cmp     x9, #6
        b.ne    fail
        add     x28, sp, #16                    // argv[1..]

        mov     x0, #-100                       // map the model
        ldr     x1, [x28]
        mov     x2, #0
        mov     x8, #SYS_OPENAT
        svc     #0
        tbnz    x0, #63, fail
        mov     x19, x0
        adrl    x1, scratch
        mov     x8, #SYS_FSTAT
        svc     #0
        adrl    x9, scratch
        ldr     x20, [x9, #48]                  // st_size
        mov     x0, #0
        mov     x1, x20
        mov     x2, #1                          // PROT_READ
        mov     x3, #2                          // MAP_PRIVATE
        mov     x4, x19
        mov     x5, #0
        mov     x8, #SYS_MMAP
        svc     #0
        tbnz    x0, #63, fail
        mov     x1, x20
        mov     x2, #CONTEXT
        bl      model_init
        cbnz    x0, fail

        ldr     x0, [x28, #8]                   // threads
        bl      number
        mov     x21, x0
        adrl    x9, g_pool
        str     x21, [x9, #POOL_THREADS]
        mov     x22, #1
1:      cmp     x22, x21
        b.hs    2f
        mov     x0, #STACK
        bl      map
        add     x1, x0, #STACK
        str     x22, [x1, #-16]!                // the thread's number, on its stack
        mov     x0, #CLONE_THREAD_FLAGS & 0xffff
        movk    x0, #CLONE_THREAD_FLAGS >> 16, lsl #16
        mov     x2, #0
        mov     x3, #0
        mov     x4, #0
        mov     x8, #SYS_CLONE
        svc     #0
        cbnz    x0, 11f
        ldr     x0, [sp]                        // in the new thread
        b       smp_worker
11:     add     x22, x22, #1
        b       1b

2:      ldr     x0, [x28, #16]                  // max tokens
        bl      number
        mov     x23, x0
        ldr     x0, [x28, #24]                  // think
        bl      number
        mov     x4, x0
        mov     x20, #0
        .ifdef  LFM3_MTP
        cmp     x4, #4
        b.eq    states
        .endif
        cmp     x4, #2
        b.hs    ids
        ldr     x0, [x28, #32]                  // prompt
        mov     x1, #0
3:      ldrb    w9, [x0, x1]
        add     x1, x1, #1
        cbnz    w9, 3b
        sub     x1, x1, #1
        adrl    x19, g_ctx
        ldr     x2, [x19, #CTX_PROMPT]
        mov     x3, #MAX_TOKENS
        bl      tok_chat
        mov     x24, x0                         // prompt tokens
        adr     x0, s_prompt
        ldr     x1, [x19, #CTX_PROMPT]
        mov     x2, x24
        bl      csv

        cbz     x23, both
        mov     x25, #0                         // pos
4:      ldr     x9, [x19, #CTX_PROMPT]          // prefill, a batch at a time
        add     x0, x9, x25, lsl #2
        sub     x1, x24, x25
        mov     x2, x25
        mov     x3, #2                          // logits for the last one, for a greedy pick
        mov     x4, x25                         // (LFM3: how far into the turn)
        bl      forward_n
        add     x25, x25, x0
        cmp     x25, x24
        b.lo    4b

decode: mov     x26, #0                         // tokens generated
        .ifdef  MTP
        mov     x21, #0                         // the last pass's first position, and its last
        mov     x22, #0                         // guess's; guesses made, and right
        mov     x24, #0
        mov     x28, #0
        .endif
        .ifdef  NGRAM
        mov     x21, #0                         // the same four
        mov     x22, #0
        mov     x24, #0
        mov     x28, #0
        .endif
        cbnz    x20, 52f                        // (the ids' last logits are noted)
5:      bl      note
52:     ldr     x0, [x19, #CTX_LOGITS]          // decode, greedy
        ldr     x1, [x19, #CTX_VOCAB]
        bl      argmax
        mov     x27, x0
        ldp     x9, x10, [x19, #CTX_EOS_1]
        cmp     x26, x23
        ccmp    x27, x9, #4, lo
        ccmp    x27, x10, #4, ne
        b.eq    6f                              // enough, or end of turn
        ldr     x9, [x19, #CTX_GEN]
        str     w27, [x9, x26, lsl #2]
        add     x26, x26, #1
        mov     x0, x27
        bl      tok_bytes
        mov     x2, x1
        mov     x1, x0
        mov     x0, #1
        bl      write
        ldr     x9, [x19, #CTX_MAX_SEQ]
        cmp     x26, x23
        ccmp    x25, x9, #2, lo
        b.hs    6f                              // enough, or the context is full
        .ifdef  MTP
        ldr     x11, [x19, #CTX_HIST]           // as generate (kernel.s) does with the
        cmp     x25, x22                        // head: the last pass's row, if it guessed
        b.hi    53f                             // this token here
        ldr     w12, [x11, x25, lsl #2]
        cmp     w12, w27
        b.ne    53f
        add     x28, x28, #1
        b       55f
53:     str     w27, [x11, x25, lsl #2]         // or a pass: the head's rows for what the
        mov     x0, x25                         // picks agreed to, its guesses, and the
        mov     x1, #1                          // token with them through the trunk
        mov     x2, #1
        cbz     x21, 54f
        add     x0, x21, #1
        sub     x1, x25, x21
        mov     x2, #7
54:     bl      head_n
        add     x24, x24, x0
        add     x1, x0, #1
        mov     x21, x25
        add     x22, x25, x0
        ldr     x11, [x19, #CTX_HIST]
        add     x0, x11, x25, lsl #2
        mov     x2, x25
        mov     x3, #4
        mov     x4, #0
        bl      forward_n
55:     sub     x0, x25, x21
        cmp     x20, #0                         // every logit, if they are noted
        mov     x1, #1
        cinc    x1, x1, eq
        bl      row_logits
        .else
        .ifdef  NGRAM
        ldr     x11, [x19, #CTX_HIST]           // as generate (kernel.s) does: the last
        cmp     x25, x22                        // pass's row, if it guessed this token
        b.hi    53f                             // here
        ldr     w12, [x11, x25, lsl #2]
        cmp     w12, w27
        b.ne    53f
        add     x28, x28, #1
        b       57f
53:     add     x0, x11, x25, lsl #2            // or a pass: the token, and the two that
        str     w27, [x0]                       // followed it and the one before it the
        mov     x1, #3                          // last time they came together,
        ldur    w13, [x0, #-4]
        mov     x14, x0
54:     sub     x14, x14, #4
        cmp     x14, x11
        b.ls    55f
        ldp     w15, w16, [x14, #-4]
        cmp     w16, w27
        ccmp    w15, w13, #0, eq
        b.ne    54b
        ldr     w15, [x14, #4]
        str     w15, [x0, #4]
        ldr     w15, [x14, #8]
        str     w15, [x0, #8]
        b       56f
55:     add     x1, x25, #1                     // or else what the table has after the
        bl      ngram_guess                     // last three (engine/ngram.s)
        add     x1, x0, #1
        ldr     x11, [x19, #CTX_HIST]
        add     x0, x11, x25, lsl #2
56:     ldr     x15, [x19, #CTX_MAX_SEQ]
        sub     x15, x15, x25
        cmp     x15, x1
        csel    x1, x15, x1, lo
        mov     x21, x25
        add     x22, x25, x1
        sub     x22, x22, #1
        add     x24, x24, x1
        sub     x24, x24, #1
        mov     x2, x25
        mov     x3, #4
        mov     x4, #0
        bl      forward_n
57:     sub     x0, x25, x21
        cmp     x20, #0                         // every logit, if they are noted
        mov     x1, #1
        cinc    x1, x1, eq
        bl      row_logits
        .else
        mov     x0, x27
        mov     x1, x25
        cmp     x20, #0                         // every logit, if they are noted
        mov     x2, #1
        cinc    x2, x2, eq
        bl      forward
        .endif
        .endif
        add     x25, x25, #1
        b       5b
6:      mov     x0, #1
        adr     x1, s_nl
        mov     x2, #1
        bl      write
        adr     x0, s_gen
        ldr     x1, [x19, #CTX_GEN]
        mov     x2, x26
        bl      csv
        .ifdef  MTP
        adrl    x1, scratch
        stp     w24, w28, [x1]
        adr     x0, s_guess
        mov     x2, #2
        bl      csv
        .endif
        .ifdef  NGRAM
        adrl    x1, scratch
        stp     w24, w28, [x1]
        adr     x0, s_guess
        mov     x2, #2
        bl      csv
        .endif
        cbz     x20, 7f
        adr     x0, s_sums
        adrl    x1, sums
        ldr     w2, [x1, #-4]
        bl      csv
7:      bl      smp_stop
        mov     x0, #0
        b       exit

// note: the logits' number, after the ones before it: the sum of the running
// sums of their words.
note:   ldr     x0, [x19, #CTX_LOGITS]
        ldr     x1, [x19, #CTX_VOCAB]
        mov     w9, #0
        mov     w10, #0
1:      ldr     w11, [x0], #4
        add     w9, w9, w11
        add     w10, w10, w9
        subs    x1, x1, #1
        b.ne    1b
        adrl    x9, sums
        ldr     w11, [x9, #-4]
        str     w10, [x9, x11, lsl #2]
        add     w11, w11, #1
        str     w11, [x9, #-4]
        ret
fail:   mov     x0, #1
exit:   mov     x8, #SYS_EXIT_GROUP
        svc     #0

// ids: the prompt is its token ids, in parts: x20 THINK, x22 the end of the
// part in hand, x26 its number, x21 its first position, x27 the tokens and
// x28 the parts taken back.
ids:    mov     x20, x4
        adrl    x19, g_ctx
        ldr     x0, [x28, #32]
        ldr     x10, [x19, #CTX_PROMPT]
        adrl    x15, parts
        mov     x24, #0
        mov     x16, #0
        mov     x13, #10
1:      mov     x11, #0
2:      ldrb    w12, [x0], #1
        subs    w14, w12, #'0'                  // a comma, a slash or the end is
        b.lo    3f                              // below it
        madd    x11, x11, x13, x14
        b       2b
3:      str     w11, [x10, x24, lsl #2]
        add     x24, x24, #1
        cmp     w12, #','
        b.eq    1b
        cmp     w12, #'!'
        cset    w14, eq
        orr     w14, w24, w14, lsl #31
        str     w14, [x15, x16, lsl #2]         // a part ends here (bit 31: taken back)
        add     x16, x16, #1
        cbnz    w12, 1b
        adr     x0, s_prompt
        ldr     x1, [x19, #CTX_PROMPT]
        mov     x2, x24
        bl      csv
        mov     x25, #0
        mov     x26, #0
        mov     x27, #0
        mov     x28, #0
4:      adrl    x15, parts
        ldr     w22, [x15, x26, lsl #2]
        tst     w22, #0x80000000
        and     x22, x22, #0x7fffffff
        sub     x22, x22, x27                   // the position it ends at
        b.ne    41f                             // one to take back goes as a prompt
        add     x9, x26, x20
        sub     x9, x9, x28
        tbz     x9, #0, 6f
41:     mov     x21, x25                        // a prompt: in batches
5:      ldr     x9, [x19, #CTX_PROMPT]
        add     x9, x9, x27, lsl #2
        add     x0, x9, x25, lsl #2
        sub     x1, x22, x25
        mov     x2, x25
        mov     x3, #1
        sub     x4, x25, x21
        bl      forward_n
        add     x25, x25, x0
        cmp     x25, x22
        b.lo    5b
        adrl    x15, parts
        ldr     w9, [x15, x26, lsl #2]
        tbz     w9, #31, 51f
        sub     x9, x25, x21                    // taken back: as if never given
        add     x27, x27, x9
        add     x28, x28, #1
        mov     x25, x21
        b       7f
51:     bl      note
        b       7f
6:      ldr     x9, [x19, #CTX_PROMPT]          // a token at a time
        add     x9, x9, x27, lsl #2
        ldr     w0, [x9, x25, lsl #2]
        mov     x1, x25
        add     x25, x25, #1
        mov     x2, #1
        bl      forward
        bl      note
        cmp     x25, x22
        b.lo    6b
7:      add     x26, x26, #1
        add     x9, x25, x27
        cmp     x9, x24
        b.lo    4b
        b       decode

        .ifdef  LFM3_MTP
// states: the head on a file of records (THINK 4). x20 the record in hand,
// x24 the file's end, x21 its tokens, x22 its flags, x23 dim, x26 the
// tokens gone through the model, x27 head_n's count, x28 the line's length.
states: adrl    x19, g_ctx
        mov     x0, #-100
        ldr     x1, [x28, #32]
        mov     x2, #0
        mov     x8, #SYS_OPENAT
        svc     #0
        tbnz    x0, #63, fail
        mov     x4, x0
        adrl    x1, scratch
        mov     x8, #SYS_FSTAT
        svc     #0
        adrl    x9, scratch
        ldr     x24, [x9, #48]
        mov     x0, #0
        mov     x1, x24
        mov     x2, #1
        mov     x3, #2
        mov     x5, #0
        mov     x8, #SYS_MMAP
        svc     #0
        tbnz    x0, #63, fail
        mov     x20, x0
        add     x24, x0, x24
        ldr     x23, [x19, #CTX_DIM]
1:      cmp     x20, x24
        b.hs    9f
        ldp     w21, w22, [x20], #8
        ldr     x11, [x19, #CTX_HIST]
        mov     x13, #0
2:      ldr     w14, [x20], #4
        str     w14, [x11, x13, lsl #2]
        add     x13, x13, #1
        cmp     x13, x21
        b.lo    2b
        tbnz    w22, #31, 4f
        ldr     x12, [x19, #CTX_HP]             // the record's streams: the kept one's
        mov     x13, x23                        // place, and a pass's first row's two
        bl      take
        ldr     x12, [x19, #CTX_TAPS]
        str     x12, [x19, #CTX_HTAP]
        lsl     x13, x23, #1
        bl      take
        b       6f
4:      mov     x26, #0                         // or the model's own: a prompt, in batches
5:      ldr     x9, [x19, #CTX_HIST]
        add     x0, x9, x26, lsl #2
        sub     x1, x21, #1
        sub     x1, x1, x26
        mov     x2, x26
        mov     x3, #2
        mov     x4, x26
        bl      forward_n
        add     x26, x26, x0
        sub     x9, x21, #1
        cmp     x26, x9
        b.lo    5b
6:      ldr     x9, [x19, #CTX_HK]
        str     wzr, [x9]
        sub     x0, x21, #1
        mov     x1, #1
        and     x2, x22, #0xff
        bl      head_n
        mov     x27, x0
        adrl    x9, parts                       // the line
        ldr     x10, [x19, #CTX_HK]
        ldr     w11, [x10]
        stp     w27, w11, [x9]
        mov     x28, #2
        ldr     x12, [x19, #CTX_HIST]
        add     x12, x12, x21, lsl #2
        mov     x13, x27
        bl      put
        ldr     x12, [x19, #CTX_XB]
        mov     x13, #4
        bl      put
        ldr     x10, [x19, #CTX_HK]
        ldr     w13, [x10]
        add     x12, x10, #HK_TOK
        bl      put
        ldr     x10, [x19, #CTX_HK]
        ldr     w13, [x10]
        add     x12, x10, #HK_VAL
        bl      put
        ldr     x12, [x19, #CTX_HP]
        mov     x13, #16
        bl      put
        ldr     x12, [x19, #CTX_HTAP]
        mov     x13, #16
        bl      put
        ldr     x12, [x19, #CTX_HTAP]
        add     x12, x12, x23, lsl #2
        mov     x13, #16
        bl      put
        adr     x0, s_head
        adrl    x1, parts
        mov     x2, x28
        bl      csv
        b       1b
9:      bl      smp_stop
        mov     x0, #0
        b       exit

// take: x13 words of the record to x12. put: x13 words from x12 to the line.
take:   cbz     x13, 2f
1:      ldr     w14, [x20], #4
        str     w14, [x12], #4
        subs    x13, x13, #1
        b.ne    1b
2:      ret
put:    adrl    x9, parts
        cbz     x13, 2f
1:      ldr     w14, [x12], #4
        str     w14, [x9, x28, lsl #2]
        add     x28, x28, #1
        subs    x13, x13, #1
        b.ne    1b
2:      ret
        .endif

// both: the prompt's x24 tokens in batches, then one at a time.
// x20, x21, x22 the first way's logits, keys and values; x25 pos, x26 where
// the context's buffers were, x27 passes.
both:   ldr     x26, [x19, #CTX_X]
        mov     x25, #0
        mov     x27, #0
1:      ldr     x9, [x19, #CTX_PROMPT]
        add     x0, x9, x25, lsl #2
        sub     x1, x24, x25
        mov     x2, x25
        mov     x3, #1
        bl      forward_n
        add     x25, x25, x0
        add     x27, x27, #1
        cmp     x25, x24
        b.lo    1b
        b.ne    differ
        add     x9, x24, #BATCH - 1             // as many passes as batches
        mov     x10, #BATCH
        udiv    x9, x9, x10
        cmp     x27, x9
        b.ne    differ
        ldr     x9, [x19, #CTX_X]
        cmp     x9, x26
        b.ne    differ
        bl      sizes
        ldr     x0, [x19, #CTX_LOGITS]
        mov     x1, x9
        bl      keep
        mov     x20, x0
        bl      sizes
        ldr     x0, [x19, #CTX_K_CACHE]
        mov     x1, x10
        bl      keep
        mov     x21, x0
        bl      sizes
        ldr     x0, [x19, #CTX_V_CACHE]
        mov     x1, x10
        bl      keep
        mov     x22, x0

        mov     x25, #0
2:      ldr     x9, [x19, #CTX_PROMPT]
        ldr     w0, [x9, x25, lsl #2]
        mov     x1, x25
        add     x25, x25, #1
        cmp     x25, x24
        cset    x2, eq                          // logits after the last
        bl      forward
        cmp     x25, x24
        b.lo    2b
        ldr     x9, [x19, #CTX_X]
        cmp     x9, x26
        b.ne    differ
        bl      sizes
        ldr     x0, [x19, #CTX_LOGITS]
        mov     x1, x20
        mov     x2, x9
        bl      same
        bl      sizes
        ldr     x0, [x19, #CTX_K_CACHE]
        mov     x1, x21
        mov     x2, x10
        bl      same
        bl      sizes
        ldr     x0, [x19, #CTX_V_CACHE]
        mov     x1, x22
        mov     x2, x10
        bl      same
        mov     x0, #2
        adr     x1, s_same
        mov     x2, #5
        bl      write
        bl      smp_stop
        mov     x0, #0
        b       exit
differ: mov     x0, #2
        adr     x1, s_differ
        mov     x2, #10
        bl      write
        b       fail

// sizes: x9 = the logits' bytes, x10 = the bytes of the key cache, and of the
// value cache.
sizes:  ldr     x9, [x19, #CTX_VOCAB]
        lsl     x9, x9, #2
        ldr     x10, [x19, #CTX_N_LAYERS]
        ldr     x11, [x19, #CTX_KV_DIM]
        mul     x10, x10, x11
        ldr     x11, [x19, #CTX_MAX_SEQ]
        mul     x10, x10, x11
        lsl     x10, x10, #2
        ret

// keep: x0 = a copy of the x1 bytes at x0 (a multiple of 8), which are then
// filled with 0xff as fresh memory is.
keep:   stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        mov     x0, x1
        bl      map
        mov     x9, #0
        mov     x11, #-1
1:      ldr     x10, [x19, x9]
        str     x10, [x0, x9]
        str     x11, [x19, x9]
        add     x9, x9, #8
        cmp     x9, x20
        b.lo    1b
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// same: the x2 bytes at x0 and at x1 (a multiple of 8) are equal, or differ.
same:   mov     x9, #0
1:      ldr     x10, [x0, x9]
        ldr     x11, [x1, x9]
        cmp     x10, x11
        b.ne    differ
        add     x9, x9, #8
        cmp     x9, x2
        b.lo    1b
        ret

// number: x0 = the decimal number in the string x0.
number: mov     x9, x0
        mov     x0, #0
        mov     x10, #10
1:      ldrb    w11, [x9], #1
        subs    w11, w11, #'0'
        b.lo    2f
        cmp     w11, #9
        b.hi    2f
        madd    x0, x0, x10, x11
        b       1b
2:      ret

// write: all x2 bytes at x1 to file x0.
write:  mov     x9, x0
1:      cbz     x2, 2f
        mov     x0, x9
        mov     x8, #SYS_WRITE
        svc     #0
        cmp     x0, #0
        b.le    fail
        add     x1, x1, x0
        sub     x2, x2, x0
        b       1b
2:      ret

// csv: to stderr, the string x0, then x2 token ids from x1, then a newline.
csv:    stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x1
        mov     x20, x2
        mov     x1, x0
        mov     x2, #0
1:      ldrb    w9, [x1, x2]
        add     x2, x2, #1
        cbnz    w9, 1b
        sub     x2, x2, #1
        mov     x0, #2
        bl      write
        mov     x21, #0
2:      cmp     x21, x20
        b.hs    5f
        ldr     w9, [x19, x21, lsl #2]
        adrl    x1, scratch + 32
        mov     x10, #10
        mov     x2, #0
        cbz     x21, 3f
        mov     w11, #','
3:      udiv    x12, x9, x10                    // digits, last first
        msub    x13, x12, x10, x9
        add     w13, w13, #'0'
        strb    w13, [x1, #-1]!
        add     x2, x2, #1
        mov     x9, x12
        cbnz    x9, 3b
        cbz     x21, 4f
        strb    w11, [x1, #-1]!
        add     x2, x2, #1
4:      mov     x0, #2
        bl      write
        add     x21, x21, #1
        b       2b
5:      mov     x0, #2
        adr     x1, s_nl
        mov     x2, #1
        bl      write
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// map: x0 = x0 bytes of fresh memory, page aligned.
map:    mov     x1, x0
        mov     x0, #0
        mov     x2, #3                          // PROT_READ | PROT_WRITE
        mov     x3, #0x22                       // MAP_PRIVATE | MAP_ANONYMOUS
        mov     x4, #-1
        mov     x5, #0
        mov     x8, #SYS_MMAP
        svc     #0
        tbnz    x0, #63, fail
        ret

// void *arena_alloc(u64 bytes): fresh memory, every byte 0xff.
        .global arena_alloc
arena_alloc:
        push2   x29, x30
        add     x0, x0, #63
        and     x0, x0, #~63
        mov     x10, x0
        bl      map
        mov     x9, #-1
        mov     x11, x0
1:      stp     x9, x9, [x11], #16
        subs    x10, x10, #16
        b.hi    1b
        pop2    x29, x30
        ret

// cpu_off: a worker's way out.
        .global cpu_off
cpu_off:
        mov     x0, #0
        mov     x8, #SYS_EXIT
        svc     #0

s_prompt:       .asciz  "PROMPT_TOKENS:"
s_gen:          .asciz  "GEN_TOKENS:"
s_sums:         .asciz  "LOGITS:"
        .ifdef  MTP
s_guess:        .asciz  "GUESSES:"
        .endif
        .ifdef  LFM3_MTP
s_head:         .asciz  "HEAD:"
        .endif
        .ifdef  NGRAM
s_guess:        .asciz  "GUESSES:"
        .endif
s_nl:           .asciz  "\n"
s_same:         .asciz  "SAME\n"
s_differ:       .asciz  "DIFFERENT\n"
        .balign 4

        .bss
        .balign 16
        .global g_arena
g_arena:        .space  16                      // next free byte, end (runtime.s): none
                .space  12
                .space  4                       // how many
sums:           .space  (MAX_TOKENS + 1) * 4
parts:          .space  MAX_TOKENS * 4
scratch:        .space  256
