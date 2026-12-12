// ============================================================================
// tests/ser.s -- serial.s as a Linux program, a script for its UART
// (test-time only).
//
//   ser < SCRIPT > BYTES
//
// serial_init(4, 2048) is called. Then SCRIPT's words of two bytes, in order:
// 0xffff calls serial_busy and 0xfffe serial_idle; any other word is what
// llm_getc gives next: a byte, or 0x100, the UART has lost bytes. A call finds
// the words before it that no earlier call took.
//
// BYTES: everything serial.s sent, as llm_putc got it.
//
// llm_getc, llm_putc and generate are here. generate fills in its record from
// what it was called with: the text's length (4 bytes), max_tokens (2), the
// flags (2), the temperature and top-p as given (4 each), the sum of the
// text's bytes (4), and 0x44332210 with what one call of its poll routine
// answered in bit 0; and returns 0.
//
// Exit status 0; 1 for a script that cannot be, or if serial_busy does not
// return 0.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"

        .equ    SYS_READ, 63
        .equ    SYS_WRITE, 64
        .equ    SYS_EXIT_GROUP, 94

        .equ    IN_MAX, 1 << 22
        .equ    OUT_MAX, 1 << 22

        .text
        .global _start
_start: adrl    x19, g_in                       // the script
        mov     x20, #0
1:      mov     x0, #0
        add     x1, x19, x20
        mov     x2, #IN_MAX
        sub     x2, x2, x20
        mov     x8, #SYS_READ
        svc     #0
        cmp     x0, #0
        b.lt    fail
        add     x20, x20, x0
        b.ne    1b
        tbnz    x20, #0, fail
        add     x20, x19, x20                   // its end

        adrl    x9, g_q
        stp     x19, x19, [x9]
        mov     x0, #4
        mov     x1, #2048
        bl      serial_init
2:      cmp     x19, x20
        b.hs    4f
        ldrh    w21, [x19], #2
        mov     w9, #0xfffe
        cmp     w21, w9
        b.lo    2b
        adrl    x9, g_q                         // a call: it may take what came
        sub     x10, x19, #2                    // before it
        str     x10, [x9, #8]
        b.eq    3f
        bl      serial_busy
        cbnz    x0, fail
        b       2b
3:      bl      serial_idle
        b       2b

4:      adrl    x25, g_out                      // what was sent
        ldr     x26, [x25], #8
5:      cbz     x26, 6f
        mov     x0, #1
        mov     x1, x25
        mov     x2, x26
        mov     x8, #SYS_WRITE
        svc     #0
        cmp     x0, #0
        b.le    fail
        add     x25, x25, x0
        sub     x26, x26, x0
        b       5b
6:      mov     x0, #0
        b       exit
fail:   mov     x0, #1
exit:   mov     x8, #SYS_EXIT_GROUP
        svc     #0

// The UART's receiver, as drivers.s gives it: x0 the next word, or -1; x9 and
// x10 are its own.
fn llm_getc
1:      adrl    x9, g_q
        ldp     x0, x10, [x9]
        cmp     x0, x10
        b.hs    2f
        ldrh    w10, [x0], #2
        str     x0, [x9]
        mov     w0, w10
        mov     w9, #0xfffe
        cmp     w0, w9
        b.hs    1b                              // an earlier call's mark
        mov     x9, #0xaaaaaaaaaaaaaaaa
        mov     x10, #0xaaaaaaaaaaaaaaaa
        ret
2:      mov     x0, #-1
        mov     x9, #0xaaaaaaaaaaaaaaaa
        mov     x10, #0xaaaaaaaaaaaaaaaa
        ret

// Its transmitter: x9, x10 and x12 are its own.
fn llm_putc
        adrl    x9, g_out
        ldr     x10, [x9]
        cmp     x10, #OUT_MAX
        b.hs    fail
        add     x12, x9, x10
        strb    w0, [x12, #8]
        add     x10, x10, #1
        str     x10, [x9]
        mov     x9, #0xaaaaaaaaaaaaaaaa
        mov     x10, #0xaaaaaaaaaaaaaaaa
        mov     x12, #0xaaaaaaaaaaaaaaaa
        ret

// The generation, as kernel.s's is called: x0 text, x1 its length, x2
// max_tokens, x3 flags, s0 temperature, s1 top-p, x6 its poll routine, x7 the
// record.
fn generate
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x7
        str     w1, [x7]
        strh    w2, [x7, #4]
        strh    w3, [x7, #6]
        str     s0, [x7, #8]
        str     s1, [x7, #12]
        mov     w9, #0
1:      cbz     x1, 2f
        ldrb    w10, [x0], #1
        add     w9, w9, w10
        sub     x1, x1, #1
        b       1b
2:      str     w9, [x7, #16]
        blr     x6
        cmp     x0, #1
        b.hi    fail
        mov     w9, #0x2210
        movk    w9, #0x4433, lsl #16
        orr     w9, w9, w0
        str     w9, [x19, #20]
        mov     x0, #0
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

        .bss
        .balign 8
g_q:    .space  16                              // the next word; the call's mark
g_out:  .space  8 + OUT_MAX                     // bytes so far, the bytes
g_in:   .space  IN_MAX
