// ============================================================================
// tests/rp1.s -- fan.s as a Linux program, RAM where RP1's registers are
// (test-time only).
//
//   rp1 < SCRIPT > ANSWERS
//
// The three pages of RP1 that fan.s has business in are mapped where
// board.inc puts them and hold what the firmware leaves there. fan_init is
// called. Then SCRIPT's records, 16 bytes each: the time in ns (8), the
// temperature the firmware is to give, in thousandths of a degree (4), and
// the turns a minute for RP1's register (4); for each, fan_poll.
//
// ANSWERS, words of four bytes. After fan_init: PWM1's clock control, the PWM
// block's first register, channel 3's control, range and duty, GPIO 45's
// function. For each record: channel 3's duty, the block's first register (0
// before each fan_poll), how often the firmware has been asked for the
// temperature, how often for the ARM clock's limit, how often to set its
// rate, the rate last asked for, how often the watchdog has been fed, and
// what fan_poll returned (two words).
//
// timer_ns, mbox and wdog are here, and spoil every register the real ones
// may. The firmware's limit is LIMIT and a thousand more each time it is
// asked, and it sets seven more than the rate it is asked for.
//
// Exit status 0; 1 for a script that cannot be, or no page where RP1 is; 2 if
// a routine changed a register it has to keep, or sp; 3 if the firmware was
// asked for anything but the temperature, the ARM clock's limit or to set the
// ARM clock's rate.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"

        .equ    SYS_READ, 63
        .equ    SYS_WRITE, 64
        .equ    SYS_EXIT_GROUP, 94
        .equ    SYS_MMAP, 222

        .equ    IN_MAX, 1 << 16
        .equ    LIMIT, 3000000000
        .equ    RP1, 0x1c00000000
        .equ    CLOCKS, RP1 + 0x18000
        .equ    PWM1, RP1 + 0x9c000
        .equ    PINS2, RP1 + 0xd8000

// what both keep; what fan_init keeps besides
        .macro  kept op
        .irp    n, 3, 4, 5, 6, 7, 8, 16, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29
        \op     \n
        .endr
        .endm
        .macro  kept2 op
        .irp    n, 1, 2, 12, 13, 14, 15
        \op     \n
        .endr
        .endm
        .macro  mark n
        mov     x\n, #\n
        movk    x\n, #0xa5a5, lsl #48
        .endm
        .macro  check n
        mov     x9, #\n
        movk    x9, #0xa5a5, lsl #48
        cmp     x\n, x9
        b.ne    spoiled
        .endm
        .macro  spoil from, to
        .irp    n, 9, 10, 11, 12, 13, 14
        .if     \n >= \from && \n <= \to
        mov     x\n, #0xaaaaaaaaaaaaaaaa
        .endif
        .endr
        .endm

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
        tst     x20, #15
        b.ne    fail

        adr     x21, t_pages                    // RP1
        mov     x22, #3
2:      ldr     x23, [x21], #8
        mov     x0, x23
        mov     x1, #4096
        mov     x2, #3                          // read and write
        mov     x3, #0x32                       // private, of no file, there
        mov     x4, #-1
        mov     x5, #0
        mov     x8, #SYS_MMAP
        svc     #0
        cmp     x0, x23
        b.ne    fail
        subs    x22, x22, #1
        b.ne    2b
        ldr     x9, t_pages                     // as the firmware leaves them
        mov     w10, #0x01000000
        str     w10, [x9, #0x84]
        ldr     x9, t_pages + 16
        mov     w10, #0x85
        str     w10, [x9, #0x5c]

        adrl    x9, g_keep
        mov     x10, sp
        str     x10, [x9, #16]
        stp     x19, x20, [x9, #24]
        kept    mark
        kept2   mark
        mov     x0, #0
        bl      fan_init
        kept    check
        kept2   check
        bl      same_sp
        adr     x27, t_init
        mov     x28, #6
3:      ldr     x9, [x27], #8
        ldr     w0, [x9]
        bl      out
        subs    x28, x28, #1
        b.ne    3b

        adrl    x9, g_keep
        ldp     x27, x28, [x9, #24]
        add     x28, x27, x28
4:      cmp     x27, x28
        b.hs    6f
        ldr     x9, [x27], #8
        ldp     w10, w11, [x27], #8
        adrl    x12, g_now
        str     x9, [x12]
        str     w10, [x12, #8]
        ldr     x9, t_pages + 8
        str     w11, [x9, #0x3c]
        str     wzr, [x9]
        adrl    x9, g_keep
        stp     x27, x28, [x9]
        kept    mark
        bl      fan_poll
        kept    check
        bl      same_sp
        adrl    x9, g_keep
        ldp     x27, x28, [x9]
        mov     x26, x0
        ldr     x9, t_pages + 8
        ldr     w0, [x9, #0x50]
        bl      out
        ldr     x9, t_pages + 8
        ldr     w0, [x9]
        bl      out
        mov     x25, #12                        // the five counts
5:      adrl    x9, g_now
        ldr     w0, [x9, x25]
        bl      out
        add     x25, x25, #4
        cmp     x25, #32
        b.lo    5b
        mov     w0, w26
        bl      out
        lsr     x0, x26, #32
        bl      out
        b       4b

6:      adrl    x25, g_out                      // the answers
        ldr     x26, [x25], #8
7:      mov     x0, #1
        mov     x1, x25
        mov     x2, x26
        mov     x8, #SYS_WRITE
        svc     #0
        cmp     x0, #0
        b.le    fail
        add     x25, x25, x0
        subs    x26, x26, x0
        b.ne    7b
        mov     x0, #0
        b       exit
asked:  mov     x0, #3
        b       exit
spoiled:
        mov     x0, #2
        b       exit
fail:   mov     x0, #1
exit:   mov     x8, #SYS_EXIT_GROUP
        svc     #0

// out: w0 to the answers. Uses x9, x10.
out:    adrl    x9, g_out
        ldr     x10, [x9]
        add     x10, x10, #4
        str     x10, [x9]
        add     x9, x9, x10
        str     w0, [x9, #4]
        ret

// same_sp: sp is what it was before the first call. Uses x9, x10.
same_sp:
        adrl    x9, g_keep
        ldr     x9, [x9, #16]
        mov     x10, sp
        cmp     x9, x10
        b.ne    spoiled
        ret

// The time, as drivers.s gives it: x0, and x9-x13 are its own.
fn timer_ns
        adrl    x9, g_now
        ldr     x0, [x9]
        spoil   9, 13
        ret

// The watchdog, as drivers.s feeds it: x9-x11 are its own.
fn wdog
        adrl    x9, g_now
        ldr     w10, [x9, #28]
        add     w10, w10, #1
        str     w10, [x9, #28]
        spoil   9, 11
        ret

// The firmware, as drivers.s asks it: the temperature, the ARM clock's limit,
// and to set the ARM clock's rate. x0-x2 its answer, x9-x14 its own.
fn mbox
        adrl    x9, g_now
        mov     w10, #0x0006
        movk    w10, #3, lsl #16
        cmp     w0, w10
        b.ne    1f
        orr     w10, w1, w2                     // the temperature: of sensor 0
        cbnz    w10, asked
        ldr     w10, [x9, #12]
        add     w10, w10, #1
        str     w10, [x9, #12]
        ldr     w1, [x9, #8]
        b       3f
1:      cmp     w1, #3                          // the ARM clock is number 3
        b.ne    asked
        mov     w10, #0x0004
        movk    w10, #3, lsl #16
        cmp     w0, w10
        b.ne    2f
        cbnz    w2, asked                       // its limit
        ldr     w10, [x9, #16]
        mov     w11, #1000
        ldr     w1, k_limit
        madd    w1, w10, w11, w1
        add     w10, w10, #1
        str     w10, [x9, #16]
        b       3f
2:      mov     w10, #0x8002
        movk    w10, #3, lsl #16
        cmp     w0, w10
        b.ne    asked
        ldr     w10, [x9, #20]                  // its rate
        add     w10, w10, #1
        stp     w10, w2, [x9, #20]
        add     w1, w2, #7
3:      mov     x0, #3
        mov     x2, #0x80000000
        spoil   9, 14
        ret
k_limit:
        .long   LIMIT

        .balign 8
t_pages:
        .quad   CLOCKS, PWM1, PINS2
t_init: .quad   CLOCKS + 0x84, PWM1, PWM1 + 0x44, PWM1 + 0x48, PWM1 + 0x50, PINS2 + 0x5c

        .bss
        .balign 8
g_keep: .space  40                              // x27, x28, sp, the script, its length
g_now:  .space  32                              // the time; the temperature; times asked for
                                                // it, for the limit, to set; the rate; times fed
g_out:  .space  8 + 4 * (6 + 9 * IN_MAX / 16)   // bytes so far, the words
g_in:   .space  IN_MAX
