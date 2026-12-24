// ============================================================================
// tests/kb.s -- kbd.s's keys as a Linux program (test-time only): what turns
// a keyboard's reports into bytes, without the controller.
//
//   kb < SCRIPT > BYTES
//
// SCRIPT's records, 16 bytes each: a time in microseconds (8) and a report
// (8, the modifiers first). The report goes to kbd.s's `report` at that time
// in the counter's ticks, as kbd_rx gives one that has come. A time with its
// top bit set has no report: it is `again` at that time, as kbd_rx calls it
// when none has come. After each, `take` until it has no more.
//
// BYTES: for each record what `take` gave, and then a 0, which no key types.
//
// The three routines are kbd.s's own, made global in a copy of its object
// (the Makefile); g_kbd, which they are given in x19, too. The layout is the
// one the object was assembled with.
//
// Exit status 0; 1 for a script that cannot be; 2 if a routine changed a
// register it has to keep, or sp.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"

        .equ    SYS_READ, 63
        .equ    SYS_WRITE, 64
        .equ    SYS_EXIT_GROUP, 94

        .equ    IN_MAX, 1 << 21

// what all three keep
        .macro  kept op
        .irp    n, 13, 14, 15, 16, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29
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

        adrl    x9, g_keep
        mov     x10, sp
        add     x11, x19, x20
        stp     x19, x11, [x9]
        str     x10, [x9, #16]
2:      adrl    x9, g_keep
        ldp     x10, x11, [x9]
        cmp     x10, x11
        b.hs    6f
        ldp     x1, x0, [x10], #16
        str     x10, [x9]
        mrs     x9, cntfrq_el0                  // microseconds to ticks
        and     x10, x1, #0x7fffffffffffffff
        mul     x10, x10, x9
        mov     x9, #16960                      // 1,000,000
        movk    x9, #15, lsl #16
        udiv    x10, x10, x9
        mov     x11, x1
        mov     x1, x10
        adrl    x19, g_kbd
        kept    mark
        tbnz    x11, #63, 3f
        bl      report
        b       4f
3:      bl      again
4:      bl      take
        tbnz    x0, #63, 5f
        bl      out
        b       4b
5:      kept    check
        adrl    x9, g_kbd
        cmp     x19, x9
        b.ne    spoiled
        adrl    x9, g_keep
        ldr     x9, [x9, #16]
        mov     x10, sp
        cmp     x9, x10
        b.ne    spoiled
        mov     w0, #0
        bl      out
        b       2b

6:      adrl    x25, g_out                      // the bytes
        ldr     x26, [x25], #8
7:      cbz     x26, 8f
        mov     x0, #1
        mov     x1, x25
        mov     x2, x26
        mov     x8, #SYS_WRITE
        svc     #0
        cmp     x0, #0
        b.le    fail
        add     x25, x25, x0
        sub     x26, x26, x0
        b       7b
8:      mov     x0, #0
        b       exit
spoiled:
        mov     x0, #2
        b       exit
fail:   mov     x0, #1
exit:   mov     x8, #SYS_EXIT_GROUP
        svc     #0

// out: the byte w0 to the answers. Uses x9, x10.
out:    adrl    x9, g_out
        ldr     x10, [x9]
        add     x10, x10, #1
        str     x10, [x9]
        add     x9, x9, x10
        strb    w0, [x9, #7]
        ret

        .bss
        .balign 8
g_keep: .space  24                              // the script's cursor and end, sp
g_out:  .space  8 + IN_MAX                      // bytes so far, the bytes: fewer than the script's
g_in:   .space  IN_MAX
