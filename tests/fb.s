// ============================================================================
// tests/fb.s -- fbcon.s as a Linux program, RAM for the screen (test-time
// only).
//
//   fb < SCRIPT > MEMORY
//
// SCRIPT: width, height, pitch and the size asked for (0: none), four bytes
// each, then the console's bytes, each of them to fb_putc. A byte 1 is not: the four bytes after it are an
// offset into the frame buffer, and the pixel there is inverted behind
// fbcon.s's back. A byte 2 is fb_size(1), a byte 3 fb_size(-1). MEMORY: 4096 bytes, the frame buffer, 4096 bytes; all of it
// was 0x5a before fb_set.
//
// Exit status 0; 1 for a script that cannot be; 2 if fb_putc changed a
// register it has to keep, or sp.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"

        .equ    SYS_READ, 63
        .equ    SYS_WRITE, 64
        .equ    SYS_EXIT_GROUP, 94

        .equ    GUARD, 4096
        .equ    IN_MAX, 1 << 20
        .equ    FB_MAX, 12 << 20

// every register fb_putc keeps but x0: its number, under a mark. The vector
// registers too, all of them, both halves.
        .macro  kept op
        .irp    n, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 14, 15, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29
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
        .macro  vectors op
        .irp    n, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        \op     \n
        .endr
        .endm
        .macro  vmark n
        mov     x9, #\n
        movk    x9, #0x5a5a, lsl #48
        dup     v\n\().2d, x9
        .endm
        .macro  vcheck n
        mov     x9, #\n
        movk    x9, #0x5a5a, lsl #48
        mov     x10, v\n\().d[0]
        cmp     x10, x9
        b.ne    spoiled
        mov     x10, v\n\().d[1]
        cmp     x10, x9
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
        cmp     x20, #16
        b.lo    fail
        ldp     w1, w2, [x19]
        ldp     w3, w4, [x19, #8]
        umull   x24, w2, w3
        mov     x9, #FB_MAX
        cmp     x24, x9
        b.hi    fail
        adrl    x25, g_mem
        add     x26, x24, #2 * GUARD
        mov     w9, #0x5a
        mov     x10, #0
2:      strb    w9, [x25, x10]
        add     x10, x10, #1
        cmp     x10, x26
        b.lo    2b
        add     x0, x25, #GUARD
        bl      fb_set

        add     x27, x19, #16
        add     x28, x19, x20
3:      cmp     x27, x28
        b.hs    5f
        ldrb    w0, [x27], #1
        cmp     w0, #2                          // a size larger, or smaller
        b.lo    31f
        cmp     w0, #3
        b.hi    4f
        lsl     w0, w0, #1
        sub     w0, w0, #5
        neg     w0, w0
        bl      fb_size
        b       3b
31:     cmp     w0, #1
        b.ne    4f
        ldr     w9, [x27], #4                   // a pixel inverted
        add     x10, x25, #GUARD
        ldrh    w12, [x10, x9]
        mvn     w12, w12
        strh    w12, [x10, x9]
        b       3b
4:      adrl    x9, g_keep
        stp     x25, x26, [x9]
        stp     x27, x28, [x9, #16]
        mov     x10, sp
        stp     x10, x0, [x9, #32]
        vectors vmark
        kept    mark
        bl      fb_putc
        kept    check
        vectors vcheck
        adrl    x9, g_keep
        ldp     x10, x12, [x9, #32]
        cmp     x0, x12
        b.ne    spoiled
        mov     x12, sp
        cmp     x10, x12
        b.ne    spoiled
        ldp     x25, x26, [x9]
        ldp     x27, x28, [x9, #16]
        b       3b

5:      mov     x0, #1                          // the memory
        mov     x1, x25
        mov     x2, x26
        mov     x8, #SYS_WRITE
        svc     #0
        cmp     x0, #0
        b.le    fail
        add     x25, x25, x0
        subs    x26, x26, x0
        b.ne    5b
        mov     x0, #0
        b       exit
spoiled:
        mov     x0, #2
        b       exit
fail:   mov     x0, #1
exit:   mov     x8, #SYS_EXIT_GROUP
        svc     #0

        .bss
        .balign 8
g_keep: .space  48
g_in:   .space  IN_MAX
        .balign 64
        .space  60                              // the frame buffer on no line of the cache
g_mem:  .space  FB_MAX + 2 * GUARD
