// ============================================================================
// tests/card.s -- fat.s as a Linux program, a file for the card (test-time
// only).
//
//   card IMAGE ROOM
//
// fat_load with ROOM bytes of room (filled with 0xff first). What it loaded
// goes to stdout; the number of sd_read calls, eight bytes, to stderr. Exit
// status 0, or 1 if fat_load returned 0.
//
// This file supplies sd.s's two routines: sd_read copies from the mapped
// image and fails past its end. Both spoil every register sd.s may use.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"

        .equ    SYS_OPENAT, 56
        .equ    SYS_WRITE, 64
        .equ    SYS_FSTAT, 80
        .equ    SYS_EXIT_GROUP, 94
        .equ    SYS_MMAP, 222

        .text
        .global _start
_start: ldr     x9, [sp]
        cmp     x9, #3
        b.ne    fail
        mov     x0, #-100                       // map the image
        ldr     x1, [sp, #16]
        mov     x2, #0
        mov     x8, #SYS_OPENAT
        svc     #0
        tbnz    x0, #63, fail
        mov     x4, x0
        adrl    x1, g_stat
        mov     x8, #SYS_FSTAT
        svc     #0
        adrl    x19, g_card
        ldr     x1, [x19, #g_stat + 48 - g_card]        // st_size
        str     x1, [x19, #8]
        mov     x0, #0
        mov     x2, #1                          // PROT_READ
        mov     x3, #2                          // MAP_PRIVATE
        mov     x5, #0
        mov     x8, #SYS_MMAP
        svc     #0
        cmn     x0, #4096
        b.hi    fail
        str     x0, [x19]

        ldr     x9, [sp, #24]                   // the room
        mov     x20, #0
        mov     x10, #10
1:      ldrb    w11, [x9], #1
        subs    w11, w11, #'0'
        b.lo    2f
        madd    x20, x20, x10, x11
        b       1b
2:      mov     x0, #0
        mov     x1, x20
        mov     x2, #3                          // PROT_READ | PROT_WRITE
        mov     x3, #0x22                       // MAP_PRIVATE | MAP_ANONYMOUS
        mov     x4, #-1
        mov     x5, #0
        mov     x8, #SYS_MMAP
        svc     #0
        cmn     x0, #4096
        b.hi    fail
        mov     x21, x0
        mov     x9, #0
        mov     w10, #0xff
3:      strb    w10, [x21, x9]
        add     x9, x9, #1
        cmp     x9, x20
        b.lo    3b

        mov     x0, x21
        add     x1, x21, x20
        bl      fat_load
        mov     x22, x0
        mov     x0, #2
        add     x1, x19, #16
        mov     x2, #8
        bl      write
        mov     x0, #1
        mov     x1, x21
        mov     x2, x22
        bl      write
        cmp     x22, #0
        cset    x0, eq
        b       exit
fail:   mov     x0, #1
exit:   mov     x8, #SYS_EXIT_GROUP
        svc     #0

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

fn sd_read
        adrl    x9, g_card
        ldp     x10, x11, [x9]
        ldr     x12, [x9, #16]
        add     x12, x12, #1
        str     x12, [x9, #16]
        add     x12, x0, x2
        cmp     x11, x12, lsl #9
        b.lo    spoil                           // past the card's end: x0 is not 0
        add     x10, x10, x0, lsl #9
        lsl     x2, x2, #9
1:      cbz     x2, 2f
        ldrb    w12, [x10], #1
        strb    w12, [x1], #1
        sub     x2, x2, #1
        b       1b
2:
fn sd_init
        mov     x0, #0
spoil:  mov     x1, #-1
        mov     x2, #-1
        mov     x3, #-1
        mov     x4, #-1
        mov     x9, #-1
        mov     x10, #-1
        mov     x11, #-1
        mov     x12, #-1
        mov     x13, #-1
        mov     x14, #-1
        mov     x15, #-1
        mov     x16, #-1
        mov     x17, #-1
        ret

        .bss
        .balign 8
g_card: .space  24                              // the image, its size, sd_read calls
g_stat: .space  128
