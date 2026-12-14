// ============================================================================
// tests/card.s -- fat.s as a Linux program, a file for the card (test-time
// only).
//
//   card IMAGE ROOM [FIRST COUNT]
//
// fat_load with ROOM bytes of room (filled with 0xff first). What it loaded
// goes to stdout; the numbers of disk_read, of disk_init and of disk_stop
// calls, eight bytes each, to stderr. Exit status 0, or 1 if fat_load
// returned 0.
//
// This file supplies sd.s's three routines: disk_read copies from the mapped
// image and fails past its end. The first two spoil every register sd.s may
// use; disk_stop the one it uses. Counting the calls of the first two from 1,
// the COUNT calls from FIRST on fail; and once a call has failed, or after
// disk_stop, disk_read fails until disk_init has been called again.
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
_start: adrl    x19, g_card
        ldr     x9, [sp]
        cmp     x9, #3
        b.eq    0f
        cmp     x9, #5
        b.ne    fail
        ldr     x9, [sp, #32]                   // the calls that fail
        bl      number
        str     x0, [x19, #32]
        ldr     x9, [sp, #40]
        bl      number
        str     x0, [x19, #40]
0:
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
        bl      number
        mov     x20, x0
        mov     x0, #0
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
        ldr     x9, [x19, #56]                  // the three counts, side by side
        str     x9, [x19, #32]
        mov     x2, #24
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

// number: x0 = the decimal number at x9. Uses x10, x11.
number: mov     x0, #0
        mov     x10, #10
1:      ldrb    w11, [x9], #1
        subs    w11, w11, #'0'
        b.lo    2f
        madd    x0, x0, x10, x11
        b       1b
2:      ret

fn disk_read
        adrl    x9, g_card
        ldp     x12, x13, [x9, #16]
        add     x12, x12, #1
        str     x12, [x9, #16]
        add     x12, x12, x13                   // this call's number: is it one
        ldp     x13, x14, [x9, #32]             // that fails?
        sub     x12, x12, x13
        cmp     x12, x14
        b.lo    broke
        ldr     x12, [x9, #48]                  // or one after a failure
        cbnz    x12, broke
        ldp     x10, x11, [x9]
        add     x12, x0, x2
        cmp     x11, x12, lsl #9
        b.lo    broke                           // past the card's end
        add     x10, x10, x0, lsl #9
        lsl     x2, x2, #9
1:      cbz     x2, 2f
        ldrb    w12, [x10], #1
        strb    w12, [x1], #1
        sub     x2, x2, #1
        b       1b
2:      mov     x0, #0
        b       spoil
fn disk_init
        adrl    x9, g_card
        ldp     x12, x13, [x9, #16]
        add     x13, x13, #1
        str     x13, [x9, #24]
        add     x12, x12, x13
        ldp     x13, x14, [x9, #32]
        sub     x12, x12, x13
        cmp     x12, x14
        b.lo    broke
        str     xzr, [x9, #48]
        mov     x0, #0
        b       spoil
fn disk_stop
        adrl    x9, g_card
        ldr     x12, [x9, #56]
        add     x12, x12, #1
        str     x12, [x9, #56]
        mov     x12, #1
        str     x12, [x9, #48]
        mov     x9, #-1
        ret
broke:  mov     x12, #1
        str     x12, [x9, #48]
        mov     x0, #1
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
g_card: .space  64                              // the image, its size, disk_read calls, disk_init calls,
                                                // the first call that fails, how many, a call has failed,
                                                // disk_stop calls
g_stat: .space  128
