// ============================================================================
// loader.s -- development loader (docs/DESIGN.md, D10). A whole image of its
// own, put on the card as kernel_2712.img: it takes an image over the
// console UART and starts it as the firmware would have, so trying an image
// on the bench needs no card swap. Not part of the image.
//
// On the wire, from the host: A5 'L' 'L' 'M', the length (u32, little-endian),
// the image, its CRC-32 (u32, as Python's zlib.crc32). The loader answers
// "loader: ok" and jumps, or "loader: bad" and waits again. A carriage return
// while it waits makes it say "loader: send" again. A byte that does not
// come within a second ends a transfer as bad.
//
// The image goes 2 MiB above the loader and is entered there with x0 = the
// device tree, at the level and with the MMU as the firmware left them. The
// loader changes nothing else: no stack, no memory but the image's.
//
// Origin: written fresh.
// ============================================================================

        .arch   armv8.2-a+crc
        .include "macros.inc"
        .include "board.inc"

        .equ    UART_DR, 0x00
        .equ    UART_FR, 0x18                   // bit 3 busy, bit 4 receive empty, bit 5 transmit full
        .equ    ROOM, 0x200000                  // from the loader to the image
        .equ    MAX, 0x1000000                  // the largest image taken

        .section .text.boot, "ax"
        .global _start
_start: b       1f
        .long   0
        .quad   0                               // text offset
        .quad   ROOM + MAX                      // memory the loader and its image need
        .quad   0xa                             // little-endian, 4 KiB pages, load anywhere
        .quad   0, 0, 0
        .ascii  "ARM\x64"
        .long   0

// x19 device tree, x20 UART, x21 where the image goes, x22 the last four
// bytes, x23 length, x24 CRC, x25 cursor, x26 bytes to come.
1:      mov     x19, x0
        ldr     x20, k_uart
        adr     x21, _start
        add     x21, x21, #ROOM
ready:  adr     x1, s_send
        bl      puts
scan:   mov     w22, #0
1:      bl      getc
        tbnz    x0, #63, 1b
        cmp     w0, #'\r'
        b.eq    ready
        orr     w22, w0, w22, lsl #8
        ldr     w9, k_magic
        cmp     w22, w9
        b.ne    1b
        bl      get4
        mov     w23, w0
        cmp     x1, #0                          // every byte came,
        mov     w9, #MAX
        ccmp    w23, w9, #2, eq                 // and it fits
        b.hi    bad
        mov     w24, #-1
        mov     x25, x21
        mov     w26, w23
2:      cbz     w26, 3f
        bl      getc
        tbnz    x0, #63, bad
        strb    w0, [x25], #1
        crc32b  w24, w24, w0
        sub     w26, w26, #1
        b       2b
3:      bl      get4
        mvn     w24, w24
        cmp     x1, #0
        ccmp    w0, w24, #0, eq
        b.ne    bad
        adr     x1, s_ok
        bl      puts
4:      ldr     w9, [x20, #UART_FR]             // let the last character leave:
        tbnz    w9, #3, 4b                      // the image sets the UART up again
        ic      iallu                           // code was written where none was
        dsb     nsh
        isb
        mov     x0, x19
        mov     x1, #0
        mov     x2, #0
        mov     x3, #0
        br      x21
bad:    adr     x1, s_bad
        bl      puts
        b       scan

// getc: x0 = the next byte, or -1 if none came within a second. Uses x9-x12.
getc:   mrs     x9, cntpct_el0
        mrs     x10, cntfrq_el0
        add     x9, x9, x10
1:      ldr     w11, [x20, #UART_FR]
        tbz     w11, #4, 2f
        mrs     x12, cntpct_el0
        cmp     x12, x9
        b.lo    1b
        mov     x0, #-1
        ret
2:      ldr     w0, [x20, #UART_DR]
        and     x0, x0, #0xff
        ret

// get4: w0 = four bytes, the first the lowest; x1 = 0 if all came. Uses x9-x15.
get4:   mov     x13, x30
        mov     w14, #0
        mov     w15, #4
1:      bl      getc
        tbnz    x0, #63, 2f
        lsr     w14, w14, #8
        orr     w14, w14, w0, lsl #24
        subs    w15, w15, #1
        b.ne    1b
2:      mov     w0, w14
        mov     x1, x15
        ret     x13

// puts: the text at x1. Uses x9, x10.
puts:   ldrb    w9, [x1], #1
        cbz     w9, 2f
1:      ldr     w10, [x20, #UART_FR]
        tbnz    w10, #5, 1b
        str     w9, [x20, #UART_DR]
        b       puts
2:      ret

        .balign 8
k_uart: .quad   UART_CON
k_magic:        .long   0xa54c4c4d
s_send: .asciz  "\r\nloader: send\r\n"
s_ok:   .asciz  "loader: ok\r\n"
s_bad:  .asciz  "loader: bad\r\n"
