// ============================================================================
// shim.s -- bootargs for an image sent through the development loader
// (docs/DESIGN.md, D10). The host sends shim | lengths | bootargs | image as
// one image; the loader starts the shim, which writes the bootargs over the
// end of the device tree's own, moves the image 2 MiB up and enters it as the
// loader would have. Not part of the image.
//
// The device tree's bootargs are the firmware's words and then the card's
// cmdline.txt, which begins "threads=". The new text is written so that it
// ends where the old one did, over as many of the firmware's words as it
// needs; the image ignores what is left of them. If the old text is not
// found, or is shorter than the new, the shim prints "!" and the image starts
// with the bootargs as they were.
//
// Origin: written fresh.
// ============================================================================

        .arch   armv8.2-a
        .include "macros.inc"
        .include "board.inc"

        .text
        .global _start
// x0 the device tree, kept. x10, x11 lengths of bootargs and image; x12, x13
// where they lie; x15 cursor in the tree; x16 where the bootargs go.
_start: adr     x9, blob
        ldp     w10, w11, [x9]
        add     x12, x9, #8
        add     x13, x12, x10
        ldr     w14, [x0, #4]                   // the tree's size, big-endian
        rev     w14, w14
        add     x14, x0, x14
        mov     x15, x0
        ldr     x17, k_key
        mov     x16, #0                         // the last eight bytes. A byte at a
1:      cmp     x15, x14                        // time: with the MMU off a load that
        b.hs    5f                              // is not aligned faults
        ldrb    w1, [x15], #1
        orr     x16, x1, x16, lsl #8
        cmp     x16, x17
        b.ne    1b
2:      ldrb    w16, [x15], #1                  // to the text's end
        cbnz    w16, 2b
        sub     x15, x15, #1
        sub     x16, x15, x10
        mov     x17, x16                        // is all of that the old text?
3:      cmp     x17, x15
        b.hs    4f
        ldrb    w1, [x17], #1
        cbnz    w1, 3b
        b       5f
4:      cbz     w10, 6f
        ldrb    w1, [x12], #1
        strb    w1, [x16], #1
        sub     w10, w10, #1
        b       4b
5:      ldr     x9, k_uart
        mov     w1, #'!'
        str     w1, [x9]
6:      adr     x2, _start
        add     x2, x2, #0x200000
        mov     x3, x2
7:      cbz     w11, 8f
        ldrb    w1, [x13], #1
        strb    w1, [x3], #1
        sub     w11, w11, #1
        b       7b
8:      ic      iallu
        dsb     nsh
        isb
        mov     x1, #0
        mov     x3, #0
        br      x2

        .balign 8
k_uart: .quad   UART_CON
k_key:  .quad   0x746872656164733d              // "threads=", first byte highest
blob:                                           // u32 lengths, bootargs, image
