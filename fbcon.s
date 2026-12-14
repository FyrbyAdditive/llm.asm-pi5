// ============================================================================
// fbcon.s -- the screen: 80 x 25 characters on a frame buffer of 16-bit
// pixels, which is what the Pi 5's firmware gives.
//
//   void fb_set(void *base, u32 width, u32 height, u32 pitch, u32 scale)
//                              the frame buffer to draw on; cleared. Smaller
//                              than 640 x 400: there is no screen. scale 0:
//                              the size below; 1 to 8: that many times the
//                              glyphs' size, asked for
//   void fb_size(i32 by)       the text a size larger (1) or smaller (-1),
//                              1 to 8 times; the screen is cleared
//   void fb_putc(u8 c)         one byte of console output. Keeps every
//                              register but x9, x10, x12, x16, x17
//
// A character is the 8 x 8 glyph of font8x8.inc with each row drawn twice,
// 8 x 16, and all of it twice the size from 1280 x 800 up; the 640 x 400 (or
// 1280 x 800) of text sits in the middle of the screen, grey on black. At a
// size asked for there are as many columns and lines as fit, 80 and 25 at
// most, in the middle as well: at three times the size 1920 x 1080 holds 80
// columns and 22 lines, at four times 60 and 16. A
// newline starts the next line and a full line the next one too, when another
// character comes; at the bottom the text moves up a line. Backspace steps
// back. Bytes that are not printable ASCII: the first byte of a UTF-8
// character shows as '?', the rest of it and control characters as nothing.
//
// g_fb keeps the characters, a byte a cell. A character drawn paints its
// cell. Text that moves up is painted again, all of it, a pixel row at a time
// from left to right: on the Pi 5 that run of stores costs less than half of
// what painting the cells that changed, cell by cell, did (docs/RPI5.md). What is
// written is pushed out of the cache, because what scans the frame buffer
// reads RAM.
//
// Origin: written fresh, after alesha-pro/llm.asm 02-baremetal-os/fbcon.asm
// (MIT): its cell buffer, its doubled rows, its scale and centring. Not
// taken: its second buffer of what is on the screen and the repaint of
// changed cells only, 24- and 32-bit pixels, colours, word wrap and the
// Cyrillic transliteration of its VGA driver.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"

        .equ    COLS, 80
        .equ    ROWS, 25
        .equ    INK, 0xad55                     // grey: red 21 of 31, green 42 of 63, blue 21

        .equ    ORIGIN, 0                       // of g_fb: the first cell's first pixel; 0: no screen
        .equ    LINE, 8                         // bytes from a line of text to the next
        .equ    PITCH, 16                       // bytes from a pixel row to the next
        .equ    SCALE, 20                       // 1 or 2
        .equ    COL, 24                         // where the next character goes
        .equ    ROW, 28
        .equ    NCOL, 32                        // columns and lines there are
        .equ    NROW, 36
        .equ    WIDE, 40                        // for sizes from 3: which byte of a glyph row's 16
                                                // each byte of its pixels is, 16 bytes a size
        .equ    BASE, 168                       // the frame buffer as fb_set was given it
        .equ    WIDTH, 176
        .equ    HEIGHT, 180
        .equ    CELLS, 192                      // the characters, COLS bytes a line
        .equ    FB_SIZE, CELLS + COLS * ROWS

        .text

// void fb_set(void *base, u32 width, u32 height, u32 pitch, u32 scale)
fn fb_set
        cmp     w1, #8 * COLS
        mov     w10, #16 * ROWS
        ccmp    w2, w10, #0, hs
        b.lo    3f
        cmp     w1, #2 * 8 * COLS
        mov     w10, #2 * 16 * ROWS
        ccmp    w2, w10, #0, hs
        cset    w10, hs
        add     w10, w10, #1                    // the scale: by the size,
        cbz     w4, 0f
        mov     w10, #8                         // or the one asked for, 8 at most
        cmp     w4, w10
        csel    w10, w4, w10, lo
0:      adrl    x9, g_fb
        stp     w3, w10, [x9, #PITCH]
        str     x0, [x9, #BASE]
        stp     w1, w2, [x9, #WIDTH]
        lsl     w12, w10, #3                    // the columns that fit, COLS at most
        udiv    w16, w1, w12
        mov     w17, #COLS
        cmp     w16, w17
        csel    w16, w16, w17, lo
        lsl     w12, w10, #4                    // and the lines, ROWS at most
        udiv    w17, w2, w12
        mov     w5, #ROWS
        cmp     w17, w5
        csel    w17, w17, w5, lo
        stp     w16, w17, [x9, #NCOL]
        umull   x5, w12, w3
        str     x5, [x9, #LINE]
        mul     w12, w12, w17                   // the text's place: the middle
        sub     w12, w2, w12
        lsr     w12, w12, #1
        umull   x12, w12, w3
        lsl     w5, w10, #3
        mul     w16, w16, w5
        sub     w16, w1, w16
        lsr     w16, w16, #1
        add     x12, x12, x16, lsl #1
        add     x12, x12, x0
        add     x5, x9, #WIDE                   // byte j of a glyph row's pixels is byte
        mov     w6, #0                          // 2 * (j / 2 / scale) + (j & 1) of its 16
4:      lsr     w7, w6, #1
        udiv    w7, w7, w10
        and     w16, w6, #1
        orr     w7, w16, w7, lsl #1
        strb    w7, [x5, x6]
        add     w6, w6, #1
        cmp     w6, w10, lsl #4
        b.lo    4b
        umull   x16, w2, w3                     // black, all of it
        add     x16, x0, x16
        mov     x17, x0
1:      strh    wzr, [x17], #2
        cmp     x17, x16
        b.lo    1b
        and     x17, x0, #-64
2:      dc      cvac, x17
        add     x17, x17, #64
        cmp     x17, x16
        b.lo    2b
        add     x16, x9, #CELLS                 // no characters, the next one at the top
        mov     w17, #COLS * ROWS / 16
5:      stp     xzr, xzr, [x16], #16
        subs    w17, w17, #1
        b.ne    5b
        str     xzr, [x9, #COL]
        str     x12, [x9, #ORIGIN]
3:      ret

// fb_size, and down and clean below, are linked behind the engine (.last in
// link.ld): 216 bytes, what the text's sizes added to the routines that stay,
// so that what follows this file is where it was timed (docs/DESIGN.md).
        .pushsection .last, "ax"
// void fb_size(i32 by)
fn fb_size
        adrl    x9, g_fb
        ldr     x10, [x9, #ORIGIN]
        cbz     x10, 1f
        ldr     w4, [x9, #SCALE]
        adds    w4, w4, w0
        csinc   w4, w4, wzr, gt                 // 1 at least; fb_set has the most
        ldr     x0, [x9, #BASE]
        ldp     w1, w2, [x9, #WIDTH]
        ldr     w3, [x9, #PITCH]
        b       fb_set
1:      ret
        .popsection

// void fb_putc(u8 c)
fn fb_putc
        adrl    x9, g_fb
        ldr     x10, [x9, #ORIGIN]
        cbz     x10, 9f
        stp     x29, x30, [sp, #-176]!
        stp     x0, x1, [sp, #16]
        stp     x2, x3, [sp, #32]
        stp     x4, x5, [sp, #48]
        stp     x6, x7, [sp, #64]
        stp     x8, x13, [sp, #80]
        str     x14, [sp, #96]
        stp     q0, q1, [sp, #112]
        stp     q2, q16, [sp, #144]
        ldp     w1, w2, [x9, #COL]              // column, row
        cmp     w0, #'\n'
        b.eq    3f
        cmp     w0, #8
        b.eq    4f
        cmp     w0, #' '
        b.lo    8f
        cmp     w0, #0x7f
        b.lo    1f
        and     w10, w0, #0xc0                  // inside a UTF-8 character: nothing.
        cmp     w10, #0x80                      // Its first byte: '?'
        b.eq    8f
        mov     w0, #'?'
1:      ldr     w10, [x9, #NCOL]                // the line is full
        cmp     w1, w10
        b.lo    2f
        bl      down
2:      mov     w10, #COLS
        madd    w10, w2, w10, w1
        add     x13, x9, #CELLS
        add     x13, x13, x10
        strb    w0, [x13]
        ldp     x3, x17, [x9, #ORIGIN]          // the cell's first pixel: a line's
        madd    x3, x2, x17, x3                 // bytes for each row, 8 pixels of
        ldr     w16, [x9, #SCALE]               // 2 bytes for each column
        mul     w5, w1, w16
        add     x3, x3, x5, lsl #4
        mov     x29, x3
        mov     w10, #1
        mov     w14, #1
        bl      paint
        mov     x3, x29
        lsl     w5, w16, #4                     // its 16 or 32 pixel rows, of
        mov     w6, w5                          // as many bytes
        bl      clean
        add     w1, w1, #1
        b       7f
3:      bl      down
        b       7f
4:      cbz     w1, 8f                          // backspace
        sub     w1, w1, #1
7:      stp     w1, w2, [x9, #COL]
8:      ldp     x0, x1, [sp, #16]
        ldp     x2, x3, [sp, #32]
        ldp     x4, x5, [sp, #48]
        ldp     x6, x7, [sp, #64]
        ldp     x8, x13, [sp, #80]
        ldr     x14, [sp, #96]
        ldp     q0, q1, [sp, #112]
        ldp     q2, q16, [sp, #144]
        ldp     x29, x30, [sp], #176
9:      ret

        .pushsection .last, "ax"
// down: to the start of the next line (w1 column, w2 row). At the bottom the
// characters move up a line and all of them are painted again. The lines
// below the last there is are empty, so the move is of all ROWS whatever the
// size. Uses what paint and clean do, and x29.
down:   mov     w1, #0
        add     w2, w2, #1
        ldr     w10, [x9, #NROW]
        cmp     w2, w10
        b.lo    3f
        sub     w2, w10, #1
        mov     x29, x30
        add     x12, x9, #CELLS
        mov     w10, #(ROWS - 1) * COLS / 16
1:      ldr     q0, [x12, #COLS]
        str     q0, [x12], #16
        subs    w10, w10, #1
        b.ne    1b
        mov     w10, #COLS / 16                 // the last line: empty
2:      stp     xzr, xzr, [x12], #16
        subs    w10, w10, #1
        b.ne    2b
        ldr     x3, [x9, #ORIGIN]
        add     x13, x9, #CELLS
        ldp     w14, w10, [x9, #NCOL]
        bl      paint
        ldr     x3, [x9, #ORIGIN]               // all of the text: its rows
        ldp     w6, w5, [x9, #NCOL]             // and their bytes
        mul     w5, w5, w16
        lsl     w5, w5, #4
        mul     w6, w6, w16
        lsl     w6, w6, #4
        bl      clean
        mov     x30, x29
3:      ret

// clean: w5 pixel rows of w6 bytes, the first at x3, out of the cache (x8 the
// pitch). Uses x3, x5, x12, x13.
clean:  mov     x12, x3
        add     x13, x3, x6
1:      dc      cvac, x12
        add     x12, x12, #64
        cmp     x12, x13
        b.lo    1b
        sub     x13, x13, #1                    // the line its last byte is on
        dc      cvac, x13
        add     x3, x3, x8
        subs    w5, w5, #1
        b.ne    clean
        ret
        .popsection

// paint: w10 lines of w14 cells, the first cell at x13 and its first pixel at
// x3: a pixel row of all the cells, left to right, then the next. A row of a
// glyph becomes its 8 pixels, 16 at twice the size, in one store; from three
// times the size, a store of 16 bytes for each time, picked by WIDE. Leaves
// w8 = the pitch, w16 = the scale. Uses x3-x8, x10, x12, x13, x17, v0-v2,
// v16.
paint:  ldp     w8, w16, [x9, #PITCH]
        ldr     q16, bits
1:      mov     w5, #0                          // the glyphs' rows,
2:      lsl     w6, w16, #1                     // each on two pixel rows a scale
3:      mov     x12, x3
        mov     w17, #0
4:      ldrb    w7, [x13, x17]                  // the cell's glyph; a byte that
        sub     w7, w7, #' '                    // has none is a space
        cmp     w7, #0x7e - ' '
        csel    w7, w7, wzr, ls
        adr     x4, font
        add     x4, x4, x7, lsl #3
        ldrb    w7, [x4, x5]
        dup     v0.8h, w7
        cmtst   v0.8h, v0.8h, v16.8h            // a pixel for each bit, all ones,
        bic     v0.8h, #(INK ^ 0xffff) >> 8, lsl #8     // and then the ink
        bic     v0.8h, #(INK ^ 0xffff) & 0xff
        cmp     w16, #2
        b.eq    5f
        b.hi    7f
        str     q0, [x12], #16
        b       6f
5:      zip1    v1.8h, v0.8h, v0.8h             // each pixel twice
        zip2    v2.8h, v0.8h, v0.8h
        stp     q1, q2, [x12], #32
        b       6f
7:      add     x4, x9, #WIDE                   // each pixel as many times as the size
        mov     w7, w16
8:      ldr     q1, [x4], #16
        tbl     v2.16b, {v0.16b}, v1.16b
        str     q2, [x12], #16
        subs    w7, w7, #1
        b.ne    8b
6:      add     w17, w17, #1
        cmp     w17, w14
        b.lo    4b
        add     x3, x3, x8
        subs    w6, w6, #1
        b.ne    3b
        add     w5, w5, #1
        cmp     w5, #8
        b.lo    2b
        add     x13, x13, #COLS
        subs    w10, w10, #1
        b.ne    1b
        ret

        .section .rodata
font:   .include "font8x8.inc"
bits:   .hword  1, 2, 4, 8, 16, 32, 64, 128     // a glyph row's pixels, the left one first

        .bss
        .balign 8
g_fb:   .space  FB_SIZE
