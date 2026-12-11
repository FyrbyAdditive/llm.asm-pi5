// ============================================================================
// fbcon.s -- the screen: 80 x 25 characters on a frame buffer of 16-bit
// pixels, which is what the Pi 5's firmware gives.
//
//   void fb_set(void *base, u32 width, u32 height, u32 pitch)
//                              the frame buffer to draw on; cleared. Smaller
//                              than 640 x 400: there is no screen
//   void fb_putc(u8 c)         one byte of console output. Keeps every
//                              register but x9, x10, x12, x16, x17
//
// A character is the 8 x 8 glyph of font8x8.inc with each row drawn twice,
// 8 x 16, and all of it twice the size from 1280 x 800 up; the 640 x 400 (or
// 1280 x 800) of text sits in the middle of the screen, grey on black. A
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
        .equ    CELLS, 32                       // the characters
        .equ    FB_SIZE, CELLS + COLS * ROWS

        .text

// void fb_set(void *base, u32 width, u32 height, u32 pitch)
fn fb_set
        cmp     w1, #8 * COLS
        mov     w10, #16 * ROWS
        ccmp    w2, w10, #0, hs
        b.lo    3f
        cmp     w1, #2 * 8 * COLS
        mov     w10, #2 * 16 * ROWS
        ccmp    w2, w10, #0, hs
        cset    w10, hs
        add     w10, w10, #1                    // the scale
        adrl    x9, g_fb
        stp     w3, w10, [x9, #PITCH]
        mov     w12, #16
        mul     w12, w12, w10
        umull   x16, w12, w3
        str     x16, [x9, #LINE]
        mov     w16, #ROWS                      // the text's place: the middle
        mul     w12, w12, w16
        sub     w12, w2, w12
        lsr     w12, w12, #1
        umull   x12, w12, w3
        mov     w16, #8 * COLS
        mul     w16, w16, w10
        sub     w16, w1, w16
        lsr     w16, w16, #1
        add     x12, x12, x16, lsl #1
        add     x12, x12, x0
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
        str     x12, [x9, #ORIGIN]
3:      ret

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
1:      cmp     w1, #COLS                       // the line is full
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

// down: to the start of the next line (w1 column, w2 row). At the bottom the
// characters move up a line and all of them are painted again. Uses what
// paint and clean do, and x29.
down:   mov     w1, #0
        add     w2, w2, #1
        cmp     w2, #ROWS
        b.lo    3f
        mov     w2, #ROWS - 1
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
        mov     w10, #ROWS
        mov     w14, #COLS
        bl      paint
        ldr     x3, [x9, #ORIGIN]               // all of the text: its rows
        mov     w5, #16 * ROWS                  // and their bytes
        mul     w5, w5, w16
        mov     w6, #16 * COLS
        mul     w6, w6, w16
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

// paint: w10 lines of w14 cells, the first cell at x13 and its first pixel at
// x3: a pixel row of all the cells, left to right, then the next. A row of a
// glyph becomes its 8 pixels, 16 at twice the size, in one store. Leaves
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
        tbnz    w16, #1, 5f
        str     q0, [x12], #16
        b       6f
5:      zip1    v1.8h, v0.8h, v0.8h             // each pixel twice
        zip2    v2.8h, v0.8h, v0.8h
        stp     q1, q2, [x12], #32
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
