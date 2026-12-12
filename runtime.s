// ============================================================================
// runtime.s -- memory and numbers.
//
//   void  arena_init(u64 ranges)     take the largest free stretch in the first
//                                    `ranges` ranges of RAM
//   u64   mem_copies(void *p, u64 n) copy the n bytes at p COPIES times, the
//                                    first COPY_GAP after p and so on (board.inc),
//                                    and keep the arena off them. Returns
//                                    COPY_GAP, or 0 with nothing done if any
//                                    copy would not lie in free RAM
//   void *arena_alloc(u64 bytes)     64-byte aligned, never freed, not
//                                    cleared; halts with a message if full
//   void  fatal(const char *msg)     print and halt
//   u64   parse_u64(const char *s)   decimal digits; x1 = first other byte
//   float parse_f32(const char *s)   [-]digits[.digits]
//   void  put_u64(u64 v)             decimal, to the console
//   void  put_f2(double v)           v >= 0 with two decimals
//   void  put_hex(u64 v)             a space and 16 hex digits
//   g_arena                          next free byte, end, size when chosen
//
// Free RAM is /memory from the device tree, less every range in g_excl:
// the tree, its reservations, the image, the model. The arena is a bump
// pointer, as upstream's.
//
// Origin: after alesha-pro/llm.asm 02-baremetal-os/runtime.asm and
// shared/syscalls.asm (MIT). parse_f32 and put_f2 keep upstream's arithmetic,
// so "temp=0.7" gives the same float and timings print the same digits.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "board.inc"

        .text

// u64 mem_copies(void *p, u64 n, u64 room)
// A copy of p's n bytes every COPY_GAP, COPIES of them, each with `room` free
// bytes after it, as far after as p's own room is: that is the first place
// after p's n that meets no range to avoid. Returns the gap and, in x1, p's
// room; 0 and 0 if they do not all fit in free RAM.
// x19 p, x20 n rounded up to 64, x21 which copy, x22 COPY_GAP, x23 from p to
// the end of its room, x24 the room rounded.
fn mem_copies
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        add     x20, x1, #63
        and     x20, x20, #~63
        add     x24, x2, #63
        and     x24, x24, #~63
        mov     x22, #0
        cbz     x20, 7f
        add     x23, x20, x24
        cbz     x24, 12f
10:     add     x2, x19, x23                    // the room: past every range to
        sub     x9, x2, x24                     // avoid that it meets
        adrl    x4, g_excl
        ldr     x5, [x4], #8
11:     cbz     x5, 12f
        ldp     x6, x7, [x4], #16
        add     x7, x6, x7
        sub     x5, x5, #1
        cmp     x9, x7
        ccmp    x6, x2, #2, lo
        b.hs    11b
        add     x7, x7, #63
        and     x7, x7, #~63
        sub     x7, x7, x19
        add     x23, x7, x24
        b       10b
12:     mov     x22, #COPY_GAP
        cmp     x23, x22                        // a copy must end before the next
        b.hi    6f
        cmp     x24, #0
        cset    x21, eq                         // with a room, p's is looked at too
1:      madd    x2, x21, x22, x19               // each copy: all of it in one range of RAM
        add     x3, x2, x23
        sub     x9, x23, x24
        cmp     x21, #0
        csel    x9, x9, xzr, eq                 // of p, the room alone
        add     x2, x2, x9
        adrl    x4, g_ram
        ldr     x5, [x4], #8
2:      cbz     x5, 6f
        ldp     x6, x7, [x4], #16
        add     x7, x6, x7
        sub     x5, x5, #1
        cmp     x2, x6
        ccmp    x3, x7, #2, hs
        b.hi    2b
        adrl    x4, g_excl                      // and none of it in a range to avoid
        ldr     x5, [x4], #8
3:      cbz     x5, 4f
        ldp     x6, x7, [x4], #16
        add     x7, x6, x7
        sub     x5, x5, #1
        cmp     x2, x7
        ccmp    x6, x3, #2, lo
        b.lo    6f
        b       3b
4:      add     x21, x21, #1
        cmp     x21, #COPIES
        b.ls    1b
        mov     x21, #1
5:      madd    x0, x21, x22, x19               // they all fit: make them
        mov     x1, x23
        mov     x9, x19
        add     x10, x19, x20
        mov     x11, x0
51:     ldp     q0, q1, [x9]
        ldp     q2, q3, [x9, #32]
        stp     q0, q1, [x11]
        stp     q2, q3, [x11, #32]
        add     x9, x9, #64
        add     x11, x11, #64
        cmp     x9, x10
        b.lo    51b
        bl      mem_exclude
        add     x21, x21, #1
        cmp     x21, #COPIES
        b.ls    5b
        cbz     x24, 7f
        add     x0, x19, x23
        sub     x0, x0, x24
        mov     x1, x24
        bl      mem_exclude
        b       7f
6:      mov     x22, #0
7:      mov     x0, x22
        add     x1, x19, x23
        sub     x1, x1, x24
        cmp     x22, #0
        ccmp    x24, #0, #4, ne
        csel    x1, x1, xzr, ne
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void arena_init(u64 ranges)
// For each of the first `ranges` RAM ranges, walk it from the bottom: step
// over any excluded range that covers the cursor, then the free stretch runs
// to the next excluded range or the end. Keep the longest. x12, x13: best base
// and size.
fn arena_init
        mov     x1, x0
        adrl    x0, g_ram
        ldr     x9, [x0], #8
        cmp     x1, x9
        csel    x1, x1, x9, lo
        mov     x12, #0
        mov     x13, #0
1:      cbz     x1, 6f
        ldp     x2, x3, [x0], #16               // cursor, size
        add     x3, x2, x3                      // end
        sub     x1, x1, #1
2:      adrl    x4, g_excl
        ldr     x5, [x4], #8
        mov     x10, x3                         // where the free stretch ends
        mov     w11, #0
3:      cbz     x5, 4f
        ldp     x6, x7, [x4], #16
        add     x7, x6, x7
        sub     x5, x5, #1
        cmp     x2, x7
        b.hs    3b                              // behind us
        cmp     x2, x6
        b.lo    31f
        mov     x2, x7                          // we are inside it: step over
        mov     w11, #1
        b       3b
31:     cmp     x6, x10                         // ahead of us: it bounds the stretch
        csel    x10, x6, x10, lo
        b       3b
4:      cbnz    w11, 2b                         // the cursor moved: look again
        cmp     x2, x3
        b.hs    1b
        sub     x9, x10, x2
        cmp     x9, x13
        b.ls    5f
        mov     x12, x2
        mov     x13, x9
5:      mov     x2, x10
        cmp     x2, x3
        b.lo    2b
        b       1b
6:      add     x9, x12, #4095                  // from 0xd00 into a page: the
        and     x9, x9, #~4095                  // engine's buffers are fastest
        add     x9, x9, #0xd00                  // there (docs/RPI5.md, 12 Dec 2026)
        add     x10, x12, x13
        adrl    x11, g_arena
        stp     x9, x10, [x11]
        str     x13, [x11, #16]
        ret

// void *arena_alloc(u64 bytes)
fn arena_alloc
        adrl    x9, g_arena
        ldp     x10, x11, [x9]
        add     x0, x0, #63
        and     x0, x0, #~63
        add     x12, x10, x0
        cmp     x12, x11
        b.hi    1f
        str     x12, [x9]
        mov     x0, x10
        ret
1:      adr     x0, s_oom
        // falls through
fn fatal
        bl      con_puts
        b       cpu_halt

// u64 parse_u64(const char *s)
fn parse_u64
        mov     x1, x0
        mov     x0, #0
        mov     x10, #10
1:      ldrb    w9, [x1]
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.hi    2f
        madd    x0, x0, x10, x9
        add     x1, x1, #1
        b       1b
2:      ret

// float parse_f32(const char *s)
// Summed in double, digit by digit, each fraction digit weighted by a
// running 0.1 * 0.1 * .., as upstream.
fn parse_f32
        movi    d0, #0
        fmov    d1, #10.0
        ldrb    w10, [x0]
        cmp     w10, #'-'
        cinc    x0, x0, eq
1:      ldrb    w9, [x0]
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.hi    2f
        fmul    d0, d0, d1
        scvtf   d2, w9
        fadd    d0, d0, d2
        add     x0, x0, #1
        b       1b
2:      cmp     w9, #'.' - '0'
        b.ne    4f
        ldr     d4, k_tenth
        fmov    d3, d4
3:      ldrb    w9, [x0, #1]!
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.hi    4f
        scvtf   d2, w9
        fmul    d2, d2, d3
        fadd    d0, d0, d2
        fmul    d3, d3, d4
        b       3b
4:      cmp     w10, #'-'
        b.ne    5f
        fneg    d0, d0
5:      fcvt    s0, d0
        ret

// void put_f2(double v)
fn put_f2
        push2   x29, x30
        push2   x19, x20
        ldr     d1, k_100
        fmul    d0, d0, d1
        fmov    d1, #0.5
        fadd    d0, d0, d1
        fcvtzs  x9, d0
        cmp     x9, #0
        csel    x9, x9, xzr, ge
        mov     x10, #100
        udiv    x0, x9, x10
        msub    x19, x0, x10, x9                // hundredths
        bl      put_u64
        mov     w0, #'.'
        bl      con_putc
        mov     x10, #10
        udiv    x0, x19, x10
        msub    x19, x0, x10, x19
        bl      put_u64
        mov     x0, x19
        pop2    x19, x20
        pop2    x29, x30
        // falls through: the last digit

// void put_u64(u64 v)
fn put_u64
        stp     x29, x30, [sp, #-48]!
        add     x1, sp, #48                     // digits, last first
        mov     x2, #0
        mov     x10, #10
1:      udiv    x9, x0, x10
        msub    x11, x9, x10, x0
        add     w11, w11, #'0'
        strb    w11, [x1, #-1]!
        add     x2, x2, #1
        mov     x0, x9
        cbnz    x0, 1b
        mov     x0, x1
        mov     x1, x2
        bl      con_write
        ldp     x29, x30, [sp], #48
        ret

// void put_hex(u64 v)
fn put_hex
        push2   x29, x30
        push2   x19, x20
        mov     x19, x0
        mov     w0, #' '
        bl      con_putc
        mov     w20, #60
1:      lsr     x9, x19, x20
        and     w9, w9, #15
        adr     x10, s_hex
        ldrb    w0, [x10, x9]
        bl      con_putc
        subs    w20, w20, #4
        b.ge    1b
        pop2    x19, x20
        pop2    x29, x30
        ret

        .section .rodata
        .balign 8
k_tenth:        .quad   0x3fb999999999999a      // 0.1
k_100:          .quad   0x4059000000000000      // 100.0
s_hex:          .ascii  "0123456789abcdef"
s_oom:          .asciz  "\nfatal: not enough RAM\n"

        .bss
        .balign 8
        .global g_arena
g_arena:        .space  24
