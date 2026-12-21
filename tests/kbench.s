// ============================================================================
// kbench.s -- the matmul kernel alone, timed on the board (docs/PLAN.md, M8).
// Linked in place of kernel.s and the rest of the engine, behind the image's
// own boot code, with the image's engine/matmul.s.
//
//   void kernel_main(const void *dtb, u64 el)      does not return
//
// For each line of the table: matmul_range (assembled with Q4K: matmul4_range,
// and a table of its own) over `rows` rows of K weights and
// n vectors, `reps` times, on one core. Prints "k K rows n reps ticks", ticks
// of the counter (CNTFRQ), and at the end resets the board. The weights are
// zeros in .bss (they stay in the cache) or whatever lies at FAR in RAM (they
// come from memory); the kernel's time does not depend on the values.
//
// Not part of the image. tests/kbench.py runs it and prints cycles a weight.
// ============================================================================

        .arch   armv8.2-a+dotprod+crc
        .include "macros.inc"
        .include "board.inc"
        .ifdef  CPM5
        .include "engine/constants.inc"
        .endif

        .equ    FAR, 0x80000000

        .text

fn kernel_main
        bl      fdt_scan                        // for the reset: how PSCI is called
        adr     x9, vectors                     // a trap resets the board too
        msr     vbar_el1, x9
        isb
        .ifdef  BOARD_RPI5
        mov     w0, #0x0004                     // the cores' full clock, as kernel.s
        movk    w0, #3, lsl #16
        mov     w1, #3
        mov     w2, #0
        bl      mbox
        mov     w2, w1
        mov     w0, #0x8002
        movk    w0, #3, lsl #16
        mov     w1, #3
        bl      mbox
        .endif
        .ifdef  CPM5                            // MiniCPM5's 6-bit rows as a prompt's
        adrl    x9, g_ctx                       // fours have them, the product rounded
        mov     x10, #1 << 20
        str     x10, [x9, #CTX_TURN_N]
        .endif
        adr     x19, table
1:      ldp     x20, x21, [x19]                 // weights (0: ours), K
        ldp     x22, x23, [x19, #16]            // rows, n
        ldr     x24, [x19, #32]                 // reps
        cbz     x21, 4f
        cbnz    x20, 2f
        adrl    x20, g_w
2:
        .ifdef  BOARD_RPI5
        ldr     x9, k_pm                        // the watchdog, as tests/probe.s:
        ldr     w10, k_wdog                     // 16 s for a line, then a full reset
        str     w10, [x9, #PM_WDOG]
        ldr     w10, [x9, #PM_RSTC]
        and     w10, w10, #0xffffffcf
        and     w10, w10, #0xffffff
        ldr     w11, k_rstc
        orr     w10, w10, w11
        str     w10, [x9, #PM_RSTC]
        .endif
        mov     x26, x24
        mrs     x25, cntpct_el0
3:      mov     x0, x20
        adrl    x1, g_out
        mov     x2, x21
        mov     x3, #0
        mov     x4, x22
        mov     x5, x23
        lsl     x6, x22, #2
        .ifdef  CPM5                            // (MiniCPM5: K + 1 for 6-bit rows)
        tbz     x21, #0, 31f
        and     x2, x21, #~1
        bl      matmul6_range
        b       32f
31:     bl      matmul4_range
32:
        .else
        .ifdef  Q4K
        bl      matmul4_range
        .else
        bl      matmul_range
        .endif
        .endif
        subs    x26, x26, #1
        b.ne    3b
        mrs     x9, cntpct_el0
        sub     x25, x9, x25
        mov     w0, #'k'
        bl      con_putc
        mov     x0, x21
        bl      num
        mov     x0, x22
        bl      num
        mov     x0, x23
        bl      num
        mov     x0, x24
        bl      num
        mov     x0, x25
        bl      num
        mov     w0, #'\n'
        bl      con_putc
        add     x19, x19, #40
        b       1b
4:      adr     x19, ops                        // then each loop of sixteen instructions
5:      ldr     x20, [x19], #8
        cbz     x20, 7f
        adr     x9, ops
        add     x20, x20, x9
        adrl    x10, g_w
        mov     w9, #0
        mov     x26, #1 << 23
        mrs     x25, cntpct_el0
        blr     x20
        mrs     x9, cntpct_el0
        sub     x25, x9, x25
        mov     w0, #'o'
        bl      con_putc
        mov     x0, x25
        bl      num
        mov     w0, #'\n'
        bl      con_putc
        b       5b
7:      adr     x0, s_done
        bl      con_puts
        bl      sys_reset
        b       cpu_halt

num:    push2   x19, x30
        mov     x19, x0
        mov     w0, #' '
        bl      con_putc
        mov     x0, x19
        bl      put_u64
        pop2    x19, x30
        ret

fn attn_range
fn each_range
fn silu_mul
fn head2_prep
fn head2_range
fn head2_scan
fn head2_rows
        .ifdef  LFM3
fn out_list
fn out_range
        .endif
        ret

        .balign 2048
vectors:
        .rept   16
        b       oops
        .balign 128
        .endr
oops:   adr     x0, s_trap
        bl      con_puts
        bl      sys_reset
        b       cpu_halt

// op16 a, b: a loop of x26 turns; eight of a and eight of b in each, every one
// to a register of its own, so only the pipes they run on hold them up.
.macro  one op, d
        .ifc    \op, sdot
        sdot    v\d\().4s, v16.16b, v17.16b
        .endif
        .ifc    \op, scvtf
        scvtf   v\d\().4s, v16.4s
        .endif
        .ifc    \op, fsub
        fsub    v\d\().4s, v16.4s, v17.4s
        .endif
        .ifc    \op, fmla
        fmla    v\d\().4s, v16.4s, v17.4s
        .endif
        .ifc    \op, fmlae
        fmla    v\d\().4s, v16.4s, v17.s[1]
        .endif
        .ifc    \op, fmul
        fmul    v\d\().4s, v16.4s, v17.4s
        .endif
        .ifc    \op, movi
        movi    v\d\().4s, #0
        .endif
        .ifc    \op, mov
        mov     v\d\().16b, v16.16b
        .endif
        .ifc    \op, dup
        dup     v\d\().4s, w9
        .endif
        .ifc    \op, fmov
        fmov    d\d, xzr
        .endif
        .ifc    \op, ldr
        ldr     q\d, [x10, #16 * \d]
        .endif
        .ifc    \op, fcvtl
        fcvtl   v\d\().4s, v16.4h
        .endif
        .ifc    \op, add
        add     v\d\().4s, v16.4s, v17.4s
        .endif
.endm
.macro  op16 a, b
1:      .irp    d, 0, 1, 2, 3, 4, 5, 6, 7
        one     \a, \d
        .endr
        .irp    d, 8, 9, 10, 11, 12, 13, 14, 15
        one     \b, \d
        .endr
        subs    x26, x26, #1
        b.ne    1b
        ret
.endm
        .balign 64
o1:     op16    sdot, sdot
o2:     op16    scvtf, scvtf
o3:     op16    fsub, fsub
o4:     op16    fmla, fmla
o5:     op16    fmlae, fmlae
o6:     op16    fmul, fmul
o7:     op16    movi, movi
o8:     op16    mov, mov
o9:     op16    dup, dup
o10:    op16    fmov, fmov
o11:    op16    ldr, ldr
o12:    op16    fcvtl, fcvtl
o13:    op16    add, add
o14:    op16    sdot, scvtf
o15:    op16    sdot, fmla
o16:    op16    sdot, fsub
o17:    op16    scvtf, fmla
o18:    op16    fsub, fmla
o19:    op16    sdot, add
o20:    op16    sdot, ldr
o21:    op16    fmla, ldr
.macro  ld16 kind
1:      mov     x11, x10
        .rept   16
        .if     \kind == 0
        ldp     q0, q1, [x11, #32]
        .elseif \kind == 1
        ld1     {v0.16b, v1.16b}, [x11]
        .elseif \kind == 2
        ld1     {v0.16b, v1.16b}, [x11], #32
        .elseif \kind == 3
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11]
        .elseif \kind == 4
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64
        .elseif \kind == 5
        ldp     q0, q1, [x11], #32
        .elseif \kind == 6
        ldr     q0, [x11], #16
        .endif
        .endr
        subs    x26, x26, #1
        b.ne    1b
        ret
.endm
o22:    ld16    0
o23:    ld16    1
o24:    ld16    2
o25:    ld16    3
o26:    ld16    4
o27:    ld16    5
o28:    ld16    6
// fl16 f: x26 / 512 calls of dot2_f32 or saxpy2_f32 over 32 positions of 128
// floats in the cache, as attention makes for a block and a pair of heads:
// x26 / 16 positions.
.macro  fl16 f
        mov     x27, x30
        lsr     x26, x26, #9
1:      mov     x0, x10
        add     x1, x10, #512
        add     x2, x10, #4096
        add     x3, x10, #1024
        add     x4, x10, #2048
        mov     x5, #32
        mov     x6, #128
        fmov    s0, #1.0
        bl      \f
        adrl    x10, g_w
        subs    x26, x26, #1
        b.ne    1b
        ret     x27
.endm
        .ifndef LFM3                            // LFM3's attention is not matmul.s's
o29:    fl16    dot2_f32
o30:    fl16    saxpy2_f32
        .endif
        .balign 8
ops:    .quad   o1 - ops, o2 - ops, o3 - ops, o4 - ops, o5 - ops, o6 - ops, o7 - ops
        .quad   o8 - ops, o9 - ops, o10 - ops, o11 - ops, o12 - ops, o13 - ops, o14 - ops
        .quad   o15 - ops, o16 - ops, o17 - ops, o18 - ops, o19 - ops, o20 - ops, o21 - ops
        .quad   o22 - ops, o23 - ops, o24 - ops, o25 - ops, o26 - ops, o27 - ops, o28 - ops
        .ifndef LFM3
        .quad   o29 - ops, o30 - ops
        .endif
        .quad   0

        .ifdef  BOARD_RPI5
        .balign 8
k_pm:   .quad   0x107d200000                    // power management (device tree)
k_wdog: .long   0x5a0fffff                      // the password, 16 s
k_rstc: .long   0x5a000020                      // the password, full reset
        .equ    PM_RSTC, 0x1c
        .equ    PM_WDOG, 0x24
        .endif
        .balign 8
        .ifdef  CPM5                            // MODEL=cpm5-1b: engine/cpm5mm.s on its rows,
table:  .quad   0, 1536, 8, 1, 50000            // 4-bit and (K + 1) 6-bit. In the cache, one vector
        .quad   0, 4608, 3, 1, 50000
        .quad   0, 1537, 8, 1, 50000
        .quad   0, 4609, 3, 1, 50000
        .quad   0, 1536, 10, 48, 2000           // in the cache, a batch
        .quad   0, 4608, 3, 48, 2000
        .quad   0, 1537, 10, 48, 2000
        .quad   0, 4609, 3, 48, 2000
        .quad   0, 1536, 10, 4, 20000           // a four, a three, a pair
        .quad   0, 1536, 10, 3, 20000
        .quad   0, 1536, 10, 2, 20000
        .quad   0, 1537, 10, 3, 20000
        .quad   FAR, 1536, 80000, 1, 16         // from memory, one vector
        .quad   FAR, 4608, 26000, 1, 16
        .quad   FAR, 1537, 40000, 1, 16
        .quad   FAR, 4609, 14000, 1, 16
        .quad   FAR, 1536, 9216, 48, 4          // from memory, a batch
        .quad   FAR, 4609, 1536, 48, 4
        .quad   0, 0, 0, 0, 0
        .else
        .ifdef  LFM3                            // MODEL=lfm3: engine/lfm3mm.s on its rows
table:  .quad   0, 2048, 8, 1, 50000            // in the cache, one vector
        .quad   0, 7680, 2, 1, 50000
        .quad   0, 2048, 16, 4, 40000           // in the cache: four, a pair, one,
        .quad   0, 2048, 16, 2, 40000           // and a batch
        .quad   0, 2048, 16, 32, 5000
        .quad   0, 2048, 16, 33, 5000
        .quad   0, 7680, 4, 4, 40000
        .quad   0, 7680, 4, 32, 5000
        .quad   FAR, 2048, 60000, 1, 16         // from memory, one vector
        .quad   FAR, 7680, 16000, 1, 16
        .quad   FAR, 2048, 6144, 32, 4          // from memory, a batch
        .quad   FAR, 2048, 15360, 32, 2
        .quad   FAR, 7680, 2048, 32, 4
        .quad   FAR, 2048, 6144, 4, 32          // and smaller ones
        .quad   FAR, 2048, 6144, 8, 16
        .quad   FAR, 2048, 6144, 16, 8
        .quad   0, 0, 0, 0, 0
        .else
        .ifdef  Q4K                             // MODEL=1.7b: engine/matmul4.s on its rows
table:  .quad   0, 2048, 7, 1, 50000            // in the cache, one vector
        .quad   0, 6144, 2, 1, 50000
        .quad   0, 2048, 7, 32, 2000            // in the cache, a batch
        .quad   0, 6144, 2, 32, 2000
        .quad   0, 2048, 7, 33, 2000
        .quad   FAR, 2048, 60000, 1, 16         // from memory, one vector
        .quad   FAR, 6144, 20000, 1, 16
        .quad   FAR, 2048, 6000, 32, 4          // from memory, a batch
        .quad   FAR, 6144, 2000, 32, 4
        .quad   FAR, 2048, 6000, 2, 64          // and smaller ones
        .quad   FAR, 2048, 6000, 3, 40
        .quad   FAR, 2048, 6000, 4, 32
        .quad   FAR, 2048, 6000, 8, 16
        .quad   FAR, 2048, 6000, 16, 8
        .quad   FAR, 6144, 2000, 8, 16
        .quad   0, 0, 0, 0, 0
        .else
table:  .quad   0, 1024, 7, 1, 100000           // in the cache, one vector
        .quad   0, 3072, 2, 1, 100000
        .quad   0, 1024, 7, 32, 4000            // in the cache, a batch
        .quad   0, 2048, 3, 32, 4000
        .quad   0, 3072, 2, 32, 4000
        .quad   FAR, 1024, 60000, 1, 16         // from memory, one vector
        .quad   FAR, 1024, 6000, 32, 4          // from memory, a batch
        .quad   FAR, 3072, 2000, 32, 4
        .quad   0, 0, 0, 0, 0
        .endif
        .endif
        .endif
s_done: .asciz  "kbench: done\n"
s_trap: .asciz  "kbench: trap\n"

        .bss
        .balign 64
g_w:    .space  65536
g_out:  .space  1 << 21                         // 15,360 rows of 32 vectors
        .global g_h2
g_h2:   .space  32
        .ifdef  CPM5
        .global g_ctx
g_ctx:  .space  CTX_SIZE
        .endif
