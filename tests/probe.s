// ============================================================================
// probe.s -- first light (docs/PLAN.md, M5). Linked in place of kernel.s and
// the engine, behind the image's own boot.s, fdt.s, drivers.s, runtime.s and
// smp.s, so what it reports is what the image will meet.
//
//   void kernel_main(const void *dtb, u64 el)      does not return
//
// Prints, a fact to a line: the level entered at, MIDR, the counter's rate,
// where the image and the device tree lie, RAM and every range the arena
// must avoid, the arena that results, bootargs, the model with its CRC-32
// (as Python's zlib.crc32 of the model file), the cores PSCI started. The
// model is the initrd, or on the Pi what fat.s reads from the card. On the
// Pi also what the firmware answers through the mailbox, and the registers of
// both UARTs as the firmware left them: divisor = clock / (16 baud), so the
// LLM port's clock follows from the firmware's 115200. The LLM port is read
// last: if RP1 is not there, the read traps and boot.s says where.
//
// Then each line typed is echoed, and if the LLM port's UART is idle as a
// PL011 should be, it becomes a second console: a line typed on either port
// is echoed on both.
// Lines it acts on (numbers in hex):
//   m ADDR         four 32-bit words from ADDR
//   w ADDR VALUE   write a 32-bit word
//   u              make the LLM port the second console now
//   c              the boot core's clock: a chain of 2^28 additions, timed
//   f HZ           ask the firmware to set the ARM clock (mailbox), HZ in hex
//   t              the temperature, in thousandths of a degree
//   b BASE GAP LEN N   memory read rate: N cores (1 to 4) each read LEN
//                  bytes with 64-byte loads, core t from BASE + t GAP
//   r              reset through PSCI
//
// A trap is reported and the probe goes back to waiting for a line. On the
// Pi the watchdog is set for 16 s and fed while the probe waits, so a hang
// ends in a reset and the board is back at the loader with no hand on it.
//
// Not part of the image. Deleted when the bench no longer needs it.
// ============================================================================

        .arch   armv8.2-a+dotprod+crc
        .include "macros.inc"
        .include "board.inc"

        .equ    PM, 0x107d200000                // power management (device tree)
        .equ    PM_RSTC, 0x1c
        .equ    PM_WDOG, 0x24

        .text

fn kernel_main
        mov     x19, x0
        lsr     x20, x1, #2
        adr     x9, vectors
        msr     vbar_el1, x9
        isb
        adrl    x9, g_sp
        mov     x10, sp
        str     x10, [x9]
        adr     x0, s_hello
        bl      con_puts
        adr     x0, s_el
        mov     x1, x20
        bl      dec
        adr     x0, s_midr
        mrs     x1, midr_el1
        bl      hex
        adr     x0, s_mpidr
        mrs     x1, mpidr_el1
        bl      hex
        adr     x0, s_freq
        mrs     x1, cntfrq_el0
        bl      dec
        adr     x0, s_image
        adr     x1, _start
        adrl    x2, __bss_end
        bl      hex2
        adr     x0, s_dtb
        mov     x1, x19
        bl      hex

        mov     x0, x19
        bl      fdt_scan
        adr     x0, s_ram
        adrl    x1, g_ram
        bl      pairs
        adr     x0, s_excl
        adrl    x1, g_excl
        bl      pairs
        adr     x0, s_args
        bl      con_puts
        adrl    x9, g_bootargs
        ldr     x0, [x9]
        cbz     x0, 1f
        bl      con_puts
1:      mov     w0, #'\n'
        bl      con_putc

        adrl    x9, g_initrd                    // the model, if the loader brought one
        ldp     x21, x22, [x9]
        adr     x0, s_initrd
        mov     x1, x21
        mov     x2, x22
        bl      hex2
        mov     x0, #0                          // the arena, as kernel.s takes it
        adrl    x1, __bss_end
        bl      mem_exclude
        .ifdef  BOARD_RPI5
        mov     x0, #1                          // and the model, from the card
        bl      arena_init
        bl      timer_ns
        mov     x23, x0
        adrl    x9, g_arena
        ldp     x21, x1, [x9]
        mov     x0, x21
        bl      fat_load
        add     x22, x21, x0
        bl      timer_ns
        sub     x1, x0, x23
        mov     x9, #0x4240                     // ms
        movk    x9, #0xf, lsl #16
        udiv    x1, x1, x9
        adr     x0, s_card_ms
        bl      dec
        adr     x0, s_card
        mov     x1, x21
        mov     x2, x22
        bl      hex2
        .endif
        mov     x0, x21
        sub     x1, x22, x21
        bl      mem_exclude
        mov     x0, #-1
        bl      arena_init
        adr     x0, s_arena
        adrl    x9, g_arena
        ldp     x1, x2, [x9]
        bl      hex2
        cmp     x22, x21
        b.eq    3f
        mov     w9, #-1                         // CRC-32 of the model
2:      sub     x10, x22, x21
        cmp     x10, #8
        b.lo    21f
        ldr     x11, [x21], #8
        crc32x  w9, w9, x11
        b       2b
21:     cbz     x10, 22f
        ldrb    w11, [x21], #1
        crc32b  w9, w9, w11
        b       2b
22:     mvn     w1, w9
        adr     x0, s_crc
        bl      hex

3:      adr     x0, s_psci
        adrl    x9, g_psci_smc
        ldr     x1, [x9]
        bl      dec
        adr     x0, s_nodes
        adrl    x9, g_cpus
        ldr     x1, [x9]
        bl      dec
        mov     x0, #0
        bl      smp_init
        mov     x1, x0
        adr     x0, s_cores
        bl      dec

        .ifdef  BOARD_RPI5
        adr     x19, t_mbox                     // each tag: what the firmware answers
4:      ldp     w0, w1, [x19], #8
        cbz     w0, 5f
        mov     w21, w0
        mov     w2, #0
        bl      mbox
        mov     x22, x0
        mov     x23, x1
        mov     x24, x2
        adr     x0, s_mbox
        bl      con_puts
        mov     x0, x21
        bl      put_hex
        mov     x0, x24                         // 0x80000000: answered
        bl      put_hex
        mov     x0, x22
        bl      put_hex
        mov     w0, #' '
        bl      con_putc
        mov     x0, x22
        bl      put_u64
        mov     w0, #' '
        bl      con_putc
        mov     x0, x23
        bl      put_u64
        mov     w0, #'\n'
        bl      con_putc
        b       4b
5:
        .endif

        adr     x0, s_con
        ldr     x1, k_con
        bl      uart
        adr     x0, s_llm
        ldr     x1, k_llm
        bl      uart
5:      ldr     x9, k_llm                       // only a UART that is idle: nothing
        cbz     x9, 6f                          // to send, room to send. One that is
        ldr     w9, [x9, #0x18]                 // not there would never take a
        mov     w10, #0xa0                      // character
        and     w9, w9, w10
        cmp     w9, #0x80
        b.ne    6f
        mov     x0, #0xc200                     // 115200
        movk    x0, #1, lsl #16
        mov     x1, #1
        bl      llm_init
        adr     x0, s_both
        bl      con_puts
6:      adr     x0, s_echo
        bl      con_puts

loop:
        .ifdef  BOARD_RPI5
        ldr     x9, k_pm                        // feed the watchdog: 16 s, then
        ldr     w10, k_wdog                     // a full reset
        str     w10, [x9, #PM_WDOG]
        ldr     w10, [x9, #PM_RSTC]
        and     w10, w10, #0xffffffcf
        and     w10, w10, #0xffffff
        ldr     w11, k_rstc
        orr     w10, w10, w11
        str     w10, [x9, #PM_RSTC]
        .endif
7:      bl      con_line
        tbnz    x0, #63, loop
        adrl    x19, g_line
        ldrb    w9, [x19], #1
        cmp     w9, #'r'
        b.eq    sys_reset
        cmp     w9, #'u'
        b.eq    5b
        cmp     w9, #'w'
        b.eq    9f
        cmp     w9, #'c'
        b.eq    clock
        .ifdef  BOARD_RPI5
        cmp     w9, #'f'
        b.eq    freq
        cmp     w9, #'t'
        b.eq    temp
        .endif
        cmp     w9, #'b'
        b.eq    band
        cmp     w9, #'m'
        b.ne    loop
        bl      hexin
        mov     x20, x0
        bl      put_hex
        mov     w21, #4
8:      ldr     w0, [x20]                       // no writeback on a device read:
        add     x20, x20, #4                    // KVM cannot emulate one
        bl      put_hex
        subs    w21, w21, #1
        b.ne    8b
        mov     w0, #'\n'
        bl      con_putc
        b       loop
9:      bl      hexin
        mov     x20, x0
        bl      hexin
        str     w0, [x20]
        b       loop

// A trap: say what, where and on which address, then wait for the next line.
        .balign 2048
vectors:
        .space  0x200
        b       oops                            // exception at EL1
        .balign 128
        b       oops
        .balign 128
        b       oops
        .balign 128
        b       oops                            // system error
oops:   adrl    x9, g_sp
        ldr     x9, [x9]
        mov     sp, x9
        adr     x0, s_trap
        bl      con_puts
        mrs     x0, esr_el1
        bl      put_hex
        mrs     x0, elr_el1
        bl      put_hex
        mrs     x0, far_el1
        bl      put_hex
        mov     w0, #'\n'
        bl      con_putc
        adr     x9, loop
        msr     elr_el1, x9
        mov     x9, #0x3c5                      // EL1, own stack, interrupts masked
        msr     spsr_el1, x9
        eret

// c: sixteen additions to a turn, each waiting for the last, so a turn is
// sixteen cycles whatever else the core can do at once. Prints Hz.
clock:  bl      timer_ns
        mov     x20, x0
        mov     x9, #1 << 24
        mov     x10, #0
1:      .rept   16
        add     x10, x10, #1
        .endr
        subs    x9, x9, #1
        b.ne    1b
        bl      timer_ns
        sub     x20, x0, x20                    // ns for 2^28 cycles
        mov     x9, #1 << 28
        ldr     x10, k_e9
        mul     x9, x9, x10
        udiv    x1, x9, x20
        adr     x0, s_clock
        bl      dec
        b       loop

        .ifdef  BOARD_RPI5
// f HZ: set clock rate, the ARM clock, HZ. Prints the rate the firmware gives.
freq:   bl      hexin
        mov     w2, w0
        mov     w0, #0x8002
        movk    w0, #3, lsl #16
        mov     w1, #3
        bl      mbox
        adr     x0, s_freq2
        bl      dec
        b       loop
temp:   mov     w0, #0x0006
        movk    w0, #3, lsl #16
        mov     w1, #0
        mov     w2, #0
        bl      mbox
        adr     x0, s_temp
        bl      dec
        b       loop
        .endif

// b BASE GAP LEN N: a job of N rows goes to N of the four cores (smp.s's
// partition), a row to each. Prints MiB/s for all of them together.
band:   bl      hexin
        mov     x21, x0
        bl      hexin
        mov     x22, x0
        bl      hexin
        mov     x23, x0
        bl      hexin
        mov     x24, x0
        adrl    x9, g_band
        stp     x22, x23, [x9]
        bl      timer_ns
        mov     x20, x0
        mov     x0, x21
        mov     x1, #0
        mov     x2, #0
        mov     x3, x24
        mov     x4, #1
        bl      par_matmul
        bl      timer_ns
        sub     x20, x0, x20
        mul     x9, x23, x24                    // bytes read
        lsr     x9, x9, #20
        ldr     x10, k_e9
        mul     x9, x9, x10
        udiv    x1, x9, x20
        adr     x0, s_band
        bl      dec
        b       loop

// hexin: x0 = the hex number at x19, after any spaces; x19 is left after it.
// Uses x9, x10.
hexin:  mov     x0, #0
1:      ldrb    w9, [x19]
        cmp     w9, #' '
        b.ne    3f
        add     x19, x19, #1
        b       1b
2:      ldrb    w9, [x19]
3:      sub     w10, w9, #'0'
        cmp     w10, #9
        b.ls    4f
        orr     w9, w9, #0x20
        sub     w10, w9, #'a' - 10
        cmp     w10, #10
        ccmp    w10, #15, #2, hs
        b.hi    5f
4:      add     x0, x10, x0, lsl #4
        add     x19, x19, #1
        b       2b
5:      ret

// dec, hex: the text x0, the number x1, a newline. hex2: two numbers, x1 x2.
dec:    mov     w3, #0
        b       1f
hex:    mov     w3, #1
        b       1f
hex2:   mov     w3, #2
1:      stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x1
        mov     x20, x2
        mov     w21, w3
        bl      con_puts
        mov     x0, x19
        cbnz    w21, 2f
        bl      put_u64
        b       4f
2:      bl      put_hex
        cmp     w21, #2
        b.ne    4f
        mov     x0, x20
        bl      put_hex
4:      mov     w0, #'\n'
        bl      con_putc
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// pairs: a line for each (base, size) of the list x1 (a count, then pairs),
// each under the text x0.
pairs:  stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        ldr     x21, [x1], #8
        mov     x20, x1
1:      cbz     x21, 2f
        mov     x0, x19
        ldp     x1, x2, [x20], #16
        bl      hex2
        sub     x21, x21, #1
        b       1b
2:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uart: under the text x0, the PL011 at x1 as it stands: flags, integer and
// fractional divisor, line control, control. Nothing if x1 is 0.
uart:   cbz     x1, 3f
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        add     x19, x1, #0x24
        add     x20, x1, #0x34
        bl      con_puts
        ldr     w0, [x19, #0x18 - 0x24]
        bl      put_hex
1:      mov     w0, #' '
        bl      con_putc
        ldr     w0, [x19]
        add     x19, x19, #4
        bl      put_u64
        cmp     x19, x20
        b.lo    1b
        mov     w0, #'\n'
        bl      con_putc
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
3:      ret

        .ifdef  BOARD_RPI5
        .balign 8
k_pm:   .quad   PM
k_wdog: .long   0x5a0fffff                      // the password, 16 s
k_rstc: .long   0x5a000020                      // the password, full reset
        .balign 8
// tag, request word: firmware revision, board model, board revision, serial,
// ARM memory, temperature, the ARM clock (3) as set, as measured, its limits.
t_mbox: .long   0x00000001, 0
        .long   0x00010001, 0
        .long   0x00010002, 0
        .long   0x00010004, 0
        .long   0x00010005, 0
        .long   0x00030006, 0
        .long   0x00030002, 3
        .long   0x00030047, 3
        .long   0x00030004, 3
        .long   0x00030007, 3
        .long   0, 0
        .endif

// The pool's work: for b, core `first` reads its stretch. (W, out, K, first, last)
fn matmul_range
        adrl    x9, g_band
        ldp     x10, x11, [x9]                  // gap, length
        madd    x9, x3, x10, x0
        add     x10, x9, x11
1:      ldp     q0, q1, [x9]
        ldp     q2, q3, [x9, #32]
        add     x9, x9, #64
        cmp     x9, x10
        b.lo    1b
        ret
fn quant_x
fn attn_range
fn silu_mul
fn head2_prep
fn head2_range
fn head2_scan
fn head2_rows
fn matmul_list
        ret

        .balign 8
k_e9:   .quad   1000000000
k_con:  .quad   UART_CON
k_llm:  .quad   UART_LLM
s_hello:        .asciz  "\nllm.asm-pi probe\n"
s_el:           .asciz  "entered at EL "
s_midr:         .asciz  "midr"
s_mpidr:        .asciz  "mpidr"
s_freq:         .asciz  "cntfrq "
s_image:        .asciz  "image, end"
s_dtb:          .asciz  "dtb"
s_ram:          .asciz  "ram"
s_excl:         .asciz  "avoid"
s_args:         .asciz  "bootargs "
s_initrd:       .asciz  "initrd"
s_arena:        .asciz  "arena"
s_crc:          .asciz  "model crc32"
s_card:         .asciz  "model from the card"
s_card_ms:      .asciz  "card read, ms "
s_psci:         .asciz  "psci by smc "
s_nodes:        .asciz  "cpu nodes "
s_cores:        .asciz  "cores online "
s_mbox:         .asciz  "mbox"
s_con:          .asciz  "console uart fr, ibrd fbrd lcrh cr"
s_llm:          .asciz  "llm uart fr, ibrd fbrd lcrh cr"
s_freq2:        .asciz  "arm clock set, Hz "
s_temp:         .asciz  "temp "
s_clock:        .asciz  "clock Hz "
s_band:         .asciz  "read MiB/s "
s_both:         .asciz  "the llm port is a console too\n"
s_trap:         .asciz  "\ntrap: esr elr far"
s_echo:         .asciz  "echo; m ADDR, w ADDR VALUE, u, c, f HZ, t, b BASE GAP LEN N, r\n"

        .bss
        .balign 8
g_sp:   .space  8
g_band: .space  16
        .global g_h2
g_h2:   .space  32
