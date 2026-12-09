// ============================================================================
// probe.s -- first light (docs/PLAN.md, M5). Linked in place of kernel.s and
// the engine, behind the image's own boot.s, fdt.s, drivers.s, runtime.s and
// smp.s, so what it reports is what the image will meet.
//
//   void kernel_main(const void *dtb, u64 el)      does not return
//
// Prints, a fact to a line: the level entered at, MIDR, the counter's rate,
// where the image and the device tree lie, RAM and every range the arena
// must avoid, the arena that results, bootargs, the initrd with its CRC-32
// (as Python's zlib.crc32 of the model file), the cores PSCI started. On the
// Pi also what the firmware answers through the mailbox, and the registers of
// both UARTs as the firmware left them: divisor = clock / (16 baud), so the
// LLM port's clock follows from the firmware's 115200. The LLM port is read
// last: if RP1 is not there, the read traps and boot.s says where.
//
// Then each line typed is echoed, and if the LLM port's UART answers it
// becomes a second console: a line typed on either port is echoed on both.
// Lines it acts on (numbers in hex):
//   m ADDR         four 32-bit words from ADDR
//   w ADDR VALUE   write a 32-bit word
//   u              make the LLM port the second console now
//   r              reset through PSCI
//
// Not part of the image. Deleted when the bench no longer needs it.
// ============================================================================

        .arch   armv8.2-a+dotprod+crc
        .include "macros.inc"
        .include "board.inc"

        .equ    MBOX, 0x107c013880              // VideoCore mailbox (device tree)
        .equ    MBOX_READ, 0x00
        .equ    MBOX_EMPTY, 0x18                // bit 30: nothing to read
        .equ    MBOX_FULL, 0x38                 // bit 31: no room to write
        .equ    MBOX_WRITE, 0x20

        .text

fn kernel_main
        mov     x19, x0
        lsr     x20, x1, #2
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
        mov     x0, x21
        sub     x1, x22, x21
        bl      mem_exclude
        bl      arena_init
        adr     x0, s_arena
        adrl    x9, g_arena
        ldp     x1, x2, [x9]
        bl      hex2
        cmp     x22, x21
        b.eq    3f
        mov     w9, #-1                         // CRC-32 of the initrd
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
        ldr     x9, k_llm                       // a UART that is not there reads
        cbz     x9, 6f                          // as a filler, and would never
        ldr     w9, [x9, #0x18]                 // take a character
        mov     w10, #0xbeef
        movk    w10, #0xdead, lsl #16
        cmp     w9, w10
        b.eq    6f
5:      mov     x0, #0xc200                     // 115200
        movk    x0, #1, lsl #16
        mov     x1, #1
        bl      llm_init
6:      adr     x0, s_echo
        bl      con_puts

7:      bl      con_line
        tbnz    x0, #63, 7b
        adrl    x19, g_line
        ldrb    w9, [x19], #1
        cmp     w9, #'r'
        b.eq    sys_reset
        cmp     w9, #'u'
        b.eq    5b
        cmp     w9, #'w'
        b.eq    9f
        cmp     w9, #'m'
        b.ne    7b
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
        b       7b
9:      bl      hexin
        mov     x20, x0
        bl      hexin
        str     w0, [x20]
        b       7b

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

// uart: under the text x0, the PL011 at x1 as it stands: integer and
// fractional divisor, line control, control. Nothing if x1 is 0.
uart:   cbz     x1, 3f
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        add     x19, x1, #0x24
        add     x20, x1, #0x34
        bl      con_puts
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
// mbox: one property tag w0 with the request word w1. x0, x1 = the first two
// words of the answer, x2 = the firmware's code (0x80000000: done), or 1, 2
// if it never took the request or never answered. The firmware reads and
// writes RAM, not our cache, so the buffer's line is flushed first and not
// touched until the answer is in. Uses x9-x14.
mbox:   adrl    x9, g_mbox
        mov     w10, #32                        // bytes, request
        stp     w10, wzr, [x9]
        mov     w10, #8                         // tag, room for the answer
        stp     w0, w10, [x9, #8]
        stp     wzr, w1, [x9, #16]              // request, its word
        stp     wzr, wzr, [x9, #24]             // a second word, no more tags
        dc      civac, x9
        dsb     sy
        ldr     x11, k_mbox
        mov     x12, #1 << 24
        mov     x2, #1
1:      ldr     w13, [x11, #MBOX_FULL]
        tbz     w13, #31, 2f
        subs    x12, x12, #1
        b.ne    1b
        ret
2:      orr     w13, w9, #8                     // the buffer, on channel 8
        str     w13, [x11, #MBOX_WRITE]
        mov     x2, #2
3:      subs    x12, x12, #1
        b.eq    4f
        ldr     w14, [x11, #MBOX_EMPTY]
        tbnz    w14, #30, 3b
        ldr     w14, [x11, #MBOX_READ]
        cmp     w14, w13
        b.ne    3b
        ldp     w0, w1, [x9, #20]
        ldr     w2, [x9, #4]
4:      ret

        .balign 8
k_mbox: .quad   MBOX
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

// The pool's work, which no probe asks for.
fn quant_x
fn matmul_range
fn attn_range
        ret

        .balign 8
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
s_crc:          .asciz  "initrd crc32"
s_psci:         .asciz  "psci by smc "
s_nodes:        .asciz  "cpu nodes "
s_cores:        .asciz  "cores online "
s_mbox:         .asciz  "mbox"
s_con:          .asciz  "console uart ibrd fbrd lcrh cr"
s_llm:          .asciz  "llm uart, a trap here means no RP1: ibrd fbrd lcrh cr"
s_echo:         .asciz  "echo; m ADDR, w ADDR VALUE, u, r\n"

        .bss
        .balign 64
g_mbox: .space  64
