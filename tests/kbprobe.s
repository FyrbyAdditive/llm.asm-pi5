// ============================================================================
// kbprobe.s -- kbd.s's first hour on the board (docs/PLAN.md, K1). Linked in
// place of kernel.s and the engine, behind the image's own boot.s, fdt.s,
// drivers.s and runtime.s, and with kbd.s as the image has it: no model, no
// card read, no other core. `make BOARD=rpi5 KBD=us kbprobe`, and the
// development loader takes it (tests/hw.py).
//
//   void kernel_main(const void *dtb, u64 el)      does not return
//
// It calls kbd_rx over and over and says, a fact to a line, on the console
// and on the header pins both:
//
//   no keyboard    every five seconds while there is none: the four ports'
//                  registers (controller 0's ports 1 and 2, then controller
//                  1's), and the ports passed over, a bit each in that order
//   keyboard       one has been set up: its controller, port, the port's
//                  register, speed (1 full, 2 low, 3 high), slot, endpoint
//                  0's packet, the interrupt endpoint's index (2 n + 1 for
//                  endpoint n), packet and interval, and then every byte of
//                  its configuration (255 at most)
//   gave up        setting up what is in a port ended early: where, as the
//                  number of bytes past kbd_rx of the instruction after the
//                  call that gave up (objdump -d of kbd.o has it), the last
//                  event's four words, how much had been handed over, and
//                  the ports now passed over. Handed over: the commands (1
//                  the slot asked for, 2 the address, then the endpoint set
//                  up, with endpoint 0's packet put right before it if the
//                  device's was not the one guessed) and endpoint 0's parts
//                  (3 the device's descriptor asked for, 6 its
//                  configuration, 8 SET_CONFIGURATION, 0a SET_PROTOCOL, 0c
//                  SET_IDLE): what was handed over last is what failed, or
//                  it all went and what was read did not serve
//   report         every report that comes, its eight bytes
//   byte           every byte kbd_rx gives for it, and the character if it
//                  is ASCII
//   gone           the keyboard that was set up is no more: the last event
//
// A byte from either serial port: r resets (PSCI), c goes over to lines:
// from then on it is con_line that is called, as the image's console calls
// it, which reads both serial ports and the keyboard; what is typed is
// echoed, and a line ended with Enter is shown again as its bytes. The
// line "r" resets.
//
// On the Pi the watchdog is set for 16 s and fed each time round, so a hang
// or a trap ends in a reset and the board is back at the loader with no hand
// on it. The longest that kbd_rx stays away is the five seconds of one
// answer that never comes.
//
// Without BOARD_RPI5 it is for QEMU's virt machine with two of its xHCI
// controllers as PCI devices 1 and 2, which it gives their addresses first
// (tests/kbd_qemu.py).
//
// kbd.s's state is its own: the Makefile makes g_kbd global in a copy of the
// object, and the places in it that are read here are named as kbd.s names
// them.
//
// Not part of the image. Deleted when the bench no longer needs it.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "board.inc"

        .set    XHCI, 0                         // xhci.inc's names
        .include "xhci.inc"
        .equ    K_IN, 0x0d0                     // kbd.s's
        .equ    K_UP, 0x13d
        .equ    K_SKIP, 0x13e
        .equ    K_PSC, 0x140
        .equ    ECAM, 0x3f000000                // virt's PCI configuration space (highmem-ecam=off)

        .text

// x19 g_kbd, w20 whether a keyboard was set up when last looked, w21 its
// ring's place then, x22 when "no keyboard" is next said, w23 lines or
// bytes, x24 what was read.
fn kernel_main
        bl      fdt_scan                        // how PSCI is called, for the reset
        .ifdef  BOARD_RPI5
        mov     x0, #0xc200                     // the header pins a console too: 115200
        movk    x0, #1, lsl #16
        mov     x1, #1
        bl      llm_init
        .else
        mov     x9, #ECAM                       // QEMU's two controllers: where XHCI_0 says,
        ldr     x11, k_xhci                     // and may be read, written and read from
        mov     w12, #6
        add     x10, x9, #1 << 15
        str     w11, [x10, #0x10]
        str     wzr, [x10, #0x14]
        strh    w12, [x10, #4]
        add     x10, x9, #2 << 15
        add     w11, w11, #0x100000
        str     w11, [x10, #0x10]
        str     wzr, [x10, #0x14]
        strh    w12, [x10, #4]
        .endif
        adr     x0, s_hello
        bl      con_puts
        adrl    x19, g_kbd
        mov     w20, #0
        mov     w21, #0
        mov     x22, #0
        mov     w23, #0

loop:
        .ifdef  BOARD_RPI5
        bl      wdog
        .endif
        cbnz    w23, 3f
        bl      serial
        cmp     w0, #'r'
        b.eq    sys_reset
        cmp     w0, #'c'
        b.ne    1f
        mov     w23, #1
        adr     x0, s_lines
        bl      con_puts
        b       loop
1:      bl      kbd_rx
        mov     x24, x0
        bl      state
        tbnz    x24, #63, loop
        adr     x0, s_byte                      // a byte typed
        bl      con_puts
        mov     x0, x24
        mov     w1, #2
        bl      hx
        sub     w9, w24, #' '
        cmp     w9, #0x7e - ' '
        b.hi    2f
        mov     w0, #' '
        bl      con_putc
        mov     w0, w24
        bl      con_putc
2:      mov     w0, #'\n'
        bl      con_putc
        b       loop

3:      bl      con_line                        // lines: the console's own reading
        mov     x24, x0
        bl      state
        tbnz    x24, #63, loop
        adrl    x25, g_line
        ldrb    w9, [x25]
        cmp     w9, #'r'
        ccmp    x24, #1, #0, eq
        b.eq    sys_reset
        adr     x0, s_line
        bl      con_puts
4:      cbz     x24, 5f
        mov     w0, #' '
        bl      con_putc
        ldrb    w0, [x25], #1
        mov     w1, #2
        bl      hx
        sub     x24, x24, #1
        b       4b
5:      mov     w0, #'\n'
        bl      con_putc
        b       loop

// serial: x0 = a byte from the console's UART or the header pins', or -1.
// Uses llm_getc's.
serial: ldr     x9, k_con
        cbz     x9, 1f
        ldr     w10, [x9, #0x18]
        tbnz    w10, #4, 1f
        ldr     w0, [x9]
        and     x0, x0, #0xff
        ret
1:      b       llm_getc

// state: say what kbd_rx has changed since the last time. Uses x0-x7,
// x9-x17, x25-x28.
state:  stp     x29, x30, [sp, #-16]!
        ldr     x9, [x19, #U_FAIL]              // it gave up
        cbz     x9, 1f
        str     xzr, [x19, #U_FAIL]
        adrl    x10, kbd_rx
        sub     x25, x9, x10
        adr     x0, s_fail
        bl      con_puts
        mov     x0, x25
        mov     w1, #4
        bl      hx
        bl      event
        adr     x0, s_rings
        bl      con_puts
        ldr     w0, [x19, #U_STATE]
        mov     w1, #2
        bl      hx
        mov     w0, #' '
        bl      con_putc
        ldr     w0, [x19, #U_STATE + 8]
        mov     w1, #2
        bl      hx
        adr     x0, s_skip
        bl      con_puts
        ldrb    w0, [x19, #K_SKIP]
        mov     w1, #2
        bl      hx
        mov     w0, #'\n'
        bl      con_putc

1:      ldrb    w9, [x19, #K_UP]
        cmp     w9, w20
        b.eq    4f
        mov     w20, w9
        cbnz    w9, 2f
        adr     x0, s_gone                      // it has gone
        bl      con_puts
        bl      event
        mov     w0, #'\n'
        bl      con_putc
        b       6f

2:      ldr     w21, [x19, #U_STATE + 16]       // it has been set up
        adr     x25, t_found
        ldr     x9, [x19, #U_XHCI]
        ldr     x10, k_xhci
        sub     x9, x9, x10
        lsr     x0, x9, #20
        bl      3f
        ldr     x9, [x19, #K_PSC]
        ldr     x10, [x19, #U_XHCI + 8]
        sub     x9, x9, x10
        sub     x9, x9, #O_PORT - 16
        lsr     x0, x9, #4
        bl      3f
        ldr     x9, [x19, #K_PSC]
        ldr     w26, [x9]
        mov     x0, x26
        bl      3f
        ubfx    x0, x26, #10, #4
        bl      3f
        ldr     w0, [x19, #U_SLOT]
        bl      3f
        add     x9, x19, #U_INPUT
        ldrh    w0, [x9, #2 * C_SIZE + 6]
        bl      3f
        ldrb    w0, [x19, #K_IN]
        bl      3f
        ldrh    w0, [x19, #K_IN + 2]
        bl      3f
        ldrb    w0, [x19, #K_IN + 4]
        bl      3f
        adr     x0, s_config
        bl      con_puts
        add     x25, x19, #U_DATA
        ldrh    w26, [x25, #2]
        cmp     w26, #255
        mov     w9, #255
        csel    w26, w26, w9, lo
        bl      bytes
        b       6f
3:      mov     x27, x30                        // the next name of t_found, and x0 in hex
        mov     x28, x0
        mov     x0, x25
        bl      con_puts
31:     ldrb    w9, [x25], #1
        cbnz    w9, 31b
        mov     x0, x28
        mov     w1, #8
        bl      hx
        ret     x27

4:      cbz     w20, 5f                         // a report has come: the ring has moved on
        ldr     w9, [x19, #U_STATE + 16]
        cmp     w9, w21
        b.eq    6f
        mov     w21, w9
        cbnz    w23, 6f
        adr     x0, s_report
        bl      con_puts
        add     x25, x19, #U_CSW
        mov     w26, #8
        bl      bytes
        b       6f

5:      mrs     x9, cntpct_el0                  // none: say so every five seconds
        cmp     x9, x22
        b.lo    6f
        mrs     x10, cntfrq_el0
        add     x10, x10, x10, lsl #2
        add     x22, x9, x10
        adr     x0, s_none
        bl      con_puts
        ldr     x25, k_xhci
        mov     w26, #2
51:     ldrb    w9, [x25]
        add     x27, x25, x9
        ldr     w0, [x27, #O_PORT]
        mov     w1, #8
        bl      hx
        mov     w0, #' '
        bl      con_putc
        ldr     w0, [x27, #O_PORT + 16]
        mov     w1, #8
        bl      hx
        mov     w0, #' '
        bl      con_putc
        add     x25, x25, #0x100000
        subs    w26, w26, #1
        b.ne    51b
        adr     x0, s_skip + 1
        bl      con_puts
        ldrb    w0, [x19, #K_SKIP]
        mov     w1, #2
        bl      hx
        mov     w0, #'\n'
        bl      con_putc
6:      ldp     x29, x30, [sp], #16
        ret

// event: the last event's four words. Uses x5, x6 and hx's.
event:  mov     x6, x30
        mov     w5, #0
1:      mov     w0, #' '
        bl      con_putc
        add     x9, x19, #U_EV
        ldr     w0, [x9, x5, lsl #2]
        mov     w1, #8
        bl      hx
        add     w5, w5, #1
        cmp     w5, #4
        b.lo    1b
        ret     x6

// bytes: w26 bytes from x25, in hex, and a newline. Uses x5 and hx's.
bytes:  mov     x5, x30
1:      cbz     w26, 2f
        mov     w0, #' '
        bl      con_putc
        ldrb    w0, [x25], #1
        mov     w1, #2
        bl      hx
        sub     w26, w26, #1
        b       1b
2:      mov     w0, #'\n'
        bl      con_putc
        ret     x5

// hx: x0 in hex, its w1 lowest digits. Uses x0-x4 and con_putc's.
hx:     mov     x4, x30
        mov     x2, x0
        lsl     w3, w1, #2
1:      sub     w3, w3, #4
        lsr     x0, x2, x3
        and     w0, w0, #15
        cmp     w0, #10
        add     w0, w0, #'0'
        b.lo    2f
        add     w0, w0, #'a' - '0' - 10
2:      bl      con_putc
        cbnz    w3, 1b
        ret     x4

// The other cores are not started.
fn smp_enter
        b       cpu_halt

        .balign 8
k_con:  .quad   UART_CON
k_xhci: .quad   XHCI_0
s_hello:        .asciz  "\nllm.asm-pi keyboard probe; r resets, c goes over to lines\n"
s_lines:        .asciz  "lines: what con_line reads, from the keyboard too; the line r resets\n"
s_none:         .asciz  "no keyboard; ports "
s_skip:         .asciz  " passed over "
s_fail:         .asciz  "gave up at kbd_rx + "
s_rings:        .asciz  " handed over "
s_gone:         .asciz  "gone; event"
s_report:       .asciz  "report"
s_byte:         .asciz  "byte "
s_line:         .asciz  "line"
s_config:       .asciz  "\nconfiguration"
t_found:        .asciz  "keyboard: controller "
                .asciz  " port "
                .asciz  " register "
                .asciz  " speed "
                .asciz  " slot "
                .asciz  " packet "
                .asciz  "\nendpoint index "
                .asciz  " packet "
                .asciz  " interval "
