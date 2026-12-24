// ============================================================================
// drivers.s -- the two UARTs, timer, PSCI. Everything is polled.
//
//   void uart_init(void)                the console UART
//   void con_putc(u8 c)                 newline is sent as CR LF
//   void con_write(const u8 *p, u64 n)
//   void con_puts(const char *s)
//   s64  con_line(void)                 poll the console once: -1 until a line
//                                       is complete, then its length; the
//                                       text is in g_line, NUL-terminated.
//                                       Built with KBD (make KBD=us), it reads
//                                       kbd.s's USB keyboard as well
//   void llm_init(u64 baud, u64 text)   the LLM port's UART; with text set it
//                                       becomes a second console: con_putc
//                                       writes to both and con_line reads both
//   void llm_putc(u8 c)                 one raw byte to the LLM port
//   s64  llm_getc(void)                 one byte from it, or -1 if none waits;
//                                       0x100, once, if none waits and the UART
//                                       has lost bytes since it last said so
//   u64  timer_ns(void)                 nanoseconds since the counter started
//   u64  psci(u32 fn, u64 a, u64 b, u64 c)
//   mbox(u32 tag, u32 a, u32 b)         Pi only: one request to the firmware
//   void fb_off(void)                   Pi without the screen: the firmware's
//                                       display channels stopped
//   void wdog(void)                     Pi only: the board resets itself 16 s
//                                       from now unless this is called again
//   void cpu_off(void), cpu_halt(void), sys_off(void), sys_reset(void)
//   void sys_stop(void)                 cpu_halt, and no watchdog to end it
//
// A UART whose address in board.inc is 0 is absent: writes to it are dropped
// and nothing is ever read from it. The console PL011 keeps the baud rate the
// firmware set; the LLM port's is set here.
//
// Origin: written fresh, after alesha-pro/llm.asm 02-baremetal-os/drivers.asm
// (MIT) in its interface: polled serial, console write, line input, a
// nanosecond timer, power-off and reset.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "board.inc"

        .equ    UART_DR, 0x00
        .equ    UART_RSR, 0x04                  // bit 3: bytes have been lost; a write clears it
        .equ    UART_FR, 0x18                   // bit 4 receive empty, bit 5 transmit full
        .equ    UART_IBRD, 0x24
        .equ    UART_FBRD, 0x28
        .equ    UART_LCRH, 0x2c
        .equ    UART_CR, 0x30
        .equ    LINE_MAX, 1024
        .equ    MBOX_READ, 0x00                 // the VideoCore mailbox
        .equ    MBOX_EMPTY, 0x18                // bit 30: nothing to read
        .equ    MBOX_WRITE, 0x20
        .equ    MBOX_FULL, 0x38                 // bit 31: no room to write
        .equ    PM_RSTC, 0x1c                   // the watchdog: what it does at 0,
        .equ    PM_WDOG, 0x24                   // and its count; 0x5a on top of both

        .text

// void llm_init(u64 baud, u64 text)
fn llm_init
        ldr     x9, k_llm
        cbz     x9, 2f
        cbz     x1, 1f
        adrl    x10, g_text
        str     x9, [x10]
1:      str     wzr, [x9, #UART_CR]
        ldr     x10, k_clk8                     // divisor in 64ths, rounded:
        udiv    x10, x10, x0                    // (8 clock / baud + 1) / 2
        add     x10, x10, #1
        lsr     x11, x10, #7
        str     w11, [x9, #UART_IBRD]
        ubfx    x11, x10, #1, #6
        str     w11, [x9, #UART_FBRD]
        b       on

fn uart_init
        ldr     x9, k_con
        cbz     x9, 2f
        str     wzr, [x9, #UART_CR]
on:     mov     w10, #0x70                      // 8 bits, FIFOs
        str     w10, [x9, #UART_LCRH]
        mov     w10, #0x301                     // enable, transmit, receive
        str     w10, [x9, #UART_CR]
2:      ret

// void llm_putc(u8 c)                          Uses x9, x10, x12 only.
fn llm_putc
        ldr     x9, k_llm
        mov     w10, w0
        // falls through
// tx: send w10 on the UART at x9, if there is one. Uses x12.
tx:     cbz     x9, 2f
1:      ldr     w12, [x9, #UART_FR]
        tbnz    w12, #5, 1b
        str     w10, [x9, #UART_DR]
2:      ret

// s64 llm_getc(void)                           Uses x9, x10 only.
// A PL011 that is sent a byte with its 32 full drops it. It says so at once in
// its status register, which is looked at when the 32 have been taken, and
// again in bit 11 of the next byte it takes, whenever that comes, which is not
// (measured on the Pi: the write here does not take that second one back).
fn llm_getc
        ldr     x9, k_llm
        mov     x0, #-1
        cbz     x9, 2f
        ldr     w10, [x9, #UART_FR]
        tbnz    w10, #4, 1f
        ldr     w0, [x9, #UART_DR]
        and     x0, x0, #0xff
        ret
1:      ldr     w10, [x9, #UART_RSR]            // nothing waits
        tbz     w10, #3, 2f
        str     wzr, [x9, #UART_RSR]
        mov     w0, #0x100
2:      ret

// rx: x0 = a byte from the UART at x9, or -1. Uses x10.
rx:     mov     x0, #-1
        cbz     x9, 1f
        ldr     w10, [x9, #UART_FR]
        tbnz    w10, #4, 1f
        ldr     w0, [x9, #UART_DR]
        and     x0, x0, #0xff
1:      ret

// void con_putc(u8 c)                          Uses x9-x12, x16, x17 only.
fn con_putc
        mov     x11, x30
        .ifdef  DISPLAY
        bl      fb_putc                         // the screen
        .endif
        cmp     w0, #'\n'
        b.ne    1f
        mov     w10, #'\r'
        bl      2f
1:      mov     w10, w0
        bl      2f
        ret     x11
2:      mov     x16, x30                        // to every console there is
        ldr     x9, k_con
        bl      tx
        adrl    x9, g_text
        ldr     x9, [x9]
        bl      tx
        ret     x16

fn con_puts
        mov     x1, #-1                         // up to the NUL
        // falls through
fn con_write
        mov     x13, x0
        mov     x14, x1
        mov     x15, x30
1:      cbz     x14, 3f
        ldrb    w0, [x13], #1
        cmn     x14, #1
        b.ne    2f
        cbz     w0, 3f                          // con_puts: stop at the NUL
        add     x14, x14, #1
2:      sub     x14, x14, #1
        bl      con_putc
        b       1b
3:      ret     x15

// s64 con_line(void)
fn con_line
        push2   x29, x30
        push2   x19, x20
        ldr     x9, k_con
        bl      rx
        tbz     x0, #63, 1f
        adrl    x9, g_text
        ldr     x9, [x9]
        .ifdef  KBD
        bl      rx3                             // and then the keyboard
        .else
        bl      rx
        .endif
        tbnz    x0, #63, 8f                     // nothing received
1:      mov     w1, w0
        adrl    x19, g_line
        ldr     x20, [x19, #LINE_MAX]           // length so far
        cmp     w1, #'\r'
        ccmp    w1, #'\n', #4, ne
        b.eq    3f
        cmp     w1, #0x7f
        ccmp    w1, #8, #4, ne
        b.eq    2f
        cmp     w1, #' '                        // other control characters: ignore
        b.lo    7f
        cmp     x20, #LINE_MAX - 1
        b.hs    7f
        strb    w1, [x19, x20]
        add     x20, x20, #1
        mov     w0, w1
        bl      con_putc                        // echo
        b       7f
2:      cbz     x20, 7f                         // backspace
        sub     x20, x20, #1
        adr     x0, s_erase
        bl      con_puts
        b       7f
3:      strb    wzr, [x19, x20]                 // end of line
        mov     w0, #'\n'
        bl      con_putc
        mov     x0, x20
        str     xzr, [x19, #LINE_MAX]
        b       8f
7:      str     x20, [x19, #LINE_MAX]
        mov     x0, #-1
8:      pop2    x19, x20
        pop2    x29, x30
        ret

        .ifdef  KBD
// rx3: rx, and if that UART has no byte, kbd.s's: a byte typed on the USB
// keyboard, or -1. Behind .last (link.ld), so that con_line is as long as it
// is without the keyboard and nothing in .last moves either. Uses rx's and
// kbd_rx's, and x11.
        .pushsection .last.kbd, "ax"
rx3:    mov     x11, x30
        bl      rx
        mov     x30, x11
        tbnz    x0, #63, kbd_rx
        ret
        .popsection
        .endif

// u64 timer_ns(void)
fn timer_ns
        mrs     x9, cntpct_el0
        mrs     x10, cntfrq_el0
        ldr     x11, k_1e9
        udiv    x12, x9, x10                    // whole seconds, then the rest,
        msub    x13, x12, x10, x9               // so the product cannot overflow
        mul     x0, x12, x11
        mul     x13, x13, x11
        udiv    x13, x13, x10
        add     x0, x0, x13
        ret

        .ifdef  BOARD_RPI5
// mbox(u32 tag, u32 a, u32 b): one property tag to the firmware with the
// request words a, b, 0. x0, x1 = the first two words of its answer, x2 = its
// code (0x80000000: done), or 1, 2 if it never took the request or never
// answered. The firmware reads and writes RAM, not our cache: the buffer's
// line is written out before the request, and dropped again once the answer
// is in, because a load run ahead of the wait brings the request back into
// the cache. Uses x9-x14.
fn mbox
        adrl    x9, g_mbox
        mov     w10, #36                        // bytes, request
        stp     w10, wzr, [x9]
        mov     w10, #12                        // tag, room for the answer
        stp     w0, w10, [x9, #8]
        stp     wzr, w1, [x9, #16]              // request, its words
        stp     w2, wzr, [x9, #24]
        str     wzr, [x9, #32]                  // no more tags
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
        dc      civac, x9
        dsb     sy
        ldp     w0, w1, [x9, #20]
        ldr     w2, [x9, #4]
4:      ret
        .endif

        .ifdef  DISPLAY
// void fb_init(u64 scale): the firmware's frame buffer becomes fbcon.s's
// screen, its text at the size asked for (0: fbcon.s's own). The firmware
// picks the frame's size, and has a frame buffer only if a display was there
// as the board started; with none its answers are all 0, and that is no
// screen to fb_set. Nor is one that does not have 16-bit pixels.
fn fb_init
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x0, [sp, #32]
        mov     w0, #0x0003                     // the display's size
        movk    w0, #4, lsl #16
        mov     w1, #0
        mov     w2, #0
        bl      mbox
        mov     w19, w0
        mov     w20, w1
        mov     w0, #0x0001                     // its frame buffer
        movk    w0, #4, lsl #16
        mov     w1, #4096
        mov     w2, #0
        bl      mbox
        mov     w29, w0
        mov     w0, #0x0008                     // bytes from a pixel row to the next
        movk    w0, #4, lsl #16
        mov     w1, #0
        mov     w2, #0
        bl      mbox
        cmp     w0, w19, lsl #2                 // four bytes a pixel or more, or
        b.hs    1f                              // nothing at all
        mov     w3, w0
        mov     x0, x29
        mov     w1, w19
        mov     w2, w20
        ldr     x4, [sp, #32]
        bl      fb_set
1:      b       2f                              // the way out is in .last, so that this is as
        .pushsection .last, "ax"
2:      ldp     x19, x20, [sp, #16]             // long as it was before it took a size
        ldp     x29, x30, [sp], #48
        ret
        .popsection
        .endif

        .ifdef  BOARD_RPI5
        .ifndef DISPLAY
// void fb_off(void): the display channels the firmware started are stopped.
// With a display there as the board started, the firmware leaves the scaler
// reading a frame from memory over and over for each HDMI port, drawn on or
// not, and decode is 1.8% slower for it. Each channel that is enabled
// is reset and then not enabled, which is how Linux stops one. Only on the
// scaler this was tried on, version 0x54 (a BCM2712 D0): any other is left
// alone. Uses x9-x12.
fn fb_off
        mov     x9, #HVS & 0xffffffff
        movk    x9, #HVS >> 32, lsl #32
        ldr     w10, [x9]                       // the version, in its low byte
        and     w10, w10, #0xff
        cmp     w10, #0x54
        b.ne    3f
        add     x9, x9, #0x100                  // a channel's control: 0x100, 0x140, 0x180
        mov     w11, #3
1:      ldr     w10, [x9]
        tbz     w10, #31, 2f                    // not enabled
        orr     w12, w10, #1 << 30              // reset
        str     w12, [x9]
        and     w10, w10, #0x7fffffff
        str     w10, [x9]
2:      add     x9, x9, #0x40
        subs    w11, w11, #1
        b.ne    1b
3:      ret
        .endif
        .endif

        .ifdef  BOARD_RPI5
// void wdog(void): sixteen seconds, the most the watchdog counts, and then a
// full reset, as from a power-on. An image that hangs stops calling this.
// Uses x9-x11.
fn wdog
        mov     x9, #PM & 0xffffffff
        movk    x9, #PM >> 32, lsl #32
        mov     w10, #0xffff                    // 2^20 - 1 ticks of 1/65536 s
        movk    w10, #0x5a0f, lsl #16
        str     w10, [x9, #PM_WDOG]
        ldr     w10, [x9, #PM_RSTC]
        and     w10, w10, #0xffffffcf           // bits 4 and 5: 2, a full reset
        orr     w10, w10, #0x20
        mov     w11, #0x5a
        bfi     w10, w11, #24, #8
        str     w10, [x9, #PM_RSTC]
        ret
        .endif

// u64 psci(u32 fn, u64 a, u64 b, u64 c): by the method the device tree names.
fn psci
        adrl    x9, g_psci_smc
        ldr     w9, [x9]
        cbz     w9, 1f
        smc     #0
        ret
1:      hvc     #0
        ret

fn sys_reset
        mov     w0, #9
        b       1f
fn sys_off
        mov     w0, #8
        b       1f
fn cpu_off
        mov     w0, #2
1:      movk    w0, #0x8400, lsl #16            // PSCI 0x8400_00xx
        bl      psci
        // falls through if the call returns
fn sys_stop
        .ifdef  BOARD_RPI5
        mov     x9, #PM & 0xffffffff            // the watchdog off: what Linux
        movk    x9, #PM >> 32, lsl #32          // writes to stop it
        mov     w10, #0x102
        movk    w10, #0x5a00, lsl #16
        str     w10, [x9, #PM_RSTC]
        .endif
fn cpu_halt
1:      wfi
        b       1b

        .section .rodata
        .balign 8
k_con:          .quad   UART_CON
k_llm:          .quad   UART_LLM
k_clk8:         .quad   UART_LLM_CLK * 8
k_1e9:          .quad   1000000000
        .ifdef  BOARD_RPI5
k_mbox:         .quad   MBOX
        .endif
s_erase:        .asciz  "\b \b"

        .bss
        .balign 8
        .global g_line
g_line: .space  LINE_MAX                        // the line being typed
        .space  8                               // and its length
g_text: .space  8                               // the LLM port's UART when it is a console
        .ifdef  BOARD_RPI5
        .balign 64
g_mbox: .space  64                              // a request to the firmware, on a line of its own
        .endif
