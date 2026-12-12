// ============================================================================
// fan.s -- the Pi 5's fan connector: a four-wire fan, its speed set through
// RP1's second PWM block and read back from it, and the cores' rate, which
// goes by whether the fan turns.
//
//   void fan_init(void)    the fan to full speed
//   u64  fan_poll(void)    once a second: the watchdog fed, the speed the
//                          chip's temperature asks for, and the cores' rate
//                          if the fan has stopped or started. Returns the
//                          rate in Hz when it has just set one, else 0; the
//                          first call sets one
//
// fan_init uses x9-x11; fan_poll uses x0-x2 and x9-x15 (it asks the time and
// the firmware). No stack.
//
// The firmware leaves the fan's control pin (RP1's GPIO 45) an output held
// high, and the fan stands still: an operating system is to drive it. Low is
// full speed. Here the pin is given to channel 3 of PWM1, which holds it low
// for DUTY of every RANGE ticks of RP1's 50 MHz crystal: 24 kHz, as a fan's
// control input expects. RP1 counts the fan's own pulses and keeps the turns
// a minute in a register of the same block; a fan needs a second or two from
// standing still before that is more than 0.
//
// The speed: FLOOR up to 49.8 C, then a sixteenth of a tick more for each
// thousandth of a degree, full from 72.8 C. Never less than FLOOR, so the fan
// does not stop and need no start. On the bench's fan FLOOR is 3,300 turns a
// minute and full 8,400 to 9,000.
//
// The cores' rate is ours to ask the firmware for (initial_turbo=0 in
// config.txt). No fan turns: 2.4 GHz, the board's own. One does: the ARM
// clock's limit, which arm_freq in config.txt raises. The firmware sets the
// voltage to match (docs/DESIGN.md, D15).
//
// Facts: Raspberry Pi's device tree (the fan's node, rp1.dtsi) and Linux's
// pwm-rp1.c, clk-rp1.c, pinctrl-rp1.c and pwm-fan.c, read as a reference;
// each register's effect seen on the board (docs/RPI5.md). Written fresh.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "board.inc"

        .equ    CLOCKS, 0x18000                 // in RP1: its clocks,
        .equ    CLK_PWM1, 0x84                  //   PWM1's: 0x800 on, source << 5 (2: the crystal)
        .equ    PWM1, 0x9c000                   // the PWM block,
        .equ    P_GLOBAL, 0x00                  //   bit n: channel n runs; bit 31: take the new values
        .equ    P_RPM, 0x3c                     //   the fan's turns a minute
        .equ    P_CTL3, 0x44                    //   channel 3: 0x101 a pulse at the start of each period, 8 low for it
        .equ    P_RANGE3, 0x48
        .equ    P_DUTY3, 0x50
        .equ    PINS2, 0xd8000                  // and the pins from GPIO 34 on,
        .equ    PIN45, 0x5c                     //   GPIO 45's function: 0 PWM1, 5 an output of software's

        .equ    RANGE, 2048                     // ticks of 20 ns to a period
        .equ    FLOOR, 614                      // 30%

        .text

fn fan_init
        mov     x9, #RP1
        add     x10, x9, #CLOCKS
        ldr     w11, [x10, #CLK_PWM1]
        orr     w11, w11, #0x800
        orr     w11, w11, #0x40
        str     w11, [x10, #CLK_PWM1]
        add     x10, x9, #PWM1
        mov     w11, #RANGE
        str     w11, [x10, #P_RANGE3]
        str     w11, [x10, #P_DUTY3]
        mov     w11, #0x109
        str     w11, [x10, #P_CTL3]
        mov     w11, #8
        movk    w11, #0x8000, lsl #16
        str     w11, [x10, #P_GLOBAL]
        add     x10, x9, #PINS2
        mov     w11, #0x80                      // the function, the input's filter as it was
        str     w11, [x10, #PIN45]
        ret

fn fan_poll
        mov     x15, x30
        bl      timer_ns
        adrl    x10, g_fan
        ldr     x11, [x10]
        cmp     x0, x11
        b.lo    3f
        mov     x11, #0xca00                    // a second
        movk    x11, #0x3b9a, lsl #16
        add     x0, x0, x11
        str     x0, [x10]
        bl      wdog
        mov     w0, #0x0006                     // the temperature, in thousandths
        movk    w0, #3, lsl #16                 // of a degree
        mov     w1, #0
        mov     w2, #0
        bl      mbox
        mov     w9, #40000
        sub     w1, w1, w9
        asr     w1, w1, #4
        mov     w9, #FLOOR
        cmp     w1, w9
        csel    w1, w1, w9, gt
        mov     w9, #RANGE
        cmp     w1, w9
        csel    w1, w1, w9, lt
        mov     x9, #RP1
        add     x9, x9, #PWM1
        str     w1, [x9, #P_DUTY3]
        mov     w10, #8
        movk    w10, #0x8000, lsl #16
        str     w10, [x9, #P_GLOBAL]
        ldr     w1, [x9, #P_RPM]                // the fan: 1 it stands still, or
        cmp     w1, #0                          // none is there; 2 it turns
        mov     w13, #1
        cinc    w13, w13, ne
        adrl    x10, g_fan
        ldr     w14, [x10, #8]
        cmp     w13, w14                        // as at the last look: the rate
        b.eq    3f                              // stays
        str     w13, [x10, #8]
        mov     w2, #0x1800                     // 2.4 GHz
        movk    w2, #0x8f0d, lsl #16
        cbz     w1, 2f
        mov     w0, #0x0004                     // the ARM clock's limit
        movk    w0, #3, lsl #16
        mov     w1, #3
        mov     w2, #0
        bl      mbox
        mov     w2, w1
2:      mov     w0, #0x8002                     // the ARM clock's rate
        movk    w0, #3, lsl #16
        mov     w1, #3
        bl      mbox
        mov     x0, x1
        ret     x15
3:      mov     x0, #0
        ret     x15

        .bss
        .balign 8
g_fan:  .space  8                               // the time of the next look, ns;
        .space  8                               // the fan at the last: 0 not looked yet
