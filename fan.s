// ============================================================================
// fan.s -- the Pi 5's fan connector: a four-wire fan, its speed set through
// RP1's second PWM block and read back from it.
//
//   void fan_init(void)    the fan to full speed
//   u64  fan_rpm(void)     its turns a minute; 0: none turns, or none is there
//   void fan_poll(void)    once a second: the speed the chip's temperature
//                          asks for
//
// fan_init and fan_rpm use x9-x11 (and x0, what fan_rpm returns); fan_poll
// uses x0-x2 and x9-x15 (it asks the time and the firmware). No stack.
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

fn fan_rpm
        mov     x9, #RP1
        add     x9, x9, #PWM1
        ldr     w0, [x9, #P_RPM]
        ret

fn fan_poll
        mov     x15, x30
        bl      timer_ns
        adrl    x10, g_fan
        ldr     x11, [x10]
        cmp     x0, x11
        b.lo    1f
        mov     x11, #0xca00                    // a second
        movk    x11, #0x3b9a, lsl #16
        add     x0, x0, x11
        str     x0, [x10]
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
1:      ret     x15

        .bss
        .balign 8
g_fan:  .space  8                               // the time of the next look, ns
