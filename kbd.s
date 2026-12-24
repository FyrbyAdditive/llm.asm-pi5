// ============================================================================
// kbd.s -- a USB keyboard on the Pi 5, polled: the console's third port.
// Linked only by `make KBD=us` (or uk, se, es), with one layout's tables
// assembled in (kbd/); an image built without KBD has nothing of this
// (docs/DESIGN.md, D35).
//
//   s64 kbd_rx(void)       a byte typed, or -1. Looks at the controller once
//                          and returns: con_line calls it when neither serial
//                          port has a byte
//
// NOT YET RUN ON A BOARD (24 Dec 2026). Under QEMU, whose controller is not
// RP1's (xhci.inc says in what), it finds, sets up and reads that emulator's
// keyboard at full and at high speed, on either controller and port, loses
// it and finds the next (`make test-kbd`, tests/kbd_qemu.py); the keys'
// bytes are held on the computer for every key of every layout
// (tests/keys.py). No low-speed keyboard, and no real one, has been through
// it, and nothing of it has met RP1.
//
// The keyboard is in a socket of the board itself, no hub between: on port
// 1 or 2 of either of RP1's two controllers, at low, full or high speed. It
// is one that has the boot protocol (an interface of class 3, subclass 1,
// protocol 1), which every BIOS asks of a keyboard: a report of eight bytes,
// the modifiers' bits and up to six key numbers. One keyboard at a time.
//
// While there is none, the four ports are looked at twice a second. A port
// with something in it: its controller is started from nothing, the port
// reset once it shows the device again, and the device given a slot and an
// address, asked for its descriptor's first eight bytes and its
// configuration, the keyboard's interface and its interrupt endpoint found
// there, the endpoint configured, SET_CONFIGURATION, SET_PROTOCOL (boot),
// SET_IDLE (a report when a key changes, none between), and one transfer
// handed over. That takes about a quarter of a second, in which nothing else
// is polled. If any of it gives up (U_FAIL has where), the port is left
// alone until it has been empty.
//
// With a keyboard set up, the controller asks it for a report by itself, as
// often as the endpoint says. kbd_rx looks at the event ring: a report is
// compared with the one before, each key number that is new is a key
// pressed and is turned into bytes by the layout, and the transfer is handed
// over again. The last key pressed repeats, after half a second and then 32
// times a second, for as long as it stays in the reports. An event that says
// the transfer failed, or that a port changed and ours is no longer enabled,
// ends it: the controller is halted and the ports are looked at again.
// Nothing looks while kbd_rx is not called, which is while a reply is
// written: the first report of that time waits in the ring, the rest are
// never asked for.
//
// A key's bytes: ASCII, or a Latin-1 character as its two bytes of UTF-8, or
// the euro sign's three; Shift, and AltGr where the layout has it. Not
// looked at: Ctrl, the left Alt, the GUI keys, Caps Lock and the other
// locks, the arrows and everything past key number 0x38 but ISO's extra key,
// the number pad.
//
// A dead key (the Swedish and the Spanish layouts have them) types nothing
// and waits for the next key that types something: with a letter that has
// the accent in Latin-1 it is that letter, with Space the accent alone, with
// Backspace nothing, and with anything else the accent and then that key's
// own character. Only in a layout that has one (DEAD).
//
// The controller's part is xhci.inc, as in usb.s. g_kbd is its state and the
// keyboard's.
//
// Facts: xhci.inc's; a low- or full-speed device's contexts, endpoint 0's
// packet size and the interrupt endpoint's interval as Linux's xhci-mem.c
// and U-Boot's xhci.c work them out; the boot protocol, its report and the
// two class requests from the HID specification 1.11 (appendix B and F,
// section 7.2); the key numbers from the HID Usage Tables (keyboard page);
// all read as references. Written fresh.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "board.inc"

        .set    XHCI, 0                         // xhci.inc's names
        .include "xhci.inc"
        .equ    T_EVALUATE, 13 << 10
        .equ    KEYS, 54                        // in a table of the layout: 0x04 to 0x38, and 0x64

// g_kbd is xhci.inc's state, and of the keyboard:
        .equ    K_IN, 0x0d0                     // the endpoint: a byte of index (DCI), a byte 0, 16 bits
                                                // of packet size; then its interval as the keyboard gives it
        .equ    K_NEXT, 0x120                   // when to look at the ports again or, with a keyboard,
                                                // when the held key repeats; the counter's
        .equ    K_PREV, 0x128                   // the report before
        .equ    K_Q, 0x130                      // bytes typed and not yet given, the next the lowest
        .equ    K_BYTES, 0x138                  // the held key's bytes
        .equ    K_KEY, 0x13c                    // and its number, a byte; 0: none
        .equ    K_UP, 0x13d                     // a byte: a keyboard is set up
        .equ    K_SKIP, 0x13e                   // a byte, a bit a port: what is there is not tried
        .equ    K_DEAD, 0x13f                   // a byte: the dead key that waits, 1 to 5; 0: none
        .equ    K_PSC, 0x140                    // our port's register

        .section .last, "ax"                    // link.ld: behind everything, so that what an
                                                // image has without this lies where it did
        .ifdef  KBD_US
        .include "kbd/us.inc"
        .endif
        .ifdef  KBD_UK
        .include "kbd/uk.inc"
        .endif
        .ifdef  KBD_SE
        .include "kbd/se.inc"
        .endif
        .ifdef  KBD_ES
        .include "kbd/es.inc"
        .endif
        .ifdef  DEAD
// The letters that take an accent, and each one's row: the Latin-1 capital
// with the grave, the acute, the circumflex, the tilde, the diaeresis (the
// layout's t_dead has the accents in that order), or 0. The small letter is
// 0x20 on. Y's last is the small one's less that, since Latin-1 has no
// capital for it.
t_base: .ascii  "AEIOUYN"
t_join: .byte   0xc0, 0xc1, 0xc2, 0xc3, 0xc4
        .byte   0xc8, 0xc9, 0xca, 0, 0xcb
        .byte   0xcc, 0xcd, 0xce, 0, 0xcf
        .byte   0xd2, 0xd3, 0xd4, 0xd5, 0xd6
        .byte   0xd9, 0xda, 0xdb, 0, 0xdc
        .byte   0, 0xdd, 0, 0, 0xdf
        .byte   0, 0, 0, 0xd1, 0
        .endif
        .balign 4

// x19 g_kbd, x20 the controller, x21 its operational registers, x22 runtime,
// x23 doorbells. In the setting up: w24 the port and then the interface,
// w25 the speed, w26 the slot, x27 the input context, w28 endpoint 0's
// packet and then the configuration. In the frame, from 96: K_SKIP as it is
// to be, this port's bit of it, and the port.
fn kbd_rx
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        adrl    x19, g_kbd
        ldp     x20, x21, [x19, #U_XHCI]
        ldp     x22, x23, [x19, #U_XHCI + 16]
        ldrb    w9, [x19, #K_UP]
        cbz     w9, look
1:      bl      next                            // what has come
        cbz     w0, 3f
        ldr     x9, [x19, #U_LAST]
        cmp     x2, x9
        b.ne    2f
        cmp     w0, #1                          // the transfer's: all that was asked for, or less
        ccmp    w0, #13, #4, ne
        b.ne    gone
        add     x9, x19, #U_CSW
        dc      ivac, x9
        ldr     x0, [x9]
        mrs     x1, cntpct_el0
        bl      report
        bl      listen
        b       1b
2:      ldr     x9, [x19, #K_PSC]               // something else's, a port's: ours still enabled?
        ldr     w9, [x9]
        tbnz    w9, #1, 1b
        b       gone
3:      mrs     x1, cntpct_el0
        bl      again
give:   bl      take
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret

// fail: give up on what is in the port, from any depth (nothing below
// kbd_rx keeps a frame): it is not tried again until it has left.
fail:   adrl    x19, g_kbd
        str     x30, [x19, #U_FAIL]
        ldp     w9, w10, [sp, #96]
        orr     w9, w9, w10
        strb    w9, [x19, #K_SKIP]
// gone: no keyboard any more. The controller is halted, so it sends nothing
// and touches none of our memory.
gone:   strb    wzr, [x19, #K_UP]
        strb    wzr, [x19, #K_KEY]
        ldr     w9, [x21, #O_CMD]
        and     w9, w9, #~1
        str     w9, [x21, #O_CMD]
        b       give

// look: twice a second, ports 1 and 2 of both controllers; the first that
// has something in it and is not passed over is set up.
look:   mrs     x9, cntpct_el0
        ldr     x10, [x19, #K_NEXT]
        cmp     x9, x10
        b.lo    give
        mrs     x10, cntfrq_el0
        add     x9, x9, x10, lsr #1
        str     x9, [x19, #K_NEXT]
        ldrb    w28, [x19, #K_SKIP]
        ldr     x20, k_xhci
        mov     w27, #1
1:      ldrb    w9, [x20]
        add     x21, x20, x9
        mov     w24, #1
2:      add     x11, x21, #O_PORT - 16
        add     x11, x11, x24, lsl #4
        ldr     w9, [x11]
        tbnz    w9, #0, 3f
        bic     w28, w28, w27                   // empty: whatever comes next is tried
        b       4f
3:      tst     w28, w27
        b.eq    5f
4:      lsl     w27, w27, #1
        add     w24, w24, #1
        cmp     w24, #3
        b.lo    2b
        add     x20, x20, #0x100000
        cmp     w27, #16
        b.lo    1b
        strb    w28, [x19, #K_SKIP]
        b       give

5:      stp     w28, w27, [sp, #96]
        str     w24, [sp, #104]
        mov     x9, x19                         // the state from nothing
        mov     x10, #U_SIZE
6:      stp     xzr, xzr, [x9], #16
        subs    x10, x10, #16
        b.ne    6b
        strb    w28, [x19, #K_SKIP]

        .set    XHCI, 1                         // the controller that `pick` gives, started: x20 to x23
        .include "xhci.inc"

        ldr     w24, [sp, #104]                 // the port: the controller's start took what
        add     x9, x21, #O_PORT - 16           // it knew, and it has to see what is in it again
        add     x9, x9, x24, lsl #4
        str     x9, [x19, #K_PSC]
        mov     w10, #1
        mov     w11, #1
        bl      await
        mov     x0, #100                        // a plug just pushed in has settled
        bl      pause
        ldr     x9, [x19, #K_PSC]
        mov     w10, #0x210                     // powered, and reset
        str     w10, [x9]
        mov     w10, #1 << 21
        mov     w11, w10
        bl      await
        mov     x0, #20
        bl      pause
        ldr     x11, [x19, #K_PSC]
        ldr     w9, [x11]
        ubfx    w25, w9, #10, #4                // 1 full speed, 2 low, 3 high
        mov     w10, #0xfe0000                  // the changes seen; the power kept
        orr     w10, w10, #0x200
        str     w10, [x11]
        tbnz    w9, #1, 7f                      // enabled, or nothing we can talk to
        bl      fail
7:      mov     w0, #T_ENABLE
        mov     x1, #0
        bl      command
        lsr     w26, w0, #24
        str     w26, [x19, #U_SLOT]
        add     x9, x19, #U_DEVICE
        orr     x9, x9, #BUS
        str     x9, [x19, x26, lsl #3]

        add     x27, x19, #U_INPUT              // the slot and endpoint 0, and an address
        mov     w9, #3
        str     w9, [x27, #4]
        lsl     w9, w25, #20
        orr     w9, w9, #1 << 27
        str     w9, [x27, #C_SIZE]
        lsl     w9, w24, #16
        str     w9, [x27, #C_SIZE + 4]
        mov     w28, #8                         // endpoint 0's packet: at low speed, and at full
        cmp     w25, #3                         // until the device has said; 64 at high
        b.lo    8f
        mov     w28, #64
8:      mov     w9, #(3 << 1) | (4 << 3)        // three tries, a control endpoint
        orr     w10, w9, w28, lsl #16
        str     w10, [x27, #2 * C_SIZE + 4]
        add     x9, x19, #U_RINGS + RING * 16
        orr     x9, x9, #BUS
        orr     x9, x9, #1
        str     x9, [x27, #2 * C_SIZE + 8]
        mov     w9, #8
        str     w9, [x27, #2 * C_SIZE + 16]
        orr     x1, x27, #BUS
        mov     w0, #T_ADDRESS
        orr     w0, w0, w26, lsl #24
        bl      command
        mov     x0, #10
        bl      pause

        ldr     x1, k_device                    // its descriptor's first eight bytes: the last of
        mov     x2, #8                          // them is endpoint 0's packet
        bl      control
        ldrb    w9, [x19, #U_DATA + 7]
        cmp     w9, w28
        b.eq    9f
        mov     w10, #(3 << 1) | (4 << 3)       // not what was guessed: the controller is told
        orr     w10, w10, w9, lsl #16
        str     w10, [x27, #2 * C_SIZE + 4]
        mov     w10, #2
        str     w10, [x27, #4]
        orr     x1, x27, #BUS
        mov     w0, #T_EVALUATE
        orr     w0, w0, w26, lsl #24
        bl      command
9:      ldr     x1, k_config                    // the configuration: which it is, the boot
        mov     x2, #255                        // keyboard's interface, and that interface's
        bl      control                         // interrupt endpoint
        add     x9, x19, #U_DATA
        ldrb    w28, [x9, #5]
        ldrh    w10, [x9, #2]
        cmp     w10, #255
        mov     w11, #255
        csel    w10, w10, w11, lo
        add     x10, x9, x10
        mov     w11, #0                         // not in that interface yet
10:     ldrb    w12, [x9]                       // a descriptor: its length and kind
        ldrb    w13, [x9, #1]
        cbnz    w12, 11f
        bl      fail
11:     cmp     w13, #4                         // an interface: class 3, subclass 1, protocol 1?
        b.ne    12f
        ldr     w11, [x9, #5]
        and     w11, w11, #0xffffff
        mov     w14, #0x0103
        movk    w14, #1, lsl #16
        cmp     w11, w14
        cset    w11, eq
        ldrb    w24, [x9, #2]                   // its number
        b       13f
12:     cbz     w11, 13f
        cmp     w13, #5                         // an endpoint: interrupt, and in?
        b.ne    13f
        ldrb    w14, [x9, #3]
        and     w14, w14, #3
        cmp     w14, #3
        b.ne    13f
        ldrb    w14, [x9, #2]
        tbnz    w14, #7, 14f
13:     add     x9, x9, x12
        cmp     x9, x10
        b.lo    10b
        bl      fail                            // no boot keyboard in it

14:     and     w14, w14, #15                   // the endpoint's index, packet and interval
        lsl     w14, w14, #1
        add     w14, w14, #1
        strb    w14, [x19, #K_IN]
        ldrh    w15, [x9, #4]
        and     w15, w15, #0x7ff
        strh    w15, [x19, #K_IN + 2]
        ldrb    w0, [x9, #6]
        strb    w0, [x19, #K_IN + 4]
        mov     w11, #1                         // the slot again, and the endpoint
        lsl     w12, w11, w14
        orr     w12, w12, #1
        str     w12, [x27, #4]
        lsl     w12, w25, #20
        orr     w12, w12, w14, lsl #27
        str     w12, [x27, #C_SIZE]
        add     x1, x19, #K_IN
        mov     w2, #7 << 3                     // an interrupt endpoint, in
        add     x3, x19, #U_RINGS + 2 * RING * 16
        bl      endpoint
        ldrb    w9, [x19, #K_IN]
        add     x10, x27, x9, lsl #CTX
        ldrh    w12, [x19, #K_IN + 2]           // a packet each time it is asked
        orr     w12, w12, w12, lsl #16
        str     w12, [x10, #C_SIZE + 16]
        ldrb    w11, [x19, #K_IN + 4]           // how often: at high speed 2^(n-1) eighths of a
        sub     w12, w11, #1                    // millisecond; at low and full n milliseconds, as
        cmp     w25, #3                         // the power of two below. From 1 ms to 128
        b.hs    15f
        lsl     w11, w11, #3
        clz     w11, w11
        mov     w12, #31
        sub     w12, w12, w11
15:     mov     w11, #3
        cmp     w12, w11
        csel    w12, w12, w11, gt
        mov     w11, #10
        cmp     w12, w11
        csel    w12, w12, w11, lt
        lsl     w12, w12, #16
        str     w12, [x10, #C_SIZE]
        orr     x1, x27, #BUS
        mov     w0, #T_CONFIGURE
        orr     w0, w0, w26, lsl #24
        bl      command
        mov     w1, #0x0900                     // SET_CONFIGURATION
        orr     w1, w1, w28, lsl #16
        mov     x2, #0
        bl      control
        mov     x1, #0x0b21                     // SET_PROTOCOL, to the interface: 0, the boot
        orr     x1, x1, x24, lsl #32            // protocol's report
        mov     x2, #0
        bl      control
        mov     x1, #0x0a21                     // SET_IDLE, to the interface: 0, a report when a
        orr     x1, x1, x24, lsl #32            // key changes and none between
        mov     x2, #0
        bl      control
        bl      listen
        mov     w9, #1
        strb    w9, [x19, #K_UP]
        b       give

// pick: the controller is the one whose port `look` found: x20 as it is.
pick:   ret

// listen: a transfer of one report handed over: the controller asks the
// keyboard by itself, and its event comes when a report has. A packet, 64
// bytes at most, which is the line there is for it. Uses x1-x5, x9-x14,
// x16.
listen: mov     x16, x30
        add     x4, x19, #U_STATE + 16
        add     x5, x19, #U_RINGS + 2 * RING * 16
        add     x1, x19, #U_CSW
        orr     x1, x1, #BUS
        ldrh    w2, [x19, #K_IN + 2]
        mov     w9, #64
        cmp     w2, w9
        csel    w2, w2, w9, lo
        mov     w3, #T_NORMAL | 0x20
        bl      enq
        add     x14, x19, #U_CSW
        bl      clean_to
        ldr     w9, [x19, #U_SLOT]
        ldrb    w10, [x19, #K_IN]
        str     w10, [x23, x9, lsl #2]
        ret     x16

// next: the next event, if one has come: x2, x3 = it and w0 = what it says
// (1 done, 13 done with less than asked, others not); w0 = 0 if none has.
// xhci.inc's `event` without the wait. Uses x9-x11, x14.
next:   ldr     x9, [x19, #U_EVQ]
        ldr     w10, [x19, #U_EVC]
        dc      ivac, x9
        mov     w0, #0
        ldp     x2, x3, [x9]
        ubfx    x11, x3, #32, #1
        cmp     w11, w10
        b.ne    2f
        stp     x2, x3, [x19, #U_EV]
        add     x9, x9, #16
        add     x14, x19, #U_EVENTS + EVENTS * 16
        cmp     x9, x14
        b.lo    1f
        sub     x9, x9, #EVENTS * 16
        eor     w10, w10, #1
        str     w10, [x19, #U_EVC]
1:      str     x9, [x19, #U_EVQ]
        orr     x14, x9, #BUS                   // tell it how far we have read, and clear
        orr     x14, x14, #8                    // its "busy"
        str     w14, [x22, #I_ERDP]
        lsr     x14, x14, #32
        str     w14, [x22, #I_ERDP + 4]
        ubfx    x0, x3, #24, #8
2:      ret

// report: the report x0, its eight bytes with the modifiers the lowest, at
// the time x1. Each key number in it that the report before did not have is
// a key pressed: its bytes join the queue, and it is the key that repeats,
// first in half a second. The key that repeats does so no more once a report
// is without it. A report that says only that too many keys are down (a 1
// in each place) is passed over. Uses x0-x12, x17.
report: mov     x17, x30
        mov     x6, x0
        mov     x7, x1
        ubfx    x9, x0, #16, #8
        cmp     w9, #1
        b.eq    4f
        ldr     x5, [x19, #K_PREV]
        str     x6, [x19, #K_PREV]
        lsr     x4, x6, #16                     // the six key numbers, one at a time
1:      and     w3, w4, #0xff
        cmp     w3, #4
        b.lo    2f
        mov     x9, x5
        mov     w10, w3
        bl      has
        b.eq    2f
        mov     w0, w3
        and     w1, w6, #0xff
        bl      key
        cbz     w0, 2f
        str     w0, [x19, #K_BYTES]
        strb    w3, [x19, #K_KEY]
        mrs     x9, cntfrq_el0
        add     x9, x7, x9, lsr #1
        str     x9, [x19, #K_NEXT]
        bl      put
2:      lsr     x4, x4, #8
        cbnz    x4, 1b
        ldrb    w10, [x19, #K_KEY]
        cbz     w10, 4f
        mov     x9, x6
        bl      has
        b.eq    4f
        strb    wzr, [x19, #K_KEY]
4:      ret     x17

// has: is the key number w10 one of the six of the report x9? eq if it is.
// Uses x11, x12.
has:    lsr     x11, x9, #16
1:      and     w12, w11, #0xff
        cmp     w12, w10
        b.eq    2f
        lsr     x11, x11, #8
        cbnz    x11, 1b
2:      ret

// again: at the time x1, the held key once more if its time has come, and
// then 32 times a second. Uses x0, x9-x11.
again:  ldrb    w9, [x19, #K_KEY]
        cbz     w9, 1f
        ldr     x10, [x19, #K_NEXT]
        cmp     x1, x10
        b.lo    1f
        mrs     x9, cntfrq_el0
        add     x10, x1, x9, lsr #5
        str     x10, [x19, #K_NEXT]
        ldr     w0, [x19, #K_BYTES]
        b       put
1:      ret

// put: the bytes w0 (one to three, the first the lowest) join the queue.
// With fewer than three of its eight places free they are dropped. Uses
// x0, x9-x11.
put:    ldr     x9, [x19, #K_Q]
        clz     x10, x9                         // the free bits, to whole bytes
        and     w10, w10, #0x78
        cmp     w10, #24
        b.lo    1f
        mov     w11, #64
        sub     w11, w11, w10
        lsl     x0, x0, x11
        orr     x9, x9, x0
        str     x9, [x19, #K_Q]
1:      ret

// take: x0 = the queue's next byte, or -1. Uses x9.
take:   ldr     x0, [x19, #K_Q]
        cbz     x0, 1f
        lsr     x9, x0, #8
        str     x9, [x19, #K_Q]
        and     x0, x0, #0xff
        ret
1:      mov     x0, #-1
        ret

// key: w0 = the bytes (one to three, the first the lowest; 0: none) of the
// key number w0 held with the modifiers w1 (bits 1 and 5 Shift, bit 6
// AltGr), in the layout's tables (kbd/). With DEAD, a dead key gives none
// and is remembered, and the key after it gives what the two make; if they
// make nothing the accent's bytes go to the queue from here, and the key's
// own are given. Uses x9, x10; with DEAD x2, x8, x11 and x12 too, and put's.
key:
        .ifdef  ALTGR
        tbz     w1, #6, 2f
        adr     x9, t_altgr                     // with AltGr: the key's pair, or nothing
1:      ldrb    w10, [x9], #2
        cbz     w10, 5f
        cmp     w10, w0
        b.ne    1b
        ldurb   w0, [x9, #-1]
        b       4f
2:
        .endif
        sub     w9, w0, #4                      // 0x04 to 0x38, and then 0x64
        cmp     w9, #KEYS - 1
        b.lo    3f
        cmp     w0, #0x64
        b.ne    5f
        mov     w9, #KEYS - 1
3:      adr     x10, t_keys
        mov     w0, #0x22
        tst     w1, w0
        add     x0, x10, #KEYS
        csel    x10, x0, x10, ne
        ldrb    w0, [x10, x9]
4:
        .ifdef  DEAD
        cbz     w0, 6f                          // a key that types nothing leaves a dead key waiting
        ldrb    w10, [x19, #K_DEAD]
        adr     x9, t_dead - 1
        cbnz    w10, 42f
        mov     w10, #5                         // one of the layout's dead keys: it waits
41:     ldrb    w11, [x9, x10]
        cmp     w11, w0
        b.eq    43f
        subs    w10, w10, #1
        b.ne    41b
        b       utf
43:     strb    w10, [x19, #K_DEAD]
        b       5f
42:     strb    wzr, [x19, #K_DEAD]             // one waits, w10 which
        ldrb    w11, [x9, x10]                  // its own character
        cmp     w0, #0x7f                       // Backspace: it is forgotten
        b.eq    5f
        cmp     w0, #' '                        // Space: the accent alone
        b.ne    44f
        mov     w0, w11
        b       utf
44:     and     w12, w0, #0xffffffdf            // a letter as its capital: its row
        adr     x9, t_base
        mov     w2, #7
45:     subs    w2, w2, #1
        b.lo    46f
        ldrb    w8, [x9, x2]
        cmp     w8, w12
        b.ne    45b
        add     w2, w2, w2, lsl #2
        add     w2, w2, w10
        adr     x9, t_join - 1
        ldrb    w2, [x9, x2]
        cbz     w2, 46f
        eor     w12, w12, w0                    // small or capital, as the key was
        orr     w2, w2, w12
        cmp     w2, #0xdf                       // (the capital Y with a diaeresis)
        b.eq    46f
        mov     w0, w2
        b       utf
46:     mov     w2, w0                          // they make nothing: the accent, and then the
        mov     x8, x30                         // key's own
        mov     w0, w11
        bl      utf
        bl      put
        mov     w0, w2
        mov     x30, x8
utf:
        .endif
        .ifdef  LATIN
        tbz     w0, #7, 6f
        cmp     w0, #0x80
        b.eq    7f
        lsr     w9, w0, #6                      // Latin-1 as UTF-8: 110000xx, 10xxxxxx
        orr     w9, w9, #0xc0
        and     w0, w0, #0x3f
        orr     w0, w0, #0x80
        orr     w0, w9, w0, lsl #8
        .endif
6:      ret
5:      mov     w0, #0
        ret
        .ifdef  LATIN
7:      mov     w0, #0x82e2                     // the euro sign, U+20AC: e2 82 ac
        movk    w0, #0xac, lsl #16
        ret
        .endif

        .set    XHCI, 2                         // endpoint, enq, command, control
        .include "xhci.inc"

        .set    XHCI, 3                         // go, event, await, put64, drop, clean_to, pause
        .include "xhci.inc"

k_bridge:       .quad   BRIDGE                  // (not on a line of eight: .last is laid out in fours,
k_xhci:         .quad   XHCI_0                  // and has to stay so)
k_device:       .quad   0x0008000001000680      // GET_DESCRIPTOR: the device's, its first 8 bytes
k_config:       .quad   0x00ff000002000680      // the first configuration's, 255 at most

        .bss
        .balign 4096
g_kbd:  .space  U_SIZE
