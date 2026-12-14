// ============================================================================
// sd.s -- the Pi 5's card slot: a polled SDHCI host, reading only.
//
//   u64 disk_init(void)                        the card to its fastest mode
//   u64 disk_read(u64 block, void *to, u64 n)  n blocks of 512 bytes
//   void disk_stop(void)                       the host's clock off; x0 kept
//
// The first two return 0, or where they gave up (an address in this file,
// for the bench). They use x0-x4 and x9-x17 and no stack. No command that
// writes to the card is ever sent.
//
// The firmware leaves the card at 3.3 V and 50 MHz, which is 23 MiB/s. Here
// it is started again and asked for 1.8 V signals and SDR104: 200 MHz, with
// the host choosing its sampling point (tuning), 92 MiB/s on the bench card.
// A card that keeps to 3.3 V, or will not do SDR104, runs at 50 MHz. The
// firmware finds the card again after a reset whichever it was left in.
//
// Blocks come through the host's buffer a word at a time. The bus carries 95
// MiB/s at most, so DMA has nothing left to give.
//
// Facts: the SD Host Controller specification 3.00 and the SD physical layer
// specification; what differs on the BCM2712 (the two writes to the block at
// 0x400) from the device tree and Linux's sdhci-brcmstb.c, read as a
// reference. Written fresh.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"

// The host's registers (device tree: mmc@fff000, "host" and "cfg")
        .equ    R_BLOCK, 0x04                   // block size, with the count << 16
        .equ    R_ARG, 0x08
        .equ    R_CMD, 0x0c                     // transfer mode, with the command << 16
        .equ    R_RESP, 0x10
        .equ    R_DATA, 0x20
        .equ    R_STATE, 0x24
        .equ    R_CTL1, 0x28                    // a byte: 2 four data lines, 4 high speed
        .equ    R_CLOCK, 0x2c                   // 16 bits: 1 on, 2 steady, 4 out to the card; 200 MHz / (2 * bits 15:8)
        .equ    R_STATUS, 0x30                  // bit 0 command done, 1 data done, 5 a block is in, 15 an error
        .equ    R_ENABLE, 0x34
        .equ    R_CTL2, 0x3e                    // 16 bits: 2:0 the mode, 8 1.8 V, 0x40 tune, 0x80 tuned
        .equ    C_PINS, 0x444                   // 2: the pads keep an SD card's timing
        .equ    C_50MHZ, 0x5ac                  // bit 31 with bit 0 clear: the clock comes through the delay line

// Commands: the command register's 16 bits, over the transfer mode's.
// Index << 24, then 0x1a0000 a checked 48-bit answer, 0x1b0000 one with busy,
// 0x090000 a 136-bit one, 0x020000 an unchecked one, 0x200000 data follows.
        .equ    GO_IDLE, 0                      // CMD0
        .equ    IF_COND, 0x081a0000             // CMD8
        .equ    APP, 0x371a0000                 // CMD55: the next one is an application command
        .equ    OP_COND, 0x29020000             // ACMD41
        .equ    VOLTAGE, 0x0b1a0000             // CMD11
        .equ    ALL_CID, 0x02090000             // CMD2
        .equ    REL_ADDR, 0x031a0000            // CMD3
        .equ    SELECT, 0x071a0000              // CMD7
        .equ    BUS_WIDTH, 0x061a0000           // ACMD6
        .equ    SWITCH, 0x063a0010              // CMD6: 64 bytes come back
        .equ    TUNE, 0x133a0010                // CMD19: 64 bytes for the host to judge
        .equ    READ, 0x123a0036                // CMD18: blocks, counted, CMD12 sent after them

        .text

fn disk_init
        mov     x17, x30
        ldr     x9, k_host
        strh    wzr, [x9, #R_CLOCK]             // these two only with the clock off
        mov     w10, #2
        str     w10, [x9, #C_PINS]
        mov     w10, #0x80000000
        str     w10, [x9, #C_50MHZ]
        strb    wzr, [x9, #R_CTL1]              // one data line, 3.3 V, as a card starts
        strh    wzr, [x9, #R_CTL2]
        ldr     w10, k_enable
        str     w10, [x9, #R_ENABLE]
        mov     w0, #0xfa01                     // 400 kHz
        bl      clock
        mov     w0, #GO_IDLE
        mov     w1, #0
        bl      cmd
        mov     w0, #1
        bl      pause
        mov     w0, #IF_COND
        mov     w1, #0x1aa                      // 2.7 to 3.6 V, and a pattern to echo
        bl      cmd
        mov     w13, #4096                      // a card may take a second to start
1:      mov     w0, #APP
        mov     w1, #0
        bl      cmd
        mov     w0, #OP_COND
        mov     w1, #0x41300000                 // 3.2 to 3.4 V; block addresses; 1.8 V signals wanted
        bl      cmd
        tbnz    w0, #31, 2f
        subs    w13, w13, #1
        b.ne    1b
        b       fail

2:      mov     w14, #1                         // the mode to ask for: 1, 50 MHz
        tbz     w0, #24, 3f
        mov     w14, #3                         // the card goes to 1.8 V: 3, SDR104
        mov     w0, #VOLTAGE
        mov     w1, #0
        bl      cmd
        strh    wzr, [x9, #R_CLOCK]             // clock off; the pads' supply, then
        ldr     x10, k_gio                      // the host's side of it
        ldr     w11, [x10, #4]
        orr     w11, w11, #8
        str     w11, [x10, #4]
        mov     w10, #8
        strh    w10, [x9, #R_CTL2]
        mov     w0, #10                         // the supply settles in 5 ms
        bl      pause
        mov     w0, #0xfa01
        bl      clock
        mov     w0, #1
        bl      pause

3:      mov     w0, #ALL_CID
        bl      cmd
        mov     w0, #REL_ADDR
        bl      cmd
        and     w13, w0, #0xffff0000            // the card's address
        mov     w0, #SELECT
        mov     w1, w13
        bl      cmd
        mov     w0, #APP
        bl      cmd
        mov     w0, #BUS_WIDTH
        mov     w1, #2                          // four data lines
        bl      cmd
        mov     w10, #2
        strb    w10, [x9, #R_CTL1]
        mov     w10, #64
        str     w10, [x9, #R_BLOCK]

4:      mov     w0, #SWITCH & 0xffff            // group 1 to mode w14, the others as they are
        movk    w0, #SWITCH >> 16, lsl #16
        mov     w1, #0xfff0
        movk    w1, #0x80ff, lsl #16
        orr     w1, w1, w14
        bl      cmd
        adrl    x4, g_switch
        mov     x2, #1
        mov     w3, #16
        bl      blocks
        mov     w0, #1                          // the card changes over within 8 clocks
        bl      pause
        adrl    x10, g_switch
        ldrb    w10, [x10, #16]                 // the mode group 1 is in now
        and     w10, w10, #15
        cmp     w10, w14
        b.eq    5f
        cmp     w14, #1
        b.eq    fail
        mov     w14, #1                         // no SDR104: 50 MHz it is
        b       4b

5:      strh    wzr, [x9, #R_CLOCK]
        mov     w10, #6
        strb    w10, [x9, #R_CTL1]
        ldrh    w10, [x9, #R_CTL2]
        cbz     w10, 6f                         // at 3.3 V there are no modes
        orr     w10, w10, w14                   // at 1.8 V the host's number for the
        strh    w10, [x9, #R_CTL2]              // mode is the card's
6:      mov     w0, #0x0201                     // 50 MHz
        cmp     w14, #3
        b.ne    7f
        mov     w0, #0x0001                     // 200 MHz
7:      bl      clock
        cmp     w14, #3
        b.ne    9f

        mov     w10, #0x20                      // tuning: the host says only "a block
        str     w10, [x9, #R_ENABLE]            // is in", and judges the blocks itself
        ldrh    w10, [x9, #R_CTL2]
        orr     w10, w10, #0x40
        strh    w10, [x9, #R_CTL2]
        mov     w13, #40
8:      mov     w0, #TUNE & 0xffff
        movk    w0, #TUNE >> 16, lsl #16
        mov     w11, #0x20
        bl      cmd_for
        mov     w0, #1
        bl      pause
        ldrh    w10, [x9, #R_CTL2]
        tbz     w10, #6, 81f
        subs    w13, w13, #1
        b.ne    8b
        b       fail
81:     tbz     w10, #7, fail                   // it found no sampling point
        ldr     w10, k_enable
        str     w10, [x9, #R_ENABLE]
9:      mov     x0, #0
        ret     x17

// u64 disk_read(u64 block, void *to, u64 n)
// At most 65535 blocks to a command. x13 block, x14 n left, x15 this command's.
fn disk_read
        mov     x17, x30
        ldr     x9, k_host
        mov     x13, x0
        mov     x4, x1
        mov     x14, x2
1:      mov     x15, #0xffff
        cmp     x14, x15
        csel    x15, x14, x15, lo
        mov     w10, #512
        orr     w10, w10, w15, lsl #16
        str     w10, [x9, #R_BLOCK]
        mov     w0, #READ & 0xffff
        movk    w0, #READ >> 16, lsl #16
        mov     w1, w13
        bl      cmd
        mov     x2, x15
        mov     w3, #128
        bl      blocks
        mov     w11, #2                         // the data's end, and CMD12's
        bl      until
        add     x13, x13, x15
        subs    x14, x14, x15
        b.ne    1b
        mov     x0, #0
        ret     x17

fail:   mov     x0, x30
        ret     x17

// cmd: send w0 (above) with the argument w1 and wait for its answer; x0 = the
// answer's first word. cmd_for: wait for the status bits w11 instead.
// until: only wait for the bits w11, and clear them. An error from the host,
// or 2^24 looks without the bits, goes to fail. They use x10-x12.
cmd:    mov     w11, #1
cmd_for:
        mov     x12, #1 << 24
1:      subs    x12, x12, #1
        b.eq    fail
        ldr     w10, [x9, #R_STATE]
        tbnz    w10, #0, 1b                     // the last command still on its way
        mov     w10, #-1
        str     w10, [x9, #R_STATUS]
        str     w1, [x9, #R_ARG]
        str     w0, [x9, #R_CMD]
until:  mov     x12, #1 << 24
1:      subs    x12, x12, #1
        b.eq    fail
        ldr     w10, [x9, #R_STATUS]
        tbnz    w10, #15, fail
        tst     w10, w11
        b.eq    1b
        str     w11, [x9, #R_STATUS]
        ldr     w0, [x9, #R_RESP]
        ret

// blocks: x2 blocks of w3 words each from the host's buffer to x4, which is
// left after them. Uses x10-x12, x16.
blocks: mov     x16, x30
1:      mov     w11, #0x20
        bl      until
        mov     w11, w3
2:      ldr     w10, [x9, #R_DATA]
        str     w10, [x4], #4
        subs    w11, w11, #1
        b.ne    2b
        subs    x2, x2, #1
        b.ne    1b
        ret     x16

// clock: the card's clock to w0 (R_CLOCK's divider, and bit 0). Uses x10.
clock:  strh    wzr, [x9, #R_CLOCK]
        strh    w0, [x9, #R_CLOCK]
1:      ldrh    w10, [x9, #R_CLOCK]
        tbz     w10, #1, 1b
        orr     w0, w0, #4
        strh    w0, [x9, #R_CLOCK]
        ret

// pause: x0 milliseconds. Uses x10, x11.
pause:  mrs     x10, cntfrq_el0
        mov     x11, #1000
        udiv    x10, x10, x11
        mul     x10, x10, x0
        mrs     x11, cntpct_el0
        add     x10, x10, x11
1:      mrs     x11, cntpct_el0
        cmp     x11, x10
        b.lo    1b
        ret

// void disk_stop(void)
// The model is in RAM and the card is not read again: the host's clock and
// the card's stop. disk_init starts them, and so does the firmware after a
// reset. Uses x9.
        .pushsection .last, "ax"                // link.ld
fn disk_stop
        ldr     x9, k_host
        strh    wzr, [x9, #R_CLOCK]
        ret
        .popsection

        .balign 8
k_host:         .quad   0x1000fff000
k_gio:          .quad   0x107d517c00            // gpio@7d517c00: bit 3 of its data word is the pads' supply, 1 for 1.8 V
k_enable:       .long   0x027f003b              // the status bits the host reports: every error, and what is waited for

        .bss
        .balign 8
g_switch:       .space  64                      // CMD6's answer
