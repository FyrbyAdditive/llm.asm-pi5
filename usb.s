// ============================================================================
// usb.s -- a USB drive on the Pi 5: one of RP1's two xHCI controllers, polled,
// reading only. Linked in place of sd.s by `make DISK=usb`.
//
//   u64 disk_init(void)                        the controller started, the drive made ready
//   u64 disk_read(u64 block, void *to, u64 n)  n blocks of 512 bytes
//   void disk_stop(void)                       both controllers halted; x0 kept
//
// The first two return 0, or where they gave up (an address in this file,
// for the bench; it is kept at g_usb + U_FAIL too). Nothing is recovered
// from: the caller starts again with disk_init, which resets the controller.
//
// On the board (14 Dec 2026, docs/RPI5.md): one 64 GB stick in a SuperSpeed
// socket, the model read at 179 MiB/s with its checksum right, and the eleven
// checks on the image; the same stick in a USB 2 socket, 38 MiB/s and the
// eleven checks; and the board started from the stick, no card in it, where
// the boot loader has had both controllers before us. Not run: no drive, any
// other drive.
//
// The drive is in a socket of the board itself, no hub between: on a
// controller's port 3 if it talks SuperSpeed, port 1 or 2 if not. It is a
// mass storage device of the bulk-only kind with blocks of 512 bytes, and is
// asked what every host asks before the first read: INQUIRY, TEST UNIT READY
// until it is, READ CAPACITY. A read is READ(10), MAXB blocks at most.
//
// The controller reads and writes our memory by itself, at bus addresses:
// the CPU's address with BUS added. The boot loader leaves the bridge letting
// it reach 8 MiB only, so the bridge's window is made all of RAM first. What
// we write for the controller is cleaned out of the cache before it is told,
// and what it has written is dropped from the cache before it is read.
//
// Facts: the xHCI specification's registers and structures as Linux's and
// U-Boot's headers have them, the bridge's registers from Linux's
// pcie-brcmstb.c, the bulk-only transport's two blocks from Linux's
// storage.h, and what the board's registers read after a boot from the card
// (docs/RPI5.md); all read as references. Written fresh.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "board.inc"

        .equ    BUS, 0x1000000000               // one bit: RAM is below it
        .equ    B_BAR2, 0x34                    // the bridge, from 0x4000: the window's bus address
        .equ    B_REMAP2, 0xb4                  // and size, and the CPU address it lands on
        .equ    MAXB, 2048                      // blocks a read: 1 MiB, 17 TRBs at most

        .equ    O_CMD, 0x00                     // operational registers: bit 0 run, 1 reset
        .equ    O_STS, 0x04                     // bit 0 halted, 11 not ready
        .equ    O_CRCR, 0x18
        .equ    O_DCBAAP, 0x30
        .equ    O_CONFIG, 0x38
        .equ    O_PORT, 0x400                   // 16 bytes a port: bit 0 connected, 1 enabled, 4 reset,
                                                // 8:5 the link, 9 power, 13:10 speed, 23:17 changes
        .equ    I_ERSTSZ, 0x28                  // runtime registers, the first interrupter
        .equ    I_ERSTBA, 0x30
        .equ    I_ERDP, 0x38

        .equ    T_NORMAL, 1 << 10               // TRB types, in place; bit 4 chains to the next,
        .equ    T_SETUP, 2 << 10                // bit 5 asks for an event
        .equ    T_DATA, 3 << 10
        .equ    T_STATUS, 4 << 10
        .equ    T_LINK, 6 << 10
        .equ    T_ENABLE, 9 << 10
        .equ    T_ADDRESS, 11 << 10
        .equ    T_CONFIGURE, 12 << 10
        .equ    RING, 32                        // TRBs in a ring of ours, the link the last
        .equ    EVENTS, 256                     // in the event ring: one page

// g_usb, a page at a time. The first three pages are what the controller
// reads from us; a line of them is written by one side only.
        .equ    U_DCBAA, 0x000                  // device contexts by slot; entry 0 the scratchpad's list
        .equ    U_PADS, 0x040                   // that list
        .equ    U_ERST, 0x080                   // the event ring's one segment
        .equ    U_EVQ, 0x090                    // where the next event will be, and its cycle bit
        .equ    U_EVC, 0x098
        .equ    U_STATE, 0x0a0                  // the four rings' next TRB and cycle bit, 8 bytes each:
                                                // commands, endpoint 0, bulk in, bulk out
        .equ    U_FAIL, 0x0c0
        .equ    U_SLOT, 0x0c8
        .equ    U_IN, 0x0d0                     // the bulk endpoints: a byte of index (DCI), a byte of
        .equ    U_OUT, 0x0d8                    // burst, 16 bits of packet size
        .equ    U_EV, 0x0e0                     // the last event, 16 bytes
        .equ    U_LAST, 0x0f0                   // the last TRB handed over, as the controller names it
        .equ    U_XHCI, 0x100                   // x20 to x23, for disk_read
        .equ    U_RINGS, 0x200                  // the four rings
        .equ    U_CBW, 0xa00                    // a command's block, ours
        .equ    U_CSW, 0xa40                    // its status block, the drive's
        .equ    U_DATA, 0xb00                   // 256 bytes for descriptors and small answers
        .equ    U_DEVICE, 0x1000                // the device's context, the controller's
        .equ    U_INPUT, 0x2000                 // what we ask a context to be
        .equ    U_OURS, 0x3000                  // to here is cleaned before the controller is told
        .equ    U_EVENTS, 0x3000
        .equ    U_PAGES, 0x4000                 // the controller's scratchpad
        .equ    PADS, 8                         // at most (this board asks for 2)
        .equ    U_SIZE, U_PAGES + PADS * 4096

        .text

// x19 g_usb, x20 the controller, x21 its operational registers, x22 runtime,
// x23 doorbells. In disk_init: w24 the port, w25 its speed, w26 the slot,
// x27 the input context, w28 the configuration.
fn disk_init
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        adrl    x19, g_usb
        mov     x9, x19
        mov     x10, #U_SIZE
1:      stp     xzr, xzr, [x9], #16
        subs    x10, x10, #16
        b.ne    1b

        ldr     x9, k_bridge                    // the window: bus BUS, 64 GiB, to CPU 0
        mov     w10, #0x15
        str     w10, [x9, #B_BAR2]
        mov     w10, #BUS >> 32
        str     w10, [x9, #B_BAR2 + 4]
        mov     w10, #1
        str     w10, [x9, #B_REMAP2]
        str     wzr, [x9, #B_REMAP2 + 4]

        bl      pick                            // x20
        ldrb    w9, [x20]
        add     x21, x20, x9
        ldr     w9, [x20, #0x18]
        and     w9, w9, #~0x1f
        add     x22, x20, x9
        ldr     w9, [x20, #0x14]
        and     w9, w9, #~3
        add     x23, x20, x9
        stp     x20, x21, [x19, #U_XHCI]
        stp     x22, x23, [x19, #U_XHCI + 16]

        ldr     w9, [x21, #O_CMD]               // stop, start again from nothing
        and     w9, w9, #~1
        str     w9, [x21, #O_CMD]
        add     x9, x21, #O_STS
        mov     w10, #1
        mov     w11, #1
        bl      await
        mov     w9, #2
        str     w9, [x21, #O_CMD]
        add     x9, x21, #O_CMD
        mov     w10, #2
        mov     w11, #0
        bl      await
        add     x9, x21, #O_STS
        mov     w10, #1 << 11
        bl      await

        mov     w9, #1                          // one slot
        str     w9, [x21, #O_CONFIG]
        ldr     w9, [x20, #0x08]                // the scratchpad: as many pages as it asks for
        lsr     w10, w9, #27
        ubfx    w11, w9, #21, #5
        orr     w10, w10, w11, lsl #5
        cmp     w10, #PADS
        b.ls    2f
        bl      fail
2:      add     x11, x19, #U_PAGES
        orr     x11, x11, #BUS
        add     x12, x19, #U_PADS
3:      cbz     w10, 4f
        str     x11, [x12], #8
        add     x11, x11, #4096
        sub     w10, w10, #1
        b       3b
4:      add     x10, x19, #U_PADS
        orr     x10, x10, #BUS
        str     x10, [x19, #U_DCBAA]
        orr     x10, x19, #BUS
        add     x9, x21, #O_DCBAAP
        bl      put64

        add     x9, x19, #U_RINGS               // the rings, each one's last TRB a link to its first
        add     x10, x19, #U_STATE
        mov     w11, #4
5:      orr     x12, x9, #BUS
        str     x12, [x9, #(RING - 1) * 16]
        mov     w12, #1
        str     w12, [x10, #4]
        add     x9, x9, #RING * 16
        add     x10, x10, #8
        subs    w11, w11, #1
        b.ne    5b
        add     x10, x19, #U_RINGS
        orr     x10, x10, #BUS
        orr     x10, x10, #1
        add     x9, x21, #O_CRCR
        bl      put64

        add     x9, x19, #U_EVENTS              // the event ring
        str     x9, [x19, #U_EVQ]
        mov     w11, #1
        str     w11, [x19, #U_EVC]
        orr     x24, x9, #BUS
        str     x24, [x19, #U_ERST]
        mov     w11, #EVENTS
        str     w11, [x19, #U_ERST + 8]
        mov     w11, #1
        str     w11, [x22, #I_ERSTSZ]
        mov     x10, x24
        add     x9, x22, #I_ERDP
        bl      put64
        add     x10, x19, #U_ERST
        orr     x10, x10, #BUS
        lsr     x11, x10, #32                   // the high half first: the low one sets it going
        str     w11, [x22, #I_ERSTBA + 4]
        str     w10, [x22, #I_ERSTBA]

        add     x14, x19, #U_SIZE
        bl      clean_to
        mov     w9, #1                          // run
        str     w9, [x21, #O_CMD]
        add     x9, x21, #O_STS
        mov     w10, #1
        mov     w11, #0
        bl      await

        bl      port                            // w24, w25
        mov     w0, #T_ENABLE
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
        str     w9, [x27, #0x40]
        lsl     w9, w24, #16
        str     w9, [x27, #0x44]
        mov     w10, #512                       // endpoint 0's packet: SuperSpeed, or high speed
        cmp     w25, #4
        b.hs    6f
        mov     w10, #64
6:      mov     w9, #(3 << 1) | (4 << 3)        // three tries, a control endpoint
        orr     w10, w9, w10, lsl #16
        str     w10, [x27, #0x84]
        add     x9, x19, #U_RINGS + RING * 16
        orr     x9, x9, #BUS
        orr     x9, x9, #1
        str     x9, [x27, #0x88]
        mov     w9, #8
        str     w9, [x27, #0x90]
        orr     x1, x27, #BUS
        mov     w0, #T_ADDRESS
        orr     w0, w0, w26, lsl #24
        bl      command
        mov     x0, #10
        bl      pause

        ldr     x1, k_device                    // its descriptor, as every host asks; not read
        mov     x2, #18
        bl      control
        ldr     x1, k_config                    // the configuration: which it is, and the two
        mov     x2, #255                        // bulk endpoints of the bulk-only interface
        bl      control
        add     x9, x19, #U_DATA
        ldrb    w28, [x9, #5]
        ldrh    w10, [x9, #2]
        cmp     w10, #255
        mov     w11, #255
        csel    w10, w10, w11, lo
        add     x10, x9, x10
        mov     w11, #0                         // not in that interface yet
        add     x2, x19, #U_DATA
7:      ldrb    w12, [x9]                       // a descriptor: its length and kind
        ldrb    w13, [x9, #1]
        cbnz    w12, 8f
        bl      fail
8:      cmp     w13, #4                         // an interface: mass storage, SCSI, bulk-only?
        b.ne    9f
        ldr     w11, [x9, #5]
        and     w11, w11, #0xffffff
        mov     w14, #0x0608
        movk    w14, #0x50, lsl #16
        cmp     w11, w14
        cset    w11, eq
        b       12f
9:      cbz     w11, 12f
        cmp     w13, #5                         // an endpoint: a bulk one?
        b.ne    11f
        ldrb    w14, [x9, #3]
        and     w14, w14, #3
        cmp     w14, #2
        b.ne    12f
        ldrb    w14, [x9, #2]                   // its number, bit 7 for in
        and     w15, w14, #15
        lsl     w15, w15, #1
        add     w15, w15, w14, lsr #7
        ldrh    w0, [x9, #4]
        add     x2, x19, #U_OUT
        tbz     w14, #7, 10f
        add     x2, x19, #U_IN
10:     strb    w15, [x2]
        strh    w0, [x2, #2]
        b       12f
11:     cmp     w13, #0x30                      // SuperSpeed's addition to the endpoint before
        b.ne    12f
        ldrb    w14, [x9, #2]
        strb    w14, [x2, #1]
12:     add     x9, x9, x12
        cmp     x9, x10
        b.lo    7b
        ldrb    w9, [x19, #U_IN]
        ldrb    w10, [x19, #U_OUT]
        cmp     w9, #0
        ccmp    w10, #0, #4, ne
        b.ne    13f
        bl      fail

13:     mov     w11, #1                         // the slot again, and the two endpoints
        lsl     w12, w11, w9
        lsl     w13, w11, w10
        orr     w12, w12, w13
        orr     w12, w12, #1
        str     w12, [x27, #4]
        cmp     w9, w10
        csel    w11, w9, w10, hi
        lsl     w12, w25, #20
        orr     w12, w12, w11, lsl #27
        str     w12, [x27, #0x40]
        add     x1, x19, #U_IN
        mov     w2, #6 << 3
        add     x3, x19, #U_RINGS + 2 * RING * 16
        bl      endpoint
        add     x1, x19, #U_OUT
        mov     w2, #2 << 3
        add     x3, x19, #U_RINGS + 3 * RING * 16
        bl      endpoint
        orr     x1, x27, #BUS
        mov     w0, #T_CONFIGURE
        orr     w0, w0, w26, lsl #24
        bl      command
        mov     w1, #0x0900                     // SET_CONFIGURATION
        orr     w1, w1, w28, lsl #16
        mov     x2, #0
        bl      control

        bl      cdb                             // INQUIRY, 36 bytes
        mov     w10, #0x12
        strb    w10, [x9, #15]
        mov     w10, #36
        strb    w10, [x9, #19]
        mov     w4, #6
        add     x1, x19, #U_DATA
        mov     x2, #36
        bl      bot
        mov     w27, #100                       // TEST UNIT READY, ten seconds of tries, the
14:     bl      cdb                             // drive asked what was wrong after each
        mov     w4, #6
        mov     x2, #0
        bl      bot
        cbz     w0, 15f
        bl      cdb                             // REQUEST SENSE, 18 bytes
        mov     w10, #3
        strb    w10, [x9, #15]
        mov     w10, #18
        strb    w10, [x9, #19]
        mov     w4, #6
        add     x1, x19, #U_DATA
        mov     x2, #18
        bl      bot
        mov     x0, #100
        bl      pause
        subs    w27, w27, #1
        b.ne    14b
        bl      fail
15:     bl      cdb                             // READ CAPACITY: blocks of 512 bytes, or not ours
        mov     w10, #0x25
        strb    w10, [x9, #15]
        mov     w4, #10
        add     x1, x19, #U_DATA
        mov     x2, #8
        bl      bot
        add     x9, x19, #U_DATA
        dc      ivac, x9
        ldr     w10, [x9, #4]
        rev     w10, w10
        cmp     w10, #512
        ccmp    w0, #0, #0, eq
        b.eq    16f
        bl      fail
16:     mov     x0, #0
out:    ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// x24 the block, x25 to, x26 blocks left, x27 blocks this time.
fn disk_read
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        adrl    x19, g_usb
        ldp     x20, x21, [x19, #U_XHCI]
        ldp     x22, x23, [x19, #U_XHCI + 16]
        mov     x24, x0
        mov     x25, x1
        mov     x26, x2
1:      cbz     x26, 4f
        mov     x27, #MAXB
        cmp     x26, x27
        csel    x27, x26, x27, lo
        add     x10, x25, x27, lsl #9
        sub     x9, x10, #1
        dc      cvac, x25                       // the two lines it may share with what is not
        dc      cvac, x9                        // the drive's are written out; then nothing of
        mov     x9, x25                         // that memory is left in the cache to be written
        bl      drop                            // over what the drive sends
        bl      cdb                             // READ(10): the block and the count, high byte first
        mov     w10, #0x28
        strb    w10, [x9, #15]
        rev     w10, w24
        str     w10, [x9, #17]
        rev16   w10, w27
        strh    w10, [x9, #22]
        mov     w4, #10
        mov     x1, x25
        lsl     x2, x27, #9
        bl      bot
        cbz     w0, 2f
        bl      fail
2:      mov     x9, x25                         // nor anything the cache took of it meanwhile
        add     x25, x25, x27, lsl #9
        mov     x10, x25
        bl      drop
        add     x24, x24, x27
        sub     x26, x26, x27
        b       1b
4:      mov     x0, #0
        b       out

// void disk_stop(void)
// The model is in RAM and the drive is not read again: both controllers are
// halted, so they send nothing and touch none of our memory, and a drive
// with nothing sent to it goes to sleep. Both, since a boot loader that
// started the board from a drive leaves the other one running too, with
// rings of its own somewhere in RAM (docs/RPI5.md, 14 Dec 2026). Uses x9-x12.
        .pushsection .last, "ax"                // link.ld
fn disk_stop
        ldr     x9, k_xhci
        mov     w11, #2
1:      ldrb    w10, [x9]
        add     x10, x9, x10
        ldr     w12, [x10, #O_CMD]
        and     w12, w12, #~1
        str     w12, [x10, #O_CMD]
        add     x9, x9, #0x100000
        subs    w11, w11, #1
        b.ne    1b
        ret
        .popsection

// fail: give up, from any depth (nothing below the two above keeps a frame).
fail:   adrl    x19, g_usb
        str     x30, [x19, #U_FAIL]
        mov     x0, x30
        b       out

// pick: x20 = the controller with something in a socket; ten seconds for it
// to show. Uses x9-x14.
pick:   mrs     x12, cntfrq_el0
        mov     x13, #10
        mul     x12, x12, x13
        mrs     x13, cntpct_el0
        add     x12, x12, x13
1:      ldr     x20, k_xhci
        mov     w10, #2
2:      ldrb    w9, [x20]
        add     x9, x20, x9
        ldr     w11, [x9, #O_PORT]
        ldr     w14, [x9, #O_PORT + 16]
        orr     w11, w11, w14
        ldr     w14, [x9, #O_PORT + 32]
        orr     w11, w11, w14
        tbnz    w11, #0, 3f
        add     x20, x20, #0x100000
        subs    w10, w10, #1
        b.ne    2b
        mrs     x13, cntpct_el0
        cmp     x13, x12
        b.lo    1b
        b       fail
3:      ret

// port: w24 = the port the drive is on, w25 = its speed (3 high, 4 Super).
// Port 3 when its link is up; port 1 or 2, which have to be reset, only once
// SuperSpeed has had a second. Ten seconds at most. Uses x0, x9-x17.
port:   mov     x16, x30
        mrs     x17, cntfrq_el0
        mrs     x13, cntpct_el0
        add     x17, x17, x13                   // a second from now
        mrs     x15, cntfrq_el0
        mov     x9, #10
        madd    x15, x15, x9, x13               // ten
1:      ldr     w9, [x21, #O_PORT + 32]
        mov     w10, #0x1e3
        and     w10, w9, w10
        mov     w24, #3
        cmp     w10, #3                         // connected, enabled, the link in U0
        b.eq    4f
        mrs     x13, cntpct_el0
        cmp     x13, x17
        b.lo    3f
        mov     w24, #1
2:      add     x11, x21, #O_PORT - 16
        add     x11, x11, x24, lsl #4
        ldr     w9, [x11]
        tbz     w9, #0, 22f
        mov     w10, #0x210                     // powered, and reset
        str     w10, [x11]
        mov     x9, x11
        mov     w10, #1 << 21
        mov     w11, w10
        bl      await
        b       4f
22:     add     w24, w24, #1
        cmp     w24, #3
        b.lo    2b
3:      mrs     x13, cntpct_el0
        cmp     x13, x15
        b.lo    1b
        b       fail
4:      mov     x0, #20
        bl      pause
        add     x11, x21, #O_PORT - 16
        add     x11, x11, x24, lsl #4
        ldr     w9, [x11]
        ubfx    w25, w9, #10, #4
        mov     w10, #0xfe0000                  // the changes seen; the power kept
        orr     w10, w10, #0x200
        str     w10, [x11]
        ret     x16

// endpoint: the context in the input context for the bulk endpoint whose
// record is at x1, of type w2 (in its place), its ring x3. Uses x9-x12.
endpoint:
        ldrb    w9, [x1]
        add     x10, x27, x9, lsl #6
        ldrb    w11, [x1, #1]
        ldrh    w12, [x1, #2]
        orr     w2, w2, #3 << 1
        orr     w2, w2, w11, lsl #8
        orr     w2, w2, w12, lsl #16
        str     w2, [x10, #0x44]
        orr     x3, x3, #BUS
        orr     x3, x3, #1
        str     x3, [x10, #0x48]
        str     w12, [x10, #0x50]
        ret

// enq: a TRB on the ring x5, whose state is at x4: x1, w2, and w3 with the
// ring's cycle bit. At the ring's end the link is handed over too, chained
// if this TRB is, and the cycle bit turns over. Its answer is the one `event`
// waits for. Uses x9-x12.
enq:    ldp     w9, w10, [x4]
        add     x11, x5, x9, lsl #4
        str     x1, [x11]
        orr     w12, w3, w10
        stp     w2, w12, [x11, #8]
        orr     x11, x11, #BUS
        str     x11, [x19, #U_LAST]
        add     w9, w9, #1
        cmp     w9, #RING - 1
        b.lo    1f
        and     w12, w3, #0x10
        orr     w12, w12, w10
        mov     w11, #T_LINK | 2
        orr     w12, w12, w11
        str     w12, [x5, #(RING - 1) * 16 + 12]
        eor     w10, w10, #1
        mov     w9, #0
1:      stp     w9, w10, [x4]
        ret

// command: the TRB with x1 in its first half and w0 in its last word, on the
// command ring; wait for its answer. w0 = the answer's last word (the slot in
// bits 31:24). Uses x0-x5, x9-x16.
command:
        mov     x16, x30
        add     x4, x19, #U_STATE
        add     x5, x19, #U_RINGS
        mov     w2, #0
        mov     w3, w0
        bl      enq
        add     x14, x19, #U_OURS
        bl      clean_to
        str     wzr, [x23]
        bl      event
        mov     w0, w1
        ret     x16

// control: the request x1 (its eight bytes) on endpoint 0; x2 bytes come back
// to U_DATA (0: none). Uses x0-x6, x9-x16.
control:
        mov     x16, x30
        add     x4, x19, #U_STATE + 8
        add     x5, x19, #U_RINGS + RING * 16
        mov     x6, x2
        mov     w2, #8
        mov     w3, #T_SETUP | 0x40             // the eight bytes are in the TRB
        cbz     x6, 1f
        orr     w3, w3, #3 << 16                // data follows, inward
1:      bl      enq
        cbz     x6, 2f
        add     x1, x19, #U_DATA
        orr     x1, x1, #BUS
        mov     w2, w6
        mov     w3, #T_DATA
        orr     w3, w3, #1 << 16
        bl      enq
2:      mov     x1, #0
        mov     w2, #0
        mov     w3, #T_STATUS | 0x20
        cbnz    x6, 3f
        orr     w3, w3, #1 << 16                // the status comes inward when no data did
3:      bl      enq
        mov     w0, #1
        mov     w1, #0
        bl      go
        add     x9, x19, #U_DATA                // what the cache has of the answer is old
        add     x10, x9, #256
        bl      drop
        ret     x16

// cdb: an empty command block; x9 = it. The SCSI command goes at x9 + 15.
cdb:    add     x9, x19, #U_CBW
        stp     xzr, xzr, [x9]
        stp     xzr, xzr, [x9, #16]
        ret

// bot: the SCSI command in the block, w4 bytes of it, with x2 bytes to come
// back to x1 (0: none). w0 = 0 if the drive says it went well and sent all of
// it. Uses x0-x15, x17.
bot:    mov     x17, x30
        mov     x7, x1
        mov     x8, x2
        add     x9, x19, #U_CBW
        ldr     w10, k_usbc
        stp     w10, w10, [x9]                  // the signature, and a tag
        str     w8, [x9, #8]
        mov     w10, #0x80                      // data comes inward
        strb    w10, [x9, #12]
        strb    w4, [x9, #14]
        add     x4, x19, #U_STATE + 24          // the block, outward
        add     x5, x19, #U_RINGS + 3 * RING * 16
        orr     x1, x9, #BUS
        mov     w2, #31
        mov     w3, #T_NORMAL
        bl      enq
        add     x4, x19, #U_STATE + 16          // the data and the status, inward: the data a
        add     x5, x19, #U_RINGS + 2 * RING * 16 // TRB for each 64 KiB of bus addresses it lies in
        cbz     x8, 3f
        ldrh    w6, [x19, #U_IN + 2]
        mov     x0, x8
1:      orr     x1, x7, #BUS
        and     x9, x7, #0xffff
        mov     x2, #0x10000
        sub     x2, x2, x9
        cmp     x2, x0
        csel    x2, x2, x0, lo
        sub     x0, x0, x2
        add     x7, x7, x2
        mov     w3, #T_NORMAL
        cbz     x0, 2f
        add     x9, x8, x6                      // not the last: chained, and told how many of the
        sub     x9, x9, #1                      // packets are still to come after it, 31 at most
        udiv    x9, x9, x6
        sub     x10, x8, x0
        udiv    x10, x10, x6
        sub     x9, x9, x10
        mov     x10, #31
        cmp     x9, x10
        csel    x9, x9, x10, lo
        orr     w2, w2, w9, lsl #17
        mov     w3, #T_NORMAL | 0x10
2:      bl      enq
        cbnz    x0, 1b
3:      add     x1, x19, #U_CSW
        orr     x1, x1, #BUS
        mov     w2, #13
        mov     w3, #T_NORMAL | 0x20            // the one event asked for: the status is in
        bl      enq
        ldrb    w0, [x19, #U_IN]
        ldrb    w1, [x19, #U_OUT]
        bl      go
        add     x9, x19, #U_CSW
        dc      ivac, x9
        ldr     w10, [x9]
        ldr     w11, k_usbs
        cmp     w10, w11
        b.eq    5f
        bl      fail
5:      ldr     w10, [x9, #8]                   // bytes it did not send
        ldrb    w0, [x9, #12]
        orr     w0, w0, w10
        ret     x17

// go: tell the controller of the slot's endpoint w1 (0: none), then w0, and
// wait for the last TRB's event. Uses event's, and x15.
go:     mov     x15, x30
        add     x14, x19, #U_CSW
        bl      clean_to
        ldr     w9, [x19, #U_SLOT]
        add     x9, x23, x9, lsl #2
        cbz     w1, 1f
        str     w1, [x9]
1:      str     w0, [x9]
        bl      event
        ret     x15

// event: the event for the last TRB handed over. Every event before it has
// to say 1 (done) or 13 (done, with less than asked), as it has to itself;
// they are passed over. w0 = which of the two, w1 = the event's last word.
// Five seconds at most. Uses x0-x3, x9-x14.
event:  mrs     x12, cntfrq_el0
        add     x12, x12, x12, lsl #2
        mrs     x13, cntpct_el0
        add     x12, x12, x13
1:      ldr     x9, [x19, #U_EVQ]
        ldr     w10, [x19, #U_EVC]
2:      dc      ivac, x9
        ldr     w11, [x9, #12]
        and     w14, w11, #1
        cmp     w14, w10
        b.eq    3f
        mrs     x13, cntpct_el0
        cmp     x13, x12
        b.lo    2b
        b       fail
3:      ldp     x2, x3, [x9]
        stp     x2, x3, [x19, #U_EV]
        add     x9, x9, #16
        add     x14, x19, #U_EVENTS + EVENTS * 16
        cmp     x9, x14
        b.lo    4f
        sub     x9, x9, #EVENTS * 16
        eor     w10, w10, #1
        str     w10, [x19, #U_EVC]
4:      str     x9, [x19, #U_EVQ]
        orr     x14, x9, #BUS                   // tell it how far we have read, and clear
        orr     x14, x14, #8                    // its "busy"
        str     w14, [x22, #I_ERDP]
        lsr     x14, x14, #32
        str     w14, [x22, #I_ERDP + 4]
        ubfx    x0, x3, #24, #8
        cmp     w0, #1
        b.eq    5f
        cmp     w0, #13
        b.ne    fail
5:      ldr     x14, [x19, #U_LAST]
        cmp     x2, x14
        b.ne    1b
        lsr     x1, x3, #32
        ret

// await: until [x9] & w10 is w11, a second at most. Uses x12-x14.
await:  mrs     x12, cntfrq_el0
        mrs     x13, cntpct_el0
        add     x12, x12, x13
1:      ldr     w14, [x9]
        and     w14, w14, w10
        cmp     w14, w11
        b.eq    2f
        mrs     x13, cntpct_el0
        cmp     x13, x12
        b.lo    1b
        b       fail
2:      ret

// put64: x10 to the register pair at x9, the low half first.
put64:  str     w10, [x9]
        lsr     x10, x10, #32
        str     w10, [x9, #4]
        ret

// drop: from x9 up to x10, whatever the cache holds. Uses x9.
drop:   and     x9, x9, #~63
1:      dc      ivac, x9
        add     x9, x9, #64
        cmp     x9, x10
        b.lo    1b
        ret

// clean_to: g_usb up to x14 out of the cache, for the controller to read.
// Uses x13.
clean_to:
        mov     x13, x19
1:      dc      cvac, x13
        add     x13, x13, #64
        cmp     x13, x14
        b.lo    1b
        dsb     sy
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

        .balign 8
k_bridge:       .quad   0x1000124000            // pcie@1000120000, the bridge to RP1: its registers from 0x4000
k_xhci:         .quad   RP1 + 0x200000          // usb@200000; usb@300000 is 1 MiB on
k_device:       .quad   0x0012000001000680      // GET_DESCRIPTOR: the device's, 18 bytes
k_config:       .quad   0x00ff000002000680      // the first configuration's, 255 at most
k_usbc:         .long   0x43425355              // "USBC", a command block's first word
k_usbs:         .long   0x53425355              // "USBS", a status block's

        .bss
        .balign 4096
g_usb:  .space  U_SIZE
