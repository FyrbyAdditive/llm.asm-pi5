// ============================================================================
// usb.s -- a USB drive on the Pi 5: one of RP1's two xHCI controllers, polled,
// reading only. Linked in place of sd.s by `make DISK=usb`.
//
//   u64 disk_init(void)                        the controller started, the drive found
//   u64 disk_read(u64 block, void *to, u64 n)  n blocks of 512 bytes
//
// Both return 0, or where they gave up (an address in this file, for the
// bench; it is kept at g_usb + U_FAIL too).
//
// NOT FINISHED: disk_init starts the controller, proves its rings with a
// command that does nothing, and notes what the three ports say. disk_read
// fails. (docs/RPI5.md, the storage branch's entries.)
//
// The controller reads and writes our memory by itself, at bus addresses:
// the CPU's address with BUS added. The boot loader leaves the bridge letting
// it reach 8 MiB only, so the bridge's window is made all of RAM first. What
// we write for the controller is cleaned out of the cache before it is told,
// and what it writes for us is dropped from the cache before it is read.
//
// Facts: the xHCI specification's register and structure layouts as Linux's
// and U-Boot's headers have them, the bridge's registers from Linux's
// pcie-brcmstb.c, and what the board's registers read after a boot from the
// card (docs/RPI5.md); all read as references. Written fresh.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "board.inc"

        .equ    BUS, 0x1000000000               // one bit: RAM is below it
        .equ    B_BAR2, 0x34                    // the bridge, from 0x4000: the window's bus address
        .equ    B_REMAP2, 0xb4                  // and size, and the CPU address it lands on

        .equ    O_CMD, 0x00                     // operational registers: bit 0 run, 1 reset
        .equ    O_STS, 0x04                     // bit 0 halted, 11 not ready
        .equ    O_CRCR, 0x18
        .equ    O_DCBAAP, 0x30
        .equ    O_CONFIG, 0x38
        .equ    O_PORT, 0x400                   // 16 bytes a port
        .equ    I_ERSTSZ, 0x28                  // runtime registers, the first interrupter
        .equ    I_ERSTBA, 0x30
        .equ    I_ERDP, 0x38

        .equ    T_LINK, 6 << 10                 // TRB types, in place
        .equ    T_NOOP, 23 << 10
        .equ    E_COMMAND, 33                   // event types
        .equ    RING, 16                        // TRBs in a ring of ours, the link the last
        .equ    EVENTS, 256                     // in the event ring: one page

// g_usb, a page at a time. The first three pages are what the controller
// reads from us.
        .equ    U_DCBAA, 0x000                  // device contexts by slot; entry 0 the scratchpad's list
        .equ    U_PADS, 0x040                   // that list
        .equ    U_ERST, 0x080                   // the event ring's one segment
        .equ    U_EVQ, 0x090                    // where the next event will be, and its cycle bit
        .equ    U_EVC, 0x098
        .equ    U_CMQ, 0x0a0                    // the command ring's next TRB, and its cycle bit
        .equ    U_CMC, 0x0a4
        .equ    U_FAIL, 0x0a8
        .equ    U_EV, 0x0b0                     // the last event, 16 bytes
        .equ    U_PORTS, 0x0c0                  // the three ports' status
        .equ    U_COMMANDS, 0x100
        .equ    U_OURS, 0x3000                  // to here is cleaned before the controller is told
        .equ    U_EVENTS, 0x3000
        .equ    U_PAGES, 0x4000                 // the controller's scratchpad
        .equ    PADS, 8                         // at most (this board asks for 2)
        .equ    U_SIZE, U_PAGES + PADS * 4096

        .text

// x19 g_usb, x20 the controller, x21 its operational registers, x22 runtime,
// x23 doorbells.
fn disk_init
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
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

        ldr     x20, k_xhci
        ldrb    w9, [x20]
        add     x21, x20, x9
        ldr     w9, [x20, #0x18]
        and     w9, w9, #~0x1f
        add     x22, x20, x9
        ldr     w9, [x20, #0x14]
        and     w9, w9, #~3
        add     x23, x20, x9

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

        add     x9, x19, #U_COMMANDS            // the command ring, its last TRB a link to its first
        orr     x10, x9, #BUS
        str     x10, [x9, #(RING - 1) * 16]
        mov     w11, #1
        str     w11, [x19, #U_CMC]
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

        mov     w0, #T_NOOP                     // the rings work if this comes back
        mov     x1, #0
        bl      command

        mov     x0, #500                        // what the ports say, once a drive has had time
        bl      pause
        ldr     w9, [x21, #O_PORT]
        ldr     w10, [x21, #O_PORT + 16]
        ldr     w11, [x21, #O_PORT + 32]
        stp     w9, w10, [x19, #U_PORTS]
        str     w11, [x19, #U_PORTS + 8]
        mov     x0, #0
out:    ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

fn disk_read
        adr     x0, disk_read
        ret

// fail: give up, from any depth (nothing below disk_init keeps a frame).
fail:   adrl    x19, g_usb
        str     x30, [x19, #U_FAIL]
        mov     x0, x30
        b       out

// command: the TRB with x1 in its first half and w0 in its last word, on the
// command ring; wait for its answer. w0 = the answer's last word (the slot in
// bits 31:24). Uses x0-x3, x9-x16.
command:
        mov     x16, x30
        ldp     w9, w10, [x19, #U_CMQ]
        add     x11, x19, #U_COMMANDS
        add     x12, x11, x9, lsl #4
        stp     x1, xzr, [x12]
        orr     w0, w0, w10
        str     w0, [x12, #12]
        add     w9, w9, #1
        cmp     w9, #RING - 1
        b.lo    1f
        mov     w13, #T_LINK | 2                // the link, given to the controller with
        orr     w13, w13, w10                   // this cycle bit, turns the bit over
        str     w13, [x11, #(RING - 1) * 16 + 12]
        eor     w10, w10, #1
        mov     w9, #0
1:      stp     w9, w10, [x19, #U_CMQ]
        add     x14, x19, #U_OURS
        bl      clean_to
        str     wzr, [x23]
        mov     w0, #E_COMMAND
        bl      event
        mov     w0, w1
        ret     x16

// event: the next event of type w0; others are passed over. w0 = how it
// ended, which has to be 1 (done) or 13 (done, with less than asked);
// w1 = the event's last word, x2 = its first half. Five seconds at most.
// Uses x9-x14.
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
        ubfx    w14, w11, #10, #6
        cmp     w14, w0
        b.ne    1b
        ubfx    x0, x3, #24, #8
        lsr     x1, x3, #32
        cmp     w0, #1
        b.eq    5f
        cmp     w0, #13
        b.ne    fail
5:      ret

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
k_xhci:         .quad   RP1 + 0x200000          // usb@200000

        .bss
        .balign 4096
g_usb:  .space  U_SIZE
