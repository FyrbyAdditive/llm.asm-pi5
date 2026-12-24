// ============================================================================
// xhci.inc -- one of RP1's two xHCI controllers, polled: what usb.s (a drive)
// and kbd.s (a keyboard) both need of it. Not a file of its own in the image:
// each of the two has it in its own text, in four parts, each where that file
// sets XHCI to the part's number and includes this. An image has one of the
// two files (kbd.s only with `make KBD=`), so it has this once.
//
//   0  the registers' and structures' names, and the state's layout
//   1  a controller started from nothing. Not a routine: it is entered at
//      its first line and left at its last. x19 = the state, all of it 0.
//      Calls the including file's `pick` for x20, the controller; leaves x21
//      its operational registers, x22 runtime, x23 doorbells, and the four
//      of them at U_XHCI. Uses x9-x14, x24
//   2  endpoint, enq, command, control
//   3  go, event, await, put64, drop, clean_to, pause
//
// The routines keep no frame and are the including file's own, each with
// its contract in its comment; x19 to x23 are as part 1 leaves them. One that
// gives up goes to the including file's `fail`, with where in x30. The
// including file has the two addresses as well, where a literal load
// reaches them: k_bridge, BRIDGE, and k_xhci, XHCI_0.
//
// The controller reads and writes our memory by itself, at bus addresses:
// the CPU's address with BUS added. The boot loader leaves the bridge letting
// it reach 8 MiB only, so the bridge's window is made all of RAM first. What
// we write for the controller is cleaned out of the cache before it is told,
// and what it has written is dropped from the cache before it is read.
//
// Facts: the xHCI specification's registers and structures as Linux's and
// U-Boot's headers have them, the bridge's registers from Linux's
// pcie-brcmstb.c, and what the board's registers read after a boot from the
// card (docs/RPI5.md); all read as references. Written fresh, in usb.s, and
// moved here as it was on 24 Dec 2026 (docs/DESIGN.md, D35): every image
// with usb.s in it is the bytes it was.
//
// Assembled without BOARD_RPI5 it is for QEMU's controller, which kbd.s is
// tried on (tests/kbd_qemu.py): contexts of 32 bytes, and the event ring's
// address taken at its high half. RP1 is then the test's to give. No image
// is assembled so.
// ============================================================================

        .if     XHCI == 0
        .equ    BRIDGE, 0x1000124000            // pcie@1000120000, the bridge to RP1: its registers from 0x4000
        .equ    XHCI_0, RP1 + 0x200000          // usb@200000; usb@300000 is 1 MiB on
        .equ    BUS, 0x1000000000               // one bit: RAM is below it
        .ifdef  BOARD_RPI5
        .equ    CTX, 6                          // a context is 64 bytes: as a shift
        .else
        .equ    CTX, 5                          // (QEMU's controller, kbd.s's test double: 32)
        .endif
        .equ    C_SIZE, 1 << CTX                // in what we ask a context to be: where the slot's is,
                                                // and endpoint n's is n + 1 of them on
        .equ    B_BAR2, 0x34                    // the bridge, from 0x4000: the window's bus address
        .equ    B_REMAP2, 0xb4                  // and size, and the CPU address it lands on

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

// The state, a page at a time. The first three pages are what the controller
// reads from us; a line of them is written by one side only.
        .equ    U_DCBAA, 0x000                  // device contexts by slot; entry 0 the scratchpad's list
        .equ    U_PADS, 0x040                   // that list
        .equ    U_ERST, 0x080                   // the event ring's one segment
        .equ    U_EVQ, 0x090                    // where the next event will be, and its cycle bit
        .equ    U_EVC, 0x098
        .equ    U_STATE, 0x0a0                  // the four rings' next TRB and cycle bit, 8 bytes each:
                                                // commands, endpoint 0, and the device's two (a drive's
                                                // bulk in and bulk out; a keyboard has the first)
        .equ    U_FAIL, 0x0c0
        .equ    U_SLOT, 0x0c8
        .equ    U_EV, 0x0e0                     // the last event, 16 bytes
        .equ    U_LAST, 0x0f0                   // the last TRB handed over, as the controller names it
        .equ    U_XHCI, 0x100                   // x20 to x23
        .equ    U_RINGS, 0x200                  // the four rings
        .equ    U_CSW, 0xa40                    // what the device writes: a drive's status block, a
                                                // keyboard's report
        .equ    U_DATA, 0xb00                   // 256 bytes for descriptors and small answers
        .equ    U_DEVICE, 0x1000                // the device's context, the controller's
        .equ    U_INPUT, 0x2000                 // what we ask a context to be
        .equ    U_OURS, 0x3000                  // to here is cleaned before the controller is told
        .equ    U_EVENTS, 0x3000
        .equ    U_PAGES, 0x4000                 // the controller's scratchpad
        .equ    PADS, 8                         // at most (this board asks for 2)
        .equ    U_SIZE, U_PAGES + PADS * 4096
        .endif

        .if     XHCI == 1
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
        .ifdef  BOARD_RPI5
        str     w11, [x22, #I_ERSTBA + 4]
        str     w10, [x22, #I_ERSTBA]
        .else                                   // (QEMU's: the high one does)
        str     w10, [x22, #I_ERSTBA]
        str     w11, [x22, #I_ERSTBA + 4]
        .endif

        add     x14, x19, #U_SIZE
        bl      clean_to
        mov     w9, #1                          // run
        str     w9, [x21, #O_CMD]
        add     x9, x21, #O_STS
        mov     w10, #1
        mov     w11, #0
        bl      await
        .endif

        .if     XHCI == 2
// endpoint: the context in the input context, x27, for the endpoint whose
// record is at x1 (a byte of index, the DCI; a byte of burst; 16 bits of
// packet size), of type w2 (in its place), its ring x3. Uses x9-x12.
endpoint:
        ldrb    w9, [x1]
        add     x10, x27, x9, lsl #CTX
        ldrb    w11, [x1, #1]
        ldrh    w12, [x1, #2]
        orr     w2, w2, #3 << 1
        orr     w2, w2, w11, lsl #8
        orr     w2, w2, w12, lsl #16
        str     w2, [x10, #C_SIZE + 4]
        orr     x3, x3, #BUS
        orr     x3, x3, #1
        str     x3, [x10, #C_SIZE + 8]
        str     w12, [x10, #C_SIZE + 16]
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
        .endif

        .if     XHCI == 3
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
        .endif
