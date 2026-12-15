// ============================================================================
// nvme.s -- an NVMe drive on the Pi 5's PCIe connector, polled, reading only.
// Linked in place of sd.s by `make DISK=nvme`.
//
//   u64 disk_init(void)                        the link trained, the drive made ready
//   u64 disk_read(u64 block, void *to, u64 n)  n blocks of 512 bytes
//   void disk_stop(void)                       the drive told to shut down; x0 kept
//
// The first two return 0, or where they gave up (an address in this file,
// for the bench; it is kept at g_nvme + N_FAIL too). Nothing is recovered
// from: the caller starts again with disk_init, which resets the bridge and
// the drive.
//
// Run on the bench's board with one drive (15 Dec 2026): an NVMe 1.3 drive
// behind the switch of an adapter with two sockets. A drive with no switch
// before it has not been met.
//
// The boot loader resets this bridge before it starts us, so the link is
// brought up from nothing: the bridge out of reset, its PLL set for the
// board's 54 MHz, the two windows (ours onto the drive's registers, the
// drive's onto all of RAM), the drive's reset released, and the link waited
// for. The calibration the two bridges share is the boot loader's, left
// alone: the bridge to RP1 is working on it. The drive is the device behind
// the root port, or the first found behind a switch there (an adapter with
// two sockets); its registers go at bus address WINDOW. The slot's 3.3 V is
// the boot loader's to switch on (it does for a HAT+).
//
// The drive is given one queue pair beside the admin one. A read is up to
// 2 MiB a command, or the drive's own limit, DEPTH commands at once so that
// the link is never idle, the drive writing straight to where the caller
// wants the blocks. Its namespace 1 has to have blocks of 512 bytes.
//
// The drive reads and writes our memory by itself, at bus addresses: the
// CPU's address with BUS added. What we write for it is cleaned out of the
// cache before it is told, and what it has written is dropped from the cache
// before it is read.
//
// Facts: the bridge's registers and the order of bringing it up from Linux's
// pcie-brcmstb.c, the configuration registers from its pci_regs.h, the NVMe
// registers, commands and page lists from its nvme.h and nvme/host/pci.c,
// with U-Boot's and Circle's drivers for the same two beside them; all read
// as references. Written fresh.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "board.inc"

        .equ    BUS, 0x1000000000               // one bit: RAM is below it
        .equ    GEN, 2                          // the link's speed: what the board is certified for
        .equ    DEPTH, 4                        // read commands at once
        .equ    QN, 8                           // entries in a queue: more than DEPTH
        .equ    MAXB, 4096                      // blocks a command at most: 2 MiB, one page of a list

// The bridge, pcie@1000110000. x20 is its base (the root port's own
// configuration registers are there too), x21 that + 0x4000, x22 + 0x8000.
        .equ    P_COMMAND, 0x04                 // the root port: memory and bus master
        .equ    P_BUSES, 0x18
        .equ    P_MEMORY, 0x20                  // the window it passes on
        .equ    P_LINK2, 0xdc                   // link control 2: the speed aimed for
        .equ    P_ENDIAN, 0x188
        .equ    P_CLASS, 0x43c
        .equ    P_LINKCAP, 0x4dc
        .equ    P_MDIO, 0x1100                  // the address; + 4 the data to write
        .equ    P_PHY15, 0x184c
        .equ    M_CTRL, 0x08                    // from 0x4000
        .equ    M_OUT, 0x0c                     // the outward window's bus address
        .equ    M_BAR1, 0x2c
        .equ    M_BAR2, 0x34                    // the inward window's bus address and size
        .equ    M_BAR3, 0x3c
        .equ    M_RETRY, 0x5c
        .equ    M_PERST, 0x64                   // bit 2: the drive's reset released
        .equ    M_STATUS, 0x68                  // bits 4 and 5: the link is up
        .equ    M_OUT_CPU, 0x70                 // the outward window's CPU addresses, in MiB
        .equ    M_OUT_HI, 0x80
        .equ    M_UBUS, 0xa4
        .equ    M_TIMEOUT, 0xa8
        .equ    M_REMAP2, 0xb4                  // the CPU address the inward window lands on
        .equ    M_ONES, 0x170
        .equ    M_DEBUG, 0x304                  // bit 27 the SerDes off; the reference clock's bits
        .equ    C_INDEX, 0x1000                 // from 0x8000: which device's registers are at 0
        .equ    WINDOW, 0x80000000              // the drive's registers: a bus address,
        .equ    WINDOW_CPU, 0x1b80000000        // and where the CPU finds it

// The drive's registers, from x23.
        .equ    R_CAP, 0x00
        .equ    R_CC, 0x14
        .equ    R_CSTS, 0x1c
        .equ    R_AQA, 0x24
        .equ    R_ASQ, 0x28
        .equ    R_ACQ, 0x30
        .equ    R_BELLS, 0x1000

// g_nvme, a page at a time. A queue's state is Q_* from N_ADMIN or N_IO.
        .equ    N_FAIL, 0x00
        .equ    N_MAXB, 0x08                    // blocks a command
        .equ    N_ADMIN, 0x40
        .equ    N_IO, 0x80
        .equ    Q_SQ, 0                         // commands, 64 bytes each; the answers are a page on
        .equ    Q_TAIL, 8                       // where our next command goes
        .equ    Q_HEAD, 12                      // where its next answer will be
        .equ    Q_PHASE, 16                     // the bit a new answer has
        .equ    Q_BELL, 24                      // the register that takes the tail; the head's is
        .equ    Q_BELL2, 32                     // the next
        .equ    N_SPANS, 0x100                  // what each command at once is filling: from, to
        .equ    N_ASQ, 0x1000
        .equ    N_ACQ, 0x2000
        .equ    N_SQ, 0x3000
        .equ    N_CQ, 0x4000
        .equ    N_ID, 0x5000                    // what the drive says of itself
        .equ    N_LISTS, 0x6000                 // a page of page addresses for each command at once
        .equ    N_SIZE, N_LISTS + DEPTH * 4096

        .text

// x19 g_nvme, x20 to x22 the bridge, x23 the drive, x24 the drive's
// capabilities, x25 a count, x26 the milliseconds it may take to be ready.
fn disk_init
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        adrl    x19, g_nvme
        mov     x9, x19
        mov     x10, #N_SIZE
1:      stp     xzr, xzr, [x9], #16
        subs    x10, x10, #16
        b.ne    1b
        mov     x9, x19                         // none of it left for the cache to write later
        add     x10, x19, #N_SIZE
        bl      clean
        ldr     x20, k_bridge
        add     x21, x20, #0x4000
        add     x22, x20, #0x8000
        ldr     x23, k_window

        ldr     x9, k_reset                     // the bridge into reset and out
        mov     w12, #1 << 11
        str     w12, [x9]
        mov     x0, #1
        bl      pause
        str     w12, [x9, #4]
        mov     x0, #1
        bl      pause
        ldr     w9, [x21, #M_DEBUG]             // the SerDes on
        and     w9, w9, #~(1 << 27)
        str     w9, [x21, #M_DEBUG]
        mov     x0, #1
        bl      pause
        ldr     w9, [x21, #M_PERST]             // the drive held in reset
        and     w9, w9, #~4
        str     w9, [x21, #M_PERST]

        adr     x24, k_pll                      // the PLL, for a reference of 54 MHz
        mov     w25, #8
2:      ldr     w0, [x24], #4
        bl      mdio
        subs    w25, w25, #1
        b.ne    2b
        mov     x0, #1
        bl      pause
        ldr     w9, [x20, #P_PHY15]             // and the power management clock's period for it
        and     w9, w9, #~0xff
        mov     w10, #0x12
        orr     w9, w9, w10
        str     w9, [x20, #P_PHY15]

        ldr     w9, [x21, #M_CTRL]              // the drive may reach memory, 64 GiB of it, in
        mov     w10, #0xf8300000                // bursts of 512 bytes; a read of nothing is not
        bic     w9, w9, w10                     // an error
        mov     w10, #0x3480
        movk    w10, #0xa820, lsl #16
        orr     w9, w9, w10
        str     w9, [x21, #M_CTRL]
        mov     w10, #0x15                      // the inward window: bus BUS, 64 GiB, to CPU 0
        str     w10, [x21, #M_BAR2]
        mov     w10, #BUS >> 32
        str     w10, [x21, #M_BAR2 + 4]
        mov     w10, #1
        str     w10, [x21, #M_REMAP2]
        str     wzr, [x21, #M_REMAP2 + 4]
        ldr     w9, [x21, #M_BAR1]              // and no other
        and     w9, w9, #~0x1f
        str     w9, [x21, #M_BAR1]
        ldr     w9, [x21, #M_BAR3]
        and     w9, w9, #~0x1f
        str     w9, [x21, #M_BAR3]
        ldr     w9, [x21, #M_UBUS]              // reading what is not there gives ones, not a trap
        orr     w9, w9, #1 << 13
        orr     w9, w9, #1 << 19
        str     w9, [x21, #M_UBUS]
        mov     w9, #-1
        str     w9, [x21, #M_ONES]
        mov     w9, #0x0b2d0000                 // 250 ms
        str     w9, [x21, #M_TIMEOUT]
        mov     w9, #0x0aba0000                 // 240 ms
        str     w9, [x21, #M_RETRY]

        ldr     w9, [x20, #P_LINKCAP]           // the speed
        and     w9, w9, #~0xf
        orr     w9, w9, #GEN
        str     w9, [x20, #P_LINKCAP]
        ldrh    w9, [x20, #P_LINK2]
        and     w9, w9, #~0xf
        orr     w9, w9, #GEN
        strh    w9, [x20, #P_LINK2]
        ldr     w9, [x20, #P_CLASS]             // the root port is a bridge
        and     w9, w9, #0xff000000
        mov     w10, #0x0400
        movk    w10, #0x06, lsl #16
        orr     w9, w9, w10
        str     w9, [x20, #P_CLASS]
        mov     w9, #WINDOW                     // the outward window: 2 GiB at WINDOW_CPU are
        str     w9, [x21, #M_OUT]               // bus addresses from WINDOW
        str     wzr, [x21, #M_OUT + 4]
        mov     w9, #0x8000
        movk    w9, #0xfff0, lsl #16
        str     w9, [x21, #M_OUT_CPU]
        mov     w9, #WINDOW_CPU >> 32
        str     w9, [x21, #M_OUT_HI]
        str     w9, [x21, #M_OUT_HI + 4]
        ldr     w9, [x20, #P_ENDIAN]
        and     w9, w9, #~0xc
        str     w9, [x20, #P_ENDIAN]

        ldr     w9, [x21, #M_DEBUG]             // the reference clock does not wait to be asked
        mov     w10, #0x0002
        movk    w10, #0x31, lsl #16
        bic     w9, w9, w10
        str     w9, [x21, #M_DEBUG]
        mov     x0, #10
        bl      pause
        ldr     w9, [x21, #M_PERST]             // the drive out of reset; 100 ms are its own
        orr     w9, w9, #4
        str     w9, [x21, #M_PERST]
        mov     x0, #100
        bl      pause
        add     x9, x21, #M_STATUS              // the link: a second for it
        mov     w10, #0x30
        mov     w11, #0x30
        mov     x0, #1000
        bl      await
        ldr     w9, [x21, #M_DEBUG]             // the reference clock always there
        orr     w9, w9, #1 << 16
        orr     w9, w9, #1 << 20
        str     w9, [x21, #M_DEBUG]

        mov     w9, #0x0100                     // the root port: every bus is behind it, with
        movk    w9, #0x00ff, lsl #16            // 1 MiB of bus addresses at WINDOW
        str     w9, [x20, #P_BUSES]
        mov     w9, #WINDOW >> 16
        orr     w9, w9, w9, lsl #16
        str     w9, [x20, #P_MEMORY]
        ldrh    w9, [x20, #P_COMMAND]
        orr     w9, w9, #6
        strh    w9, [x20, #P_COMMAND]

// The drive is the device on bus 1, or behind bridges there (an adapter with
// a switch on it). Each device is asked its class. A bridge is given the next
// bus number and every bus after it, and what is behind it is looked at; if
// no drive is there its buses end with the last given out. A bus that is a link
// (bus 1, and behind a switch's port downward) has one device, which answers
// to every number; a switch's own bus has up to 32. w27 the bus, w9 the
// device, w28 the last bus given out, x24 the way back (a bridge's bus and
// device, 16 bits each: four deep), w26 odd on a switch's own bus. Five
// seconds for a drive to answer with who it is.
        mov     w25, #500
3:      mov     w27, #1
        mov     w28, #1
        mov     x24, #0
        mov     w26, #0
        mov     w9, #0
30:     lsl     w10, w27, #20
        orr     w10, w10, w9, lsl #15
        str     w10, [x22, #C_INDEX]
        ldr     w10, [x22, #0x08]               // all ones where nothing is or is ready
        lsr     w10, w10, #8
        mov     w11, #0x0802                    // mass storage, non-volatile, NVMe
        movk    w11, #0x01, lsl #16
        cmp     w10, w11
        b.eq    5f
        lsr     w10, w10, #8
        cmp     w10, #0x0604                    // a bridge
        b.ne    31f
        add     w28, w28, #1
        mov     w10, #0xff0000
        orr     w10, w10, w28, lsl #8
        orr     w10, w10, w27
        str     w10, [x22, #0x18]
        orr     w10, w9, w27, lsl #8            // and behind it
        orr     x24, x10, x24, lsl #16
        mov     w27, w28
        eor     w26, w26, #1
        mov     w9, #0
        b       30b
31:     add     w9, w9, #1                      // the next device of a switch's own bus
        tbz     w26, #0, 32f
        cmp     w9, #32
        b.lo    30b
32:     cbz     x24, 33f                        // the bus is done: back to the bridge it is
        and     w9, w24, #0xff                  // behind, which passes on nothing more
        ubfx    w27, w24, #8, #8
        lsr     x24, x24, #16
        eor     w26, w26, #1
        lsl     w10, w27, #20
        orr     w10, w10, w9, lsl #15
        str     w10, [x22, #C_INDEX]
        strb    w28, [x22, #0x1a]
        b       31b
33:     mov     x0, #10                         // no drive anywhere yet
        bl      pause
        subs    w25, w25, #1
        b.ne    3b
        bl      fail
5:      lsl     w12, w27, #20                   // found. The bridges on the way to it pass the
        orr     w12, w12, w9, lsl #15           // window on, and no other: a switch sends a write
        mov     w11, #WINDOW >> 16              // to any port that has the window, open or not
        orr     w11, w11, w11, lsl #16
50:     cbz     x24, 51f
        and     w9, w24, #0xff
        ubfx    w10, w24, #8, #8
        lsr     x24, x24, #16
        lsl     w10, w10, #20
        orr     w10, w10, w9, lsl #15
        str     w10, [x22, #C_INDEX]
        str     w11, [x22, #0x20]
        mov     w10, #6
        strh    w10, [x22, #0x04]
        b       50b
51:     str     w12, [x22, #C_INDEX]
        mov     w9, #WINDOW                     // its registers
        str     w9, [x22, #0x10]
        str     wzr, [x22, #0x14]
        ldrh    w9, [x22, #0x04]                // memory, bus master, no interrupt line
        mov     w10, #0x406
        orr     w9, w9, w10
        strh    w9, [x22, #0x04]

        ldr     w9, [x23, #R_CSTS]              // the drive, from off
        cmn     w9, #1
        b.ne    6f
        bl      fail
6:      ldr     x24, [x23, #R_CAP]
        ubfx    x26, x24, #24, #8               // how long it may take, in half seconds
        add     x26, x26, #1
        mov     x9, #500
        mul     x26, x26, x9
        ubfx    x9, x24, #48, #4                // pages of 4 KiB are among what it can do
        cbz     x9, 7f
        bl      fail
7:      str     wzr, [x23, #R_CC]
        mov     w11, #0
        bl      ready
        mov     w9, #QN - 1                     // the admin queues
        orr     w9, w9, w9, lsl #16
        str     w9, [x23, #R_AQA]
        add     x10, x19, #N_ASQ
        add     x9, x23, #R_ASQ
        bl      put64
        add     x10, x19, #N_ACQ
        add     x9, x23, #R_ACQ
        bl      put64
        mov     w9, #0x00460000                 // commands of 64 bytes, answers of 16, pages of
        str     w9, [x23, #R_CC]                // 4 KiB; then on
        orr     w9, w9, #1
        str     w9, [x23, #R_CC]
        mov     w11, #1
        bl      ready
        ubfx    x24, x24, #32, #4               // the doorbells: 4 bytes apart, or 4 << this
        mov     x9, #4
        lsl     x24, x9, x24
        add     x4, x19, #N_ADMIN
        add     x9, x19, #N_ASQ
        add     x10, x23, #R_BELLS
        bl      queue
        add     x4, x19, #N_IO
        add     x9, x19, #N_SQ
        bl      queue

        mov     w0, #0x06                       // who it is: the most a command may carry
        mov     w1, #0
        add     x2, x19, #N_ID
        mov     w3, #1
        mov     w5, #0
        bl      admin
        add     x9, x19, #N_ID
        add     x10, x9, #4096
        bl      drop
        add     x9, x19, #N_ID
        ldrb    w9, [x9, #77]                   // as a power of two of pages; 0 is no limit
        mov     x10, #MAXB
        sub     w11, w9, #1
        cmp     w11, #8
        b.hs    8f
        mov     x10, #8
        lsl     x10, x10, x9
8:      str     x10, [x19, #N_MAXB]
        mov     w0, #0x06                       // namespace 1: blocks of 512 bytes and nothing
        mov     w1, #1                          // beside them
        add     x2, x19, #N_ID
        mov     w3, #0
        mov     w5, #0
        bl      admin
        add     x9, x19, #N_ID
        add     x10, x9, #4096
        bl      drop
        add     x9, x19, #N_ID
        ldrb    w10, [x9, #26]
        and     w10, w10, #15
        add     x9, x9, x10, lsl #2
        ldr     w9, [x9, #128]
        and     w9, w9, #0xffffff
        cmp     w9, #9 << 16
        b.eq    9f
        bl      fail
9:      mov     w0, #0x09                       // one queue pair asked for
        mov     w1, #0
        mov     x2, #0
        mov     w3, #7
        mov     w5, #0
        bl      admin
        mov     w0, #0x05                       // its answers' queue, without interrupts
        mov     w1, #0
        add     x2, x19, #N_CQ
        mov     w3, #1
        movk    w3, #QN - 1, lsl #16
        mov     w5, #1
        bl      admin
        mov     w0, #0x01                       // its commands' queue, answered in that one
        mov     w1, #0
        add     x2, x19, #N_SQ
        mov     w3, #1
        movk    w3, #QN - 1, lsl #16
        mov     w5, #1
        movk    w5, #1, lsl #16
        bl      admin
        mov     x0, #0
out:    ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// x21 the block, x22 to, x23 blocks left, x24 a bit for each command that is
// not out, x25 the queue, x26 blocks a command, x27 the command, x28 its
// blocks.
fn disk_read
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        adrl    x19, g_nvme
        mov     x21, x0
        mov     x22, x1
        mov     x23, x2
        mov     x24, #(1 << DEPTH) - 1
        add     x25, x19, #N_IO
        ldr     x26, [x19, #N_MAXB]
1:      cbz     x23, 6f                         // another command out, if there is one to send
        cbz     x24, 6f                         // and one not out
        rbit    x27, x24
        clz     x27, x27
        mov     x9, #1
        lsl     x9, x9, x27
        bic     x24, x24, x9
        cmp     x23, x26
        csel    x28, x23, x26, lo
        add     x10, x22, x28, lsl #9           // what it fills
        add     x9, x19, #N_SPANS
        add     x9, x9, x27, lsl #4
        stp     x22, x10, [x9]
        sub     x9, x10, #1
        dc      cvac, x22                       // the two lines it may share with what is not
        dc      cvac, x9                        // the drive's are written out; then nothing of
        mov     x9, x22                         // that memory is left in the cache to be written
        bl      drop                            // over what the drive sends
        mov     x4, x25
        bl      entry
        mov     w10, #0x02                      // read, namespace 1
        orr     w10, w10, w27, lsl #16
        str     w10, [x9]
        mov     w10, #1
        str     w10, [x9, #4]
        orr     x10, x22, #BUS
        str     x10, [x9, #24]
        str     x21, [x9, #40]
        sub     w10, w28, #1
        str     w10, [x9, #48]
        and     x10, x22, #4095                 // past the first page: nothing, one page, or a
        mov     x11, #4096                      // list of pages
        sub     x11, x11, x10
        lsl     x12, x28, #9
        subs    x12, x12, x11
        b.ls    5f
        and     x13, x22, #~4095
        add     x13, x13, #4096
        orr     x13, x13, #BUS
        cmp     x12, #4096
        b.ls    4f
        add     x14, x19, #N_LISTS
        add     x14, x14, x27, lsl #12
        mov     x15, x14
2:      str     x13, [x14], #8
        add     x13, x13, #4096
        subs    x12, x12, #4096
        b.hi    2b
        orr     x13, x15, #BUS
3:      dc      cvac, x15
        add     x15, x15, #64
        cmp     x15, x14
        b.lo    3b
4:      str     x13, [x9, #32]
5:      bl      send
        add     x21, x21, x28
        add     x22, x22, x28, lsl #9
        sub     x23, x23, x28
        b       1b
6:      cmp     x24, #(1 << DEPTH) - 1          // all in, and nothing to send: done
        b.eq    7f
        mov     x4, x25
        bl      answer
        mov     x9, #1                          // that one is in: nothing the cache took of its
        lsl     x9, x9, x0                      // memory meanwhile is kept
        orr     x24, x24, x9
        add     x9, x19, #N_SPANS
        add     x9, x9, x0, lsl #4
        ldp     x9, x10, [x9]
        bl      drop
        b       1b
7:      mov     x0, #0
        b       out

// void disk_stop(void)
// The model is in RAM and the drive is not read again: it is told to shut
// down as before its power goes (CC's bit 14), so it takes no more commands
// and the power can go at any time. Nothing if disk_init did not get to the
// end. Uses x9, x10.
        .pushsection .last, "ax"                // link.ld
fn disk_stop
        adrl    x9, g_nvme
        ldr     x9, [x9, #N_MAXB]
        cbz     x9, 1f
        ldr     x9, k_window
        ldr     w10, [x9, #R_CC]
        orr     w10, w10, #1 << 14
        str     w10, [x9, #R_CC]
1:      ret
        .popsection

// fail: give up, from any depth (nothing below the two above keeps a frame).
fail:   adrl    x19, g_nvme
        str     x30, [x19, #N_FAIL]
        mov     x0, x30
        b       out

// mdio: the PHY's register w0 >> 16 becomes the low half of w0. Uses x0,
// x9-x14, x16.
mdio:   mov     x16, x30
        lsr     w9, w0, #16                     // port 0, a write
        str     w9, [x20, #P_MDIO]
        ldr     w9, [x20, #P_MDIO]
        and     w9, w0, #0xffff
        orr     w9, w9, #1 << 31
        str     w9, [x20, #P_MDIO + 4]
        add     x9, x20, #P_MDIO & ~0xfff
        add     x9, x9, #(P_MDIO & 0xfff) + 4
        mov     w10, #1 << 31
        mov     w11, #0
        mov     x0, #10
        bl      await
        ret     x16

// ready: until the drive's "ready" is w11, as long as it said it may take.
// Uses x0, x9-x14, x16.
ready:  mov     x16, x30
        add     x9, x23, #R_CSTS
        mov     w10, #1
        mov     x0, x26
        bl      await
        ret     x16

// queue: the state at x4 for the queue whose commands are at x9, its
// doorbell x10; x10 is left at the next queue's. x24 a doorbell's size.
queue:  str     x9, [x4, #Q_SQ]
        mov     w11, #1
        str     w11, [x4, #Q_PHASE]
        str     x10, [x4, #Q_BELL]
        add     x10, x10, x24
        str     x10, [x4, #Q_BELL2]
        add     x10, x10, x24
        ret

// admin: the command w0 for namespace w1 on the admin queue, with x2 its
// page of ours (0: none), w3 and w5 its two words; wait for its answer. Uses
// x0-x5, x9-x16.
admin:  mov     x16, x30
        add     x4, x19, #N_ADMIN
        bl      entry
        stp     w0, w1, [x9]
        cbz     x2, 1f
        orr     x2, x2, #BUS
        str     x2, [x9, #24]
1:      stp     w3, w5, [x9, #40]
        bl      send
        bl      answer
        ret     x16

// entry: x9 = the next command of the queue x4, all zeros. send: hand it
// over. Uses x10, x11.
entry:  ldr     x9, [x4, #Q_SQ]
        ldr     w10, [x4, #Q_TAIL]
        add     x9, x9, x10, lsl #6
        stp     xzr, xzr, [x9]
        stp     xzr, xzr, [x9, #16]
        stp     xzr, xzr, [x9, #32]
        stp     xzr, xzr, [x9, #48]
        ret
send:   dc      cvac, x9
        dsb     sy
        ldr     w10, [x4, #Q_TAIL]
        add     w10, w10, #1
        and     w10, w10, #QN - 1
        str     w10, [x4, #Q_TAIL]
        ldr     x11, [x4, #Q_BELL]
        str     w10, [x11]
        ret

// answer: the next answer on the queue x4, which has to say the command went
// well. x0 = which command's it is. Five seconds at most. Uses x9-x14.
answer: mrs     x12, cntfrq_el0
        add     x12, x12, x12, lsl #2
        mrs     x13, cntpct_el0
        add     x12, x12, x13
        ldr     x9, [x4, #Q_SQ]
        ldr     w10, [x4, #Q_HEAD]
        add     x9, x9, #4096
        add     x9, x9, x10, lsl #4
        ldr     w14, [x4, #Q_PHASE]
1:      dc      ivac, x9
        ldr     w11, [x9, #12]                  // the command, bit 16 the phase, above it how it went
        ubfx    w13, w11, #16, #1
        cmp     w13, w14
        b.eq    2f
        mrs     x13, cntpct_el0
        cmp     x13, x12
        b.lo    1b
        b       fail
2:      add     w10, w10, #1
        ands    w10, w10, #QN - 1
        str     w10, [x4, #Q_HEAD]
        b.ne    3f
        eor     w14, w14, #1
        str     w14, [x4, #Q_PHASE]
3:      ldr     x13, [x4, #Q_BELL2]
        str     w10, [x13]
        lsr     w13, w11, #17
        cbnz    w13, fail
        and     x0, x11, #0xffff
        ret

// await: until [x9] & w10 is w11, x0 milliseconds at most. Uses x12-x14.
await:  mrs     x12, cntfrq_el0
        mov     x13, #1000
        udiv    x12, x12, x13
        mul     x12, x12, x0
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

// put64: the bus address of x10 to the register pair at x9, the low half
// first.
put64:  orr     x10, x10, #BUS
        str     w10, [x9]
        lsr     x10, x10, #32
        str     w10, [x9, #4]
        ret

// drop: from x9 up to x10, whatever the cache holds. clean: written out, for
// the drive to read. Uses x9.
drop:   and     x9, x9, #~63
1:      dc      ivac, x9
        add     x9, x9, #64
        cmp     x9, x10
        b.lo    1b
        ret
clean:  dc      cvac, x9
        add     x9, x9, #64
        cmp     x9, x10
        b.lo    clean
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
k_bridge:       .quad   0x1000110000            // pcie@1000110000, the bridge to the connector
k_reset:        .quad   0x1001504330            // its reset: bit 11 here sets it, 4 on clears it
k_window:       .quad   WINDOW_CPU
k_pll:          .long   0x1f1600, 0x1650b9, 0x17bda1, 0x180094  // the PHY's register, its value
                .long   0x1997b4, 0x1b5030, 0x1c5030, 0x1e0007

        .bss
        .balign 4096
g_nvme: .space  N_SIZE
