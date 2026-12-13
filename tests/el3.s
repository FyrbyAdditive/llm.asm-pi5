// ============================================================================
// el3.s -- a stage of our own at EL3, in place of the firmware's BL31.
//
// The Raspberry Pi 5 boot loader loads the file config.txt names as armstub=
// at address 0 and starts all four cores in it at EL3. It finds the magic
// word at 0xf0, clears it, and writes where it put the device tree and the
// kernel into the two words at 0xf8 and 0xfc. The boot loader of 2 Dec 2026
// also writes eight bytes at 0x140 (0x6c0 on this board; what they are for
// is not known), so the code starts after them. The device tree it hands on
// says PSCI is called by SMC and keeps 0 to 0x80000 out of the memory.
//
// Why: the Cortex-A76 keeps its prefetcher and store settings in
// CPUECTLR_EL1, which EL2 and EL1 may write only if ACTLR_EL3 says so, and
// the firmware's BL31 does not (docs/RPI5.md, 10 Dec 2026). This stage does
// what that BL31 does for a core, as read from its source (Raspberry Pi's
// arm-trusted-firmware, branch bcm2712, fc45bc49), and opens those registers.
//
//   every core   its letter, a to d, on the console; EL3 registers as BL31
//                leaves them; the workaround for
//                erratum 1946160 (r3p0 to r4p1); CPUECTLR and CLUSTERECTLR
//                at BL31's values; ACTLR_EL3 lets EL2 and EL1 write
//                CPUACTLR and CPUECTLR
//   core 0       the local timer's prescaler, then the kernel at EL2 with
//                the device tree in x0
//   the others   wait in wfe for CPU_ON
//   SMC          PSCI: CPU_ON, CPU_OFF (back to waiting, so CPU_ON works
//                again), SYSTEM_RESET and SYSTEM_OFF through the watchdog,
//                PSCI_VERSION; anything else is NOT_SUPPORTED
//
// Not done, because the image polls and masks every interrupt: the GIC.
// A kernel that takes interrupts cannot run behind this stage.
//
// BOARD=virt is the test double: QEMU -M virt,secure=on starts every core in
// the -bios file at EL3 in the same way. There the kernel and the device
// tree are where the test puts them, the cores' numbers are in MPIDR's low
// byte, and the flash at 0 cannot be written, so the cores' records are in
// the secure RAM.
//
// Not part of the image.
// ============================================================================

        .arch   armv8.2-a
        .include "board.inc"

        .ifdef  BOARD_RPI5
        .equ    PM, 0x107d200000                // power management (device tree)
        .equ    PM_RSTC, 0x1c
        .equ    PM_RSTS, 0x20
        .equ    PM_WDOG, 0x24
        .equ    LOCAL, 0x107c280000             // the cores' local control block
        .else
        .equ    PEN, 0x0e000000                 // virt's secure RAM
        .endif

// A core's record: where it runs from, 0 while it waits, and the value CPU_ON
// passes on.
.macro  pen r, n
        .ifdef  BOARD_RPI5
        adr     \r, g_pen
        .else
        mov     \r, #PEN
        .endif
        add     \r, \r, \n, lsl #4
.endm
// The core number of the MPIDR in r.
.macro  core r
        .ifdef  BOARD_RPI5
        ubfx    \r, \r, #8, #8
        .else
        and     \r, \r, #0xff
        .endif
.endm

        .text
        .global _start
_start: b       reset
        .org    0xf0
        .ifdef  BOARD_RPI5
        .long   0x5afe570b                      // the firmware clears these two
        .long   0                               // words and fills the next two
dtb:    .long   0
kernel: .long   0
        .else
        .long   0, 0
dtb:    .long   0x48000000
kernel: .long   0x40200000
        .endif

        .org    0x148                           // past what the boot loader writes
reset:  msr     daifset, #0xf
        ldr     x10, k_uart                     // a letter from each core, on the
        mrs     x9, mpidr_el1                   // UART the firmware left ready
        core    x9
        add     w9, w9, #'a'
        str     w9, [x10]
        ldr     x9, k_sctlr                     // MMU and caches off at EL3, and
        msr     sctlr_el3, x9                   // at EL2 for whoever comes next
        msr     sctlr_el2, x9
        adr     x9, vectors
        msr     vbar_el3, x9
        mov     x9, #0x0731                     // lower levels non-secure and
        movk    x9, #3, lsl #16                 // 64-bit, HVC and SMC allowed
        msr     scr_el3, x9
        msr     cptr_el3, xzr                   // nothing trapped to EL3
        ldr     x9, k_mdcr
        msr     mdcr_el3, x9
        .ifdef  BOARD_RPI5
        ldr     w9, k_cntfrq                    // the counter's rate: the crystal
        msr     cntfrq_el0, x9
        .endif
        .ifdef  BOARD_RPI5                      // (QEMU's core has no such registers)
        adr     x10, k_patch                    // erratum 1946160: three patch
        mov     x9, #3                          // slots
1:      msr     s3_6_c15_c8_0, x9               // CPUPSELR_EL3
        ldp     x11, x12, [x10], #16
        msr     s3_6_c15_c8_2, x11              // CPUPOR_EL3
        msr     s3_6_c15_c8_3, x12              // CPUPMR_EL3
        ldr     x11, k_pcr
        msr     s3_6_c15_c8_1, x11              // CPUPCR_EL3
        add     x9, x9, #1
        cmp     x9, #6
        b.ne    1b
        .endif
        mov     x9, #3                          // EL2 may write CPUACTLR and
        msr     actlr_el3, x9                   // CPUECTLR, and let EL1
        .ifdef  BOARD_RPI5
        ldr     x9, k_ectlr
        msr     s3_0_c15_c1_4, x9               // CPUECTLR_EL1
        mov     x9, #0x500
        msr     s3_0_c15_c3_4, x9               // CLUSTERECTLR_EL1
        .endif
        isb
        mrs     x9, mpidr_el1
        core    x9
        pen     x10, x9
        cbnz    x9, wait
        .ifdef  BOARD_RPI5
        ldr     x11, k_local                    // the local timer counts the
        str     wzr, [x11]                      // crystal, one for one
        mov     w12, #0x80000000
        str     w12, [x11, #8]
        mov     w11, #0x20000                   // BL31 waits here: "early GPU
2:      subs    w11, w11, #1                    // firmware revisions need a
        b.ne    2b                              // little break"
        .endif
        ldr     w0, dtb
        ldr     w11, kernel
        str     x11, [x10]                      // core 0 is on
        b       enter
wait:   wfe
        ldr     x11, [x10]
        cbz     x11, wait
        ldr     x0, [x10, #8]
enter:  msr     elr_el3, x11
        mov     x9, #0x3c9                      // EL2, own stack, interrupts masked
        msr     spsr_el3, x9
        mov     x1, #0
        mov     x2, #0
        mov     x3, #0
        eret

// PSCI by SMC. x0 = function, x1 to x3 its arguments; x9 to x17 are the
// caller's scratch (drivers.s calls it as a function).
smc:    mrs     x9, esr_el3
        lsr     x9, x9, #26
        cmp     x9, #0x17                       // an SMC from AArch64
        b.ne    bad
        bic     w9, w0, #0x40000000             // the 32- and 64-bit numbers alike
        mov     w10, #0x84000000
        sub     w9, w9, w10
        cmp     w9, #3
        b.eq    4f
        cmp     w9, #2
        b.eq    5f
        cmp     w9, #9
        b.eq    7f
        cmp     w9, #8
        b.eq    6f
        mov     x0, #0x10000                    // PSCI_VERSION: 1.0
        cbz     w9, 3f
        mov     x0, #-1                         // NOT_SUPPORTED
3:      eret
4:      core    x1                              // CPU_ON(affinity, entry, value)
        mov     x0, #-2                         // INVALID_PARAMETERS
        cmp     x1, #4
        b.hs    3b
        pen     x10, x1
        ldr     x11, [x10]
        mov     x0, #-4                         // ALREADY_ON
        cbnz    x11, 3b
        str     x3, [x10, #8]
        str     x2, [x10]
        dsb     sy
        sev
        mov     x0, #0
        eret
5:      mrs     x9, mpidr_el1                   // CPU_OFF
        core    x9
        pen     x10, x9
        str     xzr, [x10]
        b       wait
        .ifdef  BOARD_RPI5
6:      ldr     x9, k_pm                        // SYSTEM_OFF: a reset the firmware
        ldr     w10, [x9, #PM_RSTS]             // answers by halting
        mov     w11, #0x0555
        movk    w11, #0x5a00, lsl #16
        orr     w10, w10, w11
        str     w10, [x9, #PM_RSTS]
7:      ldr     x9, k_pm                        // SYSTEM_RESET: the watchdog, ten
        mov     w10, #10                        // ticks, a full reset
        movk    w10, #0x5a00, lsl #16
        str     w10, [x9, #PM_WDOG]
        ldr     w10, [x9, #PM_RSTC]
        and     w10, w10, #0xffffffcf
        and     w10, w10, #0xffffff
        mov     w11, #0x20
        movk    w11, #0x5a00, lsl #16
        orr     w10, w10, w11
        str     w10, [x9, #PM_RSTC]
        .else
6:
7:
        .endif
8:      wfi
        b       8b

// Anything else that reaches EL3 is a fault of ours: say so and stop.
bad:    ldr     x9, k_uart
        mov     w10, #'!'
        str     w10, [x9]
        b       8b

        .balign 8
k_sctlr:        .quad   0x30c50830              // SCTLR_EL3 and SCTLR_EL2: the bits that must be 1
k_mdcr:         .quad   0x400818000             // BL31's: no secure debug, no counting at EL3
k_uart:         .quad   UART_CON
        .ifdef  BOARD_RPI5
k_pcr:          .quad   0x2001003ff
k_patch:        .quad   0x10e3900002, 0x10fff00083
                .quad   0x10e3800082, 0x10fff00083
                .quad   0x10e3800200, 0x10fff003e0
k_ectlr:        .quad   0x2000000960023000      // BL31's: the core's reset value is 0x961563000
k_pm:           .quad   PM
k_local:        .quad   LOCAL
        .endif
        .ifdef  BOARD_RPI5
k_cntfrq:       .long   54000000
        .balign 16
g_pen:  .space  16 * 4
        .endif

        .balign 2048
vectors:
        .rept   8
        b       bad
        .balign 128
        .endr
        b       smc                             // a lower level, AArch64, synchronous
        .balign 128
        .rept   7
        b       bad
        .balign 128
        .endr
