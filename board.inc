// board.inc -- what differs between the two targets and is not in the device
// tree. Assemble with --defsym BOARD_RPI5=1 for the Raspberry Pi 5, and
// with DISPLAY=1 as well for its screen (fbcon.s; `make DISPLAY=0` leaves it
// out); the default is QEMU's virt machine, the test double. QEMU 8.2.2 gives virt one
// PL011, so BOARD_VIRT_LLM=1 builds the same image with that UART as the LLM
// port and no console (docs/DESIGN.md, D8). A UART at 0 is absent.
//
// MAP_*: the translation table has one entry per GiB. Entries RAM_LO up to
// RAM_HI are normal memory, DEV_LO up to DEV_HI device memory, the rest
// unmapped.

        .ifdef  BOARD_RPI5
        .equ    UART_CON, 0x107d001000          // debug connector PL011 (its divisor is the firmware's: 24 for 115200)
        .equ    RP1, 0x1c00000000               // where the firmware maps RP1 (pciex4_reset=0); Linux
                                                // moves it to 0x1f...
        .equ    UART_LLM, RP1 + 0x30000         // RP1 UART0, header pins 8 and 10
        .equ    UART_LLM_CLK, 50000000          // its clock in Hz (the firmware's divisor: 27 8/64 for 115200)
        .equ    MBOX, 0x107c013880              // the firmware's mailbox
        .equ    HVS, 0x107c580000               // the scaler: what the firmware's display channels read through
        .equ    PM, 0x107d200000                // power management: the watchdog
        .equ    MAP_RAM_LO, 0                   // RAM below 0x10_0000_0000
        .equ    MAP_RAM_HI, 64
        .equ    MAP_DEV_LO, 64                  // SoC peripherals and RP1 above it
        .equ    MAP_DEV_HI, 128
        .else
        .ifdef  BOARD_VIRT_LLM
        .equ    UART_CON, 0
        .equ    UART_LLM, 0x09000000
        .else
        .equ    UART_CON, 0x09000000
        .equ    UART_LLM, 0
        .endif
        .equ    UART_LLM_CLK, 24000000
        .equ    MAP_DEV_LO, 0                   // devices in the first GiB
        .equ    MAP_DEV_HI, 1
        .equ    MAP_RAM_LO, 1                   // RAM from 0x4000_0000
        .equ    MAP_RAM_HI, 256
        .endif

// Cores 1 to COPIES read the weights from copies of their own, COPY_GAP
// after one another. On the Pi two streams that share 2 GiB of addresses
// (from an even GiB) hold each other up, and streams that do not, do not
// (docs/RPI5.md, 10 Dec 2026). QEMU's memory has no such thing: there the
// copies only follow the model, so that the same code runs.
// The 1.7B's file is put at MODEL_AT, so that no copy of it lies across the
// end of a range of RAM. RAM8 (make RAM=8; docs/DESIGN.md, D20, and D24 for
// LFM3) is the 1.7B's or LFM3's image for the Pi 5 with 8 GB: four files
// 2 GiB apart do not fit there, and its memory's streams hold each other up
// within 1 GiB, not 2 (docs/RPI5.md, 17 Dec 2026). LFM3's copies lie further
// apart on both boards, by what each timed best with: 64 MiB there (its
// prompts 0.1% faster, the reply the same) and 384 MiB on the 16 GB board
// (0.5% and 0.1%; docs/RPI5.md, 19 Dec 2026). MiniCPM5's on the 8 GB board
// likewise: the 1B's 1.125 GiB apart (a prompt at 187.4 tok/s, 186.1 with
// LFM3's gap, the reply the same), the 2B's 1.516 GiB (with LFM3's gap its
// second copy would lie across 4 GiB and none is made: a reply at 8.00
// tok/s, 11.40 with them; docs/RPI5.md, 21 Dec 2026). On the 16 GB board the
// 1B's lie 2.5 GiB apart (a prompt at 186.4 tok/s, 185.2 with LFM3's gap,
// the reply the same) and the 2B's as LFM3's, the best of those timed.
// Qwen3-4B's file (D30) is 2.3 GiB: from 1 GiB it ends before 4, and on the
// 16 GB board its copies begin at 4, 7 and 10 GiB, no two streams within
// 2 GiB of each other. On the 8 GB board (RAM8) it lies as Qwen3.5-4B's
// below: the file in the second range of RAM, one copy 3 GiB after it at the
// start of the range from 4 GiB, which core 1 reads, and no byte's two
// places within one of that board's lines of 1 GiB; a second copy has no
// room (two are 4.67 GiB of that range's 4). The 16 GB board's two numbers
// have not been timed; the 8 GB layout is the one there is.
// Qwen3.5-0.8B's and -2B's copies lie as MiniCPM5-1B's and -2B's, not yet
// timed. The 4B's file is 2.56 GiB: it is put at 1 GiB on both boards, which
// leaves it the second range of RAM whole, and its copies lie 3 GiB apart,
// each in the range from 4 GiB; the 8 GB board has room for one, which core
// 1 reads (docs/DESIGN.md, D28). The 0.8B's file of 8-bit rows (D32) is
// 0.76 GiB: on the 8 GB board the third of four 1.125 GiB apart would lie
// across 4 GiB and none would be made, so its copies lie 1.109 GiB apart,
// the nearest that has each in one range of RAM; 1.5 GiB apart, each in GiB
// of its own, read the prompts 0.1% slower and wrote 0.3% slower
// (docs/RPI5.md, 24 Dec 2026). Its places on the 16 GB board are not timed.
        .ifdef  CPM5_2B
        .equ    GAP_2B, 1
        .endif
        .ifdef  Q35_2B
        .equ    GAP_2B, 1
        .endif
        .ifdef  Q35_4B
        .equ    ONE_COPY, 1                     // (with RAM8: one copy, at 4 GiB)
        .endif
        .ifdef  Q3_4B
        .equ    ONE_COPY, 1
        .endif
        .ifdef  ONE_COPY
        .ifdef  RAM8
        .equ    COPIES, 1
        .else
        .equ    COPIES, 3
        .endif
        .else
        .equ    COPIES, 3
        .endif
        .ifdef  BOARD_RPI5
        .ifdef  RAM8
        .ifdef  ONE_COPY
        .equ    COPY_GAP, 0xc0000000
        .else
        .ifdef  GAP_2B
        .equ    COPY_GAP, 0x61000000
        .else
        .ifdef  CPM5
        .ifdef  Q35_Q8
        .equ    COPY_GAP, 0x47000000
        .else
        .equ    COPY_GAP, 0x48000000
        .endif
        .else
        .ifdef  LFM3
        .equ    COPY_GAP, 0x64000000
        .else
        .equ    COPY_GAP, 0x60000000
        .endif
        .endif
        .endif
        .endif
        .equ    MODEL_AT, 0x40000000
        .else
        .ifdef  Q3_4B
        .equ    COPY_GAP, 0xc0000000
        .equ    MODEL_AT, 0x40000000
        .else
        .ifdef  Q35_4B
        .equ    COPY_GAP, 0xc0000000
        .equ    MODEL_AT, 0x40000000
        .else
        .equ    MODEL_AT, 0x80000000
        .ifdef  GAP_2B
        .equ    COPY_GAP, 0x98000000
        .else
        .ifdef  CPM5
        .equ    COPY_GAP, 0xa0000000
        .else
        .ifdef  LFM3
        .equ    COPY_GAP, 0x98000000
        .else
        .equ    COPY_GAP, 0x80000000
        .endif
        .endif
        .endif
        .endif
        .endif
        .endif
        .else
        .equ    COPY_GAP, 0x30000000
        .endif

// With Q4_K rows (the image for Qwen3-1.7B) one vector, a decoded token, is
// more arithmetic than one core does at the rate memory gives the weights,
// so it is shared out, to this many cores: on the Pi 5 a fourth lowers
// decode (docs/RPI5.md, 14 Dec 2026). The first pass of the output layer
// goes to as many in both images: there too a fourth lowers decode (15 Dec
// 2026). On the Pi 5 with 8 GB (RAM8) the third lowers it as well: 14.91
// tok/s with two, 14.71 with three, 14.51 with four, 8.42 with one (17 Dec
// 2026). LFM3's first pass there: 16.09 with two, 16.07 with three, 15.97
// with four (18 Dec 2026). With our head (OUTN, the Makefile) the first pass
// is one read for all of a pass's rows, two to four vectors' sums, and goes
// to three there as well: the five prompts' replies at 25.25 tok/s, 23.46
// with two; a prompt's 145 tokens take 2 ms more for it, which Tim Ellis
// accepted (docs/RPI5.md, 25 Dec 2026; D36).
        .ifdef  RAM8
        .ifdef  OUTN
        .equ    ONE4, 3
        .else
        .equ    ONE4, 2
        .endif
        .else
        .equ    ONE4, 3
        .endif
// LFM3's rows are less arithmetic than Q4_K's (engine/lfm3mm.s), and a
// decoded token's matmuls go to two cores: 16.08 tok/s, 15.73 with three and
// 12.22 with one; its output layer's first pass stays with ONE4, 16.03 with
// two and 15.88 with four (docs/RPI5.md, 18 Dec 2026, on the 16 GB board).
// On the 8 GB board, the first pass on three: 16.07 with two, 14.73 with
// three. Two to four vectors, a decoded token with its guesses, go to
// three: the longest conversation at 17.87 tok/s, 17.36 with four (20 Dec
// 2026, on the 8 GB board); 18.54, 17.83 with four and 17.20 with two on
// the 16 GB one.
        .equ    ONE4L, 2
        .equ    ONE4D, 3
// MiniCPM5's reply's matmuls, its output layer among them, are on ONE4L as
// LFM3's: the 1B at 28.92 tok/s with two and 26.16 with three, the 2B at
// 11.40 with two, 10.20 with three and 9.69 with four (docs/RPI5.md, 21 Dec
// 2026, on the 8 GB board).

        .equ    MAX_CPUS, 64
        .ifdef  Q4K
        .equ    STACK_SHIFT, 16                 // 64 KiB: engine/matmul4.s opens a chunk on it
        .else
        .equ    STACK_SHIFT, 14                 // 16 KiB of stack per core
        .endif
