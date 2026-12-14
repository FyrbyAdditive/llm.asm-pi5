// ============================================================================
// fat.s -- the model's file on the card: FAT32, reading only.
//
//   u64 fat_load(void *to, void *end)
//
// Reads model.asmbin, from the root directory of the card's first partition,
// to `to`. x0 = its size in bytes, or 0: no card, no such file, or no room
// for it below `end`. The partition table is an MBR or a GPT. The driver is
// stopped on the way out, whichever (disk_stop).
//
// Whatever goes wrong, it is all done once more: disk_init on a card it has
// already taken to 1.8 V leaves the card at 50 MHz, a quarter of the speed,
// and that is the second try a card that fails at 200 MHz needs.
//
// The whole file allocation table is read once, to the end of the room, and
// the file after it: a chain of clusters is read a run at a time, a run being
// clusters next to one another on the card, so a file written to an empty
// card is one read. The root directory is read the same way, to where the
// file will go, and searched there.
//
// The name is longer than 8.3, so the directory holds it in a long-name entry
// of its own, in the case it was written in, before the entry that says where
// the file is. That entry is what is looked for: one fixed 32 bytes, but for
// its checksum.
//
// Facts: Microsoft's FAT specification (2000), the UEFI specification for
// the GPT entry. Written fresh.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"

        .text

fn fat_load
        stp     x29, x30, [sp, #-32]!
        stp     x0, x1, [sp, #16]
        bl      load
        cbnz    x0, 1f
        ldp     x0, x1, [sp, #16]
        bl      load
1:      ldp     x29, x30, [sp], #32
        b       disk_stop

// load: fat_load, one try.
// x19 to, x20 the table, x21 the sector cluster 0 would start at, x22 sectors
// to a cluster, x23 entries in the table, x24 a cluster, then the size.
load:   stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        mov     x20, x1
        bl      disk_init
        cbnz    x0, none
        mov     x0, #0                          // the partition table: its first
        bl      sector                          // entry's type, and where it starts
        add     x10, x19, #0x1c0
        ldrb    w9, [x10, #2]
        ldr     w21, [x10, #6]
        cmp     w9, #0xee
        b.ne    1f
        mov     x0, #1                          // a GPT: its header says where the
        bl      sector                          // entries are; the first one
        ldr     x0, [x19, #72]
        bl      sector
        ldr     x21, [x19, #32]
1:      mov     x0, x21                         // the volume's first sector
        bl      sector
        ldrh    w9, [x19, #11]                  // bytes to a sector
        cmp     w9, #512
        b.ne    none
        ldrb    w22, [x19, #13]                 // sectors to a cluster
        ldrh    w9, [x19, #14]                  // sectors before the first table
        ldrb    w10, [x19, #16]                 // tables
        ldr     w23, [x19, #36]                 // sectors in each
        ldr     w24, [x19, #44]                 // the root directory's first cluster
        cbz     w22, none
        cbz     w23, none
        add     x0, x21, x9
        madd    x21, x10, x23, x0               // cluster 2 starts after the tables
        sub     x21, x21, x22, lsl #1
        sub     x9, x20, x19
        cmp     x9, x23, lsl #9
        b.ls    none
        sub     x20, x20, x23, lsl #9
        mov     x1, x20
        mov     x2, x23
        bl      read
        lsl     x23, x23, #7

        mov     x0, x24
        bl      chain
        mov     x9, x19                         // the name's entry, then the file's
        adr     x14, name
2:      cmp     x9, x0
        b.hs    none
        ldp     x10, x11, [x9]
        ldp     x12, x13, [x9, #16]
        add     x9, x9, #32
        and     x11, x11, #0xffff00ffffffffff   // but for the checksum
        ldp     x15, x16, [x14]
        cmp     x10, x15
        ccmp    x11, x16, #0, eq
        ldp     x15, x16, [x14, #16]
        ccmp    x12, x15, #0, eq
        ccmp    x13, x16, #0, eq
        b.ne    2b
        ldrh    w10, [x9, #20]                  // its first cluster, in two halves
        ldrh    w0, [x9, #26]
        orr     w0, w0, w10, lsl #16
        ldr     w24, [x9, #28]                  // its size
        bl      chain
        mov     x0, x24
        b       9f
none:   mov     x0, #0
9:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// chain: the clusters from x0 on, as the table links them, to x19 on.
// x0 = the end of what was read. To `none` if they would reach the table, or
// a link is to no cluster of the table's. x26 where the next run goes, x27 the
// next cluster.
chain:  mov     x28, x30
        mov     x26, x19
        mov     x27, x0
1:      mov     x0, x27                         // a run: while the next cluster
        mov     x2, #0                          // is the one after
2:      cmp     x27, x23
        b.hs    none
        add     x2, x2, x22
        ldr     w9, [x20, x27, lsl #2]
        and     w9, w9, #0x0fffffff
        add     x27, x27, #1
        cmp     x9, x27
        b.eq    2b
        mov     x27, x9
        madd    x0, x0, x22, x21
        mov     x1, x26
        add     x26, x26, x2, lsl #9
        cmp     x26, x20
        b.hi    none
        bl      read
        cmp     x27, x23                        // the last cluster's link is past
        b.lo    1b                              // any table's end
        mov     x0, x26
        ret     x28

// sector: the sector x0 to x19. read: disk_read, to `none` if it fails.
sector: mov     x1, x19
        mov     x2, #1
read:   mov     x25, x30
        bl      disk_read
        cbnz    x0, none
        ret     x25

        .section .rodata
        .balign 8
name:   .byte   0x41                            // the last entry of the name, and its first
        .byte   'm', 0, 'o', 0, 'd', 0, 'e', 0, 'l', 0
        .byte   0x0f, 0, 0                      // a long-name entry; the checksum
        .byte   '.', 0, 'a', 0, 's', 0, 'm', 0, 'b', 0, 'i', 0
        .byte   0, 0
        .byte   'n', 0, 0, 0
