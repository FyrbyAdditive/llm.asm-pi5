// ============================================================================
// smp.s -- the cores and the work they share.
//
// Pool (this part is also linked into the Linux test driver, which starts
// its threads itself and enters smp_worker on each):
//   void par_matmul(const void *W, const float *x, float *out, u64 M, u64 K,
//                   u64 n, u64 stride)
//                  out = W x, all M rows, on every active core, for n
//                  vectors: x and out of each are stride bytes after the
//                  one before. The vectors are quantised first, on every
//                  active core too
//   void par_matmul4(the same)
//                  the same for W in Q4_K rows, in the image for Qwen3-1.7B
//                  (assembled with Q4K)
//   void par_attn(u64 kv_base, u64 pos, u64 n_kv_heads, u64 n)
//                  attention for every kv head's query heads: on every
//                  active core in a batch of n tokens, on the calling core
//                  for one
//   void par_silu(float *gate, const float *up, u64 n)
//                  gate = silu(gate) * up, on every active core
//   void par_gu(the same as par_matmul4)
//                  LFM3's feed-forward for a batch (assembled with LFM3): M
//                  rows of a gate and M of an up, and gate = silu(gate) * up,
//                  each core both for its own rows
//   void par_rows(const u64 *regs, void (*routine)(void), u64 rows)
//                  one of LFM3's forward pass's steps for a batch's rows
//                  (assembled with LFM3): each core its share of the rows,
//                  through engine/lfm3.s's each_range
//   void par_gdn(const u64 *regs, u64 heads)
//                  a recurrent layer's state for a pass (assembled with Q35):
//                  each core its share of the value heads, through
//                  engine/q35.s's gdn_range
//   void par_head2(const float *x, float *out)
//                  the output layer for a greedy pick (engine/head2.s): out's
//                  largest is the logits' largest, in the same place
//   void par_head2_rows(void)
//                  the output layer's coarse copy, after head2_init
//   void smp_worker(u64 thread)      a core's loop; does not return
//   void smp_stop(void)              every worker leaves through cpu_off
//
// Bring-up (section .text.init; left out of the test driver's link):
//   u64  smp_init(u64 max_threads)   wake the other cores; 0 means all of
//                                    them. Returns how many are online.
//   smp_enter                        where boot.s sends a woken core
//   g_online                         u32, cores in the pool
//   g_gap                            u64, set by the caller: thread t of 1 to
//                                    COPIES takes a matmul's weights t g_gap
//                                    bytes after W (board.inc); 0: all from W
//   g_room                           u64, set with it: memory for the output
//                                    layer's coarse copy, of which thread t's
//                                    share is t g_gap bytes on; 0: the arena's
//
// Imports: quant_x, matmul_range (with Q4K: matmul4_range; with CPM5: matmul6_range too; with Q35: matmul5_range and gdn_range; with Q35_Q8 matmul8_range for the three), matmul_list, attn_range (with LFM3: each_range), silu_mul, head2_prep,
// head2_range, head2_scan, head2_rows and g_h2 (engine), cpu_off (the
// caller's way to end a core: PSCI CPU_OFF in the image); for bring-up psci, timer_ns,
// secondary_entry and g_cpus.
//
// Bring-up follows upstream's sequence on ARM's interfaces. The cores are the
// /cpus nodes of the device tree (upstream: the ACPI MADT); the one whose
// affinity is ours is skipped; each other is woken with PSCI CPU_ON
// (upstream: INIT-SIPI-SIPI) on a stack of its own, takes the next thread
// number as it arrives, and joins the pool. The boot core waits until all
// have arrived, or 150 ms.
//
// The pool is upstream's, without locks. The boot core writes the job, bumps
// a generation counter and sends an event. Each worker waits on the counter,
// asleep in wfe between looks where upstream spins (/bench on the board is
// no slower for it),
// runs its share, and writes the generation it served to a flag of its own.
// The boot core runs share 0 and then waits for every flag. Thread t of n
// takes rows ceil(t M / n) up to ceil((t + 1) M / n). A row's result does not
// depend on which core computes it, so output is the same at any n.
//
// Two jobs are not upstream's: it quantises a matmul's input and applies
// SiLU on the calling core. Here each is a job of its own (K = 2 and K = 1),
// because the calling core alone spends most of that time fetching lines
// the other cores have just written; a core now mostly reads its own.
//
// Origin: after alesha-pro/llm.asm 02-baremetal-os/smp.asm (MIT): the same
// pool, partition and job layout (K = 0 marks an attention job), written for
// ARM's weaker memory ordering with ldaddal / ldar / stlr. See NOTICE.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "macros.inc"
        .include "board.inc"

// g_pool: the job and its generation, on one 64-byte line
        .equ    POOL_GEN, 0                     // u32, bumped to publish a job
        .equ    POOL_STOP, 4                    // u32, set to end the workers
        .equ    POOL_THREADS, 8                 // active threads, 0 or 1: none but the caller
        .equ    POOL_A, 16                      // W, kv_base, gate, a vector's x, or par_rows' regs
        .equ    POOL_B, 24                      // out, pos, up, the vector's number, or the routine
        .equ    POOL_M, 32                      // rows; kv heads, fours of values, blocks
        .equ    POOL_K, 40                      // row length; 0 attention, 1 silu, 2 quantising; the
                                                // output layer's 3 first pass, 4 listed rows, 5 copy;
                                                // 6 a batch's rows through a step (LFM3); 8 a
                                                // recurrent layer's value heads (Qwen3.5)
        .equ    POOL_N, 48                      // vectors
        .equ    POOL_STRIDE, 56                 // bytes from one vector's out to the next's

        .text

// ----------------------------------------------------------------------------
// void par_matmul(const void *W, const float *x, float *out, u64 M, u64 K,
//                 u64 n, u64 stride)
// Each vector is quantised first, a job of its own: thread t of n takes its
// 32-value blocks as it would rows. The rows of a single vector are not
// shared out: on the Pi 5 one core reads weights from memory at the rate the
// four have between them, and decode measured 3% faster this way.
// ----------------------------------------------------------------------------
        .ifdef  Q4K
// par_matmul4: par_matmul for W in Q4_K rows (engine/matmul4.s). The job's K
// is odd for them; share looks.
        .ifdef  LFM3
// par_gu: par_matmul4 for LFM3's feed-forward, whose matrix is 2 M rows, a
// gate's and then an up's: a core takes the same rows of each and then
// out[r] = silu(out[r]) * out[M + r] for them, while they are in its cache
// (gu_range). The job's K has bit 1 set as well.
fn par_gu
        orr     x4, x4, #2
        .endif
fn par_matmul4
        orr     x4, x4, #1
        .endif
fn par_matmul
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0
        mov     x20, x2
        mov     x21, x3
        mov     x22, x4
        mov     x23, x5
        mov     x24, x6
        mov     x25, x1
        mov     x26, #0
        .ifdef  CPM5
        tbnz    x22, #3, 11f                    // (MiniCPM5: they lie quantised)
        mov     x0, x25                         // (and one job for them all, a
        mov     x1, #0                          // core its blocks of 256 of every
        lsr     x2, x22, #8                     // vector: quant_n)
        mov     x3, #2
        mov     x4, x23
        mov     x5, x24
        bl      run
        .else
1:      mov     x0, x25                         // a job a vector: its blocks
        mov     x1, x26
        lsr     x2, x22, #5
        mov     x3, #2
        .ifdef  LFM3
        mov     x4, x23                         // (its quant_x: one of n)
        .endif
        bl      run
        add     x25, x25, x24
        add     x26, x26, #1
        cmp     x26, x23
        b.lo    1b
        .endif
11:     mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        mov     x3, x22
        mov     x4, x23
        mov     x5, x24
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        cmp     x4, #1
        b.ne    run
        .ifdef  Q4K
        tbnz    x3, #0, run                     // Q4_K rows: ONE4 cores (share)
        .endif                                  // (LFM3's: ONE4L)
        .ifndef LFM3                            // (LFM3 has none but 4-bit rows)
        mov     x6, x5                          // one vector: the calling core
        mov     x5, x4                          // alone, which takes weights from
        mov     x4, x2                          // memory as fast as all can
        mov     x2, x3
        mov     x3, #0
        b       matmul_range                    // (W, out, K, 0, M, 1, stride)
        .endif

        .ifdef  LFM3
// gu_range: a thread's part of par_gu's job: (W, out, K with its two low
// bits, first, last, n, stride), first and last among the job's M rows. Both
// are taken up to a multiple of eight, which silu_mul needs and every thread
// does alike. GU_ROWS rows of the gate, the same of the up, their activation,
// and on: a batch's rows are 2 MB a pass and the cores' caches 512 KB, so
// what is activated later comes back from memory, or from another core if it
// is shared out as a job of its own. 16 timed fastest on the 16 GB board, of
// 8, 16, 32, 64 and all (docs/RPI5.md, 18 Dec 2026). MiniCPM5-1B's is 32, of
// 16, 24, 32, 48 and 64 there; the 2B's 16, of 8, 16, 24, 32 and 48
// (docs/RPI5.md, 21 Dec 2026). Qwen3-4B's is the 2B's, and not timed.
        .ifdef  CPM5
        .ifdef  CPM5_2B
        .equ    GU_ROWS, 16
        .else
        .ifdef  Q3_4B
        .equ    GU_ROWS, 16
        .else
        .equ    GU_ROWS, 32
        .endif
        .endif
        .else
        .equ    GU_ROWS, 16
        .endif
gu_range:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        mov     x20, x1
        and     x21, x2, #~3
        add     x22, x3, #7
        and     x22, x22, #~7
        add     x23, x4, #7
        and     x23, x23, #~7
        mov     x24, x5
        mov     x25, x6
        adrl    x9, g_pool
        ldr     x26, [x9, #POOL_M]
        cmp     x22, x23
        b.hs    3f
1:      add     x27, x22, #GU_ROWS              // GU_ROWS rows of each at a time
        cmp     x27, x23
        csel    x27, x27, x23, lo
        mov     x0, x19                         // the gate's
        mov     x1, x20
        mov     x2, x21
        mov     x3, x22
        mov     x4, x27
        mov     x5, x24
        mov     x6, x25
        .ifdef  Q35_Q8                          // (the image of 8-bit rows: engine/q35q8.s)
        bl      matmul8_range
        .else
        bl      matmul4_range
        .endif
        mov     x0, x19                         // the up's
        mov     x1, x20
        mov     x2, x21
        add     x3, x22, x26
        add     x4, x27, x26
        mov     x5, x24
        mov     x6, x25
        .ifdef  Q35_Q8
        bl      matmul8_range
        .else
        bl      matmul4_range
        .endif
        add     x28, x20, x22, lsl #2           // and each vector's activation
2:      mov     x0, x28
        add     x1, x28, x26, lsl #2
        sub     x2, x27, x22
        bl      silu_mul
        add     x28, x28, x25
        add     x9, x20, x22, lsl #2
        madd    x9, x24, x25, x9
        cmp     x28, x9
        b.lo    2b
        mov     x22, x27
        cmp     x22, x23
        b.lo    1b
3:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .endif

// ----------------------------------------------------------------------------
// void par_head2(const float *x, float *out)
// ----------------------------------------------------------------------------
        .ifdef  LFM3
// ----------------------------------------------------------------------------
// void par_rows(const u64 *regs, void (*routine)(void), u64 rows)
// ----------------------------------------------------------------------------
fn par_rows
        mov     x3, #6
        b       run

        .ifdef  Q35
// ----------------------------------------------------------------------------
// void par_gdn(const u64 *regs, u64 heads)
// A recurrent layer's state for a pass (assembled with Q35): each core its
// share of the value heads, through engine/q35.s's gdn_range.
// ----------------------------------------------------------------------------
fn par_gdn
        mov     x2, x1
        mov     x3, #8
        b       run
        .ifdef  Q35_MTP
        .ifndef Q35_Q8                          // (8-bit rows with the head: a matmul)
// ----------------------------------------------------------------------------
// void par_eh(const u64 *regs, u64 rows)
// The head's first matrix on a pass's rows (the images for a file with the
// head, D29): each core its share of the matrix's rows, through
// engine/q35.s's eh_range.
// ----------------------------------------------------------------------------
fn par_eh
        mov     x2, x1
        mov     x3, #10
        b       run
        .endif

// ----------------------------------------------------------------------------
// void par_gl(-, u64 rows)
// A guess's listed rows of the output layer (the images for a file with the
// head, D29): each core its share of the list, through engine/q35.s's
// gl_range.
// ----------------------------------------------------------------------------
fn par_gl
        mov     x2, x1
        mov     x3, #12
        b       run
        .endif
        .endif

        .ifndef CPM5                            // (MiniCPM5's is 6-bit rows as a layer's)
// ----------------------------------------------------------------------------
// void par_out(const void *E, float *out, u64 N)
// Every row of LFM3's output layer (engine/lfm3out.s), each core from its own
// copy of the rows.
// ----------------------------------------------------------------------------
fn par_out
        mov     x3, #7
        mov     x4, #0
        b       run
        .endif
        .endif

        .ifndef CPM5                            // (MiniCPM5's output layer is one pass)
        .ifdef  OUTN
// With OUTN (LFM3 with our head; the Makefile) the two stages apart:
// void par_head2a(float *out)
//                  the first pass for every vector head2_prep has, out [rows][N]
// void par_head2b(float *out, u64 row)
//                  then for one of them, out its own: the rows listed, by the kernel
fn par_head2a
        adrl    x9, g_h2
        ldr     x2, [x9]
        lsr     x2, x2, #2
        mov     x3, #3
        b       run
fn par_head2b
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
        bl      head2_scan
        mov     x2, x0
        mov     x0, x19
        mov     x3, #4
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        b       run
        .else
fn par_head2
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x20, x1
        adrl    x19, g_h2
        .ifndef LFM3                            // (LFM3's caller has done it)
        mov     x1, #0                          // quantised as for the kernel,
        ldr     x2, [x19, #8]
        lsr     x2, x2, #5
        mov     x3, #2
        bl      run
        .endif
        bl      head2_prep                      // and from that to 15 bits
        mov     x0, x20                         // the first pass, every four of rows
        ldr     x2, [x19]
        lsr     x2, x2, #2
        mov     x3, #3
        bl      run
        mov     x0, x20
        bl      head2_scan
        mov     x2, x0                          // the rows listed, by the kernel
        mov     x0, x20
        mov     x3, #4
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        b       run
        .endif

// ----------------------------------------------------------------------------
// void par_head2_rows(void)
// ----------------------------------------------------------------------------
fn par_head2_rows
        adrl    x9, g_h2
        ldr     x2, [x9]                        // N: its fours of rows
        lsr     x2, x2, #2
        mov     x3, #5
        b       run
        .endif

// ----------------------------------------------------------------------------
// void par_silu(float *gate, const float *up, u64 n)
// The job's rows are eights of values, which silu_mul takes whole.
// ----------------------------------------------------------------------------
fn par_silu
        lsr     x2, x2, #3
        mov     x3, #1
        b       run

// ----------------------------------------------------------------------------
// void par_attn(u64 kv_base, u64 pos, u64 n_kv_heads, u64 n)
// n: the tokens of this forward pass. The attention of one token, or of a
// decoded token and its guesses, is the calling core's alone: its time is
// the keys and values coming from memory, which all lie in one 2 GiB, where
// four cores reading get half of what one does (docs/DESIGN.md, D11). In a
// prompt's batch it is arithmetic, for the pool. LFM3's is the pool's at any
// n: the longest conversation is written at 17.21 tok/s that way, 16.39 on
// the calling core (docs/RPI5.md, 20 Dec 2026).
// ----------------------------------------------------------------------------
fn par_attn
        mov     x4, x3
        mov     x3, #0
        .ifndef LFM3
        cmp     x4, #3
        b.hi    run
        mov     x3, x2
        mov     x2, #0
        b       attn_range                      // (kv_base, pos, 0, n_kv_heads, n)
        .endif

// run: publish the job (x0, x1, M x2, K x3, n x4 for a matmul or attention,
// and a matmul's stride x5), do share 0, wait for the rest.
run:    stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        adrl    x19, g_pool
        stp     x0, x1, [x19, #POOL_A]
        stp     x2, x3, [x19, #POOL_M]
        stp     x4, x5, [x19, #POOL_N]
        ldr     x9, [x19, #POOL_THREADS]
        mov     w20, #0
        cmp     x9, #1
        b.ls    1f                              // alone: nobody to tell
        mov     w20, #1
        ldaddal w20, w20, [x19]
        add     w20, w20, #1                    // the new generation
        sev                                     // wake the others
1:      mov     x0, #0
        bl      share
        ldr     x9, [x19, #POOL_THREADS]
        adrl    x10, g_done
        mov     x11, #1
2:      cmp     x11, x9                         // wait for threads 1 .. n - 1
        b.hs    4f
        add     x12, x10, x11, lsl #6
3:      ldar    w13, [x12]
        cmp     w13, w20
        b.eq    31f
        yield
        b       3b
31:     add     x11, x11, #1
        b       2b
4:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

        .ifdef  CPM5
// quant_n: a thread's part of MiniCPM5's quantising job, (x, 0, first, last,
// K, n): quant_x for each of the n vectors in turn, the job's stride apart.
// A job a vector wakes the pool 192 times a layer for a batch of 48; this
// way a prompt is written at 197.7 tok/s, 197.2 without (the 1B on the 16 GB
// board; docs/RPI5.md, 21 Dec 2026).
quant_n:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, #0
        mov     x21, x2
        mov     x22, x3
        mov     x23, x4
        mov     x24, x5
1:      mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        mov     x3, x22
        mov     x4, x23
        mov     x5, x24
        bl      quant_x
        adrl    x9, g_pool
        ldr     x9, [x9, #POOL_STRIDE]
        add     x19, x19, x9
        add     x20, x20, #1
        cmp     x20, x24
        b.lo    1b
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .endif

// share: run thread x0's part of the job.
share:  adrl    x9, g_pool
        ldr     x10, [x9, #POOL_THREADS]
        cmp     x10, #0
        csinc   x10, x10, xzr, ne               // n, at least 1
        ldp     x11, x12, [x9, #POOL_M]         // M, K
        cmp     x12, #3                         // ONE4 cores at most, the rest
        b.eq    8f                              // have no part (board.inc): the
        cmp     x12, #5                         // output layer's first pass, and so
        .ifdef  Q4K                             // its coarse copy, whose rows lie
        b.eq    8f                              // where their core's share is; with
        b.lo    9f                              // Q4K one vector on Q4_K rows too,
        tbz     x12, #0, 9f                     // which is what a decoded token is
        ldr     x13, [x9, #POOL_N]
        cmp     x13, #1
        .ifdef  LFM3
        mov     x16, #ONE4L                     // (LFM3's rows: ONE4L, and ONE4D
        mov     x17, #ONE4D                     // for two to four vectors)
        ccmp    x13, #4, #0, ne
        b.hi    9f
        cmp     x13, #1
        csel    x13, x16, x17, eq
        b       81f
        .endif
        .endif
        b.ne    9f
8:      mov     x13, #ONE4
81:     cmp     x10, x13
        csel    x10, x13, x10, hi
        cmp     x0, x10
        b.hs    1f
9:
        sub     x13, x10, #1
        madd    x3, x0, x11, x13
        udiv    x3, x3, x10                     // first = ceil(t M / n)
        add     x0, x0, #1
        madd    x4, x0, x11, x13
        udiv    x4, x4, x10                     // last = ceil((t + 1) M / n)
        cmp     x0, x10
        csel    x4, x11, x4, eq                 // the last thread ends at M
        cmp     x4, x3
        b.ls    1f
        sub     x14, x0, #1                     // the thread
        ldp     x0, x1, [x9, #POOL_A]
        cmp     x12, #2
        b.hi    4f
        cmp     x12, #1
        b.eq    3f
        mov     x2, x3
        mov     x3, x4
        .ifdef  CPM5
        lsl     x4, x11, #8
        .else
        lsl     x4, x11, #5
        .endif
        .ifdef  LFM3
        ldr     x5, [x9, #POOL_N]
        .endif
        .ifdef  CPM5
        b.hi    quant_n                         // (x, 0, first, last, K, n)
        .else
        b.hi    quant_x                         // (x, vector, first, last, K; LFM3's: n)
        .endif
        ldr     x4, [x9, #POOL_N]
        b       attn_range                      // (kv_base, pos, first, last, n)
4:      adrl    x15, g_gap                      // its own copy of the weights,
        ldr     x15, [x15]                      // this far on
        cmp     x14, #COPIES
        csel    x15, x15, xzr, ls
        mul     x15, x15, x14
        .ifndef CPM5
        cmp     x12, #5
        b.hi    5f
        b.eq    7f
        cmp     x12, #4
        b.eq    6f
        mov     x1, x3                          // the output layer's first pass:
        mov     x2, x4                          // (out, q0, q1, thread, off)
        mov     x3, x14
        mov     x4, x15
        b       head2_range
        .ifdef  LFM3
6:      mov     x1, x0                          // its listed rows:
        adrl    x9, g_h2                        // (E, out, list, c0, c1)
        ldr     x0, [x9, #16]
        add     x0, x0, x15
        ldr     x2, [x9, #24]
        b       out_list
        .else
6:      mov     x5, x4                          // its listed rows:
        mov     x4, x3                          // (E, out, K, list, c0, c1)
        mov     x1, x0
        adrl    x9, g_h2
        ldr     x0, [x9, #16]
        add     x0, x0, x15
        ldr     x2, [x9, #8]
        ldr     x3, [x9, #24]
        b       matmul_list
        .endif
7:      mov     x0, x3                          // its coarse copy's rows, once:
        mov     x1, x4                          // (q0, q1, thread, off)
        mov     x2, x14
        mov     x3, x15
        b       head2_rows
        .endif
5:
        .ifdef  LFM3
        cmp     x12, #6
        b.eq    each_range                      // (registers, routine, -, first, last)
        .ifdef  Q35
        cmp     x12, #8
        b.eq    gdn_range                       // (registers, -, -, first, last)
        .ifdef  Q35_MTP
        .ifndef Q35_Q8
        cmp     x12, #10
        b.eq    eh_range                        // (registers, -, -, first, last)
        .endif
        cmp     x12, #12
        b.eq    gl_range                        // (-, -, -, first, last; x15)
        .endif
        .endif
        .ifndef CPM5
        cmp     x12, #7
        b.ne    5f
        add     x0, x0, x15                     // the output layer's rows:
        mov     x2, x3                          // (E, out, first, last)
        mov     x3, x4
        b       out_range
5:
        .endif
        .endif
        add     x0, x0, x15
        mov     x2, x12
        ldp     x5, x6, [x9, #POOL_N]
        .ifndef LFM3
        .ifdef  Q4K
        tbnz    x12, #0, 8f
        .endif
        b       matmul_range                    // (W, out, K, first, last, n, stride)
        .endif
        .ifdef  Q4K
8:
        .ifdef  LFM3
        tbnz    x2, #1, gu_range
        .endif
        .ifdef  CPM5
        .ifdef  Q35
        .ifdef  Q35_Q8
        and     x2, x2, #~31                    // (its file of 8-bit rows: no other kind)
        b       matmul8_range
        .else
        tst     x2, #4                          // (Qwen3.5: bit 4 for 5-bit rows too)
        and     x13, x2, #16
        and     x2, x2, #~31
        b.ne    matmul6_range
        cbnz    x13, matmul5_range
        b       matmul4_range
        .endif
        .else
        tst     x2, #4                          // (MiniCPM5: bit 2 for 6-bit rows, bit 3
        and     x2, x2, #~15                    // for vectors that lay quantised)
        b.ne    matmul6_range
        b       matmul4_range
        .endif
        .else
        and     x2, x2, #~1                     // an odd K: Q4_K rows
        b       matmul4_range
        .endif
        .endif
3:      add     x0, x0, x3, lsl #5
        add     x1, x1, x3, lsl #5
        sub     x2, x4, x3
        lsl     x2, x2, #3
        b       silu_mul                        // (gate, up, n)
1:      ret

// ----------------------------------------------------------------------------
// void smp_worker(u64 thread)
// ----------------------------------------------------------------------------
fn smp_worker
        mov     x19, x0
        adrl    x20, g_pool
        adrl    x22, g_done
        add     x22, x22, x19, lsl #6
        mov     w21, #0                         // the generation last served
1:      ldar    w9, [x20]
        cmp     w9, w21
        b.ne    2f
        wfe                                     // asleep until a job's sev
        b       1b
2:      mov     w21, w9
        ldr     w9, [x20, #POOL_STOP]
        cbnz    w9, cpu_off
        ldr     x9, [x20, #POOL_THREADS]
        cmp     x19, x9
        b.hs    3f                              // not in use for this job
        mov     x0, x19
        bl      share
3:      stlr    w21, [x22]
        b       1b

// ----------------------------------------------------------------------------
// void smp_stop(void)
// ----------------------------------------------------------------------------
fn smp_stop
        adrl    x9, g_pool
        mov     w10, #1
        str     w10, [x9, #POOL_STOP]
        ldaddal w10, w10, [x9]
        sev
        ret

// ----------------------------------------------------------------------------
// u64 smp_init(u64 max_threads)
// x19 limit, x21 our affinity, x22 cursor in g_cpus, x23 cores left to look
// at, x24 cores that should be online once all have arrived.
// ----------------------------------------------------------------------------
        .section .text.init, "ax"
fn smp_init
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        adrl    x20, g_online
        mov     w24, #1
        str     w24, [x20]
        cmp     x19, #1
        b.eq    4f                              // one thread asked for: wake nobody
        mrs     x21, mpidr_el1
        and     x21, x21, #0xffffff
        adrl    x22, g_cpus
        ldr     x23, [x22], #8
1:      cbz     x23, 2f
        cmp     x24, #MAX_CPUS
        ccmp    x24, x19, #4, lo                // stop at the limit, if there is one
        b.eq    2f
        ldr     x1, [x22], #8
        sub     x23, x23, #1
        cmp     x1, x21
        b.eq    1b                              // that is us
        mov     w0, #3                          // CPU_ON(affinity, entry, stack number)
        movk    w0, #0xc400, lsl #16
        adr     x2, secondary_entry
        mov     x3, x24
        bl      psci
        cbnz    x0, 1b
        add     x24, x24, #1
        b       1b
2:      bl      timer_ns
        mov     x23, x0
3:      ldar    w9, [x20]
        cmp     x9, x24
        b.hs    4f
        bl      timer_ns
        sub     x0, x0, x23
        ldr     x9, k_wait
        cmp     x0, x9
        b.lo    3b
4:      ldar    w0, [x20]
        adrl    x9, g_pool
        str     x0, [x9, #POOL_THREADS]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// smp_enter: a woken core, on its own stack, MMU on. Takes the next thread
// number and becomes a worker.
fn smp_enter
        adrl    x9, g_online
        mov     w0, #1
        ldaddal w0, w0, [x9]
        b       smp_worker

        .balign 8
k_wait: .quad   150000000                       // ns

        .bss
        .balign 64
        .global g_online, g_gap, g_room
g_online:
        .space  64
g_pool: .space  64
g_done: .space  MAX_CPUS * 64                   // one line per thread
g_gap:  .space  8
g_room: .space  8
