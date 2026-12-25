// engine/constants.inc -- .asmbin v2 layout and the engine's context struct.
// File layout from alesha-pro/llm.asm shared/constants.inc (MIT); the context
// struct is ours.

// Qwen3-4B's image (D30) is assembled with Q3_4B beside MiniCPM5's symbols:
// that engine and its rows, and Qwen3's tokens and turn, which has no first
// token (TOK_BOS). MC5: MiniCPM5's symbols without it, which is MiniCPM5
// itself and Qwen3.5 (D28), whose images have those symbols too.
        .ifdef  CPM5
        .ifndef Q3_4B
        .equ    MC5, 1
        .endif
        .endif
// Q3TOK: Qwen3's pieces as llama.cpp has them (engine/tokenizer.s), and EMB6:
// a token's embedding is its 6-bit row of the output layer (emb_row6,
// engine/cpm5mm.s, where each has its own). Both are Qwen3-4B's and Qwen3.5's.
        .ifdef  Q3_4B
        .equ    Q3TOK, 1
        .equ    EMB6, 1
        .endif
        .ifdef  Q35
        .equ    Q3TOK, 1
        .equ    EMB6, 1
        .endif

// --- .asmbin header (128 bytes) ---
        .equ    ASMBIN_MAGIC, 0x4c4d5341        // "ASML"
        .ifdef  LFM3                            // the image for LFM3-1.7B (D22):
        .ifdef  Q3_4B                           // (or for Qwen3-4B, D30: MiniCPM5's rows,
        .equ    ASMBIN_VERSION, 11              // the embedding the output layer and a
        .equ    ASMBIN_FLAGS, 1231              // head's two norms (1024), tools/qwen3_export.py)
        .else
        .ifdef  Q35                             // (or for Qwen3.5, D28: its recurrent
        .ifdef  Q35_MTP                         // layers besides, 5-bit and 8-bit rows
        .ifdef  Q35_Q8                          // (256), tools/q35_export.py; or with
        .equ    ASMBIN_VERSION, 14              // the head, D29: rows of floats, and
        .equ    ASMBIN_FLAGS, 3023              // a u32, the head's place in 64s (512);
        .else                                   // or both the head and, D32, every
        .equ    ASMBIN_VERSION, 10              // matrix 8-bit rows (2048), which is
        .equ    ASMBIN_FLAGS, 975               // version 14: another branch's file
        .endif                                  // has 13)
        .equ    HDR_OFF_HEAD, 120
        .else
        .ifdef  Q35_Q8                          // (or, D32: every matrix 8-bit rows
        .equ    ASMBIN_VERSION, 12              // (2048))
        .equ    ASMBIN_FLAGS, 2511
        .else
        .equ    ASMBIN_VERSION, 9
        .equ    ASMBIN_FLAGS, 463
        .endif
        .endif
        .equ    HDR_SSM, 112                    // two u32: those layers' value heads and
                                                // key heads
        .else
        .ifdef  CPM5                            // (or for MiniCPM5, D27: llama.cpp's
        .ifdef  NGRAM                           // arithmetic as well, the vendor's Q4_K
        .equ    ASMBIN_VERSION, 13              // and Q6_K rows, tools/cpm5_export.py;
        .else                                   // MiniCPM5-1B's, D33, has after them a
        .equ    ASMBIN_VERSION, 8               // table of likely next tokens, which is
        .endif                                  // version 13: engine/ngram.s)
        .equ    ASMBIN_FLAGS, 207
        .else
        .ifdef  LFM3_MTP                        // (or with our head after it, D31: a head
        .equ    ASMBIN_VERSION, 15              // of our own (2048), and a u32, its place
        .equ    ASMBIN_FLAGS, 2127              // in 64s. Version 15 has the head's
        .equ    HDR_OFF_HEAD, 120               // version 2, D36; 12 had its first)
        .else
        .equ    ASMBIN_VERSION, 7               // its own layers, 4-bit rows with a scale
        .equ    ASMBIN_FLAGS, 79                // per 32 (64), tools/lfm3_export.py
        .endif
        .endif
        .endif
        .endif
        .equ    HDR_OFF_ROT, 88                 // u64: the rotations, HDR_MAX_SEQ positions of
                                                // head_dim / 2 cosines and as many sines,
                                                // KIND_FULL's and then KIND_NEAR's
        .else
        .ifdef  Q4K                             // the image for Qwen3-1.7B (D17):
        .equ    ASMBIN_VERSION, 4               // layers of Q4_K rows, all seven matrices
        .equ    ASMBIN_FLAGS, 47                // the three below, Q4 layers (8), Q4_K (32)
        .equ    ASMBIN_MASK, 127
        .else
        .equ    ASMBIN_VERSION, 2
        .equ    ASMBIN_FLAGS, 7                 // tied embeddings, QK norm, fp16 scales
        .endif
        .endif
        .equ    ASMBIN_HEADER, 128
        .equ    HDR_MAGIC, 0
        .equ    HDR_VERSION, 4
        .equ    HDR_DIM, 8                      // eight u32: dim, hidden_dim, n_layers,
        .equ    HDR_MAX_SEQ, 36                 // n_heads, n_kv_heads, head_dim, vocab, max_seq
        .equ    HDR_RMS_EPS, 40                 // f32
        .equ    HDR_ROPE_THETA, 44              // f32
        .equ    HDR_EOS_1, 48
        .equ    HDR_EOS_2, 52
        .equ    HDR_HT_MASK, 56
        .equ    HDR_FLAGS, 60
        .equ    HDR_OFF_TOKENIZER, 64           // u64 from here on
        .equ    HDR_OFF_EMBED, 72
        .equ    HDR_OFF_LAYERS, 80
        .equ    HDR_LAYER_STRIDE, 88
        .equ    HDR_OFF_FINAL_NORM, 96
        .equ    HDR_FILE_SIZE, 104
        .equ    HDR_OFF_LM_HEAD, 112            // 0: the embedding is the output head (v8: the
                                                // embedding; HDR_OFF_EMBED has the output layer)
        .equ    HDR_Q4_MASK, 120                // u32, version 4: which matrices are Q4

// --- tokenizer section: four u64 offsets from the section start ---
        .equ    TOKH_B2T, 0                     // u32 token of each byte value
        .equ    TOKH_OFFSETS, 8                 // u32 start of each token's bytes, vocab + 1
        .equ    TOKH_BYTES, 16
        .equ    TOKH_HT, 24                     // merge table
        .ifdef  LFM3                            // .asmbin v6 has two more:
        .equ    TOKH_CLS, 32                    // each code point's class: a u16 page number
        .equ    CLS_PAGES, 0x2200               // per 256, then the pages, a byte each
        .equ    TOKH_VT, 40                     // u32 token of a whole piece, by the FNV-1a
        .equ    VT_MASK, 0x3ffff                // of its bytes; HT_EMPTY: none (v11: no
                                                // such table, and 0 here)
        .equ    C_OTHER, 0                      // the classes
        .equ    C_LETTER, 1
        .equ    C_NUMBER, 2
        .equ    C_WHITE, 3
        .equ    C_NEWLINE, 4                    // CR or LF
        .endif

// merge table: 2^19 entries of { u64 key, u32 merged, u32 rank }, open
// addressing, slot = (key * HT_MULT) >> HT_SHIFT, an empty entry has HT_EMPTY
        .equ    HT_KEY, 0
        .equ    HT_MERGED, 8
        .equ    HT_RANK, 12
        .equ    HT_EMPTY, 0xffffffff
        .equ    HT_SHIFT, 45
        .equ    HT_MASK, 0x7ffff
        .equ    HT_MULT, 0x9e3779b97f4a7c15

        .ifdef  Q35
// --- Qwen3.5: chat template tokens ---
        .equ    TOK_IM_START, 248045
        .equ    TOK_IM_END, 248046
        .equ    TOK_THINK_START, 248068
        .equ    TOK_THINK_END, 248069
        .equ    TOK_USER, 846
        .equ    TOK_ASSISTANT, 74455
        .equ    TOK_NL, 198
        .equ    TOK_NL2, 271
        .else
        .ifdef  MC5
// --- MiniCPM5: chat template tokens ---
        .equ    TOK_BOS, 0
        .equ    TOK_IM_START, 130072
        .equ    TOK_IM_END, 130073
        .equ    TOK_THINK_START, 8
        .equ    TOK_THINK_END, 9
        .equ    TOK_USER, 8448
        .equ    TOK_ASSISTANT, 130071
        .equ    TOK_NL, 220
        .equ    TOK_NL2, 130063
        .endif
        .ifdef  LFM3
        .ifndef CPM5
// --- LFM3: chat template tokens, and what the file does not say ---
        .equ    TOK_BOS, 124894
        .equ    TOK_IM_START, 124899
        .equ    TOK_IM_END, 124900
        .equ    TOK_THINK_START, 124901
        .equ    TOK_THINK_END, 124902
        .equ    TOK_USER, 5922
        .equ    TOK_ASSISTANT, 63514
        .equ    TOK_NL, 207
        .equ    KIND_CONV, 0                    // a layer's first word: a convolution,
        .equ    KIND_FULL, 1                    // attention over every position,
        .equ    KIND_NEAR, 2                    // or over the last WINDOW
        .equ    WINDOW, 256
        .equ    TAPS, 7                         // of the convolution, the newest last
        .endif
        .endif
        .ifndef TOK_BOS
// --- Qwen3 chat template tokens ---
        .equ    TOK_IM_START, 151644
        .equ    TOK_IM_END, 151645
        .equ    TOK_THINK_START, 151667
        .equ    TOK_THINK_END, 151668
        .equ    TOK_USER, 872
        .equ    TOK_ASSISTANT, 77091
        .equ    TOK_NL, 198
        .equ    TOK_NL2, 271
        .endif
        .endif

        .equ    MAX_TOKENS, 8192                // prompt and reply buffers
        .equ    BATCH, 48                        // prompt tokens taken through the layers together

// --- g_ctx: everything is a u64 unless noted ---
        .equ    CTX_DIM, 0                      // the eight header shape fields, in order
        .equ    CTX_HIDDEN, 8
        .equ    CTX_N_LAYERS, 16
        .equ    CTX_N_HEADS, 24
        .equ    CTX_N_KV_HEADS, 32
        .equ    CTX_HEAD_DIM, 40
        .equ    CTX_VOCAB, 48
        .equ    CTX_MAX_SEQ, 56
        .equ    CTX_Q_DIM, 64                   // n_heads * head_dim
        .equ    CTX_KV_DIM, 72                  // n_kv_heads * head_dim
        .equ    CTX_EOS_1, 80
        .equ    CTX_EOS_2, 88
        .equ    CTX_RMS_EPS, 96                 // f32
        .equ    CTX_ROPE_THETA, 100             // f32
        .equ    CTX_LAYER_STRIDE, 104
        // pointers into the model
        .equ    CTX_B2T, 112
        .equ    CTX_TOK_OFFS, 120
        .equ    CTX_TOK_BYTES, 128
        .equ    CTX_HT, 136
        .equ    CTX_EMB, 144
        .equ    CTX_LAYERS, 152
        .equ    CTX_FINAL_NORM, 160
        // buffers from the arena, in allocation order
        // The nine buffers of one token, CTX_X to CTX_UP. There are BATCH sets,
        // CTX_ROW bytes apart; these slots point into the set in hand.
        .equ    CTX_X, 168                      // residual stream [dim]
        .equ    CTX_XB, 176                     // normed input / projection output [dim]
        .equ    CTX_Q, 184                      // q [q_dim], then k and v [kv_dim] each,
        .equ    CTX_K, 192                      //   contiguous: one matmul fills all three
        .equ    CTX_V, 200
        .equ    CTX_ATT_OUT, 208                // [q_dim]
        .equ    CTX_ATT_SCR, 216                // scores [n_heads][max_seq]
        .equ    CTX_GATE, 224                   // gate, then up [hidden] each, contiguous
        .equ    CTX_UP, 232
        .equ    CTX_LOGITS, 240                 // [vocab]
        .equ    CTX_PROBS, 248                  // [vocab]
        .equ    CTX_INV_FREQ, 256               // f64 [head_dim / 2]
        .equ    CTX_COS, 264                    // [max_seq][head_dim / 2]
        .equ    CTX_SIN, 272
        .equ    CTX_PROMPT, 280                 // u32 [MAX_TOKENS]
        .equ    CTX_GEN, 288                    // u32 [MAX_TOKENS]
        .equ    CTX_HIST, 296                   // u32 [max_seq + 2]: the token fed at each position
        .equ    CTX_K_CACHE, 304                // [n_layers][n_kv_heads][max_seq][head_dim]
        .equ    CTX_V_CACHE, 312
        .equ    CTX_ROW, 320                    // bytes from one token's buffers (x to up) to the next's
        .ifdef  LFM3
        .equ    CTX_COS2, 328                   // KIND_NEAR's rotations; CTX_COS has KIND_FULL's:
        .equ    CTX_SIN2, 336                   // the file's (CTX_SIN, CTX_SIN2 and CTX_INV_FREQ unused)
        .equ    CTX_CLS, 344                    // the tokenizer's two further tables
        .equ    CTX_VT, 352
        .equ    CTX_RING, 360                   // [n_layers][RING][dim]: a convolution's inputs
        .equ    CTX_TOK_EMB, 360                // (MiniCPM5: the embedding's rows)
        .equ    CTX_WIN, 368                    // the positions the layer in hand attends to
        .equ    CTX_TURN_I, 376                 // the pass in hand: its first token's place in its
        .equ    CTX_TURN_N, 384                 // turn, and the turn's tokens; 0: each token alone
        .ifdef  Q35                             // Qwen3.5's recurrent layers (engine/q35.s):
        .equ    CTX_SSM_H, 392                  // their value heads, and key heads
        .equ    CTX_SSM_KH, 400
        .equ    CTX_CHAN, 408                   // the convolution's channels, 128 (2 KH + H)
        .equ    CTX_VDIM, 416                   // the values' width, 128 H
        .equ    CTX_RLN, 424                    // how many of the layers they are
        .equ    CTX_STATE, 432                  // [2][layer][value head][128][128]
        .equ    CTX_SRING, 440                  // [layer][8][channels]: the convolution's inputs
        .equ    CTX_CSAVE, 448                  // [layer][3][channels]: those before the turn
        .equ    CTX_S, 456                      // bit 0: the state's buffer where the turn began;
                                                // bit 8: the last pass was a decoded token's
        .equ    CTX_S_POS0, 464                 // the last pass: its first position,
        .equ    CTX_S_N, 472                    // and its rows
        .equ    CTX_S_TPOS, 480                 // the turn's first position
        .ifdef  Q35_MTP                         // the head (D29):
        .equ    CTX_HEAD, 488                   // its part of the file
        .equ    CTX_HP, 496                     // [2][dim]: the stream after the final norm at the
                                                // position before the next token's, and the same
                                                // where the turn began
        .equ    CTX_LOG0, 504                   // the logits of a decoded token's pass's first row:
                                                // [GUESSES + 1] of ([dim] a row's stream, [vocab])
        .equ    CTX_GLIST, 512                  // u32 [vocab - GUESS_ROWS]: the rows past the first
        .equ    CTX_GN, 520                     // GUESS_ROWS that a guess is read from too, how many,
        .equ    CTX_GMASK, 528                  // and the scripts they are of, a bit each
        .equ    CTX_SV, 536                     // [layer][KEEP - 1]: what a state takes of a guess
        .equ    CTX_SSCR, 544                   // [value head]: a core's own state for its guesses
        .equ    CTX_SIZE, 560
        .equ    GUESSES, 3                      // tokens the head guesses after a decoded one, at
        .equ    KEEP, GUESSES + 1               // most; a pass's rows are the token and its guesses,
                                                // and so many rows' states are kept
        .equ    GUESS_ROWS, 32000               // a guess is the largest of the output layer's first
                                                // rows, so many
        .ifndef Q35_Q8                          // (the file of 8-bit rows: a listed row a call)
        .ifndef Q35_4B                          // (the 4B's: its 656 bytes buy too little, docs/RPI5.md, 24 Dec 2026)
        .equ    GUESS_AHEAD, 2                  // a listed row's bytes are asked for while the row
                                                // so many before it in the list is read, where
                                                // that is not the row so many before it in the file
        .endif
        .endif
        .else
        .equ    CTX_SV, 488
        .equ    CTX_SSCR, 496
        .equ    CTX_SIZE, 512
        .equ    KEEP, 3                         // a pass's rows at most: a token and two guesses
        .endif
        .else
        .ifdef  CPM5
        .equ    CTX_SIZE, 392
        .else                                   // LFM3's convolutions (engine/lfm3.s):
        .equ    CTX_RMAP, 392                   // a byte each: the places of the TAPS - 1 positions
        .equ    CTX_TPOS, 416                   // before the turn, then of the turn's RING; and
        .ifdef  LFM3_MTP                        // the turn's first position
        .equ    CTX_HEAD, 424                   // our head (D31, D36): its vectors in the file,
                                                // after its list of tokens
        .equ    CTX_HP, 432                     // [dim]: the stream after the final norm that the
                                                // last logits were of
        .equ    CTX_TAPS, 440                   // [BATCH][2][dim]: each row's stream after layers
                                                // TAP_A and TAP_B, of the last pass that logits
                                                // were wanted of
        .equ    CTX_HK, 448                     // what a guess is read from (HK_ below)
        .equ    CTX_HTAP, 456                   // the two of CTX_TAPS for the row the last logits
                                                // were of
        .ifdef  OUTN
        .equ    CTX_LOG0, 464                   // [OUT_ROWS][vocab]: the logits of each row of a
                                                // decoded token's pass; CTX_LOGITS is one of them
        .equ    CTX_OUTN, 472                   // how many of the last pass's rows have had the
                                                // output layer's first stage (outs, engine/lfm3.s)
        .equ    CTX_SIZE, 480
        .else
        .equ    CTX_SIZE, 464
        .endif
        .equ    GUESSES, 3                      // tokens the head guesses after a decoded one, at
        .equ    KEEP, GUESSES + 1               // most; a pass's rows are the token and its guesses
        .ifdef  OUTN
        .equ    OUT_ROWS, KEEP                  // the rows that have that stage together
        .endif
        .equ    HEAD_ROWS, 32768                // the tokens the file lists, which the head's narrow
        .equ    HEAD_RANK, 256                  // table scores, a row of so many weights each
        .equ    HEAD_KEPT, 64                   // of them the rows of the output layer a guess reads:
                                                // the ones scored highest
        .equ    HEAD_SLOTS, HEAD_KEPT + 2       // and the copy candidate's, and "none of the listed"
        .equ    HEAD_FFN, 2560                  // the feed-forward width of the head's block
        .equ    HEAD_MID, 1024                  // the width of a later guess's two matrices
        .equ    TAP_A, 18                       // the layers whose streams the head takes
        .equ    TAP_B, 22
        .equ    RUN_MAX, 8                      // the longest run the copy candidate's scan counts
        .equ    SHARE_FIRST, 30                 // a guess is sent where its share of the softmax over
        .equ    SHARE_NEXT, 10                  // what was read is so many hundredths: a pass's
                                                // first, and those after it
        .equ    HK_TOK, 8                       // CTX_HK: u32 how many were read; from here their
        .equ    HK_VAL, HK_TOK + HEAD_SLOTS * 4 // tokens, a u32 each (-1: none of the listed); from
        .equ    HK_SIZE, HK_VAL + HEAD_SLOTS * 4        // here their logits
        .equ    HV_CNORM, 2                     // the head's vectors [dim], counted from CTX_HEAD:
        .equ    HV_TAP, 9                       // enorm, hnorm, a candidate's norm for each of the 7
        .equ    HV_LAST, 11                     // classes of a run's length, the two layers'
        .equ    HV_OTHER, 12                    // streams' norms, the head's last norm, "none of
        .equ    HV_CGATE, 13                    // the listed", a candidate's gate for each class;
        .equ    HV_BIAS, 20                     // then 7 floats, its bias for each
        .equ    HD_POST, 9                      // a later guess's: enorm, hnorm, the 7, and the
        .equ    HD_END, 10                      // norm of what it adds
        .else
        .equ    CTX_SIZE, 424                   // the turn's first position
        .endif
        .endif
        .endif
        .else
        .equ    CTX_SIZE, 328
        .endif
