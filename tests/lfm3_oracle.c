/* tests/lfm3_oracle.c -- LFM3's oracle, and MiniCPM5's: llama.cpp's greedy reply to a
   conversation given as token ids, with tests/run.s's command line and output
   (test-time only; tests/lfm3_record.py builds it against a llama.cpp
   checkout and records from it).

       lfm3_oracle MODEL.gguf THREADS MAX_TOKENS THINK IDS

   IDS and THINK 2 or 3 are tests/run.s's: ids with commas, a slash starting
   a new part, the parts in turn one call for all of it (a prompt) and a call
   a token; THINK 3 starts with a prompt. A reply's tokens go a call each.
   The reply's bytes and a newline on stdout; on stderr PROMPT_TOKENS,
   GEN_TOKENS and LOGITS as tests/run.s writes them.

   With THINK 0, IDS is text: its ids on stderr as llama.cpp's tokenizer
   gives them, nothing added and no tag read, and nothing else is done.

   The context is llama.cpp's defaults but for its size and the batch's, both
   2,048 (the image's default context); a call is split into 512s by
   llama.cpp itself. THREADS must be 4 for the recordings: from position 256
   a single token's attention is summed in as many parts as there are threads
   (docs/DESIGN.md, D26). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llama.h"

#define CONTEXT 2048

static void quiet(enum ggml_log_level l, const char *t, void *u) { (void) l; (void) t; (void) u; }

static uint32_t sums[2 * CONTEXT + 2];
static int nsums;

static void note(struct llama_context *c, int nv) {
    const float *x = llama_get_logits_ith(c, -1);
    uint32_t a = 0, b = 0, w;
    for (int i = 0; i < nv; i++) { memcpy(&w, x + i, 4); a += w; b += a; }
    sums[nsums++] = b;
}

static void list(const char *what, const int32_t *v, int n) {
    fprintf(stderr, "%s", what);
    for (int i = 0; i < n; i++) fprintf(stderr, "%s%u", i ? "," : "", (unsigned) v[i]);
    fprintf(stderr, "\n");
}

int main(int argc, char **argv) {
    if (argc != 6) return 2;
    static llama_token p[CONTEXT + 1], g[CONTEXT + 1];
    static int end[CONTEXT + 1];
    int np = 0, nparts = 0, nt = atoi(argv[2]), max = atoi(argv[3]), think = atoi(argv[4]);
    for (const char *s = argv[5]; think && np < CONTEXT; ) {
        p[np++] = (llama_token) strtol(s, (char **) &s, 10);
        if (*s != ',') end[nparts++] = np;
        if (!*s) break;
        s++;
    }
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.vocab_only = !think;
    struct llama_model *m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 1;
    const struct llama_vocab *v = llama_model_get_vocab(m);
    if (!think) {
        np = llama_tokenize(v, argv[5], (int) strlen(argv[5]), p, CONTEXT, false, false);
        if (np < 0) return 1;
        list("PROMPT_TOKENS:", p, np);
        return 0;
    }
    llama_token im_end;
    if (llama_tokenize(v, "<|im_end|>", 10, &im_end, 1, false, true) != 1) return 1;
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = CONTEXT; cp.n_batch = CONTEXT; cp.n_threads = nt; cp.n_threads_batch = nt; cp.no_perf = 1;
    struct llama_context *c = llama_init_from_model(m, cp);
    if (!c) return 1;
    int nv = llama_vocab_n_tokens(v), pos = 0, ng = 0;
    for (int part = 0; part < nparts; part++) {
        if ((part + think) & 1) {
            if (llama_decode(c, llama_batch_get_one(p + pos, end[part] - pos))) return 1;
            pos = end[part];
            note(c, nv);
        } else for (; pos < end[part]; pos++) {
            if (llama_decode(c, llama_batch_get_one(p + pos, 1))) return 1;
            note(c, nv);
        }
    }
    for (;;) {
        const float *l = llama_get_logits_ith(c, -1);
        int best = 0;
        for (int i = 1; i < nv; i++) if (l[i] > l[best]) best = i;
        if (ng >= max || best == im_end || llama_vocab_is_eog(v, best)) break;
        g[ng++] = best;
        if (ng >= max || pos >= CONTEXT) break;
        if (llama_decode(c, llama_batch_get_one(g + ng - 1, 1))) return 1;
        pos++;
        note(c, nv);
    }
    for (int i = 0; i < ng; i++) {
        char piece[256];
        int n = llama_token_to_piece(v, g[i], piece, sizeof piece, 0, true);
        if (n < 0) return 1;
        fwrite(piece, 1, n, stdout);
    }
    putchar('\n');
    list("PROMPT_TOKENS:", p, np);
    list("GEN_TOKENS:", g, ng);
    list("LOGITS:", (const int32_t *) sums, nsums);
    return 0;
}
