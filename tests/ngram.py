#!/usr/bin/env python3
"""MiniCPM5-1B's table of likely next tokens (engine/ngram.s; docs/DESIGN.md,
D33) against a model of it written here.

A guess is only a token to try: the replies' tokens are held by the
recordings (tests/parity.py, tests/lfm3_record.py), with the guesses taken.
This holds what those cannot see, that the image looks up what the table
says: a table that was never found, or a search that missed, would pass them
all and only be slow.

--driver   ngram_guess through tests/kt.s (op 57) on the tree's table and on
           small ones: every entry's context, contexts that are in it only by
           their last two tokens or their last, ones a token off an entry,
           random ones, and a conversation's first two tokens; the answer and
           what is written have to be this model's. With --model, the model's
           file as well: its version, where its header says the table is and
           where the image looks for it (behind the embedding), and that the
           bytes there are the table's.
--guesses  tests/run.s decodes as generate (kernel.s) does and says how many
           guesses its passes took and how many were the token that came. For
           each recorded prompt and for the turns of three recorded
           conversations those two numbers have to be the ones the model
           here counts, from the repeats rule and the table, and the reply's
           tokens the recorded ones. A later turn's history goes in as the
           recording's last call has it, a prompt in batches and a reply a
           token at a time (tests/run.s): as one prompt it is not the
           arithmetic the conversation had, and the reply is another.

Usage: ngram.py --table tools/ngram/cpm5-1b.tsv --driver build/test-cpm5-1b/kt [--model FILE] [--run PREFIX]
       ngram.py --table tools/ngram/cpm5-1b.tsv --guesses build/test-cpm5-1b/run --model FILE [--run PREFIX]
"""
import argparse
import json
import os
import random
import re
import shlex
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VOCAB, BITS, ORDER = 130560, 17, 3
A, B = 0xAAAAAAAA, 0xBBBBBBBB                   # what the guesses' places hold before a question


def read(path):
    """The table's text: {context: (first, second)}."""
    t = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        f = line.split("\t")
        t[tuple(int(x) for x in f[0].split())] = tuple(0 if x == "-" else int(x) for x in f[1:3])
    return t


def key(c):
    return len(c) << 60 | sum(t << BITS * (len(c) - 1 - i) for i, t in enumerate(c))


def pack(t):
    """The table as the file has it."""
    return struct.pack("<I12x", len(t)) + b"".join(struct.pack("<QII", key(c), *t[c]) for c in sorted(t, key=key))


def guess(t, last, have):
    """What ngram_guess says of the last three tokens, when there are have of them: the guesses, the second 0
    where there is one, or None. The longest context in the table answers, and one whose guesses are 0 says
    there is none."""
    if have < ORDER:
        return None
    for n in range(ORDER, 0, -1):
        g = t.get(tuple(last[ORDER - n:]))
        if g:
            return g if g[0] else None
    return None


def ask(t, questions):
    """A record for tests/kt.s and the bytes it has to answer with."""
    q = b"".join(struct.pack("<Q5I4x", have, *last, A, B) for last, have in questions)
    want = b""
    for last, have in questions:
        g = guess(t, last, have)
        want += struct.pack("<Q5I4x", (2 if g[1] else 1) if g else 0, *last, *(g or (A, B)))
    table = pack(t)
    blob = table + b"\0" * (-len(table) % 64)
    total = 128 + len(blob) + len(q) + (-len(q) % 64)
    rec = struct.pack("<4Q12Q", 57, total, 128 + len(blob), len(q), 128, len(questions), *[0] * 10) + blob + q
    return rec + b"\0" * (total - len(rec)), want


def questions_for(t, rng):
    """Contexts that say something of a table: see the module's text."""
    qs = []
    toks = sorted({x for c in t for x in c}) or [1]
    for c in t:
        for fill in (VOCAB - 1, 0, rng.choice(toks)):
            qs.append(((fill,) * (ORDER - len(c)) + c, 3 + rng.randrange(3000)))
        last = ((VOCAB - 1,) * ORDER + c)[-ORDER:]
        for d in (-1, 1):
            for i in range(ORDER):
                x = list(last)
                x[i] = (x[i] + d) % VOCAB
                qs.append((tuple(x), ORDER))
        for have in (0, 1, 2):
            qs.append((last, have))
    for _ in range(max(2000, 2 * len(t))):
        qs.append((tuple(rng.choice(toks) if rng.random() < 0.7 else rng.randrange(VOCAB) for _ in range(ORDER)), 3 + rng.randrange(50)))
    return qs


def driver(args, t):
    rng = random.Random(33)
    cases = [("the tree's table, %d entries" % len(t), t, questions_for(t, rng))]
    for n in (0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 33, 100):     # small ones: a search's ends
        s = {}
        while len(s) < n:
            c = tuple(rng.randrange(40) * 3001 % VOCAB for _ in range(rng.randint(1, ORDER)))
            s[c] = rng.choice(((rng.randrange(1, VOCAB), rng.randrange(1, VOCAB)), (rng.randrange(1, VOCAB), 0), (0, 0)))
        qs = questions_for(s, rng)
        if n <= 9:                              # and every context of a few tokens
            few = sorted({x for c in s for x in c} | {0, VOCAB - 1})[:7]
            qs += [((a, b, c), 3) for a in few for b in few for c in few]
        cases.append(("a table of %d" % n, s, qs))
    bad = 0
    for name, table, qs in cases:
        total, wrong = 0, 0
        for i in range(0, len(qs), 4000):
            rec, want = ask(table, qs[i:i + 4000])
            r = subprocess.run(shlex.split(args.run) + [os.path.abspath(args.driver)], input=rec, capture_output=True)
            if r.returncode:
                sys.exit(f"driver exit status {r.returncode}")
            total += len(qs[i:i + 4000])
            wrong += sum(r.stdout[j:j + 32] != want[j:j + 32] for j in range(0, len(want), 32))
        hits = [guess(table, last, have) for last, have in qs]
        hits = "%d with two guesses and %d with one" % (sum(1 for g in hits if g and g[1]), sum(1 for g in hits if g and not g[1]))
        bad += wrong
        print(f"  {'FAIL' if wrong else 'ok  '}  {name}: {total} contexts, {hits}"
              + (f", {wrong} not the model's" if wrong else ", every answer the model's"))
    if args.model:
        with open(args.model, "rb") as f:
            h = f.read(128)
            version, dim, vocab = struct.unpack_from("<I", h, 4)[0], struct.unpack_from("<I", h, 8)[0], struct.unpack_from("<I", h, 32)[0]
            emb, size = struct.unpack_from("<Q", h, 112)[0], struct.unpack_from("<Q", h, 104)[0]
            place, n = struct.unpack_from("<II", h, 120)
            want = pack(t)
            f.seek(place * 64)
            got = f.read(len(want))
        behind = emb + vocab * (dim // 256) * 144
        why = [w for w, ok in (("its version is %d, not 13" % version, version == 13),
                               ("it is not where the embedding ends", place * 64 == behind),
                               ("its entries are %d" % n, n == len(t)),
                               ("the file does not end with it", size == (place * 64 + len(want) + 63) // 64 * 64),
                               ("its bytes are not the table's", got == want)) if not ok]
        bad += len(why)
        print(f"  {'FAIL' if why else 'ok  '}  the model's file: " + ("; ".join(why) if why else
              f"version 13, the table behind the embedding at {place * 64}, {n} entries, {len(want)} bytes, every one the text's"))
    return 1 if bad else 0


def decode(t, h, gen, cut):
    """generate's decode loop (kernel.s): the guesses its passes take over a reply, and how many are right."""
    pos, end, made, right = len(h), 0, 0, 0
    h = h + [None] * (len(gen) + 3)
    for j, tok in enumerate(gen):
        if cut and j == len(gen) - 1:
            break
        if pos <= end and h[pos] == tok:
            right += 1
        else:
            h[pos] = tok
            rows = 1
            for q in range(pos - 1, 0, -1):
                if h[q] == tok and h[q - 1] == h[pos - 1]:
                    h[pos + 1] = h[q + 1]
                    h[pos + 2] = h[q + 2]
                    rows = 3
                    break
            else:
                g = guess(t, h[pos - 2:pos + 1], pos + 1)
                if g:
                    h[pos + 1], h[pos + 2] = g
                    rows = 3 if g[1] else 2
            end = pos + rows - 1
            made += rows - 1
        pos += 1
    return made, right


def guesses(args, t):
    ints = lambda s: [int(x) for x in s.replace("\n", ",").split(",") if x.strip()]
    E = os.path.join(HERE, "expected", "cpm5-1b")
    jobs = []
    for p in json.load(open(os.path.join(E, "parity", "MANIFEST.json")))["prompts"]:
        a = ints(open(os.path.join(E, "parity", p["name"] + ".prompt_tok")).read())
        g = ints(open(os.path.join(E, "parity", p["name"] + ".gen_tok")).read())
        jobs.append((p["name"], ",".join(map(str, a)), g, p["max_tokens"]))
    for c in json.load(open(os.path.join(E, "chat", "MANIFEST.json")))["chats"]:
        if c["ctx"] or c["name"] not in ("edit", "email", "maths"):
            continue
        lines = [ints(x) for x in open(os.path.join(E, "chat", c["name"] + ".tok")).read().split("\n") if x.strip()]
        parts = c["last_call"].split("/")       # a prompt, the reply and its end, a prompt, ...
        for i in range(0, len(parts), 2):
            jobs.append(("%s, turn %d" % (c["name"], i // 2 + 1), "/".join(parts[:i + 1]), lines[i + 1], c["max_tokens"]))
    bad = 0
    for name, call, g, limit in jobs:
        h = ints(call.replace("/", ","))
        want = decode(t, h, g, len(g) >= limit)
        bare = decode({}, h, g, len(g) >= limit)
        r = subprocess.run(shlex.split(args.run) + [os.path.abspath(args.guesses), args.model, "4", str(limit), "3", call], capture_output=True)
        err = r.stderr.decode(errors="replace")
        m = re.search(r"GUESSES:(\d+),(\d+)", err)
        mg = re.search(r"GEN_TOKENS:([0-9,]*)", err)
        got = (int(m.group(1)), int(m.group(2))) if m else None
        same = mg and ints(mg.group(1)) == g
        ok = not r.returncode and got == want and same
        bad += not ok
        print(f"  {'ok  ' if ok else 'FAIL'}  {name:18s} {len(g):4d} tokens, {want[0]:4d} guesses and {want[1]:4d} the token that came "
              f"({bare[0]} and {bare[1]} by repeats alone)" + ("" if ok else f": the engine {got}" + ("" if same else ", and other tokens")))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--driver")
    ap.add_argument("--guesses")
    ap.add_argument("--model")
    ap.add_argument("--run", default="", help="command prefix, e.g. qemu-aarch64 -cpu cortex-a76")
    args = ap.parse_args()
    t = read(args.table)
    if any(not 1 <= len(c) <= ORDER or max(c + g) >= VOCAB or g[1] and not g[0] for c, g in t.items()):
        sys.exit("the table has a context that is not one to three tokens, a token the model has not, or a second guess without a first")
    bad = 0
    if args.driver:
        bad |= driver(args, t)
    if args.guesses:
        bad |= guesses(args, t)
    sys.exit(bad)


if __name__ == "__main__":
    main()
