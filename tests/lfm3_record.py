#!/usr/bin/env python3
"""Record LFM3's expected tokens, and hold them to the reference (test-time only).

LFM3 has no oracle whose arithmetic the engine repeats to the bit (docs/
DESIGN.md, D22). Its recordings are the engine's own, from the plain way
through it: tests/run.s given a conversation's token ids, a token at a time,
no batches and no guesses. `make MODEL=lfm3 test` and test-qemu hold the
batches, the guesses and the image's conversations to that, token for token.

What holds the engine's arithmetic is tests/lfm3_ref.py, a NumPy model of it,
itself checked against llama.cpp on the vendor's file. It adds its floats in
another order, so it cannot give the same token where two logits tie to that
rounding. --check gives it every recorded conversation, the engine's tokens
fed in, and takes its logits where the engine picked: the engine's pick has
to be within --margin of the reference's largest. The count of picks that
are not the reference's first, and the furthest one, go in the manifests.

Under tests/expected/lfm3/parity/ and chat/, the files tests/record_refs.py
writes for the other models, for the same prompts and conversations. A
conversation follows generate in kernel.s: a later turn's prompt goes without
the first token, a reply ends at the model's end of turn, at max_tokens or
at the context's end, and a turn is closed with <|im_end|> and a newline.

Usage: lfm3_record.py --run build/test-lfm3/run --model models/lfm3-1.7b-q4_0.asmbin
                      [--check [--jobs 6] [--margin 0.5]]
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from record_refs import CHATS, PROMPTS, THREADS, sha256

OUT = os.path.join(HERE, "expected", "lfm3")
IM_END, NL = 124900, 207
CONTEXT = 2048                                  # tests/run.s's, and the image's default


def run(args, threads, n, think, prompt):
    """tests/run.s: (reply bytes, prompt ids, generated ids). think 2: prompt is ids."""
    text = ",".join(map(str, prompt)) if think == 2 else prompt
    r = subprocess.run([args.run, args.model, str(threads), str(n), str(int(think)), text], capture_output=True, check=True)
    tok = [[int(x) for x in m.split(",") if x] for m in re.findall(r"(?:PROMPT|GEN)_TOKENS:([0-9,]*)", r.stderr.decode())]
    return r.stdout, tok[0], tok[1]


def talk(args, lines, n, think, ctx):
    """A conversation as generate (kernel.s) holds it. Returns the turns' (prompt ids,
    generated ids) and, for --check, its stretches: [ids fed from position 0, the places
    in them a pick was made from, the picks]."""
    ctx = ctx or CONTEXT
    fed, turns, parts = [], [], []
    for line in lines:
        prompt = run(args, 1, 1, think, line)[1]
        if fed and len(fed) + len(prompt) + 64 >= ctx:
            fed = []                            # no room: the conversation starts over
        if fed:
            prompt = prompt[1:]
        else:
            parts.append([fed, [], []])
        prompt = prompt[:ctx]
        fed += prompt
        gen = run(args, 4, n, 2, fed)[2]
        room = ctx - len(fed) + 1               # the token after which the context is full
        full = len(gen) >= room
        gen = gen[:room] if full else gen
        parts[-1][1] += range(len(fed) - 1, len(fed) - 1 + len(gen))
        parts[-1][2] += gen
        ended = not full and len(gen) < n
        if ended:                               # the pick that ended it is one too
            parts[-1][1].append(len(fed) + len(gen) - 1)
            parts[-1][2].append(IM_END)
        fed += gen[:-1] if full else gen
        if len(fed) + 2 <= ctx:
            fed += [IM_END, NL]
        turns.append((prompt, gen))
    return turns, parts


def check(job):
    """One stretch through the reference: (picks, those not its first, the furthest behind)."""
    model, ids, places, picks = job
    import numpy as np
    import lfm3_ref
    m = lfm3_ref.Model(model)
    want = dict(zip(places, picks))
    n = behind = 0
    worst = 0.0
    for pos, t in enumerate(ids[:max(places) + 1]):
        lg = m.forward(t, pos, pos in want)
        if pos in want:
            gap = float(lg.max() - lg[want[pos]])
            n, behind, worst = n + 1, behind + (gap > 0), max(worst, gap)
    return n, behind, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--check", action="store_true", help="hold the recordings to tests/lfm3_ref.py (slow)")
    ap.add_argument("--jobs", type=int, default=6, help="reference models at once, 8 GB each")
    ap.add_argument("--margin", type=float, default=0.5)
    args = ap.parse_args()
    base = {"sampling": "greedy (temp 0)", "threads_checked": list(THREADS), "model_sha256": sha256(args.model),
            "recorded_from": "tests/run.s, token ids a token at a time (tests/lfm3_record.py)"}
    jobs = []                                   # (what, stretch)

    there = os.path.join(OUT, "parity")
    os.makedirs(there, exist_ok=True)
    entries = []
    for name, prompt, n, think in PROMPTS:
        runs = [run(args, t, n, think, prompt) for t in THREADS]
        text, ptok, gtok = runs[0]
        if any(r != runs[0] for r in runs[1:]):
            sys.exit(f"{name}: output differs between thread counts {THREADS}")
        if run(args, 4, n, 2, ptok) != runs[0]:
            sys.exit(f"{name}: a token at a time gives another reply than batches")
        open(os.path.join(there, name + ".txt"), "wb").write(text)
        for ext, val in ((".prompt_tok", ptok), (".gen_tok", gtok)):
            open(os.path.join(there, name + ext), "w").write(",".join(map(str, val)) + "\n")
        entries.append({"name": name, "prompt": prompt, "max_tokens": n, "think": think, "prompt_tokens": len(ptok),
                        "gen_tokens": len(gtok), "text_sha256": hashlib.sha256(text).hexdigest()})
        ended = len(gtok) < n
        jobs.append((entries[-1], [ptok + gtok, list(range(len(ptok) - 1, len(ptok) - 1 + len(gtok) + ended)),
                                   gtok + [IM_END] * ended]))
        print(f"  {name:16s} prompt_tok={len(ptok):3d} gen_tok={len(gtok):3d} bytes={len(text)}", flush=True)
    parity = dict(base, prompts=entries)

    there = os.path.join(OUT, "chat")
    os.makedirs(there, exist_ok=True)
    entries, lines = [], None
    for name, said, n, think, ctx in CHATS:
        lines = said or lines
        turns, parts = talk(args, lines, n, think, ctx)
        with open(os.path.join(there, name + ".tok"), "w") as f:
            for turn in turns:
                f.write("".join(",".join(map(str, ids)) + "\n" for ids in turn))
        gen = sum(len(g) for _, g in turns)
        entries.append({"name": name, "lines": lines, "max_tokens": n, "think": think, "ctx": ctx, "gen_tokens": gen})
        jobs += [(entries[-1], part) for part in parts]
        print(f"  {name:16s} turns={len(lines)} gen_tok={gen:4d} positions={sum(len(p[0]) for p in parts)}", flush=True)
    chat = dict(base, chats=entries)

    failed = False
    if args.check:
        import lfm3_ref
        m = lfm3_ref.Model(args.model)
        for name, prompt, n, think in PROMPTS:  # the tokenizer, which is exact
            if m.chat(prompt.encode(), think) != [int(x) for x in open(os.path.join(OUT, "parity", name + ".prompt_tok")).read().split(",")]:
                sys.exit(f"{name}: the reference's prompt tokens are not the engine's")
        del m
        order = sorted(range(len(jobs)), key=lambda i: -len(jobs[i][1][0]))
        with ProcessPoolExecutor(args.jobs) as pool:
            got = dict(zip(order, pool.map(check, [(args.model, *jobs[i][1]) for i in order])))
        for i, (entry, _) in enumerate(jobs):
            n, behind, worst = got[i]
            r = entry.setdefault("reference", {"picks": 0, "not_its_first": 0, "furthest_behind": 0.0})
            r["picks"] += n
            r["not_its_first"] += behind
            r["furthest_behind"] = round(max(r["furthest_behind"], worst), 4)
        for entry in parity["prompts"] + chat["chats"]:
            r = entry["reference"]
            bad = r["furthest_behind"] > args.margin
            failed |= bad
            print(f"  {'FAIL' if bad else 'ok  '}  {entry['name']:16s} {r['picks']:4d} picks, {r['not_its_first']} not the "
                  f"reference's first, the furthest {r['furthest_behind']:.4f} behind it")
        for m in (parity, chat):
            m["reference"] = f"tests/lfm3_ref.py, the engine's tokens fed in: every pick within {args.margin} of its largest logit"
    for where, m in (("parity", parity), ("chat", chat)):
        with open(os.path.join(OUT, where, "MANIFEST.json"), "w") as f:
            json.dump(m, f, indent=2, ensure_ascii=False)
            f.write("\n")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
