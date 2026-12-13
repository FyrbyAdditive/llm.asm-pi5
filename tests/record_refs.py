#!/usr/bin/env python3
"""Record the parity references from the oracle engine (test-time only).

Runs the reference Linux engine (exact build) on upstream's five parity
prompts (scripts/verify_os.py) at 1 and 4 threads, requires both runs to be
byte-identical, and writes per prompt under tests/expected/parity/:

    <name>.txt          generated text, raw stdout bytes
    <name>.prompt_tok   prompt token ids, comma-separated
    <name>.gen_tok      generated token ids, comma-separated
    MANIFEST.json       prompts, settings, model and oracle hashes

Then the same engine's --chat on a few conversations of our own, where each
reply repeats much of what was said before (the image's decode guesses from
that; see generate in kernel.s). Under tests/expected/chat/:

    <name>.tok          two lines a turn: prompt token ids, generated ones
    MANIFEST.json       the conversations and their settings

Usage: record_refs.py --oracle build/oracle/a64/exact/asm-llm
                      --model models/qwen3-0.6b-q8_0.asmbin
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

# name, prompt, max_tokens, think  -- upstream scripts/verify_os.py
PROMPTS = [
    ("phase1-cache-64", "Explain the difference between L1, L2, and L3 CPU caches and why cache locality matters.", 64, False),
    ("en-concise-64", "Explain how a CPU cache works in 3 concise sentences.", 64, False),
    ("ru-utf8-64", "Объясни в двух предложениях, как работает стек вызовов в процессоре.", 64, False),
    ("logic-math-96", "If Alice has 3 apples and Bob gives her 4 more, then she eats 2, how many apples does Alice have?", 96, False),
    ("think-mode-192", "What is 17 * 23?", 192, True),
]
THREADS = (1, 4)

PARA = ("me and my freind goes to the market yesterday and we buyed three apple, two bread and a bottle of milks, "
        "but when we come home we realise that we forget the eggs so we must to go back again.")
# name, lines, max_tokens, think, context length (0: the model's)
CHATS = [
    ("edit", ["Fix the grammar of this paragraph: " + PARA, "Make it more formal.", "Shorten it to one sentence.",
              "Now write the original corrected paragraph again, but in the future tense."], 300, False, 0),
    ("email", ["Write a short email asking my landlord to fix a leaking tap.", "Make it firmer but still polite.",
               "Add that I am available on weekday mornings.", "Give me a one-line subject for it."], 300, False, 0),
    ("maths", ["A train leaves at 9:15 and arrives at 11:40. How long is the journey?",
               "If it travels 180 km in that time, what is its average speed?",
               "At that speed, how long would 300 km take?", "Check your three answers and list them."], 300, False, 0),
    ("maths-think", None, 400, True, 0),            # the same lines
    # These two end at the context's end with guesses in hand. Rows taken past it change a token of theirs.
    ("trip-full", ["Plan a 3-day trip to Lisbon for me."], 300, False, 140),
    ("hash-full", ["Explain how a hash table works."], 300, False, 128),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def run(oracle, model, prompt, n, think, threads):
    cmd = [oracle, "-m", model, "-p", prompt, "-n", str(n), "-t", str(threads), "--print-tokens"]
    if think:
        cmd.append("--think")
    r = subprocess.run(cmd, capture_output=True, check=True)
    err = r.stderr.decode()
    ptok = re.search(r"PROMPT_TOKENS:([0-9,]+)", err).group(1)
    gtok = re.search(r"GEN_TOKENS:([0-9,]+)", err).group(1)
    return r.stdout, ptok, gtok


def chat(oracle, model, lines, n, think, ctx, threads):
    cmd = [oracle, "-m", model, "--chat", "-n", str(n), "-t", str(threads), "--print-tokens"]
    cmd += ["--think"] if think else []
    cmd += ["-c", str(ctx)] if ctx else []
    r = subprocess.run(cmd, input=("\n".join(lines) + "\n").encode(), capture_output=True, check=True)
    toks = re.findall(r"(?:PROMPT|GEN)_TOKENS:([0-9,]*)", r.stderr.decode())
    if len(toks) != 2 * len(lines):
        sys.exit(f"chat: {len(toks)} token lines for {len(lines)} turns")
    return toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "expected", "parity"))
    ap.add_argument("--oracle-rev", default="", help="git revision of the oracle's source")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    entries = []
    for name, prompt, n, think in PROMPTS:
        runs = [run(args.oracle, args.model, prompt, n, think, t) for t in THREADS]
        if any(r != runs[0] for r in runs[1:]):
            sys.exit(f"{name}: output differs between thread counts {THREADS}")
        text, ptok, gtok = runs[0]
        with open(os.path.join(args.out, name + ".txt"), "wb") as f:
            f.write(text)
        for ext, val in ((".prompt_tok", ptok), (".gen_tok", gtok)):
            with open(os.path.join(args.out, name + ext), "w") as f:
                f.write(val + "\n")
        entries.append({"name": name, "prompt": prompt, "max_tokens": n, "think": think,
                        "prompt_tokens": ptok.count(",") + 1, "gen_tokens": gtok.count(",") + 1,
                        "text_sha256": hashlib.sha256(text).hexdigest()})
        print(f"  {name:16s} prompt_tok={entries[-1]['prompt_tokens']:3d} "
              f"gen_tok={entries[-1]['gen_tokens']:3d} bytes={len(text)}")

    manifest = {"sampling": "greedy (temp 0)", "threads_checked": list(THREADS),
                "model_sha256": sha256(args.model), "oracle_sha256": sha256(args.oracle),
                "oracle_rev": args.oracle_rev, "prompts": entries}
    with open(os.path.join(args.out, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")

    out = os.path.join(os.path.dirname(args.out.rstrip("/")), "chat")
    os.makedirs(out, exist_ok=True)
    entries, lines = [], None
    for name, said, n, think, ctx in CHATS:
        lines = said or lines
        runs = [chat(args.oracle, args.model, lines, n, think, ctx, t) for t in THREADS]
        if any(r != runs[0] for r in runs[1:]):
            sys.exit(f"{name}: output differs between thread counts {THREADS}")
        with open(os.path.join(out, name + ".tok"), "w") as f:
            f.write("\n".join(runs[0]) + "\n")
        gen = sum(len([x for x in g.split(",") if x]) for g in runs[0][1::2])
        entries.append({"name": name, "lines": lines, "max_tokens": n, "think": think, "ctx": ctx, "gen_tokens": gen})
        print(f"  {name:16s} turns={len(lines)} gen_tok={gen:4d}")
    manifest.update(prompts=None, chats=entries)
    del manifest["prompts"]
    with open(os.path.join(out, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main()
