#!/usr/bin/env python3
"""Whole-engine parity: run tests/run.s on the parity prompts and compare the
reply bytes and both token lists with the oracle's recordings in
tests/expected/parity, at each thread count; where the recordings have
texts for the tokenizer alone, each text's ids, once; and for a file with
the head (D29), that half of its guesses over the prompts are the token that
came.

Usage: parity.py --run build/test/run --model models/qwen3-0.6b-q8_0.asmbin
                 [--threads 1,4] [--prefix "qemu-aarch64 -cpu cortex-a76"]
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", default="1,4")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--expected", default=os.path.join(HERE, "expected", os.environ.get("REFS", ""), "parity"))
    args = ap.parse_args()

    manifest = json.load(open(os.path.join(args.expected, "MANIFEST.json")))
    failed = False
    made = right = 0            # the head's guesses (D29), where the test program says them
    for p in manifest["prompts"]:
        want = {
            "text": open(os.path.join(args.expected, p["name"] + ".txt"), "rb").read(),
            "prompt": open(os.path.join(args.expected, p["name"] + ".prompt_tok")).read().strip(),
            "gen": open(os.path.join(args.expected, p["name"] + ".gen_tok")).read().strip(),
        }
        for t in args.threads.split(","):
            cmd = shlex.split(args.prefix) + [args.run, args.model, t, str(p["max_tokens"]),
                                              "1" if p["think"] else "0", p["prompt"]]
            r = subprocess.run(cmd, capture_output=True)
            err = r.stderr.decode(errors="replace")
            m_p = re.search(r"PROMPT_TOKENS:([0-9,]*)", err)
            m_g = re.search(r"GEN_TOKENS:([0-9,]*)", err)
            m_h = re.search(r"GUESSES:(\d+),(\d+)", err)
            if m_h:
                made, right = made + int(m_h.group(1)), right + int(m_h.group(2))
            got = {"text": r.stdout, "prompt": m_p.group(1) if m_p else None,
                   "gen": m_g.group(1) if m_g else None}
            bad = [k for k in want if got[k] != want[k]]
            if r.returncode or bad:
                failed = True
                why = f"exit status {r.returncode}" if r.returncode else "differs in: " + ", ".join(bad)
                print(f"  FAIL  {p['name']:16s} threads={t}  {why}")
                if "gen" in bad and got["gen"]:
                    g, w = got["gen"].split(","), want["gen"].split(",")
                    n = next((i for i, (a, b) in enumerate(zip(g, w)) if a != b), min(len(g), len(w)))
                    print(f"        first {n} generated tokens agree; then got {g[n:n+3]}, want {w[n:n+3]}")
            else:
                print(f"  ok    {p['name']:16s} threads={t}  {p['prompt_tokens']} prompt, "
                      f"{p['gen_tokens']} generated tokens, {len(want['text'])} bytes")
    if made and os.environ.get("REFS", "") == "cpm5-1b":
        # MiniCPM5-1B's guesses are a repeat's and its table's (D33): tests/ngram.py holds their number.
        print(f"  ok    the passes' guesses  {made} made, {right} the token that came")
    elif made or os.environ.get("REFS", "").endswith("-mtp"):
        # No oracle says which tokens a head guesses, and a wrong guess costs time and no token: so what is held is
        # that half of them are the token that came, which a head that is read or run wrongly does not reach.
        bad = 2 * right < made or not made
        failed |= bad
        print(f"  {'FAIL' if bad else 'ok  '}  the head's guesses   {made} made, {right} the token that came"
              + (": under half" if bad else ""))
    for i, x in enumerate(manifest.get("texts", [])):          # the tokenizer alone (tests/lfm3_record.py)
        r = subprocess.run(shlex.split(args.prefix) + [args.run, args.model, args.threads.split(",")[0], "1", "0", x["text"]],
                           capture_output=True)
        m_p = re.search(r"PROMPT_TOKENS:([0-9,]*)", r.stderr.decode(errors="replace"))
        bad = r.returncode or not m_p or m_p.group(1) != x["ids"]
        failed |= bool(bad)
        print(f"  {'FAIL' if bad else 'ok  '}  text {i + 1:<11d} {x['ids'].count(',') + 1} prompt tokens, "
              + ("not the oracle's" if bad else "the oracle's"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
