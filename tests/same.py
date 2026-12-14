#!/usr/bin/env python3
"""A batch and a token at a time: run tests/run.s with MAX_TOKENS 0 on the parity
prompts and on one long enough for three batches. forward_n and forward then
each take the prompt, and the logits after its last token and every byte of the
key and value cache have to be the same. The parity run compares tokens, and a
token can survive a wrong number; this compares the numbers.

Usage: same.py --run build/test/run --model models/qwen3-0.6b-q8_0.asmbin
               [--threads 1,4] [--prefix "qemu-aarch64 -cpu cortex-a76"] [--only NAME]
"""
import argparse
import json
import os
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LONG = " ".join("Item %d: the %s cache holds %d lines." % (i, ("first", "second", "third")[i % 3], 64 << i % 5) for i in range(9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", default="1,4")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--only")
    args = ap.parse_args()

    manifest = json.load(open(os.path.join(HERE, "expected", os.environ.get("REFS", ""), "parity", "MANIFEST.json")))
    prompts = [(p["name"], p["prompt"], p["think"]) for p in manifest["prompts"]] + [("three-batches", LONG, False)]
    failed = False
    for name, prompt, think in prompts:
        if args.only and name != args.only:
            continue
        for t in args.threads.split(","):
            cmd = shlex.split(args.prefix) + [args.run, args.model, t, "0", "1" if think else "0", prompt]
            r = subprocess.run(cmd, capture_output=True)
            err = r.stderr.decode(errors="replace")
            n = err.split("PROMPT_TOKENS:")[-1].split("\n")[0].count(",") + 1 if "PROMPT_TOKENS:" in err else 0
            if r.returncode or "SAME" not in err:
                failed = True
                print(f"  FAIL  {name:16s} threads={t}  {n} tokens, exit status {r.returncode}, {err.strip().splitlines()[-1][:40] if err.strip() else 'nothing said'}")
            else:
                print(f"  ok    {name:16s} threads={t}  {n} tokens in {-(-n // 48)} batch{'es' if n > 48 else ''} and one at a time: the same logits and cache")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
