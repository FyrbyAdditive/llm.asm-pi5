#!/usr/bin/env python3
"""Record LFM3's expected tokens and logits from its oracle (test-time only),
or with REFS=cpm5-1b or REFS=cpm5-2b in the environment MiniCPM5's, the same
way from the same llama.cpp (docs/DESIGN.md, D27), with prompts of its own
besides: numbers after runs of spaces, which its two files' tokenizers cut
differently, and a prompt longer than llama.cpp takes in one piece. With
REFS=q35-0.8b, q35-2b or q35-4b Qwen3.5's (D28), with MiniCPM5's prompts; its
prompts have no token before the first tag. REFS=q35-2b-mtp and q35-4b-mtp
are the files with the head (D29), recorded the same way, without a draft,
and REFS=q35-0.8b-q8 the 0.8B's file of 8-bit weights (D32), REFS=q35-0.8b-mtp-q8
that file with the head, without a draft too.
With REFS=4b Qwen3-4B's (D30), with MiniCPM5's prompts too and one of source
text; its turn has no first token either. --prompts records the prompts
alone and leaves the conversations as they are. With the prompts go four
texts' ids, for the tokenizer alone (TEXTS).

LFM3's oracle is llama.cpp on the vendor's file (docs/DESIGN.md, D26): one
commit of it, built by one compiler for the Cortex-A76's instructions, at 4
threads, a turn's prompt one call and every other token a call of its own.
tests/lfm3_oracle.c is that with tests/run.s's command line; this builds it
against a llama.cpp checkout and writes what it gives under
tests/expected/lfm3/parity/ and chat/, the files tests/record_refs.py writes
for the other models, for the same prompts and conversations. The prompts'
ids are llama.cpp's tokenizer's with the chat's tags around them.

A conversation follows generate in kernel.s: a later turn's prompt goes
without the first token, a reply ends at the model's end of turn, at
max_tokens or at the context's end, and a turn is closed with <|im_end|> and
a newline, each a call of its own as a reply's tokens are.

The manifests also hold a hash of the oracle's LOGITS line, a number for the
bits of every logit it gave: after each prompt, after each token that went
alone and at each pick. --verify gives tests/run.s the same ids the same way
and compares its line: the five prompts, at each of --threads, and each
conversation's last turn, which has the turns before it in it. The first two
conversations go a second time with prompts in them that are taken back, one
of a few tokens before the first turn and one of three batches before the
last, as generate takes back a prompt that is stopped: the same line.

Usage: lfm3_record.py --llama DIR --gguf FILE --model models/lfm3-1.7b-q4_0.asmbin
       lfm3_record.py --verify --run build/test-lfm3/run --model models/lfm3-1.7b-q4_0.asmbin
                      [--threads 1,3,4] [--prefix "qemu-aarch64 -cpu cortex-a76"] [--prompts]
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from record_refs import CHATS, PROMPTS, sha256

REFS = os.environ.get("REFS") or "lfm3"
OUT = os.path.join(HERE, "expected", REFS)
if REFS == "lfm3":
    BOS, IM_START, IM_END, USER, ASSISTANT, NL = 124894, 124899, 124900, 5922, 63514, 207
    OPEN = ([124901, 124902], [124901])        # what a reply starts after: <think></think>, or thinking <think>
else:
    BOS, IM_START, IM_END, USER, ASSISTANT, NL = 0, 130072, 130073, 8448, 130071, 220
    OPEN = ([8, 130063, 9, 130063], [8, 220])  # <think>, two new lines, </think>, two more; or <think> and one
    if REFS.startswith("q35"):
        BOS, IM_START, IM_END, USER, ASSISTANT, NL = None, 248045, 248046, 846, 74455, 198
        OPEN = ([248068, 271, 248069, 271], [248068, 198])
    if REFS == "4b":
        BOS, IM_START, IM_END, USER, ASSISTANT, NL = None, 151644, 151645, 872, 77091, 198
        OPEN = ([151667, 271, 151668, 271], [])    # <think>, two new lines, </think>, two more; or nothing
        PROMPTS = PROMPTS + [
            ("source-32", "What does this print?\n\n```python\ndef f(x):\n    if x % 2 == 0:\n\t\treturn x // 2   # halve\n"
                          "    return 3 * x + 1\n\n\nprint([f(n) for n in (6, 7, 27)])\n```\n", 32, False),
        ]
    PROMPTS = PROMPTS + [
        ("numbers-48", "Add  12345 and   678, then list:\n\n  9 dates after 2026-12-20,\t 3.14159 and 1 000 000.", 48, False),
        # more than 512 tokens in the 1,023 bytes the image takes
        ("long-prompt-32", "Add these numbers: " + " + ".join(str(i * 7 % 10) for i in range(230)) + ". What is the total?", 32, False),
    ]
# The tokenizer alone (tests/parity.py): what the prompts do not reach. The ideographs Unicode 15.1 added,
# which llama.cpp's table has as letters; pairs of LFM3's 293,320 merges whose rank is 2^18 or more (six
# full stops, a per cent sign before an empty line, a plus before a greater-than, Hebrew points); marks,
# numbers and what follows an apostrophe.
TEXTS = [
    "Which is older: \U0002ebf0's form, \U0002ee5d\u6f22's or \u5b57\U0002ebf1x?",
    "Wait...... is 50%\n\nmore, a+>b, '...' or \u05e9\u05b8\u05c1\u05dc\u05d5\u05b9\u05dd?",
    "e\u0301 a\u0308\u0304b \u0928\u092e\u0938\u094d\u0924\u0947 \u0645\u064e\u0631\u0652\u062d\u064e\u0628\u064b\u0627 "
    "\u0e44\u0e17\u0e22 1\ufe0f\u20e3 x\u20dd 1234567 12 345  3.14159\t\u0663\u0664 \u00bd \u00b2 \u216b",
    "I'm sure we'LL say DON'T, K's and '\u017f; it's 9:15, $5.00, #1.",
]
CONTEXT = 2048                                  # the oracle's, tests/run.s's and the image's default
THREADS = 4                                     # the oracle's: D26
COMMIT = "3ea58b1"                              # ggml-org/llama.cpp
BUILD = "-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16"


def ids(parts):
    return "/".join(p if isinstance(p, str) else ",".join(map(str, p)) for p in parts)


def call(cmd, n, parts, threads=THREADS):
    """The oracle or tests/run.s: (reply bytes, generated ids, the LOGITS line's hash, its numbers)."""
    r = subprocess.run(cmd + [str(threads), str(n), "3", ids(parts)], capture_output=True)
    err = r.stderr.decode(errors="replace")
    gen = re.search(r"GEN_TOKENS:([0-9,]*)", err)
    lg = re.search(r"LOGITS:([0-9,]*)", err)
    if r.returncode or not gen or not lg:
        return None, None, None, 0
    return (r.stdout, [int(x) for x in gen.group(1).split(",") if x], hashlib.sha256(lg.group(1).encode()).hexdigest(),
            lg.group(1).count(",") + 1)


def prompt_ids(oracle, text, think):
    r = subprocess.run(oracle + ["1", "0", "0", text], capture_output=True, check=True)
    mid = [int(x) for x in re.search(r"PROMPT_TOKENS:([0-9,]*)", r.stderr.decode()).group(1).split(",") if x]
    return [BOS][:BOS is not None] + [IM_START, USER, NL] + mid + [IM_END, NL, IM_START, ASSISTANT, NL] + OPEN[bool(think)]


def talk(oracle, lines, n, think, ctx):
    """A conversation as generate (kernel.s) holds it: the turns' (prompt ids, generated
    ids), and the last call: its parts, LOGITS hash, numbers and last position."""
    ctx = ctx or CONTEXT
    parts, turns = [], []
    for line in lines:
        prompt = prompt_ids(oracle, line, think)
        fed = sum(map(len, parts))
        if fed and fed + len(prompt) + 64 >= ctx:
            parts, fed = [], 0                  # no room: the conversation starts over
        prompt = (prompt[1:] if fed and BOS is not None else prompt)[:ctx]
        parts = parts + [prompt]
        fed += len(prompt)
        _, gen, lg, count = call(oracle, n, parts)
        last = (list(parts), lg, count, fed + len(gen) - (len(gen) == n))
        room = ctx - fed + 1                    # the token after which the context is full
        full = len(gen) >= room
        gen = gen[:room] if full else gen
        alone = gen[:-1] if full else list(gen)
        if fed + len(alone) + 2 <= ctx:
            alone += [IM_END, NL]
        parts.append(alone)
        turns.append((prompt, gen))
    return turns, last


def verify(args):
    cmd = shlex.split(args.prefix) + [args.run, args.model]
    failed = False
    m = json.load(open(os.path.join(OUT, "parity", "MANIFEST.json")))
    for p in m["prompts"]:
        want = [int(x) for x in open(os.path.join(OUT, "parity", p["name"] + ".gen_tok")).read().split(",")]
        parts = [[int(x) for x in open(os.path.join(OUT, "parity", p["name"] + ".prompt_tok")).read().split(",")]]
        for t in args.threads.split(","):
            _, gen, lg, _ = call(cmd, p["max_tokens"], parts, t)
            bad = gen != want or lg != p["logits_sha256"]
            failed |= bad
            print(f"  {'FAIL' if bad else 'ok  '}  {p['name']:16s} threads={t}  {p['logits']} sets of logits, "
                  + ("not the oracle's" if bad else "every bit the oracle's"), flush=True)
    m = json.load(open(os.path.join(OUT, "chat", "MANIFEST.json")))
    for c in [] if args.prompts else m["chats"]:
        lg = call(cmd, c["max_tokens"], [c["last_call"]])[2]
        bad = lg != c["logits_sha256"]
        failed |= bad
        print(f"  {'FAIL' if bad else 'ok  '}  {c['name']:16s} threads={THREADS}  {c['logits']} sets of logits to position "
              f"{c['positions']}, " + ("not the oracle's" if bad else "every bit the oracle's"), flush=True)
    for c in [] if args.prompts else m["chats"][:2]:
        parts = c["last_call"].split("/")
        first = parts[0].split(",")
        back = (first * 130)[:130]              # three batches
        took = ",".join(first[:7]) + "!" + "/".join(parts[:-1]) + ("/" if parts[:-1] else "") + ",".join(back) + "!" + parts[-1]
        lg = call(cmd, c["max_tokens"], [took])[2]
        bad = lg != c["logits_sha256"]
        failed |= bad
        print(f"  {'FAIL' if bad else 'ok  '}  {c['name']:16s} threads={THREADS}  with two prompts taken back, "
              + ("not the same logits" if bad else "the same logits"), flush=True)
    sys.exit(1 if failed else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--llama", help="a llama.cpp checkout at " + COMMIT + ", built with " + BUILD)
    ap.add_argument("--build", default="build", help="its build directory")
    ap.add_argument("--gguf")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--run")
    ap.add_argument("--threads", default="1,3,4")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--prompts", action="store_true", help="the prompts only")
    args = ap.parse_args()
    if args.verify:
        verify(args)

    L = os.path.abspath(args.llama)
    rev = subprocess.run(["git", "-C", L, "rev-parse", "HEAD"], capture_output=True, check=True).stdout.decode().strip()
    if not rev.startswith(COMMIT):
        sys.exit(f"{L} is at {rev[:7]}, and the oracle is {COMMIT}")
    exe = os.path.join(HERE, "..", "build", "oracle", "lfm3_oracle")
    os.makedirs(os.path.dirname(exe), exist_ok=True)
    subprocess.run(["gcc", "-O2", "-w", "-o", exe, os.path.join(HERE, "lfm3_oracle.c"), f"-I{L}/include", f"-I{L}/ggml/include",
                    f"-L{L}/{args.build}/bin", "-lllama", "-lggml", "-lggml-base", f"-Wl,-rpath,{L}/{args.build}/bin"], check=True)
    oracle = [exe, args.gguf]
    cc = subprocess.run(["gcc", "--version"], capture_output=True, check=True).stdout.decode().splitlines()[0]
    libc = subprocess.run(["ldd", "--version"], capture_output=True, check=True).stdout.decode().splitlines()[0]
    base = {"sampling": "greedy (temp 0)", "model_sha256": sha256(args.model), "gguf_sha256": sha256(args.gguf),
            "recorded_from": f"llama.cpp {rev[:7]} ({BUILD}; {cc}; {libc}), {THREADS} threads, context and batch {CONTEXT}, "
                             "through tests/lfm3_oracle.c (tests/lfm3_record.py)"}

    there = os.path.join(OUT, "parity")
    os.makedirs(there, exist_ok=True)
    entries = []
    for name, prompt, n, think in PROMPTS:
        ptok = prompt_ids(oracle, prompt, think)
        text, gtok, lg, count = call(oracle, n, [ptok])
        open(os.path.join(there, name + ".txt"), "wb").write(text)
        for ext, val in ((".prompt_tok", ptok), (".gen_tok", gtok)):
            open(os.path.join(there, name + ext), "w").write(",".join(map(str, val)) + "\n")
        entries.append({"name": name, "prompt": prompt, "max_tokens": n, "think": think, "prompt_tokens": len(ptok),
                        "gen_tokens": len(gtok), "text_sha256": hashlib.sha256(text).hexdigest(),
                        "logits": count, "logits_sha256": lg})
        print(f"  {name:16s} prompt_tok={len(ptok):3d} gen_tok={len(gtok):3d} bytes={len(text)}", flush=True)
    with open(os.path.join(there, "MANIFEST.json"), "w") as f:
        texts = [{"text": t, "ids": ",".join(map(str, prompt_ids(oracle, t, False)))} for t in TEXTS]
        json.dump(dict(base, prompts=entries, texts=texts), f, indent=2, ensure_ascii=False)
        f.write("\n")

    if args.prompts:
        return
    there = os.path.join(OUT, "chat")
    os.makedirs(there, exist_ok=True)
    entries, lines = [], None
    for name, said, n, think, ctx in CHATS:
        lines = said or lines
        turns, (parts, lg, count, at) = talk(oracle, lines, n, think, ctx)
        with open(os.path.join(there, name + ".tok"), "w") as f:
            for turn in turns:
                f.write("".join(",".join(map(str, t)) + "\n" for t in turn))
        gen = sum(len(g) for _, g in turns)
        entries.append({"name": name, "lines": lines, "max_tokens": n, "think": think, "ctx": ctx, "gen_tokens": gen,
                        "positions": at, "logits": count, "last_call": ids(parts), "logits_sha256": lg})
        print(f"  {name:16s} turns={len(lines)} gen_tok={gen:4d} positions={entries[-1]['positions']}", flush=True)
    with open(os.path.join(there, "MANIFEST.json"), "w") as f:
        json.dump(dict(base, chats=entries), f, indent=2, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main()
