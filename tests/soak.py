#!/usr/bin/env python3
"""A soak on the board: boot after boot through the development loader, each one long generation, every token
compared with the same engine's run on this machine.

The reference is made first, by build/test/run (the engine as a Linux program, `make test` builds it): 1,900
tokens for one prompt. Then each boot sends the image with that prompt as bootargs. A line for each boot: whether
all the tokens agree (or how many do), the banner's clock, the seconds it took and the rates. Everything the board
prints goes to the log.

Usage: soak.py --port /dev/ttyUSB0 --log tests/logs/NAME.log --image build/rpi5/image.img --boots N
               [--shim build/rpi5/shim.img] [--run build/test/run] [--model models/qwen3-0.6b-q8_0.asmbin]
"""
import argparse
import re
import subprocess
import sys
import time
import zlib

from hw import Board
from qemu import quote, turns

PROMPT = ("Write a long, detailed history of the microprocessor from 1971 to today, decade by decade, "
          "with the key chips, companies and ideas of each decade.")
TOKENS = 1900


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--boots", type=int, required=True)
    ap.add_argument("--shim", default="build/rpi5/shim.img")
    ap.add_argument("--run", default="build/test/run")
    ap.add_argument("--model", default="models/qwen3-0.6b-q8_0.asmbin")
    args = ap.parse_args()
    r = subprocess.run([args.run, args.model, "4", str(TOKENS), "0", PROMPT], capture_output=True)
    want = re.search(r"GEN_TOKENS:([0-9,]*)", r.stderr.decode(errors="replace"))
    if r.returncode or not want or len(want.group(1).split(",")) != TOKENS:
        print("  FAIL  no reference from " + args.run)
        return 2
    want = want.group(1).split(",")
    image, shim = open(args.image, "rb").read(), open(args.shim, "rb").read()
    board = Board(args.port, args.log)
    board.note("soak: %s, crc32 %08x, reference crc32 %08x, %s" % (
        args.image, zlib.crc32(image), zlib.crc32(",".join(want).encode()), time.strftime("%Y-%m-%d %H:%M:%S")))
    bootargs = f"prompt={quote(PROMPT)} max_tokens={TOKENS} think=0 print_tokens=1 threads=4"
    bad = 0
    for _ in range(args.boots):
        if not board.to_loader():
            print("  FAIL  the board is not at its loader")
            return 2
        t = time.time()
        out = board.run(image, shim, bootargs, 900)
        got = turns(out)
        clock = re.search(rb"clock : (\d+) MHz", out)
        rates = " ".join(m.decode() for m in re.findall(rb"\((\d+\.\d+) tok/s", out))
        got = got[0]["gen"].split(",") if len(got) == 1 else []
        if got == want:
            result = "ok    %d tokens" % TOKENS
        else:
            bad += 1
            same = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            result = "FAIL  %d tokens agree of %d" % (same, TOKENS) if got else "FAIL  no generation"
        print("  %s  %s MHz  %5.1f s  tok/s %s" % (
            result, clock.group(1).decode() if clock else "?", time.time() - t, rates), flush=True)
    print("%d of %d boots wrong" % (bad, args.boots))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
