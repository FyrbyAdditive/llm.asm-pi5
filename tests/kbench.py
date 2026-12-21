#!/usr/bin/env python3
"""The kernel bench on the board: send build/rpi5/kbench.img through the
loader and print cycles a weight for each line it reports.

Usage: kbench.py --port /dev/ttyUSB0 --log logs/NAME.log --image ../build/rpi5/kbench.img
                 [--mhz 2400] [--note TEXT]
"""
import argparse
import re
import struct
import time
import zlib

from hw import Board

ap = argparse.ArgumentParser()
ap.add_argument("--port", required=True)
ap.add_argument("--log", required=True)
ap.add_argument("--image", required=True)
ap.add_argument("--mhz", type=float, default=2400)
ap.add_argument("--note", default="")
args = ap.parse_args()
image = open(args.image, "rb").read()
board = Board(args.port, args.log)
board.note("%s, crc32 %08x, %s %s" % (args.image, zlib.crc32(image), time.strftime("%Y-%m-%d %H:%M:%S"), args.note))
if not board.to_loader():
    raise SystemExit("the board is not at its loader")
time.sleep(0.2)
board.s.write(b"\xa5LLM" + struct.pack("<I", len(image)) + image + struct.pack("<I", zlib.crc32(image)))
out = board.until(b"kbench: done", 120)
if not out:
    raise SystemExit("no answer from the bench")
cells = []
for m in re.finditer(rb"k (\d+) (\d+) (\d+) (\d+) (\d+)\r?\n", out):
    k, rows, n, reps, ticks = map(int, m.groups())
    k &= ~1                                     # (MiniCPM5's bench: K + 1 for 6-bit rows)
    cycles = ticks * args.mhz / 54.0
    cells.append("%.1f" % (cycles * 128 / (k * rows * n * reps)))
print("cycles per 128 weights  %s  %s" % ("  ".join(cells), args.note))
OPS = ("sdot scvtf fsub fmla fmla-el fmul movi mov dup fmov-xzr ldr fcvtl add "
       "sdot+scvtf sdot+fmla sdot+fsub scvtf+fmla fsub+fmla sdot+add sdot+ldr fmla+ldr "
       "ldp ld1x2 ld1x2-post ld1x4 ld1x4-post ldp-post ldr-post").split()
ticks = [int(m.group(1)) for m in re.finditer(rb"o (\d+)\r?\n", out)]
if ticks:
    print("cycles for 16:  " + "  ".join("%s %.1f" % (n, t * args.mhz / 54.0 / (1 << 23)) for n, t in zip(OPS, ticks)))
if len(ticks) >= len(OPS) + 2:                  # attention's kernels: 2^23 / 16 positions
    print("cycles a position, two heads:  dot2 %.1f  saxpy2 %.1f"
          % tuple(t * args.mhz / 54.0 / (1 << 19) for t in ticks[len(OPS):len(OPS) + 2]))
