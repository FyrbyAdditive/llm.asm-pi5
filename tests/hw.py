#!/usr/bin/env python3
"""The parity prompts on the board, through the development loader.

For each prompt: bring the board to its loader (a reset from the image's or
the probe's prompt), send the image with the prompt as bootargs, and compare
what the console shows with the oracle's reference, as tests/qemu.py does
for a boot in QEMU. Everything the board prints goes to the log.

Usage: hw.py --port /dev/ttyUSB0 --log tests/logs/NAME.log --image build/rpi5/image.img
             [--shim build/rpi5/shim.img] [--only name[,name]] [--threads N]
"""
import argparse
import json
import os
import re
import struct
import sys
import time
import zlib

import serial

from qemu import EXPECTED, PROMPT, differs, expected, quote, turns

ASK = b"loader: send"


class Board:
    def __init__(self, port, log):
        self.s = serial.Serial(port, 115200, timeout=0.05)
        self.log = open(log, "ab", buffering=0)

    def note(self, text):
        self.log.write(b"\n[hw.py: " + text.encode() + b"]\n")

    def until(self, marker, seconds):
        """Log output until the marker shows. Returns what came, or None."""
        end, seen = time.time() + seconds, b""
        while time.time() < end:
            d = self.s.read(4096)
            self.log.write(d)
            seen += d
            if marker in seen:
                return seen
        return None

    def to_loader(self):
        self.s.write(b"\r")
        seen = self.until(ASK, 2)
        if seen:
            return True
        self.s.write(b"/reboot\r")              # the image's prompt
        if self.until(ASK, 90):
            return True
        self.s.write(b"r\r")                    # the probe's
        return bool(self.until(ASK, 90))

    def run(self, image, shim, bootargs, seconds):
        """Send the image with its bootargs; the console up to the prompt
        that follows the generation."""
        args = (" " + bootargs).encode()
        blob = shim + struct.pack("<II", len(args), len(image)) + args + image
        time.sleep(0.2)
        self.s.write(b"\xa5LLM" + struct.pack("<I", len(blob)) + blob + struct.pack("<I", zlib.crc32(blob)))
        self.note("sent %d bytes, bootargs:%s" % (len(blob), args.decode()))
        out = self.until(b"loader: ok", 10 + len(blob) / 5000)
        if not out:
            return b""
        if b"GEN_TOKENS:" not in out:
            out += self.until(b"GEN_TOKENS:", seconds) or b""
        if PROMPT not in out:
            out += self.until(PROMPT, 30) or b""
        return out.replace(b"\r", b"")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--shim", default="build/rpi5/shim.img")
    ap.add_argument("--only")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    image, shim = open(args.image, "rb").read(), open(args.shim, "rb").read()
    prompts = json.load(open(os.path.join(EXPECTED, "MANIFEST.json")))["prompts"]
    board = Board(args.port, args.log)
    board.note("%s, crc32 %08x, %s" % (args.image, zlib.crc32(image), time.strftime("%Y-%m-%d %H:%M:%S")))
    failed = False
    for p in prompts:
        if args.only and p["name"] not in args.only.split(","):
            continue
        bootargs = (f"prompt={quote(p['prompt'])} max_tokens={p['max_tokens']} "
                    f"think={int(p['think'])} print_tokens=1 threads={args.threads}")
        if not board.to_loader():
            print("  FAIL  the board is not at its loader")
            return 1
        t = time.time()
        out = board.run(image, shim, bootargs, 900)
        got = turns(out)
        online = re.search(rb"cores : (\d+) online of (\d+)", out)
        bad = differs(got[0], expected(p["name"])) if len(got) == 1 else ["no generation"]
        if not online or int(online.group(1)) != args.threads:
            bad.append("cores online: " + (online.group(0).decode() if online else "?"))
        rates = [m.decode() for m in re.findall(rb"\((\d+\.\d+) tok/s", out)]
        failed |= bool(bad)
        print(f"  {'FAIL' if bad else 'ok  '}  {p['name']:16s} {time.time() - t:6.1f} s  "
              f"tok/s {' '.join(rates):12s} {'differs: ' + ', '.join(bad) if bad else ''}", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
