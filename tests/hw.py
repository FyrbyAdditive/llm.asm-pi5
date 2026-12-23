#!/usr/bin/env python3
"""The parity prompts and the recorded conversations on the board, through
the development loader.

For each prompt: bring the board to its loader (a reset from the image's or
the probe's prompt), send the image with the prompt as bootargs, and compare
what the console shows with the oracle's reference, as tests/qemu.py does
for a boot in QEMU. For each conversation: the image sent without a prompt
and the lines typed at its console, every turn's tokens compared. A prompt
too long for the bootargs is typed too. Everything the board prints goes to
the log.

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
TYPED = 300         # a prompt longer than this is typed at the console: the shim writes the bootargs
                    # over the firmware's own, and prints "!" and leaves them if they are longer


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

    def send(self, image, shim, bootargs):
        """Send the image with its bootargs; the console up to the loader's ok."""
        args = (" " + bootargs).encode()
        blob = shim + struct.pack("<II", len(args), len(image)) + args + image
        time.sleep(0.2)
        self.s.write(b"\xa5LLM" + struct.pack("<I", len(blob)) + blob + struct.pack("<I", zlib.crc32(blob)))
        self.note("sent %d bytes, bootargs:%s" % (len(blob), args.decode()))
        return self.until(b"loader: ok", 10 + len(blob) / 5000) or b""

    def run(self, image, shim, bootargs, seconds):
        """Send the image with its bootargs; the console up to the prompt
        that follows the generation."""
        out = self.send(image, shim, bootargs)
        if not out:
            return b""
        if b"GEN_TOKENS:" not in out:
            out += self.until(b"GEN_TOKENS:", seconds) or b""
        if PROMPT not in out:
            out += self.until(PROMPT, 30) or b""
        return out.replace(b"\r", b"")

    def talk(self, image, shim, bootargs, lines, seconds):
        """Send the image and type each line at its prompt; the console up to
        the prompt that follows the last reply."""
        seen = self.send(image, shim, bootargs)
        out = b""
        for line in lines + [None]:
            if not seen or PROMPT not in seen:
                seen = (seen or b"") + (self.until(PROMPT, seconds) or b"")
            out += seen
            if PROMPT not in seen or line is None:
                break
            for i in range(0, len(line), 16):       # no faster than the console reads
                self.s.write(line[i:i + 16].encode())
                time.sleep(0.004)
            self.s.write(b"\r")
            seen = self.until(b"GEN_TOKENS:", seconds)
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
        if len(p["prompt"]) > TYPED:
            bootargs = bootargs[bootargs.index(" max_tokens=") + 1:]
            out = board.talk(image, shim, bootargs, [p["prompt"]], 900)
        else:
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
    there = os.path.join(os.path.dirname(EXPECTED), "chat")
    for c in json.load(open(os.path.join(there, "MANIFEST.json")))["chats"]:
        if args.only and c["name"] not in args.only.split(","):
            continue
        want = open(os.path.join(there, c["name"] + ".tok")).read().split("\n")[:-1]
        bootargs = f"max_tokens={c['max_tokens']} think={int(c['think'])} print_tokens=1 threads={args.threads}"
        bootargs += f" ctx={c['ctx']}" if c["ctx"] else ""
        if not board.to_loader():
            print("  FAIL  the board is not at its loader")
            return 1
        t = time.time()
        out = board.talk(image, shim, bootargs, c["lines"], 300)
        got = [g[k] for g in turns(out) for k in ("prompt", "gen")]
        bad = [f"turn {i // 2 + 1}" for i in range(0, len(want), 2) if got[i:i + 2] != want[i:i + 2]]
        dec = [(int(n), float(ms)) for n, ms in re.findall(rb"\[decode\]\s+(\d+) tok in ([0-9.]+) ms", out)]
        rate = sum(n for n, _ in dec) / max(sum(ms for _, ms in dec), 1) * 1000
        failed |= bool(bad)
        print(f"  {'FAIL' if bad else 'ok  '}  {c['name']:16s} {time.time() - t:6.1f} s  "
              f"tok/s decode, all {len(c['lines'])} turns {rate:.2f}  {'differs: ' + ', '.join(bad) if bad else ''}", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
