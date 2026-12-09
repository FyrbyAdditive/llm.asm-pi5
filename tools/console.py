#!/usr/bin/env python3
"""Bench console for the Pi's debug connector (115,200 baud).

Logs everything the board prints and types the lines appended to a command
file, each character confirmed by its echo before the next is sent.

usage: console.py PORT LOG CMDFILE

Command file lines: text to type, ended with Enter; "!raw text" types without
waiting for echoes.
"""
import os
import sys
import time

import serial

port, log, cmd = sys.argv[1:4]
s = serial.Serial(port, 115200, timeout=0.02)
try:
    s.set_low_latency_mode(True)        # an FTDI adapter otherwise holds echoes for 16 ms
except (OSError, ValueError, NotImplementedError):
    pass
out = open(log, "ab", buffering=0)
open(cmd, "a").close()
pos = os.path.getsize(cmd)
first = None


def note(text):
    out.write(b"\n[console.py: " + text.encode() + b"]\n")


def typed(line):
    """Type a line a character at a time; a wrong echo is erased and retyped."""
    bad = 0
    for c in line:
        for _ in range(8):
            s.write(bytes([c]))
            end, got = time.time() + 0.3, b""
            while time.time() < end and not got:
                got = s.read(1)
            out.write(got)
            if got == bytes([c]):
                break
            bad += 1
            if got:
                s.write(b"\b")
                time.sleep(0.05)
                out.write(s.read(64))
        else:
            note("could not type %r" % chr(c))
            return
    if bad:
        note("%d characters retyped" % bad)
    s.write(b"\r")


while True:
    d = s.read(4096)
    if d:
        out.write(d)
        if first is None:
            first = time.time()
            note("first bytes " + time.strftime("%H:%M:%S"))
    if os.path.getsize(cmd) > pos:
        with open(cmd, "rb") as f:
            f.seek(pos)
            new = f.read()
            pos += len(new)
        for line in new.splitlines():
            if line.startswith(b"!raw "):
                s.write(line[5:] + b"\r")
            else:
                typed(line)
