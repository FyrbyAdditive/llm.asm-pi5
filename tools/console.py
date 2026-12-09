#!/usr/bin/env python3
"""Bench console for the Pi's debug connector (115,200 baud).

Logs everything the board prints and types the lines appended to a command
file, each character confirmed by its echo before the next is sent.

usage: console.py PORT LOG CMDFILE

Command file lines: text to type, ended with Enter; "!raw text" types without
waiting for echoes; "!load FILE" sends an image to the development loader
(tests/loader.s), waiting up to three minutes for the loader to ask.
"""
import os
import struct
import sys
import time
import zlib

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


def wait_for(marker, seconds):
    """Log output until the marker shows; False if it does not in time."""
    end, seen = time.time() + seconds, b""
    while time.time() < end:
        d = s.read(4096)
        out.write(d)
        seen += d
        if marker in seen:
            return True
        seen = seen[-64:]
    return False


def typed(line):
    """Type a line a character at a time; a wrong echo is erased and retyped."""
    bad = 0
    wait_for(b"\0never", 0.1)           # what the board is still printing comes first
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


def load(path):
    data = open(path, "rb").read()
    s.write(b"\r")                      # a waiting loader asks again
    if not wait_for(b"loader: send", 2) and not wait_for(b"loader: send", 180):
        note("no loader")
        return
    time.sleep(0.1)
    s.write(b"\xa5LLM" + struct.pack("<I", len(data)) + data + struct.pack("<I", zlib.crc32(data)))
    note("sent %s, %d bytes, crc32 %08x" % (path, len(data), zlib.crc32(data)))
    if not wait_for(b"loader: ok", 10 + len(data) / 5000):
        note("the loader did not take it")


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
            elif line.startswith(b"!load "):
                load(line[6:].decode())
            else:
                typed(line)
