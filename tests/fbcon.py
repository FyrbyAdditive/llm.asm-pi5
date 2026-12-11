#!/usr/bin/env python3
"""fbcon.py --driver build/test/fb [--run "qemu-aarch64 -cpu cortex-a76"]: fbcon.s against a screen in Python.

Each case is a frame buffer's size and the console's bytes. The driver (tests/fb.s) gives back the frame buffer
and 4096 bytes either side of it; every byte has to be what the screen below makes of the same input: 80 x 25
characters, 8 x 16 pixels of 16 bits each from font8x8.inc, twice the size from 1280 x 800 up, in the middle,
grey on black. A pixel inverted behind the console's back (byte 1, an offset) has to stay until its cell is drawn or
the text moves up, and for good in the margin: a character paints its cell and no more, a move all of the text
and nothing outside it."""
import argparse, os, random, re, struct, subprocess, sys

COLS, ROWS, GUARD = 80, 25, 4096
INK = struct.pack("<H", 0xad55)
HERE = os.path.dirname(os.path.abspath(__file__))


def font():
    glyphs = []
    for line in open(os.path.join(HERE, "..", "font8x8.inc")):
        m = re.match(r"\s*\.byte\s+([^/]+)", line)
        if m:
            glyphs.append([int(v, 0) for v in m.group(1).split(",")])
    assert len(glyphs) == 95 and all(len(g) == 8 for g in glyphs)
    return glyphs


class Screen:
    def __init__(self, glyphs, width, height, pitch):
        self.on = width >= 8 * COLS and height >= 16 * ROWS
        self.pitch = pitch
        self.fb = bytearray((0 if self.on else 0x5a,)) * (height * pitch)
        s = self.scale = 2 if width >= 16 * COLS and height >= 32 * ROWS else 1
        self.x0, self.y0 = (width - 8 * COLS * s) // 2, (height - 16 * ROWS * s) // 2
        self.rows = [[b"".join((INK if g >> x & 1 else bytes(2)) * s for x in range(8)) for g in glyph]
                     for glyph in glyphs]
        self.cells = bytearray(COLS * ROWS)
        self.col = self.row = 0

    def paint(self, i):
        c = self.cells[i]
        s, (r, k) = self.scale, divmod(i, COLS)
        at = (self.y0 + r * 16 * s) * self.pitch + (self.x0 + k * 8 * s) * 2
        for line in self.rows[c - 0x20 if 0x20 <= c <= 0x7e else 0]:
            for _ in range(2 * s):
                self.fb[at:at + len(line)] = line
                at += self.pitch

    def down(self):
        self.col, self.row = 0, self.row + 1
        if self.row == ROWS:
            self.row = ROWS - 1
            self.cells = self.cells[COLS:] + bytearray(COLS)
            for i in range(COLS * ROWS):
                self.paint(i)

    def put(self, c):
        if not self.on:
            return
        if c == 10:
            self.down()
        elif c == 8:
            self.col -= self.col > 0
        elif c >= 0x20 and c & 0xc0 != 0x80:
            if self.col == COLS:
                self.down()
            i = self.row * COLS + self.col
            self.cells[i] = c if c < 0x7f else ord("?")
            self.paint(i)
            self.col += 1

    def run(self, script):
        i = 0
        while i < len(script):
            if script[i] == 1:
                at, = struct.unpack_from("<I", script, i + 1)
                self.fb[at:at + 2] = bytes(b ^ 0xff for b in self.fb[at:at + 2])
                i += 5
            else:
                self.put(script[i])
                i += 1
        return bytes(self.fb)


def invert(width, pitch, scale, row, col):
    """byte 1 and the offset of a pixel in the middle of a cell"""
    x = (width - 8 * COLS * scale) // 2 + col * 8 * scale + 3
    return lambda y0: b"\x01" + struct.pack("<I", (y0 + row * 16 * scale + 5) * pitch + x * 2)


def cases():
    printable = bytes(range(0x20, 0x7f))
    rnd = random.Random(7)
    alphabet = printable * 3 + b"\n\n\n\n\n\n\n\n\b\b\b\x00\x07\r\x1b\x7f\x80\xbf\xc3\xe2\xf0\xff"
    noise = bytes(rnd.choice(alphabet) for _ in range(6000))
    lines = b"".join(b"line %d %s\n" % (n, printable[n:n + n * 3 % 70]) for n in range(60))
    yield "640x480, a line", 640, 480, 1280, b"Hello, screen.\n> "
    yield "640x400, no margin", 640, 400, 1280, printable + b"\n" + lines[:900]
    yield "1280x720, every character", 1280, 720, 2560, printable * 3
    yield "1280x800, twice the size", 1280, 800, 2560, printable * 3 + b"\n" + lines[:700]
    yield "1920x1080, text moving up", 1920, 1080, 3840, lines
    yield "800x600, a pitch with padding", 800, 600, 1664, lines[:1500]
    yield "801x601, odd margins", 801, 601, 1602, lines[:1500]
    yield "a full line, then a newline", 640, 480, 1280, b"a" * 80 + b"\nb"
    yield "a full line and one more", 640, 480, 1280, b"a" * 81 + b"\nb"
    yield "the last cell, no move yet", 640, 480, 1280, b"\n" * 24 + b"z" * 80
    yield "the last cell and one more", 640, 480, 1280, b"top\n" + b"\n" * 23 + b"z" * 81
    yield "backspace", 640, 480, 1280, b"\b\babc\b\bX\n" + b"q" * 80 + b"\b \b\nword\b \b\b \b"
    yield "UTF-8 and control bytes", 640, 480, 1280, "naïve — 日本 \U0001f600 ok".encode() + b"\x00\x07\r\x1b\x7f\xff!"
    yield "noise, 1280x800", 1280, 800, 2560, noise
    yield "noise, 720x576", 720, 576, 1440, noise[::-1]
    for w, h in ((320, 200), (639, 480), (640, 399), (0, 0)):
        yield "%dx%d, no screen" % (w, h), w, h, w * 2, b"nothing\n" * 30
    # a stray pixel in a cell stays while other cells are drawn, and goes when the text moves up; one in the
    # margin stays
    for w, h, pitch in ((640, 480, 1280), (1920, 1080, 3840)):
        s = 2 if w >= 1280 else 1
        y0 = (h - 16 * ROWS * s) // 2
        in_text, margin = invert(w, pitch, s, 3, 1)(y0), b"\x01" + struct.pack("<I", 5 * pitch + 6)
        text = b"same\n" * 24 + b"same"
        yield "%dx%d, a character paints its cell only" % (w, h), w, h, pitch, text[:60] + in_text + b"more\b\bxy\n", 1
        yield "%dx%d, a move paints the text only" % (w, h), w, h, pitch, text + in_text + margin + b"\nx", 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--run", default="")
    a = ap.parse_args()
    glyphs, bad = font(), 0
    for name, w, h, pitch, script, *stray in cases():
        screen = Screen(glyphs, w, h, pitch)
        want = b"\x5a" * GUARD + screen.run(script) + b"\x5a" * GUARD
        if stray:                                       # the case is what it says: one stray pixel is left
            clean = Screen(glyphs, w, h, pitch).run(re.sub(rb"\x01....", b"", script, flags=re.S))
            diff = [i for i in range(0, len(clean), 2) if clean[i:i + 2] != want[GUARD + i:GUARD + i + 2]]
            assert len(diff) == stray[0], diff
        r = subprocess.run(a.run.split() + [a.driver], input=struct.pack("<III", w, h, pitch) + script,
                           capture_output=True)
        got, why = r.stdout, ""
        if r.returncode:
            why = "status %d" % r.returncode
        elif len(got) != len(want):
            why = "%d bytes for %d" % (len(got), len(want))
        elif got != want:
            at = next(i for i in range(len(want)) if got[i] != want[i]) - GUARD
            why = "first wrong byte at %d" % at + (" (pixel %d, row %d)" % (at % pitch // 2, at // pitch) if pitch and 0 <= at < h * pitch else "")
        bad += bool(why)
        print(f"  {'FAIL' if why else 'ok  '}  {name:36s} {why or '%d bytes' % len(got)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
