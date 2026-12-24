#!/usr/bin/env python3
"""keys.py --driver build/test/kb-us --layout us [--run "qemu-aarch64 -cpu cortex-a76"]: kbd.s's keys against the
keyboard as it is printed.

The driver (tests/kb.s) gives kbd.s's own routines a script of reports, as a boot keyboard sends them (eight bytes:
the modifiers' bits, a byte that is not used, six key numbers), each at a time, and gives back the bytes they type.

What the bytes have to be is written here and not taken from kbd/: each layout as the rows of its keyboard, the
characters in the order they are printed, plain and with Shift, and the ones printed for AltGr; and which key
number is which place in a row, from the HID Usage Tables (1.5, section 10, the keyboard page: 0x04 to 0x1d the
letters a to z, 0x1e to 0x27 the digits 1 to 0, 0x28 Enter, 0x29 Escape, 0x2a Backspace, 0x2b Tab, 0x2c Space, 0x2d
to 0x38 the other keys of the main block as a US board has them, 0x32 the key ISO boards have beside Enter, 0x64 the
one they have beside the left Shift). The layouts: US, ANSI INCITS 154; UK, BS 4822; Swedish, SS 66 22 41;
Spanish, as sold in Spain; each as Microsoft's layout of that name types it, and checked on 24 Dec 2026 against
xkeyboard-config's us, gb, se and es, which agree on every plain and shifted key but one and differ with AltGr in
three ways, where this follows what is printed: gb has a plain bar beside 1 where the key says broken bar, es has
one half on 5 where the key says the euro sign, and each has more characters with AltGr than any key shows. The
one key: 0x64 on the US layout, which no US board has; it is the backslash here, as the Usage Tables name it and
Microsoft's layout types it, and the less-than sign in xkeyboard-config's.

Every key number from 0 to 255 is pressed alone with each set of modifiers. A character is its UTF-8 bytes; Enter is
a carriage return and Backspace 0x7f; a key number that is not a character's types nothing. Ctrl, the left Alt and
the GUI keys change nothing. With AltGr a key types what is printed for it, or nothing; on the US layout AltGr
changes nothing. Then the dead keys of the Swedish and the Spanish layouts, which type nothing and wait for the next
key that types something: every dead key before every key number, plain, with Shift and with AltGr. With a letter
that has the accent it is that letter (the pairs are written here, each accent's letters and what they become:
the ones Latin-1 has, which are the ones Microsoft's two layouts join but the capital Y with a diaeresis); with Space
the accent alone; with Backspace nothing; with any other key, another dead key too, the accent and then that key's
own character, as those layouts type it. A key that types nothing leaves the dead key waiting, and so does a
report that only changes Shift. The Swedish tilde is dead; the Spanish one, on 4 with AltGr, is typed at once, as
xkeyboard-config's es has it. Then what a report means: a key number the report before did
not have is a key pressed, each one of a report in its order; a report of 1s (too many keys) is passed over; the
last key pressed repeats after half a second and then 32 times a second until a report is without it; bytes that do
not fit the queue of eight are dropped, a whole key at a time."""
import argparse, shlex, struct, subprocess, sys

ROW_E = [0x35, 0x1e, 0x1f, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x2d, 0x2e]     # beside 1, 1 to 0, two more
ROW_D = [0x14, 0x1a, 0x08, 0x15, 0x17, 0x1c, 0x18, 0x0c, 0x12, 0x13, 0x2f, 0x30]           # q w e r t y u i o p, two more
ROW_C = [0x04, 0x16, 0x07, 0x09, 0x0a, 0x0b, 0x0d, 0x0e, 0x0f, 0x33, 0x34, 0x32]           # a s d f g h j k l, two more, ISO's
ROW_B = [0x64, 0x1d, 0x1b, 0x06, 0x19, 0x05, 0x11, 0x10, 0x36, 0x37, 0x38]                 # ISO's, z x c v b n m, three more
ANSI = 0x31                             # above Enter on a US board; ISO boards have 0x32 for it, in the row above
OTHERS = {0x28: b"\r", 0x29: b"", 0x2a: b"\x7f", 0x2b: b"", 0x2c: b" "}

# plain rows, shifted rows, and for AltGr the plain character of the key and what is printed for it
LAYOUTS = {
    "us": (("`1234567890-=", "qwertyuiop[]", "asdfghjkl;'\\", "\\zxcvbnm,./"),
           ("~!@#$%^&*()_+", "QWERTYUIOP{}", 'ASDFGHJKL:"|', "|ZXCVBNM<>?"),
           None),
    "uk": (("`1234567890-=", "qwertyuiop[]", "asdfghjkl;'#", "\\zxcvbnm,./"),
           ('¬!"£$%^&*()_+', "QWERTYUIOP{}", "ASDFGHJKL:@~", "|ZXCVBNM<>?"),
           {"`": "¦", "4": "€"}),
    "se": (("§1234567890+´", "qwertyuiopå¨", "asdfghjklöä'", "<zxcvbnm,.-"),
           ('½!"#¤%&/()=?`', "QWERTYUIOPÅ^", "ASDFGHJKLÖÄ*", ">ZXCVBNM;:_"),
           {"2": "@", "3": "£", "4": "$", "5": "€", "7": "{", "8": "[", "9": "]", "0": "}", "+": "\\", "¨": "~",
            "<": "|", "e": "€", "m": "µ"}),
    "es": (("º1234567890'¡", "qwertyuiop`+", "asdfghjklñ´ç", "<zxcvbnm,.-"),
           ('ª!"·$%&/()=?¿', "QWERTYUIOP^*", "ASDFGHJKLÑ¨Ç", ">ZXCVBNM;:_"),
           {"º": "\\", "1": "|", "2": "@", "3": "#", "4": "~", "5": "€", "6": "¬", "e": "€", "`": "[", "+": "]",
            "´": "{", "ç": "}"}),
}
# a layout's dead keys, as the characters printed on them; and for each accent the letters it joins, each before
# what the two make. PAIRS: how many of them a layout has, counted by hand: 10 + 12 + 10 + 11 + 6, and without the tilde's
DEAD = {"se": "´`¨^~", "es": "`^´¨"}
JOIN = {"`": "aàeèiìoòuùAÀEÈIÌOÒUÙ", "´": "aáeéiíoóuúyýAÁEÉIÍOÓUÚYÝ", "^": "aâeêiîoôuûAÂEÊIÎOÔUÛ",
        "¨": "aäeëiïoöuüyÿAÄEËIÏOÖUÜ", "~": "aãnñoõAÃNÑOÕ"}
PAIRS = {"se": 49, "es": 43}
SHIFT, ALTGR = 0x22, 0x40
DELAY, PERIOD = 500000, 31250           # microseconds


class Keyboard:
    """What kbd.s is to do with reports, for one layout."""

    def __init__(self, name):
        plain, shift, altgr = LAYOUTS[name]
        self.plain, self.shift, self.altgr = dict(OTHERS), dict(OTHERS), None
        for row, p, s in zip((ROW_E, ROW_D, ROW_C, ROW_B), plain, shift):
            assert len(row) == len(p) == len(s)
            for k, a, b in zip(row, p, s):
                self.plain[k], self.shift[k] = a.encode(), b.encode()
        self.plain[ANSI], self.shift[ANSI] = self.plain[0x32], self.shift[0x32]
        if altgr is not None:
            self.altgr = {k: altgr[c.decode()].encode() for k, c in self.plain.items() if c.decode() in altgr}
            assert len(self.altgr) == len(altgr) + (self.plain[0x32].decode() in altgr)   # 0x31 is 0x32 again
        self.before, self.queue, self.held, self.due = bytes(8), b"", None, 0
        self.dead, self.waits, self.joined = DEAD.get(name, ""), None, 0

    def key(self, k, mods):
        if self.altgr is not None and mods & ALTGR:
            return self.altgr.get(k, b"")
        return (self.shift if mods & SHIFT else self.plain).get(k, b"")

    def put(self, b):
        if len(self.queue) <= 5:
            self.queue += b

    def typed(self, b):
        """What the key whose own bytes are b types, as one piece or two: nothing if it is a dead key, which waits."""
        c = b.decode()
        if self.waits is None:
            if c in self.dead:
                self.waits = c
                return []
            return [b]
        accent, self.waits = self.waits, None
        if c == " ":
            return [accent.encode()]
        if c == "\x7f":
            return []
        letters = JOIN[accent]
        at = letters.find(c)
        if at >= 0 and at % 2 == 0:
            self.joined += 1
            return [letters[at + 1].encode()]
        return [accent.encode(), b]

    def step(self, t, report):
        if report is None:
            if self.held and t >= self.due:
                self.due = t + PERIOD
                self.put(self.held[1])
        elif report[2] != 1:
            for k in report[2:]:
                b = self.key(k, report[0]) if k >= 4 and k not in self.before[2:] else b""
                for piece in self.typed(b) if b else []:
                    self.held, self.due = (k, piece), t + DELAY
                    self.put(piece)
            if self.held and self.held[0] not in report[2:]:
                self.held = None
            self.before = report
        out, self.queue = self.queue, b""
        return out


def press(mods, *keys):
    return bytes([mods, 0]) + bytes(keys) + bytes(6 - len(keys))


def cases(name):
    """A name, and records: a time in microseconds and a report, or None for no report."""
    t, ms = 0, 1000
    for what, sets in (("plain", (0,)), ("Shift", (0x02, 0x20, 0x22)), ("AltGr", (0x40,)), ("AltGr and Shift", (0x42, 0x60)),
                       ("Ctrl, Alt, GUI", (0x01, 0x04, 0x08, 0x10, 0x80, 0x9d, 0x03, 0x44))):
        recs = []
        for mods in sets:
            for k in range(256):
                recs += [(t, press(mods, k)), (t + ms, press(mods))]
                t += 2 * ms
        yield "every key number, " + what, recs
    a, b, c, d = 0x04, 0x05, 0x06, 0x07
    yield "two keys in one report", [(0, press(0, a, b)), (ms, press(0)), (2 * ms, press(0x02, 0, b, 0, 0, 0, a))]
    yield "a key joins the ones held", [(0, press(0, a)), (ms, press(0, a, b)), (2 * ms, press(0, b, a, c)),
                                        (3 * ms, press(0, c)), (4 * ms, press(0, c, a)), (5 * ms, press(0))]
    yield "Shift comes and goes under a key", [(0, press(0, a)), (ms, press(2, a)), (2 * ms, press(0, a)),
                                               (3 * ms, press(2)), (4 * ms, press(2, a))]
    yield "too many keys", [(0, press(0, a, b)), (ms, press(0, 1, 1, 1, 1, 1, 1)), (2 * ms, press(0, a, b, c)),
                            (3 * ms, press(2, 1, 1, 1, 1, 1, 1)), (4 * ms, press(0, a, b, c, d))]
    hold = [(0, press(0, a)), (499000 | 1 << 63, None), (501000 | 1 << 63, None), (502000 | 1 << 63, None)]
    u = 501000
    for step in (31000, 500, 31500, 62500, 31300, 100, 31200):          # the next is due 31,250 after the last
        u += step
        hold.append((u | 1 << 63, None))
    hold += [(u + ms, press(0, a, b)), (u + 400 * ms | 1 << 63, None), (u + 502 * ms | 1 << 63, None),
             (u + 503 * ms, press(0, b)), (u + 540 * ms | 1 << 63, None),              # the first let go: the second goes on
             (u + 541 * ms, press(0, a, b)), (u + 542 * ms, press(0, a)),               # the one that repeats let go
             (u + 2000 * ms | 1 << 63, None), (u + 2001 * ms, press(0)), (u + 4000 * ms | 1 << 63, None)]
    yield "the held key repeats", hold
    yield "a held key types nothing if it has no bytes", [(0, press(0, a)), (ms, press(0, a, 0x29)),
                                                          (600 * ms | 1 << 63, None), (700 * ms | 1 << 63, None)]
    kb = Keyboard(name)
    dead = [(k, m) for m, table in ((0, kb.plain), (0x02, kb.shift), (0x40, kb.altgr or {}))
            for k, v in sorted(table.items()) if v and v.decode() in kb.dead and k != ANSI]
    assert len(dead) == len(kb.dead)
    if dead:
        sp, bs, esc, e, y = 0x2c, 0x2a, 0x29, 0x08, 0x1c
        recs = []
        for dk, dm in dead:                     # Space after each: what still waits is typed alone
            for mods in (0, 0x02, 0x40):
                for k in range(256):
                    recs += [(t, press(dm, dk)), (t + ms, press(dm)), (t + 2 * ms, press(mods, k)), (t + 3 * ms, press(mods)),
                             (t + 4 * ms, press(0, sp)), (t + 5 * ms, press(0))]
                    t += 6 * ms
        yield "every dead key, then every key number", recs
        (k1, m1), (k2, m2) = dead[0], dead[1]
        yield "a dead key, then Space, Backspace, itself, another", [
            (0, press(m1, k1)), (ms, press(m1)), (2 * ms, press(0, sp)), (3 * ms, press(0)),
            (4 * ms, press(m1, k1)), (5 * ms, press(m1)), (6 * ms, press(0, bs)), (7 * ms, press(0)), (8 * ms, press(0, e)),
            (9 * ms, press(0)), (10 * ms, press(m1, k1)), (11 * ms, press(m1)), (12 * ms, press(m1, k1)), (13 * ms, press(m1)),
            (14 * ms, press(0, e)), (15 * ms, press(0)), (16 * ms, press(m1, k1)), (17 * ms, press(m1)),
            (18 * ms, press(m2, k2)), (19 * ms, press(m2)), (20 * ms, press(0, e)), (21 * ms, press(0))]
        yield "a dead key waits through Shift and a key that types nothing", [
            (0, press(m1, k1)), (ms, press(0)), (2 * ms, press(0x02)), (3 * ms, press(0x02, e)), (4 * ms, press(0x20)),
            (5 * ms, press(0)), (6 * ms, press(m1, k1)), (7 * ms, press(m1)), (8 * ms, press(0, esc)), (9 * ms, press(0)),
            (10 * ms, press(0, 0x3a)), (11 * ms, press(0)), (12 * ms, press(0, e)), (13 * ms, press(0)),
            (14 * ms, press(m1, k1, e)), (15 * ms, press(0)), (16 * ms, press(m1, e, k1)), (17 * ms, press(0)),
            (18 * ms, press(0, e)), (19 * ms, press(0))]
        yield "a held dead key does not repeat, the letter after it does", [
            (0, press(m1, k1)), (600 * ms | 1 << 63, None), (700 * ms | 1 << 63, None), (701 * ms, press(m1)),
            (702 * ms, press(0, e)), (1100 * ms | 1 << 63, None), (1203 * ms | 1 << 63, None), (1235 * ms | 1 << 63, None),
            (1300 * ms, press(0)), (1400 * ms, press(m1, k1)), (1401 * ms, press(0)), (1402 * ms, press(0, y + 1)),
            (1903 * ms | 1 << 63, None), (1904 * ms, press(0)), (1905 * ms, press(m1, k1)), (1906 * ms, press(0)),
            (1907 * ms, press(0, sp)), (2408 * ms | 1 << 63, None), (2409 * ms, press(0))]
    wide = [k for k, v in sorted(Keyboard(name).plain.items()) if len(v) == 2][:6]
    if len(wide) >= 4:
        yield "more than the queue holds", [(0, press(0, *wide)), (ms, press(0)), (2 * ms, press(0, a, b, c, d, 0x08, 0x09))]
    else:
        yield "more than the queue holds", [(0, press(0, a, b, c, d, 0x08, 0x09)), (ms, press(0)), (2 * ms, press(0, a))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--run", default="")
    args = ap.parse_args()
    failed = 0
    for name, records in cases(args.layout):
        script = b"".join(struct.pack("<Q", t) + (r or bytes(8)) for t, r in records)
        p = subprocess.run(shlex.split(args.run) + [args.driver], input=script, capture_output=True)
        got = p.stdout.split(b"\0")[:-1]
        kb = Keyboard(args.layout)
        want = [kb.step(t & ~(1 << 63), r) for t, r in records]
        typed = sum(1 for w in want if w)
        if name.startswith("every dead key") and kb.joined != PAIRS[args.layout]:
            failed += 1
            print("  FAIL  %s: the test's own pairs: %d joined, %d counted by hand" % (args.layout, kb.joined, PAIRS[args.layout]))
        if p.returncode or got != want:
            failed += 1
            n = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            print("  FAIL  %s: %-42s status %d, record %d of %d (%s): got %r, want %r" % (
                args.layout, name, p.returncode, n, len(want),
                records[n][1].hex() if n < len(records) and records[n][1] else "no report",
                got[n] if n < len(got) else None, want[n] if n < len(want) else None))
        else:
            print("  ok    %s: %-42s %d reports, %d of them typed%s" % (
                args.layout, name, len(records), typed, ", %d pairs joined" % kb.joined if kb.joined else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
