#!/usr/bin/env python3
"""frames.py --driver build/test/ser [--run "qemu-aarch64 -cpu cortex-a76"]: serial.s against the protocol in Python.

The driver (tests/ser.s) is serial.s with a script for its UART: words that are a byte each, or 0x100 where the
UART says it has lost bytes, and marks where the port is polled, idle (serial_idle) or during a generation
(serial_busy). Every byte serial.s sends has to be what the rules of docs/DESIGN.md, section 9, give: READY at the
start; each frame's answer, idle and busy; a frame that fails refused with BAD_FRAME at its zero; and each time the
UART has lost bytes, BAD_FRAME at once, and BAD_FRAME again at the next zero, whatever came before it. An idle
poll ends with the first frame that ends; one during a generation takes up to 16, or up to a CANCEL. The driver's
generation polls once, as a real one does every forward pass, and its DONE says whether that poll saw a CANCEL.
What QEMU's UART never does, losing bytes, is here."""
import argparse, os, random, shlex, struct, subprocess, sys, zlib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import llmserial as L       # noqa: E402

BUSY, IDLE, LOST = 0xffff, 0xfffe, 0x100
WIRE_MAX = 2058
READY = L.encode_frame(L.READY, bytes([1, 4]) + struct.pack("<H", 2048))


def error(code):
    return L.encode_frame(L.ERROR, bytes([code]))


def decode(wire):
    """serial.s's way through the bytes between two zeros: (type, body), or None."""
    out, i = bytearray(), 0
    while True:
        code = wire[i]
        i += 1
        if i + code - 1 > len(wire):
            return None
        out += wire[i:i + code - 1]
        i += code - 1
        if i >= len(wire):
            break
        if code != 0xff:
            out.append(0)
    n = len(out) - 5
    if n < 0 or n > L.BODY_MAX or zlib.crc32(bytes(out[:n + 1])) != struct.unpack_from("<I", out, n + 1)[0]:
        return None
    assert L.decode_frame(bytes(wire)) == (out[0], bytes(out[1:n + 1]))     # the host library's way agrees
    return out[0], bytes(out[1:n + 1])


def want(words):
    out, held, n, queue = bytearray(READY), bytearray(), 0, []

    def frame():
        """What the UART has, up to the end of one frame: (type, body); False, refused; None, nothing whole waits."""
        nonlocal n
        while queue:
            q = queue.pop(0)
            if q == LOST:
                out.extend(error(L.BAD_FRAME))
                n = WIRE_MAX + 1
                continue
            if q:
                if n < WIRE_MAX:
                    held[n:] = bytes([q])
                n += 1
                continue
            size, n = n, 0
            if size == 0:
                continue
            f = decode(held[:size]) if size <= WIRE_MAX else None
            if not f:
                out.extend(error(L.BAD_FRAME))
            return f or False
        return None

    def busy(cancel):
        """A poll during a generation: what a CANCEL in it answers, or 0."""
        for _ in range(16):
            f = frame()
            if f is None:
                break
            if f and f[0] == L.CANCEL:
                return cancel
            if f:
                out.extend(error(L.BUSY))
        return 0

    for w in words:
        if w < IDLE:
            queue.append(w)
            continue
        if w == BUSY:
            busy(0)
            continue
        f = frame()
        if not f or f[0] == L.CANCEL:
            continue
        kind, body = f
        if kind == L.PING:
            out += error(L.BAD_BODY) if body else READY
        elif kind != L.GENERATE:
            out += error(L.BAD_TYPE)
        elif len(body) < 17 or struct.unpack_from("<H", body)[0] > 3:
            out += error(L.BAD_BODY)
        else:
            flags, max_tokens = body[0] | 4, struct.unpack_from("<H", body, 2)[0]
            text = body[16:]
            out += L.encode_frame(L.DONE, struct.pack("<IHH", len(text), max_tokens, flags) + body[4:12] +
                                  struct.pack("<II", sum(text) & 0xffffffff, 0x44332210 | busy(1)))
    return bytes(out)


def uart(stream, rng, big=0.3):
    """The stream as a UART of 32 bytes hands it over, polled now idle, now busy, sometimes too late: then the 32
    it held, at times a few of the bytes that came after the gap while those were taken, and its word for the loss."""
    words, i = [], 0
    while i < len(stream):
        k = rng.randrange(33, 400) if rng.random() < big else rng.randrange(1, 33)
        got = stream[i:i + k]
        i += k
        chunk = list(got[:32])
        if len(got) > 32:
            chunk += list(got[max(32, len(got) - rng.randrange(0, 12)):] if rng.random() < 0.5 else b"") + [LOST]
        words += chunk + [rng.choice((BUSY, IDLE))] * rng.randrange(1, 3)
    return words + [IDLE] * 4


def gen(text=b"hi", flags=1, reserved=0, max_tokens=4, temp=0.0, top_p=0.95, seed=0):
    return struct.pack("<BBHffI", flags, reserved, max_tokens, temp, top_p, seed) + text


def polled(wire, mark, every=10 ** 9):
    """Bytes with a poll after each `every` of them and four at the end."""
    words = []
    for i in range(0, len(wire), every):
        words += list(wire[i:i + every]) + [mark]
    return words + [mark] * 4


def cases():
    r = random.Random(11)
    ping, cancel = L.encode_frame(L.PING), L.encode_frame(L.CANCEL)
    largest = L.encode_frame(L.GENERATE, gen(b"ab " * (L.TEXT_MAX // 3) + b"c"))
    frames = [ping, cancel, L.encode_frame(L.PING, b"x"), L.encode_frame(L.GENERATE), L.encode_frame(L.GENERATE, gen(b"")),
              L.encode_frame(L.GENERATE, gen()), L.encode_frame(L.GENERATE, gen(flags=3, max_tokens=65535, temp=0.7)),
              L.encode_frame(L.GENERATE, gen(flags=4)), L.encode_frame(L.GENERATE, gen(reserved=1)), largest,
              L.encode_frame(L.GENERATE, gen(bytes(range(256)) * 7)), L.encode_frame(0), L.encode_frame(0x7f, b"abc"),
              L.encode_frame(L.READY), L.encode_frame(0xff, bytes(L.BODY_MAX)), L.encode_frame(5, b"\xff" * L.BODY_MAX)]
    bad = [L.cobs_encode(bytes([L.PING]) + b"\x12\x34\x56\x78") + b"\0", b"\x09\x03\x01\0", L.cobs_encode(b"\x03\x01\x02\x03") + b"\0",
           b"\x55" * 5000 + b"\0", b"\x01\0", b"\xff" * WIRE_MAX + b"\0", b"\xff" * (WIRE_MAX + 1) + b"\0",
           L.cobs_encode(bytes(L.BODY_MAX + 2) + b"abcd") + b"\0"]
    yield "nothing", [IDLE, BUSY, IDLE]
    yield "every frame, idle", [w for f in frames for w in polled(f, IDLE)]
    yield "every frame, busy", [w for f in frames for w in polled(f, BUSY)]
    yield "every frame, a byte a poll", [w for f in frames[:9] for w in polled(f, r.choice((IDLE, BUSY)), 1)]
    yield "frames that fail", [w for f in bad for w in polled(f, IDLE)] + [w for f in bad for w in polled(f, BUSY, 7)]
    yield "one poll, many frames", list(b"".join(frames[:9])) + [IDLE] * 12 + list(b"\0\0\0" + ping + b"\0" + cancel + ping) + [BUSY] * 6
    one = frames[5]
    yield "one busy poll, 16 frames and more", list(ping * 15) + [BUSY] + list(ping * 16) + [BUSY] + list(ping * 17) + [BUSY] * 2 + \
        list(b"\x01\0" * 40) + [BUSY] * 4 + list((b"\x01\0" + ping) * 9 + cancel + ping) + [BUSY] * 3 + [IDLE] * 3 + \
        list(b"\x01\0" * 17 + ping) + [BUSY, IDLE, IDLE]
    yield "a generation's poll", list(one + ping + ping) + [IDLE] * 2 + list(one + ping + cancel + ping + cancel) + [IDLE] * 4 + \
        list(one + cancel) + [IDLE] * 2 + list(one + b"\x01\0" + cancel + one) + [IDLE] * 3 + list(one + ping * 16 + cancel) + [IDLE] * 3 + \
        list(one + ping * 15 + cancel + one) + [IDLE] * 3 + list(one + one + cancel) + [IDLE] * 3
    def lost(wire, at):
        """The bytes, with the UART's word for a loss before each of those at the places in `at`."""
        return [w for i, b in enumerate(wire) for w in ([LOST] if i in at else []) + [b]]
    yield "bytes lost in a frame", lost(ping, {0}) + [IDLE] * 3 + lost(largest, {40}) + [BUSY] * 3 + polled(ping, IDLE)
    yield "lost, and its zero with them", lost(largest[:-1], {0, 32, 64, 96}) + [BUSY] * 2 + polled(cancel, BUSY) + polled(ping, IDLE)
    yield "lost, then a zero first", lost(largest[:500], {32}) + [BUSY] * 2 + polled(b"\0" + cancel, BUSY) + polled(ping, IDLE)
    yield "lost before a zero", lost(ping, {len(ping) - 1}) + [IDLE] * 3 + polled(ping, IDLE) + lost(b"\0", {0}) + [IDLE] * 2 + polled(ping, IDLE)
    yield "lost between two frames", list(ping) + [LOST] + list(ping + ping) + [IDLE] * 4 + list(cancel) + [LOST] + list(b"\0" + ping) + [BUSY, IDLE, IDLE]
    yield "lost after too many bytes", list(b"\x55" * 3000) + [IDLE] + lost(b"\x55" * 64 + b"\0", {0, 32}) + [IDLE] * 3 + polled(ping, IDLE)
    yield "lost at the last byte that fits", list(b"\x55" * WIRE_MAX) + [IDLE] + lost(b"\x55\0", {0}) + [IDLE] * 3 + polled(ping, IDLE)
    yield "lost, and then nothing", list(largest[:32]) + [LOST, BUSY, BUSY] + polled(ping, IDLE) + polled(ping, IDLE)
    yield "lost, nothing, then a zero first", list(largest[:32]) + [LOST, BUSY, BUSY] + polled(b"\0" + cancel, BUSY) + polled(ping, IDLE)
    yield "lost in a generation's poll", list(one) + lost(ping + ping, {0, 7}) + [IDLE] * 4 + list(one + largest[:20]) + [LOST, IDLE] + \
        polled(b"\0" + cancel, IDLE) + list(one) + [LOST] + list(cancel) + [IDLE] * 3 + list(one) + lost(b"\0" + cancel, {0}) + [IDLE] * 3
    yield "lost with nothing collected", [LOST, IDLE, LOST, LOST, IDLE] + polled(ping, IDLE) + polled(ping, IDLE)
    yield "lost at every byte", lost(ping + cancel + ping, set(range(64))) + [IDLE] * 30
    for n in range(6):
        stream = bytearray()
        for _ in range(300):
            f = bytearray(r.choice(frames + bad) if r.random() < 0.8 else bytes(r.randrange(256) for _ in range(r.randrange(60))))
            if f and r.random() < 0.15:
                f[r.randrange(len(f))] ^= 1 << r.randrange(8)
            stream += f
        yield "a UART of 32 bytes, %d" % n, uart(bytes(stream), r, big=(0, 0.05, 0.3, 0.3, 0.6, 1)[n])
    for n in range(3):
        yield "words at random, %d" % n, [r.choice((BUSY, IDLE)) if r.random() < 0.05 else
                                           LOST if r.random() < (0.002, 0.02, 0.2)[n] else
                                           0 if r.random() < 0.05 else r.randrange(256)
                                           for _ in range(60000)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--run", default="")
    args = ap.parse_args()
    failed = 0
    for name, words in cases():
        p = subprocess.run(shlex.split(args.run) + [args.driver], input=struct.pack("<%dH" % len(words), *words), capture_output=True)
        w = want(words)
        if p.returncode or p.stdout != w:
            failed += 1
            n = next((i for i, (a, b) in enumerate(zip(p.stdout, w)) if a != b), min(len(p.stdout), len(w)))
            print("  FAIL  %-30s status %d, byte %d: got %d bytes %s, want %d bytes %s" % (
                name, p.returncode, n, len(p.stdout), p.stdout[n:n + 8].hex(), len(w), w[n:n + 8].hex()))
        else:
            print("  ok    %-30s %d words, %d bytes sent, %d frames" % (name, len(words), len(w), w.count(b"\0")))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
