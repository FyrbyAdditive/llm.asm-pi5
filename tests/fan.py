#!/usr/bin/env python3
"""fan.py --driver build/test/rp1 [--run "qemu-aarch64 -cpu cortex-a76"]: fan.s against the fan's rules in Python.

The driver (tests/rp1.s) puts RAM where RP1's registers are, as the firmware leaves them, calls fan_init and then,
for each record of a case (a time, a temperature for the firmware to give, a speed for RP1's register), fan_poll.
What it gives back has to be: after fan_init, PWM1's clock on and from the crystal with its other bits kept,
channel 3 running at full, low for its duty, and GPIO 45 given to the PWM; and fan_poll, once a second and no
more, feeding the watchdog, asking the firmware for the temperature and setting 30% up to 49.8 C, a tick of 2,048
more for every 16 thousandths of a degree, and full from 72.768 C; and, at its first look and at each where the
fan has stopped or started since the last, setting the cores' rate: 2.4 GHz with the fan still, the limit the
firmware then gives with it turning, and returning the rate the firmware says it set, 0 from every other call."""
import argparse, random, shlex, struct, subprocess, sys

RANGE, FLOOR, SECOND = 2048, 614, 10 ** 9
SLOW, LIMIT = 2400000000, 3000000000            # the driver's firmware: LIMIT and 1,000 more each time it is asked,
                                                # and it sets 7 more than it is asked for
INIT = (0x01000840, 0x80000008, 0x109, RANGE, RANGE, 0x80)


def duty(t):
    return max(FLOOR, min(RANGE, (t - 40000) >> 4))


def want(records):
    out, at, due, asked = list(INIT), RANGE, 0, 0
    limits = sets = rate = ret = 0
    fan = None
    for now, temp, rpm in records:
        took = ret = 0
        if now >= due:
            due, asked, at, took = now + SECOND, asked + 1, duty(temp), 0x80000008
            if fan != (rpm != 0):
                fan, rate = rpm != 0, SLOW
                if fan:
                    rate, limits = LIMIT + 1000 * limits, limits + 1
                sets, ret = sets + 1, rate + 7
        out += [at, took, asked, limits, sets, rate, asked, ret & 0xffffffff, ret >> 32]
    return out


def cases():
    r = random.Random(5)
    yield "as the firmware leaves it", []
    yield "no fan", [(i * SECOND, 30000, 0) for i in range(5)]
    yield "a fan", [(i * SECOND, 30000, 3300) for i in range(5)]
    yield "it stops and starts", [(i * SECOND, 30000, v) for i, v in enumerate(
        (0, 0, 1, 3300, 8400, 0, 0, 0xffffffff, 1 << 31, 0, 256, 65536, 0))]
    yield "between two looks", [(t, 30000, v) for t, v in (
        (0, 3300), (1, 0), (SECOND - 1, 0), (SECOND, 3300), (SECOND + 1, 0), (2 * SECOND - 1, 3300),
        (2 * SECOND, 0), (2 * SECOND + 1, 3300), (3 * SECOND - 1, 3300), (3 * SECOND, 0))]
    curve = (0, 20000, 39999, 40000, 49807, 49823, 49824, 49839, 49840, 49856, 55000, 60000, 67500, 72751, 72752,
             72767, 72768, 72784, 75000, 85000, 110000, 2 ** 31 - 1)
    yield "the curve, a second apart", [(i * SECOND, t, 8000) for i, t in enumerate(curve)]
    yield "the curve, from the top", [(i * SECOND, t, 8000) for i, t in enumerate(reversed(curve))]
    yield "once a second", [(t, c, 5000) for t, c in (
        (5 * SECOND, 60000), (5 * SECOND + 1, 80000), (5 * SECOND + SECOND // 2, 80000), (6 * SECOND - 1, 80000),
        (6 * SECOND, 70000), (6 * SECOND + 1, 45000), (7 * SECOND - 1, 45000), (7 * SECOND, 45000),
        (60 * SECOND, 65000), (60 * SECOND, 30000))]
    yield "the first look, at time 0", [(0, 66000, 0), (1, 30000, 0)]
    yield "a long time on", [(2 ** 62, 66000, 0), (2 ** 62 + SECOND - 1, 30000, 0), (2 ** 62 + SECOND, 30000, 0)]
    for n in range(4):
        now, recs = r.randrange(10 * SECOND), []
        for _ in range(500):
            now += r.choice((1, 1000, SECOND // 3, SECOND - 1, SECOND, SECOND + 1, 3 * SECOND))
            recs.append((now, r.randrange(25000, 95000), r.choice((0, 0, 1, r.randrange(10000)))))
        yield "at random, %d" % n, recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--run", default="")
    args = ap.parse_args()
    failed = 0
    for name, records in cases():
        script = b"".join(struct.pack("<QII", *x) for x in records)
        p = subprocess.run(shlex.split(args.run) + [args.driver], input=script, capture_output=True)
        got = list(struct.unpack("<%dI" % (len(p.stdout) // 4), p.stdout[:len(p.stdout) // 4 * 4]))
        w = want(records)
        if p.returncode or got != w:
            failed += 1
            n = next((i for i, (a, b) in enumerate(zip(got, w)) if a != b), min(len(got), len(w)))
            print("  FAIL  %-28s status %d, word %d of %d: got %s, want %s" % (
                name, p.returncode, n, len(w), got[n:n + 4], w[n:n + 4]))
        else:
            print("  ok    %-28s %d looks" % (name, len(records)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
