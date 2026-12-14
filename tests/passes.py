#!/usr/bin/env python3
"""Does this board compute the same thing twice? A bench tool, not in `make test`.

A copy of the tree is built with a probe after every turn's statistics: one
forward pass of --rows rows at the conversation's end, with its logits, done
--passes times, and every number of it compared with the first time's. The
arithmetic has no chance in it, so one difference is the board's fault: a
clock rate its voltage does not hold shows here long before a wrong token
does (docs/RPI5.md, 13 Dec 2026). A recorded conversation (tests/expected/
chat/) is typed first, to have a context, and its tokens are compared too.

The probe's lines, kept in the log:
  CRC ...                 the Pi: the model and its three copies, CRC-32
  X<pass>                 the rows' hidden states differ from the first pass's
  !<pass> <row> <words> <index> <new|first> ...
                          that row's logits differ: how many, and the first seven
  ST <passes> <differing checks> [F<clock changes> T<chip, 1/1000 C>]

Usage: passes.py --port /dev/ttyUSB0 --log tests/logs/NAME.log [--clock MHz]
                 [--fan DUTY] [--rows 3] [--passes 2000] [--chat edit]
       passes.py --kvm --log FILE ...          the same under QEMU with KVM
--clock asks the firmware for that rate in place of the limit (2400: as if no
fan turned); --fan holds the fan's duty, of 2048.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import types
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import qemu

# After the statistics' last line (kernel.s). Lines marked PI are the Pi's alone.
PROBE = r"""        ldr     x0, [x19, #CTX_MAX_SEQ]
        bl      put_u64
        mov     w0, #'\n'
        bl      con_putc
PI      bl      crcs
        bl      stress
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

stress: stp     x29, x30, [sp, #-208]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x26, x27, [sp, #64]
        str     x28, [sp, #80]
        adrl    x19, g_ctx
        ldr     x20, [x25, #O_POS]
        mov     x21, #0
        mov     x22, #0
        mov     x23, #0
        ldr     x9, [x19, #CTX_MAX_SEQ]
        add     x10, x20, #3
        cmp     x10, x9
        b.hi    9f
        cmp     x20, #3
        b.lo    9f
        adrl    x9, g_sref
        ldr     x28, [x9]
        cbnz    x28, 1f
        ldr     x0, [x19, #CTX_VOCAB]
        mov     x1, #4 * ROWS
        mul     x0, x0, x1
        bl      arena_alloc
        adrl    x9, g_sref
        str     x0, [x9]
        mov     x28, x0
1:
PI      bl      fan_poll
        ldr     x0, [x19, #CTX_HIST]
        add     x0, x0, x20, lsl #2
        sub     x0, x0, #12
        mov     x1, #ROWS
        mov     x2, x20
        mov     x3, #4
        bl      forward_n
        mov     w27, #-1
        ldr     x9, [x19, #CTX_X]
        ldr     x10, [x19, #CTX_ROW]
        ldr     x11, [x19, #CTX_DIM]
        mov     x12, #ROWS
2:      mov     x13, #0
3:      ldr     w14, [x9, x13, lsl #2]
        crc32w  w27, w27, w14
        add     x13, x13, #1
        cmp     x13, x11
        b.lo    3b
        add     x9, x9, x10
        subs    x12, x12, #1
        b.ne    2b
        cbnz    x21, 31f
        mov     w23, w27
31:     cmp     w27, w23
        b.eq    32f
        add     x22, x22, #1
        mov     w0, #'X'
        bl      con_putc
        mov     x0, x21
        bl      put_u64
        mov     w0, #'\n'
        bl      con_putc
32:     mov     x26, #0
4:      mov     x0, x26
        mov     x1, #2
        bl      row_logits
        ldr     x9, [x19, #CTX_LOGITS]
        ldr     x11, [x19, #CTX_VOCAB]
        mul     x10, x26, x11
        add     x10, x28, x10, lsl #2
        mov     x13, #0
        mov     x24, #0
        add     x16, sp, #96
5:      ldr     w14, [x9, x13, lsl #2]
        cbnz    x21, 51f
        str     w14, [x10, x13, lsl #2]
51:     ldr     w15, [x10, x13, lsl #2]
        cmp     w14, w15
        b.eq    52f
        add     x24, x24, #1
        cmp     x24, #7
        b.hi    52f
        stp     w13, w13, [x16], #8
        stp     w14, w15, [x16], #8
52:     add     x13, x13, #1
        cmp     x13, x11
        b.lo    5b
        cbz     x24, 6f
        add     x22, x22, #1
        mov     w0, #'!'
        bl      con_putc
        mov     x0, x21
        bl      put_u64
        mov     w0, #' '
        bl      con_putc
        mov     x0, x26
        bl      put_u64
        mov     w0, #' '
        bl      con_putc
        mov     x0, x24
        bl      put_u64
        mov     x27, #0
53:     add     x16, sp, #96
        add     x16, x16, x27, lsl #4
        ldr     w0, [x16]
        bl      put_hex
        add     x16, sp, #96
        add     x16, x16, x27, lsl #4
        ldr     x0, [x16, #8]
        bl      put_hex
        add     x27, x27, #1
        cmp     x27, x24
        ccmp    x27, #7, #2, lo
        b.lo    53b
        mov     w0, #'\n'
        bl      con_putc
6:      add     x26, x26, #1
        cmp     x26, #ROWS
        b.lo    4b
        add     x21, x21, #1
        mov     x9, #ITERS
        cmp     x21, x9
        b.lo    1b
9:      mov     w0, #'S'
        bl      con_putc
        mov     w0, #'T'
        bl      con_putc
        mov     w0, #' '
        bl      con_putc
        mov     x0, x21
        bl      put_u64
        mov     w0, #' '
        bl      con_putc
        mov     x0, x22
        bl      put_u64
PI      mov     w0, #' '
PI      bl      con_putc
PI      mov     w0, #'F'
PI      bl      con_putc
PI      adrl    x9, g_fan
PI      ldr     w0, [x9, #12]
PI      bl      put_u64
PI      mov     w0, #' '
PI      bl      con_putc
PI      mov     w0, #'T'
PI      bl      con_putc
PI      mov     w0, #0x0006
PI      movk    w0, #3, lsl #16
PI      mov     w1, #0
PI      mov     w2, #0
PI      bl      mbox
PI      mov     w0, w1
PI      bl      put_u64
        mov     w0, #'\n'
        bl      con_putc
        ldr     x28, [sp, #80]
        ldp     x26, x27, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #208
        ret

PI crcs:   stp     x29, x30, [sp, #-48]!
PI      stp     x19, x20, [sp, #16]
PI      stp     x21, x22, [sp, #32]
PI      adrl    x9, g_initrd
PI      ldp     x19, x20, [x9]
PI      sub     x20, x20, x19
PI      and     x20, x20, #~7
PI      adrl    x9, g_gap
PI      ldr     x21, [x9]
PI      mov     x22, #0
PI      mov     w0, #'C'
PI      bl      con_putc
PI      mov     w0, #'R'
PI      bl      con_putc
PI      mov     w0, #'C'
PI      bl      con_putc
PI 1:      madd    x9, x22, x21, x19
PI      add     x10, x9, x20
PI      mov     w0, #-1
PI 2:      ldr     x11, [x9], #8
PI      crc32x  w0, w0, x11
PI      cmp     x9, x10
PI      b.lo    2b
PI      mvn     w0, w0
PI      bl      put_hex
PI      add     x22, x22, #1
PI      cmp     x22, #4
PI      b.lo    1b
PI      mov     w0, #'\n'
PI      bl      con_putc
PI      ldp     x21, x22, [sp, #32]
PI      ldp     x19, x20, [sp, #16]
PI      ldp     x29, x30, [sp], #48
PI      ret
"""


def edit(path, old, new):
    s = open(path).read()
    if s.count(old) != 1:
        sys.exit(f"passes.py: {os.path.basename(path)} no longer has the lines this tool changes:\n{old}")
    open(path, "w").write(s.replace(old, new))


def build(args, board):
    """The tree copied to build/passes/, the probe added, the image made."""
    w = os.path.join(ROOT, "build", "passes")
    shutil.rmtree(w, ignore_errors=True)
    subprocess.run(["rsync", "-a", "--exclude", "build", "--exclude", "models", "--exclude", ".git",
                    "--exclude", "tests/logs", ROOT + "/", w + "/"], check=True)
    pi = board == "rpi5"
    lines = []
    for l in PROBE.split("\n"):
        if l.startswith("PI"):
            if not pi:
                continue
            l = l[3:] if l[2:3] == " " and not l.startswith("PI  ") else "  " + l[2:]
        lines.append(l)
    probe = "\n".join(lines).replace("ROWS", str(args.rows)).replace("ITERS", str(args.passes))
    k = os.path.join(w, "kernel.s")
    edit(k, """        ldr     x0, [x19, #CTX_MAX_SEQ]
        bl      put_u64
        mov     w0, #'\\n'
        bl      con_putc
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
""", probe)
    edit(k, "g_opt:          .space  O_SIZE\n", "g_opt:          .space  O_SIZE\ng_sref:         .space  8\n")
    if pi:
        f = os.path.join(w, "fan.s")
        x = "        str     w13, [x10, #8]\n"                 # the clock's changes, counted
        edit(f, x, x + "        ldr     w14, [x10, #12]\n        add     w14, w14, #1\n        str     w14, [x10, #12]\n")
        edit(f, "g_fan:  .space  8", "        .global g_fan\ng_fan:  .space  8")
        if args.fan is not None:
            x = "        csel    w1, w1, w9, lt\n"
            edit(f, x, x + f"        mov     w1, #{args.fan}\n")
        if args.clock == 2400:
            edit(f, "        cbz     w1, 2f\n", "        b       2f\n")
        elif args.clock:
            hz = args.clock * 1000000
            edit(f, "        bl      mbox\n        mov     w2, w1\n",
                 f"        bl      mbox\n        mov     w2, #{hz & 0xffff:#x}\n        movk    w2, #{hz >> 16:#x}, lsl #16\n")
    r = subprocess.run(["make", "-s", "BOARD=" + board], cwd=w, capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr[-2000:])
    return os.path.join(w, "build", board, "image.img")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--kvm", action="store_true")
    ap.add_argument("--log", required=True)
    ap.add_argument("--clock", type=int)
    ap.add_argument("--fan", type=int)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--passes", type=int, default=2000)
    ap.add_argument("--chat", default="edit")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "qwen3-0.6b-q8_0.asmbin"))
    args = ap.parse_args()
    if not 1 <= args.rows <= 3 or bool(args.port) == args.kvm:
        ap.error("--port or --kvm; --rows 1 to 3")
    there = os.path.join(HERE, "expected", os.environ.get("REFS", ""), "chat")
    c = [c for c in json.load(open(os.path.join(there, "MANIFEST.json")))["chats"] if c["name"] == args.chat][0]
    want = open(os.path.join(there, c["name"] + ".tok")).read().split("\n")[:-1]
    bootargs = f"max_tokens={c['max_tokens']} think={int(c['think'])} print_tokens=1" + (f" ctx={c['ctx']}" if c["ctx"] else "")
    image = build(args, "virt" if args.kvm else "rpi5")
    if args.kvm:
        a = types.SimpleNamespace(image=image, model=args.model)
        out, _ = qemu.boot(a, "virt", qemu.KVM, 4, bootargs, lines=c["lines"] + ["/halt"], timeout=7200)
        open(args.log, "ab").write(out)
    else:
        import hw
        data = open(image, "rb").read()
        shim = open(os.path.join(ROOT, "build", "rpi5", "shim.img"), "rb").read()
        board = hw.Board(args.port, args.log)
        board.note("passes.py %s: crc32 %08x, %s" % (" ".join(sys.argv[1:]), zlib.crc32(data), time.strftime("%Y-%m-%d %H:%M:%S")))
        if not board.to_loader():
            print("  FAIL  the board is not at its loader")
            return 1
        out = board.talk(data, shim, bootargs + " threads=4", c["lines"], 60 + args.passes)
        board.to_loader()
    got = [g[k] for g in qemu.turns(out) for k in ("prompt", "gen")]
    st = re.findall(rb"\nST (\d+) (\d+)([^\n]*)", out)
    passes, bad = sum(int(a) for a, _, _ in st), sum(int(b) for _, b, _ in st)
    crc = set(re.findall(rb"\nCRC([^\n]*)", out))
    clock = re.search(rb"clock : (\d+) MHz", out)
    ok = got == want and bad == 0 and len(st) == len(c["lines"]) and len(crc) <= 1
    print(f"  {'ok  ' if ok else 'FAIL'}  {c['name']:12s} {clock.group(1).decode() + ' MHz  ' if clock else ''}"
          f"tokens {'the oracle\'s' if got == want else 'DIFFER'}; {passes} passes of {args.rows} rows, "
          f"{bad} checks differ ({len(re.findall(rb'\nX[0-9]+\n', out))} in the rows' x); a turn: "
          + ", ".join(b.decode() + t.decode() for _, b, t in st) + ("; the model's CRCs vary" if len(crc) > 1 else ""), flush=True)
    return int(not ok)


if __name__ == "__main__":
    sys.exit(main())
