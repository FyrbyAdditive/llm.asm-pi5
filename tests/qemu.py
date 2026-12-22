#!/usr/bin/env python3
"""Boot the image in QEMU and compare what it generates with the oracle.

Each configuration is a machine (accelerator, entry level, cores) and a set of
checks:
  batch    one boot per parity prompt, given in bootargs with shutdown=1
  session  one boot, driven through the console: two reference prompts with
           /clear and /think between them, then a follow-up turn in the same
           conversation, then /halt
  chat     one boot per recorded conversation (tests/expected/chat/), typed
           at the console turn by turn: every turn's tokens are the oracle's
  errors   boots that must stop with a message: no model, and too little RAM

Usage: qemu.py --image build/virt/image.img --model models/....asmbin
               [--config name[,name]] [--list]
"""
import argparse
import json
import os
import re
import select
import struct
import subprocess
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
# The oracle's recordings: tests/expected, or for another model the directory
# under it that REFS names (the Makefile sets REFS=1.7b for MODEL=1.7b).
REFS = os.path.join(HERE, "expected", os.environ.get("REFS", ""))
EXPECTED = os.path.join(REFS, "parity")

KVM = ["-accel", "kvm", "-cpu", "host"]
TCG = ["-accel", "tcg,thread=multi", "-cpu", "cortex-a76"]
# name: (machine, accelerator, cores, checks, prompts for batch or None for all)
CONFIGS = {
    "kvm-el1-1":  ("virt", KVM, 1, ["batch"], None),
    "kvm-el1-4":  ("virt", KVM, 4, ["batch", "session", "chat", "errors"], None),
    "kvm-el1-7":  ("virt", KVM, 7, ["batch"], ["en-concise-64"]),
    "a76-el1-4":  ("virt", TCG, 4, ["batch"], None),
    "a76-el2-4":  ("virt,virtualization=on", TCG, 4, ["batch", "session", "chat"], None),
    "a76-el2-1":  ("virt,virtualization=on", TCG, 1, ["batch"], ["en-concise-64"]),
    "a76-el1-1":  ("virt", TCG, 1, ["batch"], ["en-concise-64"]),
}
DEFAULT = ["kvm-el1-1", "kvm-el1-4", "kvm-el1-7"]
SLOW_CHATS = ["edit", "trip-full"]             # the ones an emulated CPU is given
PROMPT = b"asm-llm> "


def expected(name):
    return {
        "text": open(os.path.join(EXPECTED, name + ".txt"), "rb").read(),
        "prompt": open(os.path.join(EXPECTED, name + ".prompt_tok")).read().strip(),
        "gen": open(os.path.join(EXPECTED, name + ".gen_tok")).read().strip(),
    }


INITRD_MOST = 0x7ffff000    # what QEMU (8.2) reads of an initrd: one read(), and Linux gives a call no more
PIECE = 1 << 30
MODEL_AT = 0x40000000 + (132 << 20)     # QEMU puts an initrd 128 MiB up in RAM, and with none the device tree there
TREES = {}


def with_model(image, model, machine):
    """QEMU's arguments that put the model in RAM where the image finds it. A
    file that -initrd can read is the initrd. A longer one (Qwen3-4B's) goes in
    as pieces of 1 GiB under build/virt-model/, each through a loader device,
    with a device tree that names where they lie as the initrd: QEMU's own
    tree for this machine, dumped, with those two properties' values changed.
    The Makefile's `run` asks for the same."""
    size = os.path.getsize(model)
    if size <= INITRD_MOST:
        return ["-initrd", model]
    stem = os.path.join(HERE, "..", "build", "virt-model", os.path.basename(model))
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    cmd = []
    for i in range(-(-size // PIECE)):
        piece, n = f"{stem}.{i}", min(PIECE, size - i * PIECE)
        if not (os.path.exists(piece) and os.path.getsize(piece) == n and os.path.getmtime(piece) >= os.path.getmtime(model)):
            with open(model, "rb") as f, open(piece, "wb") as g:
                f.seek(i * PIECE)
                g.write(f.read(n))
        cmd += ["-device", f"loader,file={piece},addr={MODEL_AT + i * PIECE:#x},force-raw=on"]
    key = " ".join(machine)
    if key not in TREES:
        TREES[key] = f"{stem}.{zlib.crc32(key.encode()):08x}.dtb"
        subprocess.run(["qemu-system-aarch64", *machine, "-display", "none", "-kernel", image, "-initrd", image,
                        "-machine", "dumpdtb=" + TREES[key]], check=True, stderr=subprocess.DEVNULL)
        b = bytearray(open(TREES[key], "rb").read())
        o_struct, o_strings = struct.unpack_from(">2I", b, 8)
        want = {"linux,initrd-start": MODEL_AT, "linux,initrd-end": MODEL_AT + size}
        p = o_struct
        while want:
            token, = struct.unpack_from(">I", b, p)             # 1: a node and its name; 3: a property; 9: the end
            p += 4
            if token == 1:
                p = (b.index(b"\0", p) + 4) & ~3
            elif token == 3:
                n, name = struct.unpack_from(">2I", b, p)
                name = bytes(b[o_strings + name:b.index(b"\0", o_strings + name)]).decode()
                if name in want:
                    struct.pack_into(">Q", b, p + 8, want.pop(name))
                p = (p + 8 + n + 3) & ~3
            elif token == 9:
                raise SystemExit("qemu.py: QEMU's device tree has no " + ", ".join(want))
        open(TREES[key], "wb").write(b)
    return cmd + ["-dtb", TREES[key]]


def boot(args, machine, accel, cores, bootargs, lines=(), timeout=3600, ram="4G", model=True, until=None):
    """Run QEMU to power-off. Each of `lines` is typed when the console next
    shows its prompt, as a person would. With `until`, stop as soon as the
    console has shown those bytes (for a boot that ends in a halt, not a
    power-off). Returns the console log and seconds."""
    cmd = ["qemu-system-aarch64", "-M", machine, *accel, "-smp", str(cores), "-m", ram]
    cmd += with_model(args.image, args.model, cmd[1:]) if model else []
    cmd += ["-display", "none", "-serial", "stdio", "-monitor", "none", "-kernel", args.image, "-append", bootargs]
    t = time.time()
    q = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
    out, todo, seen = b"", list(lines), 0
    while time.time() - t < timeout:
        if not select.select([q.stdout], [], [], 1.0)[0]:
            continue
        chunk = q.stdout.read(4096)
        if not chunk:
            break
        out += chunk
        if until and until in out:
            break
        if todo and out.count(PROMPT) > seen:
            seen = out.count(PROMPT)
            q.stdin.write(todo.pop(0).encode() + b"\r")
    q.kill()
    q.wait()
    return out.replace(b"\r", b""), time.time() - t


def turns(out):
    """Every generation in a console log: prompt tokens, reply bytes, generated tokens."""
    pat = re.compile(rb"PROMPT_TOKENS:([0-9,]*)\n(.*?)GEN_TOKENS:([0-9,]*)\n", re.S)
    return [{"prompt": m.group(1).decode(), "text": m.group(2), "gen": m.group(3).decode()}
            for m in pat.finditer(out)]


def differs(got, want, cut=False):
    """What of a generation is not as recorded. cut: the recording ends at its
    max_tokens and this boot allows more, so the reply has only to begin with it."""
    if cut:
        got = dict(got, text=got["text"][:len(want["text"]) - 1] + b"\n",
                   gen=",".join(got["gen"].split(",")[:want["gen"].count(",") + 1]))
    return [k for k in ("prompt", "text", "gen") if got[k] != want[k]]


def quote(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default=",".join(DEFAULT))
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        print("\n".join(CONFIGS))
        return
    prompts = json.load(open(os.path.join(EXPECTED, "MANIFEST.json")))["prompts"]
    failed = False

    for name in args.config.split(","):
        machine, accel, cores, checks, only = CONFIGS[name]
        if "batch" in checks:
            for p in prompts:
                if only and p["name"] not in only:
                    continue
                bootargs = (f"prompt={quote(p['prompt'])} max_tokens={p['max_tokens']} "
                            f"think={int(p['think'])} print_tokens=1 shutdown=1")
                out, secs = boot(args, machine, accel, cores, bootargs)
                got = turns(out)
                online = re.search(rb"cores : (\d+) online of (\d+)", out)
                bad = differs(got[0], expected(p["name"])) if len(got) == 1 else ["no generation"]
                if not online or int(online.group(1)) != cores:
                    bad.append("cores online: " + (online.group(0).decode() if online else "?"))
                failed |= bool(bad)
                print(f"  {'FAIL' if bad else 'ok  '}  {name:10s} batch    {p['name']:16s} "
                      f"{secs:6.1f} s  {'differs: ' + ', '.join(bad) if bad else ''}", flush=True)
                if bad and len(got) != 1:
                    sys.stdout.write(out.decode(errors="replace")[-600:] + "\n")
        if "session" in checks:
            a, b = prompts[1], prompts[4]           # en-concise-64, think-mode-192
            script = [a["prompt"], "/clear", "/think", b["prompt"], "/nothink", "And 18 * 23?", "/halt"]
            out, secs = boot(args, machine, accel, cores, "max_tokens=192 print_tokens=1", lines=script)
            got = turns(out)
            bad = []
            if len(got) != 3:
                bad.append(f"{len(got)} generations, want 3")
            else:
                bad += ["turn 1: " + k for k in differs(got[0], expected(a["name"]), a["gen_tokens"] == a["max_tokens"])]
                bad += ["turn 2: " + k for k in differs(got[1], expected(b["name"]))]
                ctx = [int(m) for m in re.findall(rb"ctx=(\d+)/", out)]
                # turn 3 continues turn 2's conversation: its position must be past turn 2's
                if not (len(ctx) == 3 and ctx[2] > ctx[1] and got[2]["gen"]):
                    bad.append(f"turn 3 did not continue the conversation (ctx {ctx})")
            for need in (b"[chat] history cleared", b"[mode] think=1", b"[mode] think=0"):
                if need not in out:
                    bad.append("missing " + need.decode())
            failed |= bool(bad)
            print(f"  {'FAIL' if bad else 'ok  '}  {name:10s} session  3 turns, 4 commands  "
                  f"{secs:6.1f} s  {'; '.join(bad)}", flush=True)
            if bad:
                sys.stdout.write(out.decode(errors="replace")[-1500:] + "\n")
        if "chat" in checks:
            there = os.path.join(REFS, "chat")
            for c in json.load(open(os.path.join(there, "MANIFEST.json")))["chats"]:
                if accel is TCG and c["name"] not in SLOW_CHATS:
                    continue
                want = open(os.path.join(there, c["name"] + ".tok")).read().split("\n")[:-1]
                bootargs = f"max_tokens={c['max_tokens']} think={int(c['think'])} print_tokens=1"
                bootargs += f" ctx={c['ctx']}" if c["ctx"] else ""
                out, secs = boot(args, machine, accel, cores, bootargs, lines=c["lines"] + ["/halt"])
                got = [t[k] for t in turns(out) for k in ("prompt", "gen")]
                bad = [f"turn {i // 2 + 1}" for i in range(0, len(want), 2) if got[i:i + 2] != want[i:i + 2]]
                bad += [f"{len(got) // 2} turns, want {len(want) // 2}"] if len(got) != len(want) else []
                failed |= bool(bad)
                print(f"  {'FAIL' if bad else 'ok  '}  {name:10s} chat     {c['name']:16s} {secs:6.1f} s  "
                      f"{len(c['lines'])} turns, {c['gen_tokens']} tokens  {'differs: ' + ', '.join(bad) if bad else ''}", flush=True)
        if "errors" in checks:
            low = (os.path.getsize(args.model) + (255 << 20)) >> 28 << 8    # MiB that hold the model and little else
            few = ""
            if low < (os.path.getsize(args.model) >> 20) + 136:             # QEMU puts it 128 MiB up: that, with 8 to
                low = (os.path.getsize(args.model) >> 20) + 143 & ~7        # 16 MiB over, where a context of 2,048 has
                few = "ctx=8192"                                            # room and one of 8,192 has not
            for what, kw, need in (("no model", {"model": False}, b"fatal: no model"),
                                   (f"{low} MiB of RAM" if few else f"{low / 1024:g} GiB of RAM", {"ram": f"{low}M"},
                                    b"fatal: not enough RAM")):
                out, secs = boot(args, machine, accel, cores, few if "ram" in kw else "", timeout=30, until=need, **kw)
                ok = need in out
                failed |= not ok
                print(f"  {'ok  ' if ok else 'FAIL'}  {name:10s} errors   {what:16s} {secs:6.1f} s  "
                      f"{'' if ok else 'no ' + need.decode()}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
