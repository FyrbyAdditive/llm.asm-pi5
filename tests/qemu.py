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


ONE_READ = 0x7ffff000           # what QEMU 8.2 reads of a file: -initrd takes no larger one


def set_prop(dtb, name, value):
    """A property's value in a flattened device tree, in place."""
    off_struct, off_strings = struct.unpack_from(">II", dtb, 8)
    p = off_struct
    while True:
        tok = struct.unpack_from(">I", dtb, p)[0]
        p += 4
        if tok == 1:                            # a node: its name
            p = (dtb.index(b"\0", p) + 4) & ~3
        elif tok == 3:                          # a property: its length and its name's place
            n, at = struct.unpack_from(">II", dtb, p)
            p += 8
            if dtb[off_strings + at:dtb.index(b"\0", off_strings + at)] == name:
                struct.pack_into({4: ">I", 8: ">Q"}[n], dtb, p, value)
                return
            p = (p + n + 3) & ~3
        elif tok == 9:
            raise KeyError(name)


def with_model(cmd, model, there):
    """The QEMU command with the model as the initrd. A file larger than QEMU
    reads at once (Qwen3.5-4B's) goes in as parts of 1 GiB by the loader
    device, 16 MiB above where an initrd would lie, which is where the device
    tree then is; and the device tree is QEMU's own for this command, written
    out with a small initrd and given back with the model's place in it.
    The parts are made once, beside the image."""
    size = os.path.getsize(model)
    if size <= ONE_READ:
        return cmd + ["-initrd", model]
    small, dtb = os.path.join(there, "small.initrd"), os.path.join(there, f"model-{os.getpid()}.dtb")
    open(small, "wb").write(bytes(4096))
    dump = [c for i, c in enumerate(cmd) if c not in ("-chardev", "-serial") and cmd[i - 1] not in ("-chardev", "-serial")]
    dump[dump.index("-M") + 1] += ",dumpdtb=" + dtb
    subprocess.run(dump + ["-initrd", small], stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    d = bytearray(open(dtb, "rb").read())
    off_struct, off_strings = struct.unpack_from(">II", d, 8)
    at = d.index(b"linux,initrd-start\0", off_strings) - off_strings
    p = d.index(struct.pack(">II", 8, at), off_struct) + 8
    start = struct.unpack_from(">Q", d, p)[0] + (16 << 20)
    set_prop(d, b"linux,initrd-start", start)
    set_prop(d, b"linux,initrd-end", start + size)
    open(dtb, "wb").write(d)
    cmd = cmd + ["-dtb", dtb]
    for i, off in enumerate(range(0, size, 1 << 30)):
        part, n = os.path.join(there, f"{os.path.basename(model)}.part{i}"), min(1 << 30, size - off)
        if not (os.path.exists(part) and os.path.getsize(part) == n
                and os.path.getmtime(part) >= os.path.getmtime(model)):
            with open(model, "rb") as f, open(part, "wb") as g:
                f.seek(off)
                g.write(f.read(n))
        cmd += ["-device", f"loader,file={part},addr={start + off:#x},force-raw=on"]
    return cmd


def boot(args, machine, accel, cores, bootargs, lines=(), timeout=3600, ram="4G", model=True, until=None):
    """Run QEMU to power-off. Each of `lines` is typed when the console next
    shows its prompt, as a person would. With `until`, stop as soon as the
    console has shown those bytes (for a boot that ends in a halt, not a
    power-off). Returns the console log and seconds."""
    cmd = ["qemu-system-aarch64", "-M", machine, *accel, "-smp", str(cores), "-m", ram,
           "-display", "none", "-serial", "stdio", "-monitor", "none",
           "-kernel", args.image, "-append", bootargs]
    if model:
        cmd = with_model(cmd, args.model, os.path.dirname(args.image))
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
            size = os.path.getsize(args.model) >> 20                        # QEMU puts it 128 MiB up: where under 8 MiB
            if low < size + 136 or low >= size + 224:                       # are over, or 96 and more, which hold a small
                low = size + 143 & ~7                                       # model's buffers: that, with 8 to 16 MiB over,
                few = "ctx=8192"                                            # where a context of 2,048 has room and one of
                                                                            # 8,192 has not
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
