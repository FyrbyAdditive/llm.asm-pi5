#!/usr/bin/env python3
"""kbd.s on QEMU's xHCI controllers: the keyboard's probe (tests/kbprobe.s,
built for the virt machine by `make test-kbd`) booted with keyboards put in,
typed on and taken out, and what it says compared with what must come.

What the emulator is, and is not. The machine is virt with two of QEMU's
xHCI controllers as PCI devices 1 and 2, each with two USB 2 ports, 1 and 2
as RP1's controllers have them (and no third, which is RP1's for USB 3 and
is not looked at), and QEMU's keyboard, at full speed or at high. That runs
all of kbd.s and of xhci.inc but what is RP1's own: the bridge's window
(here those four writes land in RAM that nothing uses), contexts of 64 bytes
and the scratchpad (QEMU: 32, none), the order the event ring's address is
written in (QEMU takes it at the other half), and the cache, which an
emulator does not have between the controller and the memory. QEMU has no
keyboard at low speed, and none that answers as some real one does. The
machine is KVM's: under QEMU's own emulation of the CPU the monitor's
commands wait for the CPU to leave its loop, which a program that polls
with interrupts masked never does. So this
holds the logic: ports looked at, a keyboard found on either controller and
either port, at both speeds, its descriptors read, endpoint 0's packet put
right for a device that has another, the endpoint set up, reports turned
into bytes, a held key repeating, a keyboard pulled out and another put in,
a device that is no keyboard passed over, and con_line reading the keyboard
as its third port. It does not hold RP1.

kbd.s hands the controller addresses with BUS (bit 36) set, which on the Pi
the bridge takes off again. QEMU has no bridge, so the probe is loaded where
that bit is set anyway, above 64 GiB, in a machine of 66 GiB (none of it
touched but the probe's own), and a first stage of three instructions,
written here, jumps to it with the device tree's address kept.

Usage: kbd_qemu.py --image build/test/kbq/kbprobe.img [--log FILE]
"""
import argparse
import json
import os
import re
import select
import socket
import struct
import subprocess
import sys
import tempfile
import time

AT = 0x1040000000
# movz x9, #0x10, lsl #32; movk x9, #0x4000, lsl #16; br x9
STAGE = struct.pack("<3I", 0xd2c00209, 0xf2a80009, 0xd61f0120)
XHCI = "qemu-xhci,p2=2,p3=0"       # two USB 2 ports, 1 and 2, as RP1's have before their third


class Vm:
    def __init__(self, image, log):
        self.dir = tempfile.mkdtemp(prefix="kbd-qemu-")
        stage = os.path.join(self.dir, "stage.bin")
        with open(stage, "wb") as f:
            f.write(STAGE)
        self.sock = os.path.join(self.dir, "qmp")
        self.p = subprocess.Popen(
            ["qemu-system-aarch64", "-M", "virt,highmem-ecam=off", "-accel", "kvm", "-cpu", "host",
             "-smp", "1", "-m", "66G", "-display", "none", "-nic", "none", "-serial", "stdio",
             "-monitor", "none", "-qmp", "unix:%s,server=on,wait=off" % self.sock,
             "-kernel", stage, "-device", "loader,file=%s,addr=%#x,force-raw=on" % (image, AT),
             "-device", XHCI + ",id=xa,addr=1", "-device", XHCI + ",id=xb,addr=2"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
        self.log = log
        self.seen = b""
        for _ in range(100):
            if os.path.exists(self.sock):
                break
            time.sleep(0.05)
        self.q = socket.socket(socket.AF_UNIX)
        self.q.settimeout(10)
        self.q.connect(self.sock)
        self.qf = self.q.makefile("rw")
        self.qf.readline()
        self.qmp("qmp_capabilities")

    def qmp(self, execute, **arguments):
        self.qf.write(json.dumps({"execute": execute, "arguments": arguments}) + "\n")
        self.qf.flush()
        while True:
            r = json.loads(self.qf.readline())
            if "return" in r or "error" in r:
                if "error" in r:
                    raise RuntimeError("%s: %s" % (execute, r["error"]))
                return r["return"]

    def read(self, seconds):
        if select.select([self.p.stdout], [], [], seconds)[0]:
            d = os.read(self.p.stdout.fileno(), 65536)
            self.log.write(d)
            self.seen += d
            return bool(d)
        return False

    def until(self, pattern, seconds):
        """What came up to and with the pattern's match, which is then behind us; None if it does not come."""
        end = time.time() + seconds
        while True:
            m = re.search(pattern, self.seen)
            if m:
                got, self.seen = self.seen[:m.end()], self.seen[m.end():]
                return got
            left = end - time.time()
            if left <= 0:
                return None
            self.read(left)

    def quiet(self, seconds):
        """Everything that comes in this time."""
        end = time.time() + seconds
        while time.time() < end:
            self.read(end - time.time())
        got, self.seen = self.seen, b""
        return got

    def note(self, text):
        self.log.write(b"\n[kbd_qemu.py: " + text.encode() + b"]\n")

    def plug(self, name, bus, port, kind="usb-kbd", **more):
        self.note("in: %s, %s port %d %s" % (kind, bus, port, more or ""))
        self.qmp("device_add", driver=kind, id=name, bus=bus + ".0", port=str(port), **more)

    def pull(self, name):
        self.note("out: " + name)
        self.qmp("device_del", id=name)

    def keys(self, *names, hold=100):
        self.note("keys: %s, %d ms" % ("+".join(names), hold))
        self.qmp("send-key", keys=[{"type": "qcode", "data": n} for n in names], **{"hold-time": hold})

    def type(self, text):
        self.p.stdin.write(text)

    def stop(self):
        self.p.kill()
        self.p.wait()
        for f in os.listdir(self.dir):
            os.unlink(os.path.join(self.dir, f))
        os.rmdir(self.dir)


def typed(text):
    """The bytes the probe says kbd_rx gave, from its lines."""
    return bytes(int(x, 16) for x in re.findall(rb"^byte ([0-9a-f]{2})", text, re.M))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--log", default=os.devnull)
    a = ap.parse_args()
    vm = Vm(a.image, open(a.log, "wb", buffering=0))
    bad = 0

    def check(name, ok, detail=""):
        nonlocal bad
        print("  %s  %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else ": " + str(detail)))
        bad += not ok

    try:
        # No keyboard: it says so, with the four ports empty and powered, and goes on looking.
        got = vm.until(rb"keyboard probe.*\n", 20)
        check("the probe starts", got is not None, vm.seen)
        got = vm.until(rb"no keyboard; ports ((?:[0-9a-f]{8} ){4})passed over 00\r\n", 8)
        check("no keyboard: said, the ports' registers shown", got is not None, vm.seen)
        got = vm.until(rb"no keyboard; ports .*\n", 8)
        check("no keyboard: said again five seconds on", got is not None, vm.seen)

        # A full-speed keyboard in controller 0's port 1.
        vm.plug("k1", "xa", 1, usb_version=1)
        got = vm.until(rb"keyboard: controller 00000000 port 00000001 register ([0-9a-f]{8}) speed 00000001 "
                       rb"slot 00000001 packet 00000008\r\nendpoint index 00000003 packet 00000008 "
                       rb"interval ([0-9a-f]{8})\r\nconfiguration 09 02 .*\n", 5)
        check("full speed, controller 0 port 1: found and set up", got is not None, vm.seen)
        vm.quiet(0.3)
        vm.keys("a")
        got = vm.quiet(1)
        check("a: its two reports", re.search(rb"report 00 00 04 00 00 00 00 00\r\n(.|\n)*report 00 00 00 00 00 00 00 00",
                                              got) is not None, got)
        check("a: the byte 61", typed(got) == b"a", got)
        vm.keys("shift", "a")
        vm.keys("ret")
        vm.keys("shift", "2")
        vm.keys("backspace")
        got = vm.quiet(1.5)
        check("Shift-a, Enter, Shift-2, Backspace: 41 0d 40 7f", typed(got) == b"A\r@\x7f", got)
        check("Shift-a: Shift's bit in the report", b"report 02 00 04 00" in got, got)
        vm.keys("alt_r", "a")
        vm.keys("ctrl", "b")
        got = vm.quiet(1)
        check("the right Alt with a (a US keyboard has no AltGr), Ctrl with b: 61 62", typed(got) == b"ab", got)

        # A key held for two seconds: once, half a second, and then 32 a second.
        vm.keys("x", hold=2000)
        got = vm.quiet(3)
        n = typed(got)
        check("x held 2 s: 49 times, give or take what an emulator's clock does (%d)" % len(n),
              n == b"x" * len(n) and 36 <= len(n) <= 56, got)

        # Out: gone, and none again. Then a high-speed one in controller 1's port 2.
        vm.pull("k1")
        got = vm.until(rb"gone; event .*\n", 5)
        check("pulled out: gone", got is not None, vm.seen)
        got = vm.until(rb"no keyboard; ports .*\n", 8)
        check("and none again", got is not None, vm.seen)
        vm.plug("k2", "xb", 2)
        got = vm.until(rb"keyboard: controller 00000001 port 00000002 register ([0-9a-f]{8}) speed 00000003 "
                       rb"slot 00000001 packet 00000040\r\nendpoint index 00000003 packet 00000008 "
                       rb"interval ([0-9a-f]{8})\r\nconfiguration 09 02 .*\n", 5)
        check("high speed, controller 1 port 2: found and set up", got is not None, vm.seen)
        vm.quiet(0.3)
        vm.keys("q")
        vm.keys("shift", "slash")
        got = vm.quiet(1)
        check("q, Shift-/: 71 3f", typed(got) == b"q?", got)
        vm.pull("k2")
        got = vm.until(rb"gone; event .*\n", 5)
        check("pulled out: gone", got is not None, vm.seen)

        # A full-speed device whose endpoint 0 has packets of 64, not the 8 guessed: the
        # controller is told (a third command), its configuration read, and it is no keyboard.
        vm.plug("n1", "xb", 1, kind="usb-net")
        got = vm.until(rb"gave up at kbd_rx \+ [0-9a-f]{4} .* handed over 03 06 passed over 04\r\n", 5)
        check("a network adapter in controller 1 port 1: endpoint 0's packet put right, then given up on",
              got is not None, vm.seen)
        vm.pull("n1")
        got = vm.until(rb"no keyboard; ports .* passed over 00\r\n", 8)
        check("pulled out: the port is looked at again", got is not None, vm.seen)

        # What is no keyboard is passed over, once, and a keyboard beside it found.
        vm.plug("m1", "xa", 1, kind="usb-mouse")
        got = vm.until(rb"gave up at kbd_rx \+ [0-9a-f]{4} .* handed over 02 06 passed over 01\r\n", 5)
        check("a mouse in controller 0 port 1: given up on, the port passed over", got is not None, vm.seen)
        got = vm.until(rb"no keyboard; ports .* passed over 01\r\n", 8)
        check("and left alone", got is not None and b"gave up" not in got, vm.seen)
        vm.plug("k3", "xa", 2, usb_version=1)
        got = vm.until(rb"keyboard: controller 00000000 port 00000002 .*\n", 5)
        check("a keyboard in port 2 beside it: found", got is not None, vm.seen)
        vm.quiet(0.3)
        vm.keys("z")
        got = vm.quiet(1)
        check("z: 7a", typed(got) == b"z", got)

        # Lines: con_line reads the keyboard as it reads the serial ports.
        vm.type(b"c")
        got = vm.until(rb"lines: .*\n", 3)
        check("c on the serial port: over to lines", got is not None, vm.seen)
        for k in (("h",), ("i",), ("backspace",), ("shift", "1"), ("ret",)):
            vm.keys(*k)
            time.sleep(0.25)
        got = vm.until(rb"line 68 21\r\n", 3)
        check("h i Backspace ! Enter on the keyboard: echoed, the line 68 21",
              got is not None and b"hi\x08 \x08!\r\n" in got, got or vm.seen)
        vm.type(b"ok\r")
        got = vm.until(rb"line 6f 6b\r\n", 3)
        check("ok on the serial port: the line 6f 6b", got is not None, vm.seen)
        vm.keys("r")
        time.sleep(0.25)
        vm.keys("ret")
        got = vm.until(rb"keyboard probe.*\n", 10)
        check("r Enter on the keyboard: a reset, and the probe starts again", got is not None, vm.seen)
        got = vm.until(rb"keyboard: controller 00000000 port 00000002 .*\n", 8)
        check("with the keyboard there from the start: found (the mouse passed over first)", got is not None, vm.seen)
    finally:
        vm.stop()
    print("%d failed" % bad if bad else "all ok")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
