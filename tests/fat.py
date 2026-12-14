#!/usr/bin/env python3
"""fat.py --driver build/test/card [--run "qemu-aarch64 -cpu cortex-a76"]: fat.s against card images.

Each image is partitioned by sfdisk (MBR) or sgdisk (GPT) and formatted by mkfs.vfat; this file then puts the
files in, choosing every cluster itself so that files and the root directory are in pieces where a case wants
them, and fsck.vfat must find the result sound. The driver has to give back the model's bytes, or nothing where
there is nothing to find, and never read the card more often than the pieces need.

fat_load tries twice. Where there is nothing to find it has started the card twice and read at most twice what
one try needs. With the driver failing calls of disk_init and disk_read (a first call and a count): one failure
anywhere still gives the model, with the card started again; failures in both tries give nothing, and there is
no third."""
import argparse, os, struct, subprocess, sys, tempfile

SECTOR = 512
NAME = "model.asmbin"


def tool(*args, **kw):
    r = subprocess.run(args, capture_output=True, **kw)
    if r.returncode:
        sys.exit("%s: %s" % (args[0], (r.stdout + r.stderr).decode()))
    return r.stdout


STARTS = {}                                     # an image's partition, where it is not at 2048


def blank(path, table, fat, spc, megabytes, entries_at=2, start=2048):
    """a partitioned, formatted image; returns the partition's first sector"""
    with open(path, "wb") as f:
        f.truncate(megabytes << 20)
    if table == "mbr":
        tool("sfdisk", "-q", path, input=b"start=%d, type=c\n" % start)
    else:
        tool("sgdisk", "-j", str(entries_at), "-n", "1:%d:0" % start, "-t", "1:0700", path)
    kb = ((megabytes << 20) - (start + 64) * SECTOR) // 1024
    tool("mkfs.vfat", "-F", str(fat), "-s", str(spc), "--offset=%d" % start, "--invariant", path, str(kb))
    STARTS[path] = start
    return start


def short_sum(short):
    s = 0
    for c in short:
        s = ((s >> 1) | (s << 7)) + c & 0xff
    return s


def entries(name, short, cluster, size, deleted=False):
    """a file's directory entries: its long name's, last part first, then the 8.3 one"""
    u = name.encode("utf-16-le")
    parts = [u[i:i + 26] for i in range(0, len(u), 26)]
    out = b""
    for n in range(len(parts), 0, -1):
        p = parts[n - 1]
        if len(p) < 26:
            p = (p + b"\0\0" + b"\xff" * 26)[:26]
        seq = n | (0x40 if n == len(parts) else 0)
        out += struct.pack("<B10sBBB12sH4s", seq, p[:10], 0x0f, 0, short_sum(short), p[10:22], 0, p[22:])
    out += struct.pack("<11sB8xH4xHI", short, 0x20, cluster >> 16, cluster & 0xffff, size)
    if deleted:
        out = b"".join(b"\xe5" + out[i + 1:i + 32] for i in range(0, len(out), 32))
    return out


class Volume:
    def __init__(self, path, start):
        self.f, self.start = open(path, "r+b"), start
        b = self.sector(0)
        self.spc, self.reserved, self.fats = b[13], struct.unpack_from("<H", b, 14)[0], b[16]
        self.fatsz, self.root = struct.unpack_from("<I", b, 36)[0], struct.unpack_from("<I", b, 44)[0]
        total = struct.unpack_from("<I", b, 32)[0]
        self.data = self.reserved + self.fats * self.fatsz
        self.clusters = (total - self.data) // self.spc
        self.fat = {self.root: 0x0fffffff}
        self.dir, self.dirclusters = b"", [self.root]

    def sector(self, n, count=1):
        self.f.seek((self.start + n) * SECTOR)
        return self.f.read(count * SECTOR)

    def put(self, n, data):
        self.f.seek((self.start + n) * SECTOR)
        self.f.write(data)

    def chain(self, clusters):
        for a, b in zip(clusters, clusters[1:] + [0x0fffffff]):
            assert a not in self.fat and 2 <= a < self.clusters + 2, a
            self.fat[a] = b

    def add(self, name, short, data, clusters, deleted=False):
        """a file in the clusters named, enough of them for its bytes"""
        size = self.spc * SECTOR
        need = -(-len(data) // size)
        clusters = clusters[:need]
        assert len(clusters) == need
        for i, c in enumerate(clusters):
            self.put(self.data + (c - 2) * self.spc, data[i * size:(i + 1) * size].ljust(size, b"\0"))
        if not deleted:
            self.chain(clusters)
        self.dir += entries(name, short, clusters[0] if clusters else 0, len(data), deleted)

    def close(self, more_root=()):
        """the directory, over the root's cluster and those of more_root, and the tables"""
        size = self.spc * SECTOR
        root = [self.root] + list(more_root)
        del self.fat[self.root]
        self.chain(root)
        assert len(self.dir) <= len(root) * size, "the directory needs %d clusters" % -(-len(self.dir) // size)
        for i, c in enumerate(root):
            self.put(self.data + (c - 2) * self.spc, self.dir[i * size:(i + 1) * size].ljust(size, b"\0"))
        table = bytearray(self.sector(self.reserved, self.fatsz))
        for c, n in self.fat.items():
            struct.pack_into("<I", table, c * 4, n)
        for i in range(self.fats):
            self.put(self.reserved + i * self.fatsz, table)
        for s in (1, 7):                        # the count of free clusters, and its copy
            info = bytearray(self.sector(s))
            struct.pack_into("<II", info, 488, self.clusters - len(self.fat), 0xffffffff)
            self.put(s, info)
        self.f.close()


def noise(n, seed):
    out, x = bytearray(), seed * 2654435761 + 1 & 0xffffffff
    while len(out) < n:
        x = x * 1664525 + 1013904223 & 0xffffffff
        out += struct.pack("<I", x)
    return bytes(out[:n])


def filler(v, count, first):
    """count small files with long names, a cluster each, from cluster `first`"""
    for c in range(first, first + count):
        v.add("a file with a long name %03d.txt" % c, b"AFILE%03dTXT" % c, noise(100, c), [c])
    return first + count


def cases(tmp):
    """(name, image, room, the bytes expected or None, the most disk_read calls of one try[, the first call
    that fails, how many])"""
    model = noise(300000, 7)
    path = lambda n: os.path.join(tmp, n + ".img")
    other = ("readme.txt", b"README  TXT", b"hello\n")

    p = path("mbr")                             # an MBR; the file in one piece
    v = Volume(p, blank(p, "mbr", 32, 1, 40))
    v.add(*other, [3])
    v.add(NAME, b"MODEL~1 ASM", model, list(range(10, 700)))
    v.close()
    yield "mbr, one piece", p, 8 << 20, model, 5

    p = path("sold")                            # as a 32 GB card is sold: an MBR, the
    v = Volume(p, blank(p, "mbr", 32, 64, 100, start=8192))     # partition at 4 MiB, 32 KiB clusters
    v.add(*other, [2 + 1])
    v.add(NAME, b"MODEL~1 ASM", model, list(range(5, 15)))
    v.close()
    yield "mbr, as a card is sold", p, 8 << 20, model, 5

    p = path("gpt")                             # a GPT; in three pieces, out of order
    v = Volume(p, blank(p, "gpt", 32, 2, 80))
    v.add(*other, [3])
    v.add(NAME, b"MODEL~1 ASM", model, list(range(500, 600)) + list(range(20, 120)) + list(range(700, 900)))
    v.close()
    yield "gpt, three pieces", p, 8 << 20, model, 9

    p = path("gpt-moved")                       # a GPT whose entries are not in sector 2
    v = Volume(p, blank(p, "gpt", 32, 1, 40, entries_at=300))
    v.add(NAME, b"MODEL~1 ASM", model, list(range(10, 700)))
    v.close()
    with open(p, "rb") as f:
        f.seek(SECTOR + 72)
        assert struct.unpack("<Q", f.read(8))[0] == 300
    yield "gpt, its entries elsewhere", p, 8 << 20, model, 7

    p = path("root")                            # the directory in three pieces, the file's
    v = Volume(p, blank(p, "mbr", 32, 1, 40))   # two entries either side of a join
    after = filler(v, 3, 100)                   # 3 files of 4 entries, and 3 more: 15
    for n in b"XYZ":                            # of a sector's 16
        v.dir += entries("", bytes([n]) + b" " * 10, 0, 0)[-32:]
    v.add(NAME, b"MODEL~1 ASM", model, list(range(1000, 1700)))
    filler(v, 6, after)
    v.close(more_root=[5000, 90])
    yield "directory in pieces", p, 8 << 20, model, 7

    p = path("deleted")                         # a deleted file of the name comes first
    v = Volume(p, blank(p, "mbr", 32, 1, 40))
    v.add(NAME, b"MODEL~1 ASM", noise(5000, 9), list(range(40, 60)), deleted=True)
    v.add(NAME, b"MODEL~2 ASM", model[:1000], [70, 71])
    v.close()
    yield "a deleted one before it", p, 8 << 20, model[:1000], 5

    p = path("absent")
    v = Volume(p, blank(p, "mbr", 32, 1, 40))
    v.add(*other, [3])
    v.add("MODEL.ASMBIN", b"MODEL~1 ASM", model, list(range(10, 700)))
    v.add("model.asmbin.old", b"MODEL~2 OLD", model, list(range(1000, 1700)))
    v.close()
    yield "no file of the name", p, 8 << 20, None, 5

    yield "no room for the table", path("mbr"), 200000, None, 3
    yield "no room for the file", path("mbr"), 500000, None, 5

    for what, at in (("no sectors to a cluster", 13), ("no sectors in a table", 36)):
        p = path("zero%d" % at)                 # a volume whose first sector says so
        v = Volume(p, blank(p, "mbr", 32, 1, 40))
        v.add(NAME, b"MODEL~1 ASM", model, list(range(10, 700)))
        v.close()
        with open(p, "r+b") as f:
            f.seek(2048 * SECTOR + at)
            f.write(bytes(4 if at == 36 else 1))
        yield what, p, 8 << 20, None, 2

    p = path("fat16")
    blank(p, "mbr", 16, 4, 40)
    yield "a FAT16 volume", p, 8 << 20, None, 4

    p = path("blank")
    with open(p, "wb") as f:
        f.write(noise(1 << 20, 3))
    yield "no partition table", p, 8 << 20, None, 4

    for n in range(1, 7):                       # disk_init and the five reads of "mbr, one piece"
        yield "call %d fails" % n, path("mbr"), 8 << 20, model, 5, n, 1
    yield "the last read and all after", path("mbr"), 8 << 20, None, 5, 6, 1000
    yield "every call fails", path("mbr"), 8 << 20, None, 5, 1, 1000
    yield "every call from the third", path("gpt"), 8 << 20, None, 9, 3, 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--run", default="")
    args = ap.parse_args()
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        for name, image, room, want, reads, *fault in cases(tmp):
            if want is not None:                # what was put in must be a sound volume
                part = os.path.join(tmp, "part")
                with open(image, "rb") as f, open(part, "wb") as g:
                    f.seek(STARTS.get(image, 2048) * SECTOR)
                    g.write(f.read())
                r = subprocess.run(["fsck.vfat", "-n", part], capture_output=True)
                if r.returncode:
                    sys.exit("fsck.vfat on %s: %s" % (image, r.stdout.decode()))
            r = subprocess.run(args.run.split() + [args.driver, image, str(room)] + [str(n) for n in fault],
                               capture_output=True)
            calls, starts, stops = struct.unpack("<QQQ", r.stderr) if len(r.stderr) == 24 else (-1, -1, -1)
            if want is None:                    # nothing: two tries, and no more
                bad = r.returncode != 1 or r.stdout != b"" or starts != 2 or calls > 2 * reads
            elif fault:                         # one failure: what the first try read up to it, and a whole try
                bad = r.returncode != 0 or r.stdout != want or starts != 2 or calls > reads + fault[0] - 1
            else:
                bad = r.returncode != 0 or r.stdout != want or starts != 1 or calls > reads
            bad |= stops != 1                   # and the driver stopped, once, whatever came of it
            failed |= bad
            print(f"  {'FAIL' if bad else 'ok  '}  {name:28s} status {r.returncode}, {len(r.stdout)} bytes, "
                  f"{calls} reads, {starts} starts, {stops} stops")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
