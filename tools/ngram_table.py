#!/usr/bin/env python3
"""MiniCPM5-1B's table of likely next tokens (docs/DESIGN.md, D33;
engine/ngram.s): counted from the model's own replies
(tools/ngram_corpus.py), its rule's thresholds chosen on replies the count
has not seen, written as tools/ngram/cpm5-1b.tsv, which tools/cpm5_export.py
puts into the model's file.

    ngram_table.py fit [table=TABLE.tsv] LOG...
    ngram_table.py search CORPUS...
    ngram_table.py table GGUF OUT.tsv CORPUS...
    ngram_table.py held TABLE.tsv CORPUS...
    ngram_table.py score TABLE.tsv [EXPECTED]

fit: what a decode pass costs on the board, from the logs of runs
(tests/logs): each turn's tokens and its decode time, the passes generate
(kernel.s) took for them counted here, and by least squares what a pass of
one row costs, a pass of two, a pass of three, a right guess's logits, and a
row's attention for each position before it. The logs after table=TABLE.tsv
are of an image whose file had that table (table=- for none again); a log
without a turn's tokens (the 8 GB bench's) has them from the recordings by
the turn's name. The boards time a pass of two rows as one of three, so the
costs used here are four, fitted the same way: ONE, MORE, HIT and ATT below
are what the 16 GB board's logs gave.

search: sets of thresholds on the held-out replies and on the recorded
ones, in those costs, each at a conversation's start and as if 1,000
positions in: the time, the replies slower by more than 0.1% (a reply in
which the table is never asked has read as much slower on a board), and the
one that loses most.
table: the table for the thresholds below, from the replies that are not held
out, with each entry's count and share and its text for a reader. held: the
held-out replies one by one with a table. score: the recorded replies
(tests/expected/cpm5-1b), each with and without the table.

What is held out: every reply of the kinds in HELD, which the count never
sees, and of the other kinds every tenth prompt.

An entry: a context of one, two or three tokens (the reply's last, and the
turn's tags before its first), the token that most often followed it, and
the one that most often followed the two. A pass with guesses costs a third
more than one without, whether it has one guess or two, and a guess that is
right saves a pass less its own logits: so a first guess is worth trying
when it is right about half the time or more, and a second costs next to
nothing beside it. Counted over the times the context came,
with one time more that it was wrong: the context is in the table when it
came COUNT times or more and its first guess was right WIDE1 of them or
more, and as often without the kind of prompt that gave the context most,
so that a turn of phrase one kind of prompt brings is not taken for the
model's habit; or when it was right OWN1 of them or more, which a turn of
phrase may be. It has its second guess when both were right WIDE2 or OWN2
in the same two ways (a threshold above 1 shuts that way). EOS is never a
first guess. The image looks for the longest context first (engine/ngram.s),
and so does this: a context is left out where a shorter one in the table
says the same, and where it has no guess of its own but the shorter one's
first guess came after it less than STOP of the times, it is in the table
with no guess, which stops the search there.

Host tool: Python 3, nothing else; table reads the pieces' text with
tools/lfm3_export.py's reader, which needs numpy.
"""
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BOS, IM_START, IM_END, USER, ASSISTANT, NL = 0, 130072, 130073, 8448, 130071, 220
EOS = (IM_END, 2)
ORDER = 3
HELD = ("analogy", "checklist", "days", "job", "quiz", "shell", "uses", "yesno")
# The rule, from search's settings (docs/RPI5.md, 24 Dec 2026, the second entry): COUNT; WIDE1, WIDE2; OWN1, OWN2; STOP.
# Until then (2, 0.6, 9, 0.8, 0.9, 0.25), which gives the table of 4,211 entries the boards first timed.
RULE = (2, 0.9, 9, 0.95, 0.2, 0.25)
# What a decode pass costs on the 16 GB board, in ms (fit, on tests/logs/2026-12-24-pi5-16gb-cpm5-1b-yf6-c1s.log to
# -yf15-n1t.log, main's image and the image with the table of 4,211 entries in turn; the 8 GB board's -vj2-g1s.log to
# -vj9-g2s.log give 35.75, 47.51, 10.36 and 0.00379): a pass of one row with its logits, a pass with guesses, one or
# two (a pass of two rows is timed as one of three: 47.84 and 47.64), the logits of a guess that was right, and a
# row's attention for each position before it.
ONE, MORE, HIT, ATT = 35.68, 47.74, 10.45, 0.00382


def lookup(table, h, pos):
    """The two guesses after position pos of h, or None: engine/ngram.s."""
    if pos + 1 < ORDER:
        return None
    for n in range(ORDER, 0, -1):
        g = table.get(tuple(h[pos - n + 1:pos + 1]))
        if g:
            return g if g[0] else None          # an entry that says nothing stops the search
    return None


def decode(h, gen, cut, max_seq, table):
    """generate's decode loop (kernel.s) over a reply: h the tokens fed so far (appended to, as the cache is),
    gen the reply, cut whether it ended at the limit. Returns the passes: [rows, guesses right, 'r' or 't' or '',
    position]."""
    passes = []
    pos = len(h)
    h.extend([None, None, None])
    start = end = 0
    for j, tok in enumerate(gen):
        if pos >= max_seq or (cut and j == len(gen) - 1):
            break
        if pos <= end and h[pos] == tok:
            passes[-1][1] += 1
        else:
            h[pos] = tok
            rows, kind = 1, ""
            for q in range(pos - 1, 0, -1):
                if h[q] == tok and h[q - 1] == h[pos - 1]:
                    h[pos + 1] = h[q + 1]
                    h[pos + 2] = h[q + 2]
                    rows, kind = 3, "r"
                    break
            else:
                g = lookup(table, h, pos) if table else None
                if g:
                    h[pos + 1], h[pos + 2] = g
                    rows, kind = 3 if g[1] else 2, "t"
            rows = min(rows, max_seq - pos)
            start, end = pos, pos + rows - 1
            passes.append([rows, 0, kind, pos])
        pos += 1
        h.extend([None])
    del h[pos:]
    if cut and gen and pos < max_seq:
        h.append(gen[-1])
    if len(h) + 2 <= max_seq:
        h.extend([IM_END, NL])
    return passes


def cost(passes, at=0):
    """The passes' time on the board, ms; at: as if the reply came that many positions later in a conversation."""
    return sum((ONE if p[0] == 1 else MORE) + p[0] * ATT * (p[3] + at) + p[1] * HIT for p in passes)


# --- the board's logs -------------------------------------------------------

def turns_of(log, table=None):
    """A log's turns: (the reply's tokens, decode ms, its passes with that table in the image's file)."""
    out, h, max_seq, limit, prompt, gen = [], [], 2048, 400, None, None
    text = open(log, errors="replace").read()
    if "[p8c.py:" in text:      # the 8 GB bench's log: a turn's name and its times, the tokens the recordings'
        rec = {name: (h, g, cut, ms) for name, h, g, cut, ms in recorded(os.path.join(HERE, "..", "tests", "expected", "cpm5-1b"))}
        for name, n, ns in re.findall(r"\[p8c\.py: ([^:\]]+): prompt \d+ tok in \d+ ns, (\d+) generated in (\d+) ns", text):
            name = name.replace("chat-", "").replace(" turn ", " ")
            h, g, cut, ms = rec[name if name in rec else name + " 1"]
            if len(g) != int(n):
                sys.exit("%s: %s is %s tokens, the recording's %d" % (log, name, n, len(g)))
            out.append((g, int(ns) / 1e6, decode(list(h), g, cut, ms, table)))
        return out
    for line in text.split("\n"):
        m = re.search(r"layers, ctx=(\d+)", line)
        if m:
            max_seq = int(m.group(1))
        m = re.search(r"bootargs: (.*)\]", line)
        if m:
            a = dict(x.split("=", 1) for x in m.group(1).split() if "=" in x)
            limit = int(a.get("max_tokens", 256))
        if line.startswith("PROMPT_TOKENS:"):
            prompt = [int(x) for x in line.split(":")[1].split(",") if x.strip()]
        elif line.startswith("GEN_TOKENS:"):
            gen = [int(x) for x in line.split(":")[1].split(",") if x.strip()]
        elif line.startswith("[decode]") and prompt is not None and gen is not None:
            ms = float(re.search(r"in ([0-9.]+) ms", line).group(1))
            if prompt[:1] == [BOS]:
                h = []
            h = h + prompt
            cut = len(gen) >= limit
            out.append((gen, ms, decode(h, gen, cut, max_seq, table)))
            prompt = gen = None
    return out


def solve(rows, y):
    """Least squares by the normal equations."""
    n = len(rows[0])
    a = [[sum(r[i] * r[j] for r in rows) for j in range(n)] + [sum(r[i] * v for r, v in zip(rows, y))] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(a[k][i]))
        a[i], a[p] = a[p], a[i]
        for k in range(n):
            if k != i:
                f = a[k][i] / a[i][i]
                a[k] = [x - f * z for x, z in zip(a[k], a[i])]
    return [a[i][n] / a[i][i] for i in range(n)]


def fit(args):
    """A pass's cost on the board, from its logs, each turn weighed by its share of error and not its milliseconds:
    first with a pass of two rows and one of three apart, then as cost has them, together."""
    table, rows, y, logs = None, [], [], 0
    for a in args:
        if a.startswith("table="):
            table = None if a == "table=-" else read_tsv(a[6:])
            continue
        logs += 1
        for gen, ms, passes in turns_of(a, table):
            if len(gen) < 8:
                continue
            rows.append(tuple(sum(1 for p in passes if p[0] == k) for k in (1, 2, 3)) + (sum(p[1] for p in passes),
                                                                                        sum(p[0] * p[3] for p in passes)))
            y.append(ms)

    def least(cols):
        r = [tuple(c(x) / v for c in cols) for x, v in zip(rows, y)]
        c = solve(r, [1.0] * len(y))
        err = [abs(sum(a * b for a, b in zip(x, c)) - 1) for x in r]
        return tuple(c), "a turn's decode time from these: off by %.2f%% in the mean, %.2f%% at the most" % (100 * sum(err) / len(err), 100 * max(err))
    print("%d turns of %d logs: %d passes of one row, %d of two, %d of three, %d guesses right" % ((len(rows), logs) + tuple(
        sum(r[i] for r in rows) for i in range(4))))
    c, off = least([lambda x, i=i: x[i] for i in range(5)])
    print("a pass of one row, of two, of three, a right guess's logits, a row's attention a position = %.2f, %.2f, %.2f, %.2f, %.5f; %s" % (c + (off,)))
    c, off = least([lambda x: x[0], lambda x: x[1] + x[2], lambda x: x[3], lambda x: x[4]])
    print("ONE, MORE, HIT, ATT = %.2f, %.2f, %.2f, %.5f; %s" % (c + (off,)))


# --- the corpus ---------------------------------------------------------------

def corpus(files):
    docs = {}
    for f in files:
        for line in open(f):
            d = json.loads(line)
            docs[d["i"]] = d
    return [docs[i] for i in sorted(docs)]


def held(d):
    return d["kind"] in HELD or d["i"] % 10 == 9


def count(docs):
    """For each context of 1 to ORDER tokens before a reply's token: what followed, and what followed that; and
    the same for each kind of prompt apart."""
    nxt = collections.defaultdict(collections.Counter)
    two = collections.defaultdict(collections.Counter)
    by = collections.defaultdict(collections.Counter)
    for d in docs:
        s = d["p"] + d["g"]
        k = d["kind"]
        if len(d["g"]) < 192:
            s = s + [IM_END]                    # a reply that ended: its end is a token too
        for i in range(len(d["p"]), len(s)):
            for n in range(1, ORDER + 1):
                c = tuple(s[i - n:i])
                nxt[c][s[i]] += 1
                by[c][k] += 1
                by[c, s[i]][k] += 1
                if i + 1 < len(s):
                    two[c + (s[i],)][s[i + 1]] += 1
                    by[c, s[i], s[i + 1]][k] += 1
    return nxt, two, by


def build(counts, rule=None):
    """The table: {context: (first, second)}, and each entry's count and how often its guesses were right."""
    cmin, wide1, wide2, own1, own2, stop = rule or RULE
    nxt, two, by = counts
    table, notes = {}, {}
    for n in range(1, ORDER + 1):
        for c, k in nxt.items():
            if len(c) != n:
                continue
            tot = sum(k.values())
            if tot < cmin:
                continue
            g1, top = max(k.items(), key=lambda x: (x[1], -x[0]))
            k2 = two.get(c + (g1,))
            g2, both = max(k2.items(), key=lambda x: (x[1], -x[0])) if k2 else (0, 0)
            kind = max(by[c].items(), key=lambda x: (x[1], x[0]))[0]    # the kind of prompt that gave the most of it
            t, top_, both_ = tot - by[c][kind], top - by[c, g1][kind], both - by[c, g1, g2][kind]
            ok = lambda right, right_, r, own: right >= own * (tot + 1) or right >= r * (tot + 1) and t >= cmin and right_ >= r * (t + 1)
            e = None
            if g1 not in EOS and ok(top, top_, wide1, own1):
                e = (g1, g2 if g2 and ok(both, both_, wide2, own2) else 0)
            shorter = None
            for m in range(n - 1, 0, -1):
                if c[-m:] in table:
                    shorter = table[c[-m:]]
                    break
            if e is None:
                if not shorter or not shorter[0] or k[shorter[0]] >= stop * tot:
                    continue
                e, top, both = (0, 0), 0, 0     # the shorter context's guess is wrong after this one: say nothing
            elif e == shorter:
                continue                        # the shorter context says it already
            table[c] = e
            notes[c] = (tot, top / (tot + 1), both / (tot + 1) if e[1] else 0)
    return table, notes


def replies(docs):
    """(name, history, reply, cut, max_seq) for the corpus's replies."""
    return [("%d %s" % (d["i"], d["kind"]), d["p"], d["g"], len(d["g"]) >= 192, 2048) for d in docs]


def recorded(expected):
    """The recorded prompts' replies and the conversations' turns: (name, history, reply, cut, max_seq)."""
    out = []
    ints = lambda s: [int(x) for x in s.replace("\n", ",").split(",") if x.strip()]
    for p in json.load(open(os.path.join(expected, "parity", "MANIFEST.json")))["prompts"]:
        a = ints(open(os.path.join(expected, "parity", p["name"] + ".prompt_tok")).read())
        g = ints(open(os.path.join(expected, "parity", p["name"] + ".gen_tok")).read())
        out.append((p["name"], a, g, len(g) >= p["max_tokens"], 2048))
    for c in json.load(open(os.path.join(expected, "chat", "MANIFEST.json")))["chats"]:
        lines = [ints(x) for x in open(os.path.join(expected, "chat", c["name"] + ".tok")).read().split("\n") if x.strip()]
        h = []
        for t in range(0, len(lines) - 1, 2):
            h = h + lines[t]
            g = lines[t + 1]
            cut = len(g) >= c["max_tokens"]
            out.append(("%s %d" % (c["name"], t // 2 + 1), list(h), g, cut, c["ctx"] or 2048))
            decode(h, g, cut, c["ctx"] or 2048, None)
    return out


def run(set_, table):
    """Each reply's passes with the repeats alone and with the table: (name, tokens, passes, passes)."""
    return [(name, len(g), decode(list(h), g, cut, ms, None), decode(list(h), g, cut, ms, table)) for name, h, g, cut, ms in set_]


def totals(res, at=0):
    t0 = sum(cost(a, at) for _, _, a, _ in res)
    t1 = sum(cost(b, at) for _, _, _, b in res)
    tok = sum(n for _, n, _, _ in res)
    tp = sum(1 for _, _, _, b in res for p in b if p[2] == "t")
    tr = sum(1 for _, _, _, b in res for p in b if p[2] == "t" and p[1])
    tt = sum(p[1] for _, _, _, b in res for p in b if p[2] == "t")
    worst = max((cost(b, at) / cost(a, at) - 1 for _, _, a, b in res if a), default=0)
    losers = sum(1 for _, _, a, b in res if cost(b, at) > cost(a, at) * 1.001)
    return {"tokens": tok, "base": t0, "time": t1, "passes0": sum(len(a) for _, _, a, _ in res), "passes": sum(len(b) for _, _, _, b in res),
            "table passes": tp, "first right": tr, "table tokens": tt, "worst": worst, "losers": losers, "replies": len(res)}


def say(label, t):
    print("%-34s %6d tokens  a pass %.3f -> %.3f  time %+.2f%%  the table's passes %d (%.1f%% of all), first guess right %.1f%%, "
          "tokens from it %d;  %d of %d replies slower, the worst %+.2f%%" % (
              label, t["tokens"], t["tokens"] / t["passes0"], t["tokens"] / t["passes"], 100 * (t["time"] / t["base"] - 1), t["table passes"],
              100 * t["table passes"] / max(t["passes"], 1), 100 * t["first right"] / max(t["table passes"], 1), t["table tokens"],
              t["losers"], t["replies"], 100 * t["worst"]))


def per_reply(res):
    for name, n, a, b in res:
        tp = [p for p in b if p[2] == "t"]
        print("  %-22s %5d tokens  a pass %.3f -> %.3f  time %+6.2f%%  the table's passes %3d, first right %3d, tokens from it %3d" % (
            name, n, n / max(len(a), 1), n / max(len(b), 1), 100 * (cost(b) / cost(a) - 1) if cost(a) else 0, len(tp),
            sum(1 for p in tp if p[1]), sum(p[1] for p in tp)))


def read_tsv(path):
    table = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        f = line.rstrip("\n").split("\t")
        table[tuple(int(x) for x in f[0].split())] = tuple(0 if x == "-" else int(x) for x in f[1:3])
    return table


def main():
    a = sys.argv[1:]
    if len(a) >= 2 and a[0] == "fit":
        fit(a[1:])
    elif len(a) >= 2 and a[0] == "search":
        docs = corpus(a[1:])
        train = [d for d in docs if not held(d)]
        kinds = [d for d in docs if d["kind"] in HELD]
        tenth = [d for d in docs if held(d) and d["kind"] not in HELD]
        print("%d replies, %d tokens: %d counted, %d held out by kind, %d held out of the other kinds" % (
            len(docs), sum(len(d["g"]) for d in docs), len(train), len(kinds), len(tenth)))
        counts = count(train)
        res = []
        rk, rt, rr = replies(kinds), replies(tenth), recorded(os.path.join(HERE, "..", "tests", "expected", "cpm5-1b"))
        grid = [(c, w1, 9, o1, o2, st) for c in (2, 3, 4, 6, 8) for w1 in (0.6, 0.7, 0.8, 0.9, 0.95, 9) for o1 in (0.8, 0.9, 0.95, 9)
                for o2 in (0, 0.2, 0.5) for st in (0, 0.25, 0.5) if w1 <= 1 or o1 <= 1]
        for g in grid:
            table, _ = build(counts, g)
            k, t, r = run(rk, table), run(rt, table), run(rr, table)
            res.append((g, len(table), [totals(x, at) for x in (k, t, r) for at in (0, 1000)]))
        print("count, wide first and second, own first and second, stop; entries; then time, replies slower by more than 0.1%% and the worst, "
              "for the kinds held out, for the other kinds' held out and for the %d recorded replies, each at a conversation's start "
              "and 1,000 positions in" % len(rr))
        for g, n, tt in sorted(res, key=lambda r: r[2][0]["time"] / r[2][0]["base"] + r[2][2]["time"] / r[2][2]["base"]):
            print("%d %.2f %.1f %.2f %.1f %.2f %6d  " % (g + (n,)) + "  ".join(
                "%+.2f%% %3d %+.2f%%" % (100 * (t["time"] / t["base"] - 1), t["losers"], 100 * t["worst"]) for t in tt))
    elif len(a) >= 4 and a[0] == "table":
        sys.path.insert(0, HERE)
        from lfm3_export import Gguf
        names = Gguf(a[1]).kv["tokenizer.ggml.tokens"]
        docs = corpus(a[3:])
        train = [d for d in docs if not held(d)]
        table, notes = build(count(train))
        way = lambda wide, own: " or ".join(
            ["%g of them or more and as often without the kind of prompt that gave it most" % wide] * (wide <= 1) + ["%g of them or more" % own] * (own <= 1))
        rule = "%d times or more whose first guess was right\n# %s;\n# with a second guess where both were right %s;\n" \
               "# and one with no guess (-) where a shorter context's first guess came after it less than %g of the times" % (
                   RULE[0], way(RULE[1], RULE[3]), way(RULE[2], RULE[4]), RULE[5])
        text = lambda ids: json.dumps("".join(names[i].decode("utf-8", "replace") for i in ids), ensure_ascii=False)
        with open(a[2], "w") as f:
            f.write("# MiniCPM5-1B's table of likely next tokens (docs/DESIGN.md, D33). Made by tools/ngram_table.py from\n"
                    "# %d of the model's own replies (tools/ngram/cpm5-1b.jsonl, the %d not held out), %d tokens; an entry\n"
                    "# for a context seen %s.\n"
                    "# context (token ids, oldest first)\tfirst guess\tsecond guess\ttimes seen\tfirst right\tboth right\t"
                    "the context's text\tthe guesses' text\n" % (len(docs), len(train), sum(len(d["g"]) for d in train), rule))
            for c in sorted(table, key=lambda c: (len(c), c)):
                g = [x for x in table[c] if x]
                f.write("%s\t%s\t%s\t%d\t%.3f\t%.3f\t%s\t%s\n" % (" ".join(map(str, c)), *(list(map(str, g)) + ["-", "-"])[:2], notes[c][0],
                                                                   notes[c][1], notes[c][2], text(c), text(g) if g else "-"))
        print("%s: %d entries (%s of one, two and three tokens; %d with two guesses, %d with one, %d with none)" % (
            a[2], len(table), ", ".join(str(sum(1 for c in table if len(c) == n)) for n in (1, 2, 3)),
            sum(1 for g in table.values() if g[1]), sum(1 for g in table.values() if g[0] and not g[1]),
            sum(1 for g in table.values() if not g[0])))
        for label, part in (("held out by kind", [d for d in docs if d["kind"] in HELD]),
                            ("held out, the other kinds", [d for d in docs if held(d) and d["kind"] not in HELD]),
                            ("the replies counted (not a test)", train)):
            res = run(replies(part), table)
            say(label, totals(res))
            say("  the same 1,000 positions in", totals(res, 1000))
    elif len(a) >= 3 and a[0] == "held":
        table = read_tsv(a[1])
        docs = corpus(a[2:])
        for label, part in (("held out by kind", [d for d in docs if d["kind"] in HELD]),
                            ("held out, the other kinds", [d for d in docs if held(d) and d["kind"] not in HELD])):
            res = run(replies(part), table)
            per_reply(res)
            say(label, totals(res))
            say("  the same 1,000 positions in", totals(res, 1000))
    elif len(a) >= 2 and a[0] == "score":
        table = read_tsv(a[1])
        res = run(recorded(a[2] if len(a) > 2 else os.path.join(HERE, "..", "tests", "expected", "cpm5-1b")), table)
        per_reply(res)
        say("the recorded replies", totals(res))
        say("  the same 1,000 positions in", totals(res, 1000))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
