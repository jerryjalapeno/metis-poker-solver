#!/usr/bin/env python3
"""Generate 3-way turn spots for value-net training data (docs/3way-design.md 7b, route 2).

Each spot: a random turn board, a random stack-to-pot ratio, and three ranges (SB, BB, BTN) built from
realistic preflop bases (BTN open, SB flat, BB defend) reshaped by each combo's current strength on the
board: linear (stronger hands kept more), polar (strong and weak), capped (no top), or flat; times
log-normal noise. Solved with `--dump evs`, a spot gives every seat's per-hand root EV: the target the
net learns from (board, pot/stack, three ranges).

  gen_3way.py N SEED OUT_PREFIX [--target 0.05] [--chunk 500] [--name 3way-turn-values-v1] [--prio 3]

Writes OUT_PREFIX_000.json, ... : POST /batches bodies (<= chunk jobs each).
"""
import itertools, json, math, random, sys

RANKS = "23456789TJQKA"
SUITS = "cdhs"
SB = "22-99,ATs-AJs,KTs+,QTs+,JTs,T9s,98s,87s,76s,AJo,KQo"
BB = "22+,A2s+,K2s+,Q5s+,J7s+,T7s+,96s+,85s+,74s+,64s+,53s+,43s,A2o+,K8o+,Q9o+,J9o+,T8o+,98o,87o"
BTN = "22+,A2s+,K5s+,Q8s+,J8s+,T8s+,97s+,86s+,75s+,65s,54s,A5o+,K9o+,Q9o+,J9o+,T9o"


def card(s):
    return RANKS.index(s[0]) * 4 + SUITS.index(s[1])


def name(c):
    return RANKS[c // 4] + SUITS[c % 4]


def classes(spec):
    """Expand a range string (class syntax with + and -) to a set of (hi, lo, kind) classes."""
    out = set()
    for tok in spec.split(","):
        tok = tok.strip()
        kind = tok[2] if len(tok) > 2 and tok[2] in "so" else ""
        a, b = RANKS.index(tok[0]), RANKS.index(tok[1])
        rest = tok[2 + len(kind):]
        if a == b:  # pairs
            if rest == "+":
                out |= {(r, r, "") for r in range(a, 13)}
            elif rest.startswith("-"):
                o = RANKS.index(rest[1])
                out |= {(r, r, "") for r in range(min(a, o), max(a, o) + 1)}
            else:
                out.add((a, a, ""))
        else:
            kinds = [kind] if kind else ["s", "o"]
            if rest == "+":
                lows = range(b, a)
            elif rest.startswith("-"):
                o = RANKS.index(rest[2])
                lows = range(min(b, o), max(b, o) + 1)
            else:
                lows = [b]
            out |= {(a, lo, k) for lo in lows for k in kinds}
    return out


def combos(cls):
    hi, lo, kind = cls
    res = []
    for s1 in range(4):
        for s2 in range(4):
            c1, c2 = hi * 4 + s1, lo * 4 + s2
            if hi == lo and s1 >= s2:
                continue
            if hi != lo and ((kind == "s") != (s1 == s2)):
                continue
            res.append((c1, c2))
    return res


def rank5(cs):
    """Comparable key of a 5-card hand."""
    rs = sorted((c // 4 for c in cs), reverse=True)
    flush = len({c % 4 for c in cs}) == 1
    uniq = sorted(set(rs), reverse=True)
    straight = None
    if len(uniq) == 5:
        if uniq[0] - uniq[4] == 4:
            straight = uniq[0]
        elif uniq == [12, 3, 2, 1, 0]:
            straight = 3
    counts = sorted(((rs.count(r), r) for r in uniq), reverse=True)
    shape = [c for c, _ in counts]
    order = [r for _, r in counts]
    if straight is not None and flush:
        return (8, straight)
    if shape == [4, 1]:
        return (7, *order)
    if shape == [3, 2]:
        return (6, *order)
    if flush:
        return (5, *rs)
    if straight is not None:
        return (4, straight)
    if shape == [3, 1, 1]:
        return (3, *order)
    if shape == [2, 2, 1]:
        return (2, *order)
    if shape == [2, 1, 1, 1]:
        return (1, *order)
    return (0, *rs)


def strength(hole, board):
    cards = list(hole) + board
    return max(rank5(c) for c in itertools.combinations(cards, 5))


def shaped_range(base, board, rng):
    """{(c1, c2): weight} from a preflop base reshaped by strength percentile on the board."""
    bm = set(board)
    cs = [h for cl in classes(base) for h in combos(cl) if h[0] not in bm and h[1] not in bm]
    keys = {h: strength(h, board) for h in cs}
    order = sorted(cs, key=lambda h: keys[h])
    n = len(order)
    q = {h: (i + 0.5) / n for i, h in enumerate(order)}
    shape = rng.choice(["linear", "linear", "polar", "capped", "flat"])
    a = rng.uniform(0.5, 3.0)
    sigma = rng.uniform(0.1, 0.6)
    keep = rng.uniform(0.25, 1.0)  # how much of the base survives on average
    cut = rng.uniform(0.75, 0.97)
    out = {}
    for h in cs:
        x = q[h]
        if shape == "linear":
            w = x ** a
        elif shape == "polar":
            w = max(x, 1 - x) ** (2 * a)
        elif shape == "capped":
            w = (x / cut) ** a if x <= cut else 0.05
        else:
            w = 1.0
        w *= keep * math.exp(rng.gauss(0, sigma))
        w = min(1.0, w)
        if w >= 0.02:
            out[h] = round(w, 3)
    return out


def range_text(r):
    return ",".join(f"{name(max(a, b))}{name(min(a, b))}:{w}" for (a, b), w in sorted(r.items()))


def main():
    args = sys.argv[1:]
    n, seed, prefix = int(args[0]), int(args[1]), args[2]
    opt = {"--target": "0.05", "--chunk": "500", "--name": "3way-turn-values-v1", "--prio": "3"}
    for i in range(3, len(args), 2):
        opt[args[i]] = args[i + 1]
    rng = random.Random(seed)
    jobs = []
    for i in range(n):
        board = rng.sample(range(52), 4)
        spr = rng.choice([1, 2, 3, 4, 6, 8])
        ranges = {s: shaped_range(b, board, rng) for s, b in (("sb", SB), ("bb", BB), ("btn", BTN))}
        if any(len(r) < 5 for r in ranges.values()):
            continue
        spot = {
            "players": 3,
            "name": f"3way-{seed}-{i}",
            "board": " ".join(name(c) for c in board),
            "starting_pot": 1000,
            "effective_stack": 1000 * spr,
            "ranges": {s: range_text(r) for s, r in ranges.items()},
            "turn_bet_sizes": {"bet": "66%", "raise": "100%"},
            "river_bet_sizes": {"bet": "66%", "raise": "100%"},
            "max_raises": 1,
            "target_exploitability_pct": float(opt["--target"]),
            "max_iterations": 1500,
            "check_every": 25,
        }
        jobs.append({"spot": spot, "tag": spot["name"], "threads": 4, "est_s": 300, "dump": "evs"})
    chunk = int(opt["--chunk"])
    for k in range(0, len(jobs), chunk):
        body = {"name": f'{opt["--name"]}-s{seed}-{k // chunk:03d}', "prio": int(opt["--prio"]), "jobs": jobs[k : k + chunk]}
        with open(f"{prefix}_{k // chunk:03d}.json", "w") as f:
            json.dump(body, f)
    print(f"{len(jobs)} spots in {math.ceil(len(jobs) / chunk)} batch files")


if __name__ == "__main__":
    main()
