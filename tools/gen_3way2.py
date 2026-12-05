#!/usr/bin/env python3
"""Diverse 3-way turn spots for the value net (set 2, 2026-12-03). numpy only.

  gen_3way2.py N SEED OUT_PREFIX [--folded FRACTION] [--floor 1] [--prio 2] [--target 0.1] [--chunk 500] [--name ...]

Each spot: a preflop family from the 6-max 100bb charts (3 ranges in postflop order), a stack depth, a
flop line (pot and stacks at the turn follow from it), a stratified board texture, and the three ranges narrowed by
the flop line (board-strength shaping). `--folded F`: share of spots where one seat folded on the flop (2-player turn with dead
money and the folder's blockers). `--floor 1`: every unblocked hand of the preflop base (in a quarter of the
spots: every unblocked hand) keeps at least a tiny weight, so it gets an EV (values for deviations). The job tag is NAME/FAMILY-SEED-I; the net's hold-out uses FAMILY.
Units: 100 chips = 1 bb.
"""
import json, math, random, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import value3 as v

CH = json.load(open(os.environ.get("RANGES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/ranges/ranges_6max_100bb.json"))))
S = {k: x["hands"] for k, x in CH["spots"].items()}
for k, x in CH["extras_unmapped"].items():
    S.setdefault(k.split("/")[-1], x["hands"])
RANKS = v.RANKS


def cls(i):
    a, b = v.COMBOS[i]
    hi, lo = max(a // 4, b // 4), min(a // 4, b // 4)
    return RANKS[hi] + RANKS[lo] + ("" if hi == lo else ("s" if a % 4 == b % 4 else "o"))


CLS = [cls(i) for i in range(1326)]


def vec(*parts, base=0.0):
    """Sum of chart ranges (capped at 1) as a 1326 vector; '-NAME' removes a range."""
    w = np.full(1326, base)
    for p in parts:
        sign = -1 if p[0] == "-" else 1
        h = S[p.lstrip("-")]
        w += sign * np.array([h.get(c, 0.0) for c in CLS])
    return np.clip(w, 0, 1)


def families():
    """name -> (pot bb, invested bb per player, [range first, second, third to act])"""
    F = {}
    for o in ("UTG", "HJ", "CO"):
        F[f"coldcall_{o}_BTN_BB"] = (8.0, 2.5, [vec(f"BB_call_vs_{o}_RFI"), vec(f"{o}_RFI"), vec(f"BTN_call_vs_{o}_RFI")])
    F["coldcall_UTG_CO_BB"] = (8.0, 2.5, [vec("BB_call_vs_UTG_RFI"), vec("UTG_RFI"), vec("CO_call_vs_UTG_RFI")])
    for o in ("UTG", "HJ", "CO"):  # SB flats the open as well (charts have no SB flat: BB defend range of pairs/suited)
        F[f"sbflat_{o}_BB"] = (7.5, 2.5, [np.minimum(vec("BB_call_vs_RFI_generic"), np.array([1.0 if len(c) == 2 or c[2] == "s" else 0.15 for c in CLS])), vec(f"BB_call_vs_{o}_RFI"), vec(f"{o}_RFI")])
    F["sbflat_BTN_BB"] = (7.5, 2.5, [np.minimum(vec("BB_call_vs_CO_RFI"), np.array([1.0 if len(c) == 2 or c[2] == "s" else 0.2 for c in CLS])), vec("BB_call_vs_BTN_RFI"), vec("BTN_RFI")])
    F["squeeze_sb_utg_btn"] = (40.0, 13.0, [vec("SB_Squeeze_to_LJ_BTN_FLT"), vec("IP_LJ_Call_After_OOP_Squeeze"), vec("Fish_Flatting_Behind_A_Squeeze")])
    F["squeeze_bb_hj_btn"] = (40.5, 13.0, [vec("OOP_Squeeze_to_2_flats"), vec("IP_HJ_Call_After_OOPSqueeze_WEareRFIin_HJ"), vec("IP_BTN_Call_After_OOPSqueeze_andRFI_fold", "Fish_Flatting_Behind_A_Squeeze")])
    F["squeeze_bb_co_btn"] = (40.5, 13.0, [vec("OOP_Squeeze_to_2_flats"), vec("IP_CO_Call_After_OOP_SQUEEZE_whenin_RFI_POS"), vec("Fish_Flatting_Behind_A_Squeeze")])
    for o in ("BTN", "CO", "HJ"):
        F[f"threebet_sb_{o}_coldcall"] = (33.0 if o == "BTN" else 32.0, 11.0, [vec(f"SB_3bet_vs_{o}_RFI"), vec("Fish_Flatting_Behind_A_3bet_WIDE"), vec(f"{o}_call_vs_SB_3bet" if f"{o}_call_vs_SB_3bet" in S else f"{o}_call_vs_BB_3bet")])
        F[f"threebet_bb_{o}_coldcall"] = (33.0, 11.0, [vec("BB_3bet_vs_BTN_RFI" if o == "BTN" else f"BB_3bet_vs_{o}_RFI"), vec("Fish_Flatting_Behind_A_3bet_WIDE"), vec(f"{o}_call_vs_BB_3bet")])
    F["threebet_btn_co_bbcold"] = (29.5, 9.0, [vec("Fish_Flatting_Behind_A_3bet_WIDE"), vec("CO_call_vs_BTN_3bet"), vec("BTN_3bet_vs_CO_RFI")])
    limp = vec("calling behind a  limp in SB")
    bbcheck = np.clip(np.full(1326, 1.0) - vec("BB_ISO_After_A_Limp_an_overLIMP_hero_ISOs"), 0.0, 1.0)
    F["limp_sb_bb_btn"] = (3.0, 1.0, [limp, bbcheck, np.clip(vec("Fish_callingrangeOOP_after_being_ISOd") + 0.5 * vec("Fish_Calling_ISO_IP"), 0, 1)])
    F["limp_sbcomplete_bb_co"] = (3.0, 1.0, [limp, bbcheck, np.clip(vec("Fish_callingrangeOOP_after_being_ISOd"), 0, 1)])
    F["iso_btn_limper_bb"] = (14.0, 4.5, [vec("Flat_behind_ISOtolimp_OOP"), vec("Fish_callingrangeOOP_after_being_ISOd"), vec("BTN_ISO_a_limp")])
    F["iso_btn_limper_overlimp"] = (15.0, 4.5, [vec("Fish_callingrangeOOP_after_being_ISOd"), vec("OverLimper_Calls_AN_ISO_IP"), vec("BTN_ISO_a_limp")])
    return F


FAM = families()


def board(rng):
    """Stratified turn board: 40% plain random, else a forced texture."""
    kind = rng.choice(["any", "any", "monoflop", "twotone", "rainbow", "pairedflop", "paircard", "lowconn", "broadway"])
    for _ in range(4000):
        b = rng.sample(range(52), 4)
        f = b[:3]
        s = sorted((c % 4 for c in f))
        r = sorted(c // 4 for c in f)
        suits = len(set(s))
        ok = {
            "any": True, "monoflop": suits == 1, "twotone": suits == 2, "rainbow": suits == 3,
            "pairedflop": len(set(r)) < 3, "paircard": (b[3] // 4) in r, "lowconn": r[-1] <= 6 and r[-1] - r[0] <= 4 and len(set(r)) == 3,
            "broadway": min(r) >= 8,
        }[kind]
        if ok:
            return b, kind
    return rng.sample(range(52), 4), "any"


def strengths(bd):
    ix = np.array([i for i, (a, b) in enumerate(v.COMBOS) if a not in bd and b not in bd])
    cards = np.concatenate([np.stack([v.C1[ix], v.C2[ix]], 1), np.tile(np.array(bd), (len(ix), 1))], 1)
    k = v.rank7(cards)
    q = np.zeros(1326)
    q[ix] = k.argsort().argsort() / max(1, len(ix) - 1)  # overall percentile of the made hand
    return ix, q


def shape(w, ix, q, rng, floor=0.0, everything=False):
    """Flop-line narrowing: bettor-type ranges skew strong or polar, checked/called ranges flatter."""
    kind = rng.choice(["linear", "linear", "polar", "capped", "flat"])
    a, sigma, cut = rng.uniform(0.4, 3.0), rng.uniform(0.1, 0.6), rng.uniform(0.75, 0.97)
    if kind == "linear":
        f = q ** a
    elif kind == "polar":
        f = np.maximum(q, 1 - q) ** (2 * a)
    elif kind == "capped":
        f = np.where(q <= cut, (np.maximum(q, 1e-9) / cut) ** a, 0.05)
    else:
        f = np.ones_like(q)
    keep = rng.uniform(0.25, 1.0)
    out = np.minimum(1.0, w * f * keep * np.exp(np.array([rng.gauss(0, sigma) for _ in range(len(w))])))
    m = np.zeros(1326, bool)
    m[ix] = True
    out[~m] = 0
    out[out < 0.02] = 0
    if floor:
        out[m & (everything | (w > 0)) & (out < floor)] = floor
    return np.round(out, 4 if floor else 3)


def text(w):
    return ",".join(f"{v.RANKS[max(a, b) // 4]}{v.SUITS[max(a, b) % 4]}{v.RANKS[min(a, b) // 4]}{v.SUITS[min(a, b) % 4]}:{w[i]}" for i, (a, b) in enumerate(v.COMBOS) if w[i] > 0)


def main():
    a = sys.argv[1:]
    n, seed, prefix = int(a[0]), int(a[1]), a[2]
    opt = {"--folded": "0", "--floor": "0", "--prio": "2", "--target": "0.1", "--chunk": "500", "--name": "3way-turn-values-v2"}
    for i in range(3, len(a), 2):
        opt[a[i]] = a[i + 1]
    rng = random.Random(seed)
    jobs, fams = [], list(FAM)
    tries = 0
    while len(jobs) < n:
        i = len(jobs)
        tries += 1
        fam = fams[(tries - 1) % len(fams)]
        pot, inv, rs = FAM[fam]
        depth = rng.choice([30, 60, 100, 100, 100, 150, 200])  # bb at the start of the hand
        stack = max(depth - inv, 2.0)
        bd, tex = board(rng)
        ix, q = strengths(bd)
        fold = rng.random() < float(opt["--folded"])
        seat = rng.randrange(3) if fold else None
        # flop line: bets in bb (pot fraction), callers = the other active players
        frac = rng.choice([0, 0.33, 0.5, 0.75, 1.0, 2.0] if not fold else [0.33, 0.5, 0.75, 1.0, 2.0])
        players = 2 if fold else 3
        bet = min(frac * pot, stack)
        tpot = pot + players * bet
        tstack = stack - bet
        if tstack < 0.25 * tpot:  # nearly all in: no betting tree worth solving
            continue
        floor, everything = 0.0, False
        if opt["--floor"] != "0":
            floor, everything = math.exp(rng.uniform(math.log(0.002), math.log(0.01))), rng.random() < 0.25
        w = [shape(r, ix, q, rng, floor, everything) for r in rs]
        if any((x > 0.0101).sum() < 6 for x in w):
            continue
        names = ["sb", "bb", "btn"]
        spot = {"players": 3, "name": f"{fam}-{seed}-{i}", "board": " ".join(RANKS[c // 4] + v.SUITS[c % 4] for c in bd),
                "starting_pot": int(round(tpot * 100)), "effective_stack": int(round(tstack * 100)),
                "ranges": {names[k]: text(w[k]) for k in range(3)},
                "turn_bet_sizes": {"bet": "66%", "raise": "100%"}, "river_bet_sizes": {"bet": "66%", "raise": "100%"},
                "max_raises": 1, "target_exploitability_pct": float(opt["--target"]), "max_iterations": 1500, "check_every": 25}
        if fold:
            spot["folded"] = names[seat]
        jobs.append({"spot": spot, "tag": f"{fam}-{seed}-{i}", "threads": 4, "est_s": 300, "dump": "evs"})
    c = int(opt["--chunk"])
    for k in range(0, len(jobs), c):
        json.dump({"name": f'{opt["--name"]}-s{seed}-{k // c:03d}', "prio": int(opt["--prio"]), "jobs": jobs[k:k + c]}, open(f"{prefix}_{k // c:03d}.json", "w"))
    import collections
    print(len(jobs), "spots", tries, "tries", dict(collections.Counter(j["tag"].rsplit("-", 2)[0] for j in jobs)))


if __name__ == "__main__":
    main()
