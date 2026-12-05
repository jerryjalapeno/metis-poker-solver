#!/usr/bin/env python3
"""On-policy turn spots for the 3-way value net: flop spots whose depth-limited solve (spot field `leaf_samples`) emits the
turn spots its leaves reach (ReBeL style, 2026-12-03).

  gen_flop3.py N SEED OUTDIR NET [--its 120] [--per 6]      one flop spot JSON per file (solve with METIS_NETS set)
  gen_flop3.py collect OUTDIR RESULT.json...                 turn spots -> OUTDIR/<name>.json {"spot": ..}

Families, depths and preflop ranges as in gen_3way2.py (unshaped); flop textures stratified; flop bet size random.
"""
import json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if sys.argv[1] == "collect":
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    n = 0
    for f in sys.argv[3:]:
        tag = os.path.basename(f).split(".")[0]
        for s in json.load(open(f)).get("leaf_spots", []):
            s["name"] = f"onpol-{tag}-{n}"
            json.dump(s, open(f"{out}/{s['name']}.json", "w"))
            n += 1
    print(n, "turn spots")
    sys.exit()

import gen_3way2 as g

n, seed, outdir, net = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
opt = {"--its": "120", "--per": "6"}
for i in range(5, len(sys.argv), 2):
    opt[sys.argv[i]] = sys.argv[i + 1]
os.makedirs(outdir, exist_ok=True)
rng = random.Random(seed)
fams = list(g.FAM)
done = tries = 0
while done < n:
    fam = fams[tries % len(fams)]
    tries += 1
    pot, inv, rs = g.FAM[fam]
    stack = max(rng.choice([30, 60, 100, 100, 100, 150, 200]) - inv, 2.0)
    if stack < 0.5 * pot:
        continue
    b, _ = g.board(rng)
    b = b[:3]
    live = np.array([a not in b and c not in b for a, c in g.v.COMBOS])
    if any(((r > 0) & live).sum() < 6 for r in rs):
        continue
    its = int(opt["--its"])
    size = rng.choice(["33%", "50%", "66%", "66%", "100%"])
    spot = {"players": 3, "name": f"{fam}-{seed}-{done}", "board": " ".join(g.RANKS[c // 4] + g.v.SUITS[c % 4] for c in b),
            "starting_pot": int(round(pot * 100)), "effective_stack": int(round(stack * 100)), "leaf_net": net,
            "ranges": {k: g.text(np.round(np.where(live, r, 0), 4)) for k, r in zip(("sb", "bb", "btn"), rs)},
            "flop_bet_sizes": {"bet": size, "raise": "100%"}, "max_raises": 1, "target_exploitability_pct": 0.0,
            "max_iterations": its, "check_every": 10000,
            "leaf_samples": {"snapshots": sorted(rng.sample(range(3, its + 1), 3)), "per": int(opt["--per"]), "seed": rng.randrange(1 << 40), "floor": 0.001, "average": 0.25}}
    json.dump(spot, open(f"{outdir}/{fam}-{seed}-{done}.json", "w"))
    done += 1
print(done, "flop spots")
