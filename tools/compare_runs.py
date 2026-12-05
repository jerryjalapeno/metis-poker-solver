#!/usr/bin/env python3
"""Compare two engine results (e.g. cold vs warm-started solve of the same spot).

Usage: python3 -I engine/tools/compare_runs.py a.json b.json
Both should be run with --dump all, or --dump evs to weight by the acting player's reach at each
node (then hands that never get there do not count; "rmad"). Prints, per first-street node, the range-weighted mean absolute
frequency difference (mad, %) and the largest range-wide action frequency gap (agg, points), plus EVs.
"""
import json, sys


def nodes(r):
    out = {n["path"]: n for n in r.get("nodes", [])}
    out.setdefault("", r["root"])
    return out


def cmp(a, b):
    ha = {h["hand"]: h for h in a["hands"]}
    hb = {h["hand"]: h for h in b["hands"]}
    na = len(a["actions"])
    w = mad = 0.0
    fa, fb = [0.0] * na, [0.0] * na
    reach = None
    if a.get("reach") and b.get("reach"):
        p = 0 if a["player"] == "oop" else 1
        reach = [(x + y) / 2 for x, y in zip(a["reach"][p], b["reach"][p])]
    for i, (k, x) in enumerate(ha.items()):
        y = hb[k]
        wt = reach[i] if reach else x["weight"]
        w += wt
        mad += wt * sum(abs(p - q) for p, q in zip(x["strategy"], y["strategy"])) / na
        for i in range(na):
            fa[i] += wt * x["strategy"][i]
            fb[i] += wt * y["strategy"][i]
    if w <= 0:
        return 0.0, 0.0
    return mad / w * 100, max(abs(p - q) for p, q in zip(fa, fb)) / w * 100


def main():
    a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
    na, nb = nodes(a), nodes(b)
    rows = {p: cmp(na[p], nb[p]) for p in na if p in nb}
    worst = max(v[0] for v in rows.values())
    print(json.dumps({"expl": [a["exploitability_pct"], b["exploitability_pct"]], "ev_oop": [a["ev"]["oop"], b["ev"]["oop"]],
                      "root_mad": round(rows[""][0], 3), "check_mad": round(rows.get("Check", (float("nan"),))[0], 3),
                      "worst_node_mad": round(worst, 3), "worst_node": max(rows, key=lambda p: rows[p][0]),
                      "weighting": "reach" if na[""].get("reach") else "range", "nodes": len(rows)}))


if __name__ == "__main__":
    main()
