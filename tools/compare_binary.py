#!/usr/bin/env python3
"""Compare our river solver with b-inary on identical spots (engine M1 acceptance check).

Runs the bench chat's b-inary wrapper (an external program in poker-solver-ref, AGPL code stays there)
and our `solve` on the same spot JSON at the same target exploitability, then compares the nodes
both dump: the root (OOP) and IP's node after OOP checks.

Metrics per node, weighted by range weight:
  mad    mean absolute frequency difference per action (mean over hands and actions of |p1 - p2|)
  tv     mean total-variation distance per hand (0.5 * sum over actions of |p1 - p2|)
  agg    largest difference in an aggregate range-wide action frequency, percentage points
Root EV: range EV (pot-share chips) and the weighted mean |per-hand EV difference| in % of pot.

Usage: python3 -I engine/tools/compare_binary.py [--targets 0.3,0.05] [--spots river_dry_deep,...] [--threads 4]
"""
import argparse, json, os, shutil, subprocess, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
REF = os.environ.get("POKER_REF", "./poker-solver-ref")
BINARY = f"{REF}/wrappers/binary-bench/target/release/binary-bench"
ENGINE = f"{REPO}/engine/target/release/solve"
RANK, SUIT = {r: i for i, r in enumerate("23456789TJQKA")}, {s: i for i, s in enumerate("cdhs")}
KEYS = ["board", "starting_pot", "effective_stack", "oop_range", "ip_range", "flop_bet_sizes", "turn_bet_sizes",
        "river_bet_sizes", "turn_donk_sizes", "river_donk_sizes", "add_allin_threshold",
        "force_allin_threshold", "merging_threshold", "max_raises", "rake_rate", "rake_cap", "algorithm",
        "target_exploitability_pct", "max_iterations", "check_every"]


def canon(h):
    a, b = h[:2], h[2:]
    return a + b if (RANK[a[0]], SUIT[a[1]]) > (RANK[b[0]], SUIT[b[1]]) else b + a


def act(s):
    p = s.split()
    return p[0].lower() if p[0].lower() in ("check", "fold", "call", "allin") else f"{p[0].lower()} {p[1]}"


def nodes_of(r):
    out = {"": r["root"]}
    for n in r.get("nodes", []):
        out.setdefault(n["path"], n)
    return {"/".join(act(x) for x in k.split("/") if x): v for k, v in out.items()}


def compare_node(a, b):
    aa, ba = [act(x) for x in a["actions"]], [act(x) for x in b["actions"]]
    if aa != ba:
        return {"error": f"actions differ: {aa} vs {ba}"}
    ha = {canon(h["hand"]): h for h in a["hands"]}
    hb = {canon(h["hand"]): h for h in b["hands"]}
    if set(ha) != set(hb):
        return {"error": f"hand sets differ ({len(ha)} vs {len(hb)})"}
    na = len(aa)
    wsum = mad = tv = 0.0
    agg_a, agg_b = [0.0] * na, [0.0] * na
    for k, x in ha.items():
        w = x["weight"]
        d = [abs(p - q) for p, q in zip(x["strategy"], hb[k]["strategy"])]
        wsum += w
        mad += w * sum(d) / na
        tv += w * 0.5 * sum(d)
        for i in range(na):
            agg_a[i] += w * x["strategy"][i]
            agg_b[i] += w * hb[k]["strategy"][i]
    agg = max(abs(p - q) for p, q in zip(agg_a, agg_b)) / wsum * 100
    return {"actions": aa, "mad_pct": mad / wsum * 100, "tv_pct": tv / wsum * 100, "agg_pp": agg,
            "freq_ours": [round(v / wsum * 100, 1) for v in agg_a], "freq_binary": [round(v / wsum * 100, 1) for v in agg_b]}


def root_ev_diff(a, b, pot):
    ha = {canon(h["hand"]): h for h in a["root"]["hands"]}
    hb = {canon(h["hand"]): h for h in b["root"]["hands"]}
    num = den = 0.0
    for k, x in ha.items():
        if x.get("ev") is None or hb[k].get("ev") is None:
            continue
        num += x["weight"] * abs(x["ev"] - hb[k]["ev"])
        den += x["weight"]
    return num / den / pot * 100


def run(cmd, cwd):
    t = time.time()
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{cmd[0]} rc={p.returncode}: {p.stderr[-400:]}")
    return time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spots", default="river_dry_deep,river_dry_shallow,river_wet_deep,river_wet_shallow")
    ap.add_argument("--targets", default="0.3,0.05")
    ap.add_argument("--threads", default="4")
    ap.add_argument("--max-iter", default="20000")
    ap.add_argument("--json", default="")
    ap.add_argument("--keep", action="store_true", help="keep the per-run temp dirs")
    ap.add_argument("--engine-opts", default="{}", help="JSON merged into the engine's spot (storage, dcfr, ...)")
    a = ap.parse_args()
    rows = []
    for spot_name in a.spots.split(","):
        path = f"{REPO}/bench/spots/{spot_name}.json"
        if not os.path.exists(path):
            path = f"{REPO}/engine/spots/{spot_name}.json"
        spot = json.load(open(path))
        targets = [float(x) for x in a.targets.split(",")]
        runs = {}
        for target in targets:
            d = tempfile.mkdtemp(prefix=f"cmp-{spot_name}-")
            s = {k: spot[k] for k in KEYS if k in spot}
            s["target_exploitability_pct"], s["max_iterations"] = target, int(a.max_iter)
            json.dump(s, open(f"{d}/spot.json", "w"))
            run([BINARY, "spot.json", "binary.json", "--threads", a.threads, "--target", str(target),
                 "--max-iter", a.max_iter], d)
            json.dump({**s, **json.loads(a.engine_opts)}, open(f"{d}/spot_engine.json", "w"))
            run(["nice", "-n", "19", ENGINE, "--spot", "spot_engine.json", "--out", "engine.json", "--threads", a.threads,
                 "--dump", "all", "--quiet"], d)
            rb, re_ = json.load(open(f"{d}/binary.json")), json.load(open(f"{d}/engine.json"))
            nb, ne = nodes_of(rb), nodes_of(re_)
            row = {"spot": spot_name, "target": target,
                   "iters": {"engine": re_["iterations"], "binary": rb["iterations"]},
                   "secs": {"engine": round(re_["time_s"], 3), "binary": round(rb["time_s"], 3)},
                   "expl_pct": {"engine": round(re_["exploitability_pct"], 4), "binary": round(rb["exploitability_pct"], 4)},
                   "ev_oop": {"engine": round(re_["ev"]["oop"], 2), "binary": round(rb["ev"]["oop"], 2)},
                   "hand_ev_diff_pct_pot": round(root_ev_diff(re_, rb, spot["starting_pot"]), 4),
                   "nodes": {p: compare_node(ne[p], nb[p]) for p in nb if p in ne}}
            runs[target] = (re_, rb)
            row["tree_identical"] = ({k: [act(x) for x in v["actions"]] for k, v in nodes_of({"root": re_["root"], "nodes": re_.get("nodes", [])}).items()}
                                     == {"/".join(act(x) for x in l["path"].split("/") if x): [act(x) for x in l["actions"]] for l in rb["lines"]})
            if not a.keep:
                shutil.rmtree(d)
            rows.append(row)
            print(json.dumps(row), flush=True)
        # Noise baseline: each solver against its own tightest solve. If engine-vs-binary at a loose
        # target is about as far apart as a solver is from itself, the gap is convergence noise.
        tight = min(targets)
        for target in targets:
            if target == tight:
                continue
            base = {}
            for i, who in enumerate(["engine", "binary"]):
                lo, hi = nodes_of(runs[target][i]), nodes_of(runs[tight][i])
                base[who] = {p: round(compare_node(lo[p], hi[p])["mad_pct"], 3) for p in hi if p in lo}
            row = {"spot": spot_name, "baseline": f"{target} vs {tight}", "self_mad_pct": base}
            rows.append(row)
            print(json.dumps(row), flush=True)
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
