#!/usr/bin/env python3
"""Torch predictions for a few spots, to cross-check the engine's inference (examples/three_net.rs check).
  check_net3.py NET.pt RESULT.json... > CHECK.json      (RESULT.json = {"spot", "result"} as used by value3.py)"""
import sys, json, os
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import value3 as v
ck = torch.load(sys.argv[1], map_location="cpu"); sd = ck["state"]; o = ck["opt"]
D, depth = int(o["--dim"]), int(o["--depth"])
def lin(n, x): return x @ sd[n + ".weight"].T + sd[n + ".bias"]
out = []
for f in sys.argv[2:]:
    d = json.load(open(f)); t, b = v.features(d["spot"], d["result"])
    t = torch.tensor(t, dtype=torch.float64); b = torch.tensor(b, dtype=torch.float64)
    w0 = sd["inp.0.weight"].shape[1] - 13 - 3
    b = b[:w0]
    sdd = {k: x.double() for k, x in sd.items()}
    seat = t[:, 0].long(); w = t[:, 2] * t[:, 4]
    den = torch.zeros(3, dtype=torch.float64).index_add_(0, seat, w); w = w / den[seat]
    L = lambda n, x: x @ sdd[n + ".weight"].T + sdd[n + ".bias"]
    x = L("inp.2", torch.nn.functional.gelu(L("inp.0", torch.cat([t[:, 5:], torch.nn.functional.one_hot(seat, 3).double(), b.expand(len(t), -1)], 1))))
    if o.get("--arch") == "set":
        F = torch.nn.functional
        H = int(o["--heads"]); dh = D // H
        N = lambda n, y: F.layer_norm(y, (D,), sdd[n + ".weight"], sdd[n + ".bias"])
        sp = lambda y: y.reshape(len(y), H, dh).transpose(0, 1)
        jn = lambda y: y.transpose(0, 1).reshape(-1, D)
        lw = torch.log(w.clamp_min(1e-9))
        for k in range(depth):
            q = f"blocks.{k}."
            xn = N(q + "nx", x)
            kk, vv = L(q + "kv1", xn).chunk(2, -1)
            pts = sdd[q + "pts"]
            a = sp(L(q + "q1", pts)) @ sp(kk).transpose(1, 2) / dh ** 0.5 + (lw[None] + sdd[q + "seats"][:, seat])[:, None]
            h = N(q + "np", pts + L(q + "o1", jn(a.softmax(-1) @ sp(vv))))
            kk, vv = L(q + "kv2", h).chunk(2, -1)
            a = sp(L(q + "q2", xn)) @ sp(kk).transpose(1, 2) / dh ** 0.5
            x = x + L(q + "o2", jn(a.softmax(-1) @ sp(vv)))
            x = x + L(q + "ff.2", F.gelu(L(q + "ff.0", N(q + "nf", x))))
        ev = L("out.1", N("out.0", x))[:, 0]
    else:
        for k in range(depth):
            pool = torch.zeros(3, D, dtype=torch.float64).index_add_(0, seat, x * w[:, None])
            c = torch.cat([x] + [pool[(seat + q) % 3] for q in range(3)], 1)
            c = torch.nn.functional.layer_norm(c, (4 * D,), sdd[f"blocks.{k}.0.weight"], sdd[f"blocks.{k}.0.bias"])
            x = x + L(f"blocks.{k}.3", torch.nn.functional.gelu(L(f"blocks.{k}.1", c)))
        ev = L("out", x)[:, 0]
    fold = d["spot"].get("folded")
    act = torch.ones(len(t), dtype=torch.float64)
    if fold: act = (seat != v.SEATS.index(fold)).double()
    n_act = 2 if fold else 3
    ev = (ev + (1 - (w * act * ev).sum()) / n_act) * act
    def nm(i):
        a, b2 = v.COMBOS[i]; a, b2 = max(a, b2), min(a, b2)
        return v.RANKS[a // 4] + v.SUITS[a % 4] + v.RANKS[b2 // 4] + v.SUITS[b2 % 4]
    pred = {s: {} for s in v.SEATS}
    for k in range(len(t)):
        pred[v.SEATS[int(seat[k])]][nm(int(t[k, 1]))] = float(ev[k])
    s = d["spot"]
    out.append({"board": s["board"], "spr": s["effective_stack"] / s["starting_pot"], "folded": fold, "ranges": s["ranges"], "pred": pred})
json.dump(out, sys.stdout)
