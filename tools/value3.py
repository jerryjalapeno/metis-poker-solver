#!/usr/bin/env python3
"""3-way turn value net, small first version (docs/3way-design.md 7b, route 2).

  value3.py prep  OUT.npz RESULT.json...      solver results (--dump evs, `values`) + spots -> features
  value3.py train DATA.npz [--device cuda|cpu] [--epochs N] [--val K] [--limit N] [--dim D] [--depth L] [--lr X]
                  [--batch SPOTS] [--arch deepsets|set|mlp] [--heads H] [--out NET.pt] [--tag T] [--overfit]
  value3.py check DATA.npz                    data checks (EV sums, ranges of values)

RESULT.json = {"spot": <spot>, "result": <engine result>}.

Net: one token per (seat, hand); its features are cards-relative-to-board (rank and suit-role), the
hand's equity against each opponent's range, its percentile in its own range and the stack-to-pot ratio. Tokens
of a seat pool (weighted mean) into range summaries that every token reads, for a few rounds (deep sets).
Suit symmetry is built in: suits enter only through their role (board count), never by name.
Output: EV / pot per hand, then shifted so that the joint-weighted EVs of the three seats add up to the pot.
"""
import json, os, sys, itertools, random
import os
if len(os.sys.argv) > 1 and os.sys.argv[1] == 'prep':  # one BLAS thread per worker: many oversubscribe 15x
    os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np

RANKS, SUITS = "23456789TJQKA", "cdhs"
COMBOS = [(a, b) for a in range(52) for b in range(a + 1, 52)]
CIDX = {c: i for i, c in enumerate(COMBOS)}
C1 = np.array([c[0] for c in COMBOS]); C2 = np.array([c[1] for c in COMBOS])
SEATS = ("sb", "bb", "btn")


def parse_card(s):
    return RANKS.index(s[0]) * 4 + SUITS.index(s[1])


def combo(s):
    a, b = parse_card(s[:2]), parse_card(s[2:])
    return CIDX[(min(a, b), max(a, b))]


def rank7(cards):
    """Vectorised 7-card strength for an (N, 7) array: comparable int64."""
    n = len(cards)
    r, s = cards // 4, cards % 4
    cnt = np.zeros((n, 13), np.int8)
    sc = np.zeros((n, 4), np.int8)
    for k in range(cards.shape[1]):
        np.add.at(cnt, (np.arange(n), r[:, k]), 1)
        np.add.at(sc, (np.arange(n), s[:, k]), 1)
    by_suit = np.zeros((n, 4, 13), bool)
    for k in range(cards.shape[1]):
        by_suit[np.arange(n), s[:, k], r[:, k]] = True
    any_r = cnt > 0

    def straight(mask):  # highest straight top rank, -1 none; mask (N, 13)
        top = np.full(len(mask), -1)
        ext = np.concatenate([mask[:, 12:13], mask], 1)  # wheel ace at 0
        for t in range(4, 14):
            top = np.where(ext[:, t - 4 : t + 1].all(1), t - 1, top)
        return top

    def top_n(mask, k):  # ranks of the k highest set bits packed base 13 (fewer: zeros at the end)
        val, left = np.zeros(len(mask), np.int64), np.full(len(mask), k)
        for rk in range(12, -1, -1):
            take = mask[:, rk] & (left > 0)
            val = np.where(take, val * 13 + rk, val)
            left = left - take
        return val * 13 ** np.maximum(left, 0)

    flush_s = sc.argmax(1)
    has_flush = sc.max(1) >= 5
    fl = by_suit[np.arange(n), flush_s]
    fl = fl & has_flush[:, None]
    sf = straight(fl)
    st = straight(any_r)
    quad, trip, pair = cnt == 4, cnt == 3, cnt == 2
    q_r = np.where(quad.any(1), 12 - quad[:, ::-1].argmax(1), -1)
    t_r = np.where(trip.any(1), 12 - trip[:, ::-1].argmax(1), -1)
    lower = cnt.copy()
    lower[np.arange(n), np.maximum(t_r, 0)] = np.where(t_r >= 0, 0, lower[np.arange(n), np.maximum(t_r, 0)])
    fh2 = lower >= 2
    fh_r = np.where(fh2.any(1), 12 - fh2[:, ::-1].argmax(1), -1)
    p_r = np.where(pair.any(1), 12 - pair[:, ::-1].argmax(1), -1)
    pl = pair.copy()
    pl[np.arange(n), np.maximum(p_r, 0)] = False
    p2_r = np.where((p_r >= 0) & pl.any(1), 12 - pl[:, ::-1].argmax(1), -1)

    def but(*ex):
        m = any_r.copy()
        for e in ex:
            m[np.arange(n), np.maximum(e, 0)] &= e < 0
        return m

    B = 13 ** 5
    key = top_n(any_r, 5)
    key = np.where(p_r >= 0, 1 * B + p_r * 13 ** 3 + top_n(but(p_r), 3), key)
    key = np.where(p2_r >= 0, 2 * B + p_r * 13 ** 2 + p2_r * 13 + top_n(but(p_r, p2_r), 1), key)
    key = np.where(t_r >= 0, 3 * B + t_r * 13 ** 2 + top_n(but(t_r), 2), key)
    key = np.where(st >= 0, 4 * B + st, key)
    key = np.where(has_flush, 5 * B + top_n(fl, 5), key)
    key = np.where((t_r >= 0) & (fh_r >= 0), 6 * B + t_r * 13 + fh_r, key)
    key = np.where(q_r >= 0, 7 * B + q_r * 13 + top_n(but(q_r), 1), key)
    key = np.where(sf >= 0, 8 * B + sf, key)
    return key


CONF = ((C1[:, None] == C1) | (C1[:, None] == C2) | (C2[:, None] == C1) | (C2[:, None] == C2))


def equities(board, weights):
    """eq[seat][other][hand]: all-in equity on the turn against each other seat's range (compatible)."""
    n = len(COMBOS)
    on = np.isin(C1, board) | np.isin(C2, board)
    num = np.zeros((3, 3, n)); den = np.zeros((3, 3, n))
    sel = np.where(~on)[0]
    ok0 = (~CONF[np.ix_(sel, sel)]).astype(np.float32)
    W = weights[:, sel].astype(np.float32)
    for r in range(52):
        if r in board:
            continue
        live = ~((C1[sel] == r) | (C2[sel] == r))
        ix = sel[live]
        cards = np.concatenate([np.stack([C1[ix], C2[ix]], 1), np.tile(np.array(list(board) + [r]), (len(ix), 1))], 1)
        k = rank7(cards)
        o = ok0[np.ix_(live, live)]
        gt = (k[:, None] > k).astype(np.float32) + 0.5 * (k[:, None] == k)
        gt = gt * o
        a, b = gt @ W[:, live].T, o @ W[:, live].T  # (hero, seat)
        for seat in range(3):
            for hero in range(3):
                if seat != hero:
                    num[hero, seat, ix] += a[:, seat]; den[hero, seat, ix] += b[:, seat]
    return np.where(den > 0, num / np.maximum(den, 1e-12), 0.0), on


def joint(weights):
    """n[seat][hand]: compatible joint reach of the two other seats (card removal, exact)."""
    ok = (~CONF).astype(np.float32)
    out = []
    for s in range(3):
        j, k = [x for x in range(3) if x != s]
        a = np.zeros(len(COMBOS))
        J, K, H = (np.where(weights[x] > 0)[0] for x in (j, k, s))
        M = ok[np.ix_(J, K)]
        X = weights[j, J] * ok[np.ix_(H, J)]  # (h, j)
        Y = weights[k, K] * ok[np.ix_(H, K)]  # (h, k)
        a[H] = ((X @ M) * Y).sum(1)
        out.append(a)
    return np.array(out)


def features(spot, result):
    board = [parse_card(c) for c in spot["board"].replace(",", " ").split()] if " " in spot["board"] else [parse_card(spot["board"][i:i+2]) for i in range(0, len(spot["board"]), 2)]
    weights = np.zeros((3, 1326)); ev = np.full((3, 1326), np.nan)
    v = result["values"]
    for s, name in enumerate(SEATS):
        for h, w, e in zip(v[name]["hands"], v[name]["weight"], v[name]["ev"]):
            i = combo(h); weights[s, i] = w
            if e is not None:
                ev[s, i] = e
    eq, on = equities(board, weights)
    n = joint(weights)
    pot = spot["starting_pot"]
    spr = spot["effective_stack"] / pot
    sc = [sum(1 for c in board if c % 4 == s) for s in range(4)]
    br = sorted({c // 4 for c in board}, reverse=True)
    toks = []
    for s in range(3):
        idx = np.where((weights[s] > 0) & (n[s] > 0) & ~np.isnan(ev[s]))[0]
        o1, o2 = [x for x in range(3) if x != s]
        order = np.argsort(eq[s, o1, idx] + eq[s, o2, idx]); cum = np.empty(len(idx)); w = weights[s, idx]
        cum[order] = np.cumsum(w[order]) / w.sum()
        for t, i in enumerate(idx):
            a, b = C2[i], C1[i]  # a >= b
            ra, rb = a // 4, b // 4
            cnt = lambda r: sum(1 for c in board if c // 4 == r)
            toks.append([s, i, weights[s, i], ev[s, i] / pot, n[s, i],
                         eq[s, o1, i], eq[s, o2, i], cum[t],
                         ra / 12, rb / 12, float(ra == rb), float(a % 4 == b % 4),
                         cnt(ra) / 2, cnt(rb) / 2, sc[a % 4] / 4, sc[b % 4] / 4,
                         sum(1 for r in br if r > ra) / 4, sum(1 for r in br if r > rb) / 4])
    b = np.zeros(13 + 5 + 3)  # board: rank counts, suit-count pattern, spr, folded seats
    for c in board:
        b[c // 4] += 0.5
    b[13:17] = np.array(sorted(sc, reverse=True)) / 4
    b[17] = np.log(spr) / 2
    if spot.get("folded"):
        b[18 + SEATS.index(spot["folded"])] = 1
    return np.array(toks, np.float32), b.astype(np.float32)


def _prep1(f):
    c = f + ".npz"
    if not os.path.exists(c):
        with open(f) as fh:
            d = json.load(fh)
        if not 0 <= (d["result"]["exploitability_pct"] or -1) <= 0.11:  # did not converge, or NaN
            return None
        t, b = features(d["spot"], d["result"])
        np.savez_compressed(c + ".tmp.npz", tok=t, board=b, name=d["spot"].get("name", f))
        os.replace(c + ".tmp.npz", c)
    return c


def prep(out, files):
    """Per-spot features are cached next to each result, so re-running only does the new ones."""
    from multiprocessing import Pool
    with Pool(int(os.environ.get("PROCS", "4"))) as pool:
        done = [c for c in pool.map(_prep1, files, chunksize=4) if c]
    T, B, off, names = [], [], [0], []
    for c in done:
        z = np.load(c)
        T.append(z["tok"]); B.append(np.pad(z["board"], (0, 21 - len(z["board"])))); off.append(off[-1] + len(z["tok"])); names.append(str(z["name"]))
    np.savez(out, tok=np.concatenate(T), board=np.stack(B), off=np.array(off), names=np.array(names))
    print(len(T), "spots", off[-1], "tokens ->", out)


def check(data):
    z = dict(np.load(data))
    worst = 0
    for i in range(len(z["board"])):
        t = z["tok"][z["off"][i] : z["off"][i + 1]]
        # joint-weighted EV sum over the seats (folded ones have EV 0) = 1 pot (no rake)
        tot = 0.0
        for s in range(3):
            m = t[:, 0] == s
            w = t[m, 2].astype(np.float64) * t[m, 4]
            tot += (w * t[m, 3]).sum() / w.sum()
        worst = max(worst, abs(tot - 1))
        if i < 3:
            print(z["names"][i], "tokens", len(t), "EV sum/pot", round(tot, 5), "ev range", t[:, 3].min(), t[:, 3].max())
    print("worst |EV sum - pot| / pot:", worst)


def train(data, args):
    """Batches of spots on one device; all tokens live on the device (2,000 spots = ~130 MB)."""
    import time
    import torch, torch.nn as nn, torch.nn.functional as F
    opt = {"--epochs": "60", "--val": "4", "--dim": "96", "--depth": "3", "--lr": "0.002", "--seed": "1", "--out": "",
           "--limit": "0", "--batch": "8", "--arch": "deepsets", "--heads": "4", "--device": "cuda" if torch.cuda.is_available() else "cpu", "--tag": "", "--holdout": "", "--umix": "0", "--init": "", "--opfrac": "0"}
    over = "--overfit" in args
    a = [x for x in args if x != "--overfit"]
    for i in range(0, len(a), 2):
        assert a[i] in opt, a[i]
        opt[a[i]] = a[i + 1]
    dev, D, seed = opt["--device"], int(opt["--dim"]), int(opt["--seed"])
    torch.manual_seed(seed)
    if dev == "cpu":
        torch.set_num_threads(4)
    z = dict(np.load(data))
    n = len(z["board"])
    ids = list(range(n))
    random.Random(1).shuffle(ids)  # the held-out set does not depend on --seed or --limit
    nv = 0 if over else int(opt["--val"])
    fam = [str(x).rsplit("-", 2)[0] for x in z["names"]]
    hold = set(opt["--holdout"].split(",")) - {""}
    famval = [i for i in ids if fam[i] in hold]
    ids = [i for i in ids if fam[i] not in hold]
    val, tr = ids[:nv], ids[nv:]
    oval = [i for i in val if str(z["names"][i]).startswith("onpol")]  # held-out on-policy spots, reported apart
    if int(opt["--limit"]):
        tr = tr[: int(opt["--limit"])]
    tok, board = torch.tensor(z["tok"]).to(dev), torch.tensor(z["board"]).to(dev)
    off = torch.tensor(z["off"]).to(dev)
    FE = tok.shape[1] - 5

    def gather(spots):
        """tokens of these spots, spot index, seat segment (3 x spot + seat), board rows"""
        s = torch.as_tensor(spots, device=dev)
        ln = off[s + 1] - off[s]
        sp = torch.repeat_interleave(torch.arange(len(s), device=dev), ln)
        start = torch.cumsum(ln, 0) - ln
        idx = off[s][sp] + torch.arange(len(sp), device=dev) - start[sp]
        t = tok[idx]
        return t, sp, 3 * sp + t[:, 0].long(), board[s]

    def seg_weights(t, seg, m):
        w = t[:, 2] * t[:, 4]
        den = torch.zeros(m, device=dev).index_add_(0, seg, w)
        return w / den[seg]  # sums to 1 per (spot, seat)

    def project(ev, w, sp, seat, b, m):
        """folded seats get EV 0; the active seats' joint-weighted EVs add up to the pot (1)"""
        act = 1 - b[sp, 18 + seat]
        tot = torch.zeros(m // 3, device=dev).index_add_(0, sp, w * act * ev)
        n_act = 3 - b[:, 18:21].sum(1)
        return (ev + (1 - tot[sp]) / n_act[sp]) * act

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.inp = nn.Sequential(nn.Linear(FE + 3 + 21, D), nn.GELU(), nn.Linear(D, D))
            s.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(4 * D), nn.Linear(4 * D, 2 * D), nn.GELU(), nn.Linear(2 * D, D)) for _ in range(int(opt["--depth"]))])
            s.out = nn.Linear(D, 1)

        def forward(s, t, sp, seg, b, w, m):
            seat = t[:, 0].long()
            x = s.inp(torch.cat([t[:, 5:], F.one_hot(seat, 3).float(), b[sp]], 1))
            for blk in s.blocks:
                pool = torch.zeros(m, D, device=dev).index_add_(0, seg, x * w[:, None])
                ctx = [pool[3 * sp + (seat + k) % 3] for k in range(3)]
                x = x + blk(torch.cat([x] + ctx, 1))
            return project(s.out(x)[:, 0].float(), w, sp, seat, b, m)

    class Attn(nn.Module):
        """Induced set attention (Set Transformer, Lee et al. 2019): M learned points read all hands of
        the spot, the hands read the points back: cost linear in hands. Reading weighs each hand by its
        range weight (bias log w) plus a learned bias per head and seat."""
        M = 32

        def __init__(s):
            super().__init__()
            s.H = int(opt["--heads"])
            s.pts = nn.Parameter(torch.randn(s.M, D) * 0.02)
            s.nx, s.np, s.nf = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
            s.q1, s.kv1, s.q2, s.kv2 = nn.Linear(D, D), nn.Linear(D, 2 * D), nn.Linear(D, D), nn.Linear(D, 2 * D)
            s.o1, s.o2 = nn.Linear(D, D), nn.Linear(D, D)
            s.seats = nn.Parameter(torch.zeros(s.H, 3))
            s.ff = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))

        def split(s, x):
            return x.reshape(x.shape[0], x.shape[1], s.H, D // s.H).transpose(1, 2)

        def forward(s, x, logw, seat):
            b, n, _ = x.shape
            xn = s.nx(x)
            k, v = s.kv1(xn).chunk(2, -1)
            bias = (logw[:, None] + s.seats[:, seat].transpose(0, 1))[:, :, None]  # (b, heads, 1, n)
            pts = s.pts.expand(b, -1, -1)
            h = F.scaled_dot_product_attention(s.split(s.q1(pts)), s.split(k), s.split(v), attn_mask=bias.to(k.dtype).expand(-1, -1, s.M, -1))
            h = s.np(pts + s.o1(h.transpose(1, 2).reshape(b, s.M, D)))
            k, v = s.kv2(h).chunk(2, -1)
            y = F.scaled_dot_product_attention(s.split(s.q2(xn)), s.split(k), s.split(v))
            x = x + s.o2(y.transpose(1, 2).reshape(b, n, D))
            return x + s.ff(s.nf(x))

    class SetNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.inp = nn.Sequential(nn.Linear(FE + 3 + 21, D), nn.GELU(), nn.Linear(D, D))
            s.blocks = nn.ModuleList([Attn() for _ in range(int(opt["--depth"]))])
            s.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 1))

        def forward(s, t, sp, seg, b, w, m):
            B_ = m // 3
            cnt = torch.bincount(sp, minlength=B_)
            pos = torch.arange(len(sp), device=dev) - (torch.cumsum(cnt, 0) - cnt)[sp]
            N = int(cnt.max())
            seat = t[:, 0].long()
            f = torch.cat([t[:, 5:], F.one_hot(seat, 3).float(), b[sp]], 1)
            x = torch.zeros(B_, N, f.shape[1], device=dev)
            x[sp, pos] = f
            lw = torch.full((B_, N), -1e4, device=dev)  # padding: no attention to it
            lw[sp, pos] = torch.log(w.clamp_min(1e-9))
            st = torch.zeros(B_, N, dtype=torch.long, device=dev)
            st[sp, pos] = seat
            x = s.inp(x)
            for blk in s.blocks:
                x = blk(x, lw, st)
            return project(s.out(x)[sp, pos, 0].float(), w, sp, seat, b, m)

    class MlpNet(nn.Module):
        """DeepStack-style: range mass over equity buckets in, bucket values out (linear interpolation)."""
        K = 64

        def __init__(s):
            super().__init__()
            layers, d = [], 3 * s.K + 21
            for _ in range(int(opt["--depth"])):
                layers += [nn.Linear(d, D), nn.PReLU()]
                d = D
            s.net = nn.Sequential(*layers, nn.Linear(d, 3 * s.K))

        def forward(s, t, sp, seg, b, w, m):
            u = ((t[:, 5] + t[:, 6]) / 2).clamp(0, 1) * (s.K - 1)
            lo = u.floor().clamp(max=s.K - 2)
            fr, lo = u - lo, lo.long()
            base = seg * s.K + lo
            r = torch.zeros(m * s.K, device=dev).index_add_(0, base, w * (1 - fr)).index_add_(0, base + 1, w * fr)
            v = s.net(torch.cat([r.reshape(m // 3, -1) * 10, b], 1)).float().reshape(-1)
            ev = v[base] * (1 - fr) + v[base + 1] * fr
            return project(ev, w, sp, t[:, 0].long(), b, m)

    net = {"deepsets": Net, "set": SetNet, "mlp": MlpNet}[opt["--arch"]]().to(dev)
    if opt["--init"]:
        net.load_state_dict(torch.load(opt["--init"], map_location=dev)["state"])
    print(f"{opt['--tag']} params {sum(p.numel() for p in net.parameters())} train {len(tr)} val {len(val)} on {dev}", flush=True)
    umix = float(opt["--umix"])
    E, B = int(opt["--epochs"]), int(opt["--batch"])
    steps = E * ((len(tr) + B - 1) // B)
    optim = torch.optim.AdamW(net.parameters(), lr=float(opt["--lr"]), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr=float(opt["--lr"]), total_steps=steps)

    def errors(spots, f=None):
        """mean over spots of the weighted abs error and rms, % pot (each seat weighs a third)"""
        mae = rms = uni = 0.0
        with torch.no_grad():
            for i in range(0, len(spots), 16):
                t, sp, seg, b = gather(spots[i : i + 16])
                m = 3 * len(b)
                w = seg_weights(t, seg, m)
                e = (f or net)(t, sp, seg, b, w, m) - t[:, 3]
                lw = w * (1 - b[sp, 18 + t[:, 0].long()]) / (3 - b[:, 18:21].sum(1))[sp]
                z0 = torch.zeros(len(b), device=dev)
                cnt = torch.zeros(m, device=dev).index_add_(0, seg, torch.ones_like(w))
                uni += (z0.index_add(0, sp, lw / w.clamp_min(1e-12) / cnt[seg] * e.abs())).sum().item()
                mae += z0.index_add(0, sp, lw * e.abs()).sum().item()
                rms += z0.index_add(0, sp, lw * e * e).sqrt().sum().item()
        return 100 * mae / len(spots), 100 * rms / len(spots), 100 * uni / len(spots)

    def base_eq(t, sp, seg, b, w, m):  # product of the two equities, scaled per spot to the pot
        x = t[:, 5] * t[:, 6]
        tot = torch.zeros(len(b), device=dev).index_add_(0, sp, w * x)
        return x / tot[sp]

    for nm, S in (("train", tr), ("val", val)):
        if S:
            print(f"baseline {nm}: equity product MAE {errors(S, base_eq)[0]:.2f}% pot")
    rng, t0 = random.Random(seed), time.time()
    of = float(opt["--opfrac"])  # share of each epoch drawn from on-policy spots (0: plain shuffle)
    opt_pool = [i for i in tr if str(z["names"][i]).startswith("onpol")]
    rest_pool = [i for i in tr if not str(z["names"][i]).startswith("onpol")]
    full_n = len(tr)
    for ep in range(E):
        net.train()
        if of and opt_pool:
            k = int(of * full_n)
            tr = [rng.choice(opt_pool) for _ in range(k)] + rng.sample(rest_pool, min(full_n - k, len(rest_pool)))
        rng.shuffle(tr)
        for i in range(0, len(tr), B):
            t, sp, seg, b = gather(tr[i : i + B])
            m = 3 * len(b)
            w = seg_weights(t, seg, m)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                e = net(t, sp, seg, b, w, m) - t[:, 3]
            lw = w * (1 - b[sp, 18 + t[:, 0].long()]) / (3 - b[:, 18:21].sum(1))[sp]
            if umix:  # part of the loss weighs every hand of a seat the same: deviations bring hands that rarely get here
                cnt = torch.zeros(m, device=dev).index_add_(0, seg, torch.ones_like(w))
                lw = (1 - umix) * lw + umix * lw / w.clamp_min(1e-12) / cnt[seg]
            loss = (lw * e.float() ** 2).sum() / len(b)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
            sched.step()
        if (ep + 1) % max(1, E // 10) == 0:
            net.eval()
            m, v = errors(tr if len(tr) < 4000 else tr[:4000]), errors(val) if val else (float("nan"),) * 3
            ov = errors(oval) if oval else (float("nan"),) * 3
            fv = errors(famval) if famval else (float("nan"),) * 3
            print(f"{opt['--tag']} epoch {ep+1}: {time.time()-t0:.0f}s train MAE {m[0]:.2f}% rms {m[1]:.2f}% | val MAE {v[0]:.2f}% rms {v[1]:.2f}% all hands alike {v[2]:.2f}% | on-policy val MAE {ov[0]:.2f}% | held-out families MAE {fv[0]:.2f}%", flush=True)
            if opt["--out"]:
                torch.save({"state": net.state_dict(), "opt": opt, "epoch": ep + 1, "val": v, "train": m}, opt["--out"])


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "prep":
        prep(rest[0], rest[1:])
    elif cmd == "check":
        check(rest[0])
    else:
        train(rest[0], rest[1:])
