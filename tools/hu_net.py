#!/usr/bin/env python3
"""Heads-up flop policy/EV net from the flop library (MLF1 files), 2026-12-03.

  hu_net.py prep LIBDIR OUTDIR [--hold 0.05] [--workers N] [--limit FLOPS]   one .npz per flop board
  hu_net.py merge OUTDIR OUT.npz
  hu_net.py train DATA.npz [--epochs E] [--dim D] ... --out NET.pt           (held-out flops by board)

Unit: one flop decision node of one solved flop. Tokens: every hand of the actor and of the opponent with a reach
weight at the node. Features: all-in equity and current-strength win share against the other range, percentile in the
own range, reach, card/board features; node features (SPR, pot, to call, position). Output per hand of the actor and
action: strategy logit and EV (share of the starting pot).
"""
import os
import sys
if len(sys.argv) > 1 and sys.argv[1] == "prep":
    os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import glob, itertools, json, random, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../library/tools"))
import value3 as v

A_MAX = 6
TYPES = ["Fold", "Check", "Call", "Bet", "Raise", "AllIn"]


def parse_cards(s):
    return [v.parse_card(s[i:i + 2]) for i in range(0, len(s), 2)]


def board_matrices(board):
    """live combos of the flop, equity matrix and current-strength win matrix (NaN: cards shared)"""
    live = [i for i in range(1326) if v.C1[i] not in board and v.C2[i] not in board]
    c1, c2 = v.C1[live], v.C2[live]
    n = len(live)
    conf = (c1[:, None] == c1) | (c1[:, None] == c2) | (c2[:, None] == c1) | (c2[:, None] == c2)
    win = np.zeros((n, n), np.float32)
    rest = [c for c in range(52) if c not in board]
    runouts = [(a, b) for a, b in itertools.combinations(rest, 2)]
    bd = np.array(board)
    for (a, b) in runouts:
        cards = np.concatenate([np.stack([c1, c2], 1), np.tile(np.append(bd, [a, b]), (n, 1))], 1)
        ok = ~((c1 == a) | (c1 == b) | (c2 == a) | (c2 == b))
        k = v.rank7(cards)
        o = ok[:, None] & ok
        win += ((k[:, None] > k) + 0.5 * (k[:, None] == k)) * o
    five = np.concatenate([np.stack([c1, c2], 1), np.tile(bd, (n, 1))], 1)
    k = v.rank7(five)
    ahead = (k[:, None] > k) + 0.5 * (k[:, None] == k)
    m = np.where(conf, np.nan, win / 990.0)
    # turn-aware: who is ahead after each turn card (6 cards), and which hands each turn card blocks
    turns = np.zeros((len(rest), n, n), np.float16)
    tok = np.zeros((len(rest), n), bool)
    for i, t in enumerate(rest):
        k6 = v.rank7(np.concatenate([np.stack([c1, c2], 1), np.tile(np.append(bd, [t]), (n, 1))], 1))
        turns[i] = (k6[:, None] > k6) + 0.5 * (k6[:, None] == k6)
        tok[i] = ~((c1 == t) | (c2 == t))
    return live, m.astype(np.float32), np.where(conf, np.nan, ahead).astype(np.float32), turns, tok


def turn_feats(turns, tok, okm, ia, io, wo, now):
    """per hand of ia vs the weighted range io: mean and spread over turn cards of the share it is ahead,
    share of turns that improve / worsen it by more than 0.15 (vs `now`)"""
    A = turns[:, ia][:, :, io].astype(np.float32) * okm[np.ix_(ia, io)][None]
    W = tok[:, io] * wo[None]  # (T, no)
    num = np.einsum("tho,to->th", A, W)
    den = np.einsum("ho,to->th", okm[np.ix_(ia, io)], W)
    valid = tok[:, ia] & (den > 1e-9)
    a = np.where(valid, num / np.maximum(den, 1e-9), 0)
    cnt = np.maximum(valid.sum(0), 1)
    mean = a.sum(0) / cnt
    sd = np.sqrt(np.maximum((np.where(valid, a * a, 0)).sum(0) / cnt - mean ** 2, 0))
    up = (valid & (a > now[None] + 0.15)).sum(0) / cnt
    dn = (valid & (a < now[None] - 0.15)).sum(0) / cnt
    return np.stack([mean, sd, up, dn], 1)


def node_state(path, start_pot, stack):
    """(chips in by oop, ip on the flop, last raises) after the path"""
    put = [0, 0]
    p = 0  # oop first
    for tok in [t for t in path.split("/") if t]:
        a = tok.split()[0]
        amt = int(tok.split()[1]) if len(tok.split()) > 1 else 0
        if a in ("Bet", "Raise", "AllIn"):
            put[p] = amt
        elif a == "Call":
            put[p] = put[1 - p]
        p = 1 - p
    return put


def prep_board(args):
    import libfmt
    try:  # no zstd binary needed
        import zstandard
        libfmt.unzstd = lambda b: zstandard.ZstdDecompressor().decompressobj().decompress(b)
    except ImportError:
        pass
    files, out, board = args
    if os.path.exists(out):
        return out, 0
    live, eq, ahead, turns, tokm = board_matrices(board)
    pos = {c: i for i, c in enumerate(live)}
    eq0, ah0 = np.nan_to_num(eq), np.nan_to_num(ahead)
    okm = (~np.isnan(eq)).astype(np.float32)
    nd, tk, off, frq, evq = [], [], [0], [], []
    for f in files:
        try:
            h, nodes = libfmt.decode(open(f, "rb").read())
        except Exception as e:
            print("bad", f, e); continue
        idx = [np.array([pos[v.combo(x)] for x in h["hands"][s]]) for s in ("oop", "ip")]
        sp, st = h["starting_pot"], h["effective_stack"]
        for n in nodes:
            p = 0 if n["player"] == "oop" else 1
            na = len(n["actions"])
            if na < 2 or na > A_MAX:
                continue
            r = n["reach"]
            wa, wo = r[p].astype(np.float32), r[1 - p].astype(np.float32)
            ia, io = idx[p], idx[1 - p]
            den = okm[np.ix_(ia, io)] @ wo
            e = np.where(den > 1e-9, (eq0[np.ix_(ia, io)] @ wo) / np.maximum(den, 1e-9), 0)
            ah = np.where(den > 1e-9, (ah0[np.ix_(ia, io)] @ wo) / np.maximum(den, 1e-9), 0)
            den2 = okm[np.ix_(io, ia)] @ wa
            e2 = np.where(den2 > 1e-9, (eq0[np.ix_(io, ia)] @ wa) / np.maximum(den2, 1e-9), 0)
            ah2 = np.where(den2 > 1e-9, (ah0[np.ix_(io, ia)] @ wa) / np.maximum(den2, 1e-9), 0)
            jw = wa * den
            ok = ~np.isnan(n["ev"]).any(0) & (den > 1e-6)
            if ok.sum() < 5 or jw[ok].sum() <= 0:
                continue
            put = node_state(n["path"], sp, st)
            tocall = put[1 - p] - put[p]
            pot = sp + put[0] + put[1]
            acts = []
            for t in n["actions"]:
                w = t.split()
                amt = int(w[1]) if len(w) > 1 else 0
                add = amt - put[p] if w[0] in ("Bet", "Raise", "AllIn") else (min(tocall, st - put[p]) if w[0] == "Call" else 0)
                acts.append([TYPES.index(w[0]), add / pot, add / st, (add) / sp])
            while len(acts) < A_MAX:
                acts.append([-1, 0, 0, 0])
            row = len(ia) + len(io)
            node = dict(board=board, p=p, spr=st / sp, stack=(st - put[p]) / sp, pot=pot / sp, tocall=tocall / sp, acts=acts, na=na, n_act=int(ok.sum()), board_hash=0, type=os.path.basename(os.path.dirname(f)))
            tfa = turn_feats(turns, tokm, okm, ia[ok], io, wo, ah[ok])
            tfo = turn_feats(turns, tokm, okm, io, ia, wa, ah2)
            for (ii, w, e_, a_, side, oks, tf) in ((ia[ok], wa[ok], e[ok], ah[ok], 1, True, tfa), (io, wo, e2, ah2, 0, False, tfo)):
                o = np.argsort(e_, kind="stable")
                cw = np.empty(len(o)); cw[o] = np.cumsum(w[o]) / max(w.sum(), 1e-9)
                keep = np.ones(len(w), bool) if oks else (w > 1e-5)
                t = np.concatenate([np.stack([np.array(live)[ii], e_, a_, cw, w, np.full(len(w), side)], 1), tf], 1).astype(np.float16)
                tk.append(t[keep])
                if oks:
                    fr = np.zeros((len(w), A_MAX)); ev = np.zeros((len(w), A_MAX))
                    fr[:, :na] = n["freq"][:, ok].T; ev[:, :na] = n["ev"][:, ok].T / sp
                    frq.append(np.round(fr * 255).astype(np.uint8)); evq.append(np.clip(np.round(ev * 1000), -32767, 32767).astype(np.int16))
                    node["jw"] = (jw[ok] / jw[ok].sum()).astype(np.float32)
            off.append(off[-1] + len(tk[-2]) + len(tk[-1]))
            node["n_tok"] = [len(tk[-2]), len(tk[-1])]
            nd.append(node)
    if not nd:
        return out, 0
    np.savez_compressed(out + ".tmp.npz", tok=np.concatenate(tk), freq=np.concatenate(frq), ev=np.concatenate(evq),
                        off=np.array(off), jw=np.concatenate([x["jw"] for x in nd]), ntok=np.array([x["n_tok"] for x in nd]),
                        node=np.array([[x["p"], x["spr"], x["stack"], x["pot"], x["tocall"], x["na"]] for x in nd], np.float32),
                        acts=np.array([x["acts"] for x in nd], np.float32), board=np.array([x["board"] for x in nd], np.int16),
                        types=np.array([x["type"] for x in nd]))
    os.replace(out + ".tmp.npz", out)
    return out, len(nd)


def prep(a):
    lib, outdir = a[0], a[1]
    o = {"--workers": "20", "--limit": "0"}
    for i in range(2, len(a), 2):
        o[a[i]] = a[i + 1]
    os.makedirs(outdir, exist_ok=True)
    by = {}
    for f in glob.glob(lib + "/*/*.mlf"):
        by.setdefault(os.path.basename(f)[:-4], []).append(f)
    names = sorted(by)
    random.Random(3).shuffle(names)
    if int(o["--limit"]):
        names = names[: int(o["--limit"])]
    jobs = [(sorted(by[b]), f"{outdir}/{b}.npz", sorted(parse_cards(b))) for b in names]
    from multiprocessing import Pool
    tot = 0
    with Pool(int(o["--workers"])) as pool:
        for i, (f, n) in enumerate(pool.imap_unordered(prep_board, jobs)):
            tot += n
            if i % 100 == 0:
                print(i, "boards", tot, "nodes", flush=True)
    print("done", tot, "nodes")


def merge(outdir, out):
    """Concatenate the per-board files; boards are told apart by `bid` (held-out boards: hash)."""
    T, F, E, off, J, NT, N, A, B, TY, BID = [], [], [], [0], [], [], [], [], [], [], []
    for k, f in enumerate(sorted(glob.glob(outdir + "/*.npz"))):
        if f.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        T.append(z["tok"]); F.append(z["freq"]); E.append(z["ev"]); J.append(z["jw"]); NT.append(z["ntok"]); N.append(z["node"]); A.append(z["acts"]); B.append(z["board"]); TY += list(map(str, z["types"]))
        BID += [k] * len(z["node"])
        off += list(off[-1] + z["off"][1:])
    act_off = np.concatenate([[0], np.cumsum(np.concatenate(NT)[:, 0])])
    np.savez(out, tok=np.concatenate(T), freq=np.concatenate(F), ev=np.concatenate(E), off=np.array(off), act_off=act_off, jw=np.concatenate(J), ntok=np.concatenate(NT),
             node=np.concatenate(N), acts=np.concatenate(A), board=np.concatenate(B), types=np.array(TY), bid=np.array(BID))
    print(len(BID), "nodes", off[-1], "tokens", out)


def train(data, a):
    import time
    import torch, torch.nn as nn, torch.nn.functional as F
    o = {"--dim": "128", "--depth": "4", "--epochs": "8", "--batch": "48", "--lr": "0.001", "--out": "hu.pt", "--hold": "0.05", "--holdtypes": "3bp_sb_hj,4bp_hj_btn", "--points": "32", "--heads": "4", "--maxnodes": "0", "--seed": "1", "--rel": "1"}
    for i in range(0, len(a), 2):
        assert a[i] in o, a[i]
        o[a[i]] = a[i + 1]
    dev, D = "cuda", int(o["--dim"])
    torch.manual_seed(int(o["--seed"]))
    z = np.load(data)
    tok, freq, ev = (torch.tensor(z[k]).to(dev) for k in ("tok", "freq", "ev"))
    jw = torch.tensor(z["jw"]).to(dev)
    off = torch.tensor(z["off"]).to(dev); aoff = torch.tensor(z["act_off"]).to(dev); ntok = torch.tensor(z["ntok"]).to(dev)
    node = torch.tensor(z["node"]).to(dev); acts = torch.tensor(z["acts"]).to(dev); board = torch.tensor(z["board"].astype(np.int64)).to(dev)
    types, bid = list(z["types"]), z["bid"]
    n = len(node)
    hb = set(random.Random(5).sample(sorted(set(bid)), int(round(len(set(bid)) * float(o["--hold"])))))
    ht = set(o["--holdtypes"].split(","))
    te_b = [i for i in range(n) if bid[i] in hb and types[i] not in ht]
    te_t = [i for i in range(n) if types[i] in ht and bid[i] not in hb]
    tr = [i for i in range(n) if bid[i] not in hb and types[i] not in ht]
    if int(o["--maxnodes"]):
        tr = random.Random(2).sample(tr, min(len(tr), int(o["--maxnodes"])))
    c1 = torch.tensor(v.C2.astype(np.int64)).to(dev); c2 = torch.tensor(v.C1.astype(np.int64)).to(dev)  # c1 the higher card
    print("nodes", n, "train", len(tr), "held-out boards", len(te_b), "held-out types", len(te_t), flush=True)
    NF = 6 + 13 + 4 + 2
    TF = tok.shape[1] - 6  # turn-aware token features (0 for old data)
    rel = o["--rel"] == "1"

    def gather(ids):
        s = torch.as_tensor(ids, device=dev)
        ln = off[s + 1] - off[s]
        B, L = len(s), int(ln.max())
        pos = torch.arange(L, device=dev)[None].expand(B, L)
        m = pos < ln[:, None]
        t = torch.zeros(B, L, tok.shape[1], device=dev)
        ix = (off[s][:, None] + pos)
        t[m] = tok[ix[m]].float()
        nA = ntok[s, 0]
        isact = m & (pos < nA[:, None])
        ai = (aoff[s][:, None] + pos)
        fr = torch.zeros(B, L, A_MAX, device=dev); e = torch.zeros(B, L, A_MAX, device=dev); w = torch.zeros(B, L, device=dev)
        fr[isact] = freq[ai[isact]].float() / 255.0; e[isact] = ev[ai[isact]].float() / 1000.0; w[isact] = jw[ai[isact]]
        if rel:  # EV relative to the hand's best action (grading only looks at differences)
            na_ = node[s, 5].long()
            vm = torch.arange(A_MAX, device=dev)[None] < na_[:, None]
            best = e.masked_fill(~vm[:, None], -1e9).max(-1, keepdim=True)[0]
            e = torch.where(vm[:, None] & isact[..., None], e - best, torch.zeros_like(e))
        return s, t, m, isact, fr, e, w

    class Attn(nn.Module):
        M = int(o["--points"])

        def __init__(s):
            super().__init__()
            s.H = int(o["--heads"])
            s.pts = nn.Parameter(torch.randn(s.M, D) * 0.02)
            s.nx, s.np, s.nf = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
            s.q1, s.kv1, s.q2, s.kv2 = nn.Linear(D, D), nn.Linear(D, 2 * D), nn.Linear(D, D), nn.Linear(D, 2 * D)
            s.o1, s.o2 = nn.Linear(D, D), nn.Linear(D, D)
            s.side = nn.Parameter(torch.zeros(s.H, 2))
            s.ff = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))

        def split(s, x):
            return x.reshape(x.shape[0], x.shape[1], s.H, D // s.H).transpose(1, 2)

        def forward(s, x, lw, side):
            b, N, _ = x.shape
            xn = s.nx(x)
            k, w = s.kv1(xn).chunk(2, -1)
            bias = (lw[:, None] + s.side[:, side].transpose(0, 1))[:, :, None].to(k.dtype)
            pts = s.pts.expand(b, -1, -1)
            h = F.scaled_dot_product_attention(s.split(s.q1(pts)), s.split(k), s.split(w), attn_mask=bias.expand(-1, -1, s.M, -1))
            h = s.np(pts + s.o1(h.transpose(1, 2).reshape(b, s.M, D)))
            k, w = s.kv2(h).chunk(2, -1)
            y = F.scaled_dot_product_attention(s.split(s.q2(xn)), s.split(k), s.split(w))
            x = x + s.o2(y.transpose(1, 2).reshape(b, N, D))
            return x + s.ff(s.nf(x))

    class HuNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.act = nn.Sequential(nn.Linear(len(TYPES) + 3, D), nn.GELU(), nn.Linear(D, D))
            s.inp = nn.Sequential(nn.Linear(4 + 10 + 1 + NF + D + TF, D), nn.GELU(), nn.Linear(D, D))
            s.blocks = nn.ModuleList([Attn() for _ in range(int(o["--depth"]))])
            s.out = nn.Sequential(nn.LayerNorm(2 * D), nn.Linear(2 * D, D), nn.GELU(), nn.Linear(D, 2))

        def forward(s, ids, t, m):
            nd, bd, ac = node[ids], board[ids], acts[ids]
            # actions
            valid = ac[:, :, 0] >= 0
            ty = F.one_hot(ac[:, :, 0].long().clamp(min=0), len(TYPES)).float()
            ae = s.act(torch.cat([ty, torch.log1p(ac[:, :, 1:2]), ac[:, :, 2:3], torch.log1p(ac[:, :, 3:4])], -1)) * valid[..., None]
            asum = ae.sum(1)
            # hand features
            ci = t[:, :, 0].long()
            a, b = c1[ci], c2[ci]
            ra, rb = a // 4, b // 4
            br, bs = bd // 4, bd % 4
            rcnt = lambda r: (br[:, None, :] == r[:, :, None]).sum(-1).float()
            scnt = lambda q: (bs[:, None, :] == q[:, :, None]).sum(-1).float()
            over = lambda r: (br[:, None, :] > r[:, :, None]).sum(-1).float()
            hf = torch.stack([ra / 12.0, rb / 12.0, (ra == rb).float(), (a % 4 == b % 4).float(), rcnt(ra) / 2, rcnt(rb) / 2, scnt(a % 4) / 3, scnt(b % 4) / 3, over(ra) / 3, over(rb) / 3], -1)
            rk = torch.zeros(len(ids), 13, device=dev).scatter_add_(1, br, torch.full(br.shape, 0.5, device=dev))
            sc = torch.zeros(len(ids), 4, device=dev).scatter_add_(1, bs, torch.ones(bs.shape, device=dev)).sort(1, descending=True)[0] / 3
            nf = torch.cat([nd[:, :1], nd[:, 1:2].clamp(min=0.05).log() / 2, nd[:, 2:3].clamp(min=0.05).log() / 2, nd[:, 3:4].log(), torch.log1p(nd[:, 4:5]), nd[:, 5:6] / 6, rk, sc, (nd[:, 4:5] > 0).float(), (nd[:, 3:4] > 1).float()], 1)
            x = torch.cat([t[:, :, 1:4], t[:, :, 6:], torch.log10(t[:, :, 4:5].clamp(min=1e-6)) / 3, hf, t[:, :, 5:6], (nf[:, None].expand(-1, t.shape[1], -1)), asum[:, None].expand(-1, t.shape[1], -1)], -1)
            x = s.inp(x)
            lw = torch.where(m, torch.log(t[:, :, 4].clamp(min=1e-6)), torch.full(m.shape, -1e4, device=dev))
            # normalise weights per side so that attention sees ranges, not their size
            side = t[:, :, 5].long()
            for q in (0, 1):
                sel = m & (side == q)
                tot = (t[:, :, 4] * sel).sum(1, keepdim=True).clamp(min=1e-9)
                lw = torch.where(sel, lw - torch.log(tot), lw)
            for blk in s.blocks:
                x = blk(x, lw, side)
            B, L, _ = x.shape
            h = torch.cat([x[:, :, None].expand(B, L, A_MAX, D), ae[:, None].expand(B, L, A_MAX, D)], -1)
            y = s.out(h).float()
            logit = y[..., 0].masked_fill(~valid[:, None], -1e9)
            q = y[..., 1] * (1 + nd[:, 3:4, None].clamp(max=6))
            if rel:
                q = -F.softplus(q)  # never above the best action
            return logit, q, valid

    net = HuNet().to(dev)
    print("params", sum(p.numel() for p in net.parameters()), flush=True)
    E, BS = int(o["--epochs"]), int(o["--batch"])
    opt = torch.optim.AdamW(net.parameters(), lr=float(o["--lr"]), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(o["--lr"]), total_steps=E * ((len(tr) + BS - 1) // BS) + 1)

    def evaluate(ids, cap=6000):
        ids = random.Random(1).sample(ids, min(len(ids), cap))
        net.eval()
        S = dict.fromkeys(("w", "evp", "evr", "tv", "mg_play", "mg_rand", "n", "mg_pol"), 0.0)
        with torch.no_grad():
            for i in range(0, len(ids), BS):
                s, t, m, isact, fr, e, w = gather(ids[i : i + BS])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logit, q, valid = net(s, t, m)
                pr = logit.float().softmax(-1)
                na = valid.sum(1).float()[:, None, None]
                err = (q - e).abs()
                S["evp"] += (w[..., None] * fr * err).sum().item(); S["evr"] += ((w[..., None] * err * valid[:, None]).sum(-1) / na[:, 0]).sum().item()
                S["tv"] += (w * 0.5 * (pr - fr).abs().sum(-1)).sum().item()
                vm = valid[:, None].float()
                best, pb = e.masked_fill(~valid[:, None], -1e9).max(-1, keepdim=True)[0], q.masked_fill(~valid[:, None], -1e9).max(-1, keepdim=True)[0]
                g, pg = (e >= best - 0.005), (q >= pb - 0.005)
                wrong = (g != pg).float() * vm
                S["mg_play"] += (w[..., None] * fr * wrong).sum().item()
                S["mg_rand"] += ((w[..., None] * wrong).sum(-1) / na[:, 0]).sum().item()
                S["n"] += w.sum().item()
        net.train()
        return {k: round(100 * x / S["n"], 3) for k, x in S.items() if k not in ("n", "w", "mg_pol")}

    rng = random.Random(int(o["--seed"]))
    t0 = time.time(); step = 0
    for ep in range(E):
        rng.shuffle(tr)
        for i in range(0, len(tr), BS):
            s, t, m, isact, fr, e, w = gather(tr[i : i + BS])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit, q, valid = net(s, t, m)
            ce = -(fr * logit.float().log_softmax(-1).clamp(min=-30)).sum(-1)
            he = F.smooth_l1_loss(q, e, reduction="none", beta=0.005 if rel else 0.05) * valid[:, None]
            u = isact.float() / isact.sum(1, keepdim=True).clamp(min=1)
            ww = 0.7 * w + 0.3 * u
            loss = (ww * ce).sum() / len(s) + 3 * ((ww[..., None] * he).sum(-1) / valid.sum(1).float()[:, None]).sum() / len(s)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 400 == 0:
                print(f"step {step} {time.time()-t0:.0f}s loss {loss.item():.4f}", flush=True)
        print(f"epoch {ep+1} {time.time()-t0:.0f}s held-out boards {evaluate(te_b)} | held-out types {evaluate(te_t)}", flush=True)
        torch.save({"state": net.state_dict(), "opt": o}, o["--out"])


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "prep":
        prep(rest)
    elif cmd == "merge":
        merge(rest[0], rest[1])
    elif cmd == "train":
        train(rest[0], rest[1:])
