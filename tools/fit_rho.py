#!/usr/bin/env python3
"""Fit per-class postflop leverages for the preflop solve from the heads-up library.

docs/preflop-design.md section 2. For each library spot type: per-combo flop-root EVs (OOP from the
root node; IP from its nodes after each OOP action, weighted by OOP's action frequencies given IP's
combo) -> pot share per class (flop weight x range weight x opponent mass; pot-share EVs can exceed
the pot or go below zero), then a leverage a per class and side so that the zero-sum pairwise model

    V_i(h, b) = e(h,b) + e(h,b) (1 - e(h,b)) (a_i(h) - a_j(b))

reproduces those shares against the library's own ranges (linear least squares). Classes outside a
range get a feature regression of the fitted leverages (`fill`).

usage: fit_rho.py EQ.bin LIBDIR SPOT_TYPES.json OUT.json [max_flops_per_type]
Needs numpy, the zstd CLI and libfmt.py (library/tools) next to this file or on PYTHONPATH.
"""
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libfmt  # noqa: E402

NC = 169
RANKS = '23456789TJQKA'


def card(s):
    return RANKS.index(s[0]) * 4 + 'cdhs'.index(s[1])


def class_of(a, b):
    """Mirror of preflop::class_of (13x13 grid, row/col 0 = ace)."""
    ra, rb = 12 - (a >> 2), 12 - (b >> 2)
    hi, lo = min(ra, rb), max(ra, rb)
    if ra == rb:
        return ra * 14
    if (a & 3) == (b & 3):
        return hi * 13 + lo
    return lo * 13 + hi


def load_eq(path):
    b = open(path, 'rb').read()
    assert b[:5] == b'PFEQ1'
    a = np.frombuffer(b, '<f4', offset=10)
    return (a[:NC * NC].reshape(NC, NC).astype(np.float64), a[NC * NC:2 * NC * NC].reshape(NC, NC).astype(np.float64))


def masks(hands):
    m = np.zeros((len(hands), 52), bool)
    for i, h in enumerate(hands):
        m[i, card(h[:2])] = True
        m[i, card(h[2:])] = True
    return m


def root_shares(hdr, nodes):
    """Per-combo pot share at the flop root for oop and ip, plus each combo's opponent mass."""
    pot = float(hdr['starting_pot'])
    H = hdr['hands']
    W = {k: np.array(hdr['weights'][k], dtype=np.float64) for k in ('oop', 'ip')}
    mo, mi = masks(H['oop']), masks(H['ip'])
    C = (mo.astype(np.uint8) @ mi.T.astype(np.uint8)) == 0  # compatible pairs, oop x ip
    byp = {n['path']: n for n in nodes}
    root = byp['']
    assert root['player'] == 'oop', root['player']
    ev = np.nan_to_num(root['ev'])
    s_oop = (root['freq'] * ev).sum(0) / pot
    den_ip = W['oop'] @ C  # oop mass per ip combo
    s_ip = np.zeros(len(H['ip']))
    for a, lab in enumerate(root['actions']):
        ch = byp.get(lab)
        num = (W['oop'] * root['freq'][a]) @ C
        p_a = np.where(den_ip > 0, num / np.maximum(den_ip, 1e-30), 0.0)
        if ch is None or ch['player'] != 'ip':
            raise ValueError(f"no ip node after {lab!r}")
        s_ip += p_a * (ch['freq'] * np.nan_to_num(ch['ev'])).sum(0) / pot
    den_oop = C @ W['ip']
    return dict(oop=(s_oop, W['oop'], den_oop), ip=(s_ip, W['ip'], den_ip))


def fit(E, N, t, ok, R, ridge=1e-6):
    """Least squares for the leverages of both sides (exact up to the shared-shift degeneracy, which
    the small ridge pins). Pairwise share model: V_i(h,b) = e + e(1-e)(a_i(h) - a_j(b))."""
    G = E * (1 - E)
    rows, rhs = [], []
    for side, (i, j) in enumerate((('oop', 'ip'), ('ip', 'oop'))):
        w = R[j][None, :] * N
        W = np.maximum(w.sum(1), 1e-30)
        ebar = (w * E).sum(1) / W
        g = (w * G).sum(1) / W
        M = np.zeros((NC, 2 * NC))
        M[np.arange(NC), side * NC + np.arange(NC)] = g
        M[:, (1 - side) * NC:(2 - side) * NC] = -(w * G) / W[:, None]
        for h in np.where(ok[i])[0]:
            rows.append(M[h])
            rhs.append(t[i][h] - ebar[h])
    A, y = np.array(rows), np.array(rhs)
    A = np.vstack([A, np.sqrt(ridge) * np.eye(2 * NC)])
    y = np.concatenate([y, np.zeros(2 * NC)])
    sol = np.linalg.lstsq(A, y, rcond=None)[0]
    x = {'oop': sol[:NC].copy(), 'ip': sol[NC:].copy()}
    res = {}
    for i, j in (('oop', 'ip'), ('ip', 'oop')):
        w = R[j][None, :] * N
        W = np.maximum(w.sum(1), 1e-30)
        m = (w * (E + G * (x[i][:, None] - x[j][None, :]))).sum(1) / W
        res[i] = float(np.max(np.abs(m - t[i])[ok[i]])) if ok[i].any() else 0.0
    for i, j in (('oop', 'ip'), ('ip', 'oop')):
        w = R[j][None, :] * N
        ebar = (w * E).sum(1) / np.maximum(w.sum(1), 1e-30)
        x[i] = fill(x[i], ok[i], ebar, R[i])
    return x, res


def features(ebar):
    """Per-class features for the leverage fill: equity vs the opponent range, suited, pair, gap, ranks."""
    f = np.zeros((NC, 9))
    for c in range(NC):
        r, col = divmod(c, 13)
        hi, lo = 12 - min(r, col), 12 - max(r, col)
        gap = abs(r - col)
        f[c] = [1.0, ebar[c], ebar[c] ** 2, float(r < col), float(r == col), gap / 12.0, min(gap, 4) / 4.0, hi / 12.0, lo / 12.0]
    return f


def fill(a, ok, ebar, weight):
    """Leverages for classes outside a library range (no data): a weighted ridge regression of the fitted
    leverages on hand features (so offsuit junk does not inherit a suited connector's playability, as the
    first fill, copying the closest-equity fitted class, did), clipped to the fitted 5-95% range.
    The outermost 5% of fitted values (AA-like stack-off leverages) are left out of the regression."""
    fi = np.where(ok)[0]
    if len(fi) < 12:
        out = a.copy()
        out[~ok] = np.median(a[fi]) if len(fi) else 0.0
        return out
    lo, hi = np.percentile(a[fi], [5, 95])
    tr = fi[(a[fi] >= lo) & (a[fi] <= hi)]
    X = features(ebar)
    wt = np.sqrt(np.maximum(weight[tr], 1e-3) * np.array([combos(c) for c in tr]))
    A = np.vstack([X[tr] * wt[:, None], np.sqrt(1e-3) * np.eye(X.shape[1])])
    y = np.concatenate([a[tr] * wt, np.zeros(X.shape[1])])
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    out = a.copy()
    out[~ok] = np.clip(X[~ok] @ beta, lo, hi)
    return out


def combos(c):
    r, col = divmod(c, 13)
    return 6 if r == col else (4 if r < col else 12)


def main():
    eqp, libdir, stp, outp = sys.argv[1:5]
    maxf = int(sys.argv[5]) if len(sys.argv) > 5 else 400
    E, N = load_eq(eqp)
    types = {t['id']: t for t in json.load(open(stp))}
    out = {}
    for tid in sorted(os.listdir(libdir)):
        d = os.path.join(libdir, tid)
        if not os.path.isdir(d) or tid not in types or tid.startswith('iso'):
            continue
        files = sorted(f for f in os.listdir(d) if f.endswith('.mlf'))
        random.Random(tid).shuffle(files)
        files = files[:maxf]
        num = {k: np.zeros(NC) for k in ('oop', 'ip')}
        wsum = {k: np.zeros(NC) for k in ('oop', 'ip')}
        rc = {k: np.zeros(NC) for k in ('oop', 'ip')}
        rn = {k: np.zeros(NC) for k in ('oop', 'ip')}
        zs, nf = [], 0
        for f in files:
            try:
                hdr, nodes = libfmt.decode(open(os.path.join(d, f), 'rb').read())
                sh = root_shares(hdr, nodes)
            except Exception as e:  # a malformed or unusual spot: skip it, count it
                print(f"skip {tid}/{f}: {e}", file=sys.stderr)
                continue
            nf += 1
            fw = float(hdr.get('flop_weight', 1))
            tot = 0.0
            for k in ('oop', 'ip'):
                s, w, den = sh[k]
                cls = np.array([class_of(card(h[:2]), card(h[2:])) for h in hdr['hands'][k]])
                np.add.at(num[k], cls, fw * w * den * s)
                np.add.at(wsum[k], cls, fw * w * den)
                np.add.at(rc[k], cls, w)
                np.add.at(rn[k], cls, 1.0)
                tot += (w * den * s).sum() / max((w * den).sum(), 1e-30)
            zs.append(tot)
        if nf == 0:
            continue
        t = {k: np.where(wsum[k] > 0, num[k] / np.maximum(wsum[k], 1e-30), 0.0) for k in num}
        R = {k: np.where(rn[k] > 0, rc[k] / np.maximum(rn[k], 1), 0.0) for k in num}
        ok = {k: (wsum[k] > 0) & (R[k] > 1e-3) for k in num}
        x, res = fit(E, N, t, ok, R)
        ty = types[tid]
        out[tid] = dict(oop_pos=ty['oop_pos'], ip_pos=ty['ip_pos'], kind=ty['kind'], aggressor=ty['aggressor'],
                        pot=ty['pot'], freq=ty.get('freq'), flops=nf,
                        zero_sum=float(np.mean(zs)), resid_oop=res['oop'], resid_ip=res['ip'],
                        a_oop=[round(float(v), 4) for v in x['oop']],
                        a_ip=[round(float(v), 4) for v in x['ip']],
                        share_oop=[round(float(v), 4) for v in t['oop']],
                        share_ip=[round(float(v), 4) for v in t['ip']],
                        fitted_oop=[bool(v) for v in ok['oop']], fitted_ip=[bool(v) for v in ok['ip']])
        print(f"{tid}: {nf} flops, zero-sum {np.mean(zs):.4f}, resid oop {res['oop']:.4f} ip {res['ip']:.4f}, "
              f"a oop med {np.median(x['oop'][ok['oop']]):.3f} ip med {np.median(x['ip'][ok['ip']]):.3f}",
              flush=True)
    json.dump(out, open(outp, 'w'))


if __name__ == '__main__':
    main()
