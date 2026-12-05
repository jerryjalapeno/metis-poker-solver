#!/usr/bin/env python3
"""Fit per-class postflop leverages for 3-way preflop terminals from the 3-way flop library.

docs/preflop-design.md section 2. Model, zero-sum for every hand triple (E = all-in pot share):

    V_i = E_i (1 + a_i - (a_i E_i + a_j E_j + a_k E_k))

Per spot type: each role's (sb/bb/btn = first/second/third to act) flop-root EV per combo is the
EV at its first decision node, weighted by the chance the other two reach that node given the combo
(their stored reaches, card removal pairwise); classes are pooled over flops (flop weight x range
weight x opponent mass) and the 3 x 169 leverages solved by least squares (small ridge for the
shared-shift degeneracy). Classes outside a range: fit_rho.fill (feature regression).

usage: fit_lev3.py EQ.bin LIBDIR3 OUT.json [max_flops_per_type]
"""
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libfmt  # noqa: E402
from fit_rho import NC, card, class_of, fill, masks  # noqa: E402

ROLES = ('sb', 'bb', 'btn')


def load_eq3(path):
    b = open(path, 'rb').read()
    assert b[:5] == b'PFEQ1' and b[9] == 1, 'need the 3-way table'
    a = np.frombuffer(b, '<f4', offset=10)
    o = 2 * NC * NC
    n = NC ** 3
    return a[o:o + n].reshape(NC, NC, NC).astype(np.float64), a[o + n:o + 2 * n].reshape(NC, NC, NC).astype(np.float64)


def root_shares3(hdr, nodes):
    pot = float(hdr['starting_pot'])
    H = {r: hdr['hands'][r] for r in ROLES}
    W = {r: np.array(hdr['weights'][r], dtype=np.float64) for r in ROLES}
    M = {r: masks(H[r]).astype(np.uint8) for r in ROLES}
    C = {(x, y): (M[x] @ M[y].T) == 0 for x in ROLES for y in ROLES if x != y}
    byp = {n['path']: n for n in nodes}

    def actors(path):
        parts = path.split('/') if path else []
        return [byp['/'.join(parts[:i])]['player'] for i in range(len(parts))]

    out = {}
    for x in ROLES:
        others = [y for y in ROLES if y != x]
        firsts = [n for n in nodes if n['player'] == x and x not in actors(n['path'])]
        ev = np.zeros(len(H[x]))
        psum = np.zeros(len(H[x]))
        den = {y: C[(x, y)] @ W[y] for y in others}
        for n in firsts:
            p = np.ones(len(H[x]))
            for y in others:
                num = C[(x, y)] @ np.asarray(n['reach'][y], dtype=np.float64)
                p *= np.where(den[y] > 0, num / np.maximum(den[y], 1e-30), 0.0)
            ev += p * (n['freq'] * np.nan_to_num(n['ev'])).sum(0)
            psum += p
        mass = den[others[0]] * den[others[1]]
        out[x] = (ev / pot, W[x], mass, psum)
    return out


def fit3(E3, N3, t, ok, R, ridge=1e-6):
    Ej = np.einsum('bac->abc', E3)  # [h,b,c] = share of the seat holding b
    Ek = np.einsum('cab->abc', E3)  # [h,b,c] = share of the seat holding c
    rows, rhs = [], []
    idx = {r: i for i, r in enumerate(ROLES)}
    for i in ROLES:
        j, k = [y for y in ROLES if y != i]
        w = R[j][None, :, None] * R[k][None, None, :] * N3
        Wt = np.maximum(w.sum((1, 2)), 1e-30)
        ebar = (w * E3).sum((1, 2)) / Wt
        gi = (w * E3 * (1 - E3)).sum((1, 2)) / Wt
        gj = (w * E3 * Ej).sum(2) / Wt[:, None]  # [h, b]
        gk = (w * E3 * Ek).sum(1) / Wt[:, None]  # [h, c]
        A = np.zeros((NC, 3 * NC))
        A[np.arange(NC), idx[i] * NC + np.arange(NC)] = gi
        A[:, idx[j] * NC:(idx[j] + 1) * NC] = -gj
        A[:, idx[k] * NC:(idx[k] + 1) * NC] = -gk
        for h in np.where(ok[i])[0]:
            rows.append(A[h])
            rhs.append(t[i][h] - ebar[h])
    A = np.vstack([np.array(rows), np.sqrt(ridge) * np.eye(3 * NC)])
    y = np.concatenate([np.array(rhs), np.zeros(3 * NC)])
    sol = np.linalg.lstsq(A, y, rcond=None)[0]
    a = {r: sol[idx[r] * NC:(idx[r] + 1) * NC].copy() for r in ROLES}
    res = {}
    for i in ROLES:
        j, k = [y for y in ROLES if y != i]
        w = R[j][None, :, None] * R[k][None, None, :] * N3
        Wt = np.maximum(w.sum((1, 2)), 1e-30)
        V = E3 * (1 + a[i][:, None, None] - (a[i][:, None, None] * E3 + a[j][None, :, None] * Ej + a[k][None, None, :] * Ek))
        m = (w * V).sum((1, 2)) / Wt
        res[i] = float(np.max(np.abs(m - t[i])[ok[i]])) if ok[i].any() else 0.0
        ebar = (w * E3).sum((1, 2)) / Wt
        a[i] = fill(a[i], ok[i], ebar, R[i])
    return a, res


def main():
    eqp, libdir, outp = sys.argv[1:4]
    maxf = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    E3, N3 = load_eq3(eqp)
    out = {}
    for tid in sorted(os.listdir(libdir)):
        d = os.path.join(libdir, tid)
        if not os.path.isdir(d):
            continue
        files = sorted(f for f in os.listdir(d) if f.endswith('.mlf'))
        random.Random(tid).shuffle(files)
        files = files[:maxf]
        num = {r: np.zeros(NC) for r in ROLES}
        wsum = {r: np.zeros(NC) for r in ROLES}
        rc = {r: np.zeros(NC) for r in ROLES}
        rn = {r: np.zeros(NC) for r in ROLES}
        zs, ps, nf, seats = [], [], 0, None
        for f in files:
            try:
                hdr, nodes = libfmt.decode_any(open(os.path.join(d, f), 'rb').read())
                sh = root_shares3(hdr, nodes)
            except Exception as e:
                print(f"skip {tid}/{f}: {e}", file=sys.stderr)
                continue
            nf += 1
            seats = hdr['seats']
            fw = float(hdr.get('flop_weight', 1))
            tot = 0.0
            for r in ROLES:
                s, w, mass, psum = sh[r]
                cls = np.array([class_of(card(h[:2]), card(h[2:])) for h in hdr['hands'][r]])
                np.add.at(num[r], cls, fw * w * mass * s)
                np.add.at(wsum[r], cls, fw * w * mass)
                np.add.at(rc[r], cls, w)
                np.add.at(rn[r], cls, 1.0)
                tot += (w * mass * s).sum() / max((w * mass).sum(), 1e-30)
                ps.append(float((w * psum).sum() / max(w.sum(), 1e-30)))
            zs.append(tot)
        if nf == 0:
            continue
        t = {r: np.where(wsum[r] > 0, num[r] / np.maximum(wsum[r], 1e-30), 0.0) for r in ROLES}
        R = {r: np.where(rn[r] > 0, rc[r] / np.maximum(rn[r], 1), 0.0) for r in ROLES}
        ok = {r: (wsum[r] > 0) & (R[r] > 1e-3) for r in ROLES}
        a, res = fit3(E3, N3, t, ok, R)
        out[tid] = dict(seats=seats, flops=nf, zero_sum=float(np.mean(zs)), path_prob=float(np.mean(ps)),
                        resid={r: res[r] for r in ROLES},
                        **{f"a_{r}": [round(float(v), 4) for v in a[r]] for r in ROLES},
                        **{f"fitted_{r}": [bool(v) for v in ok[r]] for r in ROLES})
        print(f"{tid}: {nf} flops, seats {seats}, zero-sum {np.mean(zs):.4f}, reach sum {np.mean(ps):.3f}, "
              f"resid " + " ".join(f"{r} {res[r]:.4f}" for r in ROLES), flush=True)
    json.dump(out, open(outp, 'w'))


if __name__ == '__main__':
    main()
