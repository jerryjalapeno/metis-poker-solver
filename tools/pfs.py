#!/usr/bin/env python3
"""Read PFS1 preflop solve files (engine/src/pfsolve.rs write_pfs; docs/preflop-design.md section 4).

usage:
  pfs.py check PFS[.zst] [CHART.json]     first-in raise share per seat (vs the reference chart's RFI pct),
                                          SB/BB defence vs each open, solve gains and EVs
  pfs.py summary PFS[.zst] OUT.json       per-class strategy and action EV for the main lines (opens, flats,
                                          3-bets, 4-bets, jams with at most 3 seats in), for the app and bots
  pfs.py node PFS[.zst] "PATH"            one node: actions, combo-weighted frequencies, top classes
"""
import json
import struct
import subprocess
import sys

import numpy as np

NC = 169


def combos(c):
    r, col = divmod(c, 13)
    return 6 if r == col else (4 if r < col else 12)


W = np.array([combos(c) for c in range(NC)], dtype=np.float64)


def load(path):
    raw = open(path, 'rb').read()
    if path.endswith('.zst'):
        raw = subprocess.run(['zstd', '-d', '-q', '-c'], input=raw, capture_output=True, check=True).stdout
    assert raw[:4] == b'PFS1', 'not PFS1'
    (hl,) = struct.unpack('<I', raw[4:8])
    hdr = json.loads(raw[8:8 + hl])
    o = 8 + hl
    nodes = []
    for n in hdr['nodes']:
        na = len(n['actions'])
        s = np.frombuffer(raw, '<u2', na * NC, o).reshape(na, NC) / 65535.0
        o += 2 * na * NC
        e = np.frombuffer(raw, '<f4', (na + 1) * NC, o).reshape(na + 1, NC).astype(np.float64)
        o += 4 * (na + 1) * NC
        nodes.append(dict(n, strategy=s, ev=e[:na], reach=e[na]))
    assert o == len(raw), (o, len(raw))
    return hdr, nodes


def freqs(n):
    w = W * n['reach']
    return (n['strategy'] * w).sum(1) / max(w.sum(), 1e-30)


def node_ev(n):
    return (n['strategy'] * np.nan_to_num(n['ev'])).sum(0)


def check(path, chart=None):
    hdr, nodes = load(path)
    by = {n['path']: n for n in nodes}
    print(f"{path}: {len(nodes)} nodes, {hdr['iterations']} iterations, rake {hdr.get('rake')}")
    print("ev bb/hand  " + " ".join(f"{s} {v:+.3f}" for s, v in zip(hdr['seats'], hdr['ev_bb'])))
    print("gain bb/hand " + " ".join(f"{s} {v:.4f}" for s, v in zip(hdr['seats'], hdr['gain_bb'])))
    ref = {}
    if chart:
        spots = json.load(open(chart))['spots']
        for k, v in spots.items():
            if v.get('family') == 'rfi':
                ref[v['hero']] = v['pct']
    path_ = ''
    for seat in hdr['seats'][:5]:
        n = by.get(path_.strip())
        if n is None:
            break
        f = dict(zip(n['actions'], freqs(n)))
        raise_ = sum(v for a, v in f.items() if a.startswith('r'))
        limp = f.get('c', 0.0)
        r = ref.get(seat if seat != 'BTN' else 'BTN')
        print(f"{seat} first in: raise {100 * raise_:.1f}%" + (f", limp {100 * limp:.1f}%" if limp else "") +
              (f"   (chart {r:.1f}%)" if r is not None else ""))
        if seat != 'SB':
            opener = path_ + f"{seat}:r2.5 "
            rest = [s for s in hdr['seats'] if hdr['seats'].index(s) > hdr['seats'].index(seat)]
            line = opener
            for s in rest:
                m = by.get(line.strip())
                if m is None:
                    break
                if s in ('SB', 'BB') or s == rest[0]:
                    fm = dict(zip(m['actions'], freqs(m)))
                    print("    vs open, " + s + ": " + " ".join(f"{a} {100 * v:.1f}%" for a, v in fm.items()))
                line += f"{s}:f "
        path_ += f"{seat}:f "


def main_lines(nodes):
    """Nodes on lines with at most 3 seats voluntarily in and no limp-reraise wars: what the app shows."""
    keep = []
    for n in nodes:
        acts = [p.split(':')[1] for p in n['path'].split()] if n['path'] else []
        vol = len({p.split(':')[0] for p in n['path'].split() if p.split(':')[1] != 'f'}) if n['path'] else 0
        raises = sum(a.startswith('r') for a in acts)
        if vol <= 3 and raises <= 4:
            keep.append(n)
    return keep


def summary(path, outp):
    hdr, nodes = load(path)
    out = dict(format='metis-preflop-summary-1', source=path, iterations=hdr['iterations'], rake=hdr.get('rake'),
               ev_bb=hdr['ev_bb'], gain_bb=hdr['gain_bb'], classes=hdr['classes'], nodes=[])
    for n in main_lines(nodes):
        if n['reach'].max() <= 0:
            continue
        out['nodes'].append(dict(path=n['path'], player=n['player'], actions=n['actions'],
                                 freq=[round(float(x), 4) for x in freqs(n)],
                                 strategy=[[round(float(x), 3) for x in row] for row in n['strategy']],
                                 ev_bb=[[None if np.isnan(x) else round(float(x), 3) for x in row] for row in n['ev']],
                                 reach=[round(float(x), 4) for x in n['reach']]))
    json.dump(out, open(outp, 'w'), separators=(',', ':'))
    print(f"{outp}: {len(out['nodes'])} of {len(nodes)} nodes")


def show(path, p):
    hdr, nodes = load(path)
    n = {x['path']: x for x in nodes}[p]
    print(n['player'], " ".join(f"{a} {100 * v:.1f}%" for a, v in zip(n['actions'], freqs(n))))
    ev = node_ev(n)
    order = np.argsort(-ev)
    for c in order[:12]:
        if n['reach'][c] > 0:
            print(f"  {hdr['classes'][c]:4s} ev {ev[c]:+.3f} " + " ".join(f"{a} {x:.2f}" for a, x in zip(n['actions'], n['strategy'][:, c])))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'check':
        check(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    elif cmd == 'summary':
        summary(sys.argv[2], sys.argv[3])
    elif cmd == 'node':
        show(sys.argv[2], sys.argv[3])
