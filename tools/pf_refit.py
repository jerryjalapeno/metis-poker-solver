#!/usr/bin/env python3
"""Preflop refit round (docs/preflop-design.md section 3): heads-up library spots re-solved on the
solved preflop ranges, so the leverages can be refitted (fit_rho.py) and the preflop solve re-run.

  pf_refit.py spots PFS[.zst] OUTDIR TYPES NFLOPS [TARGET_PCT] [FLOOR]
      TYPES comma-separated library type ids (e.g. srp_btn_bb,srp_sb_bb). For each type: the preflop
      line in the solve (opener / caller / 3-bettor from library/configs/spot_types.json, the tree's
      sizes), both seats' range weights per class at that flop, and NFLOPS flops spread over the
      400-flop texture subset -> OUTDIR/spots/<type>/<board>.json (engine spot, library tree) and
      OUTDIR/jobs.txt (one "type board spot out" per line).
  pf_refit.py encode OUTDIR
      solved results OUTDIR/res/<type>/<board>.json -> OUTDIR/lib/<type>/<board>.mlf (MLF1), for fit_rho.py.

Needs library/tools (spots.py, libfmt.py) on PYTHONPATH or as LIBTOOLS, and engine/tools/pfs.py.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get('LIBTOOLS', os.path.join(HERE, '..', '..', 'library', 'tools')))
import pfs  # noqa: E402

SEATS = ['UTG', 'HJ', 'CO', 'BTN', 'SB', 'BB']


def line_for(t):
    """Seat actions for a library type: [(seat, 'f'|'c'|'r')] in table order, 3-bet pots go around once."""
    kind = t['kind']
    if kind == 'srp':
        opener, caller = t['aggressor'], t['caller']
        acts = []
        for s in SEATS:
            if SEATS.index(s) < SEATS.index(opener):
                acts.append((s, 'f'))
            elif s == opener:
                acts.append((s, 'r'))
            elif s == caller:
                acts.append((s, 'c'))
            else:
                acts.append((s, 'f'))
        return acts
    if kind == '3bp':
        three, opener = t['aggressor'], t['caller']
        acts = []
        for s in SEATS:
            if s == opener:
                acts.append((s, 'r'))
            elif s == three:
                acts.append((s, 'r'))
            elif SEATS.index(s) < SEATS.index(opener):
                acts.append((s, 'f'))
            else:
                acts.append((s, 'f'))
        acts.append((opener, 'c'))
        return acts
    raise ValueError(f"refit supports srp and 3bp types, not {kind}")


def walk(by, acts):
    """Follow the line in the solve; returns {seat: per-class weights} and the path."""
    path, w = '', {}
    for seat, a in acts:
        n = by.get(path.strip())
        if n is None or n['player'] != seat:
            # seats that already folded or are not asked again are skipped
            if a == 'f':
                continue
            raise KeyError(f"no node for {seat} at {path!r}")
        if a == 'r':
            cands = [x for x in n['actions'] if x.startswith('r') and x != 'r100']
            code = min(cands, key=lambda x: float(x[1:]))
        elif a == 'c':
            code = 'c' if 'c' in n['actions'] else 'x'
        else:
            code = 'f'
        i = n['actions'].index(code)
        w[seat] = w.get(seat, 1.0) * n['strategy'][i]
        path += f"{seat}:{code} "
    return w, path.strip()


def range_string(classes, wt, floor=0.0):
    """Range text; `floor` gives every class at least that weight, so classes the solve currently drops
    (e.g. BB hands it no longer defends) still get a postflop EV from the re-solve and a fitted
    leverage instead of the conservative fill. A small floor barely moves the other hands' play."""
    return ','.join(f"{c}:{max(x, floor):.4f}" for c, x in zip(classes, wt) if max(x, floor) >= 1e-3)


def make_spots(pfsp, outdir, types, nflops, target, floor=0.02):
    import spots as libspots
    hdr, nodes = pfs.load(pfsp)
    by = {n['path']: n for n in nodes}
    st = {t['id']: t for t in json.load(open(os.path.join(HERE, '..', '..', 'library', 'configs', 'spot_types.json')))}
    flops = json.load(open(os.path.join(HERE, '..', '..', 'library', 'configs', 'flops_subset400.json')))['flops']
    flops = sorted(flops, key=lambda f: (f['stratum'], f['board']))
    step = max(1, len(flops) // nflops)
    pick = flops[::step][:nflops]
    trees = libspots.load_trees()
    jobs = []
    for tid in types:
        t = st[tid]
        w, path = walk(by, line_for(t))
        oop, ip = range_string(hdr['classes'], w[t['oop_pos']], floor), range_string(hdr['classes'], w[t['ip_pos']], floor)
        d = os.path.join(outdir, 'spots', tid)
        os.makedirs(d, exist_ok=True)
        for f in pick:
            sp = libspots.make(tid, f['board'], t['tree'], target=target, trees=trees)
            sp['oop_range'], sp['ip_range'] = oop, ip
            sp['name'] = f"refit-{tid}-{f['board']}"
            p = os.path.join(d, f"{f['board']}.json")
            json.dump(sp, open(p, 'w'))
            jobs.append(f"{tid} {f['board']} {p} {os.path.join(outdir, 'res', tid, f['board'] + '.json')}")
        print(f"{tid}: line {path!r}, oop {sum(x for x in w[t['oop_pos']]) / 169:.3f} ip {sum(x for x in w[t['ip_pos']]) / 169:.3f} "
              f"(mean class weight), {len(pick)} flops")
    open(os.path.join(outdir, 'jobs.txt'), 'w').write('\n'.join(jobs) + '\n')
    json.dump({f['board']: f for f in pick}, open(os.path.join(outdir, 'flops.json'), 'w'))


def encode(outdir):
    import libfmt
    st = {t['id']: t for t in json.load(open(os.path.join(HERE, '..', '..', 'library', 'configs', 'spot_types.json')))}
    flops = json.load(open(os.path.join(outdir, 'flops.json')))
    n = 0
    for tid in sorted(os.listdir(os.path.join(outdir, 'res'))):
        for f in sorted(os.listdir(os.path.join(outdir, 'res', tid))):
            board = f[:-5]
            res = json.load(open(os.path.join(outdir, 'res', tid, f)))
            meta = dict(id=f"refit-{tid}-{board}", spot_type=tid, board=board, flop_weight=flops[board]['weight'],
                        tree=st[tid]['tree'], chips_per_bb=100, starting_pot=int(round(st[tid]['pot'] * 100)),
                        effective_stack=int(round(st[tid]['stack'] * 100)),
                        engine_commit='refit')
            d = os.path.join(outdir, 'lib', tid)
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, board + '.mlf'), 'wb').write(libfmt.encode(res, meta))
            n += 1
    print(f"encoded {n} spots")


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'spots':
        make_spots(sys.argv[2], sys.argv[3], sys.argv[4].split(','), int(sys.argv[5]),
                   float(sys.argv[6]) if len(sys.argv) > 6 else 0.5, float(sys.argv[7]) if len(sys.argv) > 7 else 0.02)
    elif cmd == 'encode':
        encode(sys.argv[2])
