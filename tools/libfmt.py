#!/usr/bin/env python3
"""MLF1: compact flop-library blob (spec: library/FORMAT.md) from an engine `solve --dump evs` result.
  libfmt.py encode RESULT_JSON OUT.mlf --meta META_JSON     (meta: id, spot_type, positions, board weight, tree, ...)
  libfmt.py decode IN.mlf [--check RESULT_JSON]              (round-trip errors vs the source)"""
import json, struct, subprocess, sys, argparse
import numpy as np

MAGIC = b'MLF1'
NULL = -32768


def zstd(b, level=19):
    return subprocess.run(['zstd', f'-{level}', '-q', '-c'], input=b, capture_output=True, check=True).stdout


def unzstd(b):
    return subprocess.run(['zstd', '-d', '-q', '-c'], input=b, capture_output=True, check=True).stdout


def to255(s):
    """s [a][h] probabilities -> u8 [a][h], each hand's column sums to 255 (largest remainder); all-zero stays 0."""
    q = np.floor(s * 255 + 1e-9).astype(np.int64)
    col = s.sum(0)
    rem = np.where(col > 0, 255 - q.sum(0), 0)
    frac = s * 255 - q
    order = np.argsort(-frac, axis=0, kind='stable')
    for h in np.nonzero(rem)[0]:
        for k in range(int(rem[h])):
            q[order[k % s.shape[0], h], h] += 1
    return np.clip(q, 0, 255).astype(np.uint8)


def player_hands(res):
    hands = [None, None]
    for n in [res['root']] + res['nodes']:
        p = 0 if n['player'] == 'oop' else 1
        if hands[p] is None:
            hands[p] = [h['hand'] for h in n['hands']]
            w = [h['weight'] for h in n['hands']]
            hands[p] = (hands[p], w)
    return hands


def encode(res, meta):
    pot = meta.get('starting_pot') or res.get('starting_pot') or round(res['ev']['oop'] + res['ev']['ip'])  # pot-share EVs sum to the pot (rake 0)
    hs = player_hands(res)
    nodes_hdr, body = [], []
    for n in res['nodes']:
        p = 0 if n['player'] == 'oop' else 1
        na = len(n['actions'])
        s = np.array([h['strategy'] for h in n['hands']], dtype=np.float64).T  # [a][h]
        ev = np.array([[np.nan if x is None else x for x in (h['action_ev'] or [None] * na)] for h in n['hands']], dtype=np.float64).T
        bound = meta.get('effective_stack') and pot + meta['effective_stack']  # pot-share EV lies in [-stack, pot + stack]
        if bound:  # outside it = engine noise from dividing by ~0 opponent reach (unreached nodes): store as null
            ev[np.abs(ev) > bound * 1.001] = np.nan
        ok = ~np.isnan(ev)
        off = round(float(np.nanmean(ev)), 2) if ok.any() else 0.0
        span = float(np.nanmax(np.abs(ev - off))) if ok.any() else 0.0
        unit = max(pot / 2000.0, span / 32766.0)
        qe = np.where(ok, np.round((np.nan_to_num(ev) - off) / unit), NULL).astype('<i2')
        r = [np.array(n['reach'][i], dtype=np.float64) for i in (0, 1)]
        body += [to255(s).tobytes(), qe.tobytes(), np.round(np.clip(r[0], 0, 1) * 65535).astype('<u2').tobytes(),
                 np.round(np.clip(r[1], 0, 1) * 65535).astype('<u2').tobytes()]
        nodes_hdr.append(dict(path=n['path'], player=n['player'], street=n.get('street', 'flop'), actions=n['actions'],
                              ev_off=off, ev_unit=unit))
    hdr = dict(meta, v=1, starting_pot=pot, exploitability_pct=res['exploitability_pct'], iterations=res['iterations'],
               hands=dict(oop=hs[0][0], ip=hs[1][0]), weights=dict(oop=hs[0][1], ip=hs[1][1]), nodes=nodes_hdr)
    hj = json.dumps(hdr, separators=(',', ':')).encode()
    return MAGIC + zstd(struct.pack('<I', len(hj)) + hj + b''.join(body))


def decode(blob):
    assert blob[:4] == MAGIC, 'not MLF1'
    raw = unzstd(blob[4:])
    (hl,) = struct.unpack('<I', raw[:4])
    hdr = json.loads(raw[4:4 + hl])
    o = 4 + hl
    nh = dict(oop=len(hdr['hands']['oop']), ip=len(hdr['hands']['ip']))
    out = []
    for n in hdr['nodes']:
        na, h = len(n['actions']), nh[n['player']]
        f = np.frombuffer(raw, np.uint8, na * h, o).reshape(na, h) / 255.0; o += na * h
        e = np.frombuffer(raw, '<i2', na * h, o).reshape(na, h).astype(np.float64); o += 2 * na * h
        e = np.where(e == NULL, np.nan, e * n['ev_unit'] + n['ev_off'])
        r0 = np.frombuffer(raw, '<u2', nh['oop'], o) / 65535.0; o += 2 * nh['oop']
        r1 = np.frombuffer(raw, '<u2', nh['ip'], o) / 65535.0; o += 2 * nh['ip']
        out.append(dict(n, freq=f, ev=e, reach=(r0, r1)))
    assert o == len(raw), (o, len(raw))
    return hdr, out


SEATS3 = ('sb', 'bb', 'btn')  # first / second / third to act postflop (engine SPOT_FORMAT v3)


def nodes3(res):
    """3-way dump: the root plus every flop node, root first."""
    ns = list(res.get('nodes', []))
    return ns if ns and ns[0]['path'] == '' else [res['root']] + ns


def encode3(res, meta):
    """3-way flop result (`--dump evs`, depth-limited) -> MLF1 container, header v 2, players 3 (FORMAT.md)."""
    pot = meta['starting_pot']
    ns = nodes3(res)
    hands, weights = {}, {}
    for n in ns:
        if n['player'] not in hands:
            hands[n['player']] = [h['hand'] for h in n['hands']]; weights[n['player']] = [h['weight'] for h in n['hands']]
    nodes_hdr, body = [], []
    bound = pot + meta['effective_stack']
    for n in ns:
        na = len(n['actions'])
        s = np.array([h['strategy'] for h in n['hands']], dtype=np.float64).T
        ev = np.array([[np.nan if x is None else x for x in (h.get('action_ev') or [None] * na)] for h in n['hands']], dtype=np.float64).T
        ev[np.abs(ev) > bound * 1.001] = np.nan
        ok = ~np.isnan(ev)
        off = round(float(np.nanmean(ev)), 2) if ok.any() else 0.0
        span = float(np.nanmax(np.abs(ev - off))) if ok.any() else 0.0
        unit = max(pot / 2000.0, span / 32766.0)
        qe = np.where(ok, np.round((np.nan_to_num(ev) - off) / unit), NULL).astype('<i2')
        rch = n['reach'] if isinstance(n['reach'], dict) else dict(zip(SEATS3, n['reach']))
        body += [to255(s).tobytes(), qe.tobytes()] + [
            np.round(np.clip(np.array(rch[k], dtype=np.float64), 0, 1) * 65535).astype('<u2').tobytes() for k in SEATS3]
        nodes_hdr.append(dict(path=n['path'], player=n['player'], street='flop', actions=n['actions'], ev_off=off, ev_unit=unit))
    hdr = dict(meta, v=2, players=3, seats_order=list(SEATS3), starting_pot=pot, exploitability_pct=res['exploitability_pct'],
               gain=res.get('gain'), ev=res.get('ev'), leaf_net=res.get('leaf_net'), iterations=res['iterations'],
               hands=hands, weights=weights, nodes=nodes_hdr)
    hj = json.dumps(hdr, separators=(',', ':')).encode()
    return MAGIC + zstd(struct.pack('<I', len(hj)) + hj + b''.join(body))


def decode_any(blob):
    """MLF1 container: heads-up (v 1) or 3-way (v 2, players 3). 3-way nodes carry reach = {sb, bb, btn}."""
    assert blob[:4] == MAGIC, 'not MLF1'
    raw = unzstd(blob[4:])
    (hl,) = struct.unpack('<I', raw[:4])
    hdr = json.loads(raw[4:4 + hl])
    if hdr.get('players', 2) != 3:
        return decode(blob)
    o = 4 + hl
    nh = {k: len(hdr['hands'][k]) for k in SEATS3}
    out = []
    for n in hdr['nodes']:
        na, h = len(n['actions']), nh[n['player']]
        f = np.frombuffer(raw, np.uint8, na * h, o).reshape(na, h) / 255.0; o += na * h
        e = np.frombuffer(raw, '<i2', na * h, o).reshape(na, h).astype(np.float64); o += 2 * na * h
        e = np.where(e == NULL, np.nan, e * n['ev_unit'] + n['ev_off'])
        r = {}
        for k in SEATS3:
            r[k] = np.frombuffer(raw, '<u2', nh[k], o) / 65535.0; o += 2 * nh[k]
        out.append(dict(n, freq=f, ev=e, reach=r))
    assert o == len(raw), (o, len(raw))
    return hdr, out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('a'); ap.add_argument('b', nargs='?')
    ap.add_argument('--meta'); ap.add_argument('--check')
    x = ap.parse_args()
    if x.cmd == 'encode':
        res = json.load(open(x.a)); res = res.get('result', res)
        meta = json.load(open(x.meta)) if x.meta else {}
        blob = encode(res, meta); open(x.b, 'wb').write(blob); print(len(blob), 'bytes')
    else:
        hdr, nodes = decode(open(x.a, 'rb').read())
        print(len(nodes), 'nodes', hdr['exploitability_pct'])
        if x.check:
            res = json.load(open(x.check)); res = res.get('result', res)
            fe = ee = re_ = 0.0
            for n, d in zip(res['nodes'], nodes):
                s = np.array([h['strategy'] for h in n['hands']]).T
                ev = np.array([[np.nan if v is None else v for v in h['action_ev']] for h in n['hands']], dtype=float).T
                fe = max(fe, float(np.abs(s - d['freq']).max()))
                ee = max(ee, float(np.nanmax(np.abs(ev - d['ev'])) / hdr['starting_pot'] * 100))
                re_ = max(re_, float(max(np.abs(np.array(n['reach'][i]) - d['reach'][i]).max() for i in (0, 1))))
                assert (np.isnan(ev) == np.isnan(d['ev'])).all()
            print(f'max errors: freq {fe:.4f}, ev {ee:.4f}% of pot, reach {re_:.6f}')
