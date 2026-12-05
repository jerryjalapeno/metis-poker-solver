"""Count decision nodes/actions of a 3-way (and HU) postflop betting tree, per street and acting player.
Model: per street, actions: no bet -> check, bet (n_bet sizes), all-in; facing a bet -> fold, call,
raise (n_raise sizes, while raises < cap), all-in; after an all-in only fold/call. Equal stacks (no side
pots). Street ends when every active, not-all-in player has acted and matched. Amounts are not tracked
(node counts only)."""
import sys, json
from functools import lru_cache

N_BET, N_RAISE, CAP = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])

@lru_cache(None)
def street(active, allin):
    """active: tuple of players still in (order of action); allin: frozenset of all-in players.
    Returns (decision stats {player: [nodes, actions]}, ends: {(active, allin): count of lines})."""
    stats = {}
    ends = {}
    def add_stat(p, na):
        s = stats.setdefault(p, [0, 0]); s[0] += 1; s[1] += na
    def rec(active, allin, i, to_act, bet, raises, shove):
        # to_act: tuple of players who still must act; i unused
        if len(active) == 1:
            ends[('win', 1)] = ends.get(('win', 1), 0) + 1; return
        if not to_act:
            key = (active, allin); ends[key] = ends.get(key, 0) + 1; return
        p = to_act[0]; rest = to_act[1:]
        others = [q for q in active if q != p and q not in allin]
        acts = []
        if not bet:
            acts.append(('check', None))
            for _ in range(N_BET): acts.append(('bet', None))
            acts.append(('allin', None))
        else:
            acts.append(('fold', None)); acts.append(('call', None))
            if not shove and raises < CAP:
                for _ in range(N_RAISE): acts.append(('raise', None))
            if not shove: acts.append(('allin', None))
        add_stat(p, len(acts))
        for a, _ in acts:
            if a == 'check': rec(active, allin, 0, rest, False, raises, shove)
            elif a in ('bet', 'raise', 'allin'):
                na_allin = allin | ({p} if a == 'allin' else set())
                # everyone else still in and not all-in acts again, in order after p
                idx = active.index(p)
                order = active[idx + 1:] + active[:idx]
                again = tuple(q for q in order if q not in na_allin)
                rec(active, frozenset(na_allin), 0, again, True, raises + (a != 'bet' and bet) , shove or a == 'allin')
            elif a == 'call':
                rec(active, allin, 0, rest, bet, raises, shove)
            elif a == 'fold':
                act2 = tuple(q for q in active if q != p)
                rec(act2, allin, 0, tuple(q for q in rest if q != p), bet, raises, shove)
    first = tuple(q for q in active if q not in allin)
    rec(active, allin, 0, first, False, 0, False)
    return stats, ends

def tree(players):
    """streets: list of {player: [nodes, actions]} per street, counting all lines into later streets."""
    per = [dict(), dict(), dict()]
    def go(level, active, allin, mult):
        if level == 3 or len(active) - len(allin) <= 1:
            return
        stats, ends = street(active, allin)
        for p, (n, a) in stats.items():
            s = per[level].setdefault(p, [0, 0]); s[0] += n * mult; s[1] += a * mult
        for key, c in ends.items():
            if key[0] == 'win': continue
            act, al = key
            go(level + 1, act, al, mult * c)
    go(0, players, frozenset(), 1)
    return per

out = {"config": {"bet_sizes": N_BET, "raise_sizes": N_RAISE, "raise_cap": CAP}}
for name, pl in (("hu", (0, 1)), ("3way", (0, 1, 2))):
    out[name] = [{str(p): v for p, v in sorted(d.items())} for d in tree(pl)]
print(json.dumps(out))
