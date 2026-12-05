# MLF1: flop-library blob (library chat, 2026-12-02)

One solved flop spot = flop-street decision nodes from `solve --dump evs` (engine >= 556f4fd), compact.
Encoder/decoder: `library/tools/libfmt.py`. Backend MLB1 doesn't fit flop EVs (its 0.1-chip i16 overflows: single-raised-pot
EVs reach 37 pots at 100 chips/bb), so MLF1 stores EVs per node with a pot-relative scale.

```
"MLF1" + zstd(level 19) of:
  u32 LE header_len, header JSON (UTF-8)
  per node, in header order (actor = node.player, H = len(hands[actor])):
    freq  u8  [action][H]   each hand's column sums to 255 (largest remainder); all-zero = hand not in range
    ev    i16 LE [action][H] chips = value * ev_unit + ev_off; -32768 = null (no compatible opponent combo)
    reach u16 LE [len(hands.oop)] then [len(hands.ip)]   x / 65535 (range weight x own action probabilities)
```

Header: `v` (1), `id`, `spot_type` (`srp_btn_bb` ...), `oop_pos`, `ip_pos`, `board`, `flop_weight` (raw flops it stands
for, of 22,100), `texture`, `tree` (name + sizes), `chips_per_bb` (100), `starting_pot`, `effective_stack`,
`exploitability_pct`, `iterations`, `engine_commit`, `hands` {oop, ip} (engine order), `weights` {oop, ip},
`nodes` [{`path`, `player`, `street`, `actions`, `ev_off`, `ev_unit`}].

- EV convention = engine pot-share (final share of the pot minus own chips put in from the flop on), chips.
- `ev_unit = max(starting_pot / 2000, max|ev - ev_off| / 32766)` per node. Measured round trip on a single-raised-pot
  subgame: freq error <= 0.0026, EV error <= 0.041% of the pot (grading tolerance 0.5%), reach error <= 1e-5.
  Grades from quantized EVs differ from the raw solve's on <= 0.14% of actions (pot/2000 test, section 4 of docs/m3-notes.md).
- Size: 19-38 KB per flop spot (flop nodes only). Turn/river drill nodes are re-solved on demand, not stored.

## 3-way (header `v` 2, `players` 3; library chat, 2026-12-04)

Same container and magic (`MLF1`), so the backend's upload API takes it unchanged; readers branch on `players`.
`libfmt.encode3` / `decode_any`.

```
per node, in header order (actor = node.player in sb | bb | btn, H = len(hands[actor])):
    freq  u8  [action][H]          as heads-up
    ev    i16 LE [action][H]       as heads-up (pot-share: a third of the starting pot each, in the leaf net's game)
    reach u16 LE [len(hands.sb)] then [len(hands.bb)] then [len(hands.btn)]
```

Header adds: `players` 3, `seats_order` ["sb", "bb", "btn"] (first / second / third to act on the flop), `seats`
{sb, bb, btn: table position, e.g. {sb: "BB", bb: "CO", btn: "BTN"}; REC = a recreational player}, `leaf_net`,
`gain` {sb, bb, btn} (best-response gains, chips), `ev` {sb, bb, btn}. `hands`/`weights` are keyed sb / bb / btn.
Flop nodes only: depth-limited solves end at the turn (value-net leaves), so there are no turn/river nodes to re-solve
exactly; results are approximate (label them so in the app).
