# Spot format (engine M2: flop, turn and river)

Owner: engine chat. Version 2 (2026-12-01), backward compatible with v1: every v1 river spot still
runs unchanged and every v1 result field is still there. The bench harness and the backend call
our CLI with a JSON spot and read a JSON result. Field names follow b-inary's
`TreeConfig`/`CardConfig` where they overlap, so a spot maps 1:1 onto a b-inary run.

## Call

```
engine/target/release/solve --spot spot.json [--out result.json] [--threads N] [--dump root|all] [--quiet]
engine/target/release/solve --spot spot.json --estimate      # prints {"memory_bytes": N}, allocates nothing
```

Build: `cd engine && cargo build --release` (x86 builds target AVX2, see `engine/.cargo/config.toml`).
Without `--out` the result goes to stdout. Progress lines go to stderr (`--quiet` keeps only the
summary). Exit code 0 on success, 2 on a bad spot (message on stderr). Unknown spot fields (`name`,
`notes`, `chips_per_bb`, ...) are ignored. `time_s` includes the exploitability checks, as b-inary's
timing does.

## Spot (input)

```json
{
  "board": "Ks7d2c",
  "starting_pot": 550,
  "effective_stack": 9750,
  "oop_range": "AA,KK:0.5,AKs,A5s-A2s,QQ-99,KQo:0.25,AhKh:0.3",
  "ip_range": "22+,A2s+,K9s+,ATo+",
  "flop_bet_sizes":  { "oop": { "bet": "33%, 75%, a", "raise": "60%, a" }, "ip": { "bet": "33%, 75%, a", "raise": "60%, a" } },
  "turn_bet_sizes":  { "oop": { "bet": "50%, 100%, a", "raise": "60%, a" }, "ip": { "bet": "50%, 100%, a", "raise": "60%, a" } },
  "river_bet_sizes": { "oop": { "bet": "33%, 75%, 150%, a", "raise": "60%, a" }, "ip": { "bet": "33%, 75%, 150%, a", "raise": "60%, a" } },
  "turn_donk_sizes": null,
  "river_donk_sizes": null,
  "add_allin_threshold": 0.0,
  "force_allin_threshold": 0.0,
  "merging_threshold": 0.0,
  "max_raises": 1,
  "rake_rate": 0.0,
  "rake_cap": 0.0,
  "algorithm": "dcfr",
  "storage": "f32",
  "target_exploitability_pct": 0.3,
  "max_iterations": 2000,
  "check_every": 10,
  "max_memory_gb": 16
}
```

- `board`: 3 cards = flop spot, 4 = turn spot, 5 = river spot. Ranks `23456789TJQKA`, suits `cdhs`.
- `starting_pot`, `effective_stack`: integer chips at the start of the spot's first street (e.g.
  1 bb = 100 chips). Bet amounts are rounded to whole chips, like b-inary.
- Ranges: PioSOLVER/b-inary syntax. Tokens comma-separated: `AA`, `TT+`, `TT-77`, `AKs`, `AKo`,
  `AK` (both), `A2s+`, `A5s-A2s`, `KTo+`, specific combos `AhKh`; optional `:weight` (0..1).
  Combos that touch the board are dropped. A later token overrides an earlier one for the same combo.
- `<street>_bet_sizes`: required for the spot's first street and every later one (a river spot needs
  only `river_bet_sizes`). Tokens per player, comma-separated:
  - `N%`: bet = round(N% of the pot). For raises: raise-to = opponent bet + round(N% of the pot after
    calling).
  - `Nx` (raises only): raise-to = round(N x the opponent's bet on this street).
  - `Nc`: fixed chips (bet size, or raise-to for raises).
  - `a`: all-in.
  Sizes are clamped to [min-raise, all-in]: a raise is never smaller than the opponent's bet plus the
  last raise increment, and anything at or above the stack becomes all-in. Duplicates are merged.
- `turn_donk_sizes`, `river_donk_sizes` (optional strings, e.g. `"33%"`): OOP's lead sizes on that
  street when IP was the last aggressor on the street before. Null = OOP's normal bet sizes.
- `add_allin_threshold` (b-inary's rule, confirmed by the bench chat): for a bet, add all-in when
  stack <= round(t x pot); for a raise, when stack <= opponent bet + round(t x pot after calling).
  0 disables. Default 1.5.
- `force_allin_threshold`: a bet/raise to A becomes all-in when stack <= A + round(f x (pot + 2A)).
  0 disables. Default 0.15.
- `merging_threshold`: accepted for compatibility; only identical amounts are merged (use 0 in b-inary
  for matched trees).
- `max_raises`: raises allowed after the first bet on a street. `null` = until all-in (b-inary), a
  number = every street, or `{"flop": 1, "turn": 1, "river": null}`.
- `rake_rate`, `rake_cap`: rake taken from the pot when a hand ends, at showdowns and folds alike
  (postflop, so no-flop-no-drop never applies): min(rate x matched pot, cap), in chips. Uncalled chips go
  back first. Default 0; a cap of 0 means no rake (there is no uncapped mode: give a large cap).
  Example, 5% capped at 3bb with `chips_per_bb` 100: `"rake_rate": 0.05, "rake_cap": 300`. Matches
  b-inary with rake (engine/spots/*_rake.json, LOG.md).
- Solver options (all optional; defaults are the measured winners, see docs/m2-notes.md):
  - `algorithm`: `dcfr` (default; alpha 1.5, beta 0, gamma 3), `dcfr-paper` (gamma 2),
    `dcfr-binary` (gamma 3, average restarted at iterations 4, 16, 64, ...), `cfr+`, `cfr`. `"dcfr": {"alpha": .., "beta": ..,
    "gamma": .., "reset_pow4": false}` overrides the DCFR parameters.
  - `storage`: `f32` (default) or `i16` (16-bit rows with a per-row scale: half the memory, same speed).
  - `rounding` (i16 only): `auto` (default: nearest for regrets, stochastic for strategy sums),
    `nearest` (stalls: do not use), `stochastic`, `stochastic-regret`, `stochastic-strategy`.
  - `average`: `reach` (default: average strategy weighted by how often each hand reaches the node,
    as in CFR theory) or `unweighted` (b-inary: plain sum of the current strategies).
  - `isomorphism` (default true): solve one of each set of suit-symmetric turn/river cards.
  - `skip_zero_reach` (default true): skip subtrees the opponent never reaches.
  - `max_memory_gb`: refuse to start when the solver storage would exceed this.
  - `scratch` (default true): reuse per-thread scratch buffers in the showdown kernel.
- Strategy files and warm starts (M2b):
  - `save_strategy`: `{"path": "x.bin", "levels": 2}` writes the average strategy after the solve,
    for street levels 0..`levels` (0 = the spot's first street, 1 = + next card, 2 = everything).
    The output reports `saved_strategy_bytes`. Flop sizes: everything = 2 bytes per stored value
    (about a quarter of the f32 solver memory); levels 1 is about 1/45 of that.
  - `warm_start`: `{"path": "x.bin", "trust": 5, "t0": 5, "avg_weight": 0, "levels": null}` (defaults shown) seeds
    the solve from a saved strategy of another board **with the same betting tree** (same pot,
    stack, sizes and caps; checked by a tree fingerprint, error otherwise). Hands and runouts are
    mapped by the suit permutation that best lines up the boards plus swapping the differing board
    cards. `trust`: seed strength in iterations of evidence; `t0`: DCFR clock start; `avg_weight`:
    seeded average weight; `levels`: seed only up to this street level. The output's `warm`
    reports the source board, card map and rows seeded; `iterations` excludes `t0`.
    A warm start also turns `skip_zero_reach` off for that solve (stale seeded subtrees otherwise).
    Measured (small flops, source T♦9♦6♥): about 30% fewer iterations to 0.3% of pot on similar and
    even dissimilar flops (cold 190-230 -> 130-160), the gain shrinks toward 0.1%; final strategies match
    a cold solve within convergence noise. Save all levels for the full gain (levels 1: about half of it).
- Stops at `target_exploitability_pct` (percent of starting pot) or `max_iterations`, checking every
  `check_every` iterations.

## Exploitability convention (same as b-inary)

Payoffs are zero-sum with the starting pot counted as half each player's money. Exploitability =
(best-response value of OOP + best-response value of IP) / 2, in chips, against the average
strategy. `exploitability_pct` = that / starting_pot x 100. With rake it is the mean gain of the two
best responses over the current strategy profile's EVs.

## Result (output)

```json
{
  "format_version": 2,
  "street": "flop",
  "iterations": 250,
  "time_s": 41.2,
  "build_s": 0.4,
  "exploitability": 1.6,
  "exploitability_pct": 0.29,
  "ev": { "oop": 231.0, "ip": 319.0 },
  "num_hands": { "oop": 412, "ip": 530 },
  "num_nodes": 3120,
  "memory_bytes": 686372400,
  "options": "Options { algorithm: Dcfr(..), precision: F32, isomorphism: true, skip_zero_reach: true }",
  "trace": [ { "iter": 10, "time_s": 1.9, "exploitability_pct": 12.4 } ],
  "root": {
    "path": "",
    "player": "oop",
    "actions": ["Check", "Bet 182", "Bet 413", "AllIn 9750"],
    "hands": [
      { "hand": "AhKh", "weight": 0.3, "strategy": [0.62, 0.10, 0.20, 0.08], "ev": 140.2 }
    ]
  },
  "nodes": []
}
```

- `street`: the spot's first street. `num_nodes` counts betting-tree nodes (chance nodes included,
  before expanding the cards). `memory_bytes`: solver storage (regrets + strategy sums).
- `trace`: exploitability at every check, with seconds since the solve started.
- `ev.*`: each player's expected share of the pot at the end of the hand under the average
  strategy, minus what that player puts in from the spot's start (pot-share convention: `ev.oop +
  ev.ip = starting_pot` without rake). Per-hand `ev` uses the same convention, conditioned on holding
  that hand (opponent combos weighted by range weight, card removal applied).
- `hand`: higher rank first; same rank: suit order `c < d < h < s`, higher suit first (`AsAh`,
  `KhQd`). Canonicalise both sides before matching.
- `actions`: `Fold`, `Check`, `Call`, `Bet X`, `Raise X`, `AllIn X`, where X is the player's total
  chips in front of them on this street after the action (bet-to / raise-to).
- `path`: actions from the root joined by `/` (e.g. `Check/Bet 150/Raise 450`), empty for the root.
- `--dump all` fills `nodes` with every decision node **on the spot's first street** (before any card
  is dealt) in the same shape as `root`; default `root`. Per-hand `ev` is only filled at the root
  (`null` elsewhere).
- Results vary slightly between runs with more than one thread (float sums in a different order).

## Per-action EVs and reach (library dumps, v2.2)

- CLI `--dump evs [--turn-cards K]`: like `--dump all` (every first-street node in `nodes`), and each
  node also has `street`, `reach` (`[oop[], ip[]]`, each player's range weight x own action
  probabilities to reach the node, over that player's full `hands` list of the root order) and each hand
  row has `action_ev` (`[action]`, chips, pot-share convention as the root `ev`; `null` where the
  opponent has no compatible combo, or (v3.2) less than 1e-4 of its reach at the node is compatible);
  `ev` at every node = strategy-weighted EV (null if none).
  `--turn-cards K` (flop spots) adds every turn decision node below each flop-ending line for K turn
  cards spread over the canonical deals; their paths read `Bet 50/Call/Qc/Check`. EVs are rounded to
  0.001 chips, strategies to 1e-5. Size: flop_small_wet, 42 nodes (2 turn cards) = 2.5 MB.
  `--dump all` and `--dump root` output is unchanged.
- Spot field `ev_checkpoints`: `{"dir": "d", "at": [1, 0.5, 0.3], "turn_cards": 0}` writes, each time
  the exploitability check first falls to an `at` value (% pot), `d/ck_<at>.json` (index: meta, hands,
  weights, turn_cards, nodes with street/path/player/actions/offset) + `d/ck_<at>.f32` (little-endian
  f32 per node: reach oop, reach ip, strategy [action][hand], action EV [action][hand], NaN = no
  compatible combo). Byte-identical to the library probe (library/probe) on flop_small_wet.

## Node locking (v2.3)

- Spot field `locks`: a list, applied in order (a later lock overrides an earlier one for the same hand):
  ```json
  "locks": [
    {"path": "Bet 1361", "strategy": {"Fold": 0.7, "Call": 0.3}},
    {"path": "Check/Bet 1361", "hands": "QQ-22,A9s-A2s", "strategy": {"Fold": 1}},
    {"path": "Check/Check/Qs", "hands": "AK", "strategy": [0, 1, 0]},
    {"path": "Bet 50/Call/*/Check", "strategy": {"Check": 1}}
  ]
  ```
  - `path`: actions from the root separated by `/`, exactly as in the result's node paths and action
    names (case-insensitive). At a card deal, a card (`Qs`: that runout only) or `*` (every runout).
    The path must end at a decision node; the lock applies to whoever acts there.
  - `hands`: a hand class in range syntax (weights ignored); default every hand of the acting player.
    Hands not covered play freely, so locking part of a range is fine.
  - `strategy`: `{"Action": freq}` (unlisted actions 0) or an array, one value per action; normalised.
  - The rest of the tree is solved against the locked play. Exploitability is reported for the locked
    game: the locked hands cannot deviate in the best response either, so it still goes to 0.
  - A lock naming a specific card turns suit isomorphism off for that solve (memory and time grow
    up to 3.5x on monotone boards); `hands` classes that are not suit-symmetric (e.g. `AhKh`) restrict it.
  - The result reports `locked_rows` (decision rows, node x runout, that have locked hands).
  - Errors name the path and list the actions available where the path went wrong.
  - v2.4 (2026-12-05, G5) selection locks: `{"path": "Check/Bet 75", "frequency": {"Fold": 0.6}}` holds the node's
    range-weighted share of each listed action (shares 0-1, sum <= 1) and lets the solver pick which hands take it: at
    every exploitability check the listed actions go to the hands with the largest EV advantage over their best free
    action (the marginal hand splits), the other hands play their best free action, blended with the previous pick so
    the locked play settles. An overfolder then folds its weakest hands, not a slice of every hand. First-street nodes
    and the whole range only (no `hands`, no card in `path`); heads-up spots, CPU solver (engine feature
    `selection_locks`). `strategy` is then omitted.

## 3-way spots (v3, turn and river)

A spot with `"players": 3` is a 3-way spot (docs/3way-design.md, v1). Same call, same `--out`,
`--threads`, `--estimate`, `--dump root|all|evs`, `--quiet`; `--dump evs` adds `values` (below). Spots
without `players` (or with 2) are the heads-up format above, unchanged.

```json
{"players": 3, "board": "Ks 9d 5c 2h", "starting_pot": 1000, "effective_stack": 4000,
 "ranges": {"sb": "22-99,AJs+,KTs+,...", "bb": "22+,A2s+,...", "btn": "22+,A2s+,..."},
 "turn_bet_sizes": {"bet": "66%", "raise": "100%"},
 "river_bet_sizes": {"sb": {"bet": "50%"}, "bb": {"bet": "66%", "raise": "100%"}, "btn": {"bet": "66%"}},
 "max_raises": 1, "rake_rate": 0.05, "rake_cap": 300,
 "target_exploitability_pct": 0.3, "max_iterations": 2000, "check_every": 10}
```

- Board: 4 cards (turn) or 5 (river). Flop 3-way spots are not exact-solvable (design doc section 5).
- Seats act `sb`, `bb`, `btn` in that order on every street. Equal effective stacks (no side pots).
  `starting_pot` includes any dead money; each seat's contributions count a third of it.
- Sizes per street: one `{"bet", "raise"}` for every seat, or per seat (`sb`/`bb`/`btn`); same size
  syntax as heads-up. Missing street: the lean tree, bet 66% and raise 100%. `max_raises` (raises after
  the first bet, per street; null = until all-in) defaults to 1 here. `add_allin_threshold` and
  `force_allin_threshold` as heads-up (force: pot if every active seat matched). Min raise = current
  bet + the last increment. A fold leaving two players continues heads-up with the folder's chips dead
  (its cards still block).
- Options: `algorithm`, `dcfr`, `storage` (`f32`/`i16`), `skip_zero_reach`, `max_memory_gb`, `rake_rate`,
  `rake_cap` (same rule: min(rate x pot, cap) at every terminal, uncalled chips returned first).
- `locks`: as heads-up; paths may prefix each action with its seat (`SB:Check/BB:Bet 660`, checked) or
  not (`Check/Bet 660`); `""` is the root; a river deal in a turn spot takes a card or `*`.
- Stop rule: `target_exploitability_pct` applies to the **largest per-seat best-response gain** (% of
  the starting pot), the 3-way stand-in for exploitability (no Nash guarantee with 3 players; gains are
  unilateral, collusion is not measured).

Result (`format_version` 1, `players` 3):

```json
{"format_version": 1, "players": 3, "street": "turn", "iterations": 300, "time_s": 95.2, "build_s": 0.01,
 "exploitability": 1.2, "exploitability_pct": 0.12,
 "gain": {"sb": 0.9, "bb": 1.2, "btn": 0.4},
 "ev": {"sb": 352.1, "bb": 279.4, "btn": 300.6},
 "num_hands": {"sb": 103, "bb": 511, "btn": 388}, "num_nodes": 240, "memory_bytes": 62148048,
 "options": "...", "trace": [{"iter": 10, "time_s": 3.1, "exploitability_pct": 5.2}],
 "locked_rows": 2,
 "root": {"path": "", "player": "sb", "actions": ["Check", "Bet 660"], "hands": [{"hand": "AsKs", "weight": 1.0, "strategy": [0.4, 0.6], "ev": 512.3}]},
 "nodes": [{"path": "SB:Check", "player": "bb", "actions": ["Check", "Bet 660"], "hands": [...]}]}
```

- `exploitability` / `_pct`: the max per-seat gain; `gain`: each seat's best-response gain, chips per hand.
- `ev`: per seat, pot-share convention (a third of the starting pot each), so the three sum to the
  starting pot minus the expected rake. Root hand `ev` likewise; `null` for hands with no compatible
  opponent pair.
- `nodes` (`--dump all`): every decision node of the starting street with seat-prefixed paths.
- `values` (`--dump evs`, value-net training data): `{"format": "metis-3way-values-1", "sb": {"hands":
  [...], "weight": [...], "ev": [...]}, "bb": {...}, "btn": {...}}`: every seat's hand list, range
  weights and root EV per hand (pot-share chips, rounded to 0.001; null without a compatible pair).

## Changelog

- v2 (2026-12-01, M2): flop/turn spots, solver options, `--estimate`, `trace`, `memory_bytes`. v1 river
  spots and result fields unchanged.
- v2.1 (2026-12-02, M2b): `save_strategy` and `warm_start` inputs, `warm` and `saved_strategy_bytes`
  outputs, `scratch` option. All optional; old spots run unchanged.
- v2.1.1 (2026-12-02): warm-start defaults now trust 5, t0 5, avg_weight 0; warm starts disable the
  zero-reach skip (fixes a late exploitability jump).
- v2.2 (2026-12-02, M3 library): `--dump evs`, `--turn-cards K`, `ev_checkpoints` spot field
  (per-action EVs + both reaches per node). Additive; existing dumps unchanged.
- v2.3 (2026-12-02): `locks` (node locking) and `locked_rows`. Additive; spots without locks unchanged.
- v3 (2026-12-02): 3-way turn/river spots (`"players": 3`), their result format. Additive; heads-up
  spots and results unchanged.
- v3.1 (2026-12-02): 3-way `--dump evs` adds `values` (per-seat root EVs). Additive.
- v3.2 (2026-12-02): per-hand EVs are `null` (not a huge number) where the opponent has no or almost no
  compatible reach; average strategies in dumps and evaluations are averaged over suit-equivalent hands
  (exploitability unchanged; EVs at rarely reached nodes are now exact). No format change.
- v3.3 (2026-12-03): 3-way spots take `folded` ("sb" | "bb" | "btn"): that seat folded on an earlier street,
  the other two play on; its third of the pot is dead money and its range still blocks. Additive.
- v3.4 (2026-12-03): 3-way **flop** spots (3 board cards), depth-limited with a value net at the turn. Needs
  `leaf_net` ("NAME" = `$METIS_NETS/NAME.bin`, or "equity", a test baseline); optional `flop_bet_sizes` (like
  `turn_bet_sizes`) and `max_raises.flop`. Turn and river sizes are not used (the net was trained on bet 66%, raise 100%, 1 raise);
  no `folded`, storage f32. Result: `street` "flop", `leaf_net`, flop nodes only; `exploitability*`, `gain` and `ev` are in the
  net's game (leaf values at the average strategies' ranges), not the full game; rake applies only to pots that end on the flop
  or run out all-in. Additive: spots without 3 board cards are unchanged.
- v3.5 (2026-12-03): 3-way flop spots take `leaf_samples` `{"snapshots": [its], "per": n, "seed": s, "floor": w, "average": share}`;
  the result then has `leaf_spots`: complete 3-way turn spots at visited leaves (training data). Additive.
- v3.6 (2026-12-04, 3-way library): 3-way `--dump evs` fills `nodes` with every starting-street decision node (as `--dump all`;
  flop spots: every flop node) and adds, at the root and every node: per hand `action_ev` (`[action]`, pot-share convention as the
  root `ev`, average strategies, flop spots in the net's game; `null` where the other two seats' compatible joint reach is under
  1e-4 of their joint reach at the node), `ev` = strategy-weighted EV (the root keeps `root ev`), `reach` (the acting seat's
  reach: range weight x own action probabilities); per node `reach` `{"sb": [], "bb": [], "btn": []}` (each seat's reach over
  its own hand list, the `values.<seat>.hands` order). `values` is unchanged. Spot field `values_only: true` keeps the old
  `--dump evs` output (root + `values`; training data); leaf spots from `leaf_samples` carry it. Additive.
- v3.7 (2026-12-04, G4 bots): heads-up and 3-way spots take `max_seconds` (wall-clock cap): the solve stops at the first
  iteration past it, runs an exploitability check there and reports the average strategy so far with the exploitability it
  reached. Additive.
