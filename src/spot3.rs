//! 3-way spot JSON (`"players": 3`, SPOT_FORMAT.md "3-way spots"): parse, solve, report.
//! Turn or river starts (exact), flop starts depth-limited with a value net at the turn (v3.4); equal stacks. Seats sb, bb, btn act in that order.

use crate::cards::{parse_card, parse_cards};
use crate::postflop::{Algorithm, Dcfr};
use crate::range::Range;
use crate::river::parse_sizes;
use crate::spot::DcfrText;
use crate::store::Precision;
use crate::three::{Game3, Lock3, Options3, Spec3};
use crate::tree3::{Kind3, Sizes3, Tree3Config, SEATS};
use serde::{Deserialize, Serialize};
use std::time::Instant;

pub const SEAT_KEYS: [&str; 3] = ["sb", "bb", "btn"];

#[derive(Deserialize, Clone, Debug)]
pub struct Ranges3 {
    pub sb: String,
    pub bb: String,
    pub btn: String,
}

fn d_add_allin() -> f64 {
    1.5
}
fn d_force_allin() -> f64 {
    0.15
}
fn d_alg() -> String {
    "dcfr".into()
}
fn d_target() -> f64 {
    0.3
}
fn d_max_iter() -> u32 {
    2000
}
fn d_check() -> u32 {
    10
}
fn d_true() -> bool {
    true
}
fn d_storage() -> String {
    "f32".into()
}
fn d_raises() -> serde_json::Value {
    serde_json::json!(1)
}

/// Flop spots: collect turn spots (exact 3-way training data) from the leaves the solve visits. Per iteration in
/// `snapshots`, `per` spots: a leaf (half uniform, half by how often it is reached), a turn card and the seats' ranges there
/// under the current strategies (`average`: share that uses the average ones), each scaled to a largest weight of 1 and
/// kept at least at `floor` for every unblocked hand.
#[derive(Deserialize, Clone, Debug)]
pub struct LeafSamples {
    pub snapshots: Vec<u32>,
    pub per: usize,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub floor: f32,
    #[serde(default)]
    pub average: f64,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Spot3 {
    pub players: u32,
    pub board: String,
    pub starting_pot: i64,
    pub effective_stack: i64,
    pub ranges: Ranges3,
    /// "sb", "bb" or "btn": this seat folded on an earlier street (its third of the pot is dead money,
    /// its range still blocks; it has no nodes and EV 0 in `values`)
    #[serde(default)]
    pub folded: Option<String>,
    /// {"bet": "66%", "raise": "100%"} for every seat, or {"sb": {..}, "bb": {..}, "btn": {..}};
    /// default: the lean tree, bet 66% and raise 100%
    /// flop spots only, like `turn_bet_sizes`
    #[serde(default)]
    pub flop_bet_sizes: Option<serde_json::Value>,
    /// flop spots: value net at the turn, `NAME` for $METIS_NETS/NAME.bin, or "equity" (test baseline)
    #[serde(default)]
    pub leaf_net: Option<String>,
    /// flop spots only: turn training spots from the visited leaves (`leaf_spots` in the result)
    #[serde(default)]
    pub leaf_samples: Option<LeafSamples>,
    /// `--dump evs` writes only the root and `values` (training data; no per-node EVs)
    #[serde(default)]
    pub values_only: bool,
    #[serde(default)]
    pub turn_bet_sizes: Option<serde_json::Value>,
    #[serde(default)]
    pub river_bet_sizes: Option<serde_json::Value>,
    #[serde(default = "d_add_allin")]
    pub add_allin_threshold: f64,
    #[serde(default = "d_force_allin")]
    pub force_allin_threshold: f64,
    /// null, a number (every street) or {"flop": n, "turn": n, "river": n}; default 1
    #[serde(default = "d_raises")]
    pub max_raises: serde_json::Value,
    #[serde(default)]
    pub rake_rate: f64,
    #[serde(default)]
    pub rake_cap: f64,
    #[serde(default = "d_alg")]
    pub algorithm: String,
    #[serde(default)]
    pub dcfr: Option<DcfrText>,
    #[serde(default = "d_storage")]
    pub storage: String,
    #[serde(default = "d_true")]
    pub skip_zero_reach: bool,
    #[serde(default)]
    pub max_memory_gb: Option<f64>,
    /// [{"path": "SB:Check/BB:Bet 660", "hands": "AA,KK" (default all), "strategy": {"Fold": 1}}]
    #[serde(default)]
    pub locks: Vec<crate::spot::LockSpec>,
    /// stop when every seat's best-response gain is at most this (% of the starting pot)
    #[serde(default = "d_target")]
    pub target_exploitability_pct: f64,
    #[serde(default = "d_max_iter")]
    pub max_iterations: u32,
    #[serde(default = "d_check")]
    pub check_every: u32,
    /// wall-clock cap (bots): stop at the first iteration past it, with an exploitability check there;
    /// the result is the average strategy so far and reports the exploitability it reached
    #[serde(default)]
    pub max_seconds: Option<f64>,
}

#[derive(Serialize, Debug)]
pub struct Seats {
    pub sb: f64,
    pub bb: f64,
    pub btn: f64,
}

impl Seats {
    fn of(v: [f64; 3]) -> Seats {
        Seats { sb: v[0], bb: v[1], btn: v[2] }
    }
}

#[derive(Serialize, Debug)]
pub struct SeatCounts {
    pub sb: usize,
    pub bb: usize,
    pub btn: usize,
}

#[derive(Serialize, Debug)]
pub struct HandRow3 {
    pub hand: String,
    pub weight: f32,
    pub strategy: Vec<f32>,
    /// pot-share EV at the root (null elsewhere); `--dump evs`: at every node, strategy-weighted
    pub ev: f64,
    /// `--dump evs`: EV of each action, pot-share convention (null: no compatible reach of the others)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub action_ev: Option<Vec<Option<f64>>>,
    /// `--dump evs`: the acting seat's reach for this hand (range weight x own action probabilities)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reach: Option<f32>,
}

/// Each seat's reach per hand of its own hand list (`values.<seat>.hands` order).
#[derive(Serialize, Debug)]
pub struct SeatReach {
    pub sb: Vec<f32>,
    pub bb: Vec<f32>,
    pub btn: Vec<f32>,
}

#[derive(Serialize, Debug)]
pub struct NodeReport3 {
    pub path: String,
    pub player: &'static str,
    pub actions: Vec<String>,
    pub hands: Vec<HandRow3>,
    /// `--dump evs`: every seat's reach at this node
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reach: Option<SeatReach>,
}

#[derive(Serialize, Debug, Clone)]
pub struct TracePoint3 {
    pub iter: u32,
    pub time_s: f64,
    /// max over seats of best-response gain, % of the starting pot
    pub exploitability_pct: f64,
}

#[derive(Serialize, Debug)]
pub struct SolveResult3 {
    pub format_version: u32,
    pub players: u32,
    pub street: &'static str,
    pub iterations: u32,
    pub time_s: f64,
    pub build_s: f64,
    /// max over seats of the best-response gain (chips, % of pot)
    pub exploitability: f64,
    pub exploitability_pct: f64,
    /// per seat: best-response gain (chips per hand)
    pub gain: Seats,
    /// per seat EV, pot-share convention (a third of the starting pot each; the three sum to
    /// starting pot minus expected rake)
    pub ev: Seats,
    pub num_hands: SeatCounts,
    pub num_nodes: usize,
    pub memory_bytes: usize,
    pub options: String,
    pub trace: Vec<TracePoint3>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub locked_rows: Option<usize>,
    /// flop spots: the leaf net; `exploitability` and `gain` are then in the net's game, not the full one
    #[serde(skip_serializing_if = "Option::is_none")]
    pub leaf_net: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub leaf_spots: Vec<serde_json::Value>,
    pub root: NodeReport3,
    pub nodes: Vec<NodeReport3>,
    /// `--dump evs`: every seat's hands, range weights and root EVs (value-net training data)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub values: Option<Values3>,
}

#[derive(Serialize, Debug)]
pub struct SeatValues {
    pub hands: Vec<String>,
    pub weight: Vec<f32>,
    /// pot-share EV per hand at the root (null: no compatible opponent pair)
    pub ev: Vec<Option<f64>>,
}

#[derive(Serialize, Debug)]
pub struct Values3 {
    pub format: &'static str,
    pub sb: SeatValues,
    pub bb: SeatValues,
    pub btn: SeatValues,
}

fn seat_values(g: &Game3, p: usize) -> SeatValues {
    SeatValues {
        hands: g.hands[p].iter().map(|h| h.to_string()).collect(),
        weight: g.weights[p].clone(),
        ev: g.root_hand_evs(p).iter().map(|&e| e.is_finite().then(|| (e * 1e3).round() / 1e3)).collect(),
    }
}

fn sizes_of(v: &serde_json::Value) -> Result<(String, String), String> {
    let get = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
    Ok((get("bet"), get("raise")))
}

fn street_sizes(v: &Option<serde_json::Value>) -> Result<Sizes3, String> {
    let Some(v) = v else { return Ok(Sizes3::same(parse_sizes("66%", false)?, parse_sizes("100%", true)?)) };
    let mut s = Sizes3::default();
    let per_seat = SEAT_KEYS.iter().any(|k| v.get(k).is_some());
    for (i, k) in SEAT_KEYS.iter().enumerate() {
        let (b, r) = if per_seat { sizes_of(v.get(k).unwrap_or(&serde_json::Value::Null))? } else { sizes_of(v)? };
        s.bet[i] = parse_sizes(&b, false)?;
        s.raise[i] = parse_sizes(&r, true)?;
    }
    Ok(s)
}

fn raises(v: &serde_json::Value) -> Result<[Option<u32>; 3], String> {
    Ok(match v {
        serde_json::Value::Null => [None; 3],
        serde_json::Value::Number(n) => [n.as_u64().map(|x| x as u32); 3],
        serde_json::Value::Object(m) => {
            let g = |k: &str| m.get(k).and_then(|x| x.as_u64()).map(|x| x as u32);
            [g("flop"), g("turn"), g("river")]
        }
        _ => return Err("max_raises: null, a number or {\"flop\": n, \"turn\": n, \"river\": n}".into()),
    })
}

fn algorithm(spot: &Spot3) -> Result<Algorithm, String> {
    let mut alg = Algorithm::parse(&spot.algorithm).ok_or_else(|| format!("unknown algorithm {}", spot.algorithm))?;
    if let (Some(d), Algorithm::Dcfr(_)) = (spot.dcfr, alg) {
        alg = Algorithm::Dcfr(Dcfr { alpha: d.alpha, beta: d.beta, gamma: d.gamma, reset_pow4: d.reset_pow4 });
    }
    Ok(alg)
}

pub fn tree_config(spot: &Spot3, start: usize) -> Result<Tree3Config, String> {
    let ts = street_sizes(&spot.turn_bet_sizes)?;
    let rs = street_sizes(&spot.river_bet_sizes)?;
    Ok(Tree3Config {
        start_street: start,
        starting_pot: spot.starting_pot,
        effective_stack: spot.effective_stack,
        streets: [if start == 0 { street_sizes(&spot.flop_bet_sizes)? } else { Sizes3::default() }, ts, rs],
        add_allin_threshold: spot.add_allin_threshold,
        force_allin_threshold: spot.force_allin_threshold,
        max_raises: raises(&spot.max_raises)?,
        folded: match &spot.folded {
            None => 0,
            Some(f) => match SEATS.iter().position(|s| s.eq_ignore_ascii_case(f)) {
                Some(i) => 1 << i,
                None => return Err(format!("folded: unknown seat {f}")),
            },
        },
    })
}

pub struct Prepared3 {
    pub spot: Spot3,
    pub game: Game3,
    pub build_s: f64,
    pub locked_rows: usize,
    pub leaf_spots: Vec<serde_json::Value>,
}

/// $METIS_NETS/NAME.bin (default directory: nets). Names only, no paths.
fn load_net(name: &str) -> Result<Option<crate::three_net::Net>, String> {
    if name == "equity" {
        return Ok(None);
    }
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
        return Err(format!("leaf_net: bad name {name}"));
    }
    let dir = std::env::var("METIS_NETS").unwrap_or_else(|_| "nets".into());
    crate::three_net::Net::load(&format!("{dir}/{name}.bin")).map(Some)
}

pub fn prepare3(spot: &Spot3) -> Result<Prepared3, String> {
    if spot.players != 3 {
        return Err("3-way spots need \"players\": 3".into());
    }
    let t0 = Instant::now();
    let board = parse_cards(&spot.board)?;
    let start = match board.len() {
        3 if spot.leaf_net.is_some() => 0,
        3 => return Err("3-way flop spots need \"leaf_net\"".into()),
        4 => 1,
        5 => 2,
        _ => return Err("3-way spots have 3 (with \"leaf_net\"), 4 or 5 board cards".into()),
    };
    if start == 0 && (spot.folded.is_some() || spot.storage != "f32") {
        return Err("3-way flop spots: no \"folded\", storage f32".into());
    }
    let ranges = [Range::parse(&spot.ranges.sb)?, Range::parse(&spot.ranges.bb)?, Range::parse(&spot.ranges.btn)?];
    let precision = match spot.storage.as_str() {
        "f32" => Precision::F32,
        "i16" => Precision::I16 { stochastic: false, stochastic_strategy: false },
        s => return Err(format!("unknown storage {s}")),
    };
    let tree = tree_config(spot, start)?;
    if let Some(gb) = spot.max_memory_gb {
        let est = estimate_bytes(spot)?;
        if est as f64 > gb * 1e9 {
            return Err(format!("needs {:.2} GB, over max_memory_gb {gb}", est as f64 / 1e9));
        }
    }
    let options = Options3 { algorithm: algorithm(spot)?, precision, skip_zero_reach: spot.skip_zero_reach };
    let spec = Spec3 { board: &board, ranges: [&ranges[0], &ranges[1], &ranges[2]], tree, rake_rate: spot.rake_rate, rake_cap: spot.rake_cap, options };
    let mut game = if start == 0 { Game3::new_depth_limited(spec)? } else { Game3::new(spec)? };
    if start == 0 {
        game.set_net(load_net(spot.leaf_net.as_deref().unwrap_or(""))?, spot.effective_stack as f64)?;
    }
    let locks = resolve_locks3(&game, &spot.locks)?;
    let locked_rows = if locks.is_empty() { 0 } else { game.set_locks(&locks)? };
    Ok(Prepared3 { spot: spot.clone(), game, build_s: t0.elapsed().as_secs_f64(), locked_rows, leaf_spots: vec![] })
}

/// Memory of the strategy store, without allocating it.
pub fn estimate_bytes(spot: &Spot3) -> Result<usize, String> {
    let board = parse_cards(&spot.board)?;
    let start = match board.len() {
        5 => 2,
        4 => 1,
        _ => 0,
    };
    let mask = board.iter().fold(0u64, |m, &c| m | (1u64 << c));
    let count = |s: &str| -> Result<usize, String> { Ok(Range::parse(s)?.combos().iter().filter(|(h, w)| h.mask() & mask == 0 && *w > 0.0).count()) };
    let hands = [count(&spot.ranges.sb)?, count(&spot.ranges.bb)?, count(&spot.ranges.btn)?];
    let mut tree = tree_config(spot, start)?.build();
    if start == 0 {
        tree = tree.without_turn_play();
    }
    let slots = [1usize, if start == 1 { 48 } else { 1 }, 1];
    let values: usize = tree
        .nodes
        .iter()
        .map(|n| match n.kind {
            Kind3::Decision(p) => slots[n.street as usize - start] * n.num_children as usize * hands[p as usize],
            _ => 0,
        })
        .sum();
    let per = if spot.storage == "i16" { 4 } else { 8 };
    Ok(values * per)
}

/// Locks: seat-prefixed or plain action paths; at a river deal (turn spots) a card or "*".
pub fn resolve_locks3(g: &Game3, specs: &[crate::spot::LockSpec]) -> Result<Vec<Lock3>, String> {
    let mut out = Vec::new();
    for spec in specs {
        let mut id = 0usize;
        let mut slots: Option<Vec<u32>> = Some(vec![0]);
        for tok in spec.path.split('/').map(str::trim).filter(|t| !t.is_empty()) {
            let n = &g.tree.nodes[id];
            match n.kind {
                Kind3::Chance if n.num_children == 0 => return Err(format!("lock path {}: the turn is a value-net leaf", spec.path)),
                Kind3::Chance => {
                    slots = if tok == "*" {
                        None
                    } else {
                        let c = parse_card(tok).ok_or_else(|| format!("lock path {}: {tok} is not a card", spec.path))?;
                        let s = g.river_cards.iter().position(|&x| x == c).ok_or_else(|| format!("lock path {}: {tok} is on the board", spec.path))?;
                        Some(vec![s as u32])
                    };
                    id = n.first_child as usize;
                }
                Kind3::Decision(p) => {
                    let (seat, act) = match tok.split_once(':') {
                        Some((s, a)) => (Some(s.trim()), a.trim()),
                        None => (None, tok),
                    };
                    if let Some(s) = seat {
                        if !s.eq_ignore_ascii_case(SEATS[p as usize]) {
                            return Err(format!("lock path {}: {} acts here, not {s}", spec.path, SEATS[p as usize]));
                        }
                    }
                    let k = n
                        .actions
                        .iter()
                        .position(|a| a.to_string().eq_ignore_ascii_case(act))
                        .ok_or_else(|| format!("lock path {}: no action {act} (have {})", spec.path, n.actions.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", ")))?;
                    id = n.first_child as usize + k;
                }
                _ => return Err(format!("lock path {}: passes a terminal", spec.path)),
            }
        }
        let n = &g.tree.nodes[id];
        let Kind3::Decision(p) = n.kind else { return Err(format!("lock path {}: does not end at a decision", spec.path)) };
        let p = p as usize;
        let hands: Vec<u32> = match &spec.hands {
            None => (0..g.num_hands(p) as u32).collect(),
            Some(s) => {
                let r = Range::parse(s)?;
                let set: std::collections::HashSet<_> = r.combos().into_iter().filter(|x| x.1 > 0.0).map(|x| x.0).collect();
                (0..g.num_hands(p) as u32).filter(|&h| set.contains(&g.hands[p][h as usize])).collect()
            }
        };
        if hands.is_empty() {
            return Err(format!("lock path {}: no hands of {} match", spec.path, SEATS[p]));
        }
        let acts: Vec<String> = n.actions.iter().map(|a| a.to_string()).collect();
        let strategy: Vec<f32> = match &spec.strategy {
            serde_json::Value::Array(v) => v.iter().map(|x| x.as_f64().unwrap_or(f64::NAN) as f32).collect(),
            serde_json::Value::Object(m) => {
                for k in m.keys() {
                    if !acts.iter().any(|a| a.eq_ignore_ascii_case(k)) {
                        return Err(format!("lock path {}: no action {k} (have {})", spec.path, acts.join(", ")));
                    }
                }
                acts.iter().map(|a| m.iter().find(|(k, _)| k.eq_ignore_ascii_case(a)).and_then(|(_, v)| v.as_f64()).unwrap_or(0.0) as f32).collect()
            }
            _ => return Err("lock strategy: a list or an object".into()),
        };
        out.push(Lock3 { node: id, slots, hands, strategy });
    }
    Ok(out)
}

/// Seat-prefixed paths of the starting-street decision nodes, root first.
fn paths(g: &Game3) -> Vec<(usize, String)> {
    g.tree.first_street_paths()
}

type NodeEvs<'a> = Option<(&'a (Vec<Vec<f64>>, Vec<f64>), &'a [Vec<f32>; 3])>;

fn node_report(g: &Game3, node: usize, path: String, root_ev: Option<&[f64]>, evs: NodeEvs) -> NodeReport3 {
    let Kind3::Decision(p) = g.tree.nodes[node].kind else { unreachable!() };
    let p = p as usize;
    let nh = g.num_hands(p);
    let avg = g.average_strategy(node);
    let na = g.actions(node).len();
    NodeReport3 {
        path,
        player: SEAT_KEYS[p],
        actions: g.actions(node).iter().map(|a| a.to_string()).collect(),
        hands: (0..nh)
            .map(|h| HandRow3 {
                hand: g.hands[p][h].to_string(),
                weight: g.weights[p][h],
                strategy: (0..na).map(|a| (avg[a * nh + h] * 1e5).round() / 1e5).collect(),
                ev: root_ev.or(evs.map(|((_, e), _)| &e[..])).map_or(f64::NAN, |e| (e[h] * 1e3).round() / 1e3),
                action_ev: evs.map(|((a, _), _)| a.iter().map(|a| a[h].is_finite().then(|| (a[h] * 1e3).round() / 1e3)).collect()),
                reach: evs.map(|(_, r)| r[p][h]),
            })
            .collect(),
        reach: evs.map(|(_, r)| SeatReach { sb: r[0].clone(), bb: r[1].clone(), btn: r[2].clone() }),
    }
}

/// Turn spots at visited leaves (`LeafSamples`).
fn sample_leaves(g: &Game3, ls: &LeafSamples, it: u32) -> Vec<serde_json::Value> {
    let mut x = ls.seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (it as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9) | 1;
    let mut rnd = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..20 {
        rnd();
    }
    let nl = g.net.as_ref().unwrap();
    let sides = [g.leaf_reaches(g, false), g.leaf_reaches(g, true)];
    let mut leaves: Vec<usize> = sides[0].keys().copied().collect();
    leaves.sort_unstable();
    let mass: Vec<f64> = leaves.iter().map(|l| (0..3).filter(|&s| g.tree.nodes[*l].is_active(s)).map(|s| sides[0][l][s].iter().map(|&v| v as f64).sum::<f64>() / g.weights[s].iter().map(|&v| v as f64).sum::<f64>()).product()).collect();
    let total: f64 = mass.iter().sum();
    let mut out = Vec::new();
    for k in 0..ls.per {
        let i = if rnd() < 0.5 || total <= 0.0 {
            (rnd() * leaves.len() as f64) as usize
        } else {
            let mut u = rnd() * total;
            mass.iter().position(|m| {
                u -= m;
                u < 0.0
            })
            .unwrap_or(0)
        };
        let leaf = leaves[i.min(leaves.len() - 1)];
        let reach = &sides[(rnd() < ls.average) as usize][&leaf];
        let tc = &nl.turns[(rnd() * nl.turns.len() as f64) as usize];
        let node = &g.tree.nodes[leaf];
        let pot: f64 = node.contrib.iter().sum();
        let act = (0..3).find(|&s| node.is_active(s)).unwrap();
        let mut ranges = serde_json::Map::new();
        for s in 0..3 {
            let live = |h: &crate::cards::Hole| h.mask() & tc.board == 0;
            let w: Vec<f32> = if g.hands[s].iter().zip(&reach[s]).any(|(h, &v)| live(h) && v > 0.0) { reach[s].clone() } else { g.weights[s].clone() };
            let top = g.hands[s].iter().zip(&w).filter(|(h, _)| live(h)).map(|(_, &v)| v).fold(0.0f32, f32::max).max(1e-30);
            let t: Vec<String> = g.hands[s].iter().zip(&w).filter(|(h, _)| live(h)).filter_map(|(h, &v)| {
                let v = (v / top).max(ls.floor);
                (v > 5e-5).then(|| format!("{h}:{v:.4}"))
            })
            .collect();
            ranges.insert(SEAT_KEYS[s].into(), t.join(",").into());
        }
        let board: Vec<String> = g.board.iter().chain([&tc.card]).map(|&c| crate::cards::card_to_string(c)).collect();
        let mut j = serde_json::json!({
            "players": 3, "name": format!("leaf-{}-{it}-{k}", ls.seed), "board": board.join(" "),
            "starting_pot": pot.round() as i64, "effective_stack": (nl.stack_total - node.contrib[act]).round() as i64,
            "ranges": ranges, "turn_bet_sizes": {"bet": "66%", "raise": "100%"}, "river_bet_sizes": {"bet": "66%", "raise": "100%"},
            "max_raises": 1, "target_exploitability_pct": 0.1, "max_iterations": 1500, "check_every": 25,
            "rake_rate": 0.0, "rake_cap": 0.0, "values_only": true,
        });
        if let Some(f) = (0..3).find(|&s| !node.is_active(s)) {
            j["folded"] = SEAT_KEYS[f].into();
        }
        out.push(j);
    }
    out
}

/// Solve to the target (max per-seat gain) or the iteration cap. Returns (iterations, trace).
/// Flop spots: one net refresh per iteration; the gain is the one against the net's leaf values at the average
/// strategies' ranges (`Prepared3::game` is left refreshed that way for the report).
pub fn run3(p: &mut Prepared3, progress: impl FnMut(&TracePoint3)) -> (u32, Vec<TracePoint3>) {
    run3_with(p, &mut |g| if g.net.is_some() { g.iterate_net_shared() } else { g.iterate() }, &mut |g| if g.net.is_some() { g.refresh_net_average() }, progress)
}

/// `run3` with the iteration and the refresh before a check supplied (batched net inference elsewhere).
pub fn run3_with(p: &mut Prepared3, step: &mut dyn FnMut(&mut Game3), refresh: &mut dyn FnMut(&mut Game3), mut progress: impl FnMut(&TracePoint3)) -> (u32, Vec<TracePoint3>) {
    let spot = &p.spot.clone();
    let pot = spot.starting_pot as f64;
    let t0 = Instant::now();
    let mut trace = Vec::new();
    let every = spot.check_every.max(1);
    let mut it = 0;
    while it < spot.max_iterations {
        step(&mut p.game);
        it += 1;
        if let Some(ls) = spot.leaf_samples.as_ref().filter(|l| p.game.net.is_some() && l.snapshots.contains(&it)) {
            p.leaf_spots.extend(sample_leaves(&p.game, ls, it));
        }
        let late = spot.max_seconds.is_some_and(|m| t0.elapsed().as_secs_f64() >= m);
        if it % every == 0 || it == spot.max_iterations || late {
            refresh(&mut p.game);
            let rep = p.game.report();
            let tp = TracePoint3 { iter: it, time_s: t0.elapsed().as_secs_f64(), exploitability_pct: rep.max_gain() / pot * 100.0 };
            progress(&tp);
            let done = tp.exploitability_pct <= spot.target_exploitability_pct || late;
            trace.push(tp);
            if done {
                break;
            }
        }
    }
    (it, trace)
}

pub fn report3(p: &Prepared3, iterations: u32, time_s: f64, trace: Vec<TracePoint3>, all_nodes: bool, values: bool) -> SolveResult3 {
    let g = &p.game;
    let pot = g.starting_pot;
    let rep = g.report();
    let third = pot / 3.0;
    // the root acts first among the seats still in (not always seat 0)
    let Kind3::Decision(first) = g.tree.nodes[0].kind else { unreachable!() };
    let root_ev = g.root_hand_evs(first as usize);
    // `--dump evs` (v3.6): every starting-street node with per-action EVs and all seats' reaches
    let evs = values && !p.spot.values_only;
    let fs = paths(g);
    let set: std::collections::HashSet<usize> = if evs { fs.iter().map(|x| x.0).collect() } else { Default::default() };
    let (aev, reach) = if evs { (g.node_action_evs(&set), g.node_reaches(&set)) } else { Default::default() };
    let ext = |id: usize| -> NodeEvs { evs.then(|| (&aev[&id], &reach[&id])) };
    let root = node_report(g, 0, String::new(), Some(&root_ev), ext(0));
    let nodes = if all_nodes || evs { fs.into_iter().skip(1).map(|(id, path)| node_report(g, id, path, None, ext(id))).collect() } else { vec![] };
    let max_gain = rep.max_gain();
    SolveResult3 {
        format_version: 1,
        players: 3,
        street: ["flop", "turn", "river"][g.tree.start_street],
        iterations,
        time_s,
        build_s: p.build_s,
        exploitability: max_gain,
        exploitability_pct: max_gain / pot * 100.0,
        gain: Seats::of(std::array::from_fn(|s| rep.gain(s))),
        ev: Seats::of(std::array::from_fn(|s| rep.ev[s] + third)),
        num_hands: SeatCounts { sb: g.num_hands(0), bb: g.num_hands(1), btn: g.num_hands(2) },
        num_nodes: g.tree.decision_count(),
        memory_bytes: g.stored_values * crate::store::Store::bytes_per_value(g.options.precision),
        options: format!("{:?}", g.options),
        trace,
        locked_rows: (p.locked_rows > 0).then_some(p.locked_rows),
        leaf_net: g.net.is_some().then(|| p.spot.leaf_net.clone().unwrap_or_default()),
        leaf_spots: p.leaf_spots.clone(),
        root,
        nodes,
        values: values.then(|| Values3 { format: "metis-3way-values-1", sb: seat_values(g, 0), bb: seat_values(g, 1), btn: seat_values(g, 2) }),
    }
}

/// Is this spot JSON a 3-way spot?
pub fn is_three_way(text: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(text).ok().and_then(|v| v.get("players").and_then(|p| p.as_u64())) == Some(3)
}

pub fn solve_json3(text: &str, all_nodes: bool, values: bool, progress: impl FnMut(&TracePoint3)) -> Result<SolveResult3, String> {
    let spot: Spot3 = serde_json::from_str(text).map_err(|e| format!("spot JSON: {e}"))?;
    let mut p = prepare3(&spot)?;
    let t0 = Instant::now();
    let (it, trace) = run3(&mut p, progress);
    let t = t0.elapsed().as_secs_f64();
    Ok(report3(&p, it, t, trace, all_nodes, values))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spot(extra: &str) -> String {
        format!(
            r#"{{"players": 3, "board": "Td 9d 4s 4c 2h", "starting_pot": 300, "effective_stack": 900,
            "ranges": {{"sb": "99+,AT+,KQ,JTs", "bb": "77+,AJ+,KJ+,98s,65s", "btn": "TT+,AQ+,QJs:0.7,T9s,76s"}},
            "river_bet_sizes": {{"bet": "66%", "raise": "100%"}}, "target_exploitability_pct": 0.2,
            "max_iterations": 400, "check_every": 20 {extra}}}"#
        )
    }

    #[test]
    fn solves_a_river_spot_from_json() {
        let text = spot("");
        assert!(is_three_way(&text));
        let r = solve_json3(&text, true, true, |_| {}).unwrap();
        assert!(r.exploitability_pct <= 0.2, "{}", r.exploitability_pct);
        assert_eq!(r.street, "river");
        let sum = r.ev.sb + r.ev.bb + r.ev.btn;
        assert!((sum - 300.0).abs() < 0.05, "no rake: pot-share EVs sum to the pot, got {sum}");
        assert_eq!(r.root.player, "sb");
        assert!(r.nodes.iter().any(|n| n.path == "SB:Check/BB:Check" && n.player == "btn"));
        let v = r.values.as_ref().unwrap();
        assert_eq!(v.bb.hands.len(), r.num_hands.bb);
        // EVs weighted by range x compatible mass are what the seat EV averages; check the SB root
        assert_eq!(v.sb.ev[0], Some(r.root.hands[0].ev));
        let est = estimate_bytes(&serde_json::from_str(&text).unwrap()).unwrap();
        assert_eq!(est, r.memory_bytes);
    }

    #[test]
    fn locks_by_path_and_errors() {
        // BB never bets when checked to; SB always bets AA and KK
        let text = spot(r#", "locks": [{"path": "SB:Check", "strategy": {"Check": 1}}, {"path": "", "hands": "AA,KK", "strategy": [0, 1]}]"#);
        let r = solve_json3(&text, true, true, |_| {}).unwrap();
        let n = r.nodes.iter().find(|n| n.path == "SB:Check").unwrap();
        assert_eq!(n.player, "bb");
        assert!(n.hands.iter().all(|h| h.strategy[0] == 1.0));
        let aa: Vec<&HandRow3> = r.root.hands.iter().filter(|h| h.hand.starts_with('A') && h.hand.chars().nth(2) == Some('A') || h.hand.starts_with('K') && h.hand.chars().nth(2) == Some('K')).collect();
        assert_eq!(aa.len(), 12);
        assert!(aa.iter().all(|h| h.strategy == vec![0.0, 1.0]), "{aa:?}");
        assert_eq!(r.locked_rows, Some(2));
        let bad = spot(r#", "locks": [{"path": "BB:Check", "strategy": [1, 0]}]"#);
        assert!(solve_json3(&bad, false, false, |_| {}).unwrap_err().contains("SB acts here"));
        let bad = spot(r#", "locks": [{"path": "SB:Raise 5", "strategy": [1, 0]}]"#);
        assert!(solve_json3(&bad, false, false, |_| {}).unwrap_err().contains("no action"));
    }

    /// Flop spots: net leaves (equity baseline here), only the flop is stored.
    #[test]
    fn flop_spots_need_a_leaf_net_and_converge() {
        let t = spot("").replace("Td 9d 4s 4c 2h", "Td 9d 4s");
        assert!(solve_json3(&t, false, false, |_| {}).unwrap_err().contains("leaf_net"));
        let bad = t.replace("\"players\"", "\"leaf_net\": \"../x\", \"players\"");
        assert!(solve_json3(&bad, false, false, |_| {}).unwrap_err().contains("bad name"));
        let ok = t.replace("\"players\"", "\"leaf_samples\": {\"snapshots\": [5, 20], \"per\": 6, \"seed\": 7, \"floor\": 0.001, \"average\": 0.25}, \"leaf_net\": \"equity\", \"players\"").replace("\"max_iterations\": 400", "\"max_iterations\": 200").replace("\"target_exploitability_pct\": 0.2", "\"target_exploitability_pct\": 1.0");
        let r = solve_json3(&ok, true, true, |_| {}).unwrap();
        assert_eq!(r.street, "flop");
        assert!(r.exploitability_pct <= 1.0, "{}", r.exploitability_pct);
        assert!((r.ev.sb + r.ev.bb + r.ev.btn - 300.0).abs() < 1.0, "{:?}", r.ev);
        assert_eq!(estimate_bytes(&serde_json::from_str(&ok).unwrap()).unwrap(), r.memory_bytes);
        assert!(r.nodes.iter().any(|n| n.path == "SB:Check/BB:Check"));
        // the sampled leaves are complete turn spots
        assert_eq!(r.leaf_spots.len(), 12);
        for l in &r.leaf_spots {
            let p = prepare3(&serde_json::from_value(l.clone()).unwrap()).unwrap();
            assert_eq!(p.game.board.len(), 4);
            assert!(l["starting_pot"].as_i64().unwrap() >= 300 && l["effective_stack"].as_i64().unwrap() <= 900, "{l}");
        }
    }

    /// `--dump evs` (v3.6): per-action EVs and reaches at every node agree with the strategies and the root EVs.
    fn check_evs(r: &SolveResult3) {
        let v = r.values.as_ref().unwrap();
        let seat = |k: &str| match k { "sb" => &v.sb, "bb" => &v.bb, _ => &v.btn };
        let mut finite = 0;
        for n in std::iter::once(&r.root).chain(&r.nodes) {
            let reach = n.reach.as_ref().unwrap();
            let own = match n.player { "sb" => &reach.sb, "bb" => &reach.bb, _ => &reach.btn };
            assert_eq!(own.len(), n.hands.len());
            for (h, row) in n.hands.iter().enumerate() {
                assert_eq!(row.reach, Some(own[h]));
                let a = row.action_ev.as_ref().unwrap();
                assert_eq!(a.len(), n.actions.len());
                if a.iter().all(|x| x.is_some()) && row.ev.is_finite() {
                    let mix: f64 = a.iter().zip(&row.strategy).map(|(x, &s)| x.unwrap() * s as f64).sum();
                    assert!((mix - row.ev).abs() < 0.02 + 1e-3 * row.ev.abs(), "{} {}: {mix} vs {}", n.path, row.hand, row.ev);
                    finite += 1;
                }
            }
        }
        assert!(finite > 100, "{finite}");
        // root: reaches are the range weights, the node EV is the root EV
        let rr = r.root.reach.as_ref().unwrap();
        assert_eq!((&rr.sb, &rr.bb, &rr.btn), (&v.sb.weight, &v.bb.weight, &v.btn.weight));
        for (h, row) in r.root.hands.iter().enumerate() {
            if let (Some(e), true) = (seat(r.root.player).ev[h], row.ev.is_finite()) {
                assert!((e - row.ev).abs() < 1e-6, "{e} {}", row.ev);
            }
        }
        // a child's actor reach = its reach at the parent x the parent strategy (one level: SB:Check)
        let c = r.nodes.iter().find(|n| n.path == "SB:Check").unwrap();
        let sb = &c.reach.as_ref().unwrap().sb;
        for (h, row) in r.root.hands.iter().enumerate() {
            assert!((sb[h] - row.reach.unwrap() * row.strategy[0]).abs() < 1e-4, "{} {} {}", sb[h], row.reach.unwrap(), row.strategy[0]);
        }
    }

    #[test]
    fn action_evs_are_consistent() {
        let r = solve_json3(&spot(""), false, true, |_| {}).unwrap();
        assert!(!r.nodes.is_empty());
        check_evs(&r);
        // the best action is worth at least the mix
        let n = r.nodes.iter().find(|n| n.path == "SB:Check/BB:Check").unwrap();
        for row in &n.hands {
            if let Some(best) = row.action_ev.as_ref().unwrap().iter().flatten().copied().reduce(f64::max) {
                assert!(best >= row.ev - 0.01, "{}: {best} < {}", row.hand, row.ev);
            }
        }
        // values_only: training dumps keep the old shape
        let t = solve_json3(&spot(", \"values_only\": true"), false, true, |_| {}).unwrap();
        assert!(t.nodes.is_empty() && t.root.reach.is_none() && t.root.hands[0].action_ev.is_none() && t.values.is_some());
        // --dump all: unchanged
        let a = solve_json3(&spot(""), true, false, |_| {}).unwrap();
        assert!(a.root.reach.is_none() && a.nodes.iter().all(|n| n.reach.is_none() && n.hands.iter().all(|h| h.action_ev.is_none() && h.ev.is_nan())));
    }

    #[test]
    fn flop_action_evs_are_consistent() {
        let t = spot("").replace("Td 9d 4s 4c 2h", "Td 9d 4s").replace("\"players\"", "\"leaf_net\": \"equity\", \"players\"").replace("\"max_iterations\": 400", "\"max_iterations\": 100").replace("\"target_exploitability_pct\": 0.2", "\"target_exploitability_pct\": 1.0");
        let r = solve_json3(&t, false, true, |_| {}).unwrap();
        assert_eq!(r.street, "flop");
        check_evs(&r);
    }

    #[test]
    fn max_seconds_caps_three_way_solves() {
        let r = solve_json3(&spot(", \"max_seconds\": 0.0"), false, false, |_| {}).unwrap();
        assert_eq!((r.iterations, r.trace.len()), (1, 1));
        assert!(r.exploitability_pct.is_finite() && r.exploitability_pct > 0.2);
    }

    /// The seat that folded is named by `folded`; every choice must solve and report.
    #[test]
    fn folded_seat_spots_solve_and_report() {
        for seat in ["sb", "bb", "btn"] {
            let r = solve_json3(&spot(&format!(", \"folded\": \"{seat}\"")), true, true, |_| {}).unwrap();
            assert!(r.exploitability_pct <= 0.2, "{seat}: {}", r.exploitability_pct);
            let v = r.values.unwrap();
            for (name, s) in [("sb", &v.sb), ("bb", &v.bb), ("btn", &v.btn)] {
                assert_eq!(s.ev.len(), s.hands.len());
                if name == seat {
                    assert!(s.ev.iter().flatten().all(|e| e.abs() < 1e-3), "{seat}: {name} folded, EV 0");
                }
            }
        }
    }
}
