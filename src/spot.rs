//! JSON spot format (see SPOT_FORMAT.md): parse, solve, report. Flop, turn and river starts.

use crate::cards::{parse_cards, Card};
use crate::postflop::{Algorithm, Dcfr, Lock, Options, PostflopGame, Spec};
use crate::range::Range;
use crate::river::{parse_sizes, BetSize};
use crate::store::Precision;
use crate::tree::{Kind, StreetSizes, TreeConfig};
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Deserialize, Clone, Debug, Default)]
pub struct SizeText {
    #[serde(default)]
    pub bet: String,
    #[serde(default)]
    pub raise: String,
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct PlayerSizes {
    pub oop: SizeText,
    pub ip: SizeText,
}

#[derive(Deserialize, Clone, Copy, Debug)]
pub struct DcfrText {
    #[serde(default = "d_alpha")]
    pub alpha: f64,
    #[serde(default)]
    pub beta: f64,
    #[serde(default = "d_gamma")]
    pub gamma: f64,
    #[serde(default)]
    pub reset_pow4: bool,
}

fn d_alpha() -> f64 {
    1.5
}
fn d_gamma() -> f64 {
    3.0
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
fn d_rounding() -> String {
    "auto".into()
}

#[derive(Deserialize, Clone, Debug)]
pub struct Spot {
    pub board: String,
    pub starting_pot: i64,
    pub effective_stack: i64,
    pub oop_range: String,
    pub ip_range: String,
    #[serde(default)]
    pub flop_bet_sizes: Option<PlayerSizes>,
    #[serde(default)]
    pub turn_bet_sizes: Option<PlayerSizes>,
    #[serde(default)]
    pub river_bet_sizes: Option<PlayerSizes>,
    #[serde(default)]
    pub turn_donk_sizes: Option<String>,
    #[serde(default)]
    pub river_donk_sizes: Option<String>,
    #[serde(default = "d_add_allin")]
    pub add_allin_threshold: f64,
    #[serde(default = "d_force_allin")]
    pub force_allin_threshold: f64,
    #[serde(default)]
    pub merging_threshold: f64,
    /// null, a number (every street) or {"flop": n, "turn": n, "river": n}
    #[serde(default)]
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
    #[serde(default = "d_rounding")]
    pub rounding: String,
    #[serde(default = "d_true")]
    pub isomorphism: bool,
    #[serde(default = "d_true")]
    pub skip_zero_reach: bool,
    #[serde(default = "d_true")]
    pub scratch: bool,
    #[serde(default)]
    pub compact_hands: bool,
    /// "reach" (default) or "unweighted" (b-inary)
    #[serde(default)]
    pub average: Option<String>,
    #[serde(default)]
    pub max_memory_gb: Option<f64>,
    /// seed from a saved strategy of a similar board: {"path": .., "trust": 10, "t0": 10}
    #[serde(default)]
    pub warm_start: Option<WarmSpec>,
    /// after solving, save the average strategy: {"path": .., "levels": 1}
    #[serde(default)]
    pub save_strategy: Option<SaveSpec>,
    /// library checkpoints: {"dir": .., "at": [1, 0.5, 0.3], "turn_cards": 0}: each time
    /// exploitability (% pot) first falls to an `at` value, write <dir>/ck_<at>.json + .f32
    #[serde(default)]
    pub ev_checkpoints: Option<EvCheckpoints>,
    /// node locks: [{"path": "Bet 275", "hands": "AA,KK" (default: all), "strategy": {"Fold": 1}}]
    #[serde(default)]
    pub locks: Vec<LockSpec>,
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

fn d_trust() -> f32 {
    5.0
}
fn d_t0() -> u32 {
    5
}
fn d_levels() -> usize {
    2
}

#[derive(Deserialize, Clone, Debug)]
pub struct WarmSpec {
    pub path: String,
    #[serde(default = "d_trust")]
    pub trust: f32,
    #[serde(default = "d_t0")]
    pub t0: u32,
    /// weight of the seeded average strategy, in "iterations" (0 = start the average empty)
    #[serde(default = "d_t0f")]
    pub avg_weight: f32,
    /// seed only rows up to this street level (0 = first street); default: all saved levels
    #[serde(default)]
    pub levels: Option<usize>,
}

fn d_t0f() -> f32 {
    0.0
}

#[derive(Deserialize, Clone, Debug)]
pub struct LockSpec {
    /// action path from the root, "/"-separated; at a card deal: a card ("Qc") or "*" (every card)
    pub path: String,
    /// hand class in range syntax (weights ignored); default every hand of the acting player
    #[serde(default)]
    pub hands: Option<String>,
    /// `[freq per action]` or `{"Action": freq}` (unlisted actions 0); normalised
    #[serde(default)]
    pub strategy: serde_json::Value,
    /// selection lock (G5, v2.4): `{"Action": share}` of the node's range-weighted play; the solver picks
    /// which hands take each listed action by their EV advantage (re-picked at every check), the rest play
    /// their best other action. First-street nodes, whole range (no `hands`, no card in `path`).
    #[serde(default)]
    pub frequency: Option<serde_json::Map<String, serde_json::Value>>,
}

/// A selection lock: spec index (= index in the resolved locks), node, player, target share per action.
#[derive(Clone, Debug)]
pub struct FreqLock {
    pub index: usize,
    pub node: usize,
    pub player: usize,
    pub targets: Vec<Option<f64>>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct EvCheckpoints {
    pub dir: String,
    pub at: Vec<f64>,
    #[serde(default)]
    pub turn_cards: usize,
}

#[derive(Deserialize, Clone, Debug)]
pub struct SaveSpec {
    pub path: String,
    /// deepest street level to save: 0 = first street, 1 = + next card, 2 = everything
    #[serde(default = "d_levels")]
    pub levels: usize,
}

#[derive(Serialize, Debug)]
pub struct HandRow {
    pub hand: String,
    pub weight: f32,
    pub strategy: Vec<f32>,
    pub ev: f64,
    /// `--dump evs`: EV of each action (pot-share chips; null: no compatible opponent combos)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub action_ev: Option<Vec<Option<f64>>>,
}

#[derive(Serialize, Debug)]
pub struct NodeReport {
    pub path: String,
    pub player: &'static str,
    pub actions: Vec<String>,
    /// `--dump evs`: street of the node (turn nodes appear with `--turn-cards`)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub street: Option<&'static str>,
    /// `--dump evs`: both players' reach at the node, over each player's full hand list (oop, ip)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reach: Option<[Vec<f32>; 2]>,
    pub hands: Vec<HandRow>,
}

#[derive(Serialize, Debug)]
pub struct Evs {
    pub oop: f64,
    pub ip: f64,
}

#[derive(Serialize, Debug)]
pub struct HandCounts {
    pub oop: usize,
    pub ip: usize,
}

#[derive(Serialize, Debug, Clone)]
pub struct TracePoint {
    pub iter: u32,
    pub time_s: f64,
    pub exploitability_pct: f64,
}

#[derive(Serialize, Debug)]
pub struct SolveResult {
    pub format_version: u32,
    pub street: &'static str,
    pub iterations: u32,
    pub time_s: f64,
    pub build_s: f64,
    pub exploitability: f64,
    pub exploitability_pct: f64,
    pub ev: Evs,
    pub num_hands: HandCounts,
    pub num_nodes: usize,
    pub memory_bytes: usize,
    pub options: String,
    pub trace: Vec<TracePoint>,
    pub warm: Option<crate::warm::WarmReport>,
    pub saved_strategy_bytes: Option<u64>,
    /// node locks: rows (node x runout) locked; omitted without locks
    #[serde(skip_serializing_if = "Option::is_none")]
    pub locked_rows: Option<usize>,
    pub root: NodeReport,
    pub nodes: Vec<NodeReport>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dump {
    Root,
    All,
    /// all first-street nodes with per-action EVs and both reaches, plus turn nodes for this many
    /// spread turn cards (flop spots)
    Evs { turn_cards: usize },
}

pub struct Prepared {
    pub spot: Spot,
    pub game: PostflopGame,
    pub build_s: f64,
    /// iteration counter at the start (t0 of a warm start, else 0)
    pub start_iter: u32,
    pub warm: Option<crate::warm::WarmReport>,
    /// rows (node x runout) with locked hands
    pub locked_rows: usize,
    /// the resolved locks (selection locks hold their current pick)
    pub locks: Vec<Lock>,
    pub freq: Vec<FreqLock>,
    pub picks: u32,
}

fn sizes(ps: &Option<PlayerSizes>, donk: &Option<String>, street: &str, needed: bool) -> Result<StreetSizes, String> {
    let Some(ps) = ps else {
        return if needed { Err(format!("{street}_bet_sizes is required for this board")) } else { Ok(StreetSizes::default()) };
    };
    let p = |t: &SizeText| -> Result<(Vec<BetSize>, Vec<BetSize>), String> {
        Ok((parse_sizes(&t.bet, false)?, parse_sizes(&t.raise, true)?))
    };
    let (b0, r0) = p(&ps.oop).map_err(|e| format!("{street} oop: {e}"))?;
    let (b1, r1) = p(&ps.ip).map_err(|e| format!("{street} ip: {e}"))?;
    let donk = match donk {
        Some(s) => Some(parse_sizes(s, false).map_err(|e| format!("{street} donk: {e}"))?),
        None => None,
    };
    Ok(StreetSizes { bet: [b0, b1], raise: [r0, r1], donk })
}

fn max_raises(v: &serde_json::Value) -> Result<[Option<u32>; 3], String> {
    use serde_json::Value;
    let num = |x: Option<&Value>| -> Result<Option<u32>, String> {
        match x {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Number(n)) => n.as_u64().map(|n| Some(n as u32)).ok_or("max_raises must be >= 0".into()),
            _ => Err("bad max_raises".into()),
        }
    };
    match v {
        Value::Object(m) => Ok([num(m.get("flop"))?, num(m.get("turn"))?, num(m.get("river"))?]),
        x => Ok([num(Some(x))?; 3]),
    }
}

pub fn options(spot: &Spot) -> Result<Options, String> {
    let mut algorithm = Algorithm::parse(&spot.algorithm).ok_or(format!("unknown algorithm {:?}", spot.algorithm))?;
    if let (Some(d), Algorithm::Dcfr(_)) = (spot.dcfr, algorithm) {
        algorithm = Algorithm::Dcfr(Dcfr { alpha: d.alpha, beta: d.beta, gamma: d.gamma, reset_pow4: d.reset_pow4 });
    }
    let (stochastic, stochastic_strategy) = match spot.rounding.as_str() {
        // measured (M2): nearest rounding of the reach-weighted strategy sums stalls convergence
        "auto" => (false, true),
        "nearest" => (false, false),
        "stochastic" => (true, true),
        "stochastic-regret" => (true, false),
        "stochastic-strategy" => (false, true),
        r => return Err(format!("rounding must be nearest or stochastic, got {r:?}")),
    };
    let precision = match spot.storage.as_str() {
        "f32" => Precision::F32,
        "i16" | "16bit" | "compressed" => Precision::I16 { stochastic, stochastic_strategy },
        s => return Err(format!("storage must be f32 or i16, got {s:?}")),
    };
    let unweighted_average = match spot.average.as_deref() {
        None | Some("reach") => false,
        Some("unweighted") => true,
        Some(a) => return Err(format!("average must be reach or unweighted, got {a:?}")),
    };
    Ok(Options { algorithm, precision, isomorphism: spot.isomorphism, skip_zero_reach: spot.skip_zero_reach, unweighted_average, scratch: spot.scratch, compact_hands: spot.compact_hands })
}

pub fn tree_config(spot: &Spot, start: usize) -> Result<TreeConfig, String> {
    Ok(TreeConfig {
        start_street: start,
        starting_pot: spot.starting_pot,
        effective_stack: spot.effective_stack,
        streets: [
            sizes(&spot.flop_bet_sizes, &None, "flop", start == 0)?,
            sizes(&spot.turn_bet_sizes, &spot.turn_donk_sizes, "turn", start <= 1)?,
            sizes(&spot.river_bet_sizes, &spot.river_donk_sizes, "river", true)?,
        ],
        add_allin_threshold: spot.add_allin_threshold,
        force_allin_threshold: spot.force_allin_threshold,
        max_raises: max_raises(&spot.max_raises)?,
    })
}

fn parse_spot_parts(spot: &Spot) -> Result<(Vec<u8>, Range, Range), String> {
    let board = parse_cards(&spot.board)?;
    if !(3..=5).contains(&board.len()) {
        return Err("board must have 3 (flop), 4 (turn) or 5 (river) cards".into());
    }
    let r0 = Range::parse(&spot.oop_range).map_err(|e| format!("oop_range: {e}"))?;
    let r1 = Range::parse(&spot.ip_range).map_err(|e| format!("ip_range: {e}"))?;
    if spot.starting_pot <= 0 || spot.effective_stack < 0 {
        return Err("starting_pot must be > 0 and effective_stack >= 0".into());
    }
    Ok((board, r0, r1))
}

/// Hand classes the suit isomorphism must preserve, and whether a lock names a specific card
/// (then isomorphism is turned off: a lock on one runout breaks the mirror symmetry).
fn lock_symmetry(spot: &Spot) -> Result<(Vec<Range>, bool), String> {
    let mut extra = Vec::new();
    let mut named_card = false;
    for l in &spot.locks {
        if let Some(h) = &l.hands {
            extra.push(Range::parse(h).map_err(|e| format!("lock {}: hands: {e}", l.path))?);
        }
        named_card |= l.path.split('/').map(str::trim).any(|t| t != "*" && parse_cards(t).map(|c| c.len() == 1).unwrap_or(false));
    }
    Ok((extra, named_card))
}

fn lock_options(spot: &Spot) -> Result<(Options, Vec<Range>), String> {
    let mut opts = options(spot)?;
    let (extra, named_card) = lock_symmetry(spot)?;
    if named_card {
        opts.isomorphism = false;
    }
    Ok((opts, extra))
}

/// Turn the spot's lock specs into engine locks on the built game.
pub fn resolve_locks(g: &PostflopGame, specs: &[LockSpec]) -> Result<Vec<Lock>, String> {
    let mut out = Vec::new();
    for l in specs {
        let err = |m: String| format!("lock \"{}\": {m}", l.path);
        let mut node = 0usize;
        let mut cards: Vec<Option<Card>> = Vec::new();
        for tok in l.path.split('/').map(str::trim).filter(|t| !t.is_empty()) {
            let n = &g.tree.nodes[node];
            match n.kind {
                Kind::Decision(_) => {
                    let acts = g.actions(node);
                    let i = acts.iter().position(|a| a.to_string().eq_ignore_ascii_case(tok)).ok_or_else(|| {
                        err(format!("no action \"{tok}\" here; actions: {}", acts.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", ")))
                    })?;
                    node = n.first_child as usize + i;
                }
                Kind::Chance => {
                    cards.push(if tok == "*" {
                        None
                    } else {
                        let c = parse_cards(tok).map_err(|e| err(e.to_string()))?;
                        if c.len() != 1 {
                            return Err(err(format!("expected one card or * at the deal, got \"{tok}\"")));
                        }
                        Some(c[0])
                    });
                    node = n.first_child as usize;
                }
                _ => return Err(err(format!("\"{tok}\" comes after the hand ended"))),
            }
        }
        let Kind::Decision(p) = g.tree.nodes[node].kind else {
            return Err(err("path must end at a decision (add the card after a deal)".into()));
        };
        let p = p as usize;
        let na = g.actions(node).len();
        // runout slots: every slot of that street whose dealt cards match the named ones
        let slots = if cards.iter().all(Option::is_none) {
            None
        } else {
            let mut v = Vec::new();
            for (i, d1) in g.deal1.iter().enumerate() {
                if cards[0].is_some_and(|c| c != d1.card) {
                    continue;
                }
                if cards.len() == 1 {
                    v.push(d1.slot);
                } else {
                    for d2 in &g.deal2[i] {
                        if cards[1].is_none_or(|c| c == d2.card) {
                            v.push(d2.slot);
                        }
                    }
                }
            }
            if v.is_empty() {
                return Err(err("no runout matches those cards (on the board?)".into()));
            }
            Some(v)
        };
        let hands: Vec<u32> = match &l.hands {
            None => (0..g.num_hands(p) as u32).collect(),
            Some(h) => {
                let r = Range::parse(h).map_err(|e| err(e.to_string()))?;
                (0..g.num_hands(p) as u32).filter(|&i| r.get(g.hands[p][i as usize]) > 0.0).collect()
            }
        };
        if hands.is_empty() {
            return Err(err(format!("no hand of {} matches \"{}\"", ["oop", "ip"][p], l.hands.as_deref().unwrap_or(""))));
        }
        if let Some(fm) = &l.frequency {
            if l.hands.is_some() || !cards.is_empty() || g.tree.nodes[node].street as usize != g.tree.start_street {
                return Err(err("a frequency lock takes a first-street node and the whole range (no hands, no card)".into()));
            }
            let targets = freq_targets(g, node, fm).map_err(err)?;
            let t: f64 = targets.iter().flatten().sum();
            let nfree = targets.iter().filter(|x| x.is_none()).count();
            let strategy = targets.iter().map(|x| x.unwrap_or(if nfree > 0 { (1.0 - t) / nfree as f64 } else { 0.0 }) as f32 + 1e-6).collect();
            out.push(Lock { node, slots, hands, strategy });
            continue;
        }
        let strategy: Vec<f32> = match &l.strategy {
            serde_json::Value::Array(a) => a.iter().map(|x| x.as_f64().map(|x| x as f32)).collect::<Option<Vec<_>>>().ok_or_else(|| err("strategy array must hold numbers".into()))?,
            serde_json::Value::Object(m) => {
                let acts: Vec<String> = g.actions(node).iter().map(|a| a.to_string()).collect();
                let mut v = vec![0.0f32; na];
                for (k, x) in m {
                    let i = acts.iter().position(|a| a.eq_ignore_ascii_case(k)).ok_or_else(|| err(format!("no action \"{k}\"; actions: {}", acts.join(", "))))?;
                    v[i] = x.as_f64().ok_or_else(|| err("strategy values must be numbers".into()))? as f32;
                }
                v
            }
            _ => return Err(err("strategy must be an array or an object".into())),
        };
        if strategy.len() != na {
            return Err(err(format!("strategy has {} values, node has {na} actions", strategy.len())));
        }
        out.push(Lock { node, slots, hands, strategy });
    }
    Ok(out)
}

fn freq_targets(g: &PostflopGame, node: usize, fm: &serde_json::Map<String, serde_json::Value>) -> Result<Vec<Option<f64>>, String> {
    let acts: Vec<String> = g.actions(node).iter().map(|a| a.to_string()).collect();
    let mut t = vec![None; acts.len()];
    for (k, x) in fm {
        let i = acts.iter().position(|a| a.eq_ignore_ascii_case(k)).ok_or_else(|| format!("no action \"{k}\"; actions: {}", acts.join(", ")))?;
        let x = x.as_f64().filter(|x| (0.0..=1.0).contains(x)).ok_or("frequency values are shares 0-1")?;
        t[i] = Some(x);
    }
    let sum: f64 = t.iter().flatten().sum();
    if sum > 1.0 + 1e-9 || fm.is_empty() {
        return Err(format!("frequency shares add up to {sum} (need 0 < listed <= 1)"));
    }
    Ok(t)
}

/// Selection-lock resolution: the selection locks of a spot (empty without any).
pub fn frequency_locks(g: &PostflopGame, specs: &[LockSpec]) -> Result<Vec<FreqLock>, String> {
    let locks = resolve_locks(g, specs)?;
    let mut out = vec![];
    for (i, (l, lk)) in specs.iter().zip(&locks).enumerate() {
        if let Some(fm) = &l.frequency {
            let crate::tree::Kind::Decision(p) = g.tree.nodes[lk.node].kind else { unreachable!() };
            out.push(FreqLock { index: i, node: lk.node, player: p as usize, targets: freq_targets(g, lk.node, fm)? });
        }
    }
    Ok(out)
}

/// One selection: `[action][hand]` play for the locked player. Listed actions go, in order of their
/// share, to the hands with the largest EV advantage over their best free action (over the best other
/// action when every action is listed) until the reach-weighted share is met (the marginal hand
/// splits); what is left goes to each hand's best free action. Hands without EVs (no compatible
/// opponent reach) play the shares as a mix.
pub fn select_play(reach: &[f32], action_ev: &[f64], targets: &[Option<f64>]) -> Vec<f32> {
    let na = targets.len();
    let nh = reach.len();
    let free: Vec<usize> = (0..na).filter(|&a| targets[a].is_none()).collect();
    let t_sum: f64 = targets.iter().flatten().sum();
    let mix = |a: usize| targets[a].unwrap_or(if free.is_empty() { 0.0 } else { (1.0 - t_sum) / free.len() as f64 });
    let ev = |a: usize, h: usize| action_ev[a * nh + h];
    let ok: Vec<bool> = (0..nh).map(|h| (0..na).all(|a| ev(a, h).is_finite())).collect();
    let mut out = vec![0.0f64; na * nh];
    let mut left = vec![1.0f64; nh];
    for h in (0..nh).filter(|&h| !ok[h]) {
        for a in 0..na {
            out[a * nh + h] = mix(a);
        }
        left[h] = 0.0;
    }
    let mass: f64 = (0..nh).filter(|&h| ok[h]).map(|h| reach[h] as f64).sum();
    let mut listed: Vec<usize> = (0..na).filter(|&a| targets[a].is_some()).collect();
    listed.sort_by(|&a, &b| targets[b].partial_cmp(&targets[a]).unwrap());
    for (k, &a) in listed.iter().enumerate() {
        let mut need = targets[a].unwrap() * mass;
        let alt = |h: usize| {
            let pool: Vec<usize> = if free.is_empty() { listed[k + 1..].to_vec() } else { free.clone() };
            pool.iter().map(|&b| ev(b, h)).fold(f64::NEG_INFINITY, f64::max)
        };
        let mut order: Vec<(f64, usize)> = (0..nh).filter(|&h| ok[h] && reach[h] > 0.0).map(|h| (ev(a, h) - alt(h), h)).collect();
        order.sort_by(|x, y| y.0.total_cmp(&x.0));
        for (_, h) in order {
            if need <= 0.0 {
                break;
            }
            let x = left[h].min(need / reach[h] as f64);
            out[a * nh + h] += x;
            left[h] -= x;
            need -= x * reach[h] as f64;
        }
    }
    for h in 0..nh {
        if left[h] > 0.0 {
            let pool: &[usize] = if free.is_empty() { &listed } else { &free };
            let b = *pool.iter().max_by(|&&x, &&y| ev(x, h).partial_cmp(&ev(y, h)).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
            out[b * nh + h] += left[h];
        }
    }
    out.into_iter().map(|x| x as f32).collect()
}

/// Re-pick every selection lock from the current average strategies (blended with the previous pick so
/// the locked play settles) and reinstall the locks.
pub fn repick_frequency_locks(p: &mut Prepared) -> Result<(), String> {
    if p.freq.is_empty() {
        return Ok(());
    }
    let evs = p.game.street_evs(0, &[], p.game.weights.clone()).ok_or("frequency lock: no EVs")?;
    p.picks += 1;
    let w = (1.0 / p.picks as f32).max(0.2);
    for f in &p.freq {
        let ne = evs.iter().find(|n| n.node == f.node).ok_or("frequency lock: node not reached")?;
        let nh = ne.reach[f.player].len();
        let sel = select_play(&ne.reach[f.player], &ne.action_ev, &f.targets);
        let old = &mut p.locks[f.index].strategy;
        if old.len() != sel.len() {
            let na = old.len();
            *old = (0..na * nh).map(|i| old[i / nh]).collect();
        }
        for (o, s) in old.iter_mut().zip(&sel) {
            *o = (*o * (1.0 - w) + s * w).max(1e-7);
        }
    }
    p.game.set_locks(&p.locks)?;
    Ok(())
}

pub fn prepare(spot: &Spot) -> Result<Prepared, String> {
    let t0 = Instant::now();
    let (board, r0, r1) = parse_spot_parts(spot)?;
    let start = board.len() - 3;
    let (opts, extra) = lock_options(spot)?;
    let tree = tree_config(spot, start)?;
    if let Some(limit) = spot.max_memory_gb {
        let est = estimate(spot)?;
        if est as f64 > limit * 1e9 {
            return Err(format!("needs ~{:.2} GB, over max_memory_gb {limit}", est as f64 / 1e9));
        }
    }
    let mut game = PostflopGame::new(Spec { board: &board, ranges: [&r0, &r1], symmetric_extra: &extra, tree, rake_rate: spot.rake_rate, rake_cap: spot.rake_cap, options: opts })?;
    let locks = resolve_locks(&game, &spot.locks)?;
    let freq = frequency_locks(&game, &spot.locks)?;
    let locked_rows = game.set_locks(&locks)?;
    let warm = match &spot.warm_start {
        Some(w) => Some(game.warm_start(&w.path, w.trust, w.t0, w.avg_weight, w.levels)?),
        None => None,
    };
    Ok(Prepared { spot: spot.clone(), start_iter: game.iteration, game, build_s: t0.elapsed().as_secs_f64(), warm, locked_rows, locks, freq, picks: 0 })
}

/// Solver storage in bytes (exact, isomorphism included), without allocating anything.
pub fn estimate(spot: &Spot) -> Result<usize, String> {
    let (board, r0, r1) = parse_spot_parts(spot)?;
    let start = board.len() - 3;
    let bm: u64 = board.iter().fold(0, |m, &c| m | (1u64 << c));
    let n = [r0.combos().iter().filter(|(h, _)| h.mask() & bm == 0).count(), r1.combos().iter().filter(|(h, _)| h.mask() & bm == 0).count()];
    let (opts, extra) = lock_options(spot)?;
    let tree = tree_config(spot, start)?.build();
    let allowed = crate::postflop::allowed_swaps([&r0, &r1], &extra, opts.isomorphism);
    let (d1, d2) = crate::postflop::plan_deals(bm, start, &allowed);
    let slots = [1, d1.len().max(1), d2.iter().map(Vec::len).sum::<usize>().max(1)];
    Ok(crate::postflop::estimate_tree(&tree, n, slots, opts.precision).bytes)
}

/// Iterate until the target exploitability (percent of starting pot) or the iteration cap.
pub fn run(p: &mut Prepared, mut progress: impl FnMut(&TracePoint)) -> (u32, f64, Vec<TracePoint>) {
    let pot = p.spot.starting_pot as f64;
    let every = p.spot.check_every.max(1);
    let mut ex = f64::INFINITY;
    let mut trace = Vec::new();
    let t0 = Instant::now();
    let mut cks: Vec<f64> = p.spot.ev_checkpoints.as_ref().map_or(vec![], |c| c.at.clone());
    cks.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let mut next_ck = 0;
    while p.game.iteration - p.start_iter < p.spot.max_iterations {
        p.game.iterate();
        let it = p.game.iteration - p.start_iter;
        let late = p.spot.max_seconds.is_some_and(|m| t0.elapsed().as_secs_f64() >= m);
        if it.is_multiple_of(every) || it == p.spot.max_iterations || late {
            if let Err(e) = repick_frequency_locks(p) {
                eprintln!("{e}");
            }
            ex = p.game.exploitability_only();
            let tp = TracePoint { iter: it, time_s: t0.elapsed().as_secs_f64(), exploitability_pct: ex / pot * 100.0 };
            if let Some(c) = &p.spot.ev_checkpoints {
                while next_ck < cks.len() && tp.exploitability_pct <= cks[next_ck] {
                    let meta = serde_json::json!({"iter": it, "time_s": tp.time_s, "exploitability_pct": tp.exploitability_pct,
                        "checkpoint": cks[next_ck], "starting_pot": p.spot.starting_pot, "effective_stack": p.spot.effective_stack,
                        "board": p.spot.board});
                    let cards = p.game.spread_turn_cards(c.turn_cards);
                    if let Err(e) = p.game.write_ev_dump(&c.dir, &format!("{}", cks[next_ck]), meta, &cards) {
                        eprintln!("ev checkpoint {}: {e}", cks[next_ck]);
                    }
                    next_ck += 1;
                }
            }
            progress(&tp);
            trace.push(tp);
            if ex / pot * 100.0 <= p.spot.target_exploitability_pct || late {
                break;
            }
        }
    }
    if !ex.is_finite() {
        ex = p.game.exploitability().0;
    }
    (p.game.iteration - p.start_iter, ex, trace)
}

fn node_report(g: &PostflopGame, node: usize, path: String, root_ev: Option<&[f64]>) -> NodeReport {
    let p = match g.tree.nodes[node].kind {
        crate::tree::Kind::Decision(p) => p as usize,
        _ => unreachable!(),
    };
    let nh = g.num_hands(p);
    let avg = g.first_street_strategy(node);
    let na = g.actions(node).len();
    NodeReport {
        path,
        player: ["oop", "ip"][p],
        actions: g.actions(node).iter().map(|a| a.to_string()).collect(),
        hands: (0..nh)
            .map(|h| HandRow {
                hand: g.hands[p][h].to_string(),
                weight: g.weights[p][h],
                strategy: (0..na).map(|a| (avg[a * nh + h] * 1e5).round() / 1e5).collect(),
                ev: root_ev.map_or(f64::NAN, |e| e[h]),
                action_ev: None,
            })
            .collect(),
        street: None,
        reach: None,
    }
}

fn r3(x: f64) -> Option<f64> {
    x.is_finite().then(|| (x * 1e3).round() / 1e3)
}

fn ev_node_report(g: &PostflopGame, street: &'static str, path: String, n: &crate::evs::NodeEv) -> NodeReport {
    let nh = g.num_hands(n.player);
    let na = g.actions(n.node).len();
    NodeReport {
        path,
        player: ["oop", "ip"][n.player],
        actions: g.actions(n.node).iter().map(|a| a.to_string()).collect(),
        street: Some(street),
        reach: Some(n.reach.clone()),
        hands: (0..nh)
            .map(|h| HandRow {
                hand: g.hands[n.player][h].to_string(),
                weight: g.weights[n.player][h],
                strategy: (0..na).map(|a| (n.strategy[a * nh + h] * 1e5).round() / 1e5).collect(),
                ev: r3(n.node_ev[h]).unwrap_or(f64::NAN),
                action_ev: Some((0..na).map(|a| r3(n.action_ev[a * nh + h])).collect()),
            })
            .collect(),
    }
}

pub fn report(p: &Prepared, iterations: u32, time_s: f64, trace: Vec<TracePoint>, dump: Dump) -> SolveResult {
    report_with(p, iterations, time_s, trace, dump, None)
}

/// `report` with (exploitability in chips, [oop, ip] EV) already known, in the convention of
/// `PostflopGame::exploitability` (GPU solves); None computes them here.
pub fn report_with(p: &Prepared, iterations: u32, time_s: f64, trace: Vec<TracePoint>, dump: Dump, precomputed: Option<(f64, [f64; 2])>) -> SolveResult {
    let g = &p.game;
    let (ex, ev) = precomputed.unwrap_or_else(|| g.exploitability());
    let half = p.spot.starting_pot as f64 / 2.0;
    let root_ev = g.root_hand_evs(0);
    let root = node_report(g, 0, String::new(), Some(&root_ev));
    let nodes = if let Dump::Evs { turn_cards } = dump {
        let cards = g.spread_turn_cards(turn_cards);
        g.ev_nodes(&cards).iter().map(|(st, path, n)| ev_node_report(g, st, path.clone(), n)).collect()
    } else if dump == Dump::All {
        g.tree
            .first_street_paths()
            .into_iter()
            .map(|(id, path)| {
                let ev = if id == 0 { Some(root_ev.as_slice()) } else { None };
                node_report(g, id, path, ev)
            })
            .collect()
    } else {
        Vec::new()
    };
    let o = &g.options;
    SolveResult {
        format_version: 2,
        street: ["flop", "turn", "river"][g.tree.start_street],
        iterations,
        time_s,
        build_s: p.build_s,
        exploitability: ex,
        exploitability_pct: ex / p.spot.starting_pot as f64 * 100.0,
        ev: Evs { oop: ev[0] + half, ip: ev[1] + half },
        num_hands: HandCounts { oop: g.num_hands(0), ip: g.num_hands(1) },
        num_nodes: g.tree.nodes.len(),
        memory_bytes: g.stored_values * crate::store::Store::bytes_per_value(o.precision),
        options: format!("{o:?}"),
        trace,
        warm: p.warm.clone(),
        saved_strategy_bytes: None,
        locked_rows: (!p.spot.locks.is_empty()).then_some(p.locked_rows),
        root,
        nodes,
    }
}

/// Parse, solve and report in one call.
pub fn solve_json(text: &str, dump: Dump, progress: impl FnMut(&TracePoint)) -> Result<SolveResult, String> {
    let spot: Spot = serde_json::from_str(text).map_err(|e| format!("spot JSON: {e}"))?;
    let mut p = prepare(&spot)?;
    let t0 = Instant::now();
    let (it, ex, trace) = run(&mut p, progress);
    let t = t0.elapsed().as_secs_f64();
    let mut r = report(&p, it, t, trace, dump);
    if let Some(sv) = &spot.save_strategy {
        r.saved_strategy_bytes = Some(p.game.save_strategy(&sv.path, sv.levels, ex / spot.starting_pot as f64 * 100.0)?);
    }
    Ok(r)
}

#[cfg(test)]
mod lock_tests {
    use super::*;

    fn river() -> Spot {
        let mut s: Spot = serde_json::from_str(&std::fs::read_to_string("spots/river_dry_shallow.json").unwrap()).unwrap();
        s.target_exploitability_pct = 0.05;
        s.max_iterations = 3000;
        s
    }

    /// Selection locks (G5): "folds 60% facing a bet" holds the range-weighted share and folds the
    /// hands that lose least by folding, so hero gains less than against the same share folded evenly.
    #[test]
    fn selection_lock_folds_the_weakest_hands() {
        let base = river();
        let g = prepare(&base).unwrap().game;
        let acts = |n: usize| g.actions(n).iter().map(|a| a.to_string()).collect::<Vec<_>>();
        let check = g.tree.nodes[0].first_child as usize + acts(0).iter().position(|a| a == "Check").unwrap();
        let bi = acts(check).iter().position(|a| a.starts_with("Bet")).unwrap();
        let facing = g.tree.nodes[check].first_child as usize + bi;
        let path = format!("Check/{}", acts(check)[bi]);
        let fa = acts(facing);
        assert!(fa[0] == "Fold" && fa[1] == "Call", "{fa:?}");
        let solve_with = |lock: serde_json::Value| {
            let mut s = base.clone();
            s.locks = vec![serde_json::from_value(lock).unwrap()];
            let mut p = prepare(&s).unwrap();
            let (it, _, trace) = run(&mut p, |_| {});
            let r = report(&p, it, 0.0, trace, Dump::Root);
            let ne = p.game.street_evs(0, &[], p.game.weights.clone()).unwrap().into_iter().find(|n| n.node == facing).unwrap();
            (r, ne)
        };
        let mut even = serde_json::json!({"path": path, "strategy": {"Fold": 0.6, "Call": 0.4}});
        let (r_even, _) = solve_with(even.take());
        let (r_sel, ne) = solve_with(serde_json::json!({"path": path, "frequency": {"Fold": 0.6}}));
        let nh = ne.reach[0].len();
        let rs: f64 = ne.reach[0].iter().map(|&x| x as f64).sum();
        let fold: f64 = (0..nh).map(|h| ne.reach[0][h] as f64 * ne.strategy[h] as f64).sum::<f64>() / rs;
        assert!((fold - 0.6).abs() < 0.03, "fold share {fold}");
        // folded hands lose less by folding than called ones: compare call-minus-fold EV by action
        let (mut fsum, mut fw, mut csum, mut cw) = (0.0, 0.0, 0.0, 0.0);
        for h in 0..nh {
            let adv = ne.action_ev[nh + h] - ne.action_ev[h];
            if !adv.is_finite() {
                continue;
            }
            let (r, f) = (ne.reach[0][h] as f64, ne.strategy[h] as f64);
            fsum += r * f * adv;
            fw += r * f;
            csum += r * (1.0 - f) * adv;
            cw += r * (1.0 - f);
        }
        assert!(fsum / fw < csum / cw - 1.0, "folded adv {} vs called {}", fsum / fw, csum / cw);
        assert!(r_sel.ev.ip < r_even.ev.ip, "hero EV vs selection {} should be below vs even {}", r_sel.ev.ip, r_even.ev.ip);
        // errors
        let mut bad = base.clone();
        bad.locks = vec![serde_json::from_value(serde_json::json!({"path": path, "frequency": {"Fold": 0.7, "Call": 0.5}})).unwrap()];
        assert!(prepare(&bad).err().unwrap().contains("add up"));
    }

    /// `max_seconds`: a bot's time cap stops at the first iteration past it, checked there.
    #[test]
    fn max_seconds_stops_early_with_a_check() {
        let mut s = river();
        s.max_seconds = Some(0.0);
        let mut p = prepare(&s).unwrap();
        let (it, ex, trace) = run(&mut p, |_| {});
        assert_eq!((it, trace.len()), (1, 1));
        assert!(ex.is_finite() && ex > 0.0);
        s.max_seconds = Some(60.0);
        let mut p = prepare(&s).unwrap();
        let (it, ex, _) = run(&mut p, |_| {});
        assert!(it > 1 && ex / s.starting_pot as f64 * 100.0 <= 0.05);
    }

    fn solve(s: &Spot) -> (Prepared, f64) {
        let mut p = prepare(s).unwrap();
        let (_, ex, _) = run(&mut p, |_| {});
        (p, ex / s.starting_pot as f64 * 100.0)
    }

    #[test]
    fn report_with_uses_the_given_exploitability() {
        let (p, _) = solve(&river());
        let json = |r: &SolveResult| serde_json::to_string(r).unwrap();
        let make = |pre| report_with(&p, 10, 1.0, vec![], Dump::Root, pre);
        let base = report(&p, 10, 1.0, vec![], Dump::Root);
        assert_eq!(json(&base), json(&make(Some(p.game.exploitability()))));
        let (ex, ev) = p.game.exploitability();
        let moved = make(Some((ex + 1.0, [ev[0] + 2.0, ev[1] - 2.0])));
        assert!((moved.ev.oop - base.ev.oop - 2.0).abs() < 1e-9 && (moved.ev.ip - base.ev.ip + 2.0).abs() < 1e-9);
        assert!(moved.exploitability_pct > base.exploitability_pct);
    }

    fn total_ev(p: &Prepared, player: usize) -> f64 {
        let g = &p.game;
        let ev = g.root_hand_evs(player);
        let (mut num, mut den) = (0.0, 0.0);
        for (h, e) in ev.iter().enumerate() {
            if e.is_finite() {
                num += g.weights[player][h] as f64 * e;
                den += g.weights[player][h] as f64;
            }
        }
        num / den
    }

    #[test]
    fn locking_the_equilibrium_reproduces_it() {
        let s = river();
        let (free, ex) = solve(&s);
        assert!(ex < 0.06, "free solve at {ex}%");
        // lock OOP's whole root strategy, hand by hand, to the solved average
        let g = &free.game;
        let nh = g.num_hands(0);
        let avg = g.first_street_strategy(0);
        let lock = Lock { node: 0, slots: None, hands: (0..nh as u32).collect(), strategy: avg.clone() };
        let mut p = prepare(&s).unwrap();
        assert_eq!(p.game.set_locks(&[lock]).unwrap(), 1);
        let (_, lex, _) = run(&mut p, |_| {});
        assert!(lex / s.starting_pot as f64 * 100.0 < 0.06);
        // the root is reproduced exactly, IP's reply and both EVs within the solve tolerance
        let locked = p.game.first_street_strategy(0);
        assert!(locked.iter().zip(&avg).all(|(a, b)| (a - b).abs() < 1e-5));
        let ip_node = p.game.tree.nodes[0].first_child as usize; // after Check
        let (a, b) = (free.game.first_street_strategy(ip_node), p.game.first_street_strategy(ip_node));
        let w = &p.game.weights[1];
        let nh1 = w.len();
        let na = a.len() / nh1;
        let mad: f64 = (0..nh1).map(|h| w[h] as f64 * (0..na).map(|x| (a[x * nh1 + h] - b[x * nh1 + h]).abs() as f64).sum::<f64>() / na as f64).sum::<f64>()
            / w.iter().map(|&x| x as f64).sum::<f64>();
        assert!(mad < 0.03, "IP after check differs by {:.2}%", mad * 100.0);
        let pot = s.starting_pot as f64;
        for pl in 0..2 {
            let (e0, e1) = (total_ev(&free, pl), total_ev(&p, pl));
            assert!((e0 - e1).abs() < 0.002 * pot, "player {pl}: EV {e0} vs {e1}");
        }
    }

    #[test]
    fn an_over_folder_makes_betting_more_profitable() {
        let mut s = river();
        // per-hand bounds need a tighter solve than the range-wide 0.05%
        s.target_exploitability_pct = 0.002;
        s.max_iterations = 20000;
        let (free, _) = solve(&s);
        let pot = s.starting_pot as f64;
        let bet = 1361.0;
        // pure folder: every OOP hand can take the pot by betting 1361 (per-hand slack 0.5% of the pot:
        // rare hands, e.g. top set at weight 0.07, converge last)
        let mut s1 = s.clone();
        s1.locks = vec![LockSpec { path: "Bet 1361".into(), hands: None, strategy: serde_json::json!({"Fold": 1}), frequency: None }];
        let (p1, ex1) = solve(&s1);
        assert!(ex1 < 0.003, "locked solve at {ex1}%");
        let ev = p1.game.root_hand_evs(0);
        assert!(ev.iter().filter(|e| e.is_finite()).all(|&e| e >= pot * 0.995), "some hand earns less than the pot");
        assert!(total_ev(&p1, 0) > total_ev(&free, 0) + 0.1 * pot);
        // folds 70%, calls 30% with every hand: a bet of B into P is worth at least
        // 0.7 P - 0.3 B for any hand (the indifference math: bluffs break even at B / (P + B) = 24.8%)
        let mut s2 = s.clone();
        s2.locks = vec![LockSpec { path: "Bet 1361".into(), hands: None, strategy: serde_json::json!([0.7, 0.3, 0, 0]), frequency: None }];
        let (p2, ex2) = solve(&s2);
        assert!(ex2 < 0.003, "locked solve at {ex2}%");
        let floor = 0.7 * pot - 0.3 * bet;
        let ev = p2.game.root_hand_evs(0);
        assert!(ev.iter().filter(|e| e.is_finite()).all(|&e| e >= floor - 0.005 * pot), "a hand earns less than {floor}");
        let free_ev = free.game.root_hand_evs(0);
        let weakest = (0..ev.len()).filter(|&h| free_ev[h].is_finite()).min_by(|&a, &b| free_ev[a].partial_cmp(&free_ev[b]).unwrap()).unwrap();
        assert!(ev[weakest] > free_ev[weakest] + 0.5 * pot, "weakest hand: {} -> {}", free_ev[weakest], ev[weakest]);
        // and OOP bets 1361 with most of its range
        let st = p2.game.first_street_strategy(0);
        let nh = p2.game.num_hands(0);
        let w = &p2.game.weights[0];
        let freq: f64 = (0..nh).map(|h| w[h] as f64 * st[nh + h] as f64).sum::<f64>() / w.iter().map(|&x| x as f64).sum::<f64>();
        assert!(freq > 0.5, "bet 1361 frequency {freq}");
    }

    #[test]
    fn lock_paths_cards_and_errors() {
        let mut s: Spot = serde_json::from_str(&std::fs::read_to_string("spots/turn_dry.json").unwrap()).unwrap();
        s.max_iterations = 2;
        s.locks = vec![LockSpec { path: "Check/Check/Qs".into(), hands: Some("22+,A2s+".into()), strategy: serde_json::json!({"Check": 1}), frequency: None }];
        let p = prepare(&s).unwrap();
        assert_eq!(p.locked_rows, 1);
        assert!(!p.game.options.isomorphism, "a named card turns isomorphism off");
        s.locks[0].path = "Check/Check/*".into();
        let p = prepare(&s).unwrap();
        assert_eq!(p.locked_rows, p.game.deal1.len());
        s.locks[0].path = "Check/Raise 9".into();
        assert!(prepare(&s).err().unwrap().contains("no action"));
        s.locks[0].path = "Check/Check".into();
        assert!(prepare(&s).err().unwrap().contains("must end at a decision"));
        s.locks[0].path = "Check".into();
        s.locks[0].strategy = serde_json::json!({"Fold": 1});
        assert!(prepare(&s).err().unwrap().contains("no action"));
    }
}
