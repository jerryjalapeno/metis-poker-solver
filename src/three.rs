//! 3-way postflop solver, river and turn starts, equal stacks (docs/3way-design.md, v1).
//!
//! Same layout as the heads-up engine (postflop.rs): one storage row per (decision node, runout
//! slot), `[action][hand]` over the acting player's full hand list. A traversal for player `t`
//! carries both opponents' reach vectors; card removal couples them, so terminal values use the
//! kernels below rather than a product of per-opponent sums.
//!
//! Terminal kernels (section 3 of the design), for a traverser hand h = {a, b} and opponents j, k:
//!   N_{X,Y}(h) = sum over pairwise-disjoint (h, hj, hk) with hj in X(h), hk in Y(h) of rj(hj) rk(hk),
//! with X, Y one of LT (weaker than h), LE (not stronger) and ALL. By inclusion-exclusion over shared
//! cards: N = S_j S_k - sum_c Q_j(c) Q_k(c) + sum_{u in X and Y} rj(u) rk(u), where S are prefix sums
//! avoiding a and b and Q(c) the per-card prefix sums avoiding a and b. A sweep over equal-strength
//! groups keeps the LT and LE prefix states; each hand costs O(52).
//!   * 3 active: win = N_{LT,LT}; tie with both = N_{LE,LE} - N_{LT,LE} - N_{LE,LT} + N_{LT,LT};
//!     tie with one = N_{LE,LE} - N_{LT,LT} - (tie with both); lose = N_{ALL,ALL} - N_{LE,LE}.
//!   * 2 active (j active, k folded): win = N_{LT,ALL}, tie = N_{LE,ALL} - N_{LT,ALL}, rest lose.
//!   * folds and folded traversers: payoff x N_{ALL,ALL}.
//!
//! CFR: alternating updates over seats 0, 1, 2. A row of player p accumulates its average strategy
//! once per iteration, in the traversal of the lowest-seated other player still active at the node.

use crate::cards::{bit, Card, CardSet, Hole};
use crate::cfr::Action;
use crate::eval::Hand;
use crate::postflop::Algorithm;
use crate::range::Range;
use crate::store::{Discount, Precision, Row, Store};
use crate::tree::{FLOP, RIVER, TURN};
use crate::tree3::{Kind3, Tree3, Tree3Config, SEATS};
use rayon::prelude::*;
use std::collections::HashMap;

const NC: usize = 1326;
const NONE: u32 = u32::MAX;
/// card dimension padded for vector loops (52 -> 56)
const W: usize = 56;

/// Dot product over the padded card dimension with independent accumulators (a single f64 sum
/// chain cannot be reordered by the compiler and was the kernel's bottleneck).
#[inline(always)]
fn dot(a: &[f64; W], b: &[f64; W]) -> f64 {
    let mut acc = [0.0f64; 8];
    for i in 0..W / 8 {
        for l in 0..8 {
            acc[l] += a[i * 8 + l] * b[i * 8 + l];
        }
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

#[derive(Clone, Copy, Debug)]
pub struct Options3 {
    pub algorithm: Algorithm,
    pub precision: Precision,
    pub skip_zero_reach: bool,
}

impl Default for Options3 {
    fn default() -> Self {
        Options3 { algorithm: Algorithm::DCFR, precision: Precision::F32, skip_zero_reach: true }
    }
}

pub struct Spec3<'a> {
    pub board: &'a [Card],
    /// seats 0, 1, 2 (SB, BB, BTN)
    pub ranges: [&'a Range; 3],
    pub tree: Tree3Config,
    pub rake_rate: f64,
    pub rake_cap: f64,
    pub options: Options3,
}

/// Showdown data of one complete board.
struct Board3 {
    mask: CardSet,
    /// strength per combo (higher wins); 0 for combos touching the board
    strength: Vec<u16>,
    /// combos off the board by strength, and the start of each equal-strength group (+ end)
    order: Vec<u16>,
    groups: Vec<u32>,
    /// strength of the combo {a, c} at [a * W + c] (0 on the diagonal and for board cards)
    str_mat: Vec<f64>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode3 {
    Cfr,
    Average,
    BestResponse,
}

#[derive(Clone, Copy)]
pub(crate) struct Ctx {
    pub(crate) board: CardSet,
    pub(crate) level: u8,
    pub(crate) slot: u32,
}

/// Payoffs to an active player at a terminal: (win, tie with one, tie with two, lose).
#[derive(Clone, Copy, Debug)]
pub struct Pay {
    pub win: f64,
    pub tie2: f64,
    pub tie3: f64,
    pub lose: f64,
}

pub fn terminal_pay(contrib: &[f64; 3], player: usize, rake_rate: f64, rake_cap: f64) -> Pay {
    // uncalled chips go back to the biggest contributor before rake
    let mut sorted = *contrib;
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let eff: [f64; 3] = std::array::from_fn(|i| contrib[i].min(sorted[1]));
    let pot: f64 = eff.iter().sum();
    let rake = (pot * rake_rate).min(rake_cap.max(0.0)).max(0.0);
    let c = eff[player];
    Pay { win: pot - rake - c, tie2: (pot - rake) / 2.0 - c, tie3: (pot - rake) / 3.0 - c, lose: -c }
}

pub fn pair_index(a: Card, b: Card) -> usize {
    Hole::new(a, b).index()
}

/// Per-player prefix state of the sweep: total and per-card reach sums, plus the product term.
#[derive(Clone)]
struct KState {
    g: [f64; 2],
    gc: [[f64; W]; 2],
    p: f64,
    pc: [f64; W],
}

impl KState {
    fn zero() -> KState {
        KState { g: [0.0; 2], gc: [[0.0; W]; 2], p: 0.0, pc: [0.0; W] }
    }
    #[inline]
    fn add(&mut self, u: usize, cards: [u8; 2], r: &[Vec<f64>; 2]) {
        let (x, y) = (r[0][u], r[1][u]);
        let prod = x * y;
        for (i, v) in [x, y].into_iter().enumerate() {
            self.g[i] += v;
            self.gc[i][cards[0] as usize] += v;
            self.gc[i][cards[1] as usize] += v;
        }
        self.p += prod;
        self.pc[cards[0] as usize] += prod;
        self.pc[cards[1] as usize] += prod;
    }
}

pub struct Game3 {
    pub tree: Tree3,
    pub board: Vec<Card>,
    pub hands: [Vec<Hole>; 3],
    pub weights: [Vec<f32>; 3],
    combo_of: [Vec<u16>; 3],
    hand_of: [Vec<u32>; 3],
    combo_cards: Vec<[u8; 2]>,
    /// turn start: the river card of each slot
    pub river_cards: Vec<Card>,
    boards: Vec<Board3>,
    node_store: Vec<(usize, usize)>,
    pub level_slots: [usize; 3],
    /// showdown board of a final-level slot
    board_of_slot: Vec<u32>,
    par_node: Vec<bool>,
    pub store: Store,
    pub starting_pot: f64,
    pub rake_rate: f64,
    pub rake_cap: f64,
    pub options: Options3,
    pub normalizer: f64,
    pub iteration: u32,
    pub stored_values: usize,
    /// locked rows: row id -> locked hands and their strategy
    locks: HashMap<usize, LockRow3>,
    /// depth-limited solving: leaves at the end of the starting street (three_dl.rs)
    pub(crate) dl: Option<crate::three_dl::DepthLimit>,
    /// value-net leaves at the turn (flop starts, three_net.rs)
    pub net: Option<crate::three_net::NetLeaves>,
}

/// A node lock: hands of the acting player (indices into its hand list) play a fixed strategy,
/// `[action]` for all of them or `[action][k]` per listed hand. `slots`: runouts (None = all).
#[derive(Clone, Debug)]
pub struct Lock3 {
    pub node: usize,
    pub slots: Option<Vec<u32>>,
    pub hands: Vec<u32>,
    pub strategy: Vec<f32>,
}

#[derive(Clone, Debug)]
struct LockRow3 {
    hands: Vec<u32>,
    /// `[action][k]`
    strat: Vec<f32>,
}

/// Result of a convergence check: per-player EV and best-response gain (chips per hand).
#[derive(Clone, Copy, Debug)]
pub struct Report3 {
    pub ev: [f64; 3],
    pub br: [f64; 3],
}

impl Report3 {
    pub fn gain(&self, p: usize) -> f64 {
        self.br[p] - self.ev[p]
    }
    /// Largest seat gain; NaN if any gain is NaN (never a "converged" number).
    pub fn max_gain(&self) -> f64 {
        (0..3).map(|p| self.gain(p)).fold(f64::NEG_INFINITY, |m, g| if g.is_nan() || m.is_nan() { f64::NAN } else { m.max(g) })
    }
}

impl Game3 {
    pub fn new(spec: Spec3) -> Result<Game3, String> {
        let tree = spec.tree.build();
        Game3::with_tree(spec, tree)
    }

    /// Flop start with no betting tree after the turn deal: call `set_net` before iterating.
    pub fn new_depth_limited(spec: Spec3) -> Result<Game3, String> {
        if spec.tree.start_street != FLOP {
            return Err("net leaves need a flop start".into());
        }
        let tree = spec.tree.build().without_turn_play();
        Game3::with_tree(spec, tree)
    }

    fn with_tree(spec: Spec3, tree: crate::tree3::Tree3) -> Result<Game3, String> {
        let board = spec.board.to_vec();
        let start = match board.len() {
            3 => FLOP,
            4 => TURN,
            5 => RIVER,
            n => return Err(format!("3-way spots start on the turn or river (4 or 5 board cards), got {n}")),
        };
        if spec.tree.start_street != start {
            return Err("tree start street does not match the board".into());
        }
        let board_mask: CardSet = board.iter().fold(0, |m, &c| m | bit(c));
        let mut hands: [Vec<Hole>; 3] = Default::default();
        let mut weights: [Vec<f32>; 3] = Default::default();
        for p in 0..3 {
            for (h, w) in spec.ranges[p].combos() {
                if h.mask() & board_mask == 0 && w > 0.0 {
                    hands[p].push(h);
                    weights[p].push(w);
                }
            }
            if hands[p].is_empty() {
                return Err(format!("{} range is empty after removing board cards", SEATS[p]));
            }
        }
        let combo_of: [Vec<u16>; 3] = std::array::from_fn(|p| hands[p].iter().map(|h| h.index() as u16).collect());
        let hand_of: [Vec<u32>; 3] = std::array::from_fn(|p| {
            let mut v = vec![NONE; NC];
            for (i, &c) in combo_of[p].iter().enumerate() {
                v[c as usize] = i as u32;
            }
            v
        });
        let mut combo_cards = vec![[0u8; 2]; NC];
        for hi in 1..52u8 {
            for lo in 0..hi {
                let i = Hole::new(hi, lo).index();
                combo_cards[i] = [hi, lo];
            }
        }
        let river_cards: Vec<Card> = if start != RIVER { (0..52u8).filter(|&c| board_mask & bit(c) == 0).collect() } else { vec![] };
        let nc = river_cards.len();
        // complete boards: (flop start) one per unordered pair of undealt cards, shared by both orders
        let mut board_of_slot: Vec<u32> = vec![0];
        let final_masks: Vec<CardSet> = match start {
            RIVER => vec![board_mask],
            TURN => {
                board_of_slot = (0..nc as u32).collect();
                river_cards.iter().map(|&c| board_mask | bit(c)).collect()
            }
            _ => {
                let mut masks = Vec::new();
                board_of_slot = vec![u32::MAX; nc * nc];
                for a in 0..nc {
                    for b in a + 1..nc {
                        board_of_slot[a * nc + b] = masks.len() as u32;
                        board_of_slot[b * nc + a] = masks.len() as u32;
                        masks.push(board_mask | bit(river_cards[a]) | bit(river_cards[b]));
                    }
                }
                masks
            }
        };
        let boards: Vec<Board3> = final_masks.par_iter().map(|&m| build_board(m, &combo_cards)).collect();
        let level_slots = [1, nc.max(1), if start == FLOP { nc * nc } else { 1 }];

        let mut node_store = vec![(0usize, 0usize); tree.nodes.len()];
        let (mut off, mut rows) = (0usize, 0usize);
        for (i, n) in tree.nodes.iter().enumerate() {
            if let Kind3::Decision(p) = n.kind {
                let slots = level_slots[n.street as usize - start];
                node_store[i] = (off, rows);
                off += slots * n.num_children as usize * hands[p as usize].len();
                rows += slots;
            }
        }
        let mut par_node = vec![false; tree.nodes.len()];
        for i in (0..tree.nodes.len()).rev() {
            let n = &tree.nodes[i];
            par_node[i] = n.kind == Kind3::Chance || n.children().any(|c| par_node[c]);
        }
        let store = Store::new(spec.options.precision, off, rows);
        let mut g = Game3 {
            tree,
            board,
            hands,
            weights,
            combo_of,
            hand_of,
            combo_cards,
            river_cards,
            boards,
            node_store,
            level_slots,
            board_of_slot,
            par_node,
            store,
            starting_pot: spec.tree.starting_pot as f64,
            rake_rate: spec.rake_rate,
            rake_cap: spec.rake_cap,
            options: spec.options,
            normalizer: 0.0,
            iteration: 0,
            stored_values: off,
            locks: HashMap::new(),
            dl: None,
            net: None,
        };
        let n_all = g.n_all(0, &[&g.weights[1], &g.weights[2]], board_mask);
        g.normalizer = n_all.iter().zip(&g.weights[0]).map(|(&n, &w)| n * w as f64).sum();
        if g.normalizer <= 0.0 {
            return Err("the three ranges have no card-compatible combination".into());
        }
        Ok(g)
    }

    pub fn num_hands(&self, p: usize) -> usize {
        self.hands[p].len()
    }

    fn start_mask(&self) -> CardSet {
        self.board.iter().fold(0, |m, &c| m | bit(c))
    }

    pub fn row(&self, node: usize, slot: u32) -> Row {
        let n = &self.tree.nodes[node];
        let Kind3::Decision(p) = n.kind else { unreachable!() };
        let na = n.num_children as usize;
        let nh = self.hands[p as usize].len();
        let (off, id) = self.node_store[node];
        Row { id: id + slot as usize, off: off + slot as usize * na * nh, na, nh }
    }

    /// The two other seats, in seat order.
    #[inline]
    pub fn others(t: usize) -> (usize, usize) {
        match t {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        }
    }

    /// Opponent reach in combo space (0 off the range and on the board).
    fn to_combos(&self, p: usize, reach: &[f32]) -> Vec<f64> {
        let mut v = vec![0.0f64; NC];
        for (&c, &r) in self.combo_of[p].iter().zip(reach) {
            v[c as usize] = r as f64;
        }
        v
    }

    /// N_{ALL,ALL}(h) for every hand of `t`: opponent reach mass on pairwise-disjoint pairs.
    /// `reach` = the two other seats' reach in seat order; hands on `board` get 0.
    pub(crate) fn n_all(&self, t: usize, reach: &[&[f32]; 2], board: CardSet) -> Vec<f64> {
        let (j, k) = Self::others(t);
        let r = [self.to_combos(j, reach[0]), self.to_combos(k, reach[1])];
        let live: Vec<u16> = (0..NC as u16)
            .filter(|&u| {
                let cc = self.combo_cards[u as usize];
                (bit(cc[0]) | bit(cc[1])) & board == 0 && (r[0][u as usize] != 0.0 || r[1][u as usize] != 0.0)
            })
            .collect();
        let mut st = KState::zero();
        for &u in &live {
            st.add(u as usize, self.combo_cards[u as usize], &r);
        }
        let rm = [self.card_rows(&r[0], &live), self.card_rows(&r[1], &live)];
        let mut q = [[0.0f64; W]; 2];
        self.hands[t]
            .iter()
            .zip(&self.combo_of[t])
            .map(|(h, &u)| {
                if h.mask() & board != 0 {
                    return 0.0;
                }
                let (a, b) = (h.0 as usize, h.1 as usize);
                let u = u as usize;
                let s: [f64; 2] = std::array::from_fn(|x| st.g[x] - st.gc[x][a] - st.gc[x][b] + r[x][u]);
                // Q(c) = G(c) - r({c,a}) - r({c,b}) for c not in {a, b}
                for x in 0..2 {
                    let (ra, rb) = (&rm[x][a * W..a * W + W], &rm[x][b * W..b * W + W]);
                    for c in 0..W {
                        q[x][c] = st.gc[x][c] - ra[c] - rb[c];
                    }
                    q[x][a] = 0.0;
                    q[x][b] = 0.0;
                }
                let prod = st.p - st.pc[a] - st.pc[b] + r[0][u] * r[1][u];
                s[0] * s[1] - dot(&q[0], &q[1]) + prod
            })
            .collect()
    }

    /// Opponent reach per card pair: `[a * W + c]` = reach of the combo {a, c} (0 if absent).
    fn card_rows(&self, r: &[f64], order: &[u16]) -> Vec<f64> {
        let mut m = vec![0.0f64; 52 * W];
        for &u in order {
            let v = r[u as usize];
            if v != 0.0 {
                let [x, y] = self.combo_cards[u as usize];
                m[x as usize * W + y as usize] = v;
                m[y as usize * W + x as usize] = v;
            }
        }
        m
    }

    pub(crate) fn showdown(&self, slot: u32, t: usize, reach: &[&[f32]; 2], pay: Pay, folded: Option<usize>) -> Vec<f32> {
        let b = &self.boards[self.board_of_slot[slot as usize] as usize];
        let (j, k) = Self::others(t);
        // kernel convention: index 0 is the active opponent when one has folded
        let r = match folded {
            Some(0) => [self.to_combos(k, reach[1]), self.to_combos(j, reach[0])],
            _ => [self.to_combos(j, reach[0]), self.to_combos(k, reach[1])],
        };
        let rm = [self.card_rows(&r[0], &b.order), self.card_rows(&r[1], &b.order)];
        let mut all = KState::zero();
        for &u in &b.order {
            let u = u as usize;
            all.add(u, self.combo_cards[u], &r);
        }
        let mut out = vec![0.0f32; self.hands[t].len()];
        let mut st = KState::zero();
        let mut q = [[[0.0f64; W]; 3]; 2];
        for g in b.groups.windows(2) {
            let (lo, hi) = (g[0] as usize, g[1] as usize);
            let has_trav = b.order[lo..hi].iter().any(|&u| self.hand_of[t][u as usize] != NONE);
            let lt = if has_trav { Some(st.clone()) } else { None };
            for &u in &b.order[lo..hi] {
                let u = u as usize;
                st.add(u, self.combo_cards[u], &r);
            }
            let Some(lt) = lt else { continue };
            let s_h = b.strength[b.order[lo] as usize] as f64;
            for &u in &b.order[lo..hi] {
                let u = u as usize;
                let h = self.hand_of[t][u];
                if h == NONE {
                    continue;
                }
                let [a, bb] = self.combo_cards[u];
                let (a, bb) = (a as usize, bb as usize);
                let states = [&lt, &st, &all];
                // S per player and state (0 LT, 1 LE, 2 ALL)
                let mut sx = [[0.0f64; 3]; 2];
                for x in 0..2 {
                    for (si, z) in states.iter().enumerate() {
                        sx[x][si] = z.g[x] - z.gc[x][a] - z.gc[x][bb] + if si > 0 { r[x][u] } else { 0.0 };
                    }
                }
                let prod: [f64; 3] = std::array::from_fn(|si| {
                    let z = states[si];
                    z.p - z.pc[a] - z.pc[bb] + if si > 0 { r[0][u] * r[1][u] } else { 0.0 }
                });
                // Q(c): per-card prefix minus the combos {c, a} and {c, b} when in the state
                let (sa, sb) = (&b.str_mat[a * W..a * W + W], &b.str_mat[bb * W..bb * W + W]);
                for x in 0..2 {
                    let (ra, rb) = (&rm[x][a * W..a * W + W], &rm[x][bb * W..bb * W + W]);
                    let [q0, q1, q2] = &mut q[x];
                    for c in 0..W {
                        let lt_d = if sa[c] < s_h { ra[c] } else { 0.0 } + if sb[c] < s_h { rb[c] } else { 0.0 };
                        let le_d = if sa[c] <= s_h { ra[c] } else { 0.0 } + if sb[c] <= s_h { rb[c] } else { 0.0 };
                        q0[c] = lt.gc[x][c] - lt_d;
                        q1[c] = st.gc[x][c] - le_d;
                        q2[c] = all.gc[x][c] - ra[c] - rb[c];
                    }
                    for qs in q[x].iter_mut() {
                        qs[a] = 0.0;
                        qs[bb] = 0.0;
                    }
                }
                let n = |s1: usize, s2: usize| -> f64 { sx[0][s1] * sx[1][s2] - dot(&q[0][s1], &q[1][s2]) + prod[s1.min(s2)] };
                let v = match folded {
                    None => {
                        let (ll, lq, ql, qq, aa) = (n(0, 0), n(0, 1), n(1, 0), n(1, 1), n(2, 2));
                        let both = qq - lq - ql + ll;
                        let one = qq - ll - both;
                        pay.win * ll + pay.tie2 * one + pay.tie3 * both + pay.lose * (aa - qq)
                    }
                    Some(_) => {
                        let (la, qa_, aa) = (n(0, 2), n(1, 2), n(2, 2));
                        pay.win * la + pay.tie2 * (qa_ - la) + pay.lose * (aa - qa_)
                    }
                };
                out[h as usize] = v as f32;
            }
        }
        out
    }

    /// Install node locks (replacing earlier ones); returns the number of locked rows.
    pub fn set_locks(&mut self, locks: &[Lock3]) -> Result<usize, String> {
        let mut per_row: HashMap<usize, std::collections::BTreeMap<u32, Vec<f32>>> = HashMap::new();
        for l in locks {
            let n = self.tree.nodes.get(l.node).ok_or("lock: node out of range")?;
            let Kind3::Decision(p) = n.kind else { return Err("lock: not a decision node".into()) };
            let na = n.num_children as usize;
            let k = l.hands.len();
            if l.strategy.len() != na && l.strategy.len() != na * k {
                return Err(format!("lock: strategy has {} values, node has {na} actions", l.strategy.len()));
            }
            if l.hands.iter().any(|&h| h as usize >= self.hands[p as usize].len()) {
                return Err("lock: hand index out of range".into());
            }
            let lvl = n.street as usize - self.tree.start_street;
            let slots: Vec<u32> = match &l.slots {
                Some(s) => s.clone(),
                None => (0..self.level_slots[lvl] as u32).collect(),
            };
            for &slot in &slots {
                if slot as usize >= self.level_slots[lvl] {
                    return Err(format!("lock: slot {slot} out of range"));
                }
                let m = per_row.entry(self.row(l.node, slot).id).or_default();
                for (i, &h) in l.hands.iter().enumerate() {
                    let mut st: Vec<f32> = if l.strategy.len() == na { l.strategy.clone() } else { (0..na).map(|a| l.strategy[a * k + i]).collect() };
                    let sum: f32 = st.iter().sum();
                    if sum.is_nan() || sum <= 0.0 || st.iter().any(|&x| x < 0.0) {
                        return Err("lock: strategy must be non-negative with a positive sum".into());
                    }
                    st.iter_mut().for_each(|x| *x /= sum);
                    m.insert(h, st);
                }
            }
        }
        self.locks = per_row
            .into_iter()
            .map(|(id, m)| {
                let hands: Vec<u32> = m.keys().copied().collect();
                let na = m.values().next().map_or(0, Vec::len);
                let nk = hands.len();
                let mut strat = vec![0.0f32; na * nk];
                for (k, st) in m.values().enumerate() {
                    for (a, &x) in st.iter().enumerate() {
                        strat[a * nk + k] = x;
                    }
                }
                (id, LockRow3 { hands, strat })
            })
            .collect();
        Ok(self.locks.len())
    }

    /// Current or average strategy of a row, locked hands overwritten.
    pub(crate) fn strategy(&self, row: Row, average: bool) -> Vec<f32> {
        let mut s = vec![0.0f32; row.len()];
        if average {
            self.store.average_strategy(row, &mut s);
        } else {
            self.store.current_strategy(row, &mut s);
        }
        if let Some(l) = self.locks.get(&row.id) {
            let nk = l.hands.len();
            for (a, fr) in s.chunks_exact_mut(row.nh).enumerate() {
                for (k, &h) in l.hands.iter().enumerate() {
                    fr[h as usize] = l.strat[a * nk + k];
                }
            }
        }
        s
    }

    /// Average strategy `[action][hand]` at a decision node on the starting street.
    pub fn average_strategy(&self, node: usize) -> Vec<f32> {
        self.strategy(self.row(node, 0), true)
    }

    pub(crate) fn walk(&self, id: usize, ctx: Ctx, t: usize, reach: [&[f32]; 3], mode: Mode3, d: &Discount) -> Vec<f32> {
        let node = &self.tree.nodes[id];
        let nt = self.hands[t].len();
        let (j, k) = Self::others(t);
        if !node.is_active(t) {
            // the traverser folded: it loses what it put in, whatever happens next
            let n = self.n_all(t, &[reach[j], reach[k]], ctx.board);
            let c = node.contrib[t];
            return n.iter().map(|&x| (-c * x) as f32).collect();
        }
        if self.options.skip_zero_reach {
            let dead = [j, k].map(|q| reach[q].iter().all(|&x| x == 0.0));
            // One opponent not getting here makes every value 0, but while training the other one's
            // average strategy must still accumulate (its weight is its own reach): the absent seat's
            // deviations to here are measured against that average. So only terminals are cut then.
            let terminal = matches!(node.kind, Kind3::Fold(_) | Kind3::Showdown);
            if (dead[0] && dead[1]) || ((dead[0] || dead[1]) && (mode != Mode3::Cfr || terminal)) {
                return vec![0.0; nt];
            }
        }
        match node.kind {
            Kind3::Fold(w) => {
                debug_assert_eq!(w as usize, t);
                let pay = terminal_pay(&node.contrib, t, self.rake_rate, self.rake_cap);
                let n = self.n_all(t, &[reach[j], reach[k]], ctx.board);
                n.iter().map(|&x| (pay.win * x) as f32).collect()
            }
            Kind3::Showdown => {
                let pay = terminal_pay(&node.contrib, t, self.rake_rate, self.rake_cap);
                let folded = if !node.is_active(j) {
                    Some(0)
                } else if !node.is_active(k) {
                    Some(1)
                } else {
                    None
                };
                self.showdown(ctx.slot, t, &[reach[j], reach[k]], pay, folded)
            }
            Kind3::Chance if self.net.as_ref().is_some_and(|n| n.is_leaf(id)) => self.net_value(id, t).unwrap(),
            Kind3::Chance if self.dl.as_ref().is_some_and(|dl| dl.is_leaf(id)) => self.leaf(id, ctx, t, reach, mode, d),
            Kind3::Chance => {
                let child = node.first_child as usize;
                let results: Vec<Vec<f32>> = self
                    .river_cards
                    .par_iter()
                    .enumerate()
                    .filter(|(_, &c)| ctx.board & bit(c) == 0)
                    .map(|(slot, &c)| {
                        let mut rr: [Vec<f32>; 2] = [reach[j].to_vec(), reach[k].to_vec()];
                        for (x, &p) in [j, k].iter().enumerate() {
                            for (h, hole) in self.hands[p].iter().enumerate() {
                                if hole.mask() & bit(c) != 0 {
                                    rr[x][h] = 0.0;
                                }
                            }
                        }
                        let mut nr: [&[f32]; 3] = [&[], &[], &[]];
                        nr[j] = &rr[0];
                        nr[k] = &rr[1];
                        let nctx = self.deal(ctx, c, slot);
                        let mut v = self.walk(child, nctx, t, nr, mode, d);
                        for (h, hole) in self.hands[t].iter().enumerate() {
                            if hole.mask() & bit(c) != 0 {
                                v[h] = 0.0;
                            }
                        }
                        v
                    })
                    .collect();
                let mut out = vec![0.0f32; nt];
                for v in &results {
                    for (a, &b) in out.iter_mut().zip(v) {
                        *a += b;
                    }
                }
                let kdeal = 52 - ctx.board.count_ones() as i32 - 6;
                let inv = 1.0 / kdeal as f32;
                out.iter_mut().for_each(|x| *x *= inv);
                out
            }
            Kind3::Decision(p) => {
                let p = p as usize;
                let row = self.row(id, ctx.slot);
                if p == t {
                    let kids: Vec<usize> = node.children().collect();
                    let vals: Vec<Vec<f32>> = if self.par_node[id] {
                        kids.par_iter().map(|&c| self.walk(c, ctx, t, reach, mode, d)).collect()
                    } else {
                        kids.iter().map(|&c| self.walk(c, ctx, t, reach, mode, d)).collect()
                    };
                    let lock = self.locks.get(&row.id);
                    let mix = |strat: &[f32]| -> Vec<f32> {
                        let mut v = vec![0.0f32; nt];
                        for (s, cv) in strat.chunks_exact(nt).zip(&vals) {
                            for ((o, &s), &c) in v.iter_mut().zip(s).zip(cv) {
                                *o += s * c;
                            }
                        }
                        v
                    };
                    match mode {
                        Mode3::Cfr if lock.is_none() => self.store.value_and_update(row, &vals, d),
                        Mode3::Cfr => {
                            // unfused update: locked hands play their lock, the rest regret-match
                            let v = mix(&self.strategy(row, false));
                            self.store.update_regrets(row, &vals, &v, d);
                            v
                        }
                        Mode3::BestResponse => {
                            let mut v = vec![f32::NEG_INFINITY; nt];
                            for cv in &vals {
                                for (o, &x) in v.iter_mut().zip(cv) {
                                    *o = o.max(x);
                                }
                            }
                            // locked hands cannot deviate
                            if let Some(l) = lock {
                                let nk = l.hands.len();
                                for (k, &h) in l.hands.iter().enumerate() {
                                    v[h as usize] = vals.iter().enumerate().map(|(a, cv)| l.strat[a * nk + k] * cv[h as usize]).sum();
                                }
                            }
                            v
                        }
                        Mode3::Average => mix(&self.strategy(row, true)),
                    }
                } else {
                    let np = self.hands[p].len();
                    let strat = self.strategy(row, mode != Mode3::Cfr);
                    if mode == Mode3::Cfr {
                        // accumulate once per iteration: in the lowest other active seat's traversal
                        let acc = (0..3).find(|&q| q != p && node.is_active(q)).unwrap();
                        if acc == t {
                            self.store.accumulate(row, &strat, reach[p], d);
                        }
                    }
                    let child = |(c, s): (usize, &[f32])| -> Vec<f32> {
                        let r: Vec<f32> = reach[p].iter().zip(s).map(|(&o, &s)| o * s).collect();
                        let mut nr = reach;
                        nr[p] = &r;
                        self.walk(c, ctx, t, nr, mode, d)
                    };
                    let vals: Vec<Vec<f32>> = if self.par_node[id] {
                        let kids: Vec<(usize, &[f32])> = node.children().zip(strat.chunks_exact(np)).collect();
                        kids.into_par_iter().map(child).collect()
                    } else {
                        node.children().zip(strat.chunks_exact(np)).map(child).collect()
                    };
                    let mut v = vec![0.0f32; nt];
                    for cv in &vals {
                        for (a, b) in v.iter_mut().zip(cv) {
                            *a += b;
                        }
                    }
                    v
                }
            }
        }
    }

    /// Context after dealing the `i`-th undealt card `c`: first-level slot i, second-level slot
    /// (first card) x n + i.
    pub(crate) fn deal(&self, ctx: Ctx, c: Card, i: usize) -> Ctx {
        let slot = if ctx.level == 0 { i as u32 } else { ctx.slot * self.river_cards.len() as u32 + i as u32 };
        Ctx { board: ctx.board | bit(c), level: ctx.level + 1, slot }
    }

    pub(crate) fn root_ctx(&self) -> Ctx {
        Ctx { board: self.start_mask(), level: 0, slot: 0 }
    }

    fn root_reach(&self) -> [&[f32]; 3] {
        [&self.weights[0], &self.weights[1], &self.weights[2]]
    }

    /// One iteration: alternating updates for seats 0, 1, 2.
    pub fn iterate(&mut self) {
        self.iteration += 1;
        let d = self.options.algorithm.discount(self.iteration);
        for t in 0..3 {
            self.walk(0, self.root_ctx(), t, self.root_reach(), Mode3::Cfr, &d);
        }
    }

    /// Root counterfactual values per hand of `player` (average strategies, or best response).
    pub fn root_values(&self, player: usize, best_response: bool) -> Vec<f32> {
        let mode = if best_response { Mode3::BestResponse } else { Mode3::Average };
        let d = self.options.algorithm.discount(1);
        self.walk(0, self.root_ctx(), player, self.root_reach(), mode, &d)
    }

    fn total(&self, p: usize, vals: &[f32]) -> f64 {
        let s: f64 = self.weights[p].iter().zip(vals).map(|(&w, &v)| w as f64 * v as f64).sum();
        s / self.normalizer
    }

    /// Per-player EV and best-response value, chips per hand (contributions count a third of the
    /// starting pot, so EVs sum to minus the expected rake).
    pub fn report(&self) -> Report3 {
        let ev: [f64; 3] = std::array::from_fn(|p| self.total(p, &self.root_values(p, false)));
        let br: [f64; 3] = std::array::from_fn(|p| self.total(p, &self.root_values(p, true)));
        Report3 { ev, br }
    }

    /// Per-hand EV of `player` at the root in the pot-share convention (expected chips won from the
    /// pot minus own chips put in on this street and later; a third of the starting pot added back).
    pub fn root_hand_evs(&self, player: usize) -> Vec<f64> {
        let v = self.root_values(player, false);
        let (j, k) = Self::others(player);
        let n = self.n_all(player, &[&self.weights[j], &self.weights[k]], self.start_mask());
        let third = self.starting_pot / 3.0;
        // below this share of the opponents' joint reach, inclusion-exclusion and f32 rounding dominate
        let floor = 1e-6 * [j, k].iter().map(|&o| self.weights[o].iter().map(|&x| x as f64).sum::<f64>()).product::<f64>();
        v.iter().zip(n).map(|(&v, n)| if n > floor { v as f64 / n + third } else { f64::NAN }).collect()
    }

    /// At each node of `nodes` (starting-street decision nodes): per-action EVs `[action][hand]` and the
    /// strategy-weighted EV `[hand]` of the acting seat, pot-share convention as `root_hand_evs`, average
    /// strategies (flop spots: the net's game). NaN where the other seats' compatible joint reach is under
    /// 1e-4 of their joint reach at the node.
    pub fn node_action_evs(&self, nodes: &std::collections::HashSet<usize>) -> std::collections::HashMap<usize, (Vec<Vec<f64>>, Vec<f64>)> {
        let d = self.options.algorithm.discount(1);
        let mut out = std::collections::HashMap::new();
        for t in 0..3 {
            self.ev_walk(0, self.root_ctx(), t, self.root_reach(), nodes, &d, &mut out);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn ev_walk(&self, id: usize, ctx: Ctx, t: usize, reach: [&[f32]; 3], nodes: &std::collections::HashSet<usize>, d: &Discount, out: &mut std::collections::HashMap<usize, (Vec<Vec<f64>>, Vec<f64>)>) -> Vec<f32> {
        let node = &self.tree.nodes[id];
        let Kind3::Decision(p) = node.kind else { return self.walk(id, ctx, t, reach, Mode3::Average, d) };
        if !nodes.contains(&id) || !node.is_active(t) {
            return self.walk(id, ctx, t, reach, Mode3::Average, d);
        }
        let p = p as usize;
        let nt = self.hands[t].len();
        let strat = self.strategy(self.row(id, ctx.slot), true);
        let mut v = vec![0.0f32; nt];
        if p == t {
            let vals: Vec<Vec<f32>> = node.children().map(|c| self.ev_walk(c, ctx, t, reach, nodes, d, out)).collect();
            for (s, cv) in strat.chunks_exact(nt).zip(&vals) {
                for ((o, &s), &c) in v.iter_mut().zip(s).zip(cv) {
                    *o += s * c;
                }
            }
            let (j, k) = Self::others(t);
            let n = self.n_all(t, &[reach[j], reach[k]], ctx.board);
            let floor = 1e-4 * [j, k].iter().map(|&o| reach[o].iter().map(|&x| x as f64).sum::<f64>()).product::<f64>();
            let third = self.starting_pot / 3.0;
            let ev = |x: &[f32]| -> Vec<f64> { x.iter().zip(&n).map(|(&x, &n)| if floor > 0.0 && n > floor { x as f64 / n + third } else { f64::NAN }).collect() };
            out.insert(id, (vals.iter().map(|cv| ev(cv)).collect(), ev(&v)));
        } else {
            let np = self.hands[p].len();
            for (c, s) in node.children().zip(strat.chunks_exact(np)) {
                let r: Vec<f32> = reach[p].iter().zip(s).map(|(&o, &s)| o * s).collect();
                let mut nr = reach;
                nr[p] = &r;
                for (a, b) in v.iter_mut().zip(self.ev_walk(c, ctx, t, nr, nodes, d, out)) {
                    *a += b;
                }
            }
        }
        v
    }

    /// Every seat's reach (range weight x its own average-strategy probabilities, seat hand order) at each
    /// node of `nodes` (starting-street decision nodes).
    pub fn node_reaches(&self, nodes: &std::collections::HashSet<usize>) -> std::collections::HashMap<usize, [Vec<f32>; 3]> {
        let mut out = std::collections::HashMap::new();
        self.reach_walk(0, self.weights.clone(), nodes, &mut out);
        out
    }

    fn reach_walk(&self, id: usize, r: [Vec<f32>; 3], nodes: &std::collections::HashSet<usize>, out: &mut std::collections::HashMap<usize, [Vec<f32>; 3]>) {
        let node = &self.tree.nodes[id];
        let Kind3::Decision(p) = node.kind else { return };
        if !nodes.contains(&id) {
            return;
        }
        let p = p as usize;
        let strat = self.average_strategy(id);
        for (c, s) in node.children().zip(strat.chunks_exact(self.hands[p].len())) {
            let mut nr = r.clone();
            nr[p] = r[p].iter().zip(s).map(|(&a, &b)| a * b).collect();
            self.reach_walk(c, nr, nodes, out);
        }
        out.insert(id, r);
    }

    /// Kernel timings (seconds per call) on final slot 0 with the range weights as reaches:
    /// (3-way showdown, 2-way showdown with a folded blocker, N_all).
    pub fn kernel_bench(&self, reps: usize) -> (f64, f64, f64) {
        let pay = Pay { win: 3.0, tie2: 1.0, tie3: 0.5, lose: -1.0 };
        let r = [&self.weights[1][..], &self.weights[2][..]];
        let mask = self.boards[0].mask;
        let time = |f: &dyn Fn()| {
            let t = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            t.elapsed().as_secs_f64() / reps as f64
        };
        let a = time(&|| {
            std::hint::black_box(self.showdown(0, 0, &r, pay, None));
        });
        let b = time(&|| {
            std::hint::black_box(self.showdown(0, 0, &r, pay, Some(1)));
        });
        let c = time(&|| {
            std::hint::black_box(self.n_all(0, &r, mask));
        });
        (a, b, c)
    }

    pub fn actions(&self, node: usize) -> &[Action] {
        &self.tree.nodes[node].actions
    }
}

fn build_board(mask: CardSet, combo_cards: &[[u8; 2]]) -> Board3 {
    let bh = (0..52u8).filter(|&c| mask & bit(c) != 0).fold(Hand::EMPTY, |h, c| h.add_card(c));
    let mut strength = vec![0u16; NC];
    let mut live: Vec<(u16, u16)> = Vec::new();
    for (u, cc) in combo_cards.iter().enumerate() {
        if mask & (bit(cc[0]) | bit(cc[1])) != 0 {
            continue;
        }
        let s = bh.add_card(cc[0]).add_card(cc[1]).eval7();
        strength[u] = s;
        live.push((s, u as u16));
    }
    live.sort_unstable();
    let order: Vec<u16> = live.iter().map(|x| x.1).collect();
    let mut groups = vec![0u32];
    for i in 1..live.len() {
        if live[i].0 != live[i - 1].0 {
            groups.push(i as u32);
        }
    }
    groups.push(live.len() as u32);
    let mut str_mat = vec![0.0f64; 52 * W];
    for &u in &order {
        let [x, y] = combo_cards[u as usize];
        let v = strength[u as usize] as f64;
        str_mat[x as usize * W + y as usize] = v;
        str_mat[y as usize * W + x as usize] = v;
    }
    Board3 { mask, strength, order, groups, str_mat }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::parse_cards;
    use crate::river::parse_sizes;
    use crate::tree3::Sizes3;

    fn tcfg(start: usize, pot: i64, stack: i64, bet: &str, raise: &str, cap: Option<u32>) -> Tree3Config {
        let s = Sizes3::same(parse_sizes(bet, false).unwrap(), parse_sizes(raise, true).unwrap());
        Tree3Config {
            start_street: start,
            starting_pot: pot,
            effective_stack: stack,
            streets: [s.clone(), s.clone(), s],
            add_allin_threshold: 0.0,
            force_allin_threshold: 0.0,
            max_raises: [cap; 3],
            folded: 0,
        }
    }

    fn game(board: &str, r: [&str; 3], cfg: Tree3Config, rake: (f64, f64)) -> Game3 {
        let board = parse_cards(board).unwrap();
        let ranges: Vec<Range> = r.iter().map(|s| Range::parse(s).unwrap()).collect();
        Game3::new(Spec3 { board: &board, ranges: [&ranges[0], &ranges[1], &ranges[2]], tree: cfg, rake_rate: rake.0, rake_cap: rake.1, options: Options3::default() }).unwrap()
    }

    fn strength(g: &Game3, b: &Board3, p: usize, h: usize) -> u16 {
        b.strength[g.combo_of[p][h] as usize]
    }

    /// Naive O(n^3) showdown value for traverser t.
    fn brute(g: &Game3, slot: u32, t: usize, reach: &[Vec<f32>; 3], pay: Pay, folded: Option<usize>) -> Vec<f64> {
        let b = &g.boards[slot as usize];
        let (j, k) = Game3::others(t);
        let mut out = vec![0.0; g.hands[t].len()];
        for (h, hh) in g.hands[t].iter().enumerate() {
            if hh.mask() & b.mask != 0 {
                continue;
            }
            let sh = strength(g, b, t, h);
            for (x, hx) in g.hands[j].iter().enumerate() {
                if hx.mask() & (hh.mask() | b.mask) != 0 {
                    continue;
                }
                for (y, hy) in g.hands[k].iter().enumerate() {
                    if hy.mask() & (hh.mask() | hx.mask() | b.mask) != 0 {
                        continue;
                    }
                    let w = reach[j][x] as f64 * reach[k][y] as f64;
                    let (sx, sy) = (strength(g, b, j, x), strength(g, b, k, y));
                    let opp: Vec<u16> = match folded {
                        None => vec![sx, sy],
                        Some(0) => vec![sy],
                        _ => vec![sx],
                    };
                    let best = *opp.iter().max().unwrap();
                    let v = if best > sh {
                        pay.lose
                    } else if best < sh {
                        pay.win
                    } else {
                        match opp.iter().filter(|&&s| s == sh).count() {
                            1 => pay.tie2,
                            _ => pay.tie3,
                        }
                    };
                    out[h] += w * v;
                }
            }
        }
        out
    }

    fn rand_reach(g: &Game3, seed: u64) -> [Vec<f32>; 3] {
        let mut s = seed;
        std::array::from_fn(|p| {
            g.hands[p]
                .iter()
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let x = (s >> 33) as f32 / (1u64 << 31) as f32;
                    if x < 0.15 {
                        0.0
                    } else {
                        x
                    }
                })
                .collect()
        })
    }

    #[test]
    fn kernels_match_bruteforce() {
        // paired board with many ties (board plays), overlapping ranges, blockers
        for board in ["Ks Kd 7h 7c 2s", "Ah Kh Qh 4c 4d", "9c 8c 7d 2h 2c"] {
            let g = game(board, ["22+,A2s+,K9o+,QTs+,J9s+,T8s+", "33+,A5+,KQ,QJ,JT,T9s,98s", "44+,A9+,K7s+,Q9s+,J9s+,T9,87s,76s,65s"], tcfg(RIVER, 300, 1000, "50%", "", Some(0)), (0.0, 0.0));
            let reach = rand_reach(&g, 7);
            let pay = Pay { win: 7.0, tie2: 2.0, tie3: 0.5, lose: -3.0 };
            for t in 0..3 {
                let (j, k) = Game3::others(t);
                for folded in [None, Some(0), Some(1)] {
                    let fast = g.showdown(0, t, &[&reach[j], &reach[k]], pay, folded);
                    let slow = brute(&g, 0, t, &reach, pay, folded);
                    for (h, (&a, &b)) in fast.iter().zip(&slow).enumerate() {
                        assert!((a as f64 - b).abs() <= 1e-4 * b.abs().max(1.0), "{board} t{t} {folded:?} h{h}: {a} vs {b}");
                    }
                }
                let pay1 = Pay { win: 1.0, tie2: 1.0, tie3: 1.0, lose: 1.0 };
                let all = g.n_all(t, &[&reach[j], &reach[k]], g.boards[0].mask);
                let slow = brute(&g, 0, t, &reach, pay1, None);
                for (&a, &b) in all.iter().zip(&slow) {
                    assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0));
                }
            }
        }
    }

    #[test]
    fn terminal_pay_returns_uncalled_chips_and_rakes() {
        // SB bet 150 into 300, both fold: SB gets back 150, wins 300 minus rake
        let p = terminal_pay(&[250.0, 100.0, 100.0], 0, 0.05, 30.0);
        assert!((p.win - (300.0 - 15.0 - 100.0)).abs() < 1e-9);
        let p = terminal_pay(&[850.0; 3], 1, 0.05, 30.0);
        assert!((p.win - (2550.0 - 30.0 - 850.0)).abs() < 1e-9);
        assert!((p.tie3 - ((2550.0 - 30.0) / 3.0 - 850.0)).abs() < 1e-9);
        assert_eq!(p.lose, -850.0);
    }

    /// Lock seat 2 to check, or fold when facing a bet, at every node.
    fn lock_btn_check_fold(g: &mut Game3) {
        let mut locks = Vec::new();
        for (id, n) in g.tree.nodes.iter().enumerate() {
            if n.kind == Kind3::Decision(2) {
                let nh = g.hands[2].len();
                let na = n.num_children as usize;
                let mut s = vec![0.0f32; na];
                s[n.actions.iter().position(|&a| a == Action::Check || a == Action::Fold).unwrap()] = 1.0;
                locks.push(Lock3 { node: id, slots: None, hands: (0..nh as u32).collect(), strategy: s });
            }
        }
        g.set_locks(&locks).unwrap();
    }

    /// Pairs (heads-up node, 3-way node) of SB/BB decisions, following BTN's locked check/fold.
    fn pair_nodes(hu: &crate::tree::ActionTree, t3: &Tree3, a: usize, b: usize, out: &mut Vec<(usize, usize)>) {
        let n3 = &t3.nodes[b];
        match n3.kind {
            Kind3::Decision(2) => {
                let k = n3.actions.iter().position(|&x| x == Action::Check || x == Action::Fold).unwrap();
                pair_nodes(hu, t3, a, n3.first_child as usize + k, out);
            }
            Kind3::Decision(_) => {
                let nh = &hu.nodes[a];
                assert_eq!(nh.actions, n3.actions, "trees diverge");
                out.push((a, b));
                for (ca, cb) in nh.children().zip(n3.children()) {
                    pair_nodes(hu, t3, ca, cb, out);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn folded_third_player_reduces_to_heads_up() {
        use crate::postflop::{Options, PostflopGame, Spec};
        use crate::tree::{StreetSizes, TreeConfig};
        // BTN holds one combo that loses to everything and shares no card with the other ranges,
        // and is locked to check/fold: the spot is the heads-up spot with BTN's third as dead money
        let board = "As Kd Qh 7c 2c";
        let (r0, r1, r2) = ("TT+,AJ+,KQ,KJs", "99+,AT+,KJ+,QJs", "4h3d");
        let (pot, stack, rake) = (300, 1000, (0.05, 20.0));
        // the same with BTN folded before the river (no BTN nodes at all)
        for folded in [false, true] {
            let mut cfg = tcfg(RIVER, pot, stack, "50%", "100%", Some(1));
            cfg.folded = if folded { 4 } else { 0 };
            let mut g3 = game(board, [r0, r1, r2], cfg, rake);
            if !folded {
                lock_btn_check_fold(&mut g3);
            }
            let b = parse_cards(board).unwrap();
            let (q0, q1) = (Range::parse(r0).unwrap(), Range::parse(r1).unwrap());
            let sz = || StreetSizes { bet: [parse_sizes("50%", false).unwrap(), parse_sizes("50%", false).unwrap()], raise: [parse_sizes("100%", true).unwrap(), parse_sizes("100%", true).unwrap()], donk: None };
            let tree = TreeConfig { start_street: RIVER, starting_pot: pot, effective_stack: stack, streets: [sz(), sz(), sz()], add_allin_threshold: 0.0, force_allin_threshold: 0.0, max_raises: [Some(1); 3] };
            let mut hu = PostflopGame::new(Spec { board: &b, ranges: [&q0, &q1], symmetric_extra: &[], tree, rake_rate: rake.0, rake_cap: rake.1, options: Options { isomorphism: false, ..Options::default() } }).unwrap();
            assert_eq!(hu.hands[0], g3.hands[0]);
            assert_eq!(hu.hands[1], g3.hands[1]);
            let mut pairs = Vec::new();
            pair_nodes(&hu.tree, &g3.tree, 0, 0, &mut pairs);
            assert_eq!(pairs.len(), 6);
            // same dynamics: identical up to float rounding while it is small (the 3-way kernel sums
            // in f64, heads-up in f32; indifferent hands amplify the difference later)
            let gap = |hu: &PostflopGame, g3: &Game3| -> f32 {
                let mut worst = 0.0f32;
                for &(a, b) in &pairs {
                    for (x, y) in hu.first_street_strategy(a).iter().zip(&g3.average_strategy(b)) {
                        worst = worst.max((x - y).abs());
                    }
                }
                worst
            };
            for i in 1..=200 {
                hu.iterate();
                g3.iterate();
                if i == 10 {
                    let w = gap(&hu, &g3);
                    assert!(w < 1e-3, "strategy gap {w} at iteration 10");
                }
            }
            let w = gap(&hu, &g3);
            assert!(w < 0.05, "strategy gap {w} at iteration 200");
            for p in 0..2 {
                let (e2, e3) = (hu.root_hand_evs(p), g3.root_hand_evs(p));
                for (h, (x, y)) in e2.iter().zip(&e3).enumerate() {
                    // per-hand EVs of mixing hands move with the strategy: 0.5% of the pot
                    assert!((x - y).abs() < 1.5, "seat {p} hand {h}: {x} vs {y}");
                }
            }
            // BTN loses exactly its third of the pot; nobody else can gain by deviating more than
            // the heads-up exploitability allows
            let rep = g3.report();
            let (hu_expl, hu_ev) = hu.exploitability();
            eprintln!("3-way {rep:?} gains {:?}; heads-up expl {hu_expl} ev {hu_ev:?}", [rep.gain(0), rep.gain(1), rep.gain(2)]);
            assert!((rep.ev[2] + pot as f64 / 3.0).abs() < 1e-3, "{:?}", rep);
            let shift = pot as f64 / 2.0 - pot as f64 / 3.0;
            for p in 0..2 {
                assert!((rep.ev[p] - (hu_ev[p] + shift)).abs() < 0.05, "{:?} {:?}", rep, hu_ev);
            }
            assert!((rep.gain(0) + rep.gain(1)) / 2.0 - hu_expl < 0.05, "{:?} {hu_expl}", rep);
        }
    }

    /// Naive evaluator: per traverser hand, enumerate opponent hand pairs and walk the tree with
    /// explicit strategies (dealing every river card at chance nodes); best response or average for
    /// the traverser.
    fn naive(g: &Game3, t: usize, br: bool) -> Vec<f64> {
        let (j, k) = Game3::others(t);
        #[allow(clippy::too_many_arguments)]
        fn rec(g: &Game3, cache: &HashMap<usize, Vec<f32>>, id: usize, t: usize, h: usize, pairs: &[(usize, usize, f64)], br: bool, mask: CardSet, slot: u32) -> f64 {
            let n = &g.tree.nodes[id];
            let (j, k) = Game3::others(t);
            if !n.is_active(t) {
                return -n.contrib[t] * pairs.iter().map(|p| p.2).sum::<f64>();
            }
            match n.kind {
                Kind3::Decision(p) => {
                    let p = p as usize;
                    let s = &cache[&g.row(id, slot).id];
                    let np = g.hands[p].len();
                    let kids: Vec<usize> = n.children().collect();
                    if p == t {
                        let vals: Vec<f64> = kids.iter().map(|&c| rec(g, cache, c, t, h, pairs, br, mask, slot)).collect();
                        if br {
                            vals.into_iter().fold(f64::MIN, f64::max)
                        } else {
                            vals.iter().enumerate().map(|(a, v)| s[a * np + h] as f64 * v).sum()
                        }
                    } else {
                        kids.iter()
                            .enumerate()
                            .map(|(a, &c)| {
                                let np2: Vec<(usize, usize, f64)> = pairs
                                    .iter()
                                    .map(|&(x, y, w)| {
                                        let hp = if p == j { x } else { y };
                                        (x, y, w * s[a * np + hp] as f64)
                                    })
                                    .collect();
                                rec(g, cache, c, t, h, &np2, br, mask, slot)
                            })
                            .sum()
                    }
                }
                Kind3::Chance => {
                    let child = n.first_child as usize;
                    let mut tot = 0.0;
                    for (slot2, &c) in g.river_cards.iter().enumerate() {
                        if mask & bit(c) != 0 || g.hands[t][h].mask() & bit(c) != 0 {
                            continue;
                        }
                        let p2: Vec<(usize, usize, f64)> =
                            pairs.iter().copied().filter(|&(x, y, _)| (g.hands[j][x].mask() | g.hands[k][y].mask()) & bit(c) == 0).collect();
                        let level = (mask.count_ones() as usize - g.board.len()) as u8;
                        let next = g.deal(Ctx { board: mask, level, slot }, c, slot2);
                        tot += rec(g, cache, child, t, h, &p2, br, mask | bit(c), next.slot);
                    }
                    tot / (52 - mask.count_ones() as i32 - 6) as f64
                }
                Kind3::Fold(_) => {
                    let pay = terminal_pay(&n.contrib, t, g.rake_rate, g.rake_cap);
                    pay.win * pairs.iter().map(|p| p.2).sum::<f64>()
                }
                Kind3::Showdown => {
                    let b = &g.boards[g.board_of_slot[slot as usize] as usize];
                    assert_eq!(b.mask, mask);
                    let pay = terminal_pay(&n.contrib, t, g.rake_rate, g.rake_cap);
                    let sh = strength(g, b, t, h);
                    pairs
                        .iter()
                        .map(|&(x, y, w)| {
                            let mut opp = vec![];
                            if n.is_active(j) {
                                opp.push(strength(g, b, j, x));
                            }
                            if n.is_active(k) {
                                opp.push(strength(g, b, k, y));
                            }
                            let best = *opp.iter().max().unwrap();
                            let v = if best > sh {
                                pay.lose
                            } else if best < sh {
                                pay.win
                            } else if opp.iter().filter(|&&s| s == sh).count() == 1 {
                                pay.tie2
                            } else {
                                pay.tie3
                            };
                            w * v
                        })
                        .sum()
                }
            }
        }
        let bm = g.start_mask();
        let mut cache = HashMap::new();
        for (id, n) in g.tree.nodes.iter().enumerate() {
            if matches!(n.kind, Kind3::Decision(_)) {
                for slot in 0..g.level_slots[n.street as usize - g.tree.start_street] {
                    let row = g.row(id, slot as u32);
                    cache.insert(row.id, g.strategy(row, true));
                }
            }
        }
        (0..g.hands[t].len())
            .map(|h| {
                let hm = g.hands[t][h].mask();
                let mut pairs = vec![];
                for x in 0..g.hands[j].len() {
                    for y in 0..g.hands[k].len() {
                        let (mx, my) = (g.hands[j][x].mask(), g.hands[k][y].mask());
                        if (hm & mx) | (hm & my) | (mx & my) | ((hm | mx | my) & bm) == 0 {
                            pairs.push((x, y, g.weights[j][x] as f64 * g.weights[k][y] as f64));
                        }
                    }
                }
                rec(g, &cache, 0, t, h, &pairs, br, bm, 0)
            })
            .collect()
    }

    #[test]
    fn best_response_and_ev_match_naive_evaluator() {
        let mut g = game("Td 9d 4s 4c 2h", ["99+,AT+,KQ,JTs,T8s:0.5", "77+,AJ+,KJ+,98s,65s", "TT+,AQ+,QJs:0.7,T9s,76s"], tcfg(RIVER, 300, 900, "66%", "100%", Some(1)), (0.05, 25.0));
        for _ in 0..30 {
            g.iterate();
        }
        for t in 0..3 {
            for br in [false, true] {
                let fast = g.root_values(t, br);
                let slow = naive(&g, t, br);
                for (h, (&a, &b)) in fast.iter().zip(&slow).enumerate() {
                    assert!((a as f64 - b).abs() <= 2e-3 * b.abs().max(10.0), "seat {t} br {br} hand {h}: {a} vs {b}");
                }
            }
        }
        let rep = g.report();
        for p in 0..3 {
            assert!(rep.gain(p) >= -1e-6);
        }
    }

    #[test]
    fn three_way_river_converges() {
        let mut g = game("Td 9d 4s 4c 2h", ["99+,AT+,KQ,JTs,T8s:0.5,A5s", "77+,AJ+,KJ+,98s,65s,QTs", "TT+,AQ+,QJs:0.7,T9s,76s,KTs"], tcfg(RIVER, 300, 900, "66%", "100%", Some(1)), (0.0, 0.0));
        let mut last = f64::MAX;
        for i in 1..=400 {
            g.iterate();
            if i % 100 == 0 {
                let rep = g.report();
                last = rep.max_gain() / 300.0 * 100.0;
                let sum: f64 = rep.ev.iter().sum();
                assert!(sum.abs() < 1e-2, "no rake: EVs sum to 0, got {sum}");
            }
        }
        assert!(last < 0.5, "max gain {last}% pot");
    }

    #[test]
    fn suit_permutation_permutes_the_answer() {
        use crate::postflop::swap_card;
        let (board, r) = ("Td 9d 4s 4c 2h", ["99+,AT+,KQ,JTs,T8s:0.5", "77+,AJ+,KJ+,98s,65s", "TT+,AQ+,QJs:0.7,T9s,76s"]);
        let cfg = || tcfg(RIVER, 300, 900, "66%", "100%", Some(1));
        let mut g = game(board, r, cfg(), (0.05, 25.0));
        // swap diamonds and spades everywhere
        let tau = (1u8, 3u8);
        let sw = |h: Hole| Hole::new(swap_card(h.0, tau), swap_card(h.1, tau));
        let b2: Vec<Card> = parse_cards(board).unwrap().into_iter().map(|c| swap_card(c, tau)).collect();
        let ranges: Vec<Range> = r
            .iter()
            .map(|s| {
                let src = Range::parse(s).unwrap();
                let mut out = Range::default();
                for (h, w) in src.combos() {
                    out.set(sw(h), w);
                }
                out
            })
            .collect();
        let mut g2 = Game3::new(Spec3 { board: &b2, ranges: [&ranges[0], &ranges[1], &ranges[2]], tree: cfg(), rake_rate: 0.05, rake_cap: 25.0, options: Options3::default() }).unwrap();
        for _ in 0..20 {
            g.iterate();
            g2.iterate();
        }
        for p in 0..3 {
            let (e1, e2) = (g.root_hand_evs(p), g2.root_hand_evs(p));
            for (h, &hole) in g.hands[p].iter().enumerate() {
                let h2 = g2.hands[p].iter().position(|&x| x == sw(hole)).unwrap();
                assert!((e1[h] - e2[h2]).abs() < 1e-2, "seat {p} {hole}: {} vs {}", e1[h], e2[h2]);
            }
        }
        let (a, b) = (g.report(), g2.report());
        for p in 0..3 {
            assert!((a.ev[p] - b.ev[p]).abs() < 1e-3 && (a.br[p] - b.br[p]).abs() < 1e-3);
        }
    }

    #[test]
    fn turn_values_match_naive_evaluator() {
        // small ranges, shallow stack so some lines go all-in on the turn and run out the river
        let mut g = game("Td 9d 4s 2h", ["TT+,AKs,ATs,KQs", "99+,AJs+,98s", "JJ+,AQs+,T9s,76s"], tcfg(TURN, 300, 600, "66%", "a", Some(1)), (0.05, 25.0));
        assert!(g.tree.nodes.iter().any(|n| n.kind == Kind3::Chance && g.tree.nodes[n.first_child as usize].kind == Kind3::Showdown));
        for _ in 0..8 {
            g.iterate();
        }
        for t in 0..3 {
            for br in [false, true] {
                let fast = g.root_values(t, br);
                let slow = naive(&g, t, br);
                for (h, (&a, &b)) in fast.iter().zip(&slow).enumerate() {
                    assert!((a as f64 - b).abs() <= 2e-3 * b.abs().max(10.0), "seat {t} br {br} hand {h}: {a} vs {b}");
                }
            }
        }
        let rep = g.report();
        for p in 0..3 {
            assert!(rep.gain(p) >= -1e-6, "{rep:?}");
        }
    }

    /// Flop start: two dealt cards, all runouts exact. Tiny ranges (the naive evaluator walks 2,352 runouts).
    #[test]
    fn flop_values_match_naive_evaluator() {
        let mut g = game("Td 9d 4s", ["AsKs,QcQh", "JhJc,8s7s", "AcAh,Kc9c"], tcfg(FLOP, 300, 450, "66%", "a", Some(1)), (0.05, 25.0));
        assert_eq!(g.level_slots, [1, 49, 2401]);
        for _ in 0..6 {
            g.iterate();
        }
        for t in 0..3 {
            for br in [false, true] {
                let fast = g.root_values(t, br);
                let slow = naive(&g, t, br);
                for (h, (&a, &b)) in fast.iter().zip(&slow).enumerate() {
                    assert!((a as f64 - b).abs() <= 2e-3 * b.abs().max(10.0), "seat {t} br {br} hand {h}: {a} vs {b}");
                }
            }
        }
        let rep = g.report();
        assert!((0..3).all(|p| rep.gain(p) >= -1e-6), "{rep:?}");
    }

    /// A seat that never reaches a subtree must not stop the others' averages there (the pilot spot
    /// Ah4dAdAs stalled at 0.30% pot).
    #[test]
    fn zero_reach_skipping_does_not_change_convergence() {
        let (board, r) = ("Ah Ad As 4d 9c", ["66,55,JTs,87s,KQs", "77,KQs,JTs,87s,55,66,QJs", "AcKh,AcQd,AcJd,AcTs,QJs,76s"]);
        let solve = |skip: bool| {
            let mut g = game(board, r, tcfg(RIVER, 1000, 4000, "66%", "100%", Some(1)), (0.0, 0.0));
            g.options.skip_zero_reach = skip;
            for _ in 0..300 {
                g.iterate();
            }
            g.report().max_gain() / g.starting_pot * 100.0
        };
        let (a, b) = (solve(true), solve(false));
        // the old rule (stop when either opponent is absent) gave 0.0096% against 0.0075%
        assert!((a - b).abs() < 0.02 * b, "skip {a}% vs no skip {b}%");
    }

    /// Three-player Kuhn poker (Szafron, Gibson, Sturtevant, AAMAS 2013, Tables 2 and 3) as a river
    /// spot: four disjoint combos of distinct strength are the four cards (blocking = no card dealt
    /// twice), pot 3 = antes, stack 1 = the one bet. In their equilibrium family, with kappa = 1/24 and
    /// beta = max(b11, b21) <= 1/4 (BB's bets with the two lowest cards after SB checks):
    /// u = kappa * (-(1/2 + beta), -1/2, 1 + beta) and the SB never bets first.
    #[test]
    fn three_player_kuhn_reaches_the_known_equilibrium_family() {
        let r = "TcTd,QcQd,KcKd,AcAd";
        for algorithm in [Algorithm::DCFR, Algorithm::CfrPlus, Algorithm::Cfr] {
            let mut g = game("2c 3d 7h 8s Jd", [r, r, r], tcfg(RIVER, 3, 1, "100%", "100%", Some(1)), (0.0, 0.0));
            g.options.algorithm = algorithm;
            assert_eq!(g.tree.nodes.iter().filter(|n| matches!(n.kind, Kind3::Decision(_))).count(), 12);
            for _ in 0..5_000 {
                g.iterate();
            }
            let rep = g.report();
            let card = |p: usize, h: &str| g.hands[p].iter().position(|x| crate::cards::parse_cards(h).unwrap().iter().all(|&c| x.mask() & bit(c) != 0)).unwrap();
            let bb = g.tree.find("SB:Check").unwrap();
            let nh = g.num_hands(1);
            let sb_strat = g.average_strategy(0);
            let bb_strat = g.average_strategy(bb);
            let bet = |h: &str| bb_strat[nh + card(1, h)] as f64;
            let (b11, b21) = (bet("TcTd"), bet("QcQd"));
            let beta = b11.max(b21);
            let k = 1.0 / 24.0;
            eprintln!("{algorithm:?}: gain {:?}, ev {:?}, b11 {b11:.4} b21 {b21:.4}", [rep.gain(0), rep.gain(1), rep.gain(2)], rep.ev);
            assert!(rep.max_gain() < 1e-3, "{algorithm:?} max gain {}", rep.max_gain());
            assert!(beta < 0.25 + 0.01, "beta {beta}");
            for (u, want) in rep.ev.iter().zip([-k * (0.5 + beta), -k * 0.5, k * (1.0 + beta)]) {
                assert!((u - want).abs() < 1e-3, "{algorithm:?}: EV {u}, family says {want}");
            }
            for h in 0..4 {
                assert!(sb_strat[g.num_hands(0) + h] < 0.02, "SB bets first with card {h}");
            }
        }
    }
}
