//! Generic CFR core over a public game tree with per-hand vectors.
//!
//! The tree holds only public information (who acts, which actions, how much is in the pot).
//! Each player's private information is a "hand" index; every node stores per-hand data laid
//! out as `[action][hand]` so one pass over a node updates all hands at once. An information set
//! is (public node, hand), so this is exact for games where private hands never change during
//! the tree (river spots, Kuhn); chance nodes for turn/river cards come in M2.
//!
//! Algorithms: vanilla CFR, CFR+ (regret floor at 0, linear averaging) and DCFR (Brown &
//! Sandholm 2019, alpha 1.5 / beta 0 / gamma 2 by default), all with alternating updates.
//!
//! Values are "counterfactual": a terminal returns, for each traverser hand, the sum over
//! opponent hands of opponent reach x card-compatibility x payoff. Dividing a root sum by
//! `Game::normalizer` turns it into an expected value per deal.

use rayon::prelude::*;
use std::fmt;

/// A betting action. Amounts are the acting player's total chips on this street after acting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Fold,
    Check,
    Call,
    Bet(i64),
    Raise(i64),
    AllIn(i64),
}

impl fmt::Display for Action {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Action::Fold => write!(f, "Fold"),
            Action::Check => write!(f, "Check"),
            Action::Call => write!(f, "Call"),
            Action::Bet(a) => write!(f, "Bet {a}"),
            Action::Raise(a) => write!(f, "Raise {a}"),
            Action::AllIn(a) => write!(f, "AllIn {a}"),
        }
    }
}

/// End of the hand. `contrib[p]` = everything player p has put in, counting half the starting
/// pot as theirs, so payoffs are zero-sum without rake.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Terminal {
    pub folder: Option<usize>,
    pub contrib: [f64; 2],
}

impl Terminal {
    /// Net payoff to a player who (wins, loses, ties). Uncalled chips go back before rake.
    /// Same for both players: showdowns have equal contributions and a fold pays the matched part.
    pub fn payoffs(&self, rake_rate: f64, rake_cap: f64) -> (f64, f64, f64) {
        let matched = self.contrib[0].min(self.contrib[1]);
        let pot = 2.0 * matched;
        let rake = (pot * rake_rate).min(rake_cap.max(0.0)).max(0.0);
        (pot - rake - matched, -matched, (pot - rake) / 2.0 - matched)
    }
}

#[derive(Clone, Debug)]
pub enum NodeKind {
    Decision { player: usize },
    Terminal(Terminal),
}

/// One public node with its solver state.
#[derive(Clone, Debug)]
pub struct Node {
    pub kind: NodeKind,
    pub actions: Vec<Action>,
    pub children: Vec<Node>,
    /// cumulative regrets, `[action][hand]` of the acting player
    pub regret: Vec<f32>,
    /// cumulative (weighted) strategy, `[action][hand]`
    pub strat_sum: Vec<f32>,
    /// solve the children in parallel (set by `allocate` for big subtrees)
    pub par: bool,
}

impl Node {
    pub fn terminal(t: Terminal) -> Node {
        Node {
            kind: NodeKind::Terminal(t),
            actions: vec![],
            children: vec![],
            regret: vec![],
            strat_sum: vec![],
            par: false,
        }
    }

    pub fn decision(player: usize, actions: Vec<Action>, children: Vec<Node>) -> Node {
        assert_eq!(actions.len(), children.len());
        assert!(!actions.is_empty());
        Node {
            kind: NodeKind::Decision { player },
            actions,
            children,
            regret: vec![],
            strat_sum: vec![],
            par: false,
        }
    }

    pub fn player(&self) -> Option<usize> {
        match self.kind {
            NodeKind::Decision { player } => Some(player),
            NodeKind::Terminal(_) => None,
        }
    }

    pub fn count_nodes(&self) -> usize {
        1 + self.children.iter().map(Node::count_nodes).sum::<usize>()
    }

    /// Allocate per-hand buffers for the whole subtree. Returns the subtree's node count.
    pub fn allocate(&mut self, hands: [usize; 2]) -> usize {
        if let NodeKind::Decision { player } = self.kind {
            let n = self.actions.len() * hands[player];
            self.regret = vec![0.0; n];
            self.strat_sum = vec![0.0; n];
        }
        let size = 1 + self.children.iter_mut().map(|c| c.allocate(hands)).sum::<usize>();
        // Parallel children only pay off when there is real work below (rayon tasks cost ~us).
        self.par = self.children.len() > 1 && size * hands[0].max(hands[1]) >= PAR_MIN_WORK;
        size
    }

    /// Follow a path of action indices.
    pub fn at(&self, path: &[usize]) -> &Node {
        path.iter().fold(self, |n, &i| &n.children[i])
    }

    /// Current strategy (regret matching on the positive part of the regrets), `[action][hand]`.
    pub fn current_strategy(&self, out: &mut [f32]) {
        regret_match(&self.regret, self.actions.len(), out);
    }

    /// Average strategy, `[action][hand]`; uniform where a hand never reached this node.
    pub fn average_strategy(&self) -> Vec<f32> {
        let na = self.actions.len();
        let nh = self.strat_sum.len() / na;
        let mut out = vec![0.0; self.strat_sum.len()];
        for h in 0..nh {
            let total: f32 = (0..na).map(|a| self.strat_sum[a * nh + h]).sum();
            for a in 0..na {
                out[a * nh + h] = if total > 0.0 {
                    self.strat_sum[a * nh + h] / total
                } else {
                    1.0 / na as f32
                };
            }
        }
        out
    }
}

/// Subtree nodes x hands below which children run sequentially.
const PAR_MIN_WORK: usize = 16_384;

fn regret_match(regret: &[f32], na: usize, out: &mut [f32]) {
    let nh = regret.len() / na;
    let mut total = vec![0.0f32; nh];
    for (r, o) in regret.chunks_exact(nh).zip(out.chunks_exact_mut(nh)) {
        for ((t, o), &x) in total.iter_mut().zip(o.iter_mut()).zip(r) {
            let p = x.max(0.0);
            *o = p;
            *t += p;
        }
    }
    let uniform = 1.0 / na as f32;
    for t in total.iter_mut() {
        *t = if *t > 0.0 { 1.0 / *t } else { 0.0 };
    }
    for o in out.chunks_exact_mut(nh) {
        for (o, &inv) in o.iter_mut().zip(&total) {
            *o = if inv > 0.0 { *o * inv } else { uniform };
        }
    }
}

/// What a concrete game supplies: hand counts, starting reach (range weights) and terminal values.
pub trait Game: Sync {
    fn num_hands(&self, player: usize) -> usize;
    fn initial_reach(&self, player: usize) -> &[f32];
    /// `out[h]` = sum over opponent hands o compatible with h of `opp_reach[o] * payoff(h, o)`.
    fn terminal_values(&self, t: &Terminal, traverser: usize, opp_reach: &[f32], out: &mut [f32]);
    /// Sum over all compatible (hand0, hand1) pairs of weight0 x weight1.
    fn normalizer(&self) -> f64;
    /// Payoffs are zero-sum (no rake), so the two average-strategy EVs sum to zero.
    fn zero_sum(&self) -> bool {
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Algorithm {
    Cfr,
    CfrPlus,
    Dcfr { alpha: f64, beta: f64, gamma: f64 },
}

impl Algorithm {
    pub const DCFR: Algorithm = Algorithm::Dcfr { alpha: 1.5, beta: 0.0, gamma: 2.0 };

    pub fn parse(s: &str) -> Option<Algorithm> {
        match s.to_ascii_lowercase().as_str() {
            "cfr" | "vanilla" => Some(Algorithm::Cfr),
            "cfr+" | "cfrplus" | "cfr_plus" => Some(Algorithm::CfrPlus),
            "dcfr" => Some(Algorithm::DCFR),
            _ => None,
        }
    }
}

/// Per-iteration constants.
#[derive(Clone, Copy, Debug)]
struct Step {
    /// multiply positive / negative cumulative regrets before adding this iteration's regrets
    pos: f32,
    neg: f32,
    /// clamp cumulative regret at 0 (CFR+)
    floor: bool,
    /// multiply the cumulative strategy, then add `weight` x reach x strategy
    strat_decay: f32,
    weight: f32,
}

impl Step {
    fn new(alg: Algorithm, t: u32) -> Step {
        // t is 1-based; discounts apply to what was accumulated through iteration t-1.
        let prev = (t - 1) as f64;
        match alg {
            Algorithm::Cfr => Step { pos: 1.0, neg: 1.0, floor: false, strat_decay: 1.0, weight: 1.0 },
            Algorithm::CfrPlus => {
                Step { pos: 1.0, neg: 1.0, floor: true, strat_decay: 1.0, weight: t as f32 }
            }
            Algorithm::Dcfr { alpha, beta, gamma } => {
                let pa = prev.powf(alpha);
                let pb = prev.powf(beta);
                Step {
                    pos: (pa / (pa + 1.0)) as f32,
                    neg: if t == 1 { 0.5 } else { (pb / (pb + 1.0)) as f32 },
                    floor: false,
                    strat_decay: if t == 1 { 0.0 } else { (prev / t as f64).powf(gamma) as f32 },
                    weight: 1.0,
                }
            }
        }
    }
}

fn map_children<F>(children: &mut [Node], parallel: bool, f: F) -> Vec<Vec<f32>>
where
    F: Fn(usize, &mut Node) -> Vec<f32> + Sync + Send,
{
    if parallel && children.len() > 1 {
        children.par_iter_mut().enumerate().map(|(i, c)| f(i, c)).collect()
    } else {
        children.iter_mut().enumerate().map(|(i, c)| f(i, c)).collect()
    }
}

fn map_children_ref<F>(children: &[Node], parallel: bool, f: F) -> Vec<Vec<f32>>
where
    F: Fn(usize, &Node) -> Vec<f32> + Sync + Send,
{
    if parallel && children.len() > 1 {
        children.par_iter().enumerate().map(|(i, c)| f(i, c)).collect()
    } else {
        children.iter().enumerate().map(|(i, c)| f(i, c)).collect()
    }
}

/// One CFR pass for `trav`. Returns counterfactual values per traverser hand.
fn traverse<G: Game>(g: &G, node: &mut Node, trav: usize, opp_reach: &[f32], st: &Step) -> Vec<f32> {
    let nh_trav = g.num_hands(trav);
    let player = match node.kind {
        NodeKind::Terminal(ref t) => {
            let mut out = vec![0.0; nh_trav];
            g.terminal_values(t, trav, opp_reach, &mut out);
            return out;
        }
        NodeKind::Decision { player } => player,
    };
    let na = node.actions.len();
    let mut strat = vec![0.0f32; node.regret.len()];
    node.current_strategy(&mut strat);
    let par = node.par;

    if player == trav {
        let child_vals = map_children(&mut node.children, par, |_, c| traverse(g, c, trav, opp_reach, st));
        let nh = nh_trav;
        let mut value = vec![0.0f32; nh];
        for (s, cv) in strat.chunks_exact(nh).zip(&child_vals) {
            for ((v, &s), &c) in value.iter_mut().zip(s).zip(cv) {
                *v += s * c;
            }
        }
        let (pos, neg) = (st.pos, st.neg);
        for (r, cv) in node.regret.chunks_exact_mut(nh).zip(&child_vals) {
            for ((r, &c), &v) in r.iter_mut().zip(cv).zip(&value) {
                let old = *r;
                let new = old * if old > 0.0 { pos } else { neg } + (c - v);
                *r = if st.floor { new.max(0.0) } else { new };
            }
        }
        value
    } else {
        let nh = opp_reach.len();
        // accumulate the opponent's average strategy, weighted by its own reach
        let (decay, w) = (st.strat_decay, st.weight);
        for (ss, s) in node.strat_sum.chunks_exact_mut(nh).zip(strat.chunks_exact(nh)) {
            for ((ss, &s), &r) in ss.iter_mut().zip(s).zip(opp_reach) {
                *ss = *ss * decay + w * r * s;
            }
        }
        let _ = na;
        let child_vals = map_children(&mut node.children, par, |a, c| {
            let reach: Vec<f32> = opp_reach.iter().zip(&strat[a * nh..(a + 1) * nh]).map(|(r, s)| r * s).collect();
            traverse(g, c, trav, &reach, st)
        });
        sum_vecs(child_vals, nh_trav)
    }
}

fn sum_vecs(vals: Vec<Vec<f32>>, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    for v in vals {
        for (o, x) in out.iter_mut().zip(v) {
            *o += x;
        }
    }
    out
}

/// How a player's own decisions are made in an evaluation pass.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    BestResponse,
    Average,
}

/// Counterfactual values for `player` when the opponent plays its average strategy and
/// `player` plays either a best response or its own average strategy.
fn evaluate<G: Game>(g: &G, node: &Node, player: usize, opp_reach: &[f32], mode: Mode) -> Vec<f32> {
    let parallel = node.par;
    let nh_p = g.num_hands(player);
    let actor = match node.kind {
        NodeKind::Terminal(ref t) => {
            let mut out = vec![0.0; nh_p];
            g.terminal_values(t, player, opp_reach, &mut out);
            return out;
        }
        NodeKind::Decision { player } => player,
    };
    let avg = node.average_strategy();
    if actor == player {
        let vals = map_children_ref(&node.children, parallel, |_, c| evaluate(g, c, player, opp_reach, mode));
        let mut out = vec![0.0f32; nh_p];
        match mode {
            Mode::BestResponse => {
                out.iter_mut().for_each(|x| *x = f32::NEG_INFINITY);
                for v in &vals {
                    for (o, &x) in out.iter_mut().zip(v) {
                        *o = o.max(x);
                    }
                }
            }
            Mode::Average => {
                for (a, v) in vals.iter().enumerate() {
                    for h in 0..nh_p {
                        out[h] += avg[a * nh_p + h] * v[h];
                    }
                }
            }
        }
        out
    } else {
        let nh = opp_reach.len();
        let vals = map_children_ref(&node.children, parallel, |a, c| {
            let reach: Vec<f32> = opp_reach.iter().zip(&avg[a * nh..(a + 1) * nh]).map(|(r, s)| r * s).collect();
            evaluate(g, c, player, &reach, mode)
        });
        sum_vecs(vals, nh_p)
    }
}

/// Exploitability report, all in the game's payoff units per deal.
#[derive(Clone, Copy, Debug)]
pub struct Exploitability {
    /// value of each player's best response against the other's average strategy
    pub best_response: [f64; 2],
    /// value of each player under the average strategy profile
    pub ev: [f64; 2],
    /// mean gain of the two best responses: ((br0 - ev0) + (br1 - ev1)) / 2
    pub exploitability: f64,
}

pub struct Solver<G: Game> {
    pub game: G,
    pub root: Node,
    pub algorithm: Algorithm,
    pub iteration: u32,
}

impl<G: Game> Solver<G> {
    pub fn new(game: G, mut root: Node, algorithm: Algorithm) -> Solver<G> {
        root.allocate([game.num_hands(0), game.num_hands(1)]);
        Solver { game, root, algorithm, iteration: 0 }
    }

    /// One iteration: update player 0, then player 1 (alternating updates).
    pub fn iterate(&mut self) {
        self.iteration += 1;
        let st = Step::new(self.algorithm, self.iteration);
        for trav in 0..2 {
            let opp_reach = self.game.initial_reach(1 - trav).to_vec();
            traverse(&self.game, &mut self.root, trav, &opp_reach, &st);
        }
    }

    /// Per-hand counterfactual values at the root for `player` (best response or average play).
    pub fn root_values(&self, player: usize, best_response: bool) -> Vec<f32> {
        let mode = if best_response { Mode::BestResponse } else { Mode::Average };
        evaluate(&self.game, &self.root, player, self.game.initial_reach(1 - player), mode)
    }

    fn total(&self, player: usize, vals: &[f32]) -> f64 {
        let w = self.game.initial_reach(player);
        let s: f64 = w.iter().zip(vals).map(|(&a, &b)| a as f64 * b as f64).sum();
        s / self.game.normalizer()
    }

    pub fn exploitability(&self) -> Exploitability {
        let br: [f64; 2] = std::array::from_fn(|p| self.total(p, &self.root_values(p, true)));
        let ev: [f64; 2] = if self.game.zero_sum() {
            // ev0 + ev1 = 0: one average-strategy pass gives both
            let ev0 = self.total(0, &self.root_values(0, false));
            [ev0, -ev0]
        } else {
            std::array::from_fn(|p| self.total(p, &self.root_values(p, false)))
        };
        Exploitability {
            best_response: br,
            ev,
            exploitability: ((br[0] - ev[0]) + (br[1] - ev[1])) / 2.0,
        }
    }
}

#[cfg(test)]
mod rake_tests {
    use super::Terminal;

    #[test]
    fn rake_is_capped_taken_on_folds_and_ignores_uncalled_chips() {
        let close = |a: (f64, f64, f64), b: (f64, f64, f64)| (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9 && (a.2 - b.2).abs() < 1e-9;
        // contributions count half the starting pot each: pot 1000, 5% = 50 (under the 300 cap)
        let t = Terminal { folder: None, contrib: [500.0, 500.0] };
        assert!(close(t.payoffs(0.05, 300.0), (1000.0 - 50.0 - 500.0, -500.0, (1000.0 - 50.0) / 2.0 - 500.0)));
        // big pot: 5% of 20000 = 1000, capped at 300
        let t = Terminal { folder: None, contrib: [10_000.0, 10_000.0] };
        assert!(close(t.payoffs(0.05, 300.0), (10_000.0 - 300.0, -10_000.0, -150.0)));
        // fold to a bet: the uncalled 457 goes back first, the matched 913 pot is still raked (no flop no drop
        // does not apply postflop)
        let t = Terminal { folder: Some(1), contrib: [456.5 + 457.0, 456.5] };
        let (win, lose, _) = t.payoffs(0.05, 300.0);
        assert!((win - (913.0 - 45.65 - 456.5)).abs() < 1e-9 && (lose + 456.5).abs() < 1e-9);
        // cap 0 or rate 0 = no rake, zero-sum
        let t = Terminal { folder: None, contrib: [800.0, 800.0] };
        assert!(close(t.payoffs(0.05, 0.0), (800.0, -800.0, 0.0)));
        assert!(close(t.payoffs(0.0, 300.0), (800.0, -800.0, 0.0)));
    }
}
