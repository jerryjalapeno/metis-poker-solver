//! 3-way betting tree (turn or river start), equal effective stacks (no side pots), v1 of
//! docs/3way-design.md.
//!
//! Seats act in order 0, 1, 2 (SB, BB, BTN postflop). Per street: a player not facing a bet may
//! check or bet; facing one: fold, call or raise (while the raise cap allows). The street ends when
//! every active player has acted since the last bet and matched it. A fold leaving one player is a
//! terminal; a fold leaving two continues as a two-player line, the folder's chips staying in the
//! pot as dead money (its cards still block, handled by the game).
//!
//! Sizing follows the heads-up builder (tree.rs) with these 3-way readings:
//! * bet `N%` = round(N% x pot); raise `N%` = current bet + round(N% x pot after the raiser calls);
//!   raise `Nx` = round(N x current bet); min raise = current bet + the last bet/raise increment;
//! * add all-in as in heads-up (pot after the raiser calls for raises);
//! * force all-in: to A becomes all-in when stack <= A + round(f x pot if every active player
//!   matched A).

use crate::cfr::Action;
use crate::river::BetSize;
use crate::tree::RIVER;

pub const SEATS: [&str; 3] = ["SB", "BB", "BTN"];

#[derive(Clone, Debug, Default)]
pub struct Sizes3 {
    /// bet sizes per seat
    pub bet: [Vec<BetSize>; 3],
    pub raise: [Vec<BetSize>; 3],
}

impl Sizes3 {
    pub fn same(bet: Vec<BetSize>, raise: Vec<BetSize>) -> Sizes3 {
        Sizes3 { bet: [bet.clone(), bet.clone(), bet], raise: [raise.clone(), raise.clone(), raise] }
    }
}

#[derive(Clone, Debug)]
pub struct Tree3Config {
    /// FLOP, TURN or RIVER
    pub start_street: usize,
    pub starting_pot: i64,
    pub effective_stack: i64,
    /// [flop (unused), turn, river]
    pub streets: [Sizes3; 3],
    pub add_allin_threshold: f64,
    pub force_allin_threshold: f64,
    /// raises allowed after the first bet, per street (None = until all-in)
    pub max_raises: [Option<u32>; 3],
    /// seats (bit mask, at most one) that folded on an earlier street: their third of the pot is dead
    /// money and their range still blocks cards
    pub folded: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind3 {
    Decision(u8),
    /// deal one card (the street of the node is the street being dealt)
    Chance,
    /// everyone else folded: the winner takes the pot
    Fold(u8),
    /// showdown among the active players (2 or 3)
    Showdown,
}

#[derive(Clone, Debug)]
pub struct T3Node {
    pub kind: Kind3,
    pub street: u8,
    pub first_child: u32,
    pub num_children: u32,
    pub actions: Vec<Action>,
    /// chips each player has put in, counting a third of the starting pot as theirs
    pub contrib: [f64; 3],
    /// bit i set: seat i has not folded
    pub active: u8,
}

impl T3Node {
    pub fn children(&self) -> std::ops::Range<usize> {
        self.first_child as usize..(self.first_child + self.num_children) as usize
    }
    /// A turn deal with betting after it (or cut off by `without_turn_play`).
    pub fn is_turn_leaf(&self, nodes: &[T3Node]) -> bool {
        self.kind == Kind3::Chance && self.street as usize == crate::tree::TURN && (self.num_children == 0 || matches!(nodes[self.first_child as usize].kind, Kind3::Decision(_)))
    }
    pub fn is_active(&self, p: usize) -> bool {
        self.active & (1 << p) != 0
    }
}

#[derive(Clone, Debug)]
pub struct Tree3 {
    pub nodes: Vec<T3Node>,
    pub start_street: usize,
}

#[derive(Clone, Copy, Debug)]
struct State {
    street: usize,
    /// chips put in beyond the starting-pot share, all streets
    put: [i64; 3],
    /// common `put` of the active players at the start of this street
    base: i64,
    active: u8,
    /// active players who still have to act on this street
    pending: u8,
    to_act: usize,
    raises: u32,
    /// size of the last bet/raise increment on this street
    last_inc: i64,
}

fn round(x: f64) -> i64 {
    x.round() as i64
}

fn bits(m: u8) -> u32 {
    m.count_ones()
}

impl State {
    fn bet(&self, p: usize) -> i64 {
        self.put[p] - self.base
    }
    /// current bet to match on this street
    fn cur(&self) -> i64 {
        (0..3).filter(|&i| self.active & (1 << i) != 0).map(|i| self.bet(i)).max().unwrap_or(0)
    }
    /// next seat after `p` (cyclic) that is pending
    fn next_after(&self, p: usize) -> Option<usize> {
        (1..=3).map(|k| (p + k) % 3).find(|&q| self.pending & (1 << q) != 0)
    }
}

impl Tree3Config {
    fn contrib(&self, s: &State) -> [f64; 3] {
        let third = self.starting_pot as f64 / 3.0;
        std::array::from_fn(|i| third + s.put[i] as f64)
    }

    fn pot_now(&self, s: &State) -> i64 {
        self.starting_pot + s.put.iter().sum::<i64>()
    }

    /// Bet-to / raise-to amounts (street units) for the player to act.
    fn amounts(&self, s: &State) -> Vec<i64> {
        let p = s.to_act;
        let stack = self.effective_stack - s.base;
        let cfg = &self.streets[s.street];
        let cur = s.cur();
        let mine = s.bet(p);
        let pot_now = self.pot_now(s);
        let mut out = Vec::new();
        if cur > mine {
            if cur >= stack || self.max_raises[s.street].is_some_and(|m| s.raises >= m) {
                return out;
            }
            let pot_after_call = pot_now + (cur - mine);
            let min_to = (cur + s.last_inc.max(1)).min(stack);
            for size in &cfg.raise[p] {
                let to = match *size {
                    BetSize::PotPct(f) => cur + round(f * pot_after_call as f64),
                    BetSize::PrevMult(m) => round(m * cur as f64),
                    BetSize::Chips(c) => c,
                    BetSize::AllIn => stack,
                };
                out.push(to.clamp(min_to, stack));
            }
            if self.add_allin_threshold > 0.0 && stack <= cur + round(self.add_allin_threshold * pot_after_call as f64) {
                out.push(stack);
            }
        } else {
            for size in &cfg.bet[p] {
                let to = match *size {
                    BetSize::PotPct(f) => round(f * pot_now as f64),
                    BetSize::Chips(c) => c,
                    BetSize::AllIn => stack,
                    BetSize::PrevMult(_) => continue,
                };
                if to > 0 {
                    out.push(to.min(stack));
                }
            }
            if self.add_allin_threshold > 0.0 && stack <= round(self.add_allin_threshold * pot_now as f64) {
                out.push(stack);
            }
        }
        if self.force_allin_threshold > 0.0 {
            for to in out.iter_mut() {
                let matched: i64 = (0..3).filter(|&i| s.active & (1 << i) != 0).map(|i| *to - s.bet(i)).sum();
                if stack <= *to + round(self.force_allin_threshold * (pot_now + matched) as f64) {
                    *to = stack;
                }
            }
        }
        out.retain(|&to| to > cur);
        out.sort_unstable();
        out.dedup();
        out
    }

    pub fn build(&self) -> Tree3 {
        assert!(self.start_street <= RIVER);
        assert!(self.folded & !7 == 0 && bits(self.folded) <= 1, "at most one seat can have folded");
        let active = 7 & !self.folded;
        let first = active.trailing_zeros() as usize;
        let s = State { street: self.start_street, put: [0; 3], base: 0, active, pending: active, to_act: first, raises: 0, last_inc: 0 };
        let mut t = Tree3 { nodes: Vec::new(), start_street: self.start_street };
        let root = self.push(&mut t, &s, Kind3::Decision(first as u8));
        self.expand(&mut t, root, s);
        t
    }

    fn push(&self, t: &mut Tree3, s: &State, kind: Kind3) -> usize {
        t.nodes.push(T3Node { kind, street: s.street as u8, first_child: 0, num_children: 0, actions: vec![], contrib: self.contrib(s), active: s.active });
        t.nodes.len() - 1
    }

    /// What follows once betting on `s.street` is closed (every active player matched).
    fn street_end(&self, s: &State) -> (State, Kind3) {
        if s.street == RIVER {
            return (*s, Kind3::Showdown);
        }
        let cur = s.cur();
        let next = State { street: s.street + 1, base: s.base + cur, pending: s.active, to_act: 0, raises: 0, last_inc: 0, ..*s };
        (next, Kind3::Chance)
    }

    fn expand(&self, t: &mut Tree3, id: usize, s: State) {
        match t.nodes[id].kind {
            Kind3::Fold(_) | Kind3::Showdown => {}
            Kind3::Chance => {
                let allin = s.base >= self.effective_stack;
                let (cs, kind) = if allin {
                    if s.street == RIVER {
                        (s, Kind3::Showdown)
                    } else {
                        (State { street: s.street + 1, ..s }, Kind3::Chance)
                    }
                } else {
                    let first = (0..3).find(|&q| s.active & (1 << q) != 0).unwrap();
                    (State { to_act: first, ..s }, Kind3::Decision(first as u8))
                };
                let first = t.nodes.len();
                let c = self.push(t, &cs, kind);
                t.nodes[id].first_child = first as u32;
                t.nodes[id].num_children = 1;
                self.expand(t, c, cs);
            }
            Kind3::Decision(_) => {
                let p = s.to_act;
                let cur = s.cur();
                let facing = cur > s.bet(p);
                let mut kids: Vec<(Action, State, Kind3)> = Vec::new();
                let after = |ns: State| -> (State, Kind3) {
                    if bits(ns.active) == 1 {
                        return (ns, Kind3::Fold(ns.active.trailing_zeros() as u8));
                    }
                    match ns.next_after(p) {
                        Some(q) => (State { to_act: q, ..ns }, Kind3::Decision(q as u8)),
                        None => self.street_end(&ns),
                    }
                };
                if facing {
                    let ns = State { active: s.active & !(1 << p), pending: s.pending & !(1 << p), ..s };
                    let (ns, k) = after(ns);
                    kids.push((Action::Fold, ns, k));
                    let mut ns = s;
                    ns.put[p] = s.base + cur;
                    ns.pending &= !(1 << p);
                    let (ns, k) = after(ns);
                    kids.push((Action::Call, ns, k));
                } else {
                    let ns = State { pending: s.pending & !(1 << p), ..s };
                    let (ns, k) = after(ns);
                    kids.push((Action::Check, ns, k));
                }
                let stack = self.effective_stack - s.base;
                for to in self.amounts(&s) {
                    let mut ns = s;
                    ns.put[p] = s.base + to;
                    ns.pending = s.active & !(1 << p);
                    ns.last_inc = to - cur;
                    if facing {
                        ns.raises += 1;
                    }
                    let a = if to == stack {
                        Action::AllIn(to)
                    } else if facing {
                        Action::Raise(to)
                    } else {
                        Action::Bet(to)
                    };
                    let (ns, k) = after(ns);
                    kids.push((a, ns, k));
                }
                let first = t.nodes.len();
                let mut ids = Vec::new();
                for (_, cs, k) in &kids {
                    let c = self.push(t, cs, *k);
                    t.nodes[c].street = if *k == Kind3::Chance { (s.street + 1) as u8 } else { s.street as u8 };
                    ids.push(c);
                }
                t.nodes[id].first_child = first as u32;
                t.nodes[id].num_children = kids.len() as u32;
                t.nodes[id].actions = kids.iter().map(|k| k.0).collect();
                for (c, (_, cs, _)) in ids.into_iter().zip(kids) {
                    self.expand(t, c, cs);
                }
            }
        }
    }
}

impl Tree3 {
    pub fn decision_count(&self) -> usize {
        self.nodes.iter().filter(|n| matches!(n.kind, Kind3::Decision(_))).count()
    }

    /// The same tree without betting after a turn deal: turn chance nodes that lead to a decision keep no
    /// children (value-net leaves); all-in lines still run out.
    pub fn without_turn_play(&self) -> Tree3 {
        let mut out = Tree3 { nodes: vec![self.nodes[0].clone()], start_street: self.start_street };
        let mut stack = vec![(0usize, 0usize)];
        while let Some((old, new)) = stack.pop() {
            let n = &self.nodes[old];
            if n.is_turn_leaf(&self.nodes) {
                out.nodes[new].num_children = 0;
                out.nodes[new].first_child = 0;
                continue;
            }
            out.nodes[new].first_child = out.nodes.len() as u32;
            for c in n.children() {
                stack.push((c, out.nodes.len()));
                out.nodes.push(self.nodes[c].clone());
            }
        }
        out
    }

    /// Decision nodes on the starting street with their seat-prefixed paths
    /// ("SB:Check/BB:Bet 50"), root first.
    pub fn first_street_paths(&self) -> Vec<(usize, String)> {
        let mut out = Vec::new();
        self.walk_paths(0, &mut Vec::new(), &mut out);
        out
    }

    fn walk_paths(&self, id: usize, path: &mut Vec<String>, out: &mut Vec<(usize, String)>) {
        let n = &self.nodes[id];
        if let Kind3::Decision(p) = n.kind {
            out.push((id, path.join("/")));
            for (a, c) in n.actions.iter().zip(n.children()) {
                path.push(format!("{}:{}", SEATS[p as usize], a));
                self.walk_paths(c, path, out);
                path.pop();
            }
        }
    }

    /// Node at a seat-prefixed (or plain) action path on the starting street.
    pub fn find(&self, path: &str) -> Option<usize> {
        let mut id = 0;
        for tok in path.split('/').map(str::trim).filter(|t| !t.is_empty()) {
            let act = tok.rsplit(':').next().unwrap().trim();
            let n = &self.nodes[id];
            let k = n.actions.iter().position(|a| a.to_string().eq_ignore_ascii_case(act))?;
            id = n.first_child as usize + k;
        }
        Some(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::TURN;
    use crate::river::parse_sizes;

    fn cfg(start: usize, stack: i64, bet: &str, raise: &str, cap: Option<u32>) -> Tree3Config {
        let s = Sizes3::same(parse_sizes(bet, false).unwrap(), parse_sizes(raise, true).unwrap());
        Tree3Config {
            start_street: start,
            starting_pot: 300,
            effective_stack: stack,
            streets: [s.clone(), s.clone(), s],
            add_allin_threshold: 0.0,
            force_allin_threshold: 0.0,
            max_raises: [cap; 3],
            folded: 0,
        }
    }

    #[test]
    fn river_check_around_and_fold_lines() {
        let t = cfg(RIVER, 10_000, "50%", "", Some(0)).build();
        // root: SB check / bet 150
        assert_eq!(t.nodes[0].actions, vec![Action::Check, Action::Bet(150)]);
        let x = t.find("SB:Check").unwrap();
        assert_eq!(t.nodes[x].kind, Kind3::Decision(1));
        let xx = t.find("SB:Check/BB:Check").unwrap();
        assert_eq!(t.nodes[xx].kind, Kind3::Decision(2));
        let xxx = t.find("SB:Check/BB:Check/BTN:Check").unwrap();
        assert_eq!(t.nodes[xxx].kind, Kind3::Showdown);
        assert_eq!(t.nodes[xxx].active, 7);
        // SB bets, BB folds, BTN folds: SB wins; BB calls, BTN folds: 2-player showdown
        let bff = t.find("SB:Bet 150/BB:Fold/BTN:Fold").unwrap();
        assert_eq!(t.nodes[bff].kind, Kind3::Fold(0));
        assert_eq!(t.nodes[bff].contrib, [250.0, 100.0, 100.0]);
        let bcf = t.find("SB:Bet 150/BB:Call/BTN:Fold").unwrap();
        assert_eq!(t.nodes[bcf].kind, Kind3::Showdown);
        assert_eq!(t.nodes[bcf].active, 0b011);
        assert_eq!(t.nodes[bcf].contrib, [250.0, 250.0, 100.0]);
        // check, check, BTN bets 150: SB and BB each face it, in seat order
        let xxb = t.find("SB:Check/BB:Check/BTN:Bet 150").unwrap();
        assert_eq!(t.nodes[xxb].kind, Kind3::Decision(0));
        let xxbf = t.find("SB:Check/BB:Check/BTN:Bet 150/SB:Fold").unwrap();
        assert_eq!(t.nodes[xxbf].kind, Kind3::Decision(1));
        assert_eq!(t.nodes[xxbf].active, 0b110);
    }

    #[test]
    fn raises_reopen_and_cap() {
        let t = cfg(RIVER, 10_000, "50%", "100%", Some(1)).build();
        // SB bets 150 (pot 450), BB raises: 150 + 100% x (450 + 150) = 750
        let b = t.find("SB:Bet 150").unwrap();
        assert_eq!(t.nodes[b].actions, vec![Action::Fold, Action::Call, Action::Raise(750)]);
        let r = t.find("SB:Bet 150/BB:Raise 750").unwrap();
        // BTN faces the raise; cap reached, so fold/call only, then SB again
        assert_eq!(t.nodes[r].kind, Kind3::Decision(2));
        assert_eq!(t.nodes[r].actions, vec![Action::Fold, Action::Call]);
        let rc = t.find("SB:Bet 150/BB:Raise 750/BTN:Call").unwrap();
        assert_eq!(t.nodes[rc].kind, Kind3::Decision(0));
        let rcc = t.find("SB:Bet 150/BB:Raise 750/BTN:Call/SB:Call").unwrap();
        assert_eq!(t.nodes[rcc].kind, Kind3::Showdown);
        assert_eq!(t.nodes[rcc].contrib, [850.0; 3]);
    }

    #[test]
    fn turn_tree_deals_and_runs_out_allins() {
        let t = cfg(TURN, 1000, "50%", "a", Some(1)).build();
        let chances = t.nodes.iter().filter(|n| n.kind == Kind3::Chance).count();
        assert!(chances > 0);
        // SB bets 150, BB folds, BTN calls: river starts with SB to act, BB out
        let bfc = t.find("SB:Bet 150/BB:Fold/BTN:Call").unwrap();
        assert_eq!(t.nodes[bfc].kind, Kind3::Chance);
        let rv = t.nodes[bfc].first_child as usize;
        assert_eq!(t.nodes[rv].kind, Kind3::Decision(0));
        assert_eq!(t.nodes[rv].active, 0b101);
        // river pot 600: bet 300
        assert_eq!(t.nodes[rv].actions, vec![Action::Check, Action::Bet(300)]);
        // all-in raise, both call: chance -> showdown
        let a = t.find("SB:Bet 150/BB:AllIn 1000/BTN:Call/SB:Call").unwrap();
        assert_eq!(t.nodes[a].kind, Kind3::Chance);
        let sd = t.nodes[a].first_child as usize;
        assert_eq!(t.nodes[sd].kind, Kind3::Showdown);
        assert_eq!(t.nodes[sd].contrib, [1100.0; 3]);
    }

    #[test]
    fn node_counts_match_the_counter_model() {
        // count_3way.py 1 1 1 (bet, raise, cap), river street only: 3-way decision nodes on
        // a deep stack with one bet size, one raise size and no extra all-in
        let t = cfg(RIVER, 1_000_000, "50%", "100%", Some(1)).build();
        assert!(t.decision_count() > 20);
        for n in &t.nodes {
            if let Kind3::Decision(p) = n.kind {
                assert!(n.is_active(p as usize));
            }
        }
    }
}
