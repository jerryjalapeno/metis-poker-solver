//! Multi-street betting tree (flop, turn or river start), independent of the cards dealt.
//!
//! Nodes live in one flat `Vec`; a node's children are contiguous. Chance nodes stand for "deal
//! the next card"; the solver expands them over the actual cards at run time, so this tree stays
//! small (thousands of nodes) even for a flop spot.
//!
//! Sizing follows b-inary's rules (checked by the bench chat in its `action_tree.rs`):
//! * bet `N%` = round(N% x pot); raise `N%` = opponent bet + round(N% x pot after calling);
//!   raise `Nx` = round(N x opponent bet); `Nc` fixed chips; `a` all-in;
//! * sizes are clamped to [min-raise, all-in], then an all-in may be forced or added, then
//!   duplicates are merged;
//! * add all-in: bets when stack <= round(t x pot); raises when stack <= opp bet + round(t x pot
//!   after calling);
//! * force all-in: a bet/raise to A becomes all-in when stack <= A + round(f x (pot + 2A)).

use crate::cfr::Action;
use crate::river::BetSize;

pub const FLOP: usize = 0;
pub const TURN: usize = 1;
pub const RIVER: usize = 2;

#[derive(Clone, Debug, Default)]
pub struct StreetSizes {
    /// [OOP, IP]
    pub bet: [Vec<BetSize>; 2],
    pub raise: [Vec<BetSize>; 2],
    /// OOP's first bet on this street when IP was the last aggressor on the previous street
    pub donk: Option<Vec<BetSize>>,
}

#[derive(Clone, Debug)]
pub struct TreeConfig {
    pub start_street: usize,
    pub starting_pot: i64,
    pub effective_stack: i64,
    /// [flop, turn, river]; streets before `start_street` are ignored
    pub streets: [StreetSizes; 3],
    pub add_allin_threshold: f64,
    pub force_allin_threshold: f64,
    /// raises allowed after the first bet, per street (None = until all-in)
    pub max_raises: [Option<u32>; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Decision(u8),
    /// deal one card; `street` of the node is the street being dealt
    Chance,
    Fold(u8),
    Showdown,
}

#[derive(Clone, Debug)]
pub struct TNode {
    pub kind: Kind,
    pub street: u8,
    pub first_child: u32,
    pub num_children: u32,
    pub actions: Vec<Action>,
    /// chips each player has put in, counting half the starting pot as theirs
    pub contrib: [f64; 2],
}

impl TNode {
    pub fn children(&self) -> std::ops::Range<usize> {
        self.first_child as usize..(self.first_child + self.num_children) as usize
    }
}

#[derive(Clone, Debug)]
pub struct ActionTree {
    pub nodes: Vec<TNode>,
    pub start_street: usize,
}

#[derive(Clone, Copy, Debug)]
struct State {
    street: usize,
    /// pot at the start of this street (both players' money, incl. the starting pot)
    pot: i64,
    /// stack behind at the start of this street (equal for both)
    stack: i64,
    bets: [i64; 2],
    to_act: usize,
    raises: u32,
    /// last bettor/raiser on this street, and on the previous street
    aggressor: Option<usize>,
    prev_aggressor: Option<usize>,
}

fn round(x: f64) -> i64 {
    x.round() as i64
}

impl TreeConfig {
    fn contrib(&self, s: &State) -> [f64; 2] {
        let invested = self.effective_stack - s.stack;
        let half = self.starting_pot as f64 / 2.0;
        [half + (invested + s.bets[0]) as f64, half + (invested + s.bets[1]) as f64]
    }

    /// Bet-to / raise-to amounts available to the player to act.
    fn amounts(&self, s: &State) -> Vec<i64> {
        let (p, q) = (s.to_act, 1 - s.to_act);
        let stack = s.stack;
        let cfg = &self.streets[s.street];
        let pot_now = s.pot + s.bets[0] + s.bets[1];
        let mut out = Vec::new();
        if s.bets[q] > s.bets[p] {
            if s.bets[q] >= stack || self.max_raises[s.street].is_some_and(|m| s.raises >= m) {
                return out;
            }
            let pot_after_call = s.pot + 2 * s.bets[q];
            let min_to = (s.bets[q] + (s.bets[q] - s.bets[p])).min(stack);
            for size in &cfg.raise[p] {
                let to = match *size {
                    BetSize::PotPct(f) => s.bets[q] + round(f * pot_after_call as f64),
                    BetSize::PrevMult(m) => round(m * s.bets[q] as f64),
                    BetSize::Chips(c) => c,
                    BetSize::AllIn => stack,
                };
                out.push(to.clamp(min_to, stack));
            }
            if self.add_allin_threshold > 0.0
                && stack <= s.bets[q] + round(self.add_allin_threshold * pot_after_call as f64)
            {
                out.push(stack);
            }
        } else {
            let donk = s.to_act == 0 && s.bets == [0, 0] && s.prev_aggressor == Some(1);
            let sizes = match (&cfg.donk, donk) {
                (Some(d), true) => d,
                _ => &cfg.bet[p],
            };
            for size in sizes {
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
                if stack <= *to + round(self.force_allin_threshold * (s.pot + 2 * *to) as f64) {
                    *to = stack;
                }
            }
        }
        out.retain(|&to| to > s.bets[q].max(s.bets[p]));
        out.sort_unstable();
        out.dedup();
        out
    }

    pub fn build(&self) -> ActionTree {
        let s = State {
            street: self.start_street,
            pot: self.starting_pot,
            stack: self.effective_stack,
            bets: [0, 0],
            to_act: 0,
            raises: 0,
            aggressor: None,
            prev_aggressor: None,
        };
        let mut t = ActionTree { nodes: Vec::new(), start_street: self.start_street };
        let root = self.push(&mut t, &s, Kind::Decision(0));
        self.expand(&mut t, root, s);
        t
    }

    fn push(&self, t: &mut ActionTree, s: &State, kind: Kind) -> usize {
        t.nodes.push(TNode {
            kind,
            street: s.street as u8,
            first_child: 0,
            num_children: 0,
            actions: vec![],
            contrib: self.contrib(s),
        });
        t.nodes.len() - 1
    }

    /// Node that follows the end of betting on `s.street` (both have matched `s.bets`).
    fn street_end(&self, s: &State) -> (State, Kind) {
        let matched = s.bets[0];
        let next = State {
            street: s.street + 1,
            pot: s.pot + 2 * matched,
            stack: s.stack - matched,
            bets: [0, 0],
            to_act: 0,
            raises: 0,
            aggressor: None,
            prev_aggressor: s.aggressor,
        };
        if s.street == RIVER {
            (*s, Kind::Showdown)
        } else {
            (next, Kind::Chance)
        }
    }

    /// Fill in the children of node `id` (state `s`).
    fn expand(&self, t: &mut ActionTree, id: usize, s: State) {
        match t.nodes[id].kind {
            Kind::Fold(_) | Kind::Showdown => {}
            Kind::Chance => {
                // dealt the card for s.street; all-in runouts go straight on
                let first = t.nodes.len();
                let (child_state, kind) = if s.stack == 0 {
                    if s.street == RIVER {
                        (s, Kind::Showdown)
                    } else {
                        (State { street: s.street + 1, ..s }, Kind::Chance)
                    }
                } else {
                    (s, Kind::Decision(0))
                };
                let c = self.push(t, &child_state, kind);
                t.nodes[id].first_child = first as u32;
                t.nodes[id].num_children = 1;
                self.expand(t, c, child_state);
            }
            Kind::Decision(_) => {
                let (p, q) = (s.to_act, 1 - s.to_act);
                let mut kids: Vec<(Action, State, Kind)> = Vec::new();
                if s.bets[q] > s.bets[p] {
                    kids.push((Action::Fold, s, Kind::Fold(p as u8)));
                    let mut called = s;
                    called.bets[p] = s.bets[q];
                    let (ns, k) = self.street_end(&called);
                    kids.push((Action::Call, if k == Kind::Showdown { called } else { ns }, k));
                } else if p == 0 {
                    kids.push((Action::Check, State { to_act: 1, ..s }, Kind::Decision(1)));
                } else {
                    let (ns, k) = self.street_end(&s);
                    kids.push((Action::Check, if k == Kind::Showdown { s } else { ns }, k));
                }
                let facing = s.bets[q] > s.bets[p];
                for to in self.amounts(&s) {
                    let mut ns = s;
                    ns.bets[p] = to;
                    ns.to_act = q;
                    ns.aggressor = Some(p);
                    if facing {
                        ns.raises += 1;
                    }
                    let a = if to == s.stack {
                        Action::AllIn(to)
                    } else if facing {
                        Action::Raise(to)
                    } else {
                        Action::Bet(to)
                    };
                    kids.push((a, ns, Kind::Decision(q as u8)));
                }
                let first = t.nodes.len();
                let mut ids = Vec::new();
                for (a, cs, k) in &kids {
                    // fold terminals record the bets as they stand (the folder's bet is not matched)
                    let id2 = self.push(t, cs, *k);
                    t.nodes[id2].street = s.street as u8;
                    if *k == Kind::Chance {
                        t.nodes[id2].street = (s.street + 1) as u8;
                    }
                    ids.push(id2);
                    let _ = a;
                }
                t.nodes[id].first_child = first as u32;
                t.nodes[id].num_children = kids.len() as u32;
                t.nodes[id].actions = kids.iter().map(|k| k.0).collect();
                for (id2, (_, cs, _)) in ids.into_iter().zip(kids) {
                    self.expand(t, id2, cs);
                }
            }
        }
    }
}

impl ActionTree {
    pub fn decision_count(&self) -> usize {
        self.nodes.iter().filter(|n| matches!(n.kind, Kind::Decision(_))).count()
    }

    /// Decision nodes on the starting street with their action paths ("Check/Bet 363"), root first.
    pub fn first_street_paths(&self) -> Vec<(usize, String)> {
        let mut out = Vec::new();
        self.walk_paths(0, &mut Vec::new(), &mut out);
        out
    }

    fn walk_paths(&self, id: usize, path: &mut Vec<String>, out: &mut Vec<(usize, String)>) {
        let n = &self.nodes[id];
        if let Kind::Decision(_) = n.kind {
            out.push((id, path.join("/")));
            for (a, c) in n.actions.iter().zip(n.children()) {
                path.push(a.to_string());
                self.walk_paths(c, path, out);
                path.pop();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::river::parse_sizes;

    fn sizes(bet: &str, raise: &str) -> StreetSizes {
        let b = parse_sizes(bet, false).unwrap();
        let r = parse_sizes(raise, true).unwrap();
        StreetSizes { bet: [b.clone(), b], raise: [r.clone(), r], donk: None }
    }

    fn cfg(start: usize, stack: i64) -> TreeConfig {
        TreeConfig {
            start_street: start,
            starting_pot: 100,
            effective_stack: stack,
            streets: [sizes("50%", ""), sizes("50%", ""), sizes("50%", "")],
            add_allin_threshold: 0.0,
            force_allin_threshold: 0.0,
            max_raises: [None; 3],
        }
    }

    #[test]
    fn river_tree_matches_m1_builder() {
        // same shape as river::TreeConfig for one street
        let t = cfg(RIVER, 1000).build();
        assert_eq!(t.nodes[0].actions, vec![Action::Check, Action::Bet(50)]);
        assert_eq!(t.decision_count(), 4);
        assert_eq!(t.nodes.len(), 9);
    }

    #[test]
    fn turn_tree_has_chance_and_pots_grow() {
        let t = cfg(TURN, 1000).build();
        // turn: X-X -> chance -> river tree; X-B-C -> chance; B-C -> chance
        let chances: Vec<&TNode> = t.nodes.iter().filter(|n| n.kind == Kind::Chance).collect();
        assert_eq!(chances.len(), 3);
        // after B50-C on the turn the river pot is 200: river bet 50% = 100
        let bet = t.nodes[0].children().nth(1).unwrap();
        let call = t.nodes[bet].children().nth(1).unwrap();
        assert_eq!(t.nodes[call].kind, Kind::Chance);
        let river_root = t.nodes[call].first_child as usize;
        assert_eq!(t.nodes[river_root].actions, vec![Action::Check, Action::Bet(100)]);
        assert_eq!(t.nodes[river_root].contrib, [100.0, 100.0]);
        assert_eq!(t.nodes[river_root].street as usize, RIVER);
    }

    #[test]
    fn allin_runout() {
        let mut c = cfg(FLOP, 100);
        c.streets[FLOP] = sizes("a", "");
        let t = c.build();
        let shove = t.nodes[0].children().nth(1).unwrap();
        let call = t.nodes[shove].children().nth(1).unwrap();
        assert_eq!(t.nodes[call].kind, Kind::Chance);
        let turn = t.nodes[call].first_child as usize;
        assert_eq!(t.nodes[turn].kind, Kind::Chance);
        let sd = t.nodes[turn].first_child as usize;
        assert_eq!(t.nodes[sd].kind, Kind::Showdown);
        assert_eq!(t.nodes[sd].contrib, [150.0, 150.0]);
    }

    #[test]
    fn raise_cap_and_allin_rules() {
        let mut c = cfg(RIVER, 1000);
        c.streets[RIVER] = sizes("50%", "3x");
        c.max_raises[RIVER] = Some(1);
        let t = c.build();
        let bet = t.nodes[0].children().nth(1).unwrap();
        assert_eq!(t.nodes[bet].actions, vec![Action::Fold, Action::Call, Action::Raise(150)]);
        let raise = t.nodes[bet].children().nth(2).unwrap();
        assert_eq!(t.nodes[raise].actions, vec![Action::Fold, Action::Call]);
        // raise add-all-in rule: stack 1000 <= 50 + round(t x 200)
        c.max_raises[RIVER] = None;
        c.add_allin_threshold = 4.75;
        let t = c.build();
        let bet = t.nodes[0].children().nth(1).unwrap();
        assert_eq!(t.nodes[bet].actions, vec![Action::Fold, Action::Call, Action::Raise(150), Action::AllIn(1000)]);
        c.add_allin_threshold = 4.7;
        let t = c.build();
        let bet = t.nodes[0].children().nth(1).unwrap();
        assert_eq!(t.nodes[bet].actions.len(), 3);
    }
}
