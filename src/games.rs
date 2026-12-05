//! Small known-answer games on the generic CFR core: Kuhn poker and a one-street toy river.

use crate::cfr::{Action, Game, Node, Terminal};

/// A game where each player holds one of a few abstract hands with a strength; optional
/// "blocker" ids make two hands incompatible (Kuhn: both players cannot hold the same card).
/// Terminal values are computed pairwise, O(n^2), which is fine for tiny games.
pub struct SmallGame {
    pub weights: [Vec<f32>; 2],
    pub strength: [Vec<i32>; 2],
    pub blocker: [Vec<Option<u32>>; 2],
}

impl SmallGame {
    fn compatible(&self, p: usize, h: usize, o: usize) -> bool {
        match (self.blocker[p][h], self.blocker[1 - p][o]) {
            (Some(a), Some(b)) => a != b,
            _ => true,
        }
    }
}

impl Game for SmallGame {
    fn num_hands(&self, p: usize) -> usize {
        self.weights[p].len()
    }
    fn initial_reach(&self, p: usize) -> &[f32] {
        &self.weights[p]
    }
    fn terminal_values(&self, t: &Terminal, trav: usize, opp_reach: &[f32], out: &mut [f32]) {
        let (win, lose, tie) = t.payoffs(0.0, 0.0);
        for (h, o_val) in out.iter_mut().enumerate() {
            let mut v = 0.0f64;
            for (o, &r) in opp_reach.iter().enumerate() {
                if r == 0.0 || !self.compatible(trav, h, o) {
                    continue;
                }
                let pay = match t.folder {
                    Some(f) if f == trav => lose,
                    Some(_) => win,
                    None => {
                        let (a, b) = (self.strength[trav][h], self.strength[1 - trav][o]);
                        if a > b {
                            win
                        } else if a < b {
                            lose
                        } else {
                            tie
                        }
                    }
                };
                v += r as f64 * pay;
            }
            *o_val = v as f32;
        }
    }
    fn normalizer(&self) -> f64 {
        let mut z = 0.0;
        for h in 0..self.num_hands(0) {
            for o in 0..self.num_hands(1) {
                if self.compatible(0, h, o) {
                    z += self.weights[0][h] as f64 * self.weights[1][o] as f64;
                }
            }
        }
        z
    }
}

/// Kuhn poker: 3 cards (J, Q, K), ante 1 each, one bet of 1, player 0 acts first.
/// Returns the game and its tree. Hand index = card (0 = J, 1 = Q, 2 = K).
pub fn kuhn() -> (SmallGame, Node) {
    let game = SmallGame {
        weights: [vec![1.0; 3], vec![1.0; 3]],
        strength: [vec![0, 1, 2], vec![0, 1, 2]],
        blocker: [vec![Some(0), Some(1), Some(2)], vec![Some(0), Some(1), Some(2)]],
    };
    let sd = |a: f64, b: f64| Node::terminal(Terminal { folder: None, contrib: [a, b] });
    let fold = |p: usize, c: [f64; 2]| Node::terminal(Terminal { folder: Some(p), contrib: c });
    // P0 check -> P1 {check: showdown 1/1, bet -> P0 {fold, call}}
    let p0_facing = Node::decision(0, vec![Action::Fold, Action::Call], vec![fold(0, [1.0, 2.0]), sd(2.0, 2.0)]);
    let p1_after_check = Node::decision(1, vec![Action::Check, Action::Bet(1)], vec![sd(1.0, 1.0), p0_facing]);
    let p1_facing = Node::decision(1, vec![Action::Fold, Action::Call], vec![fold(1, [2.0, 1.0]), sd(2.0, 2.0)]);
    let root = Node::decision(0, vec![Action::Check, Action::Bet(1)], vec![p1_after_check, p1_facing]);
    (game, root)
}

/// One-street toy river. Player 0 is polarised (`nuts` weight of hands that beat everything,
/// `air` weight that loses to everything) and may check or bet `bet` into `pot`; player 1 holds
/// only bluff-catchers (beat air, lose to nuts) and folds or calls. A check goes to showdown.
pub fn toy_river(pot: f64, bet: f64, nuts: f32, air: f32) -> (SmallGame, Node) {
    let game = SmallGame {
        weights: [vec![nuts, air], vec![1.0]],
        strength: [vec![2, 0], vec![1]],
        blocker: [vec![None, None], vec![None]],
    };
    let half = pot / 2.0;
    let bet_amt = bet.round() as i64;
    let facing = Node::decision(
        1,
        vec![Action::Fold, Action::Call],
        vec![
            Node::terminal(Terminal { folder: Some(1), contrib: [half + bet, half] }),
            Node::terminal(Terminal { folder: None, contrib: [half + bet, half + bet] }),
        ],
    );
    let root = Node::decision(
        0,
        vec![Action::Check, Action::Bet(bet_amt)],
        vec![Node::terminal(Terminal { folder: None, contrib: [half, half] }), facing],
    );
    (game, root)
}
