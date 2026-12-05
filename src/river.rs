//! Heads-up NLHE river: bet-size config, tree builder and the vectorised river game.
//!
//! Player 0 is OOP (acts first), player 1 is IP. Amounts are integer chips.

use crate::cards::{Card, CardSet, Hole};
use crate::cfr::{Action, Game, Node, Terminal};
use crate::eval::Hand;
use crate::range::Range;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BetSize {
    /// fraction of the pot (bets) or of the pot after calling (raises)
    PotPct(f64),
    /// raise-to as a multiple of the opponent's bet on this street (raises only)
    PrevMult(f64),
    /// fixed chips: bet amount, or raise-to for raises
    Chips(i64),
    AllIn,
}

pub fn parse_sizes(s: &str, raise: bool) -> Result<Vec<BetSize>, String> {
    let mut v = Vec::new();
    for tok in s.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let t = tok.to_ascii_lowercase();
        let num = |x: &str| x.trim().parse::<f64>().map_err(|_| format!("bad size {tok:?}"));
        let size = if t == "a" || t == "allin" {
            BetSize::AllIn
        } else if let Some(x) = t.strip_suffix('%') {
            BetSize::PotPct(num(x)? / 100.0)
        } else if let Some(x) = t.strip_suffix('x') {
            if !raise {
                return Err(format!("{tok:?}: 'x' sizes are only for raises"));
            }
            BetSize::PrevMult(num(x)?)
        } else if let Some(x) = t.strip_suffix('c') {
            BetSize::Chips(num(x)?.round() as i64)
        } else {
            return Err(format!("bad size {tok:?} (use N%, Nx, Nc or a)"));
        };
        v.push(size);
    }
    Ok(v)
}

#[derive(Clone, Debug, Default)]
pub struct StreetSizes {
    pub bet: Vec<BetSize>,
    pub raise: Vec<BetSize>,
}

#[derive(Clone, Debug)]
pub struct TreeConfig {
    pub starting_pot: i64,
    pub effective_stack: i64,
    /// [OOP, IP]
    pub sizes: [StreetSizes; 2],
    /// add an all-in when (all-in chips added) / (pot before acting) <= this; 0 disables
    pub add_allin_threshold: f64,
    /// a bet/raise becomes all-in when the stack left after a call / pot after the call <= this
    pub force_allin_threshold: f64,
    pub max_raises: Option<u32>,
}

impl TreeConfig {
    fn amounts(&self, bets: [i64; 2], p: usize, raises: u32) -> Vec<i64> {
        let q = 1 - p;
        let stack = self.effective_stack;
        let sp = self.starting_pot;
        let facing = bets[q] > bets[p];
        let mut out: Vec<i64> = Vec::new();
        if facing {
            if bets[q] >= stack || self.max_raises.is_some_and(|m| raises >= m) {
                return out;
            }
            let pot_after_call = (sp + 2 * bets[q]) as f64;
            let min_to = bets[q] + (bets[q] - bets[p]);
            for s in &self.sizes[p].raise {
                let to = match *s {
                    BetSize::PotPct(f) => bets[q] + (f * pot_after_call).round() as i64,
                    BetSize::PrevMult(m) => (m * bets[q] as f64).round() as i64,
                    BetSize::Chips(c) => c,
                    BetSize::AllIn => stack,
                };
                out.push(to.max(min_to));
            }
        } else {
            let pot = (sp + bets[0] + bets[1]) as f64;
            for s in &self.sizes[p].bet {
                let add = match *s {
                    BetSize::PotPct(f) => (f * pot).round() as i64,
                    BetSize::Chips(c) => c,
                    BetSize::AllIn => stack,
                    BetSize::PrevMult(_) => continue,
                };
                if add > 0 {
                    out.push(bets[p] + add);
                }
            }
        }
        let pot_now = (sp + bets[0] + bets[1]) as f64;
        if self.add_allin_threshold > 0.0 && (stack - bets[p]) as f64 <= self.add_allin_threshold * pot_now {
            out.push(stack);
        }
        for to in out.iter_mut() {
            let forced = self.force_allin_threshold > 0.0
                && (stack - *to) as f64 <= self.force_allin_threshold * (sp + 2 * *to) as f64;
            if *to >= stack || forced {
                *to = stack;
            }
        }
        out.retain(|&to| to > bets[q].max(bets[p]));
        out.sort_unstable();
        out.dedup();
        out
    }

    fn contrib(&self, bets: [i64; 2]) -> [f64; 2] {
        let half = self.starting_pot as f64 / 2.0;
        [half + bets[0] as f64, half + bets[1] as f64]
    }

    fn build(&self, bets: [i64; 2], p: usize, raises: u32) -> Node {
        let q = 1 - p;
        let facing = bets[q] > bets[p];
        let mut actions = Vec::new();
        let mut children = Vec::new();
        if facing {
            actions.push(Action::Fold);
            children.push(Node::terminal(Terminal { folder: Some(p), contrib: self.contrib(bets) }));
            let mut called = bets;
            called[p] = bets[q];
            actions.push(Action::Call);
            children.push(Node::terminal(Terminal { folder: None, contrib: self.contrib(called) }));
        } else {
            actions.push(Action::Check);
            children.push(if p == 0 {
                self.build(bets, 1, raises)
            } else {
                Node::terminal(Terminal { folder: None, contrib: self.contrib(bets) })
            });
        }
        for to in self.amounts(bets, p, raises) {
            let mut nb = bets;
            nb[p] = to;
            actions.push(if to == self.effective_stack {
                Action::AllIn(to)
            } else if facing {
                Action::Raise(to)
            } else {
                Action::Bet(to)
            });
            children.push(self.build(nb, q, if facing { raises + 1 } else { raises }));
        }
        Node::decision(p, actions, children)
    }

    /// Betting tree for one river street, OOP to act first with nothing bet.
    pub fn build_river(&self) -> Node {
        self.build([0, 0], 0, 0)
    }
}

/// A river spot: board, both ranges and payoff settings. Implements `Game`.
pub struct RiverGame {
    pub board: Vec<Card>,
    pub hands: [Vec<Hole>; 2],
    pub weights: [Vec<f32>; 2],
    pub starting_pot: f64,
    pub rake_rate: f64,
    pub rake_cap: f64,
    strength: [Vec<u16>; 2],
    cards: [Vec<[u8; 2]>; 2],
    /// hands sorted by strength, ascending: (hand index, strength, cards)
    sorted: [Vec<u32>; 2],
    sorted_str: [Vec<u16>; 2],
    sorted_cards: [Vec<[u8; 2]>; 2],
    /// index of the identical combo in the other player's list
    same: [Vec<Option<u32>>; 2],
    normalizer: f64,
}

impl RiverGame {
    pub fn new(board: &[Card], ranges: [&Range; 2], starting_pot: f64, rake_rate: f64, rake_cap: f64) -> Result<RiverGame, String> {
        if board.len() != 5 {
            return Err("river spots need a 5-card board".into());
        }
        let board_mask: CardSet = board.iter().fold(0, |m, &c| m | (1u64 << c));
        let board_hand = Hand::from_cards(board);
        let mut hands: [Vec<Hole>; 2] = [vec![], vec![]];
        let mut weights: [Vec<f32>; 2] = [vec![], vec![]];
        for p in 0..2 {
            for (h, w) in ranges[p].combos() {
                if h.mask() & board_mask == 0 {
                    hands[p].push(h);
                    weights[p].push(w);
                }
            }
            if hands[p].is_empty() {
                return Err(format!("{} range is empty after removing board cards", ["OOP", "IP"][p]));
            }
        }
        let strength: [Vec<u16>; 2] =
            std::array::from_fn(|p| hands[p].iter().map(|h| board_hand.add_card(h.0).add_card(h.1).eval7()).collect());
        let cards: [Vec<[u8; 2]>; 2] = std::array::from_fn(|p| hands[p].iter().map(|h| [h.0, h.1]).collect());
        let sorted: [Vec<u32>; 2] = std::array::from_fn(|p| {
            let mut v: Vec<u32> = (0..hands[p].len() as u32).collect();
            v.sort_by_key(|&i| strength[p][i as usize]);
            v
        });
        let sorted_str: [Vec<u16>; 2] =
            std::array::from_fn(|p| sorted[p].iter().map(|&i| strength[p][i as usize]).collect());
        let sorted_cards: [Vec<[u8; 2]>; 2] =
            std::array::from_fn(|p| sorted[p].iter().map(|&i| cards[p][i as usize]).collect());
        let same: [Vec<Option<u32>>; 2] = std::array::from_fn(|p| {
            hands[p].iter().map(|h| hands[1 - p].iter().position(|o| o == h).map(|i| i as u32)).collect()
        });
        let mut g = RiverGame {
            board: board.to_vec(),
            hands,
            weights,
            starting_pot,
            rake_rate,
            rake_cap,
            strength,
            cards,
            sorted,
            sorted_str,
            sorted_cards,
            same,
            normalizer: 0.0,
        };
        let compat = g.compatible_weight(0, &g.weights[1]);
        g.normalizer = compat.iter().zip(&g.weights[0]).map(|(&c, &w)| c * w as f64).sum();
        if g.normalizer <= 0.0 {
            return Err("ranges have no compatible combos".into());
        }
        Ok(g)
    }

    /// For each hand of `p`: total opponent reach over combos that share no card with it.
    pub fn compatible_weight(&self, p: usize, opp_reach: &[f32]) -> Vec<f64> {
        let mut out = vec![0.0; self.hands[p].len()];
        self.compatible_scaled(p, opp_reach, 1.0, &mut out);
        out.iter().map(|&x| x as f64).collect()
    }

    /// `out[h] = scale * compatible opponent reach of h` (fold terminals).
    fn compatible_scaled(&self, p: usize, opp_reach: &[f32], scale: f64, out: &mut [f32]) {
        let o = 1 - p;
        let mut total = 0.0f64;
        let mut per_card = [0.0f64; 52];
        for (i, &r) in opp_reach.iter().enumerate() {
            let [a, b] = self.cards[o][i];
            total += r as f64;
            per_card[a as usize] += r as f64;
            per_card[b as usize] += r as f64;
        }
        for (h, out) in out.iter_mut().enumerate() {
            let [a, b] = self.cards[p][h];
            let same = self.same[p][h].map_or(0.0, |j| opp_reach[j as usize] as f64);
            *out = (scale * (total - per_card[a as usize] - per_card[b as usize] + same)) as f32;
        }
    }

    pub fn strength(&self, p: usize) -> &[u16] {
        &self.strength[p]
    }
}

impl Game for RiverGame {
    fn num_hands(&self, p: usize) -> usize {
        self.hands[p].len()
    }

    fn initial_reach(&self, p: usize) -> &[f32] {
        &self.weights[p]
    }

    fn normalizer(&self) -> f64 {
        self.normalizer
    }

    fn zero_sum(&self) -> bool {
        self.rake_rate <= 0.0 || self.rake_cap <= 0.0
    }

    fn terminal_values(&self, t: &Terminal, trav: usize, opp_reach: &[f32], out: &mut [f32]) {
        let (win, lose, tie) = t.payoffs(self.rake_rate, self.rake_cap);
        if let Some(folder) = t.folder {
            let pay = if folder == trav { lose } else { win };
            self.compatible_scaled(trav, opp_reach, pay, out);
            return;
        }
        // Showdown: sweep both players' hands in strength order. For each traverser hand, the
        // opponent reach strictly below (above) it, minus the combos sharing one of its cards.
        // The identical combo always ties, so it never needs correcting in these two sums.
        // With ties paying something (rake), add tie * (compatible - below - above).
        let opp = 1 - trav;
        let (ti, tstr, tc) = (&self.sorted[trav], &self.sorted_str[trav], &self.sorted_cards[trav]);
        let (oi, ostr, oc) = (&self.sorted[opp], &self.sorted_str[opp], &self.sorted_cards[opp]);
        if tie != 0.0 {
            self.compatible_scaled(trav, opp_reach, tie, out);
        } else {
            out.iter_mut().for_each(|x| *x = 0.0);
        }
        let n = oi.len();
        let mut sum = 0.0f64;
        let mut card = [0.0f64; 52];
        let mut j = 0;
        for k in 0..ti.len() {
            let s = tstr[k];
            while j < n && ostr[j] < s {
                let r = opp_reach[oi[j] as usize] as f64;
                sum += r;
                card[oc[j][0] as usize] += r;
                card[oc[j][1] as usize] += r;
                j += 1;
            }
            let [a, b] = tc[k];
            out[ti[k] as usize] += ((win - tie) * (sum - card[a as usize] - card[b as usize])) as f32;
        }
        sum = 0.0;
        card = [0.0; 52];
        j = n;
        for k in (0..ti.len()).rev() {
            let s = tstr[k];
            while j > 0 && ostr[j - 1] > s {
                let r = opp_reach[oi[j - 1] as usize] as f64;
                sum += r;
                card[oc[j - 1][0] as usize] += r;
                card[oc[j - 1][1] as usize] += r;
                j -= 1;
            }
            let [a, b] = tc[k];
            out[ti[k] as usize] += ((lose - tie) * (sum - card[a as usize] - card[b as usize])) as f32;
        }
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;
    use crate::cards::parse_cards;

    fn cfg(bet: &str, raise: &str, stack: i64) -> TreeConfig {
        let s = StreetSizes { bet: parse_sizes(bet, false).unwrap(), raise: parse_sizes(raise, true).unwrap() };
        TreeConfig {
            starting_pot: 100,
            effective_stack: stack,
            sizes: [s.clone(), s],
            add_allin_threshold: 0.0,
            force_allin_threshold: 0.0,
            max_raises: None,
        }
    }

    #[test]
    fn tree_shapes() {
        // one bet, no raises: X-X, X-B-F, X-B-C, B-F, B-C -> 2 + 2 + ... nodes
        let t = cfg("50%", "", 1000).build_river();
        assert_eq!(t.actions, vec![Action::Check, Action::Bet(50)]);
        assert_eq!(t.count_nodes(), 9);
        // raises 3x until all-in at 1000: 50 -> 150 -> 450 -> all-in 1000
        let t = cfg("50%", "3x", 1000).build_river();
        let b = &t.children[1];
        assert_eq!(b.actions, vec![Action::Fold, Action::Call, Action::Raise(150)]);
        let r = &b.children[2];
        assert_eq!(r.actions, vec![Action::Fold, Action::Call, Action::Raise(450)]);
        let r2 = &r.children[2];
        assert_eq!(r2.actions, vec![Action::Fold, Action::Call, Action::AllIn(1000)]);
        assert_eq!(r2.children[2].actions, vec![Action::Fold, Action::Call]);
        // add all-in threshold, force all-in
        let mut c = cfg("75%", "3x", 150);
        c.add_allin_threshold = 1.5; // all-in 150 <= 1.5 x pot 100
        assert_eq!(c.build_river().actions, vec![Action::Check, Action::Bet(75), Action::AllIn(150)]);
        c.add_allin_threshold = 1.4;
        assert_eq!(c.build_river().actions, vec![Action::Check, Action::Bet(75)]);
        c.force_allin_threshold = 0.5; // 75 bet leaves 75 behind vs pot 250 after the call -> forced
        assert_eq!(c.build_river().actions, vec![Action::Check, Action::AllIn(150)]);
    }

    #[test]
    fn showdown_sweep_matches_bruteforce() {
        let board = parse_cards("Ks7d2c5h3s").unwrap();
        let r0 = Range::parse("22+,A2s+,K9o+,QTs,JTs,T9s,87s,76s,65s,54s:0.5,A4o").unwrap();
        let r1 = Range::parse("33+,A5s+,KTs+,QJs,AJo+,Ks5d,4c4d:0.3").unwrap();
        let g = RiverGame::new(&board, [&r0, &r1], 100.0, 0.05, 3.0).unwrap();
        let mut x: u32 = 12345;
        for trav in 0..2 {
            let opp = 1 - trav;
            let reach: Vec<f32> = (0..g.num_hands(opp))
                .map(|_| {
                    x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                    (x >> 8) as f32 / (1u32 << 24) as f32
                })
                .collect();
            for t in [
                Terminal { folder: None, contrib: [80.0, 80.0] },
                Terminal { folder: Some(trav), contrib: [70.0, 70.0] },
                Terminal { folder: Some(opp), contrib: [60.0, 90.0] },
            ] {
                let mut fast = vec![0.0; g.num_hands(trav)];
                g.terminal_values(&t, trav, &reach, &mut fast);
                let (win, lose, tie) = t.payoffs(g.rake_rate, g.rake_cap);
                for h in 0..g.num_hands(trav) {
                    let mut v = 0.0f64;
                    for o in 0..g.num_hands(opp) {
                        if g.hands[trav][h].mask() & g.hands[opp][o].mask() != 0 {
                            continue;
                        }
                        let pay = match t.folder {
                            Some(f) if f == trav => lose,
                            Some(_) => win,
                            None => match g.strength[trav][h].cmp(&g.strength[opp][o]) {
                                std::cmp::Ordering::Greater => win,
                                std::cmp::Ordering::Less => lose,
                                std::cmp::Ordering::Equal => tie,
                            },
                        };
                        v += reach[o] as f64 * pay;
                    }
                    assert!((v - fast[h] as f64).abs() < 1e-3 * (1.0 + v.abs()), "{t:?} hand {h}: {v} vs {}", fast[h]);
                }
            }
        }
    }
}
