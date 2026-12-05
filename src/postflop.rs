//! Heads-up postflop solver for flop, turn or river starts (M2).
//!
//! Layout: the betting tree (`tree::ActionTree`) is shared by every runout. Each decision node
//! owns one storage row per *runout slot* of its street (1 slot on the starting street, one per
//! canonical next card, one per canonical (turn, river) pair). Each row holds `[action][hand]`
//! numbers for the acting player, over that player's full hand list; hands blocked by the board
//! dealt so far simply stay at zero.
//!
//! Chance nodes deal every canonical card (in parallel). Exact suit isomorphism: two suits are
//! interchangeable at a deal when swapping them leaves the starting board, every card dealt
//! since, and both ranges unchanged. Then the subtree after (rank, suit 2) is the mirror image of
//! the subtree after (rank, suit 1): we solve one and add its values with the hands' suits swapped.

use crate::cards::{bit, Card, CardSet, Hole};
use crate::cfr::Action;
use crate::eval::Hand;
use crate::range::Range;
use crate::store::{Discount, Precision, Row, Store};
use crate::tree::{ActionTree, Kind, TreeConfig};
use rayon::prelude::*;
use std::collections::HashMap;

/// Suit transpositions (s1 < s2) in a fixed order.
pub const TAUS: [(u8, u8); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

/// Smallest compatible share of the opponent's reach for which a per-hand EV is reported.
pub const MIN_COMPAT: f64 = 1e-4;

fn tau_index(a: u8, b: u8) -> usize {
    let (a, b) = if a < b { (a, b) } else { (b, a) };
    TAUS.iter().position(|&t| t == (a, b)).unwrap()
}

thread_local! {
    /// per-thread scratch for the showdown kernel (prefix, per-card prefix)
    static SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

pub fn swap_card(c: Card, tau: (u8, u8)) -> Card {
    let s = c & 3;
    let ns = if s == tau.0 {
        tau.1
    } else if s == tau.1 {
        tau.0
    } else {
        s
    };
    (c & !3) | ns
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dcfr {
    pub alpha: f64,
    pub beta: f64,
    pub gamma: f64,
    /// restart the strategy average at iterations 4, 16, 64, ... (b-inary's scheme)
    pub reset_pow4: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Algorithm {
    Cfr,
    CfrPlus,
    Dcfr(Dcfr),
}

impl Algorithm {
    /// Default: gamma 3 measured best or tied on river, turn and flop (M2 sweep, engine/LOG.md).
    pub const DCFR: Algorithm = Algorithm::Dcfr(Dcfr { alpha: 1.5, beta: 0.0, gamma: 3.0, reset_pow4: false });
    pub const DCFR_PAPER: Algorithm = Algorithm::Dcfr(Dcfr { alpha: 1.5, beta: 0.0, gamma: 2.0, reset_pow4: false });
    pub const BINARY: Algorithm = Algorithm::Dcfr(Dcfr { alpha: 1.5, beta: 0.0, gamma: 3.0, reset_pow4: true });

    pub fn parse(s: &str) -> Option<Algorithm> {
        match s.to_ascii_lowercase().as_str() {
            "cfr" | "vanilla" => Some(Algorithm::Cfr),
            "cfr+" | "cfrplus" | "cfr_plus" => Some(Algorithm::CfrPlus),
            "dcfr" => Some(Algorithm::DCFR),
            "dcfr-paper" => Some(Algorithm::DCFR_PAPER),
            "dcfr-binary" | "binary" => Some(Algorithm::BINARY),
            _ => None,
        }
    }

    /// Discounts for iteration `t` (1-based); they apply to what was accumulated before it.
    pub fn discount(&self, t: u32) -> Discount {
        let seed = t as u64;
        match *self {
            Algorithm::Cfr => Discount { pos: 1.0, neg: 1.0, floor: false, strat_decay: 1.0, weight: 1.0, seed },
            Algorithm::CfrPlus => Discount { pos: 1.0, neg: 1.0, floor: true, strat_decay: 1.0, weight: t as f32, seed },
            Algorithm::Dcfr(p) => {
                let prev = (t - 1) as f64;
                let pa = prev.powf(p.alpha);
                let pb = prev.powf(p.beta);
                let g = if p.reset_pow4 {
                    // iterations since the last power of 4 (0-based count); 0 => reset
                    let tz = t - 1;
                    let base = if tz == 0 { 0 } else { 1u32 << ((31 - tz.leading_zeros()) & !1) };
                    let k = (tz - base) as f64;
                    (k / (k + 1.0)).powf(p.gamma)
                } else if t == 1 {
                    0.0
                } else {
                    (prev / t as f64).powf(p.gamma)
                };
                Discount {
                    pos: (pa / (pa + 1.0)) as f32,
                    neg: if t == 1 { 0.5 } else { (pb / (pb + 1.0)) as f32 },
                    floor: false,
                    strat_decay: g as f32,
                    weight: 1.0,
                    seed,
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub algorithm: Algorithm,
    pub precision: Precision,
    pub isomorphism: bool,
    pub skip_zero_reach: bool,
    /// accumulate the plain current strategy (b-inary) instead of reach-weighted (CFR theory)
    pub unweighted_average: bool,
    /// reuse per-thread scratch buffers in the showdown kernel
    pub scratch: bool,
    /// rows after a dealt card store only the hands that card does not block
    pub compact_hands: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { algorithm: Algorithm::DCFR, precision: Precision::F32, isomorphism: true, skip_zero_reach: true, unweighted_average: false, scratch: true, compact_hands: false }
    }
}

/// One dealt card: storage slot of the subtree below, and the mirror cards it stands for.
#[derive(Clone, Debug)]
pub struct Deal {
    pub card: Card,
    pub slot: u32,
    /// (mirror card, transposition index)
    pub orbit: Vec<(Card, u8)>,
}

/// Both players' valid hands on one complete board, sorted by strength.
struct ShowdownBoard {
    /// per player: valid hands in strength order, and per card the positions of its hands
    side: [SideLists; 2],
    /// per player (as traverser): lookups into the *other* player's lists
    trav: [Vec<TravEntry>; 2],
}

struct SideLists {
    idx: Vec<u32>,
    card_off: [u32; 53],
    card_pos: Vec<u16>,
    /// opponent hand index of each `card_pos` entry (idx[card_pos[k]]), read straight from the reach
    card_hand: Vec<u16>,
}

/// For one traverser hand `h` (cards a, b): how many opponent hands are weaker (`lt`) or not
/// stronger (`le`), overall and within the lists of hands holding card a / card b.
#[derive(Clone, Copy)]
struct TravEntry {
    h: u32,
    /// index of the identical combo in the opponent's hand list (u32::MAX: none)
    same: u32,
    lt: u16,
    le: u16,
    /// absolute indices into the per-card prefix array q (block start of the card + count),
    /// and the end of each card's block (= that card's total)
    qa_lt: u16,
    qa_le: u16,
    qb_lt: u16,
    qb_le: u16,
    qa_end: u16,
    qb_end: u16,
}

fn build_showdown_board(bm: CardSet, hands: &[Vec<Hole>; 2], masks: &[Vec<CardSet>; 2], same: &[Vec<u32>; 2]) -> ShowdownBoard {
    let bh = (0..52u8).filter(|&c| bm & bit(c) != 0).fold(Hand::EMPTY, |h, c| h.add_card(c));
    let sorted: [Vec<(u16, u32)>; 2] = std::array::from_fn(|p| {
        let mut v: Vec<(u16, u32)> = (0..hands[p].len())
            .filter(|&i| masks[p][i] & bm == 0)
            .map(|i| (bh.add_card(hands[p][i].0).add_card(hands[p][i].1).eval7(), i as u32))
            .collect();
        v.sort_unstable();
        v
    });
    let side: [SideLists; 2] = std::array::from_fn(|p| {
        let v = &sorted[p];
        let mut lists: Vec<Vec<u16>> = vec![Vec::new(); 52];
        for (j, &(_, i)) in v.iter().enumerate() {
            let h = hands[p][i as usize];
            lists[h.0 as usize].push(j as u16);
            lists[h.1 as usize].push(j as u16);
        }
        let mut card_off = [0u32; 53];
        for c in 0..52 {
            card_off[c + 1] = card_off[c] + lists[c].len() as u32;
        }
        let idx: Vec<u32> = v.iter().map(|x| x.1).collect();
        let card_pos = lists.concat();
        let card_hand = card_pos.iter().map(|&j| idx[j as usize] as u16).collect();
        SideLists { idx, card_off, card_pos, card_hand }
    });
    let trav: [Vec<TravEntry>; 2] = std::array::from_fn(|p| {
        let o = 1 - p;
        let ostr: Vec<u16> = sorted[o].iter().map(|x| x.0).collect();
        let sd = &side[o];
        let in_card = |c: u8, pred: &dyn Fn(u16) -> bool| -> u16 {
            let l = &sd.card_pos[sd.card_off[c as usize] as usize..sd.card_off[c as usize + 1] as usize];
            l.partition_point(|&j| pred(ostr[j as usize])) as u16
        };
        sorted[p]
            .iter()
            .map(|&(s, i)| {
                let h = hands[p][i as usize];
                let base = |c: u8| (sd.card_off[c as usize] + c as u32) as u16;
                let len = |c: u8| (sd.card_off[c as usize + 1] - sd.card_off[c as usize]) as u16;
                TravEntry {
                    h: i,
                    same: same[p][i as usize],
                    lt: ostr.partition_point(|&x| x < s) as u16,
                    le: ostr.partition_point(|&x| x <= s) as u16,
                    qa_lt: base(h.0) + in_card(h.0, &|x| x < s),
                    qa_le: base(h.0) + in_card(h.0, &|x| x <= s),
                    qb_lt: base(h.1) + in_card(h.1, &|x| x < s),
                    qb_le: base(h.1) + in_card(h.1, &|x| x <= s),
                    qa_end: base(h.0) + len(h.0),
                    qb_end: base(h.1) + len(h.1),
                }
            })
            .collect()
    });
    ShowdownBoard { side, trav }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Ctx {
    pub(crate) board: CardSet,
    pub(crate) level: u8,
    pub(crate) slot: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Cfr,
    BestResponse,
    Average,
    /// warm start: play the current (seeded) strategy, rescale seeded regret rows (see warm.rs)
    WarmInit,
}

pub struct Spec<'a> {
    pub board: &'a [Card],
    pub ranges: [&'a Range; 2],
    /// hand sets that suit swaps must also preserve (node-lock hand classes)
    pub symmetric_extra: &'a [Range],
    pub tree: TreeConfig,
    pub rake_rate: f64,
    pub rake_cap: f64,
    pub options: Options,
}

pub struct PostflopGame {
    pub tree: ActionTree,
    pub board: Vec<Card>,
    pub hands: [Vec<Hole>; 2],
    pub weights: [Vec<f32>; 2],
    pub(crate) masks: [Vec<CardSet>; 2],
    pub(crate) cards: [Vec<[u8; 2]>; 2],
    pub same: [Vec<u32>; 2],
    pub with_card: [Vec<Vec<u32>>; 2],
    /// hand index after a suit swap, per player and transposition (None: swap not a symmetry)
    pub perm: [[Option<Vec<u32>>; 6]; 2],
    pub deal1: Vec<Deal>,
    pub deal2: Vec<Vec<Deal>>,
    boards: Vec<ShowdownBoard>,
    pub board_of_slot: Vec<u32>,
    pub(crate) ones: [Vec<f32>; 2],
    /// decision nodes whose subtree deals a card: their children run in parallel
    pub(crate) par_node: Vec<bool>,
    /// per tree node: (arena offset, first row id); rows of a node are `slots x na x nh`
    pub(crate) node_store: Vec<(usize, usize)>,
    /// number of runout slots per street level (0 = starting street)
    pub level_slots: [usize; 3],
    pub store: Store,
    pub starting_pot: f64,
    pub rake_rate: f64,
    pub rake_cap: f64,
    pub options: Options,
    pub(crate) normalizer: f64,
    pub iteration: u32,
    pub stored_values: usize,
    /// rows seeded by a warm start (indexed by row id) and the trust multiplier
    pub(crate) warm_rows: Vec<bool>,
    pub(crate) warm_trust: f32,
    pub(crate) warm_avg_weight: f32,
    /// compact rows: per player, per street level, per slot: valid hand indices and prefix of counts
    pub(crate) valid: [[Vec<Vec<u32>>; 3]; 2],
    valid_prefix: [[Vec<usize>; 3]; 2],
    /// node locks per row id
    pub(crate) locks: HashMap<usize, LockRow>,
    /// per player, street level and slot: hand orbits (size > 1) under the suit swaps that still hold
    /// there (none on the final street, where no card is dealt any more)
    orbits: [[Vec<Vec<Vec<u32>>>; 3]; 2],
}

/// Memory needed by a spot, before allocating it.
pub struct Estimate {
    pub values: usize,
    pub rows: usize,
    pub bytes: usize,
}

impl PostflopGame {
    pub fn new(spec: Spec) -> Result<PostflopGame, String> {
        let board = spec.board.to_vec();
        let start = match board.len() {
            3 => 0,
            4 => 1,
            5 => 2,
            n => return Err(format!("board must have 3, 4 or 5 cards, got {n}")),
        };
        if spec.tree.start_street != start {
            return Err("tree start street does not match the board".into());
        }
        let board_mask: CardSet = board.iter().fold(0, |m, &c| m | bit(c));
        let mut hands: [Vec<Hole>; 2] = [vec![], vec![]];
        let mut weights: [Vec<f32>; 2] = [vec![], vec![]];
        for p in 0..2 {
            for (h, w) in spec.ranges[p].combos() {
                if h.mask() & board_mask == 0 {
                    hands[p].push(h);
                    weights[p].push(w);
                }
            }
            if hands[p].is_empty() {
                return Err(format!("{} range is empty after removing board cards", ["OOP", "IP"][p]));
            }
        }
        let masks: [Vec<CardSet>; 2] = std::array::from_fn(|p| hands[p].iter().map(|h| h.mask()).collect());
        let cards: [Vec<[u8; 2]>; 2] = std::array::from_fn(|p| hands[p].iter().map(|h| [h.0, h.1]).collect());
        let index_of = |p: usize| -> std::collections::HashMap<Hole, u32> {
            hands[p].iter().enumerate().map(|(i, &h)| (h, i as u32)).collect()
        };
        let idx = [index_of(0), index_of(1)];
        let same: [Vec<u32>; 2] = std::array::from_fn(|p| {
            hands[p].iter().map(|h| *idx[1 - p].get(h).unwrap_or(&u32::MAX)).collect()
        });
        let with_card: [Vec<Vec<u32>>; 2] = std::array::from_fn(|p| {
            let mut v = vec![Vec::new(); 52];
            for (i, h) in hands[p].iter().enumerate() {
                v[h.0 as usize].push(i as u32);
                v[h.1 as usize].push(i as u32);
            }
            v
        });
        let allowed = allowed_swaps(spec.ranges, spec.symmetric_extra, spec.options.isomorphism);
        let perm: [[Option<Vec<u32>>; 6]; 2] = std::array::from_fn(|p| {
            std::array::from_fn(|t| {
                allowed[t].then(|| {
                    hands[p]
                        .iter()
                        .map(|h| {
                            let m = Hole::new(swap_card(h.0, TAUS[t]), swap_card(h.1, TAUS[t]));
                            *idx[p].get(&m).unwrap_or(&u32::MAX)
                        })
                        .collect()
                })
            })
        });

        let (deal1, deal2) = plan_deals(board_mask, start, &allowed);
        let level_slots = [1, deal1.len().max(1), deal2.iter().map(Vec::len).sum::<usize>().max(1)];

        // Showdown boards, one per final slot.
        let final_boards: Vec<CardSet> = match start {
            2 => vec![board_mask],
            1 => deal1.iter().map(|d| board_mask | bit(d.card)).collect(),
            _ => deal1
                .iter()
                .zip(&deal2)
                .flat_map(|(d1, v)| v.iter().map(move |d2| board_mask | bit(d1.card) | bit(d2.card)))
                .collect(),
        };
        // one showdown board per distinct card set ((t, r) and (r, t) share one)
        let mut board_index: std::collections::HashMap<CardSet, u32> = std::collections::HashMap::new();
        let mut distinct: Vec<CardSet> = Vec::new();
        let board_of_slot: Vec<u32> = final_boards
            .iter()
            .map(|&bm| {
                *board_index.entry(bm).or_insert_with(|| {
                    distinct.push(bm);
                    distinct.len() as u32 - 1
                })
            })
            .collect();
        let boards: Vec<ShowdownBoard> = distinct.par_iter().map(|&bm| build_showdown_board(bm, &hands, &masks, &same)).collect();

        let tree = spec.tree.build();
        let mut par_node = vec![false; tree.nodes.len()];
        for i in (0..tree.nodes.len()).rev() {
            let n = &tree.nodes[i];
            par_node[i] = n.kind == Kind::Chance || n.children().any(|c| par_node[c]);
        }
        let est = estimate_tree(&tree, [hands[0].len(), hands[1].len()], level_slots, spec.options.precision);
        // dealt cards per slot and level (for compact rows)
        let slot_masks: [Vec<CardSet>; 3] = [
            vec![0],
            deal1.iter().map(|d| bit(d.card)).collect(),
            deal1.iter().zip(&deal2).flat_map(|(d1, v)| v.iter().map(move |d2| bit(d1.card) | bit(d2.card))).collect(),
        ];
        let compact = spec.options.compact_hands;
        let valid: [[Vec<Vec<u32>>; 3]; 2] = std::array::from_fn(|p| {
            std::array::from_fn(|lvl| {
                if !compact || lvl == 0 {
                    return Vec::new();
                }
                slot_masks[lvl]
                    .iter()
                    .map(|&m| (0..hands[p].len() as u32).filter(|&h| masks[p][h as usize] & m == 0).collect())
                    .collect()
            })
        });
        let valid_prefix: [[Vec<usize>; 3]; 2] = std::array::from_fn(|p| {
            std::array::from_fn(|lvl| {
                let mut v = vec![0usize];
                for l in &valid[p][lvl] {
                    v.push(v.last().unwrap() + l.len());
                }
                v
            })
        });
        let mut node_store = vec![(0usize, 0usize); tree.nodes.len()];
        let (mut off, mut rows) = (0usize, 0usize);
        for (i, n) in tree.nodes.iter().enumerate() {
            if let Kind::Decision(p) = n.kind {
                let lvl = n.street as usize - start;
                let slots = level_slots[lvl];
                node_store[i] = (off, rows);
                let hand_slots = if compact && lvl > 0 { valid_prefix[p as usize][lvl][slots] } else { slots * hands[p as usize].len() };
                off += n.num_children as usize * hand_slots;
                rows += slots;
            }
        }
        if !compact {
            debug_assert_eq!(off, est.values);
        }
        let store = Store::new(spec.options.precision, off, rows);
        let orbits: [[Vec<Vec<Vec<u32>>>; 3]; 2] = std::array::from_fn(|p| {
            std::array::from_fn(|lvl| {
                if lvl + start >= 2 {
                    return Vec::new();
                }
                // suits of the cards dealt so far, per slot
                let fixed: Vec<u8> = if lvl == 0 { vec![0] } else { deal1.iter().map(|d| 1 << (d.card & 3)).collect() };
                fixed.iter().map(|&f| hand_orbits(&perm[p], hands[p].len(), &suit_classes(board_mask, f, &allowed))).collect()
            })
        });
        let ones = [vec![1.0; hands[0].len()], vec![1.0; hands[1].len()]];
        let mut g = PostflopGame {
            tree,
            board,
            hands,
            weights,
            masks,
            cards,
            same,
            with_card,
            perm,
            deal1,
            deal2,
            boards,
            board_of_slot,
            ones,
            par_node,
            node_store,
            level_slots,
            store,
            starting_pot: spec.tree.starting_pot as f64,
            rake_rate: spec.rake_rate,
            rake_cap: spec.rake_cap,
            options: spec.options,
            normalizer: 0.0,
            iteration: 0,
            stored_values: off,
            warm_rows: Vec::new(),
            warm_trust: 0.0,
            warm_avg_weight: 0.0,
            valid,
            valid_prefix,
            locks: HashMap::new(),
            orbits,
        };
        let compat = g.compatible(0, &g.weights[1].clone(), board_mask);
        g.normalizer = compat.iter().zip(&g.weights[0]).map(|(&c, &w)| c as f64 * w as f64).sum();
        if g.normalizer <= 0.0 {
            return Err("ranges have no compatible combos".into());
        }
        Ok(g)
    }

    pub fn num_hands(&self, p: usize) -> usize {
        self.hands[p].len()
    }

    pub(crate) fn start_mask(&self) -> CardSet {
        self.board.iter().fold(0, |m, &c| m | bit(c))
    }

    pub fn row(&self, node: usize, slot: u32) -> Row {
        let n = &self.tree.nodes[node];
        let p = match n.kind {
            Kind::Decision(p) => p as usize,
            _ => unreachable!(),
        };
        let na = n.num_children as usize;
        let (off, id) = self.node_store[node];
        let lvl = n.street as usize - self.tree.start_street;
        if lvl > 0 && !self.valid[p][lvl].is_empty() {
            let nh = self.valid[p][lvl][slot as usize].len();
            return Row { id: id + slot as usize, off: off + na * self.valid_prefix[p][lvl][slot as usize], na, nh };
        }
        let nh = self.hands[p].len();
        Row { id: id + slot as usize, off: off + slot as usize * na * nh, na, nh }
    }

    /// Valid hand indices of a compact row (None: the row covers all hands).
    pub fn valid_idx(&self, node: usize, slot: u32) -> Option<&[u32]> {
        let n = &self.tree.nodes[node];
        let Kind::Decision(p) = n.kind else { return None };
        let lvl = n.street as usize - self.tree.start_street;
        if lvl > 0 && !self.valid[p as usize][lvl].is_empty() {
            Some(&self.valid[p as usize][lvl][slot as usize])
        } else {
            None
        }
    }

    /// Current or average strategy of a row as a full `[action][hand]` array (blocked hands uniform).
    pub(crate) fn strategy_full(&self, row: Row, vidx: Option<&[u32]>, nt: usize, average: bool) -> Vec<f32> {
        let mut c = vec![0.0f32; row.len()];
        if average {
            self.store.average_strategy(row, &mut c);
        } else {
            self.store.current_strategy(row, &mut c);
        }
        let mut f = match vidx {
            None => c,
            Some(ix) => {
                let mut f = vec![1.0 / row.na as f32; row.na * nt];
                for (fr, cr) in f.chunks_exact_mut(nt).zip(c.chunks_exact(row.nh)) {
                    for (&h, &x) in ix.iter().zip(cr) {
                        fr[h as usize] = x;
                    }
                }
                f
            }
        };
        self.apply_lock(row.id, &mut f, nt);
        f
    }

    /// Hand orbits (size > 1) averaged by `average_full` at a street level and slot; empty on the river.
    pub fn orbits(&self, p: usize, level: usize, slot: u32) -> &[Vec<u32>] {
        self.orbits[p][level].get(slot as usize).map_or(&[], Vec::as_slice)
    }

    /// Average strategy of a row as a full `[action][nt]` array, averaged over each hand's suit orbit.
    ///
    /// A mirrored runout reuses the value of its canonical one, which is exact only if the reaches are
    /// suit-symmetric. Equivalent hands have the same exact strategy, but rounding (amplified on
    /// indifferent hands, coarse in 16 bits) lets the stored ones drift apart, so every evaluation of
    /// the average profile (EVs, best responses, dumps) plays and reports the symmetrised one.
    pub fn average_full(&self, id: usize, slot: u32) -> Vec<f32> {
        let row = self.row(id, slot);
        let Kind::Decision(p) = self.tree.nodes[id].kind else { unreachable!() };
        let p = p as usize;
        let nt = self.hands[p].len();
        let mut f = self.strategy_full(row, self.valid_idx(id, slot), nt, true);
        let lvl = self.tree.nodes[id].street as usize - self.tree.start_street;
        let orbits = self.orbits(p, lvl, slot);
        for fr in f.chunks_exact_mut(nt) {
            for o in orbits {
                let m = o.iter().map(|&h| fr[h as usize]).sum::<f32>() / o.len() as f32;
                o.iter().for_each(|&h| fr[h as usize] = m);
            }
        }
        f
    }

    /// Overwrite locked hands of a full `[action][nt]` strategy with their locked play.
    #[inline]
    pub(crate) fn apply_lock(&self, row_id: usize, full: &mut [f32], nt: usize) {
        if self.locks.is_empty() {
            return;
        }
        if let Some(l) = self.locks.get(&row_id) {
            let nk = l.hands.len();
            for (a, fr) in full.chunks_exact_mut(nt).enumerate() {
                for (k, &h) in l.hands.iter().enumerate() {
                    fr[h as usize] = l.strat[a * nk + k];
                }
            }
        }
    }

    fn is_locked(&self, row_id: usize) -> bool {
        !self.locks.is_empty() && self.locks.contains_key(&row_id)
    }

    /// Install node locks (replacing any earlier ones). Returns the number of locked rows.
    pub fn set_locks(&mut self, locks: &[Lock]) -> Result<usize, String> {
        let mut per_row: HashMap<usize, std::collections::BTreeMap<u32, Vec<f32>>> = HashMap::new();
        for l in locks {
            let n = self.tree.nodes.get(l.node).ok_or("lock: node out of range")?;
            let Kind::Decision(p) = n.kind else { return Err("lock: not a decision node".into()) };
            let na = n.num_children as usize;
            let k = l.hands.len();
            if l.strategy.len() != na && l.strategy.len() != na * k {
                return Err(format!("lock: strategy has {} values, node has {na} actions", l.strategy.len()));
            }
            if let Some(&h) = l.hands.iter().find(|&&h| h as usize >= self.hands[p as usize].len()) {
                return Err(format!("lock: hand index {h} out of range"));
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
                let row = self.row(l.node, slot);
                let m = per_row.entry(row.id).or_default();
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
                (id, LockRow { hands, strat })
            })
            .collect();
        Ok(self.locks.len())
    }

    fn zero_sum(&self) -> bool {
        self.rake_rate <= 0.0 || self.rake_cap <= 0.0
    }

    /// For each hand of `p` (0 if blocked by `board`): opponent reach on combos sharing no card.
    pub(crate) fn compatible(&self, p: usize, opp_reach: &[f32], board: CardSet) -> Vec<f32> {
        let mut out = vec![0.0; self.hands[p].len()];
        self.compatible_scaled(p, opp_reach, board, 1.0, &mut out);
        out
    }

    /// Opponent reach compatible with each hand of `p` as a plain f64 sum: no subtraction, so a hand
    /// that blocks every opponent combo gets exactly 0 (`compatible` leaves a rounding residue there).
    pub(crate) fn compatible_exact(&self, p: usize, opp_reach: &[f32], board: CardSet) -> Vec<f64> {
        let opp: Vec<(CardSet, f64)> = self.masks[1 - p].iter().zip(opp_reach).filter(|x| *x.1 > 0.0).map(|(&m, &r)| (m, r as f64)).collect();
        self.masks[p]
            .iter()
            .map(|&m| if m & board != 0 { 0.0 } else { opp.iter().filter(|x| x.0 & m == 0).map(|x| x.1).sum() })
            .collect()
    }

    /// Counterfactual values -> per-hand EVs (pot-share chips): value / compatible opponent reach
    /// (`compatible_exact`). NaN where that reach is 0 or below `MIN_COMPAT` of `total`, the opponent's
    /// reach at the node: values are f32 differences of sums of that size, so rounding would dominate.
    pub(crate) fn hand_evs(&self, cfv: &[f32], compat: &[f64], total: f64) -> Vec<f64> {
        let half = self.starting_pot / 2.0;
        cfv.iter().zip(compat).map(|(&v, &c)| if c > 0.0 && c >= MIN_COMPAT * total { v as f64 / c + half } else { f64::NAN }).collect()
    }

    /// Opponent reach summed per card: independent gathers over each card's hand list, so no
    /// read-modify-write chain through a shared 52-entry array (that chain stalled ARM cores).
    #[inline]
    fn card_sums(&self, o: usize, opp_reach: &[f32]) -> (f32, [f32; 52]) {
        let total: f32 = opp_reach.iter().sum();
        let mut per_card = [0.0f32; 52];
        for (c, list) in self.with_card[o].iter().enumerate() {
            let mut acc = 0.0f32;
            for &h in list {
                acc += opp_reach[h as usize];
            }
            per_card[c] = acc;
        }
        (total, per_card)
    }

    fn compatible_scaled(&self, p: usize, opp_reach: &[f32], board: CardSet, scale: f64, out: &mut [f32]) {
        let o = 1 - p;
        let scale32 = scale as f32;
        let (total, per_card) = self.card_sums(o, opp_reach);
        for (h, out) in out.iter_mut().enumerate() {
            if self.masks[p][h] & board != 0 {
                *out = 0.0;
                continue;
            }
            let [a, b] = self.cards[p][h];
            let j = self.same[p][h];
            let same = if j == u32::MAX { 0.0 } else { opp_reach[j as usize] };
            *out = scale32 * (total - per_card[a as usize] - per_card[b as usize] + same);
        }
    }

    /// Showdown values on a complete board from prefix sums (no sequential sweep):
    ///   below(h) = weaker opponent reach compatible with h,
    ///   le(h)    = not-stronger compatible reach, above(h) = compatible(h) - le(h),
    /// each read as prefix(all) - prefix(card a) - prefix(card b) at precomputed positions.
    /// out = win * below + lose * above + tie * (le - below).
    #[allow(clippy::too_many_arguments)]
    fn showdown(&self, slot: u32, trav: usize, opp_reach: &[f32], win: f64, lose: f64, tie: f64, out: &mut [f32], fold: Option<(f64, &mut [f32])>) {
        let b = &self.boards[self.board_of_slot[slot as usize] as usize];
        let o = 1 - trav;
        let sd = &b.side[o];
        let n = sd.idx.len();
        if self.options.scratch {
            SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                let (pre, q) = &mut *sc;
                self.showdown_inner(b, sd, n, trav, opp_reach, win, lose, tie, out, fold, pre, q);
            });
        } else {
            let (mut pre, mut q) = (Vec::new(), Vec::new());
            self.showdown_inner(b, sd, n, trav, opp_reach, win, lose, tie, out, fold, &mut pre, &mut q);
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn showdown_inner(
        &self,
        b: &ShowdownBoard,
        sd: &SideLists,
        n: usize,
        trav: usize,
        opp_reach: &[f32],
        win: f64,
        lose: f64,
        tie: f64,
        out: &mut [f32],
        fold: Option<(f64, &mut [f32])>,
        pre: &mut Vec<f32>,
        q: &mut Vec<f32>,
    ) {
        pre.clear();
        pre.reserve(n + 1);
        pre.push(0.0);
        let mut acc = 0.0f32;
        pre.extend(sd.idx.iter().map(|&i| {
            acc += opp_reach[i as usize];
            acc
        }));
        let total = acc;
        // per-card prefixes, each card's block starts with a 0 at index card_off[c] + c
        q.clear();
        q.reserve(sd.card_hand.len() + 52);
        for c in 0..52 {
            let (lo, hi) = (sd.card_off[c] as usize, sd.card_off[c + 1] as usize);
            let mut acc = 0.0f32;
            q.push(0.0);
            q.extend(sd.card_hand[lo..hi].iter().map(|&h| {
                acc += opp_reach[h as usize];
                acc
            }));
        }
        let (win, lose, tie) = (win as f32, lose as f32, tie as f32);
        // the fold value next to this showdown (same reach) is fold_pay x compatible
        let (fold_pay, mut fold_vals) = match fold {
            Some((p, f)) => (p as f32, Some(f)),
            None => (0.0, None),
        };
        for e in &b.trav[trav] {
            let same_r = if e.same == u32::MAX { 0.0 } else { opp_reach[e.same as usize] };
            let below = pre[e.lt as usize] - q[e.qa_lt as usize] - q[e.qb_lt as usize];
            let le = pre[e.le as usize] - q[e.qa_le as usize] - q[e.qb_le as usize] + same_r;
            let compat = total - q[e.qa_end as usize] - q[e.qb_end as usize] + same_r;
            out[e.h as usize] = win * below + lose * (compat - le) + tie * (le - below);
            if let Some(f) = fold_vals.as_deref_mut() {
                f[e.h as usize] = fold_pay * compat;
            }
        }
    }

    pub(crate) fn walk(&self, id: usize, ctx: Ctx, trav: usize, opp: &[f32], mode: Mode, d: &Discount) -> Vec<f32> {
        let nt = self.hands[trav].len();
        let node = &self.tree.nodes[id];
        if self.options.skip_zero_reach && opp.iter().all(|&x| x == 0.0) {
            return vec![0.0; nt];
        }
        match node.kind {
            Kind::Fold(folder) => {
                let t = crate::cfr::Terminal { folder: Some(folder as usize), contrib: node.contrib };
                let (win, lose, _) = t.payoffs(self.rake_rate, self.rake_cap);
                let pay = if folder as usize == trav { lose } else { win };
                let mut out = vec![0.0; nt];
                self.compatible_scaled(trav, opp, ctx.board, pay, &mut out);
                out
            }
            Kind::Showdown => {
                let t = crate::cfr::Terminal { folder: None, contrib: node.contrib };
                let (win, lose, tie) = t.payoffs(self.rake_rate, self.rake_cap);
                let mut out = vec![0.0; nt];
                self.showdown(ctx.slot, trav, opp, win, lose, tie, &mut out, None);
                out
            }
            Kind::Chance => self.chance(id, ctx, trav, opp, mode, d),
            Kind::Decision(p) => {
                let p = p as usize;
                let row = self.row(id, ctx.slot);
                let vidx = self.valid_idx(id, ctx.slot);
                if p == trav {
                    let vals = self.trav_children(node, ctx, trav, opp, mode, d);
                    let mut value = vec![0.0f32; nt];
                    match mode {
                        Mode::BestResponse => {
                            value.iter_mut().for_each(|x| *x = f32::NEG_INFINITY);
                            for v in &vals {
                                for (o, &x) in value.iter_mut().zip(v) {
                                    *o = o.max(x);
                                }
                            }
                            // locked hands cannot deviate
                            if let Some(l) = self.locks.get(&row.id).filter(|_| !self.locks.is_empty()) {
                                let nk = l.hands.len();
                                for (k, &h) in l.hands.iter().enumerate() {
                                    value[h as usize] = vals.iter().enumerate().map(|(a, v)| l.strat[a * nk + k] * v[h as usize]).sum();
                                }
                            }
                        }
                        Mode::Cfr if self.is_locked(row.id) => {
                            let strat = self.strategy_full(row, vidx, nt, false);
                            for (s, cv) in strat.chunks_exact(nt).zip(&vals) {
                                for ((v, &s), &c) in value.iter_mut().zip(s).zip(cv) {
                                    *v += s * c;
                                }
                            }
                            match vidx {
                                None => self.store.update_regrets(row, &vals, &value, d),
                                Some(ix) => {
                                    let vc: Vec<Vec<f32>> = vals.iter().map(|v| ix.iter().map(|&h| v[h as usize]).collect()).collect();
                                    let valc: Vec<f32> = ix.iter().map(|&h| value[h as usize]).collect();
                                    self.store.update_regrets(row, &vc, &valc, d);
                                }
                            }
                        }
                        Mode::Cfr => match vidx {
                            None => value = self.store.value_and_update(row, &vals, d),
                            Some(ix) => {
                                let vc: Vec<Vec<f32>> = vals.iter().map(|v| ix.iter().map(|&h| v[h as usize]).collect()).collect();
                                let valc = self.store.value_and_update(row, &vc, d);
                                for (&h, &x) in ix.iter().zip(&valc) {
                                    value[h as usize] = x;
                                }
                            }
                        },
                        Mode::WarmInit => {
                            let strat = self.strategy_full(row, vidx, nt, false);
                            for (s, cv) in strat.chunks_exact(nt).zip(&vals) {
                                for ((v, &s), &c) in value.iter_mut().zip(s).zip(cv) {
                                    *v += s * c;
                                }
                            }
                            if self.warm_rows.get(row.id).copied().unwrap_or(false) {
                                // regrets = trust x (row's mean action-value gap) x seeded strategy:
                                // a row-wide scale keeps the mix of indifferent hands (gap ~ 0)
                                let mut gap_sum = 0.0f64;
                                let mut cnt = 0usize;
                                for cv in &vals {
                                    for (&c, &v) in cv.iter().zip(&value) {
                                        if c != 0.0 || v != 0.0 {
                                            gap_sum += (c - v).abs() as f64;
                                            cnt += 1;
                                        }
                                    }
                                }
                                let scale = self.warm_trust * (gap_sum / cnt.max(1) as f64) as f32;
                                let r: Vec<f32> = strat.iter().map(|&s| scale * s).collect();
                                let r = match vidx {
                                    Some(ix) => gather_rows(&r, nt, ix),
                                    None => r,
                                };
                                self.store.set_regrets(row, &r);
                            }
                        }
                        Mode::Average => {
                            let strat = self.average_full(id, ctx.slot);
                            for (s, cv) in strat.chunks_exact(nt).zip(&vals) {
                                for ((v, &s), &c) in value.iter_mut().zip(s).zip(cv) {
                                    *v += s * c;
                                }
                            }
                        }
                    }
                    value
                } else {
                    let no = opp.len();
                    let strat = match mode {
                        Mode::Cfr | Mode::WarmInit => self.strategy_full(row, vidx, no, false),
                        Mode::BestResponse | Mode::Average => self.average_full(id, ctx.slot),
                    };
                    if mode == Mode::WarmInit {
                        if self.warm_rows.get(row.id).copied().unwrap_or(false) {
                            // seed the average: avg_weight x opponent reach x seeded strategy
                            let w = self.warm_avg_weight;
                            let ss: Vec<f32> = strat
                                .chunks_exact(no)
                                .flat_map(|s| s.iter().zip(opp).map(move |(&s, &r)| w * r * s))
                                .collect();
                            let ss = match vidx {
                                Some(ix) => gather_rows(&ss, no, ix),
                                None => ss,
                            };
                            self.store.set_strategy_sum(row, &ss);
                        }
                    } else if mode == Mode::Cfr {
                        let w: &[f32] = if self.options.unweighted_average { &self.ones[p] } else { opp };
                        match vidx {
                            None => self.store.accumulate(row, &strat, w, d),
                            Some(ix) => {
                                let sc = gather_rows(&strat, no, ix);
                                let wc: Vec<f32> = ix.iter().map(|&h| w[h as usize]).collect();
                                self.store.accumulate(row, &sc, &wc, d);
                            }
                        }
                    }
                    let child = |(c, s): (usize, &[f32])| -> Vec<f32> {
                        let reach: Vec<f32> = opp.iter().zip(s).map(|(&o, &s)| o * s).collect();
                        self.walk(c, ctx, trav, &reach, mode, d)
                    };
                    let vals: Vec<Vec<f32>> = if self.par_node[id] {
                        let kids: Vec<(usize, &[f32])> = node.children().zip(strat.chunks_exact(no)).collect();
                        kids.into_par_iter().map(child).collect()
                    } else {
                        node.children().zip(strat.chunks_exact(no)).map(child).collect()
                    };
                    let mut value = vec![0.0f32; nt];
                    for v in &vals {
                        for (a, b) in value.iter_mut().zip(v) {
                            *a += b;
                        }
                    }
                    value
                }
            }
        }
    }

    /// Child values at the traverser's own node. A Fold next to a Call that ends in a showdown
    /// sees the same opponent reach, so both come out of one showdown pass.
    fn trav_children(&self, node: &crate::tree::TNode, ctx: Ctx, trav: usize, opp: &[f32], mode: Mode, d: &Discount) -> Vec<Vec<f32>> {
        let kids: Vec<usize> = node.children().collect();
        let nt = self.hands[trav].len();
        if kids.len() >= 2 && self.tree.nodes[kids[0]].kind == Kind::Fold(trav as u8) && self.tree.nodes[kids[1]].kind == Kind::Showdown {
            let (f, sd) = (&self.tree.nodes[kids[0]], &self.tree.nodes[kids[1]]);
            let ft = crate::cfr::Terminal { folder: Some(trav), contrib: f.contrib };
            let (_, fold_pay, _) = ft.payoffs(self.rake_rate, self.rake_cap);
            let st = crate::cfr::Terminal { folder: None, contrib: sd.contrib };
            let (win, lose, tie) = st.payoffs(self.rake_rate, self.rake_cap);
            let mut fold = vec![0.0; nt];
            let mut show = vec![0.0; nt];
            self.showdown(ctx.slot, trav, opp, win, lose, tie, &mut show, Some((fold_pay, &mut fold)));
            let mut vals = vec![fold, show];
            vals.extend(kids[2..].iter().map(|&c| self.walk(c, ctx, trav, opp, mode, d)));
            return vals;
        }
        if kids.iter().any(|&c| self.par_node[c]) {
            kids.par_iter().map(|&c| self.walk(c, ctx, trav, opp, mode, d)).collect()
        } else {
            kids.iter().map(|&c| self.walk(c, ctx, trav, opp, mode, d)).collect()
        }
    }

    fn chance(&self, id: usize, ctx: Ctx, trav: usize, opp: &[f32], mode: Mode, d: &Discount) -> Vec<f32> {
        let nt = self.hands[trav].len();
        let child = self.tree.nodes[id].first_child as usize;
        let deals: &[Deal] = if ctx.level == 0 { &self.deal1 } else { &self.deal2[ctx.slot as usize] };
        let o = 1 - trav;
        let results: Vec<Vec<f32>> = deals
            .par_iter()
            .map(|dl| {
                let mut r = opp.to_vec();
                for &h in &self.with_card[o][dl.card as usize] {
                    r[h as usize] = 0.0;
                }
                let nctx = Ctx { board: ctx.board | bit(dl.card), level: ctx.level + 1, slot: dl.slot };
                self.walk(child, nctx, trav, &r, mode, d)
            })
            .collect();
        let mut out = vec![0.0f32; nt];
        for (dl, v) in deals.iter().zip(&results) {
            for (a, &b) in out.iter_mut().zip(v) {
                *a += b;
            }
            for &(_, tau) in &dl.orbit {
                let perm = self.perm[trav][tau as usize].as_ref().expect("orbit uses an allowed swap");
                for (h, &x) in v.iter().enumerate() {
                    let m = perm[h];
                    if m != u32::MAX {
                        out[m as usize] += x;
                    } else {
                        debug_assert_eq!(x, 0.0);
                    }
                }
            }
        }
        let k = 52 - ctx.board.count_ones() as i32 - 4;
        let inv = 1.0 / k as f32;
        out.iter_mut().for_each(|x| *x *= inv);
        out
    }

    pub(crate) fn root_ctx(&self) -> Ctx {
        Ctx { board: self.start_mask(), level: 0, slot: 0 }
    }

    /// One iteration with alternating updates.
    pub fn iterate(&mut self) {
        self.iteration += 1;
        let d = self.options.algorithm.discount(self.iteration);
        for trav in 0..2 {
            let opp = self.weights[1 - trav].clone();
            self.walk(0, self.root_ctx(), trav, &opp, Mode::Cfr, &d);
        }
    }

    /// Root counterfactual values per hand of `player` (best response or average strategies).
    pub fn root_values(&self, player: usize, best_response: bool) -> Vec<f32> {
        let mode = if best_response { Mode::BestResponse } else { Mode::Average };
        let d = self.options.algorithm.discount(1);
        self.walk(0, self.root_ctx(), player, &self.weights[1 - player], mode, &d)
    }

    fn total(&self, player: usize, vals: &[f32]) -> f64 {
        let s: f64 = self.weights[player].iter().zip(vals).map(|(&a, &b)| a as f64 * b as f64).sum();
        s / self.normalizer
    }

    /// Exploitability only: two best-response passes when payoffs are zero-sum (no rake).
    pub fn exploitability_only(&self) -> f64 {
        if self.zero_sum() {
            let br: [f64; 2] = std::array::from_fn(|p| self.total(p, &self.root_values(p, true)));
            (br[0] + br[1]) / 2.0
        } else {
            self.exploitability().0
        }
    }

    /// (exploitability, [ev0, ev1]) in chips per hand, zero-sum convention.
    pub fn exploitability(&self) -> (f64, [f64; 2]) {
        let br: [f64; 2] = std::array::from_fn(|p| self.total(p, &self.root_values(p, true)));
        let ev: [f64; 2] = if self.zero_sum() {
            let e = self.total(0, &self.root_values(0, false));
            [e, -e]
        } else {
            std::array::from_fn(|p| self.total(p, &self.root_values(p, false)))
        };
        (((br[0] - ev[0]) + (br[1] - ev[1])) / 2.0, ev)
    }

    /// Average strategy `[action][hand]` at a node on the starting street.
    pub fn first_street_strategy(&self, node: usize) -> Vec<f32> {
        self.average_full(node, 0)
    }

    /// Per-hand EV of `player` at the root, pot-share convention.
    pub fn root_hand_evs(&self, player: usize) -> Vec<f64> {
        let cfv = self.root_values(player, false);
        let opp = &self.weights[1 - player];
        let compat = self.compatible_exact(player, opp, self.start_mask());
        self.hand_evs(&cfv, &compat, opp.iter().map(|&x| x as f64).sum())
    }

    /// Kernel timings for profiling (examples/profile_turn.rs): (showdown, fold, regret row) seconds per call.
    pub fn kernel_bench(&self, reps: usize, now: &dyn Fn() -> f64) -> (f64, f64, f64) {
        let opp = self.weights[1].clone();
        let mut out = vec![0.0f32; self.hands[0].len()];
        let slot = (self.board_of_slot.len() / 2) as u32;
        let bm = self.start_mask();
        let t = now();
        for _ in 0..reps {
            self.showdown(slot, 0, &opp, 1.0, -1.0, 0.0, &mut out, None);
        }
        let sd = (now() - t) / reps as f64;
        let t = now();
        for _ in 0..reps {
            self.compatible_scaled(0, &opp, bm, 1.0, &mut out);
        }
        let fold = (now() - t) / reps as f64;
        let row = self.row(0, 0);
        let vals: Vec<Vec<f32>> = (0..row.na).map(|_| vec![0.5f32; row.nh]).collect();
        let value = vec![0.1f32; row.nh];
        let d = self.options.algorithm.discount(5);
        let mut strat = vec![0.0f32; row.len()];
        let t = now();
        for _ in 0..reps {
            self.store.current_strategy(row, &mut strat);
            self.store.update_regrets(row, &vals, &value, &d);
        }
        let upd = (now() - t) / reps as f64;
        (sd, fold, upd)
    }

    /// (decision, chance, fold, showdown) node counts per street.
    pub fn tree_stats(&self) -> [[usize; 4]; 3] {
        let mut s = [[0usize; 4]; 3];
        for n in &self.tree.nodes {
            let k = match n.kind {
                Kind::Decision(_) => 0,
                Kind::Chance => 1,
                Kind::Fold(_) => 2,
                Kind::Showdown => 3,
            };
            s[n.street as usize][k] += 1;
        }
        s
    }

    pub fn actions(&self, node: usize) -> &[Action] {
        &self.tree.nodes[node].actions
    }
}

/// A strategy lock: at decision node `node`, in runout `slots` (None: every runout of that street),
/// hands `hands` (indices into the acting player's hand list) play `strategy`: either one
/// `[action]` distribution for all of them or `[action][k]` per locked hand. Rows are normalised.
#[derive(Clone, Debug)]
pub struct Lock {
    pub node: usize,
    pub slots: Option<Vec<u32>>,
    pub hands: Vec<u32>,
    pub strategy: Vec<f32>,
}

/// Locked hands of one row and their strategy `[action][k]`.
pub(crate) struct LockRow {
    hands: Vec<u32>,
    strat: Vec<f32>,
}

/// Gather the columns `ix` of each `[action][nt]` row into a compact `[action][ix.len()]` array.
pub(crate) fn gather_rows(full: &[f32], nt: usize, ix: &[u32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(full.len() / nt * ix.len());
    for r in full.chunks_exact(nt) {
        out.extend(ix.iter().map(|&h| r[h as usize]));
    }
    out
}

/// Suit transpositions that leave both ranges unchanged (all false when isomorphism is off).
pub fn allowed_swaps(ranges: [&Range; 2], extra: &[Range], isomorphism: bool) -> [bool; 6] {
    std::array::from_fn(|t| {
        isomorphism
            && ranges.iter().copied().chain(extra.iter()).all(|r| {
                r.combos().iter().all(|&(h, w)| {
                    let m = Hole::new(swap_card(h.0, TAUS[t]), swap_card(h.1, TAUS[t]));
                    r.get(m) == w
                })
            })
    })
}

/// Canonical cards for the next one or two deals, with their storage slots.
pub fn plan_deals(board_mask: CardSet, start: usize, allowed: &[bool; 6]) -> (Vec<Deal>, Vec<Vec<Deal>>) {
    let deals_for = |current: CardSet, fixed_suits: u8, first_slot: u32| -> Vec<Deal> {
        let class = suit_classes(board_mask, fixed_suits, allowed);
        let mut out = Vec::new();
        for c in 0..52u8 {
            if current & bit(c) != 0 {
                continue;
            }
            let s = c & 3;
            let members: Vec<u8> = (0..4).filter(|&x| class[x as usize] == class[s as usize]).collect();
            if members[0] != s {
                continue;
            }
            let orbit = members[1..].iter().map(|&s2| ((c & !3) | s2, tau_index(s, s2) as u8)).collect();
            out.push(Deal { card: c, slot: first_slot + out.len() as u32, orbit });
        }
        out
    };
    let (mut deal1, mut deal2) = (Vec::new(), Vec::new());
    if start < 2 {
        deal1 = deals_for(board_mask, 0, 0);
    }
    if start == 0 {
        let mut next = 0;
        for d in &deal1 {
            let v = deals_for(board_mask | bit(d.card), 1 << (d.card & 3), next);
            next += v.len() as u32;
            deal2.push(v);
        }
    }
    (deal1, deal2)
}

/// Classes of interchangeable suits: same ranks on the starting board, not in `fixed_suits`,
/// and joined only through allowed transpositions.
pub fn suit_classes(board: CardSet, fixed_suits: u8, allowed: &[bool; 6]) -> [u8; 4] {
    let ranks = |s: u8| -> u16 { (0..13u8).filter(|&r| board & bit(r * 4 + s) != 0).fold(0, |m, r| m | (1 << r)) };
    let mut class = [0u8, 1, 2, 3];
    for (t, &(a, b)) in TAUS.iter().enumerate() {
        if allowed[t] && fixed_suits & (1 << a) == 0 && fixed_suits & (1 << b) == 0 && ranks(a) == ranks(b) {
            let (ca, cb) = (class[a as usize], class[b as usize]);
            let (lo, hi) = (ca.min(cb), ca.max(cb));
            for c in class.iter_mut() {
                if *c == hi {
                    *c = lo;
                }
            }
        }
    }
    class
}

/// Orbits (size > 1) of hand indices under the swaps inside each suit class.
pub fn hand_orbits(perm: &[Option<Vec<u32>>; 6], nh: usize, class: &[u8; 4]) -> Vec<Vec<u32>> {
    let taus: Vec<&Vec<u32>> = (0..6).filter(|&t| class[TAUS[t].0 as usize] == class[TAUS[t].1 as usize]).filter_map(|t| perm[t].as_ref()).collect();
    let mut seen = vec![false; nh];
    let mut out = Vec::new();
    for h in 0..nh {
        if seen[h] {
            continue;
        }
        seen[h] = true;
        let mut o = vec![h as u32];
        let mut i = 0;
        while i < o.len() {
            for t in &taus {
                let m = t[o[i] as usize];
                if m != u32::MAX && !seen[m as usize] {
                    seen[m as usize] = true;
                    o.push(m);
                }
            }
            i += 1;
        }
        if o.len() > 1 {
            out.push(o);
        }
    }
    out
}

/// Stored values for a tree (rows x actions x hands), and bytes at a precision.
pub fn estimate_tree(tree: &ActionTree, hands: [usize; 2], level_slots: [usize; 3], precision: Precision) -> Estimate {
    let (mut values, mut rows) = (0usize, 0usize);
    for n in &tree.nodes {
        if let Kind::Decision(p) = n.kind {
            let slots = level_slots[n.street as usize - tree.start_street];
            values += slots * n.num_children as usize * hands[p as usize];
            rows += slots;
        }
    }
    let bytes = values * Store::bytes_per_value(precision)
        + match precision {
            Precision::F32 => 0,
            Precision::I16 { .. } => rows * 8,
        };
    Estimate { values, rows, bytes }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;
    use crate::cards::parse_cards;
    use crate::river::parse_sizes;
    use crate::tree::StreetSizes;

    fn game(board: &str, iso: bool) -> PostflopGame {
        let b = parse_cards(board).unwrap();
        let r0 = Range::parse("22+,A2s+,K9o+,QTs,JTs,T9s,87s,76s,65s,54s:0.5,A4o,KQo").unwrap();
        let r1 = Range::parse("33+,A5s+,KTs+,QJs,AJo+,54s,K5s:0.3").unwrap();
        let sz = |s: &str| {
            let v = parse_sizes(s, false).unwrap();
            StreetSizes { bet: [v.clone(), v], raise: [vec![], vec![]], donk: None }
        };
        let start = b.len() - 3;
        let tree = TreeConfig {
            start_street: start,
            starting_pot: 100,
            effective_stack: 400,
            streets: [sz("75%"), sz("50%"), sz("75%")],
            add_allin_threshold: 0.0,
            force_allin_threshold: 0.0,
            max_raises: [None; 3],
        };
        let options = Options { isomorphism: iso, ..Options::default() };
        PostflopGame::new(Spec { board: &b, ranges: [&r0, &r1], symmetric_extra: &[], tree, rake_rate: 0.05, rake_cap: 3.0, options }).unwrap()
    }

    #[test]
    fn showdown_matches_bruteforce() {
        let g = game("Ks7d2c5h5s", true);
        let mut x: u32 = 99;
        for trav in 0..2 {
            let opp = 1 - trav;
            let reach: Vec<f32> = (0..g.num_hands(opp))
                .map(|_| {
                    x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                    (x >> 8) as f32 / (1u32 << 24) as f32
                })
                .collect();
            let (win, lose, tie) = (7.0, -5.0, 1.5);
            let mut fast = vec![0.0; g.num_hands(trav)];
            g.showdown(0, trav, &reach, win, lose, tie, &mut fast, None);
            let bh = Hand::from_cards(&g.board);
            for h in 0..g.num_hands(trav) {
                let sh = bh.add_card(g.hands[trav][h].0).add_card(g.hands[trav][h].1).eval7();
                let mut v = 0.0f64;
                for o in 0..g.num_hands(opp) {
                    if g.masks[trav][h] & g.masks[opp][o] != 0 {
                        continue;
                    }
                    let so = bh.add_card(g.hands[opp][o].0).add_card(g.hands[opp][o].1).eval7();
                    v += reach[o] as f64 * if sh > so { win } else if sh < so { lose } else { tie };
                }
                assert!((v - fast[h] as f64).abs() < 1e-3 * (1.0 + v.abs()), "hand {h}: {v} vs {}", fast[h]);
            }
        }
    }

    #[test]
    #[ignore]
    fn isomorphism_one_iteration_exact() {
        for board in ["Ks7s2s", "Ks7s2d"] {
            let mut a = game(board, true);
            let mut b = game(board, false);
            for it in 0..3 {
                a.iterate();
                b.iterate();
                let (ea, va) = a.exploitability();
                let (eb, vb) = b.exploitability();
                eprintln!("{board} it {it}: iso {ea:.6} {:.6} / full {eb:.6} {:.6}", va[0], vb[0]);
            }
        }
    }

    #[test]
    fn isomorphism_matches_full_expansion() {
        // monotone flop: three suits interchangeable on the turn
        for board in ["Ks7s2s", "Ks7s2d", "Td9d6hQc"] {
            let mut a = game(board, true);
            let mut b = game(board, false);
            assert!(a.stored_values < b.stored_values || board.len() == 8, "{board}: iso should shrink storage");
            for _ in 0..12 {
                a.iterate();
                b.iterate();
            }
            let (ea, va) = a.exploitability();
            let (eb, vb) = b.exploitability();
            eprintln!("{board}: iso {ea:.4} {:.4} / full {eb:.4} {:.4}, values {} vs {}", va[0], vb[0], a.stored_values, b.stored_values);
            assert!((va[0] - vb[0]).abs() < 0.02, "{board}: ev {va:?} vs {vb:?}");
            assert!((ea - eb).abs() < 0.02 * eb.max(0.1), "{board}: exploitability {ea} vs {eb}");
        }
    }
}
