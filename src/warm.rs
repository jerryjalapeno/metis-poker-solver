//! Warm starts across similar boards (M2b).
//!
//! 1. After a solve, `save_strategy` writes the average strategy of every decision row up to a
//!    street level (0 = the spot's first street, 1 = + next card, 2 = + river) as u16 probabilities.
//! 2. Before a solve on another board with the same betting tree, `warm_start` maps the target
//!    onto the saved source:
//!    * a suit permutation that best lines up the two boards, plus swapping the differing board
//!      cards, gives a one-to-one card map, hence a hand map and a runout map (through the source's
//!      own suit isomorphism);
//!    * each mapped row's regrets are seeded so regret matching plays the source strategy;
//!    * one pass under that strategy then rescales each hand's seeded regrets to `trust` x its
//!      largest action-value gap, so the seed is worth about `trust` iterations of evidence;
//!    * the DCFR clock starts at `t0` (the first discount would otherwise erase the seed) and the
//!      strategy average starts empty.

use crate::cards::{card_to_string, parse_cards, Card, Hole};
use crate::postflop::{swap_card, Deal, PostflopGame, TAUS};
use crate::range::Range;
use crate::tree::Kind;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{Read, Write};

const MAGIC: &[u8; 8] = b"METISWS1";

/// source slot of a target slot, plus the suit swaps (TAUS indices) into the source's frame
type SlotMap = Option<(usize, Vec<u8>)>;

#[derive(Serialize, Deserialize, Clone)]
pub struct SavedDeal {
    pub card: u8,
    pub orbit: Vec<(u8, u8)>,
}

#[derive(Serialize, Deserialize)]
pub struct Header {
    pub version: u32,
    pub board: String,
    pub hands: [Vec<String>; 2],
    pub tree_fp: u64,
    pub start_street: usize,
    /// deepest street level saved (0 = first street only)
    pub levels: usize,
    pub deal1: Vec<SavedDeal>,
    pub deal2: Vec<Vec<SavedDeal>>,
    pub iterations: u32,
    pub exploitability_pct: f64,
}

pub struct SavedStrategy {
    pub header: Header,
    data: Vec<u16>,
    /// per tree node: offset of slot 0's row in `data` (decision nodes up to `levels`)
    node_off: HashMap<usize, usize>,
    hand_index: [HashMap<Hole, u32>; 2],
}

#[derive(Serialize, Debug, Clone)]
pub struct WarmReport {
    pub source_board: String,
    pub card_map: String,
    pub rows_seeded: usize,
    pub rows_total: usize,
    pub hands_mapped: [usize; 2],
    pub trust: f32,
    pub t0: u32,
    pub avg_weight: f32,
}

fn saved(d: &[Deal]) -> Vec<SavedDeal> {
    d.iter().map(|d| SavedDeal { card: d.card, orbit: d.orbit.clone() }).collect()
}

fn parse_hole(s: &str) -> Hole {
    let c = parse_cards(s).expect("hand in strategy file");
    Hole::new(c[0], c[1])
}

impl PostflopGame {
    /// Hash of the betting tree (node kinds and actions): warm starts need the same tree.
    pub fn tree_fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for n in &self.tree.nodes {
            for b in format!("{:?}{:?}", n.kind, n.actions).bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
        }
        h
    }

    fn level_of(&self, node: usize) -> usize {
        self.tree.nodes[node].street as usize - self.tree.start_street
    }

    /// Write the average strategy of all decision rows up to street level `levels`.
    pub fn save_strategy(&self, path: &str, levels: usize, exploitability_pct: f64) -> Result<u64, String> {
        let header = Header {
            version: 1,
            board: self.board.iter().map(|&c| card_to_string(c)).collect(),
            hands: std::array::from_fn(|p| self.hands[p].iter().map(|h| h.to_string()).collect()),
            tree_fp: self.tree_fingerprint(),
            start_street: self.tree.start_street,
            levels,
            deal1: saved(&self.deal1),
            deal2: self.deal2.iter().map(|v| saved(v)).collect(),
            iterations: self.iteration,
            exploitability_pct,
        };
        let mut data: Vec<u16> = Vec::new();
        for (id, n) in self.tree.nodes.iter().enumerate() {
            if !matches!(n.kind, Kind::Decision(_)) || self.level_of(id) > levels {
                continue;
            }
            for slot in 0..self.level_slots[self.level_of(id)] {
                let s = self.average_full(id, slot as u32);
                data.extend(s.iter().map(|&x| (x * 65535.0).round() as u16));
            }
        }
        let hj = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
        let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?);
        f.write_all(MAGIC).map_err(|e| e.to_string())?;
        f.write_all(&(hj.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        f.write_all(&hj).map_err(|e| e.to_string())?;
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        f.write_all(&bytes).map_err(|e| e.to_string())?;
        Ok((16 + hj.len() + bytes.len()) as u64)
    }

    /// Seed this game from a saved strategy on a similar board. Call before the first iteration.
    pub fn warm_start(&mut self, path: &str, trust: f32, t0: u32, avg_weight: f32, levels: Option<usize>) -> Result<WarmReport, String> {
        let src = SavedStrategy::load(path, self)?;
        let max_level = levels.unwrap_or(src.header.levels).min(src.header.levels);
        if src.header.tree_fp != self.tree_fingerprint() {
            return Err("warm start: betting tree differs from the saved one (pot, stack and sizes must match)".into());
        }
        if src.header.start_street != self.tree.start_street {
            return Err("warm start: saved spot starts on another street".into());
        }
        let sboard = parse_cards(&src.header.board)?;
        let (fmap, desc) = card_map(&self.board, &sboard);
        // hand maps per (player, transform sequence)
        let mut cache: HashMap<(usize, Vec<u8>), Vec<u32>> = HashMap::new();
        let mut hand_map = |p: usize, taus: &[u8], g: &PostflopGame| -> Vec<u32> {
            cache
                .entry((p, taus.to_vec()))
                .or_insert_with(|| {
                    g.hands[p]
                        .iter()
                        .map(|h| {
                            let mut a = fmap[h.0 as usize];
                            let mut b = fmap[h.1 as usize];
                            for &t in taus {
                                a = swap_card(a, TAUS[t as usize]);
                                b = swap_card(b, TAUS[t as usize]);
                            }
                            *src.hand_index[p].get(&Hole::new(a, b)).unwrap_or(&u32::MAX)
                        })
                        .collect()
                })
                .clone()
        };
        // source slot (and suit swaps into the source's canonical frame) for each target slot
        let locate = |deals: &[SavedDeal], card: u8| -> Option<(usize, Option<u8>)> {
            for (i, d) in deals.iter().enumerate() {
                if d.card == card {
                    return Some((i, None));
                }
                if let Some(&(_, t)) = d.orbit.iter().find(|o| o.0 == card) {
                    return Some((i, Some(t)));
                }
            }
            None
        };
        let mut slot_map: [Vec<SlotMap>; 3] = [vec![Some((0, vec![]))], vec![], vec![]];
        if src.header.levels >= 1 && !self.deal1.is_empty() {
            slot_map[1] = self
                .deal1
                .iter()
                .map(|d| locate(&src.header.deal1, fmap[d.card as usize]).map(|(i, t)| (i, t.into_iter().collect())))
                .collect();
        }
        if src.header.levels >= 2 && !self.deal2.is_empty() {
            let base: Vec<usize> = {
                let mut acc = 0;
                src.header.deal2.iter().map(|v| {
                    let b = acc;
                    acc += v.len();
                    b
                }).collect()
            };
            for (i, d1) in self.deal1.iter().enumerate() {
                for d2 in &self.deal2[i] {
                    let m = slot_map[1][i].clone().and_then(|(s1, taus)| {
                        let mut x = fmap[d2.card as usize];
                        for &t in &taus {
                            x = swap_card(x, TAUS[t as usize]);
                        }
                        locate(&src.header.deal2[s1], x).map(|(j, t2)| {
                            let mut all = taus.clone();
                            all.extend(t2);
                            (base[s1] + j, all)
                        })
                    });
                    let _ = d1;
                    slot_map[2].push(m);
                }
            }
        }
        // seed regrets with the mapped source strategy (scale 1; rescaled by the WarmInit pass)
        let rows_total = self.level_slots.iter().take(3).sum::<usize>();
        let mut warm_rows = vec![false; self.node_store.iter().map(|x| x.1).max().unwrap_or(0) + rows_total + 1];
        let mut seeded = 0;
        let mut mapped = [0usize; 2];
        for (id, n) in self.tree.nodes.iter().enumerate() {
            let Kind::Decision(p) = n.kind else { continue };
            let p = p as usize;
            let level = self.level_of(id);
            if level > max_level {
                continue;
            }
            let na = n.num_children as usize;
            let src_nh = src.header.hands[p].len();
            for slot in 0..self.level_slots[level] {
                let Some((sslot, taus)) = slot_map[level].get(slot).cloned().flatten() else { continue };
                let hm = hand_map(p, &taus, self);
                let off = src.node_off[&id] + sslot * na * src_nh;
                let row = self.row(id, slot as u32);
                let nh = self.hands[p].len();
                let mut r = vec![0.0f32; na * nh];
                for (h, &sh) in hm.iter().enumerate() {
                    if sh == u32::MAX {
                        continue;
                    }
                    for a in 0..na {
                        r[a * nh + h] = src.data[off + a * src_nh + sh as usize] as f32 / 65535.0;
                    }
                }
                if level == 0 && slot == 0 {
                    mapped[p] = hm.iter().filter(|&&x| x != u32::MAX).count();
                }
                let r = match self.valid_idx(id, slot as u32) {
                    Some(ix) => crate::postflop::gather_rows(&r, nh, ix),
                    None => r,
                };
                self.store.set_regrets(row, &r);
                warm_rows[row.id] = true;
                seeded += 1;
            }
        }
        self.warm_rows = warm_rows;
        self.warm_trust = trust;
        self.warm_avg_weight = avg_weight;
        let d = self.options.algorithm.discount(1);
        for trav in 0..2 {
            let opp = self.weights[1 - trav].clone();
            self.walk(0, self.root_ctx(), trav, &opp, crate::postflop::Mode::WarmInit, &d);
        }
        self.warm_rows = Vec::new();
        self.iteration = t0;
        // The seed makes some actions exactly zero-probability; skipping their zero-reach subtrees
        // then freezes stale seeded regrets there until a hand starts taking the line, which showed
        // up as an exploitability jump (0.13% -> 0.34%) late in the solve. Measured: cold solves
        // need the same iterations either way.
        self.options.skip_zero_reach = false;
        Ok(WarmReport {
            source_board: src.header.board.clone(),
            card_map: desc,
            rows_seeded: seeded,
            rows_total: self.node_store.len(),
            hands_mapped: mapped,
            trust,
            t0,
            avg_weight,
        })
    }
}

impl SavedStrategy {
    pub fn load(path: &str, target: &PostflopGame) -> Result<SavedStrategy, String> {
        let mut f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
        if buf.len() < 16 || &buf[..8] != MAGIC {
            return Err(format!("{path}: not a strategy file"));
        }
        let hl = u64::from_le_bytes(buf[8..16].try_into().unwrap()) as usize;
        let header: Header = serde_json::from_slice(&buf[16..16 + hl]).map_err(|e| e.to_string())?;
        let data: Vec<u16> = buf[16 + hl..].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        let hand_index: [HashMap<Hole, u32>; 2] =
            std::array::from_fn(|p| header.hands[p].iter().enumerate().map(|(i, s)| (parse_hole(s), i as u32)).collect());
        // offsets follow save order: decision nodes ascending, levels <= header.levels, all slots
        let level_slots = [1, header.deal1.len().max(1), header.deal2.iter().map(Vec::len).sum::<usize>().max(1)];
        let mut node_off = HashMap::new();
        let mut off = 0;
        for (id, n) in target.tree.nodes.iter().enumerate() {
            let Kind::Decision(p) = n.kind else { continue };
            let level = n.street as usize - target.tree.start_street;
            if level > header.levels {
                continue;
            }
            node_off.insert(id, off);
            off += level_slots[level] * n.num_children as usize * header.hands[p as usize].len();
        }
        if off != data.len() {
            return Err(format!("{path}: size mismatch ({} values, expected {off}); different tree?", data.len()));
        }
        Ok(SavedStrategy { header, data, node_off, hand_index })
    }
}

/// One-to-one map from target cards to source cards: the suit permutation that lines up the most
/// board cards, then each remaining target board card is paired with a remaining source board
/// card (by rank order) and hole cards that would land on a source board card take the partner.
pub fn card_map(target: &[Card], source: &[Card]) -> ([u8; 52], String) {
    let perms: Vec<[u8; 4]> = {
        let mut v = Vec::new();
        for a in 0..4u8 {
            for b in 0..4u8 {
                for c in 0..4u8 {
                    for d in 0..4u8 {
                        let p = [a, b, c, d];
                        let mut seen = [false; 4];
                        if p.iter().all(|&x| !std::mem::replace(&mut seen[x as usize], true)) {
                            v.push(p);
                        }
                    }
                }
            }
        }
        v
    };
    let apply = |p: &[u8; 4], c: Card| -> Card { (c & !3) | p[(c & 3) as usize] };
    let src_ranks: Vec<u8> = source.iter().map(|&c| c >> 2).collect();
    let score = |p: &[u8; 4]| -> i32 {
        target
            .iter()
            .map(|&c| {
                let m = apply(p, c);
                if source.contains(&m) {
                    10
                } else if src_ranks.contains(&(c >> 2)) {
                    0
                } else {
                    // same suit pattern: suit shared with a source card of a different rank
                    source.iter().filter(|&&s| s & 3 == m & 3).count().min(1) as i32
                }
            })
            .sum()
    };
    let best = *perms.iter().max_by_key(|p| score(p)).unwrap();
    let mapped: Vec<Card> = target.iter().map(|&c| apply(&best, c)).collect();
    let mut un_t: Vec<Card> = mapped.iter().copied().filter(|c| !source.contains(c)).collect();
    let mut un_s: Vec<Card> = source.iter().copied().filter(|c| !mapped.contains(c)).collect();
    un_t.sort_unstable_by(|a, b| b.cmp(a));
    un_s.sort_unstable_by(|a, b| b.cmp(a));
    let mut f = [0u8; 52];
    for c in 0..52u8 {
        let x = apply(&best, c);
        f[c as usize] = match un_s.iter().position(|&s| s == x) {
            Some(i) => un_t[i],
            None => x,
        };
    }
    let desc = format!(
        "suits {:?}, swaps {:?}",
        best,
        un_t.iter().zip(&un_s).map(|(&a, &b)| format!("{}<->{}", card_to_string(a), card_to_string(b))).collect::<Vec<_>>()
    );
    (f, desc)
}

/// Unused-range guard so callers can check a saved file against ranges later.
pub fn _ranges_equal(a: &Range, b: &Range) -> bool {
    a.weights == b.weights
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_map_is_a_bijection_and_fixes_shared_cards() {
        for (t, s) in [("Ks7d2c", "Ks8d2c"), ("Ks7d2c", "Td9d6h"), ("Kh7d2c", "Ks7d2c"), ("AsKsQs", "AhKhJh")] {
            let tb = parse_cards(t).unwrap();
            let sb = parse_cards(s).unwrap();
            let (f, _) = card_map(&tb, &sb);
            let mut seen = [false; 52];
            for c in 0..52u8 {
                if tb.contains(&c) {
                    continue;
                }
                let x = f[c as usize];
                assert!(!sb.contains(&x), "{t}->{s}: hole card maps onto the source board");
                assert!(!seen[x as usize]);
                seen[x as usize] = true;
            }
        }
        // identical up to suits: Kh7d2c -> Ks7d2c maps hearts to spades
        let (f, _) = card_map(&parse_cards("Kh7d2c").unwrap(), &parse_cards("Ks7d2c").unwrap());
        assert_eq!(f[parse_cards("Ah").unwrap()[0] as usize], parse_cards("As").unwrap()[0]);
    }
}
