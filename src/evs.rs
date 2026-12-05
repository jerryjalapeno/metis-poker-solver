//! Per-action EVs and reaches at decision nodes (library dumps, M3).
//!
//! Integrated from the library chat's probe patch (library/probe/engine_patch.rs, validated: sum of
//! strategy x action EV = node EV, and the root matches `root_hand_evs`). For each decision node of
//! one street, under the average strategy: both players' reach (range weight x own action
//! probabilities), the acting player's strategy, EV of every action per hand and the node EV, all in
//! the pot-share convention of `root_hand_evs` (NaN where the opponent has no
//! compatible reach, or less than `MIN_COMPAT` of its reach at the node: see `hand_evs`).

use crate::cards::{bit, card_to_string, Card};
use crate::postflop::{Ctx, Deal, Mode, PostflopGame};
use crate::tree::Kind;
use std::collections::HashMap;
use std::io::Write;

pub struct NodeEv {
    pub node: usize,
    pub player: usize,
    /// both players' reach at the node, over each player's full hand list
    pub reach: [Vec<f32>; 2],
    /// average strategy `[action][hand]` of the acting player
    pub strategy: Vec<f32>,
    /// EV `[action][hand]`, pot-share chips; NaN where the opponent has (almost) no compatible reach
    pub action_ev: Vec<f64>,
    /// strategy-weighted EV per hand
    pub node_ev: Vec<f64>,
}

impl PostflopGame {
    /// Storage slot of the canonical deal `card` at `level` (0: first deal; 1: second deal below
    /// first-deal slot `parent`). None for non-canonical cards.
    pub fn deal_slot(&self, level: usize, parent: u32, card: Card) -> Option<u32> {
        let deals: &[Deal] = if level == 0 { &self.deal1 } else { self.deal2.get(parent as usize)? };
        deals.iter().find(|d| d.card == card).map(|d| d.slot)
    }

    /// Decision nodes of the street starting at decision node `start`, in tree order (stops at chance
    /// nodes and terminals). `cards`: cards dealt since the spot's first street (canonical deals,
    /// else None). `reach`: both reaches at `start`; hands blocked by dealt cards are zeroed here.
    pub fn street_evs(&self, start: usize, cards: &[Card], mut reach: [Vec<f32>; 2]) -> Option<Vec<NodeEv>> {
        let mut board = self.start_mask();
        let mut slot = 0u32;
        for (lvl, &c) in cards.iter().enumerate() {
            slot = self.deal_slot(lvl, slot, c)?;
            board |= bit(c);
        }
        for (p, rp) in reach.iter_mut().enumerate() {
            for (h, r) in rp.iter_mut().enumerate() {
                if self.hands[p][h].mask() & board != 0 {
                    *r = 0.0;
                }
            }
        }
        let ctx = Ctx { board, level: cards.len() as u8, slot };
        let d = self.options.algorithm.discount(1);
        let mut out = Vec::new();
        let mut stack = vec![(start, reach)];
        while let Some((id, reach)) = stack.pop() {
            let node = &self.tree.nodes[id];
            let Kind::Decision(p) = node.kind else { continue };
            let p = p as usize;
            let nh = self.hands[p].len();
            let strat = self.average_full(id, ctx.slot);
            let na = node.num_children as usize;
            let opp = &reach[1 - p];
            // walk on a reach normalised to 1: products along rarely reached lines stay clear of f32 underflow
            let total: f64 = opp.iter().map(|&x| x as f64).sum();
            let inv = if total > 0.0 { 1.0 / total } else { 0.0 };
            let unit: Vec<f32> = opp.iter().map(|&x| (x as f64 * inv) as f32).collect();
            let compat = self.compatible_exact(p, &unit, ctx.board);
            let mut action_ev = Vec::with_capacity(na * nh);
            let mut node_ev = vec![0.0f64; nh];
            for (a, c) in node.children().enumerate() {
                let v = self.walk(c, ctx, p, &unit, Mode::Average, &d);
                let ev = self.hand_evs(&v, &compat, 1.0);
                for h in 0..nh {
                    node_ev[h] += strat[a * nh + h] as f64 * ev[h];
                }
                action_ev.extend(ev);
            }
            let kids: Vec<usize> = node.children().collect();
            for (a, &c) in kids.iter().enumerate().rev() {
                if let Kind::Decision(_) = self.tree.nodes[c].kind {
                    stack.push((c, self.reach_after(id, &reach, &strat, a)));
                }
            }
            out.push(NodeEv { node: id, player: p, reach, strategy: strat, action_ev, node_ev });
        }
        Some(out)
    }

    /// Both reaches after the acting player takes action `a` at decision node `node`.
    pub fn reach_after(&self, node: usize, reach: &[Vec<f32>; 2], strat: &[f32], a: usize) -> [Vec<f32>; 2] {
        let Kind::Decision(p) = self.tree.nodes[node].kind else { unreachable!() };
        let p = p as usize;
        let nh = self.hands[p].len();
        let mut r = reach.clone();
        for (h, x) in r[p].iter_mut().enumerate() {
            *x *= strat[a * nh + h];
        }
        r
    }

    /// Action paths of all decision nodes below `start` on its street, keyed by node id.
    pub fn street_paths(&self, start: usize, prefix: &str) -> HashMap<usize, String> {
        let mut m = HashMap::new();
        let mut stack = vec![(start, prefix.to_string())];
        while let Some((id, p)) = stack.pop() {
            let n = &self.tree.nodes[id];
            if let Kind::Decision(_) = n.kind {
                for (a, c) in n.actions.iter().zip(n.children()) {
                    let q = if p.is_empty() { a.to_string() } else { format!("{p}/{a}") };
                    stack.push((c, q));
                }
                m.insert(id, p);
            }
        }
        m
    }

    /// `k` first-deal cards spread over the canonical deals (the library probe's pick).
    pub fn spread_turn_cards(&self, k: usize) -> Vec<Card> {
        let deals = &self.deal1;
        if k == 0 || deals.is_empty() || self.tree.start_street != 0 {
            return vec![];
        }
        let k = k.min(deals.len());
        (0..k).map(|i| deals[(i * deals.len()) / k + deals.len() / (2 * k)].card).collect()
    }

    /// First-street nodes, then (flop spots) every turn node below each flop-ending line for each
    /// card in `turn_cards`. Returns (street, path, NodeEv) in dump order.
    pub fn ev_nodes(&self, turn_cards: &[Card]) -> Vec<(&'static str, String, NodeEv)> {
        let first = ["flop", "turn", "river"][self.tree.start_street];
        let mut out = Vec::new();
        let paths = self.street_paths(0, "");
        let top = self.street_evs(0, &[], self.weights.clone()).expect("root");
        let mut deeper = Vec::new();
        if !turn_cards.is_empty() && self.tree.start_street == 0 {
            for n in &top {
                for (a, c) in self.tree.nodes[n.node].children().enumerate() {
                    if self.tree.nodes[c].kind != Kind::Chance {
                        continue;
                    }
                    let child = self.tree.nodes[c].first_child as usize;
                    if !matches!(self.tree.nodes[child].kind, Kind::Decision(_)) {
                        continue;
                    }
                    let base = &paths[&n.node];
                    let line = format!("{}{}{}", base, if base.is_empty() { "" } else { "/" }, self.actions(n.node)[a]);
                    let reach = self.reach_after(n.node, &n.reach, &n.strategy, a);
                    for &card in turn_cards {
                        let pre = format!("{line}/{}", card_to_string(card));
                        let tp = self.street_paths(child, &pre);
                        if let Some(nodes) = self.street_evs(child, &[card], reach.clone()) {
                            for t in nodes {
                                deeper.push(("turn", tp[&t.node].clone(), t));
                            }
                        }
                    }
                }
            }
        }
        for n in top {
            out.push((first, paths[&n.node].clone(), n));
        }
        out.extend(deeper);
        out
    }

    /// Library checkpoint dump (format of the M3 probe): `<dir>/ck_<tag>.json` index +
    /// `<dir>/ck_<tag>.f32` little-endian floats; per node: reach oop, reach ip, strategy, action EV.
    pub fn write_ev_dump(&self, dir: &str, tag: &str, meta: serde_json::Value, turn_cards: &[Card]) -> Result<(usize, usize), String> {
        let nodes = self.ev_nodes(turn_cards);
        let mut index = Vec::new();
        let mut data: Vec<f32> = Vec::new();
        let (mut first_n, mut turn_n) = (0, 0);
        for (street, path, n) in &nodes {
            let off = data.len();
            data.extend_from_slice(&n.reach[0]);
            data.extend_from_slice(&n.reach[1]);
            data.extend_from_slice(&n.strategy);
            data.extend(n.action_ev.iter().map(|&x| x as f32));
            let acts: Vec<String> = self.actions(n.node).iter().map(|a| a.to_string()).collect();
            index.push(serde_json::json!({"street": street, "path": path, "player": n.player, "actions": acts, "offset": off}));
            if *street == "turn" && self.tree.start_street == 0 {
                turn_n += 1;
            } else {
                first_n += 1;
            }
        }
        let hands: Vec<Vec<String>> = (0..2).map(|p| self.hands[p].iter().map(|h| h.to_string()).collect()).collect();
        let idx = serde_json::json!({"format": "metis-evs-1", "meta": meta, "hands": hands, "weights": [self.weights[0], self.weights[1]],
            "turn_cards": turn_cards.iter().map(|&c| card_to_string(c)).collect::<Vec<_>>(),
            "nodes": index, "flop_nodes": first_n, "turn_nodes": turn_n});
        std::fs::create_dir_all(dir).map_err(|e| format!("{dir}: {e}"))?;
        std::fs::write(format!("{dir}/ck_{tag}.json"), serde_json::to_vec(&idx).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let mut f = std::fs::File::create(format!("{dir}/ck_{tag}.f32")).map_err(|e| e.to_string())?;
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        f.write_all(&bytes).map_err(|e| e.to_string())?;
        Ok((first_n, turn_n))
    }
}

#[cfg(test)]
mod tests {
    use crate::tree::Kind;
    use crate::spot::{prepare, run, Spot};

    #[test]
    fn action_evs_are_consistent() {
        let mut spot: Spot = serde_json::from_str(&std::fs::read_to_string("spots/turn_dry.json").unwrap()).unwrap();
        spot.max_iterations = 60;
        spot.target_exploitability_pct = 0.0;
        for compact in [false, true] {
            spot.compact_hands = compact;
            let mut p = prepare(&spot).unwrap();
            run(&mut p, |_| {});
            let g = &p.game;
            let root_ev = g.root_hand_evs(0);
            let cards = g.spread_turn_cards(0);
            assert!(cards.is_empty());
            let nodes = g.ev_nodes(&[]);
            assert_eq!(nodes.len(), g.tree.first_street_paths().len());
            let (_, path, root) = &nodes[0];
            assert!(path.is_empty());
            for (h, (&a, &b)) in root.node_ev.iter().zip(&root_ev).enumerate() {
                if b.is_finite() {
                    assert!((a - b).abs() < 2e-3, "hand {h}: {a} vs {b}");
                }
            }
            // every node: sum over actions of strategy x action EV = node EV (by construction) and the
            // EV of a child node's acting player at the child = that player's action EV at the parent
            for (_, _, n) in &nodes {
                let nh = g.num_hands(n.player);
                let na = n.strategy.len() / nh;
                for h in 0..nh {
                    let s: f64 = (0..na).map(|a| n.strategy[a * nh + h] as f64 * n.action_ev[a * nh + h]).sum();
                    if n.node_ev[h].is_finite() {
                        assert!((s - n.node_ev[h]).abs() < 1e-6);
                    }
                }
            }
        }
    }

    /// Two free suits (c, d), coarse 16-bit storage, few iterations: the stored average strategies of
    /// mirror hands drift apart.
    fn two_free_suits() -> Spot {
        let mut s: Spot = serde_json::from_str(&std::fs::read_to_string("spots/turn_dry.json").unwrap()).unwrap();
        s.board = "As Jh Th 2s".into();
        s.max_iterations = 40;
        s.target_exploitability_pct = 0.0;
        s.storage = "i16".into();
        s
    }

    /// The symmetrised profile of an isomorphic game, written out over all 48 runouts of a game without
    /// isomorphism, must evaluate identically there: EVs of every action, and exploitability.
    #[test]
    fn evaluation_matches_full_expansion() {
        let spot = two_free_suits();
        let mut p = prepare(&spot).unwrap();
        run(&mut p, |_| {});
        let g = &p.game;
        let mut full_spot = two_free_suits();
        full_spot.isomorphism = false;
        full_spot.storage = "f32".into();
        let mut q = prepare(&full_spot).unwrap();
        let f = &mut q.game;
        assert!(f.deal1.len() == 48 && g.deal1.len() < 48);
        let mut raw_gap = 0.0f32;
        for (id, n) in f.tree.nodes.iter().enumerate() {
            let Kind::Decision(pl) = n.kind else { continue };
            let pl = pl as usize;
            let nh = g.num_hands(pl);
            if n.street as usize == f.tree.start_street {
                let s = g.average_full(id, 0);
                let raw = g.strategy_full(g.row(id, 0), None, nh, true);
                raw_gap = s.iter().zip(&raw).fold(raw_gap, |m, (a, b)| m.max((a - b).abs()));
                f.store.set_strategy_sum(f.row(id, 0), &s);
                continue;
            }
            for d in &f.deal1 {
                let canon = g.deal1.iter().find_map(|c| {
                    if c.card == d.card {
                        return Some((c.slot, None));
                    }
                    c.orbit.iter().find(|o| o.0 == d.card).map(|o| (c.slot, Some(o.1 as usize)))
                });
                let (slot, tau) = canon.unwrap();
                let s = g.average_full(id, slot);
                let mut m = s.clone();
                if let Some(t) = tau {
                    let perm = g.perm[pl][t].as_ref().unwrap();
                    for (k, x) in s.iter().enumerate() {
                        m[k / nh * nh + perm[k % nh] as usize] = *x;
                    }
                }
                f.store.set_strategy_sum(f.row(id, d.slot), &m);
            }
        }
        let (ea, eb) = (g.exploitability(), f.exploitability());
        eprintln!("stored vs symmetrised strategy gap {raw_gap}; exploitability {} vs full {}", ea.0, eb.0);
        assert!(raw_gap > 1e-4, "the test needs stored strategies that drifted apart");
        assert!((ea.0 - eb.0).abs() < 0.02, "{} vs {}", ea.0, eb.0);
        let mut worst = 0.0f64;
        for ((_, path, x), (_, _, y)) in g.ev_nodes(&[]).iter().zip(&f.ev_nodes(&[])) {
            for (a, b) in x.action_ev.iter().zip(&y.action_ev) {
                assert_eq!(a.is_nan(), b.is_nan(), "{path}");
                if a.is_finite() {
                    worst = worst.max((a - b).abs());
                }
            }
        }
        eprintln!("largest action EV difference {worst} chips");
        assert!(worst < 0.5, "{worst}");
    }

    /// A shoving range whose every combo holds the Kc: hands with the Kc have no compatible opponent
    /// combo (null EV, not residue / residue), all other EVs stay in the physical range.
    #[test]
    fn evs_at_blocked_nodes_are_null_or_physical() {
        let mut spot: Spot = serde_json::from_str(&std::fs::read_to_string("spots/turn_dry.json").unwrap()).unwrap();
        spot.board = "Ks Kh Kd 2c".into();
        spot.max_iterations = 30;
        spot.target_exploitability_pct = 0.0;
        let mut p = prepare(&spot).unwrap();
        run(&mut p, |_| {});
        let g = &p.game;
        let kc = crate::cards::parse_cards("Kc").unwrap()[0];
        let has = |h: &crate::cards::Hole| h.0 == kc || h.1 == kc;
        let (lo, hi) = (-(spot.effective_stack as f64), spot.starting_pot as f64 + spot.effective_stack as f64);
        let mut blocked = 0;
        for (_, _, n0) in g.ev_nodes(&[]) {
            // same node, both players reduced to tiny, uneven (but suit-symmetric) Kc-only reaches
            let mut reach = n0.reach.clone();
            for (q, r) in reach.iter_mut().enumerate() {
                for (h, x) in r.iter_mut().enumerate() {
                    let hole = g.hands[q][h];
                    let other = if hole.0 == kc { hole.1 } else { hole.0 };
                    *x = if has(&hole) { *x * 1.234e-5 / (1.0 + 0.37 * (other >> 2) as f32) } else { 0.0 };
                }
            }
            for n in g.street_evs(n0.node, &[], reach).unwrap() {
                let nh = g.num_hands(n.player);
                for (i, &e) in n.action_ev.iter().enumerate() {
                    if has(&g.hands[n.player][i % nh]) {
                        assert!(e.is_nan(), "blocked hand has EV {e}");
                        blocked += 1;
                    } else if e.is_finite() {
                        assert!(e > lo - 0.5 && e < hi + 0.5, "EV {e} outside [{lo}, {hi}]");
                    }
                }
            }
        }
        assert!(blocked > 50, "{blocked}");
    }

    /// Rows copied raw into a fresh game (the GPU import path) give bit-identical reports.
    #[test]
    fn raw_row_import_round_trips() {
        let mut spot = two_free_suits();
        spot.max_iterations = 10;
        for compact in [false, true] {
            spot.compact_hands = compact;
            let mut p = prepare(&spot).unwrap();
            run(&mut p, |_| {});
            let mut q = prepare(&spot).unwrap();
            let (g, f) = (&p.game, &mut q.game);
            for (id, n) in g.tree.nodes.iter().enumerate() {
                let Kind::Decision(_) = n.kind else { continue };
                for slot in 0..g.level_slots[n.street as usize - g.tree.start_street] as u32 {
                    let row = g.row(id, slot);
                    let (r, rs, s, ss) = g.store.export_row_i16(row);
                    f.store.import_row_i16(row, &r, rs, &s, ss);
                }
            }
            assert_eq!(g.exploitability(), f.exploitability());
        }
    }
}
