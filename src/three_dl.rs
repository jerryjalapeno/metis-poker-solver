//! Depth-limited 3-way solving (docs/3way-design.md sections 7 and 7b), validated on turn spots.
//!
//! The starting street is solved as usual. Every chance node that leads to decisions on the next
//! street is a *leaf*: there, each seat still in picks one of K continuation strategies for the rest
//! of the hand (Pluribus: the blueprint, and the blueprint biased toward folding, calling or raising,
//! those actions' probabilities x `bias`, renormalised). The pick is a K-action decision per hand,
//! learned by CFR like any other; seats do not see each other's picks.
//!
//! Leaf values are exact: the rest of the hand is walked under the continuation strategies. Because
//! terminal values are bilinear in the two opponents' reaches, one walk carries each opponent's K
//! reach vectors (one per continuation it might be playing) and sums them at the terminals; the
//! traverser's K values come out together. So a leaf costs about one walk of the subgame.

use crate::cards::bit;
use crate::cfr::Action;
use crate::store::{Discount, Precision, Row, Store};
use crate::three::{terminal_pay, Ctx, Game3, Mode3};
use crate::tree3::Kind3;
use rayon::prelude::*;
use std::collections::HashMap;

pub struct DepthLimit {
    pub k: usize,
    pub bias: f32,
    /// continuation strategies per full-game row id (rows after the leaves): `[c][a][h]`
    cont: HashMap<usize, Vec<f32>>,
    /// leaf chance node -> the leaf-choice row of each seat still in
    leaves: HashMap<usize, [Option<Row>; 3]>,
    store: Store,
}

impl DepthLimit {
    pub fn is_leaf(&self, node: usize) -> bool {
        self.leaves.contains_key(&node)
    }
}

/// 0 fold, 1 check/call, 2 bet/raise/all-in.
fn class(a: Action) -> usize {
    match a {
        Action::Fold => 0,
        Action::Check | Action::Call => 1,
        _ => 2,
    }
}

/// K continuations `[c][a][h]` from a blueprint row `[a][h]`: c = 0 the blueprint, c = 1, 2, 3
/// biased toward fold, check/call, bet/raise (probabilities x bias, renormalised per hand).
pub fn continuations(bp: &[f32], actions: &[Action], nh: usize, k: usize, bias: f32) -> Vec<f32> {
    let na = actions.len();
    let mut out = Vec::with_capacity(k * na * nh);
    out.extend_from_slice(bp);
    for c in 1..k {
        let mut s: Vec<f32> = (0..na * nh).map(|i| bp[i] * if class(actions[i / nh]) == c - 1 { bias } else { 1.0 }).collect();
        for h in 0..nh {
            let sum: f32 = (0..na).map(|a| s[a * nh + h]).sum();
            if sum > 0.0 {
                for a in 0..na {
                    s[a * nh + h] /= sum;
                }
            }
        }
        out.extend(s);
    }
    out
}

fn add_into(acc: &mut Vec<Vec<f32>>, v: Vec<Vec<f32>>) {
    if acc.is_empty() {
        *acc = v;
        return;
    }
    if acc.len() == 1 && v.len() > 1 {
        let base = acc[0].clone();
        *acc = vec![base; v.len()];
    }
    let n = acc.len();
    for (i, a) in acc.iter_mut().enumerate() {
        let src = &v[if v.len() == 1 { 0 } else { i.min(n - 1) }];
        for (x, &y) in a.iter_mut().zip(src) {
            *x += y;
        }
    }
}

fn sum_vecs(v: &[Vec<f32>], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    for x in v {
        for (o, &y) in out.iter_mut().zip(x) {
            *o += y;
        }
    }
    out
}

impl Game3 {
    /// Turn this game into a depth-limited one: leaves at the chance nodes that lead to decisions,
    /// continuations from `blueprint` (same spot, solved), `k` of them (1 = blueprint only).
    pub fn set_depth_limit(&mut self, blueprint: &Game3, k: usize, bias: f32) -> Result<usize, String> {
        if blueprint.tree.nodes.len() != self.tree.nodes.len() || blueprint.hands != self.hands || blueprint.board != self.board {
            return Err("blueprint must be the same spot".into());
        }
        if !(1..=4).contains(&k) {
            return Err("k must be 1..4".into());
        }
        let start = self.tree.start_street;
        let mut cont = HashMap::new();
        for (id, n) in self.tree.nodes.iter().enumerate() {
            if let Kind3::Decision(p) = n.kind {
                if n.street as usize != start {
                    let lvl = n.street as usize - start;
                    for slot in 0..self.level_slots[lvl] {
                        let row = self.row(id, slot as u32);
                        let bp = blueprint.strategy(blueprint.row(id, slot as u32), true);
                        cont.insert(row.id, continuations(&bp, &n.actions, self.hands[p as usize].len(), k, bias));
                    }
                }
            }
        }
        let mut leaves = HashMap::new();
        let (mut off, mut rows) = (0usize, 0usize);
        for (id, n) in self.tree.nodes.iter().enumerate() {
            if n.kind == Kind3::Chance && matches!(self.tree.nodes[n.first_child as usize].kind, Kind3::Decision(_)) {
                let r: [Option<Row>; 3] = std::array::from_fn(|p| {
                    n.is_active(p).then(|| {
                        let nh = self.hands[p].len();
                        let row = Row { id: rows, off, na: k, nh };
                        off += k * nh;
                        rows += 1;
                        row
                    })
                });
                leaves.insert(id, r);
            }
        }
        let nleaves = leaves.len();
        self.dl = Some(DepthLimit { k, bias, cont, leaves, store: Store::new(Precision::F32, off, rows) });
        Ok(nleaves)
    }

    /// Average leaf choice `[c][h]` of `seat` at leaf `node` (None: not a leaf or seat folded).
    pub fn leaf_strategy(&self, node: usize, seat: usize) -> Option<Vec<f32>> {
        let dl = self.dl.as_ref()?;
        let row = dl.leaves.get(&node)?[seat]?;
        let mut s = vec![0.0f32; row.len()];
        dl.store.average_strategy(row, &mut s);
        Some(s)
    }

    pub(crate) fn leaf(&self, id: usize, ctx: Ctx, t: usize, reach: [&[f32]; 3], mode: Mode3, d: &Discount) -> Vec<f32> {
        let dl = self.dl.as_ref().unwrap();
        let node = &self.tree.nodes[id];
        let k = dl.k;
        let rows = dl.leaves[&id];
        let strat: [Option<Vec<f32>>; 3] = std::array::from_fn(|p| {
            rows[p].map(|r| {
                let mut s = vec![0.0f32; r.len()];
                if mode == Mode3::Cfr {
                    dl.store.current_strategy(r, &mut s);
                } else {
                    dl.store.average_strategy(r, &mut s);
                }
                s
            })
        });
        let mut rl: [Vec<Vec<f32>>; 3] = Default::default();
        for p in (0..3).filter(|&p| p != t) {
            let np = self.hands[p].len();
            rl[p] = match &strat[p] {
                Some(s) => (0..k).map(|c| reach[p].iter().zip(&s[c * np..(c + 1) * np]).map(|(&r, &x)| r * x).collect()).collect(),
                None => vec![reach[p].to_vec()],
            };
            if mode == Mode3::Cfr {
                if let (Some(r), Some(s)) = (rows[p], &strat[p]) {
                    let acc = (0..3).find(|&q| q != p && node.is_active(q)).unwrap();
                    if acc == t {
                        dl.store.accumulate(r, s, reach[p], d);
                    }
                }
            }
        }
        let mut vals = self.cont_walk(dl, id, ctx, t, &rl);
        if vals.len() == 1 {
            vals = vec![vals[0].clone(); k];
        }
        let nt = self.hands[t].len();
        let row_t = rows[t].expect("traverser is in at its leaf");
        match mode {
            Mode3::Cfr => dl.store.value_and_update(row_t, &vals, d),
            Mode3::BestResponse => {
                let mut v = vec![f32::NEG_INFINITY; nt];
                for cv in &vals {
                    for (o, &x) in v.iter_mut().zip(cv) {
                        *o = o.max(x);
                    }
                }
                v
            }
            Mode3::Average => {
                let s = strat[t].as_ref().unwrap();
                let mut v = vec![0.0f32; nt];
                for (c, cv) in vals.iter().enumerate() {
                    for (h, o) in v.iter_mut().enumerate() {
                        *o += s[c * nt + h] * cv[h];
                    }
                }
                v
            }
        }
    }

    /// Values of the rest of the hand under fixed continuations: `rl[p]` = opponent p's reach per
    /// continuation (or one vector). Returns one vector (independent of the traverser's
    /// continuation) or K (one per traverser continuation).
    fn cont_walk(&self, dl: &DepthLimit, id: usize, ctx: Ctx, t: usize, rl: &[Vec<Vec<f32>>; 3]) -> Vec<Vec<f32>> {
        let node = &self.tree.nodes[id];
        let nt = self.hands[t].len();
        let (j, k) = Game3::others(t);
        let rj = sum_vecs(&rl[j], self.hands[j].len());
        let rk = sum_vecs(&rl[k], self.hands[k].len());
        if !node.is_active(t) {
            let n = self.n_all(t, &[&rj, &rk], ctx.board);
            let c = node.contrib[t];
            return vec![n.iter().map(|&x| (-c * x) as f32).collect()];
        }
        if rj.iter().all(|&x| x == 0.0) || rk.iter().all(|&x| x == 0.0) {
            return vec![vec![0.0; nt]];
        }
        match node.kind {
            Kind3::Fold(_) => {
                let pay = terminal_pay(&node.contrib, t, self.rake_rate, self.rake_cap);
                let n = self.n_all(t, &[&rj, &rk], ctx.board);
                vec![n.iter().map(|&x| (pay.win * x) as f32).collect()]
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
                vec![self.showdown(ctx.slot, t, &[&rj, &rk], pay, folded)]
            }
            Kind3::Chance => {
                let child = node.first_child as usize;
                let results: Vec<Vec<Vec<f32>>> = self
                    .river_cards
                    .par_iter()
                    .enumerate()
                    .filter(|(_, &c)| ctx.board & bit(c) == 0)
                    .map(|(slot, &c)| {
                        let mut nrl = rl.clone();
                        for p in [j, k] {
                            for v in nrl[p].iter_mut() {
                                for (h, hole) in self.hands[p].iter().enumerate() {
                                    if hole.mask() & bit(c) != 0 {
                                        v[h] = 0.0;
                                    }
                                }
                            }
                        }
                        let nctx = self.deal(ctx, c, slot);
                        let mut v = self.cont_walk(dl, child, nctx, t, &nrl);
                        for vv in v.iter_mut() {
                            for (h, hole) in self.hands[t].iter().enumerate() {
                                if hole.mask() & bit(c) != 0 {
                                    vv[h] = 0.0;
                                }
                            }
                        }
                        v
                    })
                    .collect();
                let mut out: Vec<Vec<f32>> = Vec::new();
                for v in results {
                    add_into(&mut out, v);
                }
                let inv = 1.0 / (52 - ctx.board.count_ones() as i32 - 6) as f32;
                for v in out.iter_mut() {
                    v.iter_mut().for_each(|x| *x *= inv);
                }
                out
            }
            Kind3::Decision(p) => {
                let p = p as usize;
                let row = self.row(id, ctx.slot);
                let cont = &dl.cont[&row.id];
                let na = node.num_children as usize;
                let np = self.hands[p].len();
                let nk = cont.len() / (na * np);
                if p == t {
                    let kids: Vec<Vec<Vec<f32>>> = node.children().map(|c| self.cont_walk(dl, c, ctx, t, rl)).collect();
                    (0..nk)
                        .map(|c| {
                            let mut v = vec![0.0f32; nt];
                            for (a, kv) in kids.iter().enumerate() {
                                let src = &kv[if kv.len() == 1 { 0 } else { c }];
                                let s = &cont[(c * na + a) * np..(c * na + a + 1) * np];
                                for ((o, &x), &y) in v.iter_mut().zip(s).zip(src) {
                                    *o += x * y;
                                }
                            }
                            v
                        })
                        .collect()
                } else {
                    let mut out: Vec<Vec<f32>> = Vec::new();
                    for (a, c) in node.children().enumerate() {
                        let mut nrl = rl.clone();
                        for (ci, v) in nrl[p].iter_mut().enumerate() {
                            let cc = ci.min(nk - 1);
                            let s = &cont[(cc * na + a) * np..(cc * na + a + 1) * np];
                            for (x, &y) in v.iter_mut().zip(s) {
                                *x *= y;
                            }
                        }
                        add_into(&mut out, self.cont_walk(dl, c, ctx, t, &nrl));
                    }
                    out
                }
            }
        }
    }

    /// Write `strategy(row)` into the average-strategy store of every row (for evaluating a given
    /// profile in the full game with `report`).
    pub fn set_profile(&mut self, strategy: impl Fn(usize, u32) -> Vec<f32>) {
        let start = self.tree.start_street;
        for id in 0..self.tree.nodes.len() {
            if let Kind3::Decision(_) = self.tree.nodes[id].kind {
                let lvl = self.tree.nodes[id].street as usize - start;
                for slot in 0..self.level_slots[lvl] as u32 {
                    let row = self.row(id, slot);
                    self.store.set_strategy_sum(row, &strategy(id, slot));
                }
            }
        }
    }

    /// Average strategy of any row (node, runout slot).
    pub fn row_strategy(&self, node: usize, slot: u32) -> Vec<f32> {
        self.strategy(self.row(node, slot), true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::parse_cards;
    use crate::range::Range;
    use crate::river::parse_sizes;
    use crate::three::{Options3, Spec3};
    use crate::tree::TURN;
    use crate::tree3::{Sizes3, Tree3Config};

    fn game() -> Game3 {
        let s = Sizes3::same(parse_sizes("66%", false).unwrap(), parse_sizes("a", true).unwrap());
        let tree = Tree3Config { start_street: TURN, starting_pot: 300, effective_stack: 600, streets: [s.clone(), s.clone(), s], add_allin_threshold: 0.0, force_allin_threshold: 0.0, max_raises: [Some(1); 3], folded: 0 };
        let b = parse_cards("Td 9d 4s 2h").unwrap();
        let r: Vec<Range> = ["TT+,AKs,ATs,KQs", "99+,AJs+,98s", "JJ+,AQs+,T9s,76s"].iter().map(|x| Range::parse(x).unwrap()).collect();
        Game3::new(Spec3 { board: &b, ranges: [&r[0], &r[1], &r[2]], tree, rake_rate: 0.0, rake_cap: 0.0, options: Options3::default() }).unwrap()
    }

    #[test]
    fn k1_leaves_equal_the_full_game_with_the_blueprint_river() {
        // with K = 1 the leaf choice is trivial: the depth-limited game IS the full game with the river
        // locked to the blueprint, so values match a full game whose river rows hold the blueprint
        let mut bp = game();
        for _ in 0..30 {
            bp.iterate();
        }
        let mut dl = game();
        assert!(dl.set_depth_limit(&bp, 1, 5.0).unwrap() > 0);
        for _ in 0..20 {
            dl.iterate();
        }
        let mut full = game();
        let start = full.tree.start_street;
        full.set_profile(|id, slot| if full_street(&bp, id) == start { dl.row_strategy(id, slot) } else { bp.row_strategy(id, slot) });
        for t in 0..3 {
            let (a, b) = (dl.root_values(t, false), full.root_values(t, false));
            for (x, y) in a.iter().zip(&b) {
                assert!((x - y).abs() <= 1e-3 * y.abs().max(10.0), "seat {t}: {x} vs {y}");
            }
        }
    }

    fn full_street(g: &Game3, id: usize) -> usize {
        g.tree.nodes[id].street as usize
    }

    #[test]
    fn k4_continuations_and_best_response_bounds() {
        let mut bp = game();
        for _ in 0..30 {
            bp.iterate();
        }
        let mut dl = game();
        dl.set_depth_limit(&bp, 4, 5.0).unwrap();
        for _ in 0..60 {
            dl.iterate();
        }
        let rep = dl.report();
        for p in 0..3 {
            assert!(rep.gain(p) >= -1e-6, "{rep:?}");
        }
        // leaf strategies are distributions over the 4 continuations
        let leaf = (0..dl.tree.nodes.len()).find(|&i| dl.dl.as_ref().unwrap().is_leaf(i)).unwrap();
        let s = dl.leaf_strategy(leaf, 0).unwrap();
        let nh = dl.num_hands(0);
        for h in 0..nh {
            let sum: f32 = (0..4).map(|c| s[c * nh + h]).sum();
            assert!((sum - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn biased_continuations() {
        let acts = [Action::Fold, Action::Call, Action::Raise(100)];
        let bp = vec![0.2, 0.5, 0.5, 0.25, 0.3, 0.25];
        let c = continuations(&bp, &acts, 2, 4, 5.0);
        assert_eq!(&c[..6], &bp[..]);
        // fold-biased, hand 0: 1.0, 0.5, 0.3 -> /1.8
        assert!((c[6] - 1.0 / 1.8).abs() < 1e-6 && (c[8] - 0.5 / 1.8).abs() < 1e-6);
        // raise-biased, hand 1: 0.5, 0.25, 1.25 -> /2.0
        assert!((c[18 + 5] - 0.625).abs() < 1e-6);
    }
}
