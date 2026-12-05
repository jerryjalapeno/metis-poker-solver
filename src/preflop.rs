//! 6-max 100bb preflop solve (docs/preflop-design.md): hand classes and all-in equity tables.
//!
//! Classes sit on the usual 13x13 grid: row/col 0 = ace .. 12 = deuce; pairs on the diagonal,
//! suited above it (row < col), offsuit below. Preflop is suit-symmetric, so a class value is the
//! exact value of each of its combos, and one canonical combo per class stands for all of them.

use crate::cards::{bit, Card, CardSet};
use crate::eval::Hand as EvalHand;
use crate::table::Rng;
use rayon::prelude::*;

pub const NC: usize = 169;

/// Class index of two distinct cards.
pub fn class_of(a: Card, b: Card) -> usize {
    let (ra, rb) = (12 - (a >> 2) as usize, 12 - (b >> 2) as usize);
    let (hi, lo) = (ra.min(rb), ra.max(rb));
    if ra == rb {
        ra * 14
    } else if a & 3 == b & 3 {
        hi * 13 + lo
    } else {
        lo * 13 + hi
    }
}

/// "AA", "AKs", "AKo".
pub fn class_name(c: usize) -> String {
    let (r, col) = (c / 13, c % 13);
    let ch = |i: usize| b"AKQJT98765432"[i] as char;
    match r.cmp(&col) {
        std::cmp::Ordering::Equal => format!("{}{}", ch(r), ch(r)),
        std::cmp::Ordering::Less => format!("{}{}s", ch(r), ch(col)),
        std::cmp::Ordering::Greater => format!("{}{}o", ch(col), ch(r)),
    }
}

/// Every combo of each class (6 pairs, 4 suited, 12 offsuit), higher card id first.
pub fn all_class_combos() -> Vec<Vec<(Card, Card)>> {
    let mut v = vec![vec![]; NC];
    for a in 0..52u8 {
        for b in 0..a {
            v[class_of(a, b)].push((a, b));
        }
    }
    v
}

pub fn combos_in(c: usize) -> usize {
    if c / 13 == c % 13 {
        6
    } else if c / 13 < c % 13 {
        4
    } else {
        12
    }
}

/// All-in equity tables. `n*` count compatible opponent combos per combo of the first class, so a
/// value against per-combo reaches r is `sum_b r(b) * n2(a,b) * eq2(a,b)`.
pub struct Equity {
    /// [a*NC+b]: equity of a combo of a against a random compatible combo of b (ties split)
    pub eq2: Vec<f32>,
    /// [a*NC+b]: compatible combos of b per combo of a
    pub n2: Vec<f32>,
    /// [(a*NC+b)*NC+c]: a's pot share against random compatible combos of b and c (ties split)
    pub eq3: Vec<f32>,
    /// [(a*NC+b)*NC+c]: compatible (b, c) combo pairs per combo of a
    pub n3: Vec<f32>,
}

fn draw(rng: &mut Rng, dead: &mut CardSet) -> Card {
    loop {
        let c = rng.below(52) as Card;
        if *dead & bit(c) == 0 {
            *dead |= bit(c);
            return c;
        }
    }
}

fn board(rng: &mut Rng, dead: CardSet) -> EvalHand {
    let mut d = dead;
    let mut h = EvalHand::EMPTY;
    for _ in 0..5 {
        h = h.add_card(draw(rng, &mut d));
    }
    h
}

fn disjoint(x: (Card, Card), y: (Card, Card)) -> bool {
    (bit(x.0) | bit(x.1)) & (bit(y.0) | bit(y.1)) == 0
}

impl Equity {
    /// Monte Carlo: `n2` runouts per class pair, `n3` per class triple (0 = skip the 3-way table).
    pub fn build(n2s: usize, n3s: usize, seed: u64) -> Equity {
        let cc = all_class_combos();
        let mut eq2 = vec![0f32; NC * NC];
        let mut n2 = vec![0f32; NC * NC];
        let pairs: Vec<(usize, usize)> = (0..NC).flat_map(|a| (a..NC).map(move |b| (a, b))).collect();
        let r2: Vec<(f64, f64)> = pairs
            .par_iter()
            .map(|&(a, b)| {
                let a0 = cc[a][0];
                let bs: Vec<_> = cc[b].iter().copied().filter(|&y| disjoint(a0, y)).collect();
                let mut rng = Rng(seed ^ ((a * NC + b) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                let mut won = 0.0;
                let per = n2s.div_ceil(bs.len().max(1));
                for &y in &bs {
                    let dead = bit(a0.0) | bit(a0.1) | bit(y.0) | bit(y.1);
                    for _ in 0..per {
                        let bd = board(&mut rng, dead);
                        let (u, v) = (bd.add_card(a0.0).add_card(a0.1).eval7(), bd.add_card(y.0).add_card(y.1).eval7());
                        won += if u > v { 1.0 } else if u == v { 0.5 } else { 0.0 };
                    }
                }
                (if bs.is_empty() { 0.5 } else { won / (per * bs.len()) as f64 }, bs.len() as f64)
            })
            .collect();
        for (&(a, b), &(e, n)) in pairs.iter().zip(&r2) {
            eq2[a * NC + b] = e as f32;
            eq2[b * NC + a] = (1.0 - e) as f32;
            n2[a * NC + b] = n as f32;
            // compatible a combos per b combo: same number of compatible pairs, divided by |b|
            n2[b * NC + a] = (n * combos_in(a) as f64 / combos_in(b) as f64) as f32;
        }
        let (mut eq3, mut n3) = (vec![], vec![]);
        if n3s > 0 {
            eq3 = vec![0f32; NC * NC * NC];
            n3 = vec![0f32; NC * NC * NC];
            let triples: Vec<(usize, usize, usize)> =
                pairs.iter().flat_map(|&(a, b)| (b..NC).map(move |c| (a, b, c))).collect();
            let r3: Vec<([f64; 3], f64)> = triples
                .par_iter()
                .map(|&(a, b, c)| {
                    let a0 = cc[a][0];
                    let bs: Vec<_> = cc[b].iter().copied().filter(|&y| disjoint(a0, y)).collect();
                    let cs: Vec<_> = cc[c].iter().copied().filter(|&z| disjoint(a0, z)).collect();
                    let npairs = bs.iter().map(|&y| cs.iter().filter(|&&z| disjoint(y, z)).count()).sum::<usize>();
                    if npairs == 0 {
                        return ([1.0 / 3.0; 3], 0.0);
                    }
                    let mut rng = Rng(seed ^ (((a * NC + b) * NC + c) as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x33);
                    let mut s = [0.0f64; 3];
                    let mut k = 0usize;
                    while k < n3s {
                        let y = bs[rng.below(bs.len())];
                        let z = cs[rng.below(cs.len())];
                        if !disjoint(y, z) {
                            continue;
                        }
                        k += 1;
                        let dead = bit(a0.0) | bit(a0.1) | bit(y.0) | bit(y.1) | bit(z.0) | bit(z.1);
                        let bd = board(&mut rng, dead);
                        let v = [
                            bd.add_card(a0.0).add_card(a0.1).eval7(),
                            bd.add_card(y.0).add_card(y.1).eval7(),
                            bd.add_card(z.0).add_card(z.1).eval7(),
                        ];
                        let best = v[0].max(v[1]).max(v[2]);
                        let nw = v.iter().filter(|&&x| x == best).count() as f64;
                        for i in 0..3 {
                            if v[i] == best {
                                s[i] += 1.0 / nw;
                            }
                        }
                    }
                    ([s[0] / n3s as f64, s[1] / n3s as f64, s[2] / n3s as f64], npairs as f64)
                })
                .collect();
            let idx = |x: usize, y: usize, z: usize| (x * NC + y) * NC + z;
            for (&(a, b, c), &(s, np)) in triples.iter().zip(&r3) {
                // np pairs per a combo = (compatible triples) / |a|; per combo of x: triples / |x|
                let t = np * combos_in(a) as f64;
                let cl = [a, b, c];
                for p in 0..3 {
                    let (o1, o2) = (cl[(p + 1) % 3], cl[(p + 2) % 3]);
                    let n = (t / combos_in(cl[p]) as f64) as f32;
                    // seats holding the same class share one entry: average their shares
                    let same: Vec<f64> = (0..3).filter(|&q| cl[q] == cl[p]).map(|q| s[q]).collect();
                    let share = same.iter().sum::<f64>() / same.len() as f64;
                    for (u, v) in [(o1, o2), (o2, o1)] {
                        eq3[idx(cl[p], u, v)] = share as f32;
                        n3[idx(cl[p], u, v)] = n;
                    }
                }
            }
        }
        Equity { eq2, n2, eq3, n3 }
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let mut out = b"PFEQ1".to_vec();
        out.extend((NC as u32).to_le_bytes());
        out.push(!self.eq3.is_empty() as u8);
        for v in [&self.eq2, &self.n2, &self.eq3, &self.n3] {
            for x in v.iter() {
                out.extend(x.to_le_bytes());
            }
        }
        std::fs::write(path, out)
    }

    pub fn load(path: &str) -> Result<Equity, String> {
        let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        if b.len() < 10 || &b[..5] != b"PFEQ1" || u32::from_le_bytes(b[5..9].try_into().unwrap()) as usize != NC {
            return Err(format!("{path}: not a PFEQ1 file"));
        }
        let three = b[9] == 1;
        let mut f = b[10..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()));
        let mut take = |n: usize| f.by_ref().take(n).collect::<Vec<f32>>();
        let (eq2, n2) = (take(NC * NC), take(NC * NC));
        let (eq3, n3) = if three { (take(NC * NC * NC), take(NC * NC * NC)) } else { (vec![], vec![]) };
        if eq2.len() != NC * NC || (three && n3.len() != NC * NC * NC) {
            return Err(format!("{path}: truncated"));
        }
        Ok(Equity { eq2, n2, eq3, n3 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::parse_card;

    fn cl(s: &str) -> usize {
        let c: Vec<_> = (0..2).map(|i| parse_card(&s[2 * i..2 * i + 2]).unwrap()).collect();
        class_of(c[0], c[1])
    }

    #[test]
    fn classes_cover_every_combo() {
        let cc = all_class_combos();
        assert!(cc.iter().enumerate().all(|(c, v)| v.len() == combos_in(c)));
        assert_eq!(cc.iter().map(|v| v.len()).sum::<usize>(), 1326);
        assert_eq!(class_name(cl("AsAh")), "AA");
        assert_eq!(class_name(cl("KhAh")), "AKs");
        assert_eq!(class_name(cl("2c7d")), "72o");
        assert_eq!(cl("AsAh"), 0);
    }

    #[test]
    fn equity_tables_match_known_matchups() {
        let e = Equity::build(4000, 0, 7);
        let q = |a: &str, b: &str| e.eq2[cl(a) * NC + cl(b)];
        let n = |a: &str, b: &str| e.n2[cl(a) * NC + cl(b)];
        assert!((q("AsAh", "KsKh") - 0.82).abs() < 0.02, "{}", q("AsAh", "KsKh"));
        assert!((q("AsKd", "QsQh") - 0.43).abs() < 0.02, "{}", q("AsKd", "QsQh"));
        assert!((q("KsKh", "AsAh") + q("AsAh", "KsKh") - 1.0).abs() < 1e-6);
        assert_eq!(n("AsAh", "AdAc"), 1.0);
        assert_eq!(n("AsAh", "KsKh"), 6.0);
        assert_eq!(n("AsAh", "AdKc"), 6.0);
        assert_eq!(n("AsKd", "AhAc"), 3.0);
    }
}
