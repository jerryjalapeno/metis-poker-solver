//! One-off generator for the rank keys used by the 7-card evaluator.
//!
//! We want per-rank integer keys such that the sum of the keys of any 7 ranks (each rank used at
//! most 4 times) identifies the rank multiset uniquely. Greedy: rank by rank, pick the smallest
//! key that keeps every partial multiset (size <= 7) unique. A candidate `k` for the new rank
//! collides iff `(m2 - m1) * k == a - b` with `a` a sum of size `n - m1` and `b` a sum of size
//! `n - m2` over the earlier ranks, so we mark those `k` as forbidden and take the first free one.
//! For the last rank only full 7-card multisets matter.
//!
//! Run: `cargo run --release --example gen_rank_keys`
use rayon::prelude::*;

#[allow(clippy::needless_range_loop)]
fn main() {
    let mut keys: Vec<u64> = vec![0];
    // sums[n] = sorted unique sums of multisets of size n over ranks processed so far
    let mut sums: Vec<Vec<u64>> = vec![vec![0]; 8];
    for n in 1..8 {
        sums[n] = if n <= 4 { vec![0] } else { vec![] };
    }
    for r in 1..13usize {
        let last = r == 12;
        let lo = *keys.last().unwrap() + 1;
        let span: u64 = 4_000_000;
        let ns: Vec<usize> = if last { vec![7] } else { (0..8).collect() };
        let mut combos = vec![];
        for &n in &ns {
            for m1 in 0..=4usize.min(n) {
                for m2 in (m1 + 1)..=4usize.min(n) {
                    combos.push((n - m1, n - m2, (m2 - m1) as u64));
                }
            }
        }
        let forbidden: Vec<bool> = combos
            .par_iter()
            .map(|&(ia, ib, d)| {
                let mut f = vec![false; span as usize];
                for &a in &sums[ia] {
                    for &b in &sums[ib] {
                        if a > b {
                            let diff = a - b;
                            if diff % d == 0 {
                                let k = diff / d;
                                if k >= lo && k < lo + span {
                                    f[(k - lo) as usize] = true;
                                }
                            }
                        }
                    }
                }
                f
            })
            .reduce(
                || vec![false; span as usize],
                |mut x, y| {
                    for (a, b) in x.iter_mut().zip(y) {
                        *a |= b;
                    }
                    x
                },
            );
        let k = lo + forbidden.iter().position(|&x| !x).expect("span too small") as u64;
        keys.push(k);
        let mut next: Vec<Vec<u64>> = vec![vec![]; 8];
        for n in 0..8 {
            for m in 0..=4usize.min(n) {
                for &s in &sums[n - m] {
                    next[n].push(s + m as u64 * k);
                }
            }
            next[n].sort_unstable();
            let before = next[n].len();
            next[n].dedup();
            if !last || n == 7 {
                assert_eq!(before, next[n].len(), "collision at rank {r} size {n}");
            }
        }
        sums = next;
        eprintln!("rank {r}: key {k}, |S7| = {}", sums[7].len());
    }
    println!("{keys:?}");
    println!("max 7-card sum = {}", sums[7].last().unwrap());
}
