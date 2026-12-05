//! Exhaustive check of the fast evaluator against the slow reference over all C(52,7) hands.
//! Ignored by default (about a minute on 16 cores):
//!   nice -n 19 cargo test --release --test eval_exhaustive -- --ignored --nocapture
use poker_engine::eval::{reference, Hand};
use rayon::prelude::*;
use std::time::Instant;

#[test]
#[ignore]
fn all_seven_card_hands() {
    let t0 = Instant::now();
    let classes = reference::all_scores();
    assert_eq!(classes.len(), 7462);
    let pairs: Vec<(u8, u8)> = (0..52u8).flat_map(|a| (0..a).map(move |b| (a, b))).collect();
    let (count, hist) = pairs
        .par_iter()
        .map(|&(a, b)| {
            let mut n = 0u64;
            let mut hist = vec![0u64; 9];
            let h2 = Hand::EMPTY.add_card(a).add_card(b);
            for c in 0..b {
                let h3 = h2.add_card(c);
                for d in 0..c {
                    let h4 = h3.add_card(d);
                    for e in 0..d {
                        let h5 = h4.add_card(e);
                        for f in 0..e {
                            let h6 = h5.add_card(f);
                            for g in 0..f {
                                let fast = h6.add_card(g).eval7();
                                let slow = reference::score7(&[a, b, c, d, e, f, g]);
                                let want = classes.binary_search(&slow).unwrap() + 1;
                                assert_eq!(fast as usize, want, "{:?}", [a, b, c, d, e, f, g]);
                                hist[(slow >> 20) as usize] += 1;
                                n += 1;
                            }
                        }
                    }
                }
            }
            (n, hist)
        })
        .reduce(
            || (0, vec![0; 9]),
            |(n1, h1), (n2, h2)| (n1 + n2, h1.iter().zip(&h2).map(|(x, y)| x + y).collect()),
        );
    assert_eq!(count, 133_784_560);
    // Known 7-card category frequencies (high card .. straight flush incl. royal).
    let want = [
        23_294_460u64,
        58_627_800,
        31_433_400,
        6_461_620,
        6_180_020,
        4_047_644,
        3_473_184,
        224_848,
        41_584,
    ];
    assert_eq!(hist, want);
    eprintln!("checked {count} hands in {:.1}s", t0.elapsed().as_secs_f64());
}
