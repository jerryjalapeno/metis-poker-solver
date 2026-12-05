//! Evaluator table build time and raw throughput.
use poker_engine::eval::Hand;
use std::time::Instant;

fn main() {
    let t0 = Instant::now();
    let _ = Hand::from_cards(&[0, 1, 2, 3, 4, 5, 6]).eval7();
    println!("table build: {:.3}s", t0.elapsed().as_secs_f64());
    let t1 = Instant::now();
    let mut acc = 0u64;
    let mut n = 0u64;
    for a in 0..52u8 {
        let ha = Hand::EMPTY.add_card(a);
        for b in 0..a {
            let hb = ha.add_card(b);
            for c in 0..b {
                let hc = hb.add_card(c);
                for d in 0..c {
                    let hd = hc.add_card(d);
                    for e in 0..d {
                        let he = hd.add_card(e);
                        for f in 0..e {
                            let hf = he.add_card(f);
                            for g in 0..f {
                                acc += hf.add_card(g).eval7() as u64;
                                n += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    let dt = t1.elapsed().as_secs_f64();
    println!("{n} hands in {dt:.2}s single-threaded: {:.0} M/s (checksum {acc})", n as f64 / dt / 1e6);
}
