//! 3-way river/turn measurements: convergence per algorithm (EV and best-response gain per seat),
//! time per iteration, and agreement of the strategies between algorithms.
//!   cargo run --release --example three_river -- [board] [iterations] [check_every] [algs]
//! e.g. three_river "Ks 9d 5c 2h 7s" 600 50 dcfr,cfr+,cfr

use poker_engine::cards::parse_cards;
use poker_engine::postflop::Algorithm;
use poker_engine::range::Range;
use poker_engine::river::parse_sizes;
use poker_engine::three::{Game3, Options3, Spec3};
use poker_engine::tree3::{Kind3, Sizes3, Tree3Config};
use std::time::Instant;

// BTN open, SB flat, BB defend (assumed, design doc section 5)
const SB: &str = "22-99,ATs-AJs,KTs+,QTs+,JTs,T9s,98s,87s,76s,AJo,KQo";
const BB: &str = "22+,A2s+,K2s+,Q5s+,J7s+,T7s+,96s+,85s+,74s+,64s+,53s+,43s,A2o+,K8o+,Q9o+,J9o+,T8o+,98o,87o";
const BTN: &str = "22+,A2s+,K5s+,Q8s+,J8s+,T8s+,97s+,86s+,75s+,65s,54s,A5o+,K9o+,Q9o+,J9o+,T9o";

fn build(board: &str, alg: Algorithm) -> Game3 {
    let b = parse_cards(board).unwrap();
    let r: Vec<Range> = [SB, BB, BTN].iter().map(|s| Range::parse(s).unwrap()).collect();
    let s = Sizes3::same(parse_sizes("66%", false).unwrap(), parse_sizes("100%", true).unwrap());
    let start = if b.len() == 5 { 2 } else { 1 };
    let tree = Tree3Config {
        start_street: start,
        starting_pot: 1000,
        effective_stack: 4000,
        streets: [s.clone(), s.clone(), s],
        add_allin_threshold: 1.5,
        force_allin_threshold: 0.15,
        max_raises: [Some(1); 3], folded: 0,
    };
    // RAKE=rate,cap (chips), e.g. RAKE=0.05,300 (pot 1000 = 10bb: 5% capped 3bb)
    let rake: Vec<f64> = std::env::var("RAKE").unwrap_or("0,0".into()).split(',').map(|x| x.parse().unwrap()).collect();
    Game3::new(Spec3 { board: &b, ranges: [&r[0], &r[1], &r[2]], tree, rake_rate: rake[0], rake_cap: rake[1], options: Options3 { algorithm: alg, ..Options3::default() } }).unwrap()
}

/// Reach-weighted mean |difference| of average strategies over starting-street decision nodes.
fn mad(a: &Game3, b: &Game3) -> (f64, f64) {
    let mut num = 0.0;
    let mut den = 0.0;
    let mut worst = 0.0f64;
    let mut stack: Vec<(usize, [Vec<f32>; 3])> = vec![(0, a.weights.clone())];
    while let Some((id, reach)) = stack.pop() {
        let n = &a.tree.nodes[id];
        let Kind3::Decision(p) = n.kind else { continue };
        if n.street as usize != a.tree.start_street {
            continue;
        }
        let p = p as usize;
        let nh = a.num_hands(p);
        let (sa, sb) = (a.average_strategy(id), b.average_strategy(id));
        let (mut nn, mut dd) = (0.0, 0.0);
        for h in 0..nh {
            let w = reach[p][h] as f64;
            for k in 0..n.num_children as usize {
                nn += w * (sa[k * nh + h] - sb[k * nh + h]).abs() as f64;
            }
            dd += w;
        }
        if dd > 0.0 {
            num += nn / 2.0;
            den += dd;
            if dd > 1.0 {
                worst = worst.max(nn / 2.0 / dd);
            }
        }
        for (k, c) in n.children().enumerate() {
            let mut r = reach.clone();
            for h in 0..nh {
                r[p][h] *= sa[k * nh + h];
            }
            stack.push((c, r));
        }
    }
    (num / den.max(1e-12), worst)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let board = args.get(1).map(String::as_str).unwrap_or("Ks 9d 5c 2h 7s");
    let iters: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(500);
    let every: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(50);
    let algs = args.get(4).map(String::as_str).unwrap_or("dcfr,cfr+");
    let mut games = Vec::new();
    for name in algs.split(',') {
        let alg = Algorithm::parse(name).expect("algorithm");
        let t0 = Instant::now();
        let mut g = build(board, alg);
        let pot = g.starting_pot;
        if games.is_empty() {
            println!(
                "board {board}: hands SB {} BB {} BTN {}, decision nodes {}, stored values {} ({:.1} MB f32), build {:.2}s",
                g.num_hands(0),
                g.num_hands(1),
                g.num_hands(2),
                g.tree.decision_count(),
                g.stored_values,
                g.stored_values as f64 * 8.0 / 1e6,
                t0.elapsed().as_secs_f64()
            );
        }
        if std::env::var("KBENCH").is_ok() && g.tree.start_street == 2 {
            let (a, b, c) = g.kernel_bench(200);
            println!("kernel us/call: 3-way showdown {:.1}, 2-way {:.1}, n_all {:.1}", a * 1e6, b * 1e6, c * 1e6);
            return;
        }
        let mut solve = 0.0;
        for i in 1..=iters {
            let t = Instant::now();
            g.iterate();
            solve += t.elapsed().as_secs_f64();
            if i % every == 0 || i == iters {
                let t = Instant::now();
                let rep = g.report();
                let rt = t.elapsed().as_secs_f64();
                let rake_paid = -(rep.ev[0] + rep.ev[1] + rep.ev[2]);
                let gp: Vec<String> = (0..3).map(|p| format!("{:.4}", rep.gain(p) / pot * 100.0)).collect();
                println!(
                    "{name} it {i:5} solve {solve:7.2}s ({:.1} ms/it) report {rt:.2}s | EV {:.2} {:.2} {:.2} rake {:.2} | gain % pot [{}] max {:.4}",
                    solve / i as f64 * 1e3,
                    rep.ev[0],
                    rep.ev[1],
                    rep.ev[2],
                    rake_paid,
                    gp.join(" "),
                    rep.max_gain() / pot * 100.0
                );
            }
        }
        games.push((name.to_string(), g));
    }
    for i in 0..games.len() {
        for j in i + 1..games.len() {
            let (m, w) = mad(&games[i].1, &games[j].1);
            println!("mad {} vs {}: reach-weighted {:.4}, worst node {:.4}", games[i].0, games[j].0, m, w);
        }
    }
}
