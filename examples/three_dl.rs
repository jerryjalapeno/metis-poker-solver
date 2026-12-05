//! Depth-limited validation on a 3-way turn spot (docs/3way-design.md 7b, item 1).
//!   three_dl [board] [exact_its] [weak_its] [dl_its]
//! Solves the full turn spot (exact) and a weakly solved blueprint, then depth-limited solves with
//! K = 1 and K = 4 continuations from each blueprint. Reports, per depth-limited solve:
//! * mad: reach-weighted strategy difference to the exact solve on turn nodes;
//! * gain with the blueprint river and with the exact river: the profile (depth-limited turn
//!   strategy + that river) evaluated in the full game, max per-seat best-response gain, % pot.

use poker_engine::cards::parse_cards;
use poker_engine::range::Range;
use poker_engine::river::parse_sizes;
use poker_engine::three::{Game3, Lock3, Options3, Spec3};
use poker_engine::tree3::{Kind3, Sizes3, Tree3Config};
use std::time::Instant;

const SB: &str = "22-99,ATs-AJs,KTs+,QTs+,JTs,T9s,98s,87s,76s,AJo,KQo";
const BB: &str = "22+,A2s+,K2s+,Q5s+,J7s+,T7s+,96s+,85s+,74s+,64s+,53s+,43s,A2o+,K8o+,Q9o+,J9o+,T8o+,98o,87o";
const BTN: &str = "22+,A2s+,K5s+,Q8s+,J8s+,T8s+,97s+,86s+,75s+,65s,54s,A5o+,K9o+,Q9o+,J9o+,T9o";

fn build(board: &str) -> Game3 {
    let b = parse_cards(board).unwrap();
    let r: Vec<Range> = [SB, BB, BTN].iter().map(|s| Range::parse(s).unwrap()).collect();
    let s = Sizes3::same(parse_sizes("66%", false).unwrap(), parse_sizes("100%", true).unwrap());
    let tree = Tree3Config { start_street: 1, starting_pot: 1000, effective_stack: 4000, streets: [s.clone(), s.clone(), s], add_allin_threshold: 1.5, force_allin_threshold: 0.15, max_raises: [Some(1); 3], folded: 0 };
    Game3::new(Spec3 { board: &b, ranges: [&r[0], &r[1], &r[2]], tree, rake_rate: 0.0, rake_cap: 0.0, options: Options3::default() }).unwrap()
}

fn solve(g: &mut Game3, its: u32) -> f64 {
    let t = Instant::now();
    for _ in 0..its {
        g.iterate();
    }
    t.elapsed().as_secs_f64()
}

/// Reach-weighted mean |difference| on starting-street nodes (a's reaches).
fn mad(a: &Game3, b: &Game3) -> f64 {
    let (mut num, mut den) = (0.0, 0.0);
    let mut stack: Vec<(usize, [Vec<f32>; 3])> = vec![(0, a.weights.clone())];
    while let Some((id, reach)) = stack.pop() {
        let n = &a.tree.nodes[id];
        let Kind3::Decision(p) = n.kind else { continue };
        let p = p as usize;
        let nh = a.num_hands(p);
        let (sa, sb) = (a.average_strategy(id), b.average_strategy(id));
        for h in 0..nh {
            let w = reach[p][h] as f64;
            num += w * (0..n.num_children as usize).map(|k| (sa[k * nh + h] - sb[k * nh + h]).abs() as f64).sum::<f64>() / 2.0;
            den += w;
        }
        for (k, c) in n.children().enumerate() {
            let mut r = reach.clone();
            for h in 0..nh {
                r[p][h] *= sa[k * nh + h];
            }
            stack.push((c, r));
        }
    }
    num / den
}

/// Max per-seat gain (% pot) of: turn rows from `turn`, later rows from `river`, in the full game.
fn profile_gain(board: &str, turn: &Game3, river: &Game3) -> (f64, [f64; 3]) {
    let mut f = build(board);
    let start = f.tree.start_street;
    let streets: Vec<usize> = f.tree.nodes.iter().map(|n| n.street as usize).collect();
    f.set_profile(|id, slot| if streets[id] == start { turn.row_strategy(id, slot) } else { river.row_strategy(id, slot) });
    let r = f.report();
    (r.max_gain() / f.starting_pot * 100.0, r.ev)
}

/// Keep `turn`'s starting-street strategy (locked), re-solve the rest for `its` iterations, then
/// evaluate the whole profile without locks (turn deviations allowed): max per-seat gain, % pot.
fn resolved_gain(board: &str, turn: &Game3, its: u32) -> f64 {
    let mut g = build(board);
    let start = g.tree.start_street;
    let locks: Vec<Lock3> = (0..g.tree.nodes.len())
        .filter_map(|id| match g.tree.nodes[id].kind {
            Kind3::Decision(p) if g.tree.nodes[id].street as usize == start => {
                Some(Lock3 { node: id, slots: None, hands: (0..g.num_hands(p as usize) as u32).collect(), strategy: turn.average_strategy(id) })
            }
            _ => None,
        })
        .collect();
    g.set_locks(&locks).unwrap();
    solve(&mut g, its);
    let mut f = build(board);
    f.set_profile(|id, slot| g.row_strategy(id, slot));
    f.report().max_gain() / f.starting_pot * 100.0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let board = args.get(1).map(String::as_str).unwrap_or("Ks 9d 5c 2h");
    let exact_its: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(500);
    let weak_its: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(40);
    let dl_its: u32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(300);
    let mut exact = build(board);
    let te = solve(&mut exact, exact_its);
    let re = exact.report();
    println!("exact: {exact_its} its {te:.1}s, max gain {:.4}% pot, EV {:.2} {:.2} {:.2}", re.max_gain() / 10.0, re.ev[0], re.ev[1], re.ev[2]);
    let mut weak = build(board);
    let tw = solve(&mut weak, weak_its);
    let rw = weak.report();
    let (gw, _) = profile_gain(board, &weak, &weak);
    let ge = resolved_gain(board, &exact, dl_its);
    println!("exact turn + re-solved river: {ge:.4}% (re-solve noise floor)");
    println!("weak blueprint: {weak_its} its {tw:.1}s, max gain {:.4}% pot (as a profile {gw:.4}), turn mad vs exact {:.4}", rw.max_gain() / 10.0, mad(&exact, &weak));
    for (bname, bp) in [("exact", &exact), ("weak", &weak)] {
        for k in [1usize, 4] {
            let mut d = build(board);
            let leaves = d.set_depth_limit(bp, k, 5.0).unwrap();
            let td = solve(&mut d, dl_its);
            let rd = d.report();
            let (g_bp, ev_bp) = profile_gain(board, &d, bp);
            let (g_ex, _) = profile_gain(board, &d, &exact);
            let g_rs = resolved_gain(board, &d, dl_its);
            println!(
                "DL bp={bname} K={k}: {leaves} leaves, {dl_its} its {td:.1}s ({:.0} ms/it), DL-game gain {:.4}% | turn mad vs exact {:.4} | profile gain: bp river {g_bp:.4}%, exact river {g_ex:.4}%, re-solved river {g_rs:.4}% | EV {:.2} {:.2} {:.2}",
                td / dl_its as f64 * 1e3,
                rd.max_gain() / 10.0,
                mad(&exact, &d),
                ev_bp[0],
                ev_bp[1],
                ev_bp[2]
            );
        }
    }
}
