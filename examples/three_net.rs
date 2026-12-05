//! Value-net leaves on 3-way flops (three_net.rs).
//!   three_net check NET.bin CHECK.json            engine net vs torch predictions (tools/check_net3.py)
//!   three_net play [shared:]NET.bin,..|equity BOARD SB BB BTN POT STACK EXACT_ITS DL_ITS RESOLVE_ITS [exact]
//! play: solves the small flop exactly (all runouts), solves it depth-limited with each net's leaves, then
//! keeps each flop strategy, re-solves turn and river against it and measures the largest seat gain in the full
//! game (flop deviations allowed), % of pot. "exact" also prints the exact reference and equity-leaf line.

use poker_engine::cards::parse_cards;
use poker_engine::range::Range;
use poker_engine::river::parse_sizes;
use poker_engine::three::{Game3, Lock3, Options3, Spec3};
use poker_engine::three_net::Net;
use poker_engine::tree3::{Kind3, Sizes3, Tree3Config};
use std::time::Instant;

fn build(board: &str, r: [&str; 3], pot: i64, stack: i64) -> Game3 {
    let b = parse_cards(board).unwrap();
    let rs: Vec<Range> = r.iter().map(|s| Range::parse(s).unwrap()).collect();
    let s = Sizes3::same(parse_sizes("66%", false).unwrap(), parse_sizes("100%", true).unwrap());
    let tree = Tree3Config { start_street: 0, starting_pot: pot, effective_stack: stack, streets: [s.clone(), s.clone(), s], add_allin_threshold: 1.5, force_allin_threshold: 0.15, max_raises: [Some(1); 3], folded: 0 };
    Game3::new(Spec3 { board: &b, ranges: [&rs[0], &rs[1], &rs[2]], tree, rake_rate: 0.0, rake_cap: 0.0, options: Options3::default() }).unwrap()
}

/// Reach-weighted mean |strategy difference| on the flop (a's reaches).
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

/// Keep `flop`'s flop strategy, re-solve later streets for `its`, then the profile's max seat gain (% pot).
fn resolved_gain(mk: &dyn Fn() -> Game3, flop: &Game3, its: u32) -> (f64, [f64; 3]) {
    let mut g = mk();
    let locks: Vec<Lock3> = (0..g.tree.nodes.len())
        .filter_map(|id| match g.tree.nodes[id].kind {
            Kind3::Decision(p) if g.tree.nodes[id].street == 0 => Some(Lock3 { node: id, slots: None, hands: (0..g.num_hands(p as usize) as u32).collect(), strategy: flop.average_strategy(id) }),
            _ => None,
        })
        .collect();
    g.set_locks(&locks).unwrap();
    for _ in 0..its {
        g.iterate();
    }
    g.set_locks(&[]).unwrap();
    let mut f = mk();
    f.set_profile(|id, slot| if g.tree.nodes[id].street == 0 { flop.average_strategy(id) } else { g.row_strategy(id, slot) });
    let r = f.report();
    (r.max_gain() / f.starting_pot * 100.0, r.ev)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a[1] == "check" {
        let net = Net::load(&a[2]).unwrap();
        let spots: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&a[3]).unwrap()).unwrap();
        let (mut worst, mut n) = (0.0f64, 0);
        let mut net = Some(net);
        for s in spots.as_array().unwrap() {
            let board: Vec<&str> = s["board"].as_str().unwrap().split(' ').collect();
            let rs: Vec<&str> = ["sb", "bb", "btn"].iter().map(|k| s["ranges"][k].as_str().unwrap()).collect();
            let mut g = build(&board[..3].join(" "), [rs[0], rs[1], rs[2]], 1000, 4000);
            g.set_net(net.take(), 4000.0).unwrap();
            let folded: [bool; 3] = std::array::from_fn(|i| s["folded"].as_str() == Some(["sb", "bb", "btn"][i]));
            let card = parse_cards(board[3]).unwrap()[0];
            let ev = g.net_root_ev(card, s["spr"].as_f64().unwrap(), folded).unwrap();
            for (k, seat) in ["sb", "bb", "btn"].iter().enumerate() {
                for (hand, want) in s["pred"][seat].as_object().unwrap() {
                    let h = g.hands[k].iter().position(|x| x.to_string() == *hand).unwrap();
                    worst = worst.max((ev[k][h] as f64 - want.as_f64().unwrap()).abs());
                    n += 1;
                }
            }
            net = g.take_net();
        }
        println!("{n} hand values, largest |engine - torch| {worst:.2e} (EV / pot)");
        return;
    }
    let (board, pot, stack): (&str, i64, i64) = (&a[3], a[7].parse().unwrap(), a[8].parse().unwrap());
    let r = [a[4].as_str(), a[5].as_str(), a[6].as_str()];
    let (eits, dits, rits): (u32, u32, u32) = (a[9].parse().unwrap(), a[10].parse().unwrap(), a[11].parse().unwrap());
    let mk = || build(board, r, pot, stack);
    let t = Instant::now();
    let mut ex = mk();
    println!("flop {board}: {} nodes, hands {:?}, {:.0} MB per game", ex.tree.nodes.len(), [ex.num_hands(0), ex.num_hands(1), ex.num_hands(2)], ex.stored_values as f64 * 8.0 / 1e6);
    for _ in 0..eits {
        ex.iterate();
    }
    let re = if eits > 0 { ex.report() } else { poker_engine::three::Report3 { ev: [0.0; 3], br: [0.0; 3] } };
    println!("exact: {eits} its {:.0}s, max gain {:.3}% pot, EV {:.1} {:.1} {:.1}", t.elapsed().as_secs_f64(), re.max_gain() / pot as f64 * 100.0, re.ev[0], re.ev[1], re.ev[2]);
    // EXACT_ITS 0: no exact reference (only the re-solved gain of each run)
    let have_exact = eits > 0;
    let g0 = if have_exact { resolved_gain(&mk, &ex, rits) } else { (f64::NAN, re.ev) };
    println!("exact flop strategy, re-solved rest ({rits} its): {:.3}% (floor), EV {:.1} {:.1} {:.1}", g0.0, g0.1[0], g0.1[1], g0.1[2]);
    let mut runs: Vec<(&str, Option<String>)> = a[2].split(',').filter(|f| *f != "equity").map(|f| (f, Some(f.to_string()))).collect();
    if a[2].contains("equity") {
        runs.insert(0, ("equity leaves", None));
    }
    for (name, file) in runs {
        // "shared:NET": one net call per iteration instead of three; a file that is not there yet is waited for
        // "leaf:NET": only the leaf errors
        let shared = name.starts_with("shared:");
        let leaf_only = name.starts_with("leaf:");
        let file = file.map(|f| f.trim_start_matches("shared:").trim_start_matches("leaf:").to_string());
        while file.as_ref().is_some_and(|f| !std::path::Path::new(f).exists()) {
            std::thread::sleep(std::time::Duration::from_secs(20));
        }
        let mut d = mk();
        let leaves = d.set_net(file.map(|f| Net::load(&f).unwrap()), stack as f64).unwrap();
        for (id, f, p, mass, on, all) in if have_exact { d.leaf_errors(&ex) } else { vec![] } {
            println!("  leaf {id}: folded {:?}, pot {p:.0}, {:.2}% of deals, net vs exact MAE {on:.2}% (hands that get here), {all:.2}% (all starting hands)", f.iter().map(|&x| x as u8).collect::<Vec<_>>(), 100.0 * mass);
        }
        if leaf_only {
            println!("{name}: leaf errors only");
            continue;
        }
        let t = Instant::now();
        for _ in 0..dits {
            if shared {
                d.iterate_net_shared();
            } else {
                d.iterate_net();
            }
        }
        let td = t.elapsed().as_secs_f64();
        let m = if have_exact { mad(&ex, &d) } else { f64::NAN };
        let g = resolved_gain(&mk, &d, rits);
        println!("{name}: {leaves} leaves, {dits} its {td:.0}s ({:.0} ms/it), flop mad vs exact {:.4}, re-solved gain {:.3}% pot, EV {:.1} {:.1} {:.1}", td / dits as f64 * 1e3, m, g.0, g.1[0], g.1[1], g.1[2]);
    }
}
