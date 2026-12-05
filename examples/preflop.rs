//! Preflop solve CLI (docs/preflop-design.md).
//!   preflop tables OUT N2 N3     build the all-in equity tables (N2 runouts per class pair, N3 per triple)
//!   preflop solve EQ ITERS [rake] [--lev FILE] [--lev3 FILE] [--target BB] [--out PFS]
//!                  [--load-state F] [--save-state F] [--prov PROV.json]   (ITERS 0 + --load-state: reports only)
//!                                  DCFR on the 6-max tree (rake = 5% capped at 3bb); prints timing,
//!                                  exploitability every 50 iterations and the first-in raise ranges
use poker_engine::pfsolve::{load_leverages, load_leverages3, load_state, node_freqs, node_strategies, prov_report, save_state, Act, Cfg, Kind, Mode, Node, Solver, SEATS};
use poker_engine::preflop::{class_name, Equity, NC};

fn flag(a: &[String], name: &str) -> Option<String> {
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("tables") => {
            let (out, n2, n3) = (&a[2], a[3].parse().unwrap(), a[4].parse().unwrap());
            let t = std::time::Instant::now();
            let e = Equity::build(n2, n3, 0x9f1);
            e.save(out).unwrap();
            eprintln!("tables {out}: {:.0}s", t.elapsed().as_secs_f64());
            let i3 = |x: usize, y: usize, z: usize| (x * NC + y) * NC + z;
            for (x, y) in [(0, 14), (1, 28), (0, 168), (13, 28)] {
                println!("{} vs {}: {:.4} (n {})", class_name(x), class_name(y), e.eq2[x * NC + y], e.n2[x * NC + y]);
            }
            if n3 > 0 {
                let mut worst: f32 = 0.0;
                for x in (0..NC).step_by(7) {
                    for y in (0..NC).step_by(11) {
                        for z in (0..NC).step_by(13) {
                            if e.n3[i3(x, y, z)] > 0.0 {
                                worst = worst.max((e.eq3[i3(x, y, z)] + e.eq3[i3(y, x, z)] + e.eq3[i3(z, x, y)] - 1.0).abs());
                            }
                        }
                    }
                }
                let (aa, kk, qq) = (0, 14, 28);
                println!("AA/KK/QQ: {:.4} {:.4} {:.4} (n {}); worst share-sum error {worst:.2e}",
                    e.eq3[i3(aa, kk, qq)], e.eq3[i3(kk, aa, qq)], e.eq3[i3(qq, aa, kk)], e.n3[i3(aa, kk, qq)]);
            }
        }
        Some("solve") => {
            let eq = Equity::load(&a[2]).unwrap();
            let iters: u32 = a[3].parse().unwrap();
            let mut root = Node::build(&Cfg::default());
            let mut s = Solver::new(&eq);
            if a.iter().any(|x| x == "rake") {
                s.rake = Some((0.05, 3.0));
            }
            if let Some(i) = a.iter().position(|x| x == "--lev") {
                let (own, borrowed, multi) = load_leverages(&mut root, &a[i + 1]).unwrap();
                println!("leverages: {own} flop terminals own type, {borrowed} borrowed, {multi} multiway (plain equity)");
            }
            if let Some(i) = a.iter().position(|x| x == "--lev3") {
                let (own, borrowed, plain) = load_leverages3(&mut root, &a[i + 1]).unwrap();
                println!("3-way leverages: {own} own type, {borrowed} borrowed, {plain} plain equity (3-bet pots)");
            }
            if let Some(f) = flag(&a, "--load-state") {
                load_state(&mut root, &f).unwrap();
                println!("loaded state {f}");
            }
            let target: f64 = flag(&a, "--target").map(|x| x.parse().unwrap()).unwrap_or(0.002);
            let t0 = std::time::Instant::now();
            let (mut done, mut last_ev, mut last_gain) = (0, [0f64; 6], [0f64; 6]);
            for t in 1..=iters {
                s.walk(&mut root, &[[1f32; NC]; 6], Mode::Train(t));
                done = t;
                if t <= 3 || t % 50 == 0 || t == iters {
                    let mut msg = String::new();
                    if t % 50 == 0 || t == iters {
                        let ev = s.root_values(&mut root, Mode::Avg);
                        let br = s.root_values(&mut root, Mode::Br);
                        last_ev = ev;
                        for i in 0..6 {
                            last_gain[i] = br[i] - ev[i];
                        }
                        let g: Vec<String> = last_gain.iter().map(|x| format!("{x:.4}")).collect();
                        let e: Vec<String> = ev.iter().map(|x| format!("{x:.4}")).collect();
                        msg = format!(" ev [{}] gain [{}]", e.join(" "), g.join(" "));
                    }
                    println!("it {t} {:.1}s{msg}", t0.elapsed().as_secs_f64());
                    if t % 50 == 0 && last_gain.iter().all(|&g| g <= target) {
                        println!("target {target} bb/hand reached");
                        break;
                    }
                }
            }
            if done == 0 {
                let ev = s.root_values(&mut root, Mode::Avg);
                let br = s.root_values(&mut root, Mode::Br);
                last_ev = ev;
                for i in 0..6 {
                    last_gain[i] = br[i] - ev[i];
                }
                let g: Vec<String> = last_gain.iter().map(|x| format!("{x:.4}")).collect();
                println!("loaded: gain [{}]", g.join(" "));
            }
            if let Some(f) = flag(&a, "--save-state") {
                save_state(&root, &f).unwrap();
                println!("saved state {f}");
            }
            if flag(&a, "--out").is_some() || flag(&a, "--prov").is_some() {
                s.walk(&mut root, &[[1f32; NC]; 6], Mode::Report);
            }
            if let Some(f) = flag(&a, "--prov") {
                s.walk(&mut root, &[[1f32; NC]; 6], Mode::Prov);
                let rep = prov_report(&root, 0.05);
                println!("provisional: {} nodes listed", rep["nodes"].as_array().map_or(0, |v| v.len()));
                std::fs::write(&f, serde_json::to_vec(&rep).unwrap()).unwrap();
            }
            if let Some(out) = flag(&a, "--out") {
                let meta = serde_json::json!({
                    "v": 1, "stack_bb": 100, "seats": SEATS, "iterations": done,
                    "rake": s.rake.map(|(x, c)| serde_json::json!({"fraction": x, "cap_bb": c})),
                    "ev_bb": last_ev, "gain_bb": last_gain, "target_bb": target,
                    "lev": flag(&a, "--lev"), "lev3": flag(&a, "--lev3"),
                });
                let n = poker_engine::pfsolve::write_pfs(&root, &out, meta).unwrap();
                println!("wrote {out}: {n} nodes");
            }
            // first-in raise frequency per seat: walk the all-fold line
            let mut n = &root;
            let mut reach = [[1f32; NC]; 6];
            while let Kind::Dec { p, acts, kids, .. } = &n.kind {
                let f = node_freqs(n, &reach[*p]);
                let st = node_strategies(n);
                let line: Vec<String> = acts.iter().zip(&f).map(|(a, x)| format!("{}={:.3}", a.code(), x)).collect();
                let ri = acts.iter().position(|a| matches!(a, Act::Raise(_)));
                let top = ri.map_or(0, |ri| (0..NC).filter(|&h| st[h][ri] > 0.5).count());
                println!("{} first in: {} raise>50%: {}", SEATS[*p], line.join(" "), top);
                let Some(fi) = acts.iter().position(|a| *a == Act::Fold) else { break };
                for (h, x) in reach[*p].iter_mut().enumerate() {
                    *x *= st[h][fi];
                }
                n = &kids[fi];
            }
        }
        _ => eprintln!("usage: preflop tables OUT N2 N3 | preflop solve EQ ITERS [rake] [--lev FILE] [--lev3 FILE]"),
    }
}
