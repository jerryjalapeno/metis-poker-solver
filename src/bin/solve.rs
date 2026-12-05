//! CLI: solve a heads-up or 3-way spot given as JSON (format in SPOT_FORMAT.md).
use poker_engine::spot::{solve_json, Dump};
use std::process::ExitCode;

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn usage() -> ExitCode {
    eprintln!("usage: solve --spot spot.json [--out result.json] [--threads N] [--dump root|all|evs] [--turn-cards K] [--quiet] [--estimate]");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut spot, mut out, mut threads, mut dump, mut quiet) = (None, None, None, Dump::Root, false);
    let mut estimate_only = false;
    let mut turn_cards: Option<usize> = None;
    let mut i = 0;
    while i < args.len() {
        let val = args.get(i + 1).cloned();
        match args[i].as_str() {
            "--spot" => spot = val,
            "--out" => out = val,
            "--threads" => threads = val.and_then(|v| v.parse::<usize>().ok()),
            "--dump" => {
                dump = match val.as_deref() {
                    Some("all") => Dump::All,
                    Some("root") => Dump::Root,
                    Some("evs") => Dump::Evs { turn_cards: 0 },
                    _ => return usage(),
                }
            }
            "--turn-cards" => {
                let k = val.and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
                turn_cards = Some(k);
            }
            "--quiet" => {
                quiet = true;
                i += 1;
                continue;
            }
            "--estimate" => {
                estimate_only = true;
                i += 1;
                continue;
            }
            _ => return usage(),
        }
        i += 2;
    }
    let Some(spot) = spot else { return usage() };
    if let Some(n) = threads {
        rayon::ThreadPoolBuilder::new().num_threads(n).build_global().expect("thread pool");
    }
    let text = match std::fs::read_to_string(&spot) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("cannot read {spot}: {e}");
            return ExitCode::from(2);
        }
    };
    if poker_engine::spot3::is_three_way(&text) {
        return solve_three(&text, out, dump, quiet, estimate_only);
    }
    if estimate_only {
        let spot: poker_engine::spot::Spot = match serde_json::from_str(&text) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: spot JSON: {e}");
                return ExitCode::from(2);
            }
        };
        return match poker_engine::spot::estimate(&spot) {
            Ok(b) => {
                println!("{{\"memory_bytes\": {b}}}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(2)
            }
        };
    }
    if let (Some(k), Dump::Evs { .. }) = (turn_cards, dump) {
        dump = Dump::Evs { turn_cards: k };
    }
    let res = solve_json(&text, dump, |tp| {
        if !quiet {
            eprintln!("iter {:5}  {:8.2}s  exploitability {:.4}% of pot", tp.iter, tp.time_s, tp.exploitability_pct);
        }
    });
    let res = match res {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    eprintln!(
        "done: {} iterations, {:.3}s (+{:.3}s build), exploitability {:.4}% of pot, EV oop {:.2} ip {:.2}, storage {:.1} MB",
        res.iterations, res.time_s, res.build_s, res.exploitability_pct, res.ev.oop, res.ev.ip, res.memory_bytes as f64 / 1e6
    );
    let json = serde_json::to_string(&res).expect("serialize");
    match out {
        Some(path) => {
            if let Err(e) = std::fs::write(&path, json) {
                eprintln!("cannot write {path}: {e}");
                return ExitCode::from(2);
            }
        }
        None => println!("{json}"),
    }
    ExitCode::SUCCESS
}

/// 3-way spots (`"players": 3`): `--dump all` adds every starting-street node; `--dump evs` adds
/// every seat's root EVs per hand (`values`).
fn solve_three(text: &str, out: Option<String>, dump: Dump, quiet: bool, estimate_only: bool) -> ExitCode {
    use poker_engine::spot3;
    if estimate_only {
        return match serde_json::from_str::<spot3::Spot3>(text).map_err(|e| e.to_string()).and_then(|s| spot3::estimate_bytes(&s)) {
            Ok(b) => {
                println!("{{\"memory_bytes\": {b}}}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(2)
            }
        };
    }
    let res = spot3::solve_json3(text, dump == Dump::All, matches!(dump, Dump::Evs { .. }), |tp| {
        if !quiet {
            eprintln!("iter {:5}  {:8.2}s  max seat gain {:.4}% of pot", tp.iter, tp.time_s, tp.exploitability_pct);
        }
    });
    let res = match res {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    eprintln!(
        "done: {} iterations, {:.3}s (+{:.3}s build), max seat gain {:.4}% of pot, EV sb {:.2} bb {:.2} btn {:.2}, storage {:.1} MB",
        res.iterations, res.time_s, res.build_s, res.exploitability_pct, res.ev.sb, res.ev.bb, res.ev.btn, res.memory_bytes as f64 / 1e6
    );
    let json = serde_json::to_string(&res).expect("serialize");
    match out {
        Some(path) => {
            if let Err(e) = std::fs::write(&path, json) {
                eprintln!("cannot write {path}: {e}");
                return ExitCode::from(2);
            }
        }
        None => println!("{json}"),
    }
    ExitCode::SUCCESS
}
