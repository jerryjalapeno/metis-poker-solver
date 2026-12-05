//! Tree stats and kernel timings (thread CPU time, robust on a loaded box):
//! `profile_spot spot.json [iterations]`
use poker_engine::spot::{prepare, Spot};

fn cpu_now() -> f64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: valid pointer to a timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

fn main() {
    let path = std::env::args().nth(1).expect("spot.json");
    let iters: u32 = std::env::args().nth(2).map_or(2, |s| s.parse().unwrap());
    rayon::ThreadPoolBuilder::new().num_threads(1).use_current_thread().build_global().unwrap();
    let spot: Spot = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut p = prepare(&spot).unwrap();
    let g = &p.game;
    println!("hands {} / {}, level slots {:?}, stored values {}", g.num_hands(0), g.num_hands(1), g.level_slots, g.stored_values);
    for (i, s) in g.tree_stats().iter().enumerate() {
        println!("street {i}: decision {} chance {} fold {} showdown {}", s[0], s[1], s[2], s[3]);
    }
    let (sd, fold, upd) = g.kernel_bench(3000, &cpu_now);
    println!("cpu: showdown {:.2} us, fold {:.2} us, root row update {:.2} us", sd * 1e6, fold * 1e6, upd * 1e6);
    let t = cpu_now();
    for _ in 0..iters {
        p.game.iterate();
    }
    println!("cpu per iteration (1 thread): {:.3}s", (cpu_now() - t) / iters as f64);
}
