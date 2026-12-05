//! River solver integration tests: convergence below 0.3% of the pot, algorithm agreement, rake.
use poker_engine::spot::{solve_json, Dump};

fn spot(extra: &str) -> String {
    format!(
        r#"{{
        "board": "Ks7d2c4h9s", "starting_pot": 1100, "effective_stack": 9475,
        "oop_range": "A9s,A8s,A7s,A5s-A2s,KJo,KTs,K9s,K8s,K7s,K4s,QTo,Q9s,JTs,T9o,98s,87s,77,76s,66,55,44,33,22,AJo:0.4",
        "ip_range": "AA,KK,QQ,JJ,TT,99,88,77,AKs,AKo,AQs,AQo,AJs,KQs,KQo,KJs,QJs,JTs,T9s,98s,87s,76s,65s,54s,A5s,A4s",
        "river_bet_sizes": {{"oop": {{"bet": "33%, 75%, 150%, a", "raise": "60%, a"}},
                             "ip":  {{"bet": "33%, 75%, 150%, a", "raise": "60%, a"}}}},
        "add_allin_threshold": 0.0, "force_allin_threshold": 0.0 {extra} }}"#
    )
}

#[test]
fn river_converges_below_target() {
    let r = solve_json(&spot(r#", "target_exploitability_pct": 0.3, "max_iterations": 3000"#), Dump::All, |_| {}).unwrap();
    assert!(r.exploitability_pct <= 0.3, "{}", r.exploitability_pct);
    assert!((r.ev.oop + r.ev.ip - 1100.0).abs() < 1e-3);
    assert_eq!(r.root.actions, vec!["Check", "Bet 363", "Bet 825", "Bet 1650", "AllIn 9475"]);
    for h in &r.root.hands {
        let s: f32 = h.strategy.iter().sum();
        assert!((s - 1.0).abs() < 1e-3);
    }
    assert!(r.nodes.len() > 10);
}

#[test]
fn algorithms_agree_on_value() {
    let mut evs = vec![];
    for alg in ["dcfr", "cfr+", "cfr"] {
        let extra = format!(r#", "algorithm": "{alg}", "target_exploitability_pct": 0.05, "max_iterations": 20000"#);
        let r = solve_json(&spot(&extra), Dump::Root, |_| {}).unwrap();
        assert!(r.exploitability_pct <= 0.05, "{alg}: {}", r.exploitability_pct);
        evs.push(r.ev.oop);
    }
    // Every profile within 0.05% of the pot of equilibrium has a value within ~0.1% of the pot of the game value.
    for e in &evs {
        assert!((e - evs[0]).abs() < 1.1, "{evs:?}");
    }
}

#[test]
fn rake_lowers_both_evs() {
    let free = solve_json(&spot(r#", "target_exploitability_pct": 0.1"#), Dump::Root, |_| {}).unwrap();
    let raked =
        solve_json(&spot(r#", "target_exploitability_pct": 0.1, "rake_rate": 0.05, "rake_cap": 300"#), Dump::Root, |_| {})
            .unwrap();
    assert!(raked.exploitability_pct <= 0.1);
    let total = raked.ev.oop + raked.ev.ip;
    assert!(total < 1100.0 - 50.0 && total > 1100.0 - 300.0, "rake taken {}", 1100.0 - total);
    assert!((free.ev.oop + free.ev.ip - 1100.0).abs() < 1e-3);
}
