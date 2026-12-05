//! Known-answer tests for the generic CFR core: Kuhn poker and a one-street toy river.
use poker_engine::cfr::{Algorithm, Solver};
use poker_engine::games::{kuhn, toy_river};

const ALGS: [(&str, Algorithm); 3] = [("cfr", Algorithm::Cfr), ("cfr+", Algorithm::CfrPlus), ("dcfr", Algorithm::DCFR)];

/// Probability of action `a` for hand `h` at the node reached by `path`.
fn freq<G: poker_engine::cfr::Game>(s: &Solver<G>, path: &[usize], a: usize, h: usize) -> f64 {
    let node = s.root.at(path);
    let nh = node.strat_sum.len() / node.actions.len();
    node.average_strategy()[a * nh + h] as f64
}

#[test]
fn kuhn_value_and_equilibrium_family() {
    for (name, alg) in ALGS {
        let (g, tree) = kuhn();
        let mut s = Solver::new(g, tree, alg);
        for _ in 0..20_000 {
            s.iterate();
        }
        let ex = s.exploitability();
        eprintln!("{name}: ev0 {:.5} (want {:.5}), exploitability {:.2e}", ex.ev[0], -1.0 / 18.0, ex.exploitability);
        assert!((ex.ev[0] + 1.0 / 18.0).abs() < 2e-3, "{name} value {}", ex.ev[0]);
        assert!(ex.exploitability < 2e-3, "{name} exploitability {}", ex.exploitability);
        assert!((ex.ev[0] + ex.ev[1]).abs() < 1e-6);
        // Player 0 (J=0, Q=1, K=2). Root actions [Check, Bet]; path [0,1] = check, bet -> P0 [Fold, Call].
        let alpha = freq(&s, &[], 1, 0);
        let tol = 0.03;
        assert!((-tol..=1.0 / 3.0 + tol).contains(&alpha), "{name} alpha {alpha}");
        assert!(freq(&s, &[], 1, 1) < tol, "{name}: Q should never bet first");
        assert!((freq(&s, &[], 1, 2) - 3.0 * alpha).abs() < 3.0 * tol, "{name}: K bets 3 alpha");
        assert!(freq(&s, &[0, 1], 1, 0) < tol, "{name}: J never calls");
        assert!((freq(&s, &[0, 1], 1, 1) - (alpha + 1.0 / 3.0)).abs() < tol, "{name}: Q calls alpha + 1/3");
        assert!(freq(&s, &[0, 1], 1, 2) > 1.0 - tol, "{name}: K always calls");
        // Player 1: after a check [Check, Bet]; facing a bet [Fold, Call].
        assert!((freq(&s, &[0], 1, 0) - 1.0 / 3.0).abs() < tol, "{name}: J bluffs 1/3");
        assert!(freq(&s, &[0], 1, 1) < tol, "{name}: Q checks back");
        assert!(freq(&s, &[0], 1, 2) > 1.0 - tol, "{name}: K bets");
        assert!(freq(&s, &[1], 1, 0) < tol, "{name}: J folds");
        assert!((freq(&s, &[1], 1, 1) - 1.0 / 3.0).abs() < tol, "{name}: Q calls 1/3");
        assert!(freq(&s, &[1], 1, 2) > 1.0 - tol, "{name}: K calls");
        eprintln!("{name}: alpha = {alpha:.4}");
    }
}

#[test]
fn toy_river_matches_indifference() {
    for &(pot, bet) in &[(100.0, 75.0), (100.0, 33.0), (100.0, 150.0)] {
        for (name, alg) in ALGS {
            let (nuts, air) = (1.0f32, 1.0f32);
            let (g, tree) = toy_river(pot, bet, nuts, air);
            let mut s = Solver::new(g, tree, alg);
            for _ in 0..20_000 {
                s.iterate();
            }
            let bluff_ratio = bet / (pot + 2.0 * bet); // share of bluffs among bets
            let defence = pot / (pot + bet); // calling frequency
            let bluff_freq = nuts as f64 * bluff_ratio / (1.0 - bluff_ratio) / air as f64;
            let got_bet_nuts = freq(&s, &[], 1, 0);
            let got_bet_air = freq(&s, &[], 1, 1);
            let got_call = freq(&s, &[1], 1, 0);
            let got_ratio = got_bet_air / (got_bet_air + got_bet_nuts);
            let c = defence;
            let want_value = (nuts as f64 * (c * (pot / 2.0 + bet) + (1.0 - c) * pot / 2.0) - air as f64 * pot / 2.0)
                / (nuts + air) as f64;
            let ex = s.exploitability();
            eprintln!(
                "pot {pot} bet {bet} {name}: bluff ratio {got_ratio:.4} (want {bluff_ratio:.4}), call {got_call:.4} \
                 (want {defence:.4}), value {:.4} (want {want_value:.4}), exploitability {:.1e}",
                ex.ev[0], ex.exploitability
            );
            assert!(got_bet_nuts > 0.99, "{name}: nuts always bet");
            assert!((got_bet_air - bluff_freq).abs() < 0.01, "{name}: bluff freq {got_bet_air} vs {bluff_freq}");
            assert!((got_ratio - bluff_ratio).abs() < 0.01);
            assert!((got_call - defence).abs() < 0.01, "{name}: call {got_call} vs {defence}");
            assert!((ex.ev[0] - want_value).abs() < 0.05);
            assert!(ex.exploitability < 0.05);
        }
    }
}
