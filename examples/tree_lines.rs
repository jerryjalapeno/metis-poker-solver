//! Print the first-street decision lines of a spot's betting tree as JSON (no solver memory):
//! `tree_lines spot.json`
use poker_engine::spot::{tree_config, Spot};

fn main() {
    let path = std::env::args().nth(1).expect("spot.json");
    let spot: Spot = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let start = poker_engine::cards::parse_cards(&spot.board).unwrap().len() - 3;
    let tree = tree_config(&spot, start).unwrap().build();
    let lines: Vec<serde_json::Value> = tree
        .first_street_paths()
        .into_iter()
        .map(|(id, p)| serde_json::json!({"path": p, "actions": tree.nodes[id].actions.iter().map(|a| a.to_string()).collect::<Vec<_>>()}))
        .collect();
    println!("{}", serde_json::to_string(&lines).unwrap());
}
