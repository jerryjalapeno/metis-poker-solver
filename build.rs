//! Bake the hand-evaluator tables into the binary (see src/eval_build.rs).
use std::fmt::Write as _;

include!("src/eval_build.rs");

fn array<T: std::fmt::Display>(name: &str, ty: &str, v: &[T]) -> String {
    let mut s = format!("static {name}: [{ty}; {}] = [", v.len());
    for (i, x) in v.iter().enumerate() {
        if i % 32 == 0 {
            s.push('\n');
        }
        write!(s, "{x},").unwrap();
    }
    s.push_str("\n];\n");
    s
}

fn main() {
    println!("cargo:rerun-if-changed=src/eval_build.rs");
    let t = build_tables();
    let mut out = String::new();
    out += &array("FLUSH", "u16", &t.flush);
    out += &array("OFFSETS", "u32", &t.offsets);
    out += &array("RANKS", "u16", &t.ranks);
    out += &array("CLASS_SCORES", "u32", &t.class_scores);
    let path = std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("eval_tables.rs");
    std::fs::write(path, out).unwrap();
}
