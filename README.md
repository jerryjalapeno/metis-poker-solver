# Metis poker solver

A from-scratch GTO solver for No-Limit Hold'em, written in Rust.

- **Postflop:** heads-up flop, turn and river spots with discounted CFR, multithreaded, i16/f32 storage.
- **3-way:** 3-player postflop spots (`src/spot3.rs`, `src/three*.rs`).
- **Preflop:** a 6-max 100bb preflop solver with an EV for every hand at every node (`src/pfsolve.rs`, `examples/preflop.rs`).

A library of pre-solved flops (39 heads-up spot types × 1,755 flops) can be downloaded from this repo's
[Releases](../../releases).

## Build

Needs a recent stable Rust (1.85 or newer) (https://rustup.rs).

```
cargo build --release
```

This builds `target/release/solve`.

## Solve a spot

```
target/release/solve --spot spots/flop_small_dry.json --out result.json --threads 8
```

The spot JSON gives the board, both ranges, the pot, stacks and bet sizes per street. See
[docs/SPOT_FORMAT.md](docs/SPOT_FORMAT.md). `--estimate` prints the memory needed without solving.
`--dump evs` adds per-hand EVs to the output.

The preflop solver is in `examples/preflop.rs` (`cargo run --release --example preflop`).

## Library

The release file `metis-library-v1.tar` unpacks to one folder per spot type (`srp_btn_bb` = BTN opens,
BB calls; `3bp_bb_btn` = BB 3-bets BTN, BTN calls; ...), with one `.mlf` file per flop and
`index.json` listing them. Each `.mlf` holds the solved flop: strategies, EVs and ranges at every
flop node. The format is in [docs/LIBRARY_FORMAT.md](docs/LIBRARY_FORMAT.md). `tools/libfmt.py` reads it
in Python (needs `numpy` and the `zstd` command-line tool):

```python
import libfmt
hdr, nodes = libfmt.decode(open("srp_btn_bb/As9h3d.mlf", "rb").read())
```

## Tests

```
cargo test --release
```
