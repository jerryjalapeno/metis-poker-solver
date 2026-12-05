//! Depth-limited 3-way flops with a value net at the turn (DeepStack style; docs/3way-design.md 7b).
//!
//! Every chance node that leads to a turn decision is a leaf. Before each traversal the three seats'
//! current reaches are pushed down the flop tree, and for every leaf and turn card the net gives every hand's
//! EV (share of the pot) from the three ranges. All-in lines still run out exactly.
//! The net is one of tools/value3.py (deep sets or set attention), written by tools/export_net3.py.

use crate::cards::{bit, Card, CardSet};
use crate::three::{Game3, Mode3};
use crate::tree3::Kind3;
use rayon::prelude::*;
use std::collections::HashMap;

/// x -> x^T W + b, W stored `[in][out]`
pub struct Linear {
    pub nin: usize,
    pub nout: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl Linear {
    fn apply(&self, x: &[f32], out: &mut Vec<f32>) {
        let n = x.len() / self.nin;
        out.clear();
        out.reserve(n * self.nout);
        let k = self.nout;
        for row in x.chunks_exact(self.nin) {
            let start = out.len();
            out.extend_from_slice(&self.b);
            let o = &mut out[start..];
            // four input rows per pass: fewer loads and stores of `o`
            let mut four = row.chunks_exact(4);
            let mut ws = self.w.chunks_exact(4 * k);
            for (xs, wi) in (&mut four).zip(&mut ws) {
                let (w0, r) = wi.split_at(k);
                let (w1, r) = r.split_at(k);
                let (w2, w3) = r.split_at(k);
                for ((((o, a), b), c), e) in o.iter_mut().zip(w0).zip(w1).zip(w2).zip(w3) {
                    *o += xs[0] * a + xs[1] * b + xs[2] * c + xs[3] * e;
                }
            }
            let done = row.len() - four.remainder().len();
            for (&xi, wi) in four.remainder().iter().zip(self.w[done * k..].chunks_exact(k)) {
                axpy(o, xi, wi);
            }
        }
    }
}

#[inline]
fn axpy(o: &mut [f32], x: f32, w: &[f32]) {
    for (o, &w) in o.iter_mut().zip(w) {
        *o += x * w;
    }
}

/// e^x (Cephes polynomial, vectorises; relative error about 1e-7; 0 below -87)
#[inline]
fn exp(x: f32) -> f32 {
    let y = x.clamp(-87.0, 87.0);
    let n = (y * std::f32::consts::LOG2_E).round_ties_even();
    let r = y - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let p = ((((1.987_569_1e-4 * r + 1.398_199_9e-3) * r + 8.333_452e-3) * r + 4.166_579_6e-2) * r + 1.666_666_5e-1) * r + 0.5;
    let p = p * r * r + r + 1.0;
    let scaled = p * f32::from_bits(((n as i32 + 127) as u32) << 23);
    if x < -87.0 {
        0.0
    } else {
        scaled
    }
}

/// Softmax of every row of `n` values.
fn softmax_rows(v: &mut [f32], n: usize) {
    for row in v.chunks_exact_mut(n) {
        let m = row.iter().fold(f32::MIN, |a, &b| a.max(b));
        let mut t = 0.0;
        for x in row.iter_mut() {
            *x = exp(*x - m);
        }
        for x in row.iter() {
            t += x;
        }
        let inv = 1.0 / t;
        for x in row.iter_mut() {
            *x *= inv;
        }
    }
}

/// Layer norm over the last dimension (PyTorch, eps 1e-5), out of place.
pub struct Norm {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl Norm {
    fn apply(&self, x: &[f32], out: &mut Vec<f32>) {
        let d = self.w.len();
        out.clear();
        for row in x.chunks_exact(d) {
            let mean = row.iter().sum::<f32>() / d as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let inv = 1.0 / (var + 1e-5).sqrt();
            out.extend(row.iter().zip(&self.w).zip(&self.b).map(|((v, w), b)| (v - mean) * inv * w + b));
        }
    }
}

/// erf, Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7)
fn erf(x: f32) -> f32 {
    let s = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let p = ((((1.061_405_4 * t - 1.453_152) * t + 1.421_413_7) * t - 0.284_496_74) * t + 0.254_829_6) * t;
    s * (1.0 - p * exp(-x * x))
}

fn gelu(v: &mut [f32]) {
    for x in v.iter_mut() {
        *x *= 0.5 * (1.0 + erf(*x * std::f32::consts::FRAC_1_SQRT_2));
    }
}

struct Block {
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
    a: Linear,
    b: Linear,
}

pub struct DeepSets {
    pub dim: usize,
    pub nfeat: usize,
    inp1: Linear,
    inp2: Linear,
    blocks: Vec<Block>,
    out: Linear,
}

impl DeepSets {
    /// Little-endian: u32 magic "MN3D", dim, depth, nfeat, then the tensors in the order of
    /// tools/export_net3.py (weights transposed to `[in][out]`).
    pub fn load(path: &str) -> Result<DeepSets, String> {
        let raw = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let u = |i: usize| u32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap()) as usize;
        if raw.len() < 16 || &raw[0..4] != b"MN3D" {
            return Err(format!("{path}: not a MN3D net"));
        }
        let (dim, depth, nfeat) = (u(1), u(2), u(3));
        let data: Vec<f32> = raw[16..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut at = 0usize;
        let mut take = |n: usize| -> Result<Vec<f32>, String> {
            let v = data.get(at..at + n).ok_or("net file too short")?.to_vec();
            at += n;
            Ok(v)
        };
        let mut lin = |nin: usize, nout: usize| -> Result<Linear, String> { Ok(Linear { nin, nout, w: take(nin * nout)?, b: take(nout)? }) };
        let inp1 = lin(nfeat, dim)?;
        let inp2 = lin(dim, dim)?;
        let mut blocks = Vec::new();
        for _ in 0..depth {
            let ln = lin(1, 4 * dim)?; // layer-norm weight and bias, same layout as a 1 x 4D linear
            let a = lin(4 * dim, 2 * dim)?;
            let b = lin(2 * dim, dim)?;
            blocks.push(Block { ln_w: ln.w, ln_b: ln.b, a, b });
        }
        let out = lin(dim, 1)?;
        if at != data.len() {
            return Err(format!("{path}: {} trailing values", data.len() - at));
        }
        Ok(DeepSets { dim, nfeat, inp1, inp2, blocks, out })
    }

    /// Unprojected EV / pot per token (see `Net::eval`).
    fn raw_ev(&self, feat: &[f32], seat: &[u8], w: &[f32]) -> Vec<f32> {
        let d = self.dim;
        let t = seat.len();
        let (mut x, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new());
        self.inp1.apply(feat, &mut y);
        gelu(&mut y);
        self.inp2.apply(&y, &mut x);
        let mut cat = vec![0.0f32; 4 * d];
        for blk in &self.blocks {
            let mut pool = vec![0.0f32; 3 * d];
            for i in 0..t {
                let s = seat[i] as usize;
                for (p, &xi) in pool[s * d..s * d + d].iter_mut().zip(&x[i * d..i * d + d]) {
                    *p += xi * w[i];
                }
            }
            z.clear();
            for i in 0..t {
                let s = seat[i] as usize;
                cat[..d].copy_from_slice(&x[i * d..i * d + d]);
                for k in 0..3 {
                    let q = (s + k) % 3;
                    cat[(k + 1) * d..(k + 2) * d].copy_from_slice(&pool[q * d..q * d + d]);
                }
                let mean = cat.iter().sum::<f32>() / (4 * d) as f32;
                let var = cat.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (4 * d) as f32;
                let inv = 1.0 / (var + 1e-5).sqrt();
                z.extend(cat.iter().zip(&blk.ln_w).zip(&blk.ln_b).map(|((v, w), b)| (v - mean) * inv * w + b));
            }
            blk.a.apply(&z, &mut y);
            gelu(&mut y);
            blk.b.apply(&y, &mut z);
            for (a, b) in x.iter_mut().zip(&z) {
                *a += b;
            }
        }
        self.out.apply(&x, &mut y);
        y
    }
}

/// Sequential reader of the tensors of a net file.
struct Tensors {
    data: Vec<f32>,
    at: usize,
}

impl Tensors {
    fn take(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let v = self.data.get(self.at..self.at + n).ok_or("net file too short")?.to_vec();
        self.at += n;
        Ok(v)
    }
    fn lin(&mut self, nin: usize, nout: usize) -> Result<Linear, String> {
        Ok(Linear { nin, nout, w: self.take(nin * nout)?, b: self.take(nout)? })
    }
    fn norm(&mut self, d: usize) -> Result<Norm, String> {
        Ok(Norm { w: self.take(d)?, b: self.take(d)? })
    }
}

pub struct SetBlock {
    pub nx: Norm,
    pub nf: Norm,
    pub np: Norm,
    pub pts: Vec<f32>,
    /// per head: the points' queries as `[key dim][point]`
    pub qt: Vec<f32>,
    pub kv1: Linear,
    pub q2: Linear,
    pub kv2: Linear,
    pub o1: Linear,
    pub o2: Linear,
    pub seats: Vec<f32>,
    pub ff1: Linear,
    pub ff2: Linear,
}

/// Induced-point set attention (tools/value3.py `SetNet`): M learned points per layer read the hands
/// (weighted by range), the hands read the points back; linear in the number of hands.
pub struct SetNet {
    pub dim: usize,
    pub nfeat: usize,
    pub heads: usize,
    pub points: usize,
    pub inp1: Linear,
    pub inp2: Linear,
    pub blocks: Vec<SetBlock>,
    pub out_n: Norm,
    pub out: Linear,
}

impl SetNet {
    /// u32s after the magic "MN3S": dim, depth, nfeat, heads, points; then the tensors in the order of
    /// tools/export_net3.py.
    fn read(raw: &[u8]) -> Result<SetNet, String> {
        if raw.len() < 24 {
            return Err("net file too short".into());
        }
        let u = |i: usize| u32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap()) as usize;
        let (dim, depth, nfeat, heads, points) = (u(1), u(2), u(3), u(4), u(5));
        if heads == 0 || dim % heads != 0 {
            return Err("net file: bad heads".into());
        }
        let mut t = Tensors { data: raw[24..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(), at: 0 };
        let inp1 = t.lin(nfeat, dim)?;
        let inp2 = t.lin(dim, dim)?;
        let dh = dim / heads;
        let mut blocks = Vec::new();
        for _ in 0..depth {
            let pts = t.take(points * dim)?;
            let (nx, np, nf) = (t.norm(dim)?, t.norm(dim)?, t.norm(dim)?);
            let (q1, kv1, q2, kv2) = (t.lin(dim, dim)?, t.lin(dim, 2 * dim)?, t.lin(dim, dim)?, t.lin(dim, 2 * dim)?);
            let (o1, o2) = (t.lin(dim, dim)?, t.lin(dim, dim)?);
            let seats = t.take(heads * 3)?;
            let (ff1, ff2) = (t.lin(dim, 2 * dim)?, t.lin(2 * dim, dim)?);
            let mut q = Vec::new();
            q1.apply(&pts, &mut q);
            let scale = 1.0 / (dh as f32).sqrt();
            let mut qt = vec![0.0; dim * points];
            for m in 0..points {
                for c in 0..dim {
                    qt[c * points + m] = q[m * dim + c] * scale;
                }
            }
            blocks.push(SetBlock { nx, nf, np, pts, qt, kv1, q2, kv2, o1, o2, seats, ff1, ff2 });
        }
        let (out_n, out) = (t.norm(dim)?, t.lin(dim, 1)?);
        if t.at != t.data.len() {
            return Err(format!("{} trailing values in the net file", t.data.len() - t.at));
        }
        Ok(SetNet { dim, nfeat, heads, points, inp1, inp2, blocks, out_n, out })
    }

    fn raw_ev(&self, feat: &[f32], seat: &[u8], w: &[f32]) -> Vec<f32> {
        let (d, hd, pm, t) = (self.dim, self.heads, self.points, seat.len());
        let dh = d / hd;
        let logw: Vec<f32> = w.iter().map(|&x| x.max(1e-9).ln()).collect();
        let (mut x, mut y, mut z, mut xn, mut h, mut kv) = (vec![], vec![], vec![], vec![], vec![], vec![]);
        self.inp1.apply(feat, &mut y);
        gelu(&mut y);
        self.inp2.apply(&y, &mut x);
        let mut tokens = vec![0.0f32; pm];
        let mut k2t = vec![0.0f32; d * pm];
        let scale = 1.0 / (dh as f32).sqrt();
        for blk in &self.blocks {
            blk.nx.apply(&x, &mut xn);
            // the points read the hands
            blk.kv1.apply(&xn, &mut kv);
            let mut sc = vec![0.0f32; hd * pm * t]; // [head][point][token]
            for i in 0..t {
                let key = &kv[2 * d * i..2 * d * i + d];
                for a in 0..hd {
                    tokens.fill(logw[i] + blk.seats[a * 3 + seat[i] as usize]);
                    for (&x, q) in key[a * dh..(a + 1) * dh].iter().zip(blk.qt[a * dh * pm..].chunks_exact(pm)) {
                        axpy(&mut tokens, x, q);
                    }
                    for (m, &v) in tokens.iter().enumerate() {
                        sc[(a * pm + m) * t + i] = v;
                    }
                }
            }
            softmax_rows(&mut sc, t);
            let mut read = vec![0.0f32; pm * d];
            for a in 0..hd {
                for m in 0..pm {
                    let o = &mut read[m * d + a * dh..m * d + (a + 1) * dh];
                    for (i, &p) in sc[(a * pm + m) * t..(a * pm + m + 1) * t].iter().enumerate() {
                        axpy(o, p, &kv[2 * d * i + d + a * dh..2 * d * i + d + (a + 1) * dh]);
                    }
                }
            }
            blk.o1.apply(&read, &mut y);
            for (a, b) in y.iter_mut().zip(&blk.pts) {
                *a += b;
            }
            blk.np.apply(&y, &mut h);
            // the hands read the points
            blk.kv2.apply(&h, &mut kv);
            for m in 0..pm {
                for c in 0..d {
                    k2t[c * pm + m] = kv[2 * d * m + c] * scale;
                }
            }
            blk.q2.apply(&xn, &mut y);
            z.clear();
            z.resize(t * d, 0.0);
            for i in 0..t {
                for a in 0..hd {
                    tokens.fill(0.0);
                    for c in a * dh..(a + 1) * dh {
                        axpy(&mut tokens, y[i * d + c], &k2t[c * pm..(c + 1) * pm]);
                    }
                    softmax_rows(&mut tokens, pm);
                    let o = &mut z[i * d + a * dh..i * d + (a + 1) * dh];
                    for (m, &p) in tokens.iter().enumerate() {
                        axpy(o, p, &kv[2 * d * m + d + a * dh..2 * d * m + d + (a + 1) * dh]);
                    }
                }
            }
            blk.o2.apply(&z, &mut y);
            for (a, b) in x.iter_mut().zip(&y) {
                *a += b;
            }
            blk.nf.apply(&x, &mut xn);
            blk.ff1.apply(&xn, &mut y);
            gelu(&mut y);
            blk.ff2.apply(&y, &mut z);
            for (a, b) in x.iter_mut().zip(&z) {
                *a += b;
            }
        }
        self.out_n.apply(&x, &mut xn);
        self.out.apply(&xn, &mut y);
        y
    }
}

/// A value net of either architecture.
pub enum Net {
    Deep(DeepSets),
    Set(SetNet),
}

impl Net {
    pub fn load(path: &str) -> Result<Net, String> {
        let raw = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        match raw.get(0..4) {
            Some(b"MN3S") => Ok(Net::Set(SetNet::read(&raw).map_err(|e| format!("{path}: {e}"))?)),
            _ => Ok(Net::Deep(DeepSets::load(path)?)),
        }
    }

    pub fn nfeat(&self) -> usize {
        match self {
            Net::Deep(n) => n.nfeat,
            Net::Set(n) => n.nfeat,
        }
    }

    /// EV / pot per token. `feat`: T x nfeat; `seat`, `w` (weights normalised to 1 per seat) per token;
    /// `folded` flags per seat (folded tokens get 0); the active seats' weighted EVs add up to the pot.
    pub fn eval(&self, feat: &[f32], seat: &[u8], w: &[f32], folded: [bool; 3]) -> Vec<f32> {
        let y = match self {
            Net::Deep(n) => n.raw_ev(feat, seat, w),
            Net::Set(n) => n.raw_ev(feat, seat, w),
        };
        let t = seat.len();
        let n_act = 3.0 - folded.iter().filter(|&&f| f).count() as f32;
        let tot: f32 = (0..t).filter(|&i| !folded[seat[i] as usize]).map(|i| w[i] * y[i]).sum();
        (0..t).map(|i| if folded[seat[i] as usize] { 0.0 } else { y[i] + (1.0 - tot) / n_act }).collect()
    }
}

/// One turn card: pairwise equities and the static features of every hand.
pub struct TurnCard {
    pub card: Card,
    pub board: CardSet,
    /// equity of seat a's hand against seat b's hand (compatible, unblocked pairs; else NaN), `[a][b]`
    pub eq: [[Vec<f32>; 3]; 3],
    /// per seat and hand: the 10 card features (NaN rows: blocked)
    pub stat: [Vec<[f32; 10]>; 3],
    pub rank_board: Vec<f32>,
}

pub struct NetLeaves {
    /// None: baseline leaves, EV proportional to the product of the equities against the other active seats
    pub net: Option<Net>,
    pub turns: Vec<TurnCard>,
    /// leaf chance node -> per-seat values for the traverser being updated
    pub vals: HashMap<usize, [Vec<f32>; 3]>,
    pub leaves: Vec<usize>,
    pub stack_total: f64,
}

/// One net call: every unblocked hand of every seat on one turn card of one leaf.
pub struct NetInput {
    pub leaf: usize,
    pub card: Card,
    pub folded: [bool; 3],
    /// tokens x 37: 13 hand features, seat one-hot, 21 board features
    pub feat: Vec<f32>,
    pub seat: Vec<u8>,
    /// joint weight, 1 per seat
    pub w: Vec<f32>,
    /// hand index within the seat's `Game3::hands`
    pub hand: Vec<u32>,
    /// the equity-product baseline's unscaled value
    base: Vec<f32>,
}

/// One turn card of one leaf during a refresh.
struct Cell {
    leaf: usize,
    n: [Vec<f64>; 3],
    input: Option<NetInput>,
}

impl NetLeaves {
    /// EV / pot per token.
    fn eval(&self, x: &NetInput) -> Vec<f32> {
        match &self.net {
            Some(net) => net.eval(&x.feat, &x.seat, &x.w, x.folded),
            None => {
                let t: f32 = x.base.iter().zip(&x.w).map(|(b, w)| b * w).sum();
                x.base.iter().map(|b| b / t.max(1e-12)).collect()
            }
        }
    }

    pub fn is_leaf(&self, node: usize) -> bool {
        self.vals.contains_key(&node)
    }
}

fn card_features(hole: [u8; 2], board: &[Card]) -> [f32; 10] {
    let (a, b) = (hole[0].max(hole[1]), hole[0].min(hole[1]));
    let (ra, rb) = (a >> 2, b >> 2);
    let cnt = |r: u8| board.iter().filter(|&&c| c >> 2 == r).count() as f32;
    let sc = |s: u8| board.iter().filter(|&&c| c & 3 == s).count() as f32;
    let mut ranks: Vec<u8> = board.iter().map(|&c| c >> 2).collect();
    ranks.sort_unstable();
    ranks.dedup();
    let over = |r: u8| ranks.iter().filter(|&&x| x > r).count() as f32;
    [
        ra as f32 / 12.0,
        rb as f32 / 12.0,
        (ra == rb) as u8 as f32,
        (a & 3 == b & 3) as u8 as f32,
        cnt(ra) / 2.0,
        cnt(rb) / 2.0,
        sc(a & 3) / 4.0,
        sc(b & 3) / 4.0,
        over(ra) / 4.0,
        over(rb) / 4.0,
    ]
}

fn board_features(board: &[Card], spr: f64, folded: [bool; 3]) -> Vec<f32> {
    let mut v = vec![0.0f32; 21];
    for &c in board {
        v[(c >> 2) as usize] += 0.5;
    }
    let mut sc = [0.0f32; 4];
    for &c in board {
        sc[(c & 3) as usize] += 1.0;
    }
    sc.sort_by(|a, b| b.partial_cmp(a).unwrap());
    for (o, s) in v[13..17].iter_mut().zip(sc) {
        *o = s / 4.0;
    }
    v[17] = (spr.ln() / 2.0) as f32;
    for s in 0..3 {
        v[18 + s] = folded[s] as u8 as f32;
    }
    v
}

impl Game3 {
    /// Turn every chance node that deals the turn before a decision into a net leaf (flop starts).
    /// `stack_total`: effective stack at the flop plus each seat's third of the starting pot.
    pub fn set_net(&mut self, net: Option<Net>, effective_stack: f64) -> Result<usize, String> {
        if self.tree.start_street != crate::tree::FLOP {
            return Err("net leaves need a flop start".into());
        }
        if let Some(n) = net.as_ref().filter(|n| n.nfeat() != 13 + 3 + 21) {
            return Err(format!("net has {} features, expected 37", n.nfeat()));
        }
        let leaves: Vec<usize> = (0..self.tree.nodes.len())
            .filter(|&i| self.tree.nodes[i].is_turn_leaf(&self.tree.nodes))
            .collect();
        let base: Vec<Card> = self.board.clone();
        let mask0 = self.root_ctx().board;
        let turns: Vec<TurnCard> = (0..52u8)
            .filter(|&c| mask0 & bit(c) == 0)
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|c| {
                let mut board = base.clone();
                board.push(c);
                let bm = mask0 | bit(c);
                let rivers: Vec<Card> = (0..52u8).filter(|&r| bm & bit(r) == 0).collect();
                // strength of every hand on every river (u16::MAX: blocked)
                let ranks: Vec<[Vec<u16>; 3]> = rivers
                    .iter()
                    .map(|&r| {
                        std::array::from_fn(|p| {
                            let hb = board.iter().chain([&r]).fold(crate::eval::Hand::EMPTY, |h, &c| h.add_card(c));
                            self.hands[p].iter().map(|h| if h.mask() & (bm | bit(r)) != 0 { u16::MAX } else { hb.add_card(h.0).add_card(h.1).eval7() }).collect()
                        })
                    })
                    .collect();
                let eq: [[Vec<f32>; 3]; 3] = std::array::from_fn(|a| {
                    std::array::from_fn(|b| {
                        if a == b {
                            return vec![];
                        }
                        let (na, nb) = (self.num_hands(a), self.num_hands(b));
                        let mut m = vec![f32::NAN; na * nb];
                        for x in 0..na {
                            let mx = self.hands[a][x].mask();
                            if mx & bm != 0 {
                                continue;
                            }
                            for y in 0..nb {
                                let my = self.hands[b][y].mask();
                                if my & (bm | mx) != 0 {
                                    continue;
                                }
                                let (mut s, mut n) = (0.0f32, 0u32);
                                for rk in &ranks {
                                    let (ra, rb) = (rk[a][x], rk[b][y]);
                                    if ra != u16::MAX && rb != u16::MAX {
                                        n += 1;
                                        s += if ra > rb { 1.0 } else if ra == rb { 0.5 } else { 0.0 };
                                    }
                                }
                                m[x * nb + y] = s / n as f32;
                            }
                        }
                        m
                    })
                });
                let stat = std::array::from_fn(|p| {
                    self.hands[p].iter().map(|h| if h.mask() & bm != 0 { [f32::NAN; 10] } else { card_features([h.0, h.1], &board) }).collect()
                });
                TurnCard { card: c, board: bm, eq, stat, rank_board: board.iter().map(|&c| c as f32).collect() }
            })
            .collect();
        let vals = leaves.iter().map(|&l| (l, Default::default())).collect();
        let stack_total = effective_stack + self.starting_pot / 3.0;
        let n = leaves.len();
        self.net = Some(NetLeaves { net, turns, vals, leaves, stack_total });
        Ok(n)
    }

    /// Remove the net leaves, giving the net back.
    pub fn take_net(&mut self) -> Option<Net> {
        self.net.take().and_then(|n| n.net)
    }

    /// Reach of all three seats at every net leaf under the current (or average) strategies of `src`.
    pub fn leaf_reaches(&self, src: &Game3, average: bool) -> HashMap<usize, [Vec<f32>; 3]> {
        let mut out = HashMap::new();
        let mut stack = vec![(0usize, self.weights.clone())];
        while let Some((id, reach)) = stack.pop() {
            let n = &self.tree.nodes[id];
            match n.kind {
                Kind3::Chance if self.net.as_ref().unwrap().is_leaf(id) => {
                    out.insert(id, reach);
                }
                Kind3::Decision(p) => {
                    let p = p as usize;
                    let nh = self.num_hands(p);
                    let s = src.strategy(src.row(id, 0), average);
                    for (a, c) in n.children().enumerate() {
                        let mut r = reach.clone();
                        for (h, x) in r[p].iter_mut().enumerate() {
                            *x *= s[a * nh + h];
                        }
                        stack.push((c, r));
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// Refresh the leaf values of `t` (None: all three seats) from the net, on the CPU.
    pub fn refresh_net(&mut self, t: Option<usize>) {
        let nl = self.net.as_ref().unwrap();
        let cells = self.net_cells(t, false);
        let evs: Vec<Vec<f32>> = cells.par_iter().map(|c| c.input.as_ref().map_or(vec![], |x| nl.eval(x))).collect();
        self.set_leaf_values(t, &cells, &evs);
    }

    /// Same, with the net evaluated by `eval`: it gets every input of this refresh and returns, per input, the
    /// EV / pot of each of its tokens (projected, as `Net::eval`). For batched inference elsewhere (GPU).
    pub fn refresh_net_with(&mut self, t: Option<usize>, eval: &mut dyn FnMut(&[&NetInput]) -> Vec<Vec<f32>>) {
        self.refresh_net_from(t, false, eval);
    }

    /// `refresh_net_average` with the net evaluated by `eval`.
    pub fn refresh_net_average_with(&mut self, eval: &mut dyn FnMut(&[&NetInput]) -> Vec<Vec<f32>>) {
        self.refresh_net_from(None, true, eval);
    }

    fn refresh_net_from(&mut self, t: Option<usize>, average: bool, eval: &mut dyn FnMut(&[&NetInput]) -> Vec<Vec<f32>>) {
        let cells = self.net_cells(t, average);
        let inputs: Vec<&NetInput> = cells.iter().filter_map(|c| c.input.as_ref()).collect();
        let mut got = eval(&inputs).into_iter();
        let evs: Vec<Vec<f32>> = cells.iter().map(|c| if c.input.is_some() { got.next().expect("one result per input") } else { vec![] }).collect();
        drop(inputs);
        self.set_leaf_values(t, &cells, &evs);
    }

    /// The net inputs of one refresh under the current strategies (feature dump for cross-checks).
    pub fn net_inputs(&self, t: Option<usize>) -> Vec<NetInput> {
        self.net_cells(t, false).into_iter().filter_map(|c| c.input).collect()
    }

    /// Leaf values under the average strategies' ranges, before a report (best responses and EVs then use
    /// these values as they are).
    pub fn refresh_net_average(&mut self) {
        let cells = self.net_cells(None, true);
        let nl = self.net.as_ref().unwrap();
        let evs: Vec<Vec<f32>> = cells.par_iter().map(|c| c.input.as_ref().map_or(vec![], |x| nl.eval(x))).collect();
        self.set_leaf_values(None, &cells, &evs);
    }

    fn net_cells(&self, t: Option<usize>, average: bool) -> Vec<Cell> {
        let reaches = self.leaf_reaches(self, average);
        let nl = self.net.as_ref().unwrap();
        nl.leaves.par_iter().flat_map_iter(|&leaf| self.leaf_cells(leaf, &reaches[&leaf], t)).collect()
    }

    fn set_leaf_values(&mut self, t: Option<usize>, cells: &[Cell], evs: &[Vec<f32>]) {
        let nt = self.net.as_ref().unwrap().turns.len();
        let new: Vec<(usize, [Vec<f32>; 3])> = cells
            .par_chunks(nt)
            .zip(evs.par_chunks(nt))
            .map(|(c, e)| (c[0].leaf, self.leaf_finish(c, e, t)))
            .collect();
        self.set_leaf_cfvs(new);
    }

    /// Set leaf values from outside: per leaf and seat the counterfactual value of every hand, i.e. the mean over turn
    /// cards that `leaf_finish` computes (sum over unblocked cards of `n_all x (ev x pot - contrib)`, over 43);
    /// empty seats keep what they had.
    pub fn set_leaf_cfvs(&mut self, new: Vec<(usize, [Vec<f32>; 3])>) {
        let nl = self.net.as_mut().unwrap();
        for (leaf, v) in new {
            let e = nl.vals.get_mut(&leaf).expect("a leaf");
            for (s, x) in v.into_iter().enumerate() {
                if !x.is_empty() {
                    e[s] = x;
                }
            }
        }
    }

    /// One iteration with the leaf values refreshed by `refresh` (which reads `leaf_reaches(self, false)` and calls
    /// `set_leaf_cfvs`).
    pub fn iterate_leaves_with(&mut self, refresh: &mut dyn FnMut(&mut Game3)) {
        self.iteration += 1;
        let d = self.options.algorithm.discount(self.iteration);
        refresh(self);
        for t in 0..3 {
            let reach: [&[f32]; 3] = [&self.weights[0], &self.weights[1], &self.weights[2]];
            self.walk(0, self.root_ctx(), t, reach, Mode3::Cfr, &d);
        }
    }

    /// Counterfactual values per seat at one leaf (empty for seats not asked for or folded).
    fn leaf_values(&self, leaf: usize, reach: &[Vec<f32>; 3], t: Option<usize>) -> [Vec<f32>; 3] {
        let nl = self.net.as_ref().unwrap();
        let cells = self.leaf_cells(leaf, reach, t);
        let evs: Vec<Vec<f32>> = cells.par_iter().map(|c| c.input.as_ref().map_or(vec![], |x| nl.eval(x))).collect();
        self.leaf_finish(&cells, &evs, t)
    }

    /// One cell per turn card: the compatible opponent mass per hand, and the net input unless nobody needs it.
    fn leaf_cells(&self, leaf: usize, reach: &[Vec<f32>; 3], t: Option<usize>) -> Vec<Cell> {
        let nl = self.net.as_ref().unwrap();
        let node = &self.tree.nodes[leaf];
        let folded: [bool; 3] = std::array::from_fn(|s| !node.is_active(s));
        let pot: f64 = node.contrib.iter().sum();
        let act = (0..3).find(|&s| !folded[s]).unwrap();
        let spr = (nl.stack_total - node.contrib[act]) / pot;
        let want = |s: usize| !folded[s] && t.is_none_or(|x| x == s);
        nl.turns
            .par_iter()
            .map(|tc| {
                let r: [Vec<f32>; 3] = std::array::from_fn(|s| {
                    reach[s].iter().zip(&self.hands[s]).map(|(&x, h)| if h.mask() & tc.board != 0 { 0.0 } else { x }).collect()
                });
                let mass = |r: &[Vec<f32>; 3]| -> [Vec<f64>; 3] {
                    std::array::from_fn(|s| {
                        let (j, k) = Game3::others(s);
                        self.n_all(s, &[&r[j], &r[k]], tc.board)
                    })
                };
                let n = mass(&r);
                if (0..3).all(|s| !want(s) || n[s].iter().all(|&x| x == 0.0)) {
                    return Cell { leaf, n, input: None };
                }
                // a seat that never gets here is shown to the net with its starting range (its own deviations
                // still need values); actual reaches weigh the values through n
                let gone: [bool; 3] = std::array::from_fn(|s| r[s].iter().all(|&x| x <= 0.0));
                let input = if gone.iter().any(|&g| g) {
                    let r2: [Vec<f32>; 3] = std::array::from_fn(|s| if gone[s] { self.weights[s].iter().zip(&self.hands[s]).map(|(&x, h)| if h.mask() & tc.board != 0 { 0.0 } else { x }).collect() } else { r[s].clone() });
                    let n2 = mass(&r2);
                    self.net_input(leaf, tc, &r2, &n2, spr, folded)
                } else {
                    self.net_input(leaf, tc, &r, &n, spr, folded)
                };
                Cell { leaf, n, input }
            })
            .collect()
    }

    fn leaf_finish(&self, cells: &[Cell], evs: &[Vec<f32>], t: Option<usize>) -> [Vec<f32>; 3] {
        let node = &self.tree.nodes[cells[0].leaf];
        let pot: f64 = node.contrib.iter().sum();
        let want = |s: usize| node.is_active(s) && t.is_none_or(|x| x == s);
        let mut out: [Vec<f64>; 3] = std::array::from_fn(|s| if want(s) { vec![0.0; self.num_hands(s)] } else { vec![] });
        let turns = &self.net.as_ref().unwrap().turns;
        for ((cell, ev), tc) in cells.iter().zip(evs).zip(turns) {
            // tokens hold every unblocked hand; without an input every mass is 0
            let Some(x) = &cell.input else {
                // unreachable net input (some seat without weight): value 0, only the chips put in count
                for s in (0..3).filter(|&s| want(s)) {
                    let c = node.contrib[s];
                    for (h, o) in out[s].iter_mut().enumerate() {
                        if self.hands[s][h].mask() & tc.board == 0 {
                            *o -= cell.n[s][h] * c;
                        }
                    }
                }
                continue;
            };
            for ((&s, &h), &e) in x.seat.iter().zip(&x.hand).zip(ev) {
                let (s, h) = (s as usize, h as usize);
                if want(s) {
                    out[s][h] += cell.n[s][h] * (e as f64 * pot - node.contrib[s]);
                }
            }
        }
        let inv = 1.0 / (52 - self.root_ctx().board.count_ones() as i32 - 6) as f64;
        std::array::from_fn(|s| out[s].iter().map(|x| (x * inv) as f32).collect())
    }

    /// The net input on one turn card; None when a seat has no weight at all.
    fn net_input(&self, leaf: usize, tc: &TurnCard, r: &[Vec<f32>; 3], n: &[Vec<f64>; 3], spr: f64, folded: [bool; 3]) -> Option<NetInput> {
        let w: [Vec<f64>; 3] = std::array::from_fn(|s| r[s].iter().zip(&n[s]).map(|(&x, &y)| x as f64 * y).collect());
        let tot: [f64; 3] = std::array::from_fn(|s| w[s].iter().sum());
        if tot.iter().any(|&x| x <= 0.0) {
            return None;
        }
        let bf = board_features(&tc.rank_board.iter().map(|&c| c as Card).collect::<Vec<_>>(), spr, folded);
        let mut feat = Vec::new();
        let mut base: Vec<f32> = vec![];
        let (mut seat, mut wt, mut idx): (Vec<u8>, Vec<f32>, Vec<u32>) = (vec![], vec![], vec![]);
        for s in 0..3 {
            let (o1, o2) = Game3::others(s);
            let nh = self.num_hands(s);
            let eq = |o: usize, h: usize| -> f32 {
                let no = self.num_hands(o);
                let m = &tc.eq[s][o][h * no..(h + 1) * no];
                let (mut a, mut b) = (0.0f32, 0.0f32);
                for (&e, &x) in m.iter().zip(&r[o]) {
                    if x > 0.0 && !e.is_nan() {
                        a += e * x;
                        b += x;
                    }
                }
                if b > 0.0 {
                    a / b
                } else {
                    0.0
                }
            };
            let live: Vec<usize> = (0..nh).filter(|&h| self.hands[s][h].mask() & tc.board == 0).collect();
            let e: Vec<[f32; 2]> = live.iter().map(|&h| [eq(o1, h), eq(o2, h)]).collect();
            // percentile in the seat's own range (by summed equity), weights = own reach
            let mut order: Vec<usize> = (0..live.len()).collect();
            order.sort_by(|&x, &y| (e[x][0] + e[x][1]).partial_cmp(&(e[y][0] + e[y][1])).unwrap());
            let own: f64 = live.iter().map(|&h| r[s][h] as f64).sum();
            let mut cum = vec![0.0f32; live.len()];
            let mut acc = 0.0f64;
            for &i in &order {
                acc += r[s][live[i]] as f64;
                cum[i] = (acc / own) as f32;
            }
            for (i, &h) in live.iter().enumerate() {
                feat.extend_from_slice(&[e[i][0], e[i][1], cum[i]]);
                feat.extend_from_slice(&tc.stat[s][h]);
                let mut oh = [0.0f32; 3];
                oh[s] = 1.0;
                feat.extend_from_slice(&oh);
                feat.extend_from_slice(&bf);
                base.push(if folded[s] { 0.0 } else { (if folded[o1] { 1.0 } else { e[i][0] }) * (if folded[o2] { 1.0 } else { e[i][1] }) });
                seat.push(s as u8);
                wt.push((w[s][h] / tot[s]) as f32);
                idx.push(h as u32);
            }
        }
        Some(NetInput { leaf, card: tc.card, folded, feat, seat, w: wt, hand: idx, base })
    }

    /// Net vs solved values at every leaf, under `exact`'s average strategies (a full solve of the same flop); the
    /// reference is the seat's best response there (average strategies are barely trained for hands that never get there):
    /// (leaf, folded flags, pot, share of the deals that get here, MAE over the hands that get here, MAE over
    /// all starting hands; both % of the leaf's pot, joint-weighted).
    pub fn leaf_errors(&self, exact: &Game3) -> Vec<(usize, [bool; 3], f64, f64, f64, f64)> {
        let reaches = self.leaf_reaches(exact, true);
        let d = self.options.algorithm.discount(1);
        let nl = self.net.as_ref().unwrap();
        let start: f64 = {
            let n = self.n_all(0, &[&self.weights[1], &self.weights[2]], self.start_board());
            n.iter().zip(&self.weights[0]).map(|(a, &b)| a * b as f64).sum()
        };
        nl.leaves
            .iter()
            .map(|&leaf| {
                let node = &self.tree.nodes[leaf];
                let folded: [bool; 3] = std::array::from_fn(|s| !node.is_active(s));
                let pot: f64 = node.contrib.iter().sum();
                let r = &reaches[&leaf];
                let net = self.leaf_values(leaf, r, None);
                let (mut on, mut all, mut mass, mut seats) = (0.0, 0.0, 0.0, 0.0);
                for t in (0..3).filter(|&t| !folded[t]) {
                    let (j, k) = Game3::others(t);
                    let n = self.n_all(t, &[&r[j], &r[k]], self.start_board());
                    let ex = exact.walk(leaf, exact.root_ctx(), t, [&r[0], &r[1], &r[2]], Mode3::BestResponse, &d);
                    let err = |h: usize| (net[t][h] - ex[h]).abs() as f64 / pot;
                    let avg = |w: &[f32]| {
                        let den: f64 = w.iter().zip(&n).map(|(&a, b)| a as f64 * b).sum();
                        w.iter().enumerate().map(|(h, &a)| a as f64 * err(h)).sum::<f64>() / den
                    };
                    on += avg(&r[t]);
                    all += avg(&self.weights[t]);
                    mass = r[t].iter().zip(&n).map(|(&a, b)| a as f64 * b).sum::<f64>() / start;
                    seats += 1.0;
                }
                (leaf, folded, pot, mass, 100.0 * on / seats, 100.0 * all / seats)
            })
            .collect()
    }

    fn start_board(&self) -> CardSet {
        self.root_ctx().board
    }

    /// One iteration with fresh net values before each seat's traversal.
    pub fn iterate_net(&mut self) {
        self.iteration += 1;
        let d = self.options.algorithm.discount(self.iteration);
        for t in 0..3 {
            self.refresh_net(Some(t));
            let reach: [&[f32]; 3] = [&self.weights[0], &self.weights[1], &self.weights[2]];
            self.walk(0, self.root_ctx(), t, reach, Mode3::Cfr, &d);
        }
    }

    /// One iteration with a single refresh of all seats' values before it (a third of the net cost; the second
    /// and third seat see leaf values from before this iteration's updates).
    pub fn iterate_net_shared(&mut self) {
        self.iteration += 1;
        let d = self.options.algorithm.discount(self.iteration);
        self.refresh_net(None);
        for t in 0..3 {
            let reach: [&[f32]; 3] = [&self.weights[0], &self.weights[1], &self.weights[2]];
            self.walk(0, self.root_ctx(), t, reach, Mode3::Cfr, &d);
        }
    }

    /// `iterate_net_shared` with the net evaluated by `eval` (see `refresh_net_with`).
    pub fn iterate_net_with(&mut self, eval: &mut dyn FnMut(&[&NetInput]) -> Vec<Vec<f32>>) {
        self.iteration += 1;
        let d = self.options.algorithm.discount(self.iteration);
        self.refresh_net_with(None, eval);
        for t in 0..3 {
            let reach: [&[f32]; 3] = [&self.weights[0], &self.weights[1], &self.weights[2]];
            self.walk(0, self.root_ctx(), t, reach, Mode3::Cfr, &d);
        }
    }

    /// Net values of a turn spot given as a flop game with one leaf (used by the cross-check example):
    /// EV / pot per seat and hand on turn card `card` for the root ranges and the given SPR.
    pub fn net_root_ev(&self, card: Card, spr: f64, folded: [bool; 3]) -> Option<[Vec<f32>; 3]> {
        let nl = self.net.as_ref()?;
        let tc = nl.turns.iter().find(|t| t.card == card)?;
        let r: [Vec<f32>; 3] = std::array::from_fn(|s| self.weights[s].iter().zip(&self.hands[s]).map(|(&x, h)| if h.mask() & tc.board != 0 { 0.0 } else { x }).collect());
        let n: [Vec<f64>; 3] = std::array::from_fn(|s| {
            let (j, k) = Game3::others(s);
            self.n_all(s, &[&r[j], &r[k]], tc.board)
        });
        let mut out: [Vec<f32>; 3] = std::array::from_fn(|s| vec![0.0; self.num_hands(s)]);
        if let Some(x) = self.net_input(0, tc, &r, &n, spr, folded) {
            for ((&s, &h), e) in x.seat.iter().zip(&x.hand).zip(nl.eval(&x)) {
                out[s as usize][h as usize] = e;
            }
        }
        Some(out)
    }

    pub(crate) fn net_value(&self, id: usize, t: usize) -> Option<Vec<f32>> {
        self.net.as_ref().filter(|n| n.is_leaf(id)).map(|n| n.vals[&id][t].clone())
    }
}

