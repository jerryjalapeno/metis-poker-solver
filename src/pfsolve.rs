//! 6-max preflop tree and DCFR solver (docs/preflop-design.md).
//!
//! Seats 0..6 = UTG, HJ, CO, BTN, SB, BB; chips in bb. Every seat's range is a vector over the
//! 169 classes (per-combo reach), all seats update together (vector CFR, simultaneous updates).
//! Card removal: exact between the seats still in at showdown (equity tables), pairwise for a
//! folded seat against the live ones, ignored between folded seats.

use crate::preflop::{combos_in, Equity, NC};
use rayon::prelude::*;

pub const SEATS: [&str; 6] = ["UTG", "HJ", "CO", "BTN", "SB", "BB"];
const SB: usize = 4;
const BB: usize = 5;
/// compatible opponent combos per combo (50 choose 2) and ordered disjoint pairs (1225 x 1128)
const P2: f32 = 1225.0;
const P3: f32 = 1_381_800.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    Fold,
    Check,
    Call,
    Raise(f32),
}

impl Act {
    pub fn code(self) -> String {
        match self {
            Act::Fold => "f".into(),
            Act::Check => "x".into(),
            Act::Call => "c".into(),
            Act::Raise(t) => format!("r{t}"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Cfg {
    pub stack: f32,
    /// seats dealt in (bit per seat)
    pub seats: u8,
    pub sb_limp: bool,
    /// a 3-bet or bigger may be called while at most this many players are in for it
    pub cap: usize,
    /// push/fold test game: the only raise is all-in
    pub jam_only: bool,
}

impl Default for Cfg {
    fn default() -> Cfg {
        Cfg { stack: 100.0, seats: 0b111111, sb_limp: true, cap: 3, jam_only: false }
    }
}

/// Postflop terminal: raises before the flop (0 limped .. 3 four-bet) and per-seat postflop
/// leverages (169 per seat; empty = 0, i.e. plain equity). Pot share of seat i with all-in equity
/// E_i: E_i (1 + a_i - sum_k a_k E_k), zero-sum for every hand combination; heads-up this is
/// e + e (1 - e) (a_i - a_j). Fitted to the library's flop-root EVs (tools/fit_rho.py).
#[derive(Clone, Debug, Default)]
pub struct Flop {
    pub raises: u8,
    pub aggressor: Option<usize>,
    pub lev: [Vec<f32>; 6],
    /// library spot type the leverages come from; `borrowed` = nearest type, not this line's own
    pub tag: String,
    pub borrowed: bool,
    /// per seat, per class: the leverage came from that class's own library data (false = filled by
    /// the feature regression, i.e. conservative); empty = all fitted
    pub fitted: [Vec<bool>; 6],
}

pub enum Kind {
    /// `pure`: after a `Report` pass, the best action of each class the node almost never sees
    /// (-1 = the class plays its average strategy); see `Solver::walk`.
    /// `prov`: after a `Prov` pass, [action][class] chance of ending at a provisional flop terminal.
    Dec {
        p: usize,
        acts: Vec<Act>,
        kids: Vec<Node>,
        regret: Vec<f32>,
        ssum: Vec<f32>,
        ev: Vec<f32>,
        pure: Vec<i8>,
        prov: Vec<f32>,
    },
    Fold { winner: usize },
    AllIn,
    Flop(Box<Flop>),
}

pub struct Node {
    pub kind: Kind,
    pub inpot: [f32; 6],
    pub live: u8,
    pub path: String,
    pub size: usize,
}

#[derive(Clone)]
struct St {
    inpot: [f32; 6],
    live: u8,
    cur: f32,
    level: u8,
    need: u8,
    raiser: Option<usize>,
    callers: usize,
}

fn bit(s: usize) -> u8 {
    1 << s
}

impl Node {
    pub fn build(cfg: &Cfg) -> Node {
        let mut inpot = [0f32; 6];
        inpot[SB] = 0.5;
        inpot[BB] = 1.0;
        let st = St { inpot, live: cfg.seats, cur: 1.0, level: 0, need: cfg.seats, raiser: None, callers: 0 };
        let first = (0..6).find(|&s| cfg.seats & bit(s) != 0).unwrap();
        build(cfg, st, first, String::new())
    }

    pub fn count(&self) -> (usize, usize) {
        match &self.kind {
            Kind::Dec { kids, .. } => kids.iter().fold((1, 0), |(d, t), k| {
                let (a, b) = k.count();
                (d + a, t + b)
            }),
            _ => (0, 1),
        }
    }
}

fn raise_to(cfg: &Cfg, st: &St, p: usize) -> Option<f32> {
    if cfg.jam_only {
        return (st.level == 0).then_some(cfg.stack);
    }
    let ip = p < SB;
    let n = st.callers as f32;
    let t = match st.level {
        0 => match p {
            SB => 3.0,
            BB => 4.0,
            _ => 2.5,
        },
        1 => {
            let base = if st.cur == 3.0 {
                10.0
            } else if st.cur == 4.0 {
                12.0
            } else if ip {
                7.5
            } else {
                11.0
            };
            base + n * if ip { 2.5 } else if p == SB { 1.0 } else { 2.0 }
        }
        2 => {
            if st.cur <= 7.5 {
                20.0
            } else {
                24.0
            }
        }
        _ => return None,
    };
    Some(t.min(cfg.stack))
}

fn next_actor(st: &St, after: usize) -> Option<usize> {
    (1..=6).map(|k| (after + k) % 6).find(|&s| st.need & bit(s) != 0)
}

fn build(cfg: &Cfg, st: St, p: usize, path: String) -> Node {
    let mut acts = vec![];
    let facing = st.inpot[p] < st.cur;
    if facing {
        acts.push(Act::Fold);
        let matched = (0..6).filter(|&s| s != p && st.live & bit(s) != 0 && st.inpot[s] >= st.cur).count();
        let can_call = match st.level {
            0 => p == SB && cfg.sb_limp && !cfg.jam_only,
            1 => true,
            _ => matched < cfg.cap,
        };
        if can_call {
            acts.push(Act::Call);
        }
    } else {
        acts.push(Act::Check);
    }
    if st.cur < cfg.stack {
        if let Some(t) = raise_to(cfg, &st, p) {
            acts.push(Act::Raise(t));
        }
        if st.level == 2 && !cfg.jam_only {
            acts.push(Act::Raise(cfg.stack));
        }
        if st.level == 3 {
            acts.push(Act::Raise(cfg.stack));
        }
    }
    acts.dedup();
    let kids: Vec<Node> = acts
        .iter()
        .map(|&a| {
            let mut s = st.clone();
            s.need &= !bit(p);
            match a {
                Act::Fold => s.live &= !bit(p),
                Act::Check => {}
                Act::Call => {
                    s.inpot[p] = s.cur.min(cfg.stack);
                    if s.level >= 1 {
                        s.callers += 1;
                    }
                }
                Act::Raise(t) => {
                    s.inpot[p] = t;
                    s.cur = t;
                    s.level = if t >= cfg.stack { 4 } else { s.level + 1 };
                    s.raiser = Some(p);
                    s.callers = 0;
                    s.need = (0..6)
                        .filter(|&x| x != p && s.live & bit(x) != 0 && s.inpot[x] < cfg.stack)
                        .fold(0, |m, x| m | bit(x));
                }
            }
            let kpath = format!("{path}{}:{} ", SEATS[p], a.code());
            let n_live = s.live.count_ones();
            let pot = |s: &St, kind: Kind, path: String| Node { kind, inpot: s.inpot, live: s.live, path, size: 1 };
            if n_live == 1 {
                let w = (0..6).find(|&x| s.live & bit(x) != 0).unwrap();
                return pot(&s, Kind::Fold { winner: w }, kpath);
            }
            match next_actor(&s, p) {
                Some(q) => build(cfg, s, q, kpath),
                None => {
                    let allin = (0..6).filter(|&x| s.live & bit(x) != 0).all(|x| s.inpot[x] >= cfg.stack);
                    if allin {
                        pot(&s, Kind::AllIn, kpath)
                    } else {
                        let f = Flop { raises: s.level.min(3), aggressor: s.raiser, ..Default::default() };
                        pot(&s, Kind::Flop(Box::new(f)), kpath)
                    }
                }
            }
        })
        .collect();
    let size = 1 + kids.iter().map(|k| k.size).sum::<usize>();
    let na = acts.len();
    Node {
        kind: Kind::Dec { p, acts, kids, regret: vec![0.0; na * NC], ssum: vec![0.0; na * NC], ev: vec![], pure: vec![], prov: vec![] },
        inpot: st.inpot,
        live: st.live,
        path,
        size,
    }
}

pub type Vecs = [[f32; NC]; 6];

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    /// regret and average-strategy updates (DCFR step t, 1-based)
    Train(u32),
    /// values under the average strategy; `Report` also stores each node's action EVs
    Avg,
    Report,
    /// chance of ending at a flop terminal whose value for the class is provisional (borrowed type,
    /// plain multiway equity, or a filled leverage); run after `Report` (uses its `pure` choices)
    Prov,
    /// best response of every seat against the others' average strategies (one pass)
    Br,
}

pub struct Solver<'a> {
    pub eq: &'a Equity,
    /// (fraction, cap in bb); no flop, no drop
    pub rake: Option<(f32, f32)>,
    /// expected final pot / pot at the flop, by raises before the flop (for the rake)
    pub growth: [f32; 4],
}

fn regret_match(r: &[f32], na: usize, h: usize, out: &mut [f32]) {
    let mut s = 0.0;
    for a in 0..na {
        out[a] = r[a * NC + h].max(0.0);
        s += out[a];
    }
    if s > 0.0 {
        out[..na].iter_mut().for_each(|x| *x /= s);
    } else {
        out[..na].iter_mut().for_each(|x| *x = 1.0 / na as f32);
    }
}

fn max_mass(ss: &[f32], na: usize) -> f32 {
    (0..NC).map(|h| (0..na).map(|a| ss[a * NC + h]).sum::<f32>()).fold(0.0, f32::max)
}

/// The strategy a class plays at a node: its average strategy where it reaches the node with real
/// weight, else (a class the node almost never sees, e.g. 44 after opening UTG when 44 never opens)
/// its current regret-matched strategy. The average is undefined or stale there, and uniform play
/// would understate the EV of the actions leading to the node.
fn played(r: &[f32], ss: &[f32], na: usize, h: usize, top: f32, out: &mut [f32]) {
    let m: f32 = (0..na).map(|a| ss[a * NC + h]).sum();
    if m > 1e-6 * top && m > 0.0 {
        avg_strategy(ss, na, h, out)
    } else {
        regret_match(r, na, h, out)
    }
}

fn avg_strategy(ss: &[f32], na: usize, h: usize, out: &mut [f32]) {
    let s: f32 = (0..na).map(|a| ss[a * NC + h]).sum();
    for a in 0..na {
        out[a] = if s > 0.0 { ss[a * NC + h] / s } else { 1.0 / na as f32 };
    }
}

impl<'a> Solver<'a> {
    pub fn new(eq: &'a Equity) -> Solver<'a> {
        Solver { eq, rake: None, growth: [3.0, 2.5, 1.8, 1.3] }
    }

    /// Counterfactual values of every seat at this node, per class.
    pub fn walk(&self, n: &mut Node, r: &Vecs, mode: Mode) -> Box<Vecs> {
        let big = n.size > 48;
        let (inpot, live) = (n.inpot, n.live);
        match &mut n.kind {
            Kind::Fold { .. } | Kind::AllIn if mode == Mode::Prov => Box::new([[0f32; NC]; 6]),
            Kind::Flop(f) if mode == Mode::Prov => Box::new(self.prov_flop(live, f, r)),
            Kind::Fold { winner } => Box::new(self.fold_values(*winner, &inpot, r)),
            Kind::AllIn => Box::new(self.showdown(&inpot, live, None, r)),
            Kind::Flop(f) => Box::new(self.showdown(&inpot, live, Some(&**f), r)),
            Kind::Dec { p, acts, kids, regret, ssum, ev, pure, prov } => {
                let (p, na) = (*p, acts.len());
                let mut sig = vec![0f32; na * NC];
                let mut tmp = [0f32; 8];
                let top = max_mass(ssum, na);
                for h in 0..NC {
                    match mode {
                        Mode::Train(_) => regret_match(regret, na, h, &mut tmp),
                        _ => played(regret, ssum, na, h, top, &mut tmp),
                    }
                    for a in 0..na {
                        sig[a * NC + h] = tmp[a];
                    }
                }
                let child = |a: usize, k: &mut Node| {
                    let mut rr = *r;
                    for h in 0..NC {
                        rr[p][h] *= sig[a * NC + h];
                    }
                    self.walk(k, &rr, mode)
                };
                let vals: Vec<Box<Vecs>> = if big {
                    kids.par_iter_mut().enumerate().map(|(a, k)| child(a, k)).collect()
                } else {
                    kids.iter_mut().enumerate().map(|(a, k)| child(a, k)).collect()
                };
                // values under the average strategy: a class the node almost never sees has no
                // meaningful average (and its current strategy chases the others' current play), so
                // it takes its best action here; this changes only its own values
                if matches!(mode, Mode::Avg | Mode::Report) {
                    let mut best = vec![-1i8; NC];
                    for (h, b) in best.iter_mut().enumerate() {
                        let m: f32 = (0..na).map(|a| ssum[a * NC + h]).sum();
                        if m > 1e-6 * top && m > 0.0 {
                            continue;
                        }
                        let a = (0..na).max_by(|&x, &y| vals[x][p][h].total_cmp(&vals[y][p][h])).unwrap();
                        *b = a as i8;
                        for x in 0..na {
                            sig[x * NC + h] = if x == a { 1.0 } else { 0.0 };
                        }
                    }
                    if mode == Mode::Report {
                        *pure = best;
                    }
                }
                if mode == Mode::Prov && pure.len() == NC {
                    for (h, &b) in pure.iter().enumerate() {
                        if b >= 0 {
                            for x in 0..na {
                                sig[x * NC + h] = if x == b as usize { 1.0 } else { 0.0 };
                            }
                        }
                    }
                }
                let mut out = Box::new([[0f32; NC]; 6]);
                for (a, v) in vals.iter().enumerate() {
                    for s in 0..6 {
                        if s == p {
                            for h in 0..NC {
                                match mode {
                                    Mode::Br => out[s][h] = if a == 0 { v[s][h] } else { out[s][h].max(v[s][h]) },
                                    _ => out[s][h] += sig[a * NC + h] * v[s][h],
                                }
                            }
                        } else {
                            for h in 0..NC {
                                out[s][h] += v[s][h];
                            }
                        }
                    }
                }
                match mode {
                    Mode::Train(t) => {
                        let prev = (t - 1) as f64;
                        let pa = prev.powf(1.5);
                        let pos = (pa / (pa + 1.0)) as f32;
                        let neg = 0.5f32;
                        let decay = if t == 1 { 0.0 } else { (prev / t as f64).powi(2) as f32 };
                        for (a, va) in vals.iter().enumerate() {
                            for h in 0..NC {
                                let i = a * NC + h;
                                let old = regret[i];
                                regret[i] = old * if old > 0.0 { pos } else { neg } + va[p][h] - out[p][h];
                                ssum[i] = ssum[i] * decay + r[p][h] * sig[i];
                            }
                        }
                    }
                    Mode::Prov => {
                        let den = self.opp_reach(p, live, r);
                        *prov = vec![0.0; na * NC];
                        for a in 0..na {
                            for h in 0..NC {
                                prov[a * NC + h] = if den[h] > 1e-12 { (vals[a][p][h] / den[h]).clamp(0.0, 1.0) } else { 0.0 };
                            }
                        }
                    }
                    Mode::Report => {
                        // action EVs per class for the actor, normalised by the others' reach given the class
                        let den = self.opp_reach(p, live, r);
                        // layout: [action][class] EVs in bb, then the actor's own reach per class
                        *ev = vec![0.0; (na + 1) * NC];
                        for a in 0..na {
                            for h in 0..NC {
                                ev[a * NC + h] = if den[h] > 1e-12 { vals[a][p][h] / den[h] } else { f32::NAN };
                            }
                        }
                        ev[na * NC..].copy_from_slice(&r[p]);
                    }
                    _ => {}
                }
                out
            }
        }
    }

    fn marg(r: &[f32; NC]) -> f32 {
        (0..NC).map(|h| r[h] * combos_in(h) as f32).sum::<f32>() / 1326.0
    }

    /// u(h) = sum_b r(b) n2(h,b) / 1225: chance the seat holds a hand reaching here, given class h
    fn pair(&self, r: &[f32; NC]) -> [f32; NC] {
        let mut u = [0f32; NC];
        let nz: Vec<usize> = (0..NC).filter(|&b| r[b] > 0.0).collect();
        for (h, x) in u.iter_mut().enumerate() {
            let row = &self.eq.n2[h * NC..(h + 1) * NC];
            *x = nz.iter().map(|&b| r[b] * row[b]).sum::<f32>() / P2;
        }
        u
    }

    /// The others' reach given the actor's class (pairwise removal for live seats).
    pub fn opp_reach(&self, p: usize, live: u8, r: &Vecs) -> [f32; NC] {
        let mut d = [1f32; NC];
        for s in (0..6).filter(|&s| s != p) {
            if live & bit(s) != 0 {
                let u = self.pair(&r[s]);
                for h in 0..NC {
                    d[h] *= u[h];
                }
            } else {
                let q = Self::marg(&r[s]);
                d.iter_mut().for_each(|x| *x *= q);
            }
        }
        d
    }

    fn fold_values(&self, w: usize, inpot: &[f32; 6], r: &Vecs) -> Vecs {
        let pot: f32 = inpot.iter().sum();
        let q: Vec<f32> = (0..6).map(|s| Self::marg(&r[s])).collect();
        let uw = self.pair(&r[w]);
        let mut out = [[0f32; NC]; 6];
        for i in 0..6 {
            let pay = if i == w { pot - inpot[i] } else { -inpot[i] };
            if pay == 0.0 {
                continue;
            }
            let others: f32 = (0..6).filter(|&j| j != i && j != w).map(|j| q[j]).product();
            for h in 0..NC {
                out[i][h] = pay * others * if i == w { 1.0 } else { uw[h] };
            }
        }
        out
    }

    /// `Mode::Prov` flop terminal: for each live seat and class, the terminal's reach weight when its
    /// value is provisional for that class (borrowed type, a live seat without leverages, or the
    /// class's own leverage filled), else 0.
    fn prov_flop(&self, live: u8, f: &Flop, r: &Vecs) -> Vecs {
        let ls: Vec<usize> = (0..6).filter(|&s| live & bit(s) != 0).collect();
        let q: Vec<f32> = (0..6).map(|s| Self::marg(&r[s])).collect();
        let u: Vec<[f32; NC]> = (0..6).map(|s| if live & bit(s) != 0 { self.pair(&r[s]) } else { [0f32; NC] }).collect();
        let whole = f.borrowed || ls.iter().any(|&s| f.lev[s].is_empty());
        let mut out = [[0f32; NC]; 6];
        for &i in &ls {
            let fq: f32 = (0..6).filter(|&j| j != i && live & bit(j) == 0).map(|j| q[j]).product();
            for h in 0..NC {
                let filled = f.fitted[i].get(h).is_some_and(|&x| !x);
                if whole || filled {
                    out[i][h] = fq * ls.iter().filter(|&&j| j != i).map(|&j| u[j][h]).product::<f32>();
                }
            }
        }
        out
    }

    fn rake_of(&self, pot: f32, f: Option<&Flop>) -> f32 {
        match self.rake {
            None => 0.0,
            Some((x, cap)) => {
                let fin = match f {
                    Some(f) => pot * self.growth[f.raises as usize],
                    None => pot,
                };
                (x * fin).min(cap)
            }
        }
    }

    fn showdown(&self, inpot: &[f32; 6], live: u8, f: Option<&Flop>, r: &Vecs) -> Vecs {
        let pot: f32 = inpot.iter().sum();
        let net = pot - self.rake_of(pot, f);
        let ls: Vec<usize> = (0..6).filter(|&s| live & bit(s) != 0).collect();
        let q: Vec<f32> = (0..6).map(|s| Self::marg(&r[s])).collect();
        let u: Vec<[f32; NC]> = (0..6).map(|s| if live & bit(s) != 0 { self.pair(&r[s]) } else { [0f32; NC] }).collect();
        let lev = |s: usize, h: usize| -> f32 {
            match f {
                Some(f) if !f.lev[s].is_empty() => f.lev[s][h],
                _ => 0.0,
            }
        };
        let use_lev = f.is_some_and(|f| ls.iter().any(|&s| !f.lev[s].is_empty()));
        let mut out = [[0f32; NC]; 6];
        for i in 0..6 {
            let fq: f32 = (0..6).filter(|&j| j != i && live & bit(j) == 0).map(|j| q[j]).product();
            if live & bit(i) == 0 {
                if inpot[i] == 0.0 {
                    continue;
                }
                for h in 0..NC {
                    out[i][h] = -inpot[i] * fq * ls.iter().map(|&j| u[j][h]).product::<f32>();
                }
                continue;
            }
            let opp: Vec<usize> = ls.iter().copied().filter(|&j| j != i).collect();
            // the others barely reach this terminal: its value for seat i is negligible
            if fq * opp.iter().map(|&j| q[j]).product::<f32>() * pot < 1e-9 {
                continue;
            }
            match opp.len() {
                1 => {
                    let j = opp[0];
                    let nz: Vec<usize> = (0..NC).filter(|&b| r[j][b] > 0.0).collect();
                    for h in 0..NC {
                        let (e2, n2) = (&self.eq.eq2[h * NC..(h + 1) * NC], &self.eq.n2[h * NC..(h + 1) * NC]);
                        let ai = lev(i, h);
                        let mut v = 0.0;
                        for &b in &nz {
                            let e = e2[b];
                            let share = if use_lev { e + e * (1.0 - e) * (ai - lev(j, b)) } else { e };
                            v += r[j][b] * n2[b] * share;
                        }
                        out[i][h] = fq * (net * v / P2 - inpot[i] * u[j][h]);
                    }
                }
                2 => {
                    let (j, k) = (opp[0], opp[1]);
                    let nzj: Vec<usize> = (0..NC).filter(|&b| r[j][b] > 1e-7).collect();
                    let nzk: Vec<usize> = (0..NC).filter(|&c| r[k][c] > 1e-7).collect();
                    let e3 = &self.eq.eq3;
                    let n3 = &self.eq.n3;
                    let ix = |x: usize, y: usize, z: usize| (x * NC + y) * NC + z;
                    for h in 0..NC {
                        let ai = lev(i, h);
                        let mut v = 0.0;
                        let mut w = 0.0;
                        for &b in &nzj {
                            let rb = r[j][b];
                            for &c in &nzk {
                                let n = n3[ix(h, b, c)];
                                if n == 0.0 {
                                    continue;
                                }
                                let wt = rb * r[k][c] * n;
                                let ei = e3[ix(h, b, c)];
                                let share = if use_lev {
                                    let m = ai * ei + lev(j, b) * e3[ix(b, h, c)] + lev(k, c) * e3[ix(c, h, b)];
                                    ei * (1.0 + ai - m)
                                } else {
                                    ei
                                };
                                v += wt * share;
                                w += wt;
                            }
                        }
                        out[i][h] = fq * (net * v - inpot[i] * w) / P3;
                    }
                }
                _ => {
                    // 4+ live (limped / flatted pots only): pot share from a normalised product of
                    // pairwise equities against each range; approximate
                    let ebar = |j: usize| -> [f32; NC] {
                        let mut e = [0.5f32; NC];
                        for (h, x) in e.iter_mut().enumerate() {
                            let (mut s, mut w) = (0.0, 0.0);
                            for (b, &rb) in r[j].iter().enumerate() {
                                let wt = rb * self.eq.n2[h * NC + b];
                                s += wt * self.eq.eq2[h * NC + b];
                                w += wt;
                            }
                            if w > 0.0 {
                                *x = s / w;
                            }
                        }
                        e
                    };
                    let mut s_all: Vec<[f32; NC]> = vec![];
                    for &a in &ls {
                        let mut s = [1f32; NC];
                        for &j in ls.iter().filter(|&&j| j != a) {
                            let e = ebar(j);
                            for h in 0..NC {
                                s[h] *= e[h];
                            }
                        }
                        s_all.push(s);
                    }
                    let z: f32 = ls
                        .iter()
                        .enumerate()
                        .map(|(x, &a)| {
                            let m: f32 = (0..NC).map(|h| r[a][h] * combos_in(h) as f32).sum();
                            if m > 0.0 {
                                (0..NC).map(|h| r[a][h] * combos_in(h) as f32 * s_all[x][h]).sum::<f32>() / m
                            } else {
                                0.0
                            }
                        })
                        .sum();
                    let xi = ls.iter().position(|&a| a == i).unwrap();
                    for h in 0..NC {
                        let share = if z > 0.0 { s_all[xi][h] / z } else { 1.0 / ls.len() as f32 };
                        let reach: f32 = opp.iter().map(|&j| u[j][h]).product();
                        out[i][h] = fq * reach * (net * share - inpot[i]);
                    }
                }
            }
        }
        out
    }

    /// Per-hand value of each seat at the root (bb per hand dealt), for the given mode.
    pub fn root_values(&self, root: &mut Node, mode: Mode) -> [f64; 6] {
        let r = [[1f32; NC]; 6];
        let v = self.walk(root, &r, mode);
        let mut out = [0f64; 6];
        for s in 0..6 {
            out[s] = (0..NC).map(|h| v[s][h] as f64 * combos_in(h) as f64).sum::<f64>() / 1326.0;
        }
        out
    }
}

/// Postflop order: SB, BB, UTG, HJ, CO, BTN (first to act first).
fn post_order(s: usize) -> usize {
    (s + 2) % 6
}

/// Heads-up library spot type for leverages: seats as position names, raises before the flop.
struct LevType {
    id: String,
    oop: String,
    ip: String,
    aggressor: String,
    raises: u8,
    exact_kind: bool,
    freq: f64,
    a_oop: Vec<f32>,
    a_ip: Vec<f32>,
    fit_oop: Vec<bool>,
    fit_ip: Vec<bool>,
}

fn bools(x: &serde_json::Value) -> Vec<bool> {
    x.as_array().map(|a| a.iter().map(|y| y.as_bool().unwrap_or(true)).collect()).unwrap_or_default()
}

/// Attach fitted leverages (tools/fit_rho.py output) to every heads-up flop terminal: the line's own
/// library type when one exists (same seats, raises, aggressor), else the nearest type with the same
/// raises and aggressor role (limped pots borrow SB vs BB single-raised), marked `borrowed`.
/// Returns (own type, borrowed, multiway left at plain equity).
pub fn load_leverages(root: &mut Node, path: &str) -> Result<(usize, usize, usize), String> {
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| e.to_string())?;
    let obj = v.as_object().ok_or("leverage file: not an object")?;
    let arr = |x: &serde_json::Value| -> Vec<f32> {
        x.as_array().map(|a| a.iter().map(|y| y.as_f64().unwrap_or(0.0) as f32).collect()).unwrap_or_default()
    };
    let mut types = vec![];
    for (id, t) in obj {
        let kind = t["kind"].as_str().unwrap_or("");
        let raises = match kind {
            "srp" => 1,
            "3bp" | "sqz" => 2,
            "4bp" | "c4bp" => 3,
            _ => continue,
        };
        types.push(LevType {
            id: id.clone(),
            oop: t["oop_pos"].as_str().unwrap_or("").into(),
            ip: t["ip_pos"].as_str().unwrap_or("").into(),
            aggressor: t["aggressor"].as_str().unwrap_or("").into(),
            raises,
            exact_kind: kind == "srp" || kind == "3bp" || kind == "4bp",
            freq: t["freq"].as_f64().unwrap_or(0.0),
            a_oop: arr(&t["a_oop"]),
            a_ip: arr(&t["a_ip"]),
            fit_oop: bools(&t["fitted_oop"]),
            fit_ip: bools(&t["fitted_ip"]),
        });
    }
    if types.iter().any(|t| t.a_oop.len() != NC || t.a_ip.len() != NC) {
        return Err("leverage file: every type needs 169 a_oop and a_ip".into());
    }
    let mut counts = (0, 0, 0);
    fn visit(n: &mut Node, types: &[LevType], counts: &mut (usize, usize, usize)) {
        let live = n.live;
        match &mut n.kind {
            Kind::Dec { kids, .. } => kids.iter_mut().for_each(|k| visit(k, types, counts)),
            Kind::Flop(f) => {
                let mut ls: Vec<usize> = (0..6).filter(|&s| live & bit(s) != 0).collect();
                if ls.len() != 2 {
                    counts.2 += 1;
                    return;
                }
                ls.sort_by_key(|&s| post_order(s));
                let (oop, ip) = (ls[0], ls[1]);
                let (raises, agg) = match (f.raises, f.aggressor) {
                    (0, _) | (_, None) => (1, SB),
                    (r, Some(a)) => (r, a),
                };
                let agg_oop = agg == oop || (f.raises == 0 && oop == SB);
                let score = |t: &LevType| -> Option<(u8, bool, i64)> {
                    if t.raises != raises || (t.aggressor == t.oop) != agg_oop {
                        return None;
                    }
                    let (so, si) = (t.oop == SEATS[oop], t.ip == SEATS[ip]);
                    let exact = so && si && f.raises > 0 && t.aggressor == SEATS[agg];
                    let s = if exact { 10 } else { 2 * so as u8 + si as u8 };
                    Some((s, t.exact_kind, (t.freq * 1e9) as i64))
                };
                let best = types.iter().filter_map(|t| score(t).map(|s| (s, t))).max_by_key(|(s, _)| *s);
                let Some(((s, _, _), t)) = best else {
                    counts.2 += 1;
                    return;
                };
                f.lev[oop] = t.a_oop.clone();
                f.lev[ip] = t.a_ip.clone();
                f.fitted[oop] = t.fit_oop.clone();
                f.fitted[ip] = t.fit_ip.clone();
                f.tag = t.id.clone();
                f.borrowed = s < 10;
                if f.borrowed {
                    counts.1 += 1;
                } else {
                    counts.0 += 1;
                }
            }
            _ => {}
        }
    }
    visit(root, &types, &mut counts);
    Ok(counts)
}

/// 3-way library type: id, seat per role (sb/bb/btn), opener position, leverages per role.
type Lev3Type = (String, [String; 3], String, [Vec<f32>; 3], [Vec<bool>; 3]);

/// Attach 3-way leverages (tools/fit_lev3.py output) to every 3-way single-raised flop terminal:
/// roles sb/bb/btn are the first/second/third seat to act postflop. Own type = same seats in each
/// role; else the type whose opener holds the same role and that shares the most seats (`borrowed`).
/// 3-way pots after a 3-bet have no library family and stay at plain equity.
/// Returns (own type, borrowed, left at plain equity).
pub fn load_leverages3(root: &mut Node, path: &str) -> Result<(usize, usize, usize), String> {
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| e.to_string())?;
    let obj = v.as_object().ok_or("leverage file: not an object")?;
    let arr = |x: &serde_json::Value| -> Vec<f32> {
        x.as_array().map(|a| a.iter().map(|y| y.as_f64().unwrap_or(0.0) as f32).collect()).unwrap_or_default()
    };
    // (id, seat per role, opener position, leverages per role)
    let mut types: Vec<Lev3Type> = vec![];
    for (id, t) in obj {
        let parts: Vec<&str> = id.split('_').collect();
        if parts.len() < 3 || parts[1] != "srp" {
            continue;
        }
        let seat = |r: &str| t["seats"][r].as_str().unwrap_or("").to_string();
        let lev = [arr(&t["a_sb"]), arr(&t["a_bb"]), arr(&t["a_btn"])];
        if lev.iter().any(|l| l.len() != NC) {
            return Err(format!("{id}: needs 169 leverages per role"));
        }
        let fit = [bools(&t["fitted_sb"]), bools(&t["fitted_bb"]), bools(&t["fitted_btn"])];
        types.push((id.clone(), [seat("sb"), seat("bb"), seat("btn")], parts[2].to_uppercase(), lev, fit));
    }
    let mut counts = (0, 0, 0);
    fn visit(n: &mut Node, types: &[Lev3Type], c: &mut (usize, usize, usize)) {
        let live = n.live;
        match &mut n.kind {
            Kind::Dec { kids, .. } => kids.iter_mut().for_each(|k| visit(k, types, c)),
            Kind::Flop(f) => {
                let mut ls: Vec<usize> = (0..6).filter(|&s| live & bit(s) != 0).collect();
                if ls.len() != 3 {
                    return;
                }
                let Some(agg) = f.aggressor.filter(|_| f.raises == 1) else {
                    c.2 += 1;
                    return;
                };
                ls.sort_by_key(|&s| post_order(s));
                let role = ls.iter().position(|&s| s == agg).unwrap();
                let best = types
                    .iter()
                    .filter(|t| t.1.iter().position(|x| *x == t.2) == Some(role))
                    .map(|t| ((0..3).filter(|&r| t.1[r] == SEATS[ls[r]]).count(), t))
                    .max_by_key(|(m, t)| (*m, std::cmp::Reverse(t.0.clone())));
                let Some((m, t)) = best else {
                    c.2 += 1;
                    return;
                };
                for (r, &seat) in ls.iter().enumerate() {
                    f.lev[seat] = t.3[r].clone();
                    f.fitted[seat] = t.4[r].clone();
                }
                f.tag = t.0.clone();
                f.borrowed = m < 3;
                if f.borrowed {
                    c.1 += 1;
                } else {
                    c.0 += 1;
                }
            }
            _ => {}
        }
    }
    visit(root, &types, &mut counts);
    Ok(counts)
}

/// PFS1 file (docs/preflop-design.md section 4; zstd it afterwards): "PFS1", u32 LE header length,
/// header JSON (`meta` plus `classes` and `nodes` [{path, player, actions, tag?, borrowed?}] in
/// depth-first order), then per node: strategy u16 [action][169] (x / 65535), action EV f32 [action][169]
/// (bb, NaN where the others cannot reach), actor reach f32 [169]. Needs a `Mode::Report` pass first.
pub fn write_pfs(root: &Node, path: &str, mut meta: serde_json::Value) -> std::io::Result<usize> {
    fn collect<'n>(n: &'n Node, out: &mut Vec<&'n Node>) {
        if let Kind::Dec { kids, .. } = &n.kind {
            out.push(n);
            kids.iter().for_each(|k| collect(k, out));
        }
    }
    let mut nodes = vec![];
    collect(root, &mut nodes);
    let mut hdr_nodes = vec![];
    let mut body: Vec<u8> = vec![];
    for n in &nodes {
        let Kind::Dec { p, acts, ev, .. } = &n.kind else { unreachable!() };
        let na = acts.len();
        hdr_nodes.push(serde_json::json!({
            "path": n.path.trim_end(), "player": SEATS[*p],
            "actions": acts.iter().map(|a| a.code()).collect::<Vec<_>>(),
        }));
        let st = node_strategies(n);
        for a in 0..na {
            for row in st.iter() {
                let x = row[a];
                body.extend(((x.clamp(0.0, 1.0) * 65535.0).round() as u16).to_le_bytes());
            }
        }
        let evs = if ev.len() == (na + 1) * NC { ev.clone() } else { vec![f32::NAN; (na + 1) * NC] };
        for x in evs {
            body.extend(x.to_le_bytes());
        }
    }
    meta["classes"] = serde_json::json!((0..NC).map(crate::preflop::class_name).collect::<Vec<_>>());
    meta["nodes"] = serde_json::Value::Array(hdr_nodes);
    meta["format"] = "PFS1".into();
    let hj = serde_json::to_vec(&meta).map_err(std::io::Error::other)?;
    let mut out = b"PFS1".to_vec();
    out.extend((hj.len() as u32).to_le_bytes());
    out.extend(hj);
    out.extend(body);
    std::fs::write(path, &out)?;
    Ok(nodes.len())
}

/// Solver state (regrets and average-strategy sums, depth-first) so report passes can be redone
/// without re-solving: "PFST1", u32 node count, then per node regret and ssum f32 [action][169].
pub fn save_state(root: &Node, path: &str) -> std::io::Result<()> {
    fn walk(n: &Node, out: &mut Vec<u8>, count: &mut u32) {
        if let Kind::Dec { kids, regret, ssum, .. } = &n.kind {
            *count += 1;
            for x in regret.iter().chain(ssum.iter()) {
                out.extend(x.to_le_bytes());
            }
            kids.iter().for_each(|k| walk(k, out, count));
        }
    }
    let (mut body, mut count) = (vec![], 0u32);
    walk(root, &mut body, &mut count);
    let mut out = b"PFST1".to_vec();
    out.extend(count.to_le_bytes());
    out.extend(body);
    std::fs::write(path, out)
}

pub fn load_state(root: &mut Node, path: &str) -> Result<(), String> {
    let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if b.len() < 9 || &b[..5] != b"PFST1" {
        return Err(format!("{path}: not PFST1"));
    }
    let count = u32::from_le_bytes(b[5..9].try_into().unwrap()) as usize;
    let have = root.count().0;
    if have != count {
        return Err(format!("{path}: {count} nodes, tree has {have}"));
    }
    fn fill(n: &mut Node, f: &mut dyn Iterator<Item = f32>) -> bool {
        if let Kind::Dec { kids, regret, ssum, .. } = &mut n.kind {
            for x in regret.iter_mut().chain(ssum.iter_mut()) {
                match f.next() {
                    Some(v) => *x = v,
                    None => return false,
                }
            }
            return kids.iter_mut().all(|k| fill(k, f));
        }
        true
    }
    let mut f = b[9..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()));
    if !fill(root, &mut f) {
        return Err(format!("{path}: truncated"));
    }
    if f.next().is_some() {
        return Err(format!("{path}: trailing data"));
    }
    Ok(())
}

/// Provisional preflop nodes after a `Prov` pass, for grading: per action, the classes whose action EV
/// is at least half provisional (chance >= 0.5 of ending at a flop terminal whose value is provisional for
/// the class). A node is listed when any action has such a class or when the actor's own play
/// (reach- and combo-weighted, played strategy) ends provisional with chance >= `min_share`; only
/// nodes the actor can reach.
pub fn prov_report(root: &Node, min_share: f32) -> serde_json::Value {
    fn walk(n: &Node, min_share: f32, out: &mut Vec<serde_json::Value>) {
        let Kind::Dec { p, acts, kids, prov, ev, .. } = &n.kind else { return };
        let na = acts.len();
        if prov.len() == na * NC && ev.len() == (na + 1) * NC {
            let reach = &ev[na * NC..];
            let st = node_strategies(n);
            let (mut tot, mut wsum) = (0f32, 0f32);
            let mut per: Vec<Vec<String>> = vec![vec![]; na];
            for h in 0..NC {
                if reach[h] <= 0.0 {
                    continue;
                }
                let w = reach[h] * combos_in(h) as f32;
                tot += w * (0..na).map(|a| st[h][a] * prov[a * NC + h]).sum::<f32>();
                wsum += w;
                for (a, list) in per.iter_mut().enumerate() {
                    if prov[a * NC + h] >= 0.5 {
                        list.push(crate::preflop::class_name(h));
                    }
                }
            }
            let share = if wsum > 0.0 { tot / wsum } else { 0.0 };
            if wsum > 0.0 && (share >= min_share || per.iter().any(|l| !l.is_empty())) {
                out.push(serde_json::json!({
                    "path": n.path.trim_end(), "player": SEATS[*p],
                    "share": (share * 1000.0).round() / 1000.0,
                    "provisional_classes": acts.iter().zip(&per)
                        .map(|(a, l)| (a.code(), serde_json::json!(l)))
                        .collect::<serde_json::Map<_, _>>(),
                }));
            }
        }
        kids.iter().for_each(|k| walk(k, min_share, out));
    }
    let mut out = vec![];
    walk(root, min_share, &mut out);
    serde_json::json!({
        "format": "metis-preflop-provisional-2",
        "meaning": "per node and action, the hand classes whose action EV is >= 50% provisional (postflop value from a borrowed spot type, plain multiway equity, or a leverage filled for a class outside the library range); share = the actor's own played chance of ending provisional",
        "min_share": min_share,
        "nodes": out
    })
}

/// Average strategy at a node for one class.
pub fn node_strategy(n: &Node, h: usize) -> Vec<f32> {
    match &n.kind {
        Kind::Dec { acts, ssum, regret, pure, .. } => {
            let mut t = vec![0f32; acts.len()];
            match pure.get(h) {
                Some(&b) if b >= 0 => t[b as usize] = 1.0,
                _ => played(regret, ssum, acts.len(), h, max_mass(ssum, acts.len()), &mut t),
            }
            t
        }
        _ => vec![],
    }
}

/// The played strategy of every class at a node ([class][action]).
pub fn node_strategies(n: &Node) -> Vec<Vec<f32>> {
    match &n.kind {
        Kind::Dec { acts, ssum, regret, pure, .. } => {
            let top = max_mass(ssum, acts.len());
            (0..NC)
                .map(|h| {
                    let mut t = vec![0f32; acts.len()];
                    match pure.get(h) {
                        Some(&b) if b >= 0 => t[b as usize] = 1.0,
                        _ => played(regret, ssum, acts.len(), h, top, &mut t),
                    }
                    t
                })
                .collect()
        }
        _ => vec![],
    }
}

/// Share of the seat's combos taking each action at a node, weighted by the seat's reach there.
pub fn node_freqs(n: &Node, reach: &[f32; NC]) -> Vec<f32> {
    match &n.kind {
        Kind::Dec { acts, .. } => {
            let mut f = vec![0f32; acts.len()];
            let mut tot = 0.0;
            let st = node_strategies(n);
            for h in 0..NC {
                let w = reach[h] * combos_in(h) as f32;
                tot += w;
                for (a, x) in st[h].iter().enumerate() {
                    f[a] += w * x;
                }
            }
            f.iter_mut().for_each(|x| *x /= tot.max(1e-30));
            f
        }
        _ => vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_tree_has_the_designed_size() {
        let t = Node::build(&Cfg::default());
        let (d, term) = t.count();
        assert_eq!((d, term), (24918, 25046), "decision nodes, terminals");
    }

    #[test]
    fn state_round_trip_reproduces_strategies() {
        let eq = Equity::build(500, 0, 5);
        let cfg = Cfg { stack: 10.0, seats: bit(SB) | bit(BB), sb_limp: false, cap: 2, jam_only: true };
        let mut root = Node::build(&cfg);
        let s = Solver::new(&eq);
        for t in 1..=30 {
            s.walk(&mut root, &[[1f32; NC]; 6], Mode::Train(t));
        }
        let path = std::env::temp_dir().join(format!("pfst-{}.bin", std::process::id()));
        let path = path.to_str().unwrap();
        save_state(&root, path).unwrap();
        let mut again = Node::build(&cfg);
        load_state(&mut again, path).unwrap();
        std::fs::remove_file(path).ok();
        assert_eq!(node_strategies(&root), node_strategies(&again));
        assert!(load_state(&mut Node::build(&Cfg::default()), "/nonexistent").is_err());
    }

    #[test]
    fn push_fold_10bb_heads_up() {
        // SB jams or folds at 10bb, BB calls or folds: known equilibrium ~ SB jams 58%, BB calls 37%
        let eq = Equity::build(3000, 0, 3);
        let cfg = Cfg { stack: 10.0, seats: bit(SB) | bit(BB), sb_limp: false, cap: 2, jam_only: true };
        let mut root = Node::build(&cfg);
        let s = Solver::new(&eq);
        for t in 1..=400 {
            s.walk(&mut root, &[[1f32; NC]; 6], Mode::Train(t));
        }
        let ev = s.root_values(&mut root, Mode::Avg);
        let br = s.root_values(&mut root, Mode::Br);
        let gain = (br[SB] - ev[SB]) + (br[BB] - ev[BB]);
        assert!(gain < 0.01, "exploitability {gain}");
        let jam = node_freqs(&root, &[1f32; NC]);
        let Kind::Dec { kids, acts, .. } = &root.kind else { panic!() };
        let ja = acts.iter().position(|a| matches!(a, Act::Raise(_))).unwrap();
        let call = node_freqs(&kids[ja], &[1f32; NC]);
        assert!((0.54..0.62).contains(&jam[ja]), "SB jams {}", jam[ja]);
        assert!((0.33..0.41).contains(&call[1]), "BB calls {}", call[1]);
    }
}
