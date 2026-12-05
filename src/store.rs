//! Per-node solver storage in flat arenas: cumulative regrets and cumulative strategy, one row
//! `[action][hand]` per (decision node, runout slot).
//!
//! Two precisions:
//! * f32 (default): plain floats, updated in place.
//! * 16-bit: regrets as i16 and strategy sums as u16, each row with its own f32 scale (largest
//!   absolute value), the b-inary / GTOpen scheme. Rounding is to nearest or stochastic
//!   (unbiased: a small increment survives on average instead of always rounding away).
//!
//! Rows are written from many threads at once; the traversal guarantees that each row is touched
//! by exactly one task at a time, so access goes through raw pointers into `UnsafeCell` arenas.

use std::cell::UnsafeCell;

pub struct Shared<T> {
    data: Box<[UnsafeCell<T>]>,
}

// SAFETY: callers only ever take disjoint mutable slices concurrently (one row per task).
unsafe impl<T: Send> Sync for Shared<T> {}

impl<T: Copy + Default> Shared<T> {
    pub fn new(n: usize) -> Shared<T> {
        let v: Box<[T]> = vec![T::default(); n].into_boxed_slice();
        // SAFETY: UnsafeCell<T> is repr(transparent) over T.
        let data: Box<[UnsafeCell<T>]> = unsafe { std::mem::transmute::<Box<[T]>, Box<[UnsafeCell<T>]>>(v) };
        Shared { data }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// # Safety
    /// No other live reference may overlap `off..off + len`.
    #[allow(clippy::mut_from_ref)]
    #[inline]
    pub unsafe fn slice_mut(&self, off: usize, len: usize) -> &mut [T] {
        assert!(off + len <= self.data.len());
        std::slice::from_raw_parts_mut(self.data.as_ptr().add(off) as *mut T, len)
    }

    /// # Safety
    /// No live mutable reference may overlap `off..off + len`.
    #[inline]
    pub unsafe fn slice(&self, off: usize, len: usize) -> &[T] {
        assert!(off + len <= self.data.len());
        std::slice::from_raw_parts(self.data.as_ptr().add(off) as *const T, len)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    F32,
    /// 16-bit rows; stochastic rounding for (regrets, strategy sums)
    I16 { stochastic: bool, stochastic_strategy: bool },
}

/// One row: `id` indexes the per-row scales, `off` the arena, `na x nh` values.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub id: usize,
    pub off: usize,
    pub na: usize,
    pub nh: usize,
}

impl Row {
    pub fn len(&self) -> usize {
        self.na * self.nh
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Discounting for one update (see `postflop::Schedule`).
#[derive(Clone, Copy, Debug)]
pub struct Discount {
    pub pos: f32,
    pub neg: f32,
    pub floor: bool,
    pub strat_decay: f32,
    pub weight: f32,
    pub seed: u64,
}

pub struct Store {
    pub precision: Precision,
    rf: Shared<f32>,
    sf: Shared<f32>,
    rq: Shared<i16>,
    sq: Shared<u16>,
    rscale: Shared<f32>,
    sscale: Shared<f32>,
}

const I16_MAX: f32 = 32767.0;
const U16_MAX: f32 = 65535.0;

/// Positive-regret totals below this count as 0: 1 / total would overflow to infinity (it did for
/// denormal totals, and infinite or NaN strategies then poisoned whole solves).
pub const MIN_TOTAL: f32 = f32::MIN_POSITIVE;

#[inline]
fn next64(state: &mut u64) -> u64 {
    // xorshift64*
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn seed_for(row: &Row, d: &Discount) -> u64 {
    let s = (row.id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ d.seed.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    s | 1
}

/// Regret matching on the positive part, `[action][hand]` in and out.
pub fn regret_match(regret: &[f32], na: usize, out: &mut [f32]) {
    let nh = regret.len() / na;
    let mut total = vec![0.0f32; nh];
    for (r, o) in regret.chunks_exact(nh).zip(out.chunks_exact_mut(nh)) {
        for ((t, o), &x) in total.iter_mut().zip(o.iter_mut()).zip(r) {
            let p = x.max(0.0);
            *o = p;
            *t += p;
        }
    }
    let uniform = 1.0 / na as f32;
    for t in total.iter_mut() {
        *t = if *t >= MIN_TOTAL { 1.0 / *t } else { 0.0 };
    }
    for o in out.chunks_exact_mut(nh) {
        for (o, &inv) in o.iter_mut().zip(&total) {
            *o = if inv > 0.0 { *o * inv } else { uniform };
        }
    }
}

/// Normalise cumulative strategy into an average strategy (uniform where never reached).
pub fn normalise(sum: &[f32], na: usize, out: &mut [f32]) {
    let nh = sum.len() / na;
    let mut total = vec![0.0f32; nh];
    for s in sum.chunks_exact(nh) {
        for (t, &x) in total.iter_mut().zip(s) {
            *t += x;
        }
    }
    let uniform = 1.0 / na as f32;
    for (s, o) in sum.chunks_exact(nh).zip(out.chunks_exact_mut(nh)) {
        for ((o, &x), &t) in o.iter_mut().zip(s).zip(&total) {
            *o = if t > 0.0 { x / t } else { uniform };
        }
    }
}

impl Store {
    /// `values` = total row entries, `rows` = number of rows.
    pub fn new(precision: Precision, values: usize, rows: usize) -> Store {
        let (nf, nq) = match precision {
            Precision::F32 => (values, 0),
            Precision::I16 { .. } => (0, values),
        };
        Store {
            precision,
            rf: Shared::new(nf),
            sf: Shared::new(nf),
            rq: Shared::new(nq),
            sq: Shared::new(nq),
            rscale: Shared::new(if nq > 0 { rows } else { 0 }),
            sscale: Shared::new(if nq > 0 { rows } else { 0 }),
        }
    }

    pub fn bytes_per_value(precision: Precision) -> usize {
        match precision {
            Precision::F32 => 8,
            Precision::I16 { .. } => 4,
        }
    }

    /// Current strategy of a row (regret matching).
    pub fn current_strategy(&self, row: Row, out: &mut [f32]) {
        match self.precision {
            Precision::F32 => {
                // SAFETY: rows are disjoint and owned by the calling task.
                let r = unsafe { self.rf.slice(row.off, row.len()) };
                regret_match(r, row.na, out);
            }
            Precision::I16 { .. } => {
                let q = unsafe { self.rq.slice(row.off, row.len()) };
                // only the sign and relative size matter for regret matching: skip the scale
                for (o, &x) in out.iter_mut().zip(q) {
                    *o = x.max(0) as f32;
                }
                let nh = row.nh;
                let mut total = vec![0.0f32; nh];
                for o in out.chunks_exact(nh) {
                    for (t, &x) in total.iter_mut().zip(o) {
                        *t += x;
                    }
                }
                let uniform = 1.0 / row.na as f32;
                for t in total.iter_mut() {
                    *t = if *t >= MIN_TOTAL { 1.0 / *t } else { 0.0 };
                }
                for o in out.chunks_exact_mut(nh) {
                    for (o, &inv) in o.iter_mut().zip(&total) {
                        *o = if inv > 0.0 { *o * inv } else { uniform };
                    }
                }
            }
        }
    }

    /// Average strategy of a row.
    pub fn average_strategy(&self, row: Row, out: &mut [f32]) {
        match self.precision {
            Precision::F32 => {
                let s = unsafe { self.sf.slice(row.off, row.len()) };
                normalise(s, row.na, out);
            }
            Precision::I16 { .. } => {
                let q = unsafe { self.sq.slice(row.off, row.len()) };
                let tmp: Vec<f32> = q.iter().map(|&x| x as f32).collect();
                normalise(&tmp, row.na, out);
            }
        }
    }

    /// Traverser node in one go: value = current strategy . child values, then the regret update.
    /// For f32 rows this never materialises the strategy.
    pub fn value_and_update(&self, row: Row, child: &[Vec<f32>], d: &Discount) -> Vec<f32> {
        let nh = row.nh;
        if self.precision != Precision::F32 {
            let mut strat = vec![0.0f32; row.len()];
            self.current_strategy(row, &mut strat);
            let mut value = vec![0.0f32; nh];
            for (s, cv) in strat.chunks_exact(nh).zip(child) {
                for ((v, &s), &c) in value.iter_mut().zip(s).zip(cv) {
                    *v += s * c;
                }
            }
            self.update_regrets(row, child, &value, d);
            return value;
        }
        let r = unsafe { self.rf.slice_mut(row.off, row.len()) };
        let mut denom = vec![0.0f32; nh];
        for rr in r.chunks_exact(nh) {
            for (t, &x) in denom.iter_mut().zip(rr) {
                *t += x.max(0.0);
            }
        }
        let uniform = 1.0 / row.na as f32;
        // value = sum_a coef(r_a) * v_a, coef = r+/denom, or uniform where denom == 0
        let mut value = vec![0.0f32; nh];
        let mut fallback = vec![0.0f32; nh];
        for (t, f) in denom.iter_mut().zip(fallback.iter_mut()) {
            if *t >= MIN_TOTAL {
                *t = 1.0 / *t;
            } else {
                *t = 0.0;
                *f = uniform;
            }
        }
        for (rr, cv) in r.chunks_exact(nh).zip(child) {
            for ((((v, &x), &c), &inv), &f) in value.iter_mut().zip(rr).zip(cv).zip(&denom).zip(&fallback) {
                *v += (x.max(0.0) * inv + f) * c;
            }
        }
        for (rr, cv) in r.chunks_exact_mut(nh).zip(child) {
            for ((r, &c), &v) in rr.iter_mut().zip(cv).zip(&value) {
                let old = *r;
                let new = old * if old > 0.0 { d.pos } else { d.neg } + (c - v);
                *r = if d.floor { new.max(0.0) } else { new };
            }
        }
        value
    }

    /// Discount the row's regrets and add `child[a][h] - value[h]`.
    pub fn update_regrets(&self, row: Row, child: &[Vec<f32>], value: &[f32], d: &Discount) {
        let nh = row.nh;
        match self.precision {
            Precision::F32 => {
                let r = unsafe { self.rf.slice_mut(row.off, row.len()) };
                for (r, cv) in r.chunks_exact_mut(nh).zip(child) {
                    for ((r, &c), &v) in r.iter_mut().zip(cv).zip(value) {
                        let old = *r;
                        let new = old * if old > 0.0 { d.pos } else { d.neg } + (c - v);
                        *r = if d.floor { new.max(0.0) } else { new };
                    }
                }
            }
            Precision::I16 { stochastic, .. } => {
                let q = unsafe { self.rq.slice_mut(row.off, row.len()) };
                let scale = unsafe { self.rscale.slice_mut(row.id, 1) };
                let dec = scale[0] / I16_MAX;
                let (pos, neg) = (d.pos * dec, d.neg * dec);
                let mut tmp = vec![0.0f32; row.len()];
                let mut maxabs = 0.0f32;
                for ((t, q), cv) in tmp.chunks_exact_mut(nh).zip(q.chunks_exact(nh)).zip(child) {
                    for (((t, &q), &c), &v) in t.iter_mut().zip(q).zip(cv).zip(value) {
                        let old = q as f32;
                        let new = old * if q > 0 { pos } else { neg } + (c - v);
                        let new = if d.floor { new.max(0.0) } else { new };
                        *t = new;
                        maxabs = maxabs.max(new.abs());
                    }
                }
                scale[0] = maxabs;
                encode_i16(&tmp, q, maxabs, stochastic.then(|| seed_for(&row, d)));
            }
        }
    }

    /// Copy a raw 16-bit row in, without re-encoding (GPU imports): regret = q x rscale / 32767,
    /// strategy sum = q x sscale / 65535, `[action][hand]` order. Panics unless 16-bit and sizes match.
    /// Rows may be imported in parallel; callers guarantee disjoint rows and no running iteration.
    pub fn import_row_i16(&self, row: Row, regret: &[i16], rscale: f32, strat: &[u16], sscale: f32) {
        assert!(matches!(self.precision, Precision::I16 { .. }), "import_row_i16 on an f32 store");
        // SAFETY: same contract as `set_regrets`: concurrent callers write disjoint rows, no iteration is running.
        unsafe {
            self.rq.slice_mut(row.off, row.len()).copy_from_slice(regret);
            self.sq.slice_mut(row.off, row.len()).copy_from_slice(strat);
            self.rscale.slice_mut(row.id, 1)[0] = rscale;
            self.sscale.slice_mut(row.id, 1)[0] = sscale;
        }
    }

    /// A raw 16-bit row: (regrets, regret scale, strategy sums, strategy scale).
    pub fn export_row_i16(&self, row: Row) -> (Vec<i16>, f32, Vec<u16>, f32) {
        assert!(matches!(self.precision, Precision::I16 { .. }), "export_row_i16 on an f32 store");
        // SAFETY: reads only; callers do not run an iteration concurrently (that needs `&mut` access to the game).
        unsafe {
            (
                self.rq.slice(row.off, row.len()).to_vec(),
                self.rscale.slice(row.id, 1)[0],
                self.sq.slice(row.off, row.len()).to_vec(),
                self.sscale.slice(row.id, 1)[0],
            )
        }
    }

    /// Copy a raw f32 row in (regrets, strategy sums); same contract as `import_row_i16`.
    pub fn import_row_f32(&self, row: Row, regret: &[f32], strat: &[f32]) {
        assert!(matches!(self.precision, Precision::F32), "import_row_f32 on a 16-bit store");
        // SAFETY: same contract as `set_regrets`: concurrent callers write disjoint rows, no iteration is running.
        unsafe {
            self.rf.slice_mut(row.off, row.len()).copy_from_slice(regret);
            self.sf.slice_mut(row.off, row.len()).copy_from_slice(strat);
        }
    }

    /// Overwrite a row's regrets (warm starts).
    pub fn set_regrets(&self, row: Row, values: &[f32]) {
        match self.precision {
            Precision::F32 => {
                let r = unsafe { self.rf.slice_mut(row.off, row.len()) };
                r.copy_from_slice(values);
            }
            Precision::I16 { .. } => {
                let q = unsafe { self.rq.slice_mut(row.off, row.len()) };
                let scale = unsafe { self.rscale.slice_mut(row.id, 1) };
                let m = values.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                scale[0] = m;
                encode_i16(values, q, m, None);
            }
        }
    }

    /// Overwrite a row's cumulative strategy (warm starts).
    pub fn set_strategy_sum(&self, row: Row, values: &[f32]) {
        match self.precision {
            Precision::F32 => {
                let r = unsafe { self.sf.slice_mut(row.off, row.len()) };
                r.copy_from_slice(values);
            }
            Precision::I16 { .. } => {
                let q = unsafe { self.sq.slice_mut(row.off, row.len()) };
                let scale = unsafe { self.sscale.slice_mut(row.id, 1) };
                let m = values.iter().fold(0.0f32, |m, &x| m.max(x));
                scale[0] = m;
                encode_u16(values, q, m, None);
            }
        }
    }

    /// Discount the cumulative strategy and add `weight * reach[h] * strategy[a][h]`.
    pub fn accumulate(&self, row: Row, strat: &[f32], reach: &[f32], d: &Discount) {
        let nh = row.nh;
        match self.precision {
            Precision::F32 => {
                let s = unsafe { self.sf.slice_mut(row.off, row.len()) };
                for (s, st) in s.chunks_exact_mut(nh).zip(strat.chunks_exact(nh)) {
                    for ((s, &x), &r) in s.iter_mut().zip(st).zip(reach) {
                        *s = *s * d.strat_decay + d.weight * r * x;
                    }
                }
            }
            Precision::I16 { stochastic_strategy: stochastic, .. } => {
                let q = unsafe { self.sq.slice_mut(row.off, row.len()) };
                let scale = unsafe { self.sscale.slice_mut(row.id, 1) };
                let dec = scale[0] / U16_MAX * d.strat_decay;
                let mut tmp = vec![0.0f32; row.len()];
                let mut maxv = 0.0f32;
                for ((t, q), st) in tmp.chunks_exact_mut(nh).zip(q.chunks_exact(nh)).zip(strat.chunks_exact(nh)) {
                    for (((t, &q), &x), &r) in t.iter_mut().zip(q).zip(st).zip(reach) {
                        let v = q as f32 * dec + d.weight * r * x;
                        *t = v;
                        maxv = maxv.max(v);
                    }
                }
                scale[0] = maxv;
                encode_u16(&tmp, q, maxv, stochastic.then(|| seed_for(&row, d) ^ 0x5555));
            }
        }
    }
}

fn encode_i16(src: &[f32], dst: &mut [i16], maxabs: f32, seed: Option<u64>) {
    if maxabs <= 0.0 {
        dst.iter_mut().for_each(|x| *x = 0);
        return;
    }
    let k = I16_MAX / maxabs;
    match seed {
        None => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = (s * k).round() as i16;
            }
        }
        Some(mut st) => {
            for (dc, sc) in dst.chunks_mut(4).zip(src.chunks(4)) {
                let bits = next64(&mut st);
                for (i, (d, &s)) in dc.iter_mut().zip(sc).enumerate() {
                    let u = ((bits >> (16 * i)) & 0xffff) as f32 * (1.0 / 65536.0);
                    *d = (s * k + u).floor().clamp(-I16_MAX, I16_MAX) as i16;
                }
            }
        }
    }
}

fn encode_u16(src: &[f32], dst: &mut [u16], maxv: f32, seed: Option<u64>) {
    if maxv <= 0.0 {
        dst.iter_mut().for_each(|x| *x = 0);
        return;
    }
    let k = U16_MAX / maxv;
    match seed {
        None => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = (s * k).round() as u16;
            }
        }
        Some(mut st) => {
            // four 16-bit dither values per 64-bit draw
            for (dc, sc) in dst.chunks_mut(4).zip(src.chunks(4)) {
                let bits = next64(&mut st);
                for (i, (d, &s)) in dc.iter_mut().zip(sc).enumerate() {
                    let u = ((bits >> (16 * i)) & 0xffff) as f32 * (1.0 / 65536.0);
                    *d = (s * k + u).min(U16_MAX) as u16;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Denormal regrets (down to the smallest f32) must give finite strategies and values.
    #[test]
    fn denormal_regrets_stay_finite() {
        let tiny = [1e-45f32, 2e-39, 1e-38, 1.2e-38, 1e-30];
        let nh = tiny.len();
        let regret: Vec<f32> = tiny.iter().copied().chain(tiny.iter().map(|x| x * 0.5)).chain(vec![-1e-45; nh]).collect();
        let mut out = vec![0.0; regret.len()];
        regret_match(&regret, 3, &mut out);
        for h in 0..nh {
            let s: f32 = (0..3).map(|a| out[a * nh + h]).sum();
            assert!((s - 1.0).abs() < 1e-5, "hand {h}: strategy sums to {s}");
        }
        let store = Store::new(Precision::F32, regret.len(), 1);
        let row = Row { id: 0, off: 0, na: 3, nh };
        store.set_regrets(row, &regret);
        let child: Vec<Vec<f32>> = (0..3).map(|a| vec![a as f32 * 100.0; nh]).collect();
        let d = crate::postflop::Algorithm::DCFR.discount(50);
        let v = store.value_and_update(row, &child, &d);
        assert!(v.iter().all(|x| x.is_finite() && (0.0..=200.0).contains(x)), "{v:?}");
    }
}
