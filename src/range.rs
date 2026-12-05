//! Hand ranges in PioSOLVER / b-inary text syntax, as weights per two-card combo.
//!
//! Tokens are comma-separated, each optionally followed by `:weight` (0..=1):
//! `AA`, `TT+`, `TT-77`, `AKs`, `AKo`, `AK` (suited + offsuit), `A2s+`, `KTo+`, `A5s-A2s`,
//! `AhKh` (one combo). Later tokens override earlier ones for the same combo.

use crate::cards::{make_card, parse_rank, parse_suit, Card, Hole};

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Pair,
    Suited,
    Offsuit,
    Both,
}

#[derive(Clone)]
pub struct Range {
    /// weight per combo, indexed by `Hole::index()`
    pub weights: Vec<f32>,
}

impl Default for Range {
    fn default() -> Self {
        Range { weights: vec![0.0; 1326] }
    }
}

impl Range {
    pub fn get(&self, h: Hole) -> f32 {
        self.weights[h.index()]
    }

    pub fn set(&mut self, h: Hole, w: f32) {
        self.weights[h.index()] = w;
    }

    /// All combos with positive weight, highest card first.
    pub fn combos(&self) -> Vec<(Hole, f32)> {
        let mut v = Vec::new();
        for a in (0..52u8).rev() {
            for b in (0..a).rev() {
                let h = Hole::new(a, b);
                let w = self.get(h);
                if w > 0.0 {
                    v.push((h, w));
                }
            }
        }
        v
    }

    pub fn parse(s: &str) -> Result<Range, String> {
        let mut r = Range::default();
        for raw in s.split(',') {
            let tok = raw.trim();
            if tok.is_empty() {
                continue;
            }
            let (body, w) = match tok.split_once(':') {
                Some((b, w)) => {
                    let w: f32 = w.trim().parse().map_err(|_| format!("bad weight in {tok:?}"))?;
                    if !(0.0..=1.0).contains(&w) {
                        return Err(format!("weight out of 0..1 in {tok:?}"));
                    }
                    (b.trim(), w)
                }
                None => (tok, 1.0),
            };
            for h in expand(body).map_err(|e| format!("{e} in token {tok:?}"))? {
                r.set(h, w);
            }
        }
        Ok(r)
    }
}

/// Combos of one hand class, e.g. (A, K, Suited).
fn class_combos(r1: u8, r2: u8, kind: Kind) -> Vec<Hole> {
    let mut v = Vec::new();
    for s1 in 0..4u8 {
        for s2 in 0..4u8 {
            let (c1, c2): (Card, Card) = (make_card(r1, s1), make_card(r2, s2));
            let ok = match kind {
                Kind::Pair => r1 == r2 && s1 < s2,
                Kind::Suited => r1 != r2 && s1 == s2,
                Kind::Offsuit => r1 != r2 && s1 != s2,
                Kind::Both => r1 != r2,
            };
            if ok {
                v.push(Hole::new(c1, c2));
            }
        }
    }
    v
}

/// Parse `AK`, `AKs`, `AKo`, `TT` into (high rank, low rank, kind).
fn parse_class(s: &str) -> Result<(u8, u8, Kind), String> {
    let ch: Vec<char> = s.chars().collect();
    if ch.len() < 2 || ch.len() > 3 {
        return Err(format!("bad hand class {s:?}"));
    }
    let a = parse_rank(ch[0]).ok_or(format!("bad rank in {s:?}"))?;
    let b = parse_rank(ch[1]).ok_or(format!("bad rank in {s:?}"))?;
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    let kind = match (ch.get(2).map(|c| c.to_ascii_lowercase()), hi == lo) {
        (None, true) => Kind::Pair,
        (None, false) => Kind::Both,
        (Some('s'), false) => Kind::Suited,
        (Some('o'), false) => Kind::Offsuit,
        _ => return Err(format!("bad hand class {s:?}")),
    };
    Ok((hi, lo, kind))
}

fn expand(body: &str) -> Result<Vec<Hole>, String> {
    let ch: Vec<char> = body.chars().collect();
    // specific combo, e.g. AhKh
    if ch.len() == 4 && parse_suit(ch[1]).is_some() && parse_suit(ch[3]).is_some() {
        let c1 = make_card(parse_rank(ch[0]).ok_or("bad rank")?, parse_suit(ch[1]).unwrap());
        let c2 = make_card(parse_rank(ch[2]).ok_or("bad rank")?, parse_suit(ch[3]).unwrap());
        if c1 == c2 {
            return Err("same card twice".into());
        }
        return Ok(vec![Hole::new(c1, c2)]);
    }
    if let Some((a, b)) = body.split_once('-') {
        let (h1, l1, k1) = parse_class(a)?;
        let (h2, l2, k2) = parse_class(b)?;
        if k1 != k2 {
            return Err("range ends differ in kind".into());
        }
        let mut v = Vec::new();
        if k1 == Kind::Pair {
            for r in h1.min(h2)..=h1.max(h2) {
                v.extend(class_combos(r, r, Kind::Pair));
            }
        } else {
            if h1 != h2 {
                return Err("range ends must share the first rank".into());
            }
            for r in l1.min(l2)..=l1.max(l2) {
                v.extend(class_combos(h1, r, k1));
            }
        }
        return Ok(v);
    }
    if let Some(stripped) = body.strip_suffix('+') {
        let (hi, lo, kind) = parse_class(stripped)?;
        let mut v = Vec::new();
        if kind == Kind::Pair {
            for r in hi..13 {
                v.extend(class_combos(r, r, Kind::Pair));
            }
        } else {
            for r in lo..hi {
                v.extend(class_combos(hi, r, kind));
            }
        }
        return Ok(v);
    }
    let (hi, lo, kind) = parse_class(body)?;
    Ok(class_combos(hi, lo, kind))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count(s: &str) -> usize {
        Range::parse(s).unwrap().combos().len()
    }

    #[test]
    fn parse_counts() {
        assert_eq!(count("AA"), 6);
        assert_eq!(count("AKs"), 4);
        assert_eq!(count("AKo"), 12);
        assert_eq!(count("AK"), 16);
        assert_eq!(count("TT+"), 30);
        assert_eq!(count("TT-77"), 24);
        assert_eq!(count("A2s+"), 48);
        assert_eq!(count("KTo+"), 36);
        assert_eq!(count("A5s-A2s"), 16);
        assert_eq!(count("AhKh"), 1);
        assert_eq!(count("22+,A2+,K2+,Q2+,J2+,T2+,92+,82+,72+,62+,52+,42+,32"), 1326);
        let r = Range::parse("AA,AsAh:0.25,KK:0.5").unwrap();
        assert_eq!(r.get(Hole::new(51, 50)), 0.25);
        assert_eq!(r.get(Hole::new(49, 48)), 1.0);
        assert_eq!(r.get(Hole::new(47, 46)), 0.5);
        assert!(Range::parse("AKx").is_err());
        assert!(Range::parse("AA:2").is_err());
    }
}
