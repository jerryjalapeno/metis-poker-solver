//! Cards, card sets and text parsing.
//!
//! A card is a `u8` in `0..52`: `rank * 4 + suit`, rank 0 = deuce .. 12 = ace, suit order
//! clubs, diamonds, hearts, spades. A card set is a `u64` bitmask with bit `card`.

use std::fmt;

pub type Card = u8;
pub type CardSet = u64;

pub const RANK_CHARS: &[u8; 13] = b"23456789TJQKA";
pub const SUIT_CHARS: &[u8; 4] = b"cdhs";

#[inline]
pub fn rank(c: Card) -> u8 {
    c >> 2
}

#[inline]
pub fn suit(c: Card) -> u8 {
    c & 3
}

#[inline]
pub fn make_card(rank: u8, suit: u8) -> Card {
    rank * 4 + suit
}

#[inline]
pub fn bit(c: Card) -> CardSet {
    1u64 << c
}

pub fn parse_rank(ch: char) -> Option<u8> {
    let up = ch.to_ascii_uppercase() as u8;
    RANK_CHARS.iter().position(|&r| r == up).map(|p| p as u8)
}

pub fn parse_suit(ch: char) -> Option<u8> {
    let lo = ch.to_ascii_lowercase() as u8;
    SUIT_CHARS.iter().position(|&s| s == lo).map(|p| p as u8)
}

pub fn parse_card(s: &str) -> Option<Card> {
    let mut it = s.chars();
    let r = parse_rank(it.next()?)?;
    let su = parse_suit(it.next()?)?;
    if it.next().is_some() {
        return None;
    }
    Some(make_card(r, su))
}

/// Parse a run of cards such as `Ks7d2c` (whitespace and commas ignored).
pub fn parse_cards(s: &str) -> Result<Vec<Card>, String> {
    let clean: Vec<char> = s.chars().filter(|c| !c.is_whitespace() && *c != ',').collect();
    if !clean.len().is_multiple_of(2) {
        return Err(format!("bad card string {s:?}"));
    }
    let mut out = Vec::new();
    let mut seen: CardSet = 0;
    for pair in clean.chunks(2) {
        let txt: String = pair.iter().collect();
        let c = parse_card(&txt).ok_or_else(|| format!("bad card {txt:?} in {s:?}"))?;
        if seen & bit(c) != 0 {
            return Err(format!("duplicate card {txt} in {s:?}"));
        }
        seen |= bit(c);
        out.push(c);
    }
    Ok(out)
}

pub fn card_to_string(c: Card) -> String {
    let mut s = String::with_capacity(2);
    s.push(RANK_CHARS[rank(c) as usize] as char);
    s.push(SUIT_CHARS[suit(c) as usize] as char);
    s
}

/// Two hole cards, stored with the higher card id first (higher rank, then higher suit).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Hole(pub Card, pub Card);

impl Hole {
    pub fn new(a: Card, b: Card) -> Hole {
        assert_ne!(a, b);
        if a > b {
            Hole(a, b)
        } else {
            Hole(b, a)
        }
    }

    pub fn mask(self) -> CardSet {
        bit(self.0) | bit(self.1)
    }

    /// Index in `0..1326` (colex order of the two cards).
    pub fn index(self) -> usize {
        let (hi, lo) = (self.0 as usize, self.1 as usize);
        hi * (hi - 1) / 2 + lo
    }
}

impl fmt::Display for Hole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", card_to_string(self.0), card_to_string(self.1))
    }
}

impl fmt::Debug for Hole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_roundtrip() {
        for c in 0..52u8 {
            assert_eq!(parse_card(&card_to_string(c)), Some(c));
        }
        assert_eq!(parse_cards("Ks7d2c").unwrap(), vec![make_card(11, 3), make_card(5, 1), 0]);
        assert!(parse_cards("KsKs").is_err());
        assert_eq!(Hole::new(0, 51).to_string(), "As2c");
        let mut idx: Vec<usize> = (0..52u8)
            .flat_map(|a| (0..a).map(move |b| Hole::new(a, b).index()))
            .collect();
        idx.sort();
        assert_eq!(idx, (0..1326).collect::<Vec<_>>());
    }
}
