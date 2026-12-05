// Evaluator table construction, shared by build.rs (tables baked in at compile time) and the
// crate (reference encoding for tests). No dependencies: this file is `include!`d in both.

pub const GEN_RANK_KEYS: [u32; 13] = [0, 1, 5, 22, 98, 453, 2031, 8698, 22854, 83661, 262349, 636345, 1479181];
pub const GEN_MAX_KEY: u32 = 7_825_759;
pub const GEN_SHIFT: u32 = 9;
pub const GEN_NUM_CLASSES: usize = 7462;

pub struct GenTables {
    pub flush: Vec<u16>,
    pub offsets: Vec<u32>,
    pub ranks: Vec<u16>,
    pub class_scores: Vec<u32>,
}

/// Score encoding shared by the table builder and the reference evaluator:
/// `category << 20 | r0 << 16 | r1 << 12 | r2 << 8 | r3 << 4 | r4`, where r0..r4 are the five
/// ranks of the best hand listed by (group size desc, rank desc) -- e.g. full house TTT44 ->
/// T,T,T,4,4 -- and straights list only their top card (5 for the wheel) in r0.
pub fn encode(category: u32, ranks: &[u8]) -> u32 {
    let mut s = category << 20;
    for (i, &r) in ranks.iter().take(5).enumerate() {
        s |= (r as u32) << (16 - 4 * i);
    }
    s
}

/// Highest straight top rank in a 13-bit rank mask, if any (wheel = rank 3, the five).
fn straight_top(mask: u32) -> Option<u8> {
    for top in (4..13u8).rev() {
        let need = 0x1fu32 << (top - 4);
        if mask & need == need {
            return Some(top);
        }
    }
    let wheel = (1 << 12) | 0xf;
    if mask & wheel == wheel {
        return Some(3);
    }
    None
}

/// Best score of a set of ranks with counts (5..=7 cards, no flush possible).
fn count_score(counts: &[u8; 13]) -> u32 {
    let present: u32 = (0..13).filter(|&r| counts[r] > 0).map(|r| 1u32 << r).sum();
    let ranks_desc = |min: u8, exclude: &[u8]| -> Vec<u8> {
        (0..13u8)
            .rev()
            .filter(|&r| counts[r as usize] >= min && !exclude.contains(&r))
            .collect()
    };
    let quads = ranks_desc(4, &[]);
    if let Some(&q) = quads.first() {
        let k = ranks_desc(1, &[q])[0];
        return encode(7, &[q, q, q, q, k]);
    }
    let trips = ranks_desc(3, &[]);
    if let Some(&t) = trips.first() {
        if let Some(&p) = ranks_desc(2, &[t]).first() {
            return encode(6, &[t, t, t, p, p]);
        }
    }
    if let Some(top) = straight_top(present) {
        return encode(4, &[top]);
    }
    if let Some(&t) = trips.first() {
        let k = ranks_desc(1, &[t]);
        return encode(3, &[t, t, t, k[0], k[1]]);
    }
    let pairs = ranks_desc(2, &[]);
    if pairs.len() >= 2 {
        let (a, b) = (pairs[0], pairs[1]);
        let k = ranks_desc(1, &[a, b])[0];
        return encode(2, &[a, a, b, b, k]);
    }
    if let Some(&p) = pairs.first() {
        let k = ranks_desc(1, &[p]);
        return encode(1, &[p, p, k[0], k[1], k[2]]);
    }
    encode(0, &ranks_desc(1, &[])[..5])
}

/// Best score among the cards of one suit (rank mask with 5..=7 bits).
fn flush_score(mask: u32) -> u32 {
    if let Some(top) = straight_top(mask) {
        return encode(8, &[top]);
    }
    let top5: Vec<u8> = (0..13u8).rev().filter(|&r| mask >> r & 1 == 1).take(5).collect();
    encode(5, &top5)
}

/// All rank-count vectors with `total` cards and at most 4 of a rank.
fn multisets(total: u8) -> Vec<[u8; 13]> {
    fn rec(r: usize, left: u8, cur: &mut [u8; 13], out: &mut Vec<[u8; 13]>) {
        if r == 13 {
            if left == 0 {
                out.push(*cur);
            }
            return;
        }
        for c in 0..=left.min(4) {
            cur[r] = c;
            rec(r + 1, left - c, cur, out);
        }
        cur[r] = 0;
    }
    let mut out = Vec::new();
    rec(0, total, &mut [0; 13], &mut out);
    out
}

pub fn build_tables() -> GenTables {
    // 1. All distinct 5-card values, ascending -> class ids.
    let mut scores: Vec<u32> = multisets(5).iter().map(count_score).collect();
    scores.extend((0u32..8192).filter(|m| m.count_ones() == 5).map(flush_score));
    scores.sort_unstable();
    scores.dedup();
    assert_eq!(scores.len(), GEN_NUM_CLASSES);
    let class_of = |s: u32| -> u16 { (scores.binary_search(&s).expect("unknown score") + 1) as u16 };

    // 2. Flush table by suit rank mask.
    let flush: Vec<u16> = (0u32..8192)
        .map(|m| if m.count_ones() >= 5 { class_of(flush_score(m)) } else { 0 })
        .collect();

    // 3. Rank-multiset table through a displacement hash.
    let entries: Vec<(u32, u16)> = multisets(7)
        .iter()
        .map(|c| {
            let key: u32 = (0..13).map(|r| GEN_RANK_KEYS[r] * c[r] as u32).sum();
            (key, class_of(count_score(c)))
        })
        .collect();
    let num_rows = (GEN_MAX_KEY >> GEN_SHIFT) as usize + 1;
    let mut rows: Vec<Vec<(u32, u16)>> = vec![Vec::new(); num_rows];
    for &(k, v) in &entries {
        rows[(k >> GEN_SHIFT) as usize].push((k & ((1 << GEN_SHIFT) - 1), v));
    }
    let mut order: Vec<usize> = (0..num_rows).collect();
    order.sort_by_key(|&r| std::cmp::Reverse(rows[r].len()));
    // First-fit, heaviest rows first. `used` is a bitset; each probe tests 64 offsets at once.
    let mut used: Vec<u64> = Vec::new();
    let bits_at = |used: &Vec<u64>, pos: usize| -> u64 {
        let (w, b) = (pos / 64, pos % 64);
        let lo = used.get(w).copied().unwrap_or(0) >> b;
        let hi = if b == 0 { 0 } else { used.get(w + 1).copied().unwrap_or(0) << (64 - b) };
        lo | hi
    };
    let mut ranks: Vec<u16> = Vec::new();
    let mut offsets = vec![0u32; num_rows];
    let mut first_free = 0usize;
    for &r in &order {
        let row = &rows[r];
        if row.is_empty() {
            continue;
        }
        let min_col = row.iter().map(|e| e.0).min().unwrap() as usize;
        let mut off = first_free.saturating_sub(min_col);
        loop {
            let blocked = row.iter().fold(0u64, |acc, &(c, _)| acc | bits_at(&used, c as usize + off));
            if blocked != u64::MAX {
                off += blocked.trailing_ones() as usize;
                break;
            }
            off += 64;
        }
        for &(c, v) in row {
            let slot = c as usize + off;
            if slot >= ranks.len() {
                ranks.resize(slot + 1, 0);
                used.resize(slot / 64 + 1, 0);
            }
            used[slot / 64] |= 1 << (slot % 64);
            ranks[slot] = v;
        }
        offsets[r] = off as u32;
        while used.get(first_free / 64).is_some_and(|w| w >> (first_free % 64) & 1 == 1) {
            first_free += 1;
        }
    }
    // Pad so any in-range column of a used row stays in bounds.
    ranks.resize(ranks.len() + (1 << GEN_SHIFT), 0);
    GenTables { flush, offsets, ranks, class_scores: scores }
}

