//! G4 play vs bots (docs/g4-bots-design.md): a no-limit hold'em hand state machine for a 3-9 seat
//! table (blinds, legal actions with min-raise rules, incomplete all-in raises, side pots, showdown),
//! the finished hand as PokerStars-format text (the backend's hand-history parser and grading take it
//! unchanged), and the bot policy: the backend answers `Hand::bot_query` with a node strategy (charts,
//! libraries, pool solves) or nothing, then `decide` samples it or falls back to the engine's rules, sampled with a seeded generator, with "rec table" deviations and hero size snapping.
//! Pure logic, no IO; chips are integers (cents: the big blind is 100 at $0.50/$1).

use crate::cards::{bit, card_to_string, make_card, rank, suit, Card, CardSet};
use crate::eval::Hand as EvalHand;
use serde::{Deserialize, Serialize};

/// splitmix64: small, seedable, good enough for dealing and sampling.
#[derive(Clone, Debug)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Street {
    Preflop,
    Flop,
    Turn,
    River,
}

/// A player's action. `To` = bet or raise to this many chips put in on this street (an all-in for
/// less than a full raise is allowed).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase", tag = "action", content = "to")]
pub enum Act {
    Fold,
    Check,
    Call,
    To(i64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Post,
    Fold,
    Check,
    Call,
    Bet,
    Raise,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Event {
    pub street: Street,
    pub seat: usize,
    /// blinds are `post` (small blind first)
    pub kind: Kind,
    /// chips added by this action
    pub add: i64,
    /// the seat's street total after it
    pub to: i64,
    pub allin: bool,
}

/// What the player to act may do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Legal {
    pub fold: bool,
    pub check: bool,
    /// chips to call (0 when checking is possible)
    pub call: i64,
    /// smallest legal bet/raise-to, 0 if raising is not allowed (then `max_to` is 0 too)
    pub min_to: i64,
    /// all-in amount (street total)
    pub max_to: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Hand {
    pub id: u64,
    pub names: Vec<String>,
    pub sb: i64,
    pub bb: i64,
    pub button: usize,
    pub start: Vec<i64>,
    pub stacks: Vec<i64>,
    pub holes: Vec<[Card; 2]>,
    /// all five board cards are drawn at the start; `board_shown()` is what has been dealt
    pub runout: [Card; 5],
    pub street: Street,
    pub folded: Vec<bool>,
    /// chips put in on the current street / over the hand
    pub street_in: Vec<i64>,
    pub total_in: Vec<i64>,
    pub current: i64,
    pub last_raise: i64,
    needs: Vec<bool>,
    raise_open: Vec<bool>,
    pub to_act: Option<usize>,
    pub events: Vec<Event>,
    /// net chips per seat once finished
    pub result: Option<Vec<i64>>,
    /// seats that showed down (a showdown happened)
    pub showdown: Vec<usize>,
    pub winners: Vec<(usize, i64)>,
}

impl Hand {
    /// Deal a hand: `stacks` in chips (big blind = `bb`), seat `button` has the button.
    pub fn new(id: u64, names: Vec<String>, stacks: Vec<i64>, button: usize, sb: i64, bb: i64, rng: &mut Rng) -> Result<Hand, String> {
        let n = stacks.len();
        if !(3..=9).contains(&n) || names.len() != n {
            return Err(format!("3-9 seats with a name each, got {n} stacks and {} names", names.len()));
        }
        if stacks.iter().any(|&s| s < bb) || button >= n || sb <= 0 || bb < sb {
            return Err("every stack at least a big blind, button in range, 0 < sb <= bb".into());
        }
        let mut deck: Vec<Card> = (0..13).flat_map(|r| (0..4).map(move |s| make_card(r, s))).collect();
        for i in (1..deck.len()).rev() {
            deck.swap(i, rng.below(i + 1));
        }
        let holes = (0..n).map(|p| [deck[2 * p], deck[2 * p + 1]]).collect();
        let runout = std::array::from_fn(|i| deck[2 * n + i]);
        let mut h = Hand {
            id,
            names,
            sb,
            bb,
            button,
            start: stacks.clone(),
            stacks,
            holes,
            runout,
            street: Street::Preflop,
            folded: vec![false; n],
            street_in: vec![0; n],
            total_in: vec![0; n],
            current: 0,
            last_raise: bb,
            needs: vec![true; n],
            raise_open: vec![true; n],
            to_act: None,
            events: vec![],
            result: None,
            showdown: vec![],
            winners: vec![],
        };
        let (s, b) = (h.next_seat(button), h.next_seat(h.next_seat(button)));
        h.put(s, sb, Kind::Post);
        h.put(b, bb, Kind::Post);
        h.current = h.street_in[b].max(h.street_in[s]);
        h.to_act = Some(h.next_seat(b));
        h.advance_from(h.next_seat(b));
        Ok(h)
    }

    pub fn n(&self) -> usize {
        self.stacks.len()
    }
    fn next_seat(&self, p: usize) -> usize {
        (p + 1) % self.n()
    }
    pub fn sb_seat(&self) -> usize {
        self.next_seat(self.button)
    }
    pub fn bb_seat(&self) -> usize {
        self.next_seat(self.sb_seat())
    }
    pub fn pot(&self) -> i64 {
        self.total_in.iter().sum()
    }
    pub fn in_hand(&self) -> Vec<usize> {
        (0..self.n()).filter(|&p| !self.folded[p]).collect()
    }
    fn can_act(&self, p: usize) -> bool {
        !self.folded[p] && self.stacks[p] > 0
    }
    pub fn board_shown(&self) -> &[Card] {
        &self.runout[..match self.street {
            Street::Preflop => 0,
            Street::Flop => 3,
            Street::Turn => 4,
            Street::River => 5,
        }]
    }
    pub fn finished(&self) -> bool {
        self.result.is_some()
    }

    fn put(&mut self, p: usize, chips: i64, kind: Kind) {
        let c = chips.min(self.stacks[p]);
        self.stacks[p] -= c;
        self.street_in[p] += c;
        self.total_in[p] += c;
        self.events.push(Event { seat: p, street: self.street, kind, add: c, to: self.street_in[p], allin: self.stacks[p] == 0 });
    }

    pub fn legal(&self) -> Option<Legal> {
        let p = self.to_act?;
        let call = (self.current - self.street_in[p]).min(self.stacks[p]);
        let max_to = self.street_in[p] + self.stacks[p];
        let others_can = (0..self.n()).any(|q| q != p && self.can_act(q));
        let can_raise = self.raise_open[p] && max_to > self.current && others_can;
        let min_to = if self.current == 0 { self.bb } else { self.current + self.last_raise };
        Some(Legal {
            fold: call > 0,
            check: call == 0,
            call,
            min_to: if can_raise { min_to.min(max_to) } else { 0 },
            max_to: if can_raise { max_to } else { 0 },
        })
    }

    /// Apply the action of the seat to act.
    pub fn act(&mut self, a: Act) -> Result<(), String> {
        let p = self.to_act.ok_or("hand is over")?;
        let l = self.legal().unwrap();
        match a {
            Act::Fold if l.fold => {
                self.folded[p] = true;
                self.events.push(Event { seat: p, street: self.street, kind: Kind::Fold, add: 0, to: self.street_in[p], allin: false });
            }
            Act::Fold => return Err("nothing to fold to: check".into()),
            Act::Check if l.check => self.events.push(Event { seat: p, street: self.street, kind: Kind::Check, add: 0, to: self.street_in[p], allin: false }),
            Act::Check => return Err(format!("cannot check facing {}", l.call)),
            Act::Call if l.call > 0 => self.put(p, l.call, Kind::Call),
            Act::Call => return Err("nothing to call: check".into()),
            Act::To(to) => {
                if l.max_to == 0 {
                    return Err("raising is closed here".into());
                }
                if to > l.max_to || (to < l.min_to && to != l.max_to) {
                    return Err(format!("bet/raise to {to}: legal {}..{}", l.min_to, l.max_to));
                }
                let kind = if self.current == 0 { Kind::Bet } else { Kind::Raise };
                let full = to - self.current >= self.last_raise;
                if full {
                    self.last_raise = to - self.current;
                }
                self.put(p, to - self.street_in[p], kind);
                self.current = to;
                for q in 0..self.n() {
                    if q != p && self.can_act(q) {
                        self.needs[q] = true;
                        if full {
                            self.raise_open[q] = true;
                        }
                    }
                }
            }
        }
        self.needs[p] = false;
        self.raise_open[p] = false;
        self.advance_from(self.next_seat(p));
        Ok(())
    }

    /// Find the next seat to act from `from`, closing streets and the hand as needed.
    fn advance_from(&mut self, from: usize) {
        let live = self.in_hand();
        if live.len() == 1 {
            return self.finish();
        }
        let n = self.n();
        if let Some(q) = (0..n).map(|i| (from + i) % n).find(|&q| self.can_act(q) && (self.needs[q] || self.street_in[q] < self.current)) {
            // a lone player who can still act and owes nothing does not act against all-ins
            let others = live.iter().filter(|&&x| x != q && self.stacks[x] > 0).count();
            if others > 0 || self.street_in[q] < self.current {
                self.to_act = Some(q);
                return;
            }
        }
        // street over
        if self.street == Street::River {
            return self.finish();
        }
        self.street = match self.street {
            Street::Preflop => Street::Flop,
            Street::Flop => Street::Turn,
            _ => Street::River,
        };
        self.street_in = vec![0; n];
        self.current = 0;
        self.last_raise = self.bb;
        for q in 0..n {
            self.needs[q] = self.can_act(q);
            self.raise_open[q] = self.can_act(q);
        }
        self.to_act = None;
        self.advance_from(self.next_seat(self.button));
    }

    fn finish(&mut self) {
        self.to_act = None;
        let n = self.n();
        let live = self.in_hand();
        let mut win = vec![0i64; n];
        if live.len() == 1 {
            win[live[0]] = self.pot();
        } else {
            self.street = Street::River;
            self.showdown = live.clone();
            let board = self.runout;
            let score: Vec<u16> = (0..n)
                .map(|p| {
                    let mut e = EvalHand::default();
                    for &c in board.iter().chain(&self.holes[p]) {
                        e = e.add_card(c);
                    }
                    e.eval7()
                })
                .collect();
            let mut levels: Vec<i64> = self.total_in.clone();
            levels.sort_unstable();
            levels.dedup();
            let mut prev = 0;
            for &lv in &levels {
                let layer: i64 = self.total_in.iter().map(|&t| t.min(lv) - t.min(prev)).sum();
                let elig: Vec<usize> = live.iter().copied().filter(|&p| self.total_in[p] >= lv).collect();
                prev = lv;
                if layer == 0 || elig.is_empty() {
                    continue;
                }
                let best = elig.iter().map(|&p| score[p]).max().unwrap();
                // odd chips go to the first winners left of the button
                let mut ws: Vec<usize> = elig.into_iter().filter(|&p| score[p] == best).collect();
                ws.sort_by_key(|&p| (p + n - self.button - 1) % n);
                let share = layer / ws.len() as i64;
                for (i, &p) in ws.iter().enumerate() {
                    win[p] += share + i64::from((i as i64) < layer % ws.len() as i64);
                }
            }
        }
        for (s, w) in self.stacks.iter_mut().zip(&win) {
            *s += w;
        }
        self.winners = (0..n).filter(|&p| win[p] > 0).map(|p| (p, win[p])).collect();
        self.result = Some((0..n).map(|p| win[p] - self.total_in[p]).collect());
    }

    /// The finished hand as PokerStars text (stakes in dollars, the big blind is $1 when bb = 100).
    pub fn to_pokerstars(&self, when: &str, table: &str, hero: usize) -> String {
        let d = |c: i64| {
            let s = format!("${}.{:02}", c / 100, c % 100);
            s.strip_suffix(".00").map(str::to_string).unwrap_or(s)
        };
        let cards = |cs: &[Card]| cs.iter().map(|&c| card_to_string(c)).collect::<Vec<_>>().join(" ");
        let n = self.n();
        let mut o = format!(
            "PokerStars Hand #{}:  Hold'em No Limit ({}/{} USD) - {when}\nTable '{table}' {n}-max Seat #{} is the button\n",
            self.id,
            d(self.sb),
            d(self.bb),
            self.button + 1
        );
        for p in 0..n {
            o += &format!("Seat {}: {} ({} in chips)\n", p + 1, self.names[p], d(self.start[p]));
        }
        let mut street = None;
        let mut street_in = vec![0i64; n];
        let mut current = 0;
        for e in &self.events {
            if street != Some(e.street) {
                if e.street > Street::Preflop {
                    street_in = vec![0; n];
                    current = 0;
                }
                o += &match e.street {
                    Street::Preflop => String::new(),
                    Street::Flop => format!("*** FLOP *** [{}]\n", cards(&self.runout[..3])),
                    Street::Turn => format!("*** TURN *** [{}] [{}]\n", cards(&self.runout[..3]), cards(&self.runout[3..4])),
                    Street::River => format!("*** RIVER *** [{}] [{}]\n", cards(&self.runout[..4]), cards(&self.runout[4..5])),
                };
                street = Some(e.street);
            }
            let name = &self.names[e.seat];
            let ai = if e.allin { " and is all-in" } else { "" };
            match e.kind {
                Kind::Post if e.seat == self.sb_seat() => o += &format!("{name}: posts small blind {}\n", d(e.add)),
                Kind::Post => {
                    o += &format!("{name}: posts big blind {}\n", d(e.add));
                    o += &format!("*** HOLE CARDS ***\nDealt to {} [{}]\n", self.names[hero], cards(&self.holes[hero]));
                }
                Kind::Fold => o += &format!("{name}: folds\n"),
                Kind::Check => o += &format!("{name}: checks\n"),
                Kind::Call => o += &format!("{name}: calls {}{ai}\n", d(e.add)),
                Kind::Bet => o += &format!("{name}: bets {}{ai}\n", d(e.add)),
                Kind::Raise => o += &format!("{name}: raises {} to {}{ai}\n", d(e.to - current), d(e.to)),
            }
            street_in[e.seat] = e.to;
            current = current.max(e.to);
        }
        // uncalled chips go back before the showdown
        let mut sorted: Vec<i64> = self.total_in.clone();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        let top = (0..n).max_by_key(|&p| self.total_in[p]).unwrap();
        let uncalled = sorted[0] - sorted.get(1).copied().unwrap_or(0);
        if uncalled > 0 {
            o += &format!("Uncalled bet ({}) returned to {}\n", d(uncalled), self.names[top]);
        }
        let board_len = if self.showdown.is_empty() { self.board_shown().len() } else { 5 };
        if !self.showdown.is_empty() {
            let shown = self.events.iter().filter(|e| e.kind != Kind::Fold).map(|e| e.street).max().unwrap_or(Street::Preflop);
            if shown < Street::Flop {
                o += &format!("*** FLOP *** [{}]\n", cards(&self.runout[..3]));
            }
            if shown < Street::Turn {
                o += &format!("*** TURN *** [{}] [{}]\n", cards(&self.runout[..3]), cards(&self.runout[3..4]));
            }
            if shown < Street::River {
                o += &format!("*** RIVER *** [{}] [{}]\n", cards(&self.runout[..4]), cards(&self.runout[4..5]));
            }
            o += "*** SHOW DOWN ***\n";
            for &p in &self.showdown {
                o += &format!("{}: shows [{}]\n", self.names[p], cards(&self.holes[p]));
            }
        }
        let pot = self.pot() - uncalled;
        for &(p, w) in &self.winners {
            let w = if p == top { w - uncalled } else { w };
            if w > 0 {
                o += &format!("{} collected {} from pot\n", self.names[p], d(w));
            }
        }
        o += &format!("*** SUMMARY ***\nTotal pot {} | Rake $0\n", d(pot));
        if board_len > 0 {
            o += &format!("Board [{}]\n", cards(&self.runout[..board_len]));
        }
        for p in 0..n {
            let won = self.winners.iter().find(|w| w.0 == p).map(|w| if p == top { w.1 - uncalled } else { w.1 }).filter(|&w| w > 0);
            let tail = match (self.showdown.contains(&p), won) {
                (true, Some(w)) => format!("showed [{}] and won ({})", cards(&self.holes[p]), d(w)),
                (true, None) => format!("showed [{}] and lost", cards(&self.holes[p])),
                (false, Some(w)) => format!("collected ({})", d(w)),
                (false, None) if self.folded[p] => "folded".to_string(),
                _ => "mucked".to_string(),
            };
            o += &format!("Seat {}: {} {tail}\n", p + 1, self.names[p]);
        }
        o
    }

    /// Card set of the board shown plus `p`'s hole cards (dead cards for equity sampling).
    fn dead(&self, p: usize) -> CardSet {
        self.board_shown().iter().chain(&self.holes[p]).fold(0, |m, &c| m | bit(c))
    }
}

// ---------------------------------------------------------------- views for the backend

/// One seat as the backend and the app see it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeatView {
    pub seat: usize,
    pub name: String,
    /// BTN, SB, BB, UTG, HJ, CO (more seats: UTG+1, UTG+2, LJ)
    pub position: String,
    pub start: i64,
    pub stack: i64,
    pub folded: bool,
    pub allin: bool,
    /// chips in on this street / over the hand
    pub street_in: i64,
    pub total_in: i64,
}

/// The public state of a hand (no hole cards): what a strategy lookup needs. Chips are integers,
/// `bb_chips` per big blind.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HandView {
    pub hand_id: u64,
    pub bb_chips: i64,
    pub sb_chips: i64,
    pub button: usize,
    pub street: Street,
    pub board: Vec<String>,
    pub pot: i64,
    /// the bet to match on this street (street total)
    pub current: i64,
    pub to_act: Option<usize>,
    pub legal: Option<Legal>,
    pub seats: Vec<SeatView>,
    pub events: Vec<Event>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Class {
    Preflop,
    HeadsUp,
    ThreeWay,
    Multi,
}

/// What the backend resolves before `decide`: the bot's combo (e.g. "AhKd", higher card first) and the
/// hand so far.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BotQuery {
    pub seat: usize,
    pub combo: String,
    pub class: Class,
    pub view: HandView,
}

impl Hand {
    /// Position names by seat.
    pub fn positions(&self) -> Vec<String> {
        let n = self.n();
        let mut out = vec![String::new(); n];
        out[self.button] = "BTN".into();
        out[self.sb_seat()] = "SB".into();
        out[self.bb_seat()] = "BB".into();
        let rest: Vec<usize> = (1..n).map(|i| (self.bb_seat() + i) % n).take_while(|&q| q != self.button).collect();
        let tail = ["UTG+1", "UTG+2", "LJ", "HJ", "CO"];
        for (i, &q) in rest.iter().enumerate() {
            out[q] = if i == 0 { "UTG".into() } else { tail[tail.len() - (rest.len() - i)].into() };
        }
        out
    }

    pub fn view(&self) -> HandView {
        let pos = self.positions();
        HandView {
            hand_id: self.id,
            bb_chips: self.bb,
            sb_chips: self.sb,
            button: self.button,
            street: self.street,
            board: self.board_shown().iter().map(|&c| card_to_string(c)).collect(),
            pot: self.pot(),
            current: self.current,
            to_act: self.to_act,
            legal: self.legal(),
            seats: (0..self.n())
                .map(|p| SeatView {
                    seat: p,
                    name: self.names[p].clone(),
                    position: pos[p].clone(),
                    start: self.start[p],
                    stack: self.stacks[p],
                    folded: self.folded[p],
                    allin: !self.folded[p] && self.stacks[p] == 0,
                    street_in: self.street_in[p],
                    total_in: self.total_in[p],
                })
                .collect(),
            events: self.events.clone(),
        }
    }

    /// The question for the backend when `seat` (a bot) is to act.
    pub fn bot_query(&self, seat: usize) -> BotQuery {
        let c = self.holes[seat];
        let (hi, lo) = if c[0] > c[1] { (c[0], c[1]) } else { (c[1], c[0]) };
        let class = match (self.street, self.in_hand().len()) {
            (Street::Preflop, _) => Class::Preflop,
            (_, 2) => Class::HeadsUp,
            (_, 3) => Class::ThreeWay,
            _ => Class::Multi,
        };
        BotQuery { seat, combo: format!("{}{}", card_to_string(hi), card_to_string(lo)), class, view: self.view() }
    }
}

// ---------------------------------------------------------------- bot policy

/// A strategy at the bot's node for its combo: actions in chips (`To` = street total) with probabilities.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NodeStrategy {
    pub actions: Vec<Act>,
    pub probs: Vec<f64>,
    /// where it came from ("chart", "library", "solve", ...), reported with the decision
    pub source: String,
}

/// Bot deviations for a "rec table"; all zero = near-GTO.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct BotStyle {
    /// share of unopened preflop raises turned into limps
    pub limp: f64,
    /// share of postflop bets made at the minimum
    pub min_bet: f64,
    /// open-raise size in big blinds (0: keep the strategy's size)
    pub open_bb: f64,
    /// share of folds facing a bet turned into calls
    pub call_wide: f64,
}

impl BotStyle {
    pub fn rec(rng: &mut Rng) -> BotStyle {
        BotStyle { limp: 0.3 + 0.4 * rng.f64(), min_bet: 0.2 + 0.3 * rng.f64(), open_bb: if rng.f64() < 0.5 { 5.0 } else { 0.0 }, call_wide: 0.2 + 0.3 * rng.f64() }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Decision {
    pub act: Act,
    /// the answer's source ("chart", "library", "solve"), "rule" for the engine's rules; "+rec" when a
    /// style changed it
    pub source: String,
}

/// Monte Carlo share of the pot `p` wins at showdown against the other live hands drawn at random
/// (their actual cards are unknown to the bot), `samples` deals.
pub fn equity(h: &Hand, p: usize, samples: usize, rng: &mut Rng) -> f64 {
    let opp = h.in_hand().len() - 1;
    let dead = h.dead(p);
    let mut deck: Vec<Card> = (0..52u8).filter(|&c| dead & bit(c) == 0).collect();
    let shown = h.board_shown().len();
    let mut won = 0.0;
    for _ in 0..samples {
        let need = 2 * opp + 5 - shown;
        for i in 0..need {
            let j = i + rng.below(deck.len() - i);
            deck.swap(i, j);
        }
        let board: Vec<Card> = h.board_shown().iter().copied().chain(deck[2 * opp..need].iter().copied()).collect();
        let base = board.iter().fold(EvalHand::default(), |e, &c| e.add_card(c));
        let me = base.add_card(h.holes[p][0]).add_card(h.holes[p][1]).eval7();
        let (mut best, mut ties) = (true, 1.0);
        for o in 0..opp {
            let s = base.add_card(deck[2 * o]).add_card(deck[2 * o + 1]).eval7();
            if s > me {
                best = false;
                break;
            }
            if s == me {
                ties += 1.0;
            }
        }
        if best {
            won += 1.0 / ties;
        }
    }
    won / samples as f64
}

/// Legal chips closest to `to` (all-in stays all-in; below the minimum goes to the minimum).
fn legalize(l: &Legal, to: i64) -> Act {
    if l.max_to == 0 {
        return if l.call > 0 { Act::Call } else { Act::Check };
    }
    Act::To(to.clamp(l.min_to, l.max_to))
}

/// Preflop hand classes (169) by strength: share of all combos that are stronger, plus half its own
/// (0 = aces). Strength = heads-up equity against a random hand, plus a little for suited and
/// connected hands (playability). Computed once, deterministic.
fn preflop_percentile(a: Card, b: Card) -> f64 {
    use std::sync::OnceLock;
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    let key = |hi: u8, lo: u8, suited: bool| (hi as usize * 13 + lo as usize) * 2 + suited as usize;
    let t = TABLE.get_or_init(|| {
        let mut rng = Rng(0x5eed);
        let mut classes = vec![];
        for hi in 0..13u8 {
            for lo in 0..=hi {
                for suited in [false, true] {
                    if hi == lo && suited {
                        continue;
                    }
                    let (c1, c2) = (make_card(hi, 0), make_card(lo, if suited { 0 } else { 1 }));
                    let dead = bit(c1) | bit(c2);
                    let deck: Vec<Card> = (0..52u8).filter(|&c| dead & bit(c) == 0).collect();
                    let mut d = deck.clone();
                    let mut won = 0.0;
                    let n = 3000;
                    for _ in 0..n {
                        for i in 0..7 {
                            let j = i + rng.below(d.len() - i);
                            d.swap(i, j);
                        }
                        let base = d[2..7].iter().fold(EvalHand::default(), |e, &c| e.add_card(c));
                        let (me, op) = (base.add_card(c1).add_card(c2).eval7(), base.add_card(d[0]).add_card(d[1]).eval7());
                        won += if me > op { 1.0 } else if me == op { 0.5 } else { 0.0 };
                    }
                    let gap = hi - lo;
                    let bonus = if suited { 0.02 } else { 0.0 } + if hi != lo && gap <= 2 { 0.01 * (3 - gap) as f64 / 3.0 } else { 0.0 };
                    let combos = if hi == lo { 6.0 } else if suited { 4.0 } else { 12.0 };
                    classes.push((won / n as f64 + bonus, combos, key(hi, lo, suited)));
                }
            }
        }
        classes.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut out = vec![1.0; 13 * 13 * 2];
        let mut above = 0.0;
        for (_, c, k) in classes {
            out[k] = (above + c / 2.0) / 1326.0;
            above += c;
        }
        out
    });
    let (hi, lo) = if rank(a) >= rank(b) { (a, b) } else { (b, a) };
    let suited = suit(hi) == suit(lo) && rank(hi) != rank(lo);
    t[key(rank(hi), rank(lo), suited)]
}

/// Share of hands a position opens first in (approximate 100bb 6-max values).
fn open_share(pos: &str) -> f64 {
    match pos {
        "UTG" => 0.15,
        "UTG+1" | "UTG+2" | "LJ" => 0.17,
        "HJ" => 0.20,
        "CO" => 0.27,
        "BTN" => 0.45,
        "SB" => 0.40,
        _ => 0.0,
    }
}

/// The preflop rule (every node the chart lacks: SB opens, blind defence, limps, squeezes, 4-bets):
/// position-aware thresholds on the hand's strength percentile. Approximate, not a solve.
pub fn preflop_rule(h: &Hand, p: usize) -> Act {
    let l = h.legal().unwrap();
    let pos = h.positions();
    let pct = preflop_percentile(h.holes[p][0], h.holes[p][1]);
    let bb = h.bb;
    let vol: Vec<&Event> = h.events.iter().filter(|e| e.kind != Kind::Post).collect();
    let raises: Vec<&Event> = vol.iter().copied().filter(|e| e.kind == Kind::Raise).collect();
    let limpers = vol.iter().take_while(|e| e.kind != Kind::Raise).filter(|e| e.kind == Kind::Call).count();
    let me_raised = raises.iter().any(|e| e.seat == p);
    let blind = p == h.sb_seat() || p == h.bb_seat();
    let to_bb = |x: f64| legalize(&l, (x * bb as f64).round() as i64);
    let fold_or_check = if l.check { Act::Check } else { Act::Fold };
    match raises.len() {
        0 if limpers == 0 => {
            let open = open_share(&pos[p]);
            if pct < open {
                to_bb(if p == h.sb_seat() { 3.0 } else { 2.5 })
            } else {
                fold_or_check
            }
        }
        0 => {
            // limped pot: isolate with strong hands, check the option, overlimp pairs and suited hands
            let open = open_share(&pos[p]).max(0.25);
            if pct < open * 0.5 {
                to_bb(3.0 + limpers as f64 + if blind { 1.0 } else { 0.0 })
            } else if l.check {
                Act::Check
            } else if pct < open && (rank(h.holes[p][0]) == rank(h.holes[p][1]) || suit(h.holes[p][0]) == suit(h.holes[p][1])) || (p == h.sb_seat() && pct < 0.5) {
                Act::Call
            } else {
                Act::Fold
            }
        }
        1 => {
            let opener = raises[0].seat;
            let callers = vol.iter().skip_while(|e| e.kind != Kind::Raise).filter(|e| e.kind == Kind::Call).count();
            let size_bb = raises[0].to as f64 / bb as f64;
            let open = open_share(&pos[opener]).max(0.12);
            let mut three = open * 0.22 * if callers > 0 { 0.7 } else { 1.0 };
            let mut call = if p == h.bb_seat() {
                (0.9 * open + 0.15).min(0.6)
            } else if p == h.sb_seat() {
                three * 0.5
            } else {
                open * 0.45
            };
            // bigger opens (rec 5x) get called less
            call *= (3.0 / size_bb).min(1.0);
            three = three.max(0.025);
            if pct < three {
                let mult = if blind { 4.0 } else { 3.0 };
                to_bb(size_bb * mult + callers as f64 * size_bb)
            } else if pct < three + call {
                Act::Call
            } else {
                fold_or_check
            }
        }
        2 => {
            let last = raises[1].to as f64 / bb as f64;
            if pct < 0.025 {
                to_bb(last * 2.3)
            } else if (me_raised && pct < open_share(&pos[p]).max(0.12) * 0.3) || pct < 0.03 {
                Act::Call
            } else {
                fold_or_check
            }
        }
        _ => {
            if pct < 0.015 {
                legalize(&l, l.max_to)
            } else if pct < 0.025 {
                Act::Call
            } else {
                fold_or_check
            }
        }
    }
}

/// The engine's rule for the seat to act: `preflop_rule` preflop, else pot odds against Monte Carlo
/// equity, value bets and raises with strong hands, a few small bluffs heads-up. Used for 4+ way
/// pots, 3-way turn/river and whenever the backend has no answer.
pub fn rule(h: &Hand, rng: &mut Rng) -> Act {
    let p = h.to_act.expect("someone to act");
    if h.street == Street::Preflop {
        return preflop_rule(h, p);
    }
    let l = h.legal().unwrap();
    let opp = (h.in_hand().len() - 1) as f64;
    let eq = equity(h, p, 300, rng);
    // equity a fair share would give: 1/(opponents+1); strength is equity relative to it
    let strength = eq * (opp + 1.0);
    let pot = h.pot();
    if l.call > 0 {
        let need = l.call as f64 / (pot + l.call) as f64;
        if strength > 1.9 && l.max_to > 0 {
            return legalize(&l, h.current * 2 + pot / 2);
        }
        return if eq > need { Act::Call } else { Act::Fold };
    }
    if l.max_to > 0 {
        let bet = |f: f64| (h.street_in[p] as f64 + f * pot as f64).round() as i64;
        if strength > 1.6 {
            return legalize(&l, bet(0.66));
        }
        if strength > 1.25 && rng.f64() < 0.5 {
            return legalize(&l, bet(0.33));
        }
        if opp <= 1.0 && strength < 0.6 && rng.f64() < 0.15 {
            return legalize(&l, bet(0.5));
        }
    }
    Act::Check
}

/// The bot's action: `answer` (the backend's node strategy for `seat`, from `bot_query`) sampled with
/// sizes made legal, or the engine's `rule` when there is none; then the style's deviations.
pub fn decide(h: &Hand, seat: usize, answer: Option<NodeStrategy>, rng: &mut Rng, style: &BotStyle) -> Decision {
    assert_eq!(h.to_act, Some(seat), "decide for the seat to act");
    let l = h.legal().unwrap();
    let (mut act, mut source) = match answer.filter(|s| !s.actions.is_empty() && s.actions.len() == s.probs.len() && s.probs.iter().any(|&x| x.is_finite() && x > 0.0)) {
        Some(s) => {
            let w = |x: f64| if x.is_finite() && x > 0.0 { x } else { 0.0 };
            let total: f64 = s.probs.iter().map(|&x| w(x)).sum();
            let mut u = rng.f64() * total;
            let i = s.probs.iter().position(|&x| {
                u -= w(x);
                u < 0.0
            });
            let a = match s.actions[i.unwrap_or(s.actions.len() - 1)] {
                Act::To(t) => legalize(&l, t),
                Act::Fold if !l.fold => Act::Check,
                Act::Check if !l.check => Act::Fold,
                Act::Call if l.call == 0 => Act::Check,
                x => x,
            };
            (a, s.source)
        }
        None => (rule(h, rng), "rule".to_string()),
    };
    let unopened = h.street == Street::Preflop && !h.events.iter().any(|e| e.kind == Kind::Raise || e.kind == Kind::Call);
    let before = act;
    match act {
        Act::To(_) if unopened && l.call > 0 && rng.f64() < style.limp => act = Act::Call,
        Act::To(_) if unopened && style.open_bb > 0.0 => act = legalize(&l, (style.open_bb * h.bb as f64).round() as i64),
        Act::To(_) if h.street > Street::Preflop && h.current == 0 && rng.f64() < style.min_bet => act = legalize(&l, l.min_to),
        Act::Fold if rng.f64() < style.call_wide => act = Act::Call,
        _ => {}
    }
    if act != before {
        source += "+rec";
    }
    Decision { act, source }
}

/// Hero's bet/raise-to snapped to the nearest tree size (`sizes`: street totals the tree allows here),
/// compared as raise size over the pot on a log scale; all-in stays all-in. Returns the snapped total
/// and whether the original was off-tree (more than 20% away from every tree size).
pub fn snap(h: &Hand, to: i64, sizes: &[i64]) -> (i64, bool) {
    let l = match h.legal() {
        Some(l) if l.max_to > 0 => l,
        _ => return (to, false),
    };
    if to >= l.max_to || sizes.is_empty() {
        return (to.min(l.max_to), false);
    }
    let pot = (h.pot() + (h.current - h.street_in[h.to_act.unwrap()])) as f64;
    let frac = |t: i64| ((t - h.current).max(1) as f64 / pot).ln();
    let x = frac(to);
    let best = *sizes.iter().min_by(|a, b| (frac(**a) - x).abs().total_cmp(&(frac(**b) - x).abs())).unwrap();
    let off = (frac(best) - x).abs() > 1.2f64.ln();
    (best.clamp(l.min_to, l.max_to), off)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(stacks: &[i64], seed: u64) -> Hand {
        let names = (0..stacks.len()).map(|i| if i == 0 { "Hero".to_string() } else { format!("Bot{}", i + 1) }).collect();
        Hand::new(seed, names, stacks.to_vec(), 0, 50, 100, &mut Rng(seed)).unwrap()
    }

    #[test]
    fn blinds_order_and_min_raises() {
        let mut h = table(&[10000; 6], 1);
        assert_eq!((h.sb_seat(), h.bb_seat(), h.to_act), (1, 2, Some(3)));
        assert_eq!(h.legal().unwrap(), Legal { fold: true, check: false, call: 100, min_to: 200, max_to: 10000 });
        assert!(h.act(Act::To(150)).is_err());
        h.act(Act::To(250)).unwrap(); // UTG opens 2.5
        let l = h.legal().unwrap();
        assert_eq!((l.call, l.min_to), (250, 400));
        h.act(Act::Fold).unwrap();
        h.act(Act::To(800)).unwrap(); // seat 5 3-bets to 8
        assert_eq!(h.legal().unwrap().min_to, 1350);
        for _ in 0..3 {
            h.act(Act::Fold).unwrap(); // seat 0 (button), SB, BB
        }
        h.act(Act::Call).unwrap();
        assert_eq!(h.street, Street::Flop);
        assert_eq!(h.pot(), 50 + 100 + 800 + 800);
    }

    #[test]
    fn big_blind_gets_its_option_and_streets_close() {
        let mut h = table(&[10000; 3], 2);
        // 3 seats: button 0 acts first preflop
        assert_eq!(h.to_act, Some(0));
        h.act(Act::Call).unwrap();
        h.act(Act::Call).unwrap();
        assert_eq!((h.to_act, h.legal().unwrap().check), (Some(2), true));
        h.act(Act::Check).unwrap();
        assert_eq!((h.street, h.to_act), (Street::Flop, Some(1)));
        for _ in 0..3 {
            h.act(Act::Check).unwrap();
        }
        assert_eq!(h.street, Street::Turn);
        h.act(Act::To(100)).unwrap();
        h.act(Act::Fold).unwrap();
        h.act(Act::Fold).unwrap();
        assert!(h.finished());
        let r = h.result.clone().unwrap();
        assert_eq!(r.iter().sum::<i64>(), 0);
        assert_eq!(r[1], 200, "{r:?}");
    }

    #[test]
    fn incomplete_allin_raise_does_not_reopen() {
        // seat 1 (SB) short: 300 chips
        let mut h = table(&[10000, 300, 10000, 10000], 3);
        h.act(Act::To(250)).unwrap(); // seat 3 opens
        h.act(Act::Fold).unwrap(); // seat 0
        h.act(Act::To(300)).unwrap(); // SB all-in for 300 total: +50 only, not a full raise
        h.act(Act::Call).unwrap(); // BB calls 300
        // the opener already acted at 250 and faces an incomplete raise: call or fold only
        assert_eq!(h.to_act, Some(3));
        let l = h.legal().unwrap();
        assert_eq!((l.call, l.max_to), (50, 0));
        h.act(Act::Call).unwrap();
        assert_eq!(h.street, Street::Flop);
    }

    #[test]
    fn side_pots_and_chip_conservation() {
        for seed in 0..300 {
            let mut rng = Rng(seed);
            let stacks: Vec<i64> = (0..6).map(|_| 300 + rng.below(20000) as i64).collect();
            let mut h = Hand::new(seed, (0..6).map(|i| format!("P{i}")).collect(), stacks.clone(), (seed % 6) as usize, 50, 100, &mut rng).unwrap();
            while !h.finished() {
                let l = h.legal().unwrap();
                let a = match rng.below(5) {
                    0 if l.fold => Act::Fold,
                    1 | 2 if l.max_to > 0 => Act::To(if rng.below(3) == 0 { l.max_to } else { (l.min_to + rng.below(400) as i64).min(l.max_to) }),
                    _ if l.call > 0 => Act::Call,
                    _ => Act::Check,
                };
                h.act(a).unwrap();
            }
            let r = h.result.as_ref().unwrap();
            assert_eq!(r.iter().sum::<i64>(), 0, "seed {seed}");
            assert!((0..6).all(|p| h.stacks[p] == stacks[p] + r[p] && h.stacks[p] >= 0), "seed {seed}");
            // nobody wins more than (players matched) x their own contribution
            for &(p, w) in &h.winners {
                let cap: i64 = h.total_in.iter().map(|&t| t.min(h.total_in[p])).sum();
                assert!(w <= cap, "seed {seed}: {p} won {w} > {cap}");
            }
            let text = h.to_pokerstars("2026/12/04 22:00:00 ET", "Metis practice", 0);
            assert!(text.starts_with("PokerStars Hand #") && text.contains("*** SUMMARY ***"), "{text}");
        }
    }

    #[test]
    fn pokerstars_text_reads_like_the_site() {
        let mut h = table(&[10000; 6], 7);
        h.act(Act::To(250)).unwrap(); // seat 3
        h.act(Act::Fold).unwrap();
        h.act(Act::Fold).unwrap();
        h.act(Act::Call).unwrap(); // hero on the button
        h.act(Act::Fold).unwrap();
        h.act(Act::Call).unwrap(); // BB
        h.act(Act::Check).unwrap();
        h.act(Act::To(300)).unwrap();
        h.act(Act::Fold).unwrap();
        h.act(Act::Fold).unwrap();
        let t = h.to_pokerstars("2026/12/04 22:00:00 ET", "Metis practice", 0);
        assert!(t.contains("Hold'em No Limit ($0.50/$1 USD)"), "{t}");
        assert!(t.contains("Table 'Metis practice' 6-max Seat #1 is the button"));
        assert!(t.contains("Bot4: raises $1.50 to $2.50"), "{t}");
        assert!(t.contains("Hero: calls $2.50"));
        assert!(t.contains("Bot4: bets $3"), "{t}");
        assert!(t.contains("Uncalled bet ($3) returned to Bot4"), "{t}");
        assert!(t.contains("Bot4 collected $8 from pot"), "{t}");
        assert!(t.contains("Seat 4: Bot4 collected ($8)") && t.contains("Seat 1: Hero folded"), "{t}");
        assert!(t.contains("Total pot $8 | Rake $0"));
    }

    #[test]
    fn bots_play_whole_hands_and_follow_answers() {
        let mut rng = Rng(11);
        let h = table(&[10000; 6], 11);
        let jam = NodeStrategy { actions: vec![Act::To(20000)], probs: vec![1.0], source: "test".into() };
        let d = decide(&h, 3, Some(jam), &mut rng, &BotStyle::default());
        assert_eq!((d.act, d.source.as_str()), (Act::To(10000), "test"));
        let mut shows = 0;
        for seed in 0..60 {
            let mut h = table(&[10000; 6], seed);
            let mut rng = Rng(seed);
            let style = if seed % 2 == 0 { BotStyle::default() } else { BotStyle::rec(&mut rng) };
            while !h.finished() {
                let q = h.bot_query(h.to_act.unwrap());
                assert_eq!(q.class == Class::Preflop, h.street == Street::Preflop);
                let d = decide(&h, q.seat, None, &mut rng, &style);
                h.act(d.act).unwrap();
            }
            shows += usize::from(!h.showdown.is_empty());
            assert_eq!(h.result.as_ref().unwrap().iter().sum::<i64>(), 0);
        }
        assert!(shows > 2 && shows < 50, "{shows} showdowns in 60 hands");
        // rec style: unopened raises become limps when limp = 1
        let mut h = table(&[10000; 6], 5);
        let raise = NodeStrategy { actions: vec![Act::To(250)], probs: vec![1.0], source: "chart".into() };
        let d = decide(&h, 3, Some(raise), &mut rng, &BotStyle { limp: 1.0, ..Default::default() });
        assert_eq!((d.act, d.source.as_str()), (Act::Call, "chart+rec"));
        h.act(Act::To(250)).unwrap();
        // snapping: pot 650 once the open is called, candidate raises to 750 / 1100 / all-in
        assert_eq!(snap(&h, 800, &[750, 1100, 10000]), (750, false));
        assert_eq!(snap(&h, 2500, &[750, 1100]), (1100, true));
    }

    #[test]
    fn views_positions_and_serde() {
        let mut h = table(&[10000; 6], 9);
        assert_eq!(h.positions(), ["BTN", "SB", "BB", "UTG", "HJ", "CO"]);
        let t = table(&[10000; 9], 9);
        assert_eq!(t.positions(), ["BTN", "SB", "BB", "UTG", "UTG+1", "UTG+2", "LJ", "HJ", "CO"]);
        assert_eq!(table(&[10000; 3], 9).positions(), ["BTN", "SB", "BB"]);
        h.act(Act::To(250)).unwrap();
        let q = h.bot_query(4);
        assert_eq!((q.class, q.combo.len(), q.view.seats[3].street_in, q.view.bb_chips), (Class::Preflop, 4, 250, 100));
        let j = serde_json::to_string(&h).unwrap();
        assert!(j.contains("\"kind\":\"post\"") && j.contains("\"kind\":\"raise\""), "{j}");
        let mut back: Hand = serde_json::from_str(&j).unwrap();
        back.act(Act::Call).unwrap();
        h.act(Act::Call).unwrap();
        assert_eq!(serde_json::to_string(&back).unwrap(), serde_json::to_string(&h).unwrap());
        let v = serde_json::to_value(h.bot_query(5)).unwrap();
        assert_eq!(v["class"], "preflop");
        assert!(v["view"].get("holes").is_none() && !v.to_string().contains("runout"));
    }

    #[test]
    fn preflop_rule_frequencies() {
        // over many deals: how often each spot plays
        let mut stats = std::collections::HashMap::new();
        for seed in 0..3000u64 {
            let mut h = table(&[10000; 6], seed);
            // folds to the acting position, which plays by the rule
            let target = ["UTG", "CO", "BTN", "SB"][(seed % 4) as usize];
            let pos = h.positions();
            while pos[h.to_act.unwrap()] != target {
                h.act(Act::Fold).unwrap();
            }
            let a = preflop_rule(&h, h.to_act.unwrap());
            let e = stats.entry(target).or_insert((0, 0));
            e.0 += 1;
            e.1 += usize::from(matches!(a, Act::To(_)));
            // BB vs that open: defend share
            if let Act::To(_) = a {
                h.act(a).unwrap();
                while h.to_act != Some(h.bb_seat()) {
                    h.act(Act::Fold).unwrap();
                }
                let d = preflop_rule(&h, h.bb_seat());
                let e = stats.entry(if target == "BTN" { "BBvBTN" } else { "BBvOther" }).or_insert((0, 0));
                e.0 += 1;
                e.1 += usize::from(d != Act::Fold);
            }
        }
        let f = |k: &str| stats[k].1 as f64 / stats[k].0 as f64;
        assert!((0.11..0.20).contains(&f("UTG")), "UTG open {}", f("UTG"));
        assert!((0.38..0.52).contains(&f("BTN")), "BTN open {}", f("BTN"));
        assert!((0.33..0.47).contains(&f("SB")), "SB open {}", f("SB"));
        assert!((0.45..0.70).contains(&f("BBvBTN")), "BB defend vs BTN {}", f("BBvBTN"));
        assert!(f("BBvOther") < f("BBvBTN"));
        // AA always raises, 72o folds UTG
        let mut h = table(&[10000; 6], 1);
        h.holes[3] = [make_card(12, 0), make_card(12, 1)];
        assert!(matches!(preflop_rule(&h, 3), Act::To(250)));
        h.holes[3] = [make_card(5, 0), make_card(0, 1)];
        assert_eq!(preflop_rule(&h, 3), Act::Fold);
    }

    #[test]
    fn equity_is_sane() {
        let mut rng = Rng(3);
        let mut h = table(&[10000; 3], 3);
        h.holes[0] = [make_card(12, 0), make_card(12, 1)]; // AA
        let e = equity(&h, 0, 2000, &mut rng);
        assert!((0.60..0.80).contains(&e), "AA vs 2 random: {e}");
        h.holes[0] = [make_card(0, 0), make_card(5, 1)]; // 72o
        let e = equity(&h, 0, 2000, &mut rng);
        assert!(e < 0.30, "72o vs 2 random: {e}");
    }
}
