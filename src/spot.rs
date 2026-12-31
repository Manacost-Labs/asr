//! Turns the two GigaAM heads into text and finds known phrases in the acoustic output.
//!
//! A phrase is accepted by its *regret*: how much less likely its letters are than the best
//! unconstrained letters over the same frames. Every phrase has a regret budget. Nothing is
//! replaced by similarity of the written words alone.
use crate::giga::{E2E, E2E_BLANK, HOP, Heads, RAW, RAW_BLANK};
use crate::beam::{self, Weights};
use std::collections::HashMap;

const NONE: u32 = u32::MAX;
pub const SPACE: usize = 0;
const SOFT: usize = 56;
/// Letters that the model misses most often.
const LOST: &str = "йтлхнрвгэуы";
/// Latin columns of the raw head, apostrophe included.
pub const LATIN: std::ops::Range<usize> = 1..28;
const FAR: f32 = 1e9;

/// Regret budgets in nats, by phrase tier: curated and personal phrases, invented names,
/// names made of dictionary words.
#[derive(Clone, Copy, Debug)]
pub struct Limits { pub base: [f32; 5], pub letter: [f32; 5], pub top: [f32; 5], pub single: f32, pub strange: [f32; 5], pub vowel: f32, pub voice: f32, pub skip: f32, pub lost: f32, pub double: f32, pub gap: f32, pub free: [f32; 5], pub declined: f32, pub real: f32, pub word: [f32; 2], pub words: Weights }

impl Default for Limits {
    fn default() -> Self {
        // Chosen on one half of the evaluation phrases, checked on the other and on a blind set.
        Self {
            base: [1.0, 0.2, 0.0, 1.5, 3.0], letter: [1.1, 1.3, 0.6, 1.5, 1.0], top: [22.0, 22.0, 7.0, 22.0, 12.0], free: [3.5, 5.0, 5.0, 4.0, 5.0],
            strange: [2.3, 3.0, 1.0, 3.0, 3.0], single: 0.0, declined: 2.0,
            vowel: 0.8, voice: 5.0, skip: 2.5, lost: 4.5, double: 1.5, gap: 1.0, real: 1.0, word: [4.0, 1.4], words: Weights { known: 4.2, common: 0.7, unknown: 5.0, letter: 5.0, width: 8 },
        }
    }
}

/// Costs of one frame.
pub type Row = [f32; RAW_BLANK + 1];

struct Node { token: u8, first: u32, count: u32, phrase: u32, cap: f32 }
struct Phrase { text: String, letters: String, budget: f32, strange: f32, plain: bool, curated: bool }

pub struct Lexicon { nodes: Vec<Node>, depth: Vec<u8>, phrases: Vec<Phrase>, limits: Limits, pub accepted: usize, pub cyrillic: bool }

#[derive(Clone, Debug)]
pub struct Piece { pub text: String, pub from: usize, pub to: usize }

struct Unit { text: String, from: usize, to: usize, known: bool }

pub fn letters(text: &str) -> Option<String> {
    let mut out = String::new();
    for c in text.chars().flat_map(char::to_lowercase) {
        match c {
            'ё' => out.push('е'),
            'а'..='я' | 'a'..='z' => out.push(c),
            '0'..='9' => return None,
            ' ' | '-' | '–' | '—' | '/' if !out.is_empty() && !out.ends_with(' ') => out.push(' '),
            _ => {}
        }
    }
    let out = out.trim_end().to_string();
    (out.chars().count() >= 3).then_some(out)
}

/// Ordinary Russian words with their frequency, see tools/build_forms.py.
static WORDS: &[u8] = include_bytes!("../data/words_ru.bin");
/// Pairs of words that players say together more often than the second word alone. For every first word: its number
/// less the previous one, how many follow, then the number of the second word less the previous one and its frequency.
static PAIRS: &[u8] = include_bytes!("../data/pairs_ru.bin");
pub struct Words { nodes: Vec<Node>, pairs: HashMap<(u32, u32), u8, Fast> }

impl Words {
    pub fn get() -> &'static Self {
        static READY: std::sync::OnceLock<Words> = std::sync::OnceLock::new();
        READY.get_or_init(|| {
            let mut entries: Vec<(Vec<u8>, u32)> = Vec::new();
            let mut word: Vec<u8> = Vec::new();
            let first = token('а');
            let mut at = 0;
            while at < WORDS.len() {
                word.truncate(WORDS[at] as usize);
                at += 1;
                while WORDS[at] < 128 { word.push(WORDS[at] - 1); at += 1; }
                entries.push((word.iter().map(|l| l + first).collect(), WORDS[at] as u32 - 128));
                at += 1;
            }
            // Numbers are places in the sorted file. The letters of the head follow the alphabet too.
            let nodes = trie(&entries, |_| 0.0);
            let mut at = 0;
            let mut number = || {
                let (mut n, mut shift) = (0u32, 0);
                loop {
                    let b = PAIRS[at];
                    at += 1;
                    n |= ((b & 127) as u32) << shift;
                    shift += 7;
                    if b < 128 { return n; }
                }
            };
            let mut words = Self { nodes, pairs: HashMap::default() };
            let mut first = 0;
            for _ in 0..number() {
                first += number();
                let a = words.node(&entries[first as usize].0);
                let mut second = 0;
                for _ in 0..number() {
                    second += number();
                    let b = words.node(&entries[second as usize].0);
                    words.pairs.insert((a, b), number() as u8);
                }
            }
            words
        })
    }

    /// The node of a whole word, 0 when there is none.
    fn node(&self, word: &[u8]) -> u32 {
        word.iter().try_fold(0, |n, &k| self.step(n, k)).filter(|&n| self.frequency(n).is_some()).unwrap_or(0)
    }

    /// Like `frequency`, for the word after another one. Zero when the pair is not known.
    pub fn after(&self, first: u32, second: u32) -> f32 {
        self.pairs.get(&(first, second)).map_or(0.0, |&f| f as f32 / 10.0)
    }

    pub fn step(&self, node: u32, token: u8) -> Option<u32> {
        children(&self.nodes, node).find(|&i| self.nodes[i as usize].token == token)
    }

    /// Decimal orders above the rarest words, nothing for a part of a word.
    pub fn frequency(&self, node: u32) -> Option<f32> {
        let n = self.nodes[node as usize].phrase;
        (n != NONE).then_some(n as f32 / 10.0)
    }
}

fn ordinary(word: &str) -> bool {
    let letters: Option<Vec<u8>> = word.chars().map(|c| RAW.iter().position(|&r| r == c).map(|k| k as u8)).collect();
    letters.is_some_and(|l| Words::get().node(&l) != 0)
}

/// Breadth first, so that the children of a node are adjacent. `entries` are sorted.
fn trie(entries: &[(Vec<u8>, u32)], limit: impl Fn(u32) -> f32) -> Vec<Node> {
    let mut nodes = vec![Node { token: SPACE as u8, first: 0, count: 0, phrase: NONE, cap: 0.0 }];
    let mut queue = std::collections::VecDeque::from([(0usize, 0..entries.len(), 0usize)]);
    while let Some((node, range, depth)) = queue.pop_front() {
        let mut at = range.start;
        if at < range.end && entries[at].0.len() == depth { nodes[node].phrase = entries[at].1; at += 1; }
        nodes[node].first = nodes.len() as u32;
        while at < range.end {
            let next = entries[at].0[depth];
            let end = at + entries[at..range.end].partition_point(|s| s.0[depth] == next);
            queue.push_back((nodes.len(), at..end, depth + 1));
            nodes.push(Node { token: next, first: 0, count: 0, phrase: NONE, cap: 0.0 });
            nodes[node].count += 1;
            at = end;
        }
    }
    for i in (0..nodes.len()).rev() {
        let own = if nodes[i].phrase == NONE { 0.0 } else { limit(nodes[i].phrase) };
        let (a, b) = (nodes[i].first as usize, nodes[i].count as usize);
        nodes[i].cap = nodes[a..a + b].iter().fold(own, |m, n| m.max(n.cap));
    }
    nodes
}

fn token(c: char) -> u8 { RAW.iter().position(|&r| r == c).expect("letters() keeps known characters") as u8 }

impl Lexicon {
    /// One phrase per line. A leading tab marks a card name, two tabs mark a name of common words,
    /// three and four are the same for the current game. A trailing tab marks a declined form.
    pub fn new(hints: &str, limits: Limits) -> Self {
        let mut entries: HashMap<Vec<u8>, u32> = HashMap::new();
        let mut phrases = Vec::new();
        let mut cyrillic = false;
        let mut accepted = 0;
        for line in hints.lines().filter(|l| !l.trim().is_empty()) {
            let tier = line.bytes().take_while(|&b| b == b'\t').count().min(4);
            cyrillic |= tier > 0;
            accepted += 1;
            // An abbreviation comes with its sound: «ОТК=отэка».
            let (text, sound) = line.trim().split_once('=').unwrap_or((line.trim(), line.trim()));
            let Some(plain) = letters(sound) else { continue };
            let sequence: Vec<u8> = plain.chars().map(token).collect();
            // «Нееет» would otherwise sound like every «нет».
            if sequence.windows(3).any(|w| w[0] == w[1] && w[1] == w[2]) { continue; }
            // Short words are easy to hear anywhere. The first letters earn nothing.
            let n = (sequence.len() as f32 - limits.free[tier]).max(0.0);
            let common = tier == 2 || tier == 4;
            let budget = if common && !plain.contains(' ') { limits.single }
                else { (limits.base[tier] + limits.letter[tier] * n).min(limits.top[tier]) } - if line.ends_with('\t') { limits.declined } else { 0.0 };
            let strange = if budget <= limits.single { 0.0 } else { limits.strange[tier] };
            entries.entry(sequence).or_insert_with(|| {
                phrases.push(Phrase { text: text.to_string(), letters: plain, plain: common, curated: tier == 0, budget, strange });
                phrases.len() as u32 - 1
            });
        }
        let mut sorted: Vec<_> = entries.into_iter().collect();
        sorted.sort();
        let nodes = trie(&sorted, |p| { let p: &Phrase = &phrases[p as usize]; p.budget + p.strange });
        // Letters since the last space.
        let mut depth = vec![0u8; nodes.len()];
        for i in 0..nodes.len() {
            for child in children(&nodes, i as u32) {
                depth[child as usize] = if nodes[child as usize].token as usize == SPACE { 0 } else { depth[i].saturating_add(1) };
            }
        }
        Self { nodes, depth, phrases, limits, accepted, cyrillic }
    }

    /// The regret of a phrase must not gather in one word: every «Хрономальная ...» would fit any short word.
    fn clear(&self, node: u32, word: f32) -> bool {
        word <= self.limits.word[0] + self.limits.word[1] * self.depth[node as usize] as f32
    }

    fn limit(&self, phrase: u32) -> f32 {
        let p = &self.phrases[phrase as usize];
        p.budget + p.strange
    }

    fn children(&self, node: u32) -> std::ops::Range<u32> {
        children(&self.nodes, node)
    }

    /// Cost of every raw column per frame against the best allowed one, before confusions.
    fn costs(&self, heads: &Heads) -> Vec<Row> {
        heads.raw.chunks_exact(RAW_BLANK + 1).map(|row| {
            let best = row.iter().enumerate().filter(|(i, _)| !self.cyrillic || !LATIN.contains(i))
                .fold(f32::MIN, |m, (_, &v)| m.max(v));
            std::array::from_fn(|i| (best - row[i]).max(0.0))
        }).collect()
    }

    /// Non-overlapping phrases `(phrase, space before, space after)` with the largest total margin.
    fn find(&self, costs: &[Row], chars: &[(char, usize)]) -> Vec<(u32, usize, usize)> {
        if self.phrases.is_empty() { return Vec::new(); }
        let sounds = confusions(self.limits);
        // State: node * 2 + (last frame was blank). Value: regret, frame + 1 of the space before, regret before the last word.
        let mut now: HashMap<u32, (f32, u32, f32), Fast> = HashMap::default();
        let mut next: HashMap<u32, (f32, u32, f32), Fast> = HashMap::default();
        let mut found: HashMap<(u32, u32), (f32, u32), Fast> = HashMap::default();
        now.insert(1, (0.0, 0, 0.0));
        let mut fresh = Vec::new();
        for (t, cost) in costs.iter().enumerate() {
            let mut soft = *cost;
            for &(a, b, c) in &sounds { soft[a] = soft[a].min(cost[b] + c); }
            // A stray space or soft sign inside a name.
            soft[RAW_BLANK] = cost[RAW_BLANK].min(cost[SPACE] + self.limits.gap).min(cost[SOFT] + self.limits.skip);
            next.clear();
            fresh.clear();
            let mut relax = |next: &mut HashMap<u32, (f32, u32, f32), Fast>, state: u32, value: (f32, u32, f32)| {
                let node = state / 2;
                if node != 0 && value.0 > self.nodes[node as usize].cap { return; }
                let old = next.entry(state).or_insert((FAR, 0, 0.0));
                if value.0 < old.0 { *old = value; fresh.push(state); }
            };
            for (&state, &(score, from, word)) in &now {
                let node = state / 2;
                let blank = state & 1 == 1;
                let own = &self.nodes[node as usize];
                let clear = self.clear(node, score - word);
                if own.phrase != NONE && clear {
                    let total = score + cost[SPACE];
                    if total < self.limit(own.phrase) {
                        let best = found.entry((own.phrase, from)).or_insert((FAR, 0));
                        if total < best.0 { *best = (total, t as u32 + 1); }
                    }
                }
                relax(&mut next, node * 2 + 1, (score + if node == 0 { cost[RAW_BLANK] } else { soft[RAW_BLANK] }, from, word));
                if node != 0 && !blank { relax(&mut next, state, (score + soft[own.token as usize], from, word)); }
                for child in self.children(node) {
                    let k = self.nodes[child as usize].token;
                    if k as usize == SPACE {
                        let score = score + cost[SPACE];
                        if clear { relax(&mut next, child * 2, (score, from, score)); }
                    } else if blank || node == 0 || k != own.token {
                        relax(&mut next, child * 2, (score + soft[k as usize], from, word));
                    }
                }
            }
            relax(&mut next, 0, (cost[SPACE], t as u32 + 1, cost[SPACE]));
            // A name may lose a soft sign, a weak letter, one of two equal letters or the gap between its words.
            let mut i = 0;
            while i < fresh.len() {
                let state = fresh[i];
                i += 1;
                let node = state / 2;
                if node == 0 { continue; }
                let (score, from, word) = next[&state];
                for child in self.children(node) {
                    let k = self.nodes[child as usize].token;
                    let penalty = if matches!(RAW[k as usize], 'ь' | 'ъ') { self.limits.skip }
                        else if k == self.nodes[node as usize].token { self.limits.double }
                        else if k as usize == SPACE { self.limits.gap * 2.0 }
                        else if LOST.contains(RAW[k as usize]) { self.limits.lost }
                        else { continue };
                    let target = if k == self.nodes[node as usize].token { child * 2 + (state & 1) } else { child * 2 + 1 };
                    let gap = k as usize == SPACE;
                    if gap && !self.clear(node, score - word) { continue; }
                    let value = (score + penalty, from, if gap { score + penalty } else { word });
                    if value.0 <= self.nodes[child as usize].cap {
                        let old = next.entry(target).or_insert((FAR, 0, 0.0));
                        if value.0 < old.0 { *old = value; fresh.push(target); }
                    }
                }
            }
            std::mem::swap(&mut now, &mut next);
        }
        for (&state, &(score, from, word)) in &now {
            let phrase = self.nodes[state as usize / 2].phrase;
            if phrase != NONE && score < self.limit(phrase) && self.clear(state / 2, score - word) {
                let best = found.entry((phrase, from)).or_insert((FAR, 0));
                if score < best.0 { *best = (score, costs.len() as u32 + 1); }
            }
        }
        // Weighted interval scheduling over (space before, space after].
        // Letters that form no ordinary word leave more room for an invented name.
        let strange: Vec<_> = words(chars.iter().copied()).into_iter()
            .filter(|w| w.text.chars().count() > 3 && !ordinary(&w.text)).map(|w| (w.from as u32 + 1, w.to as u32 + 1)).collect();
        let mut spans: Vec<_> = found.into_iter().filter_map(|((p, a), (r, b))| {
            let phrase = &self.phrases[p as usize];
            // Unsure letters cost almost nothing to skip. «Мехи» must not swallow «механостадион».
            let count = |s: &str| s.chars().filter(|&c| c != ' ').count();
            let (heard, own) = (count(&inside_text(chars, a as usize, b as usize)), count(&phrase.letters));
            if heard > own + 1.max(own / 3) { return None; }
            let budget = if strange.iter().any(|w| w.0 < b && w.1 > a) { phrase.budget + phrase.strange }
                // «Роль» is a word of its own, not a badly heard «ролль».
                // «Заморозил таверну» is not «заморозить таверну» either.
                else if another_word(&inside_text(chars, a as usize, b as usize), phrase) { phrase.budget.min(self.limits.real) }
                else { phrase.budget };
            (r < budget).then(|| (b, a, p, budget - r))
        }).collect();
        spans.sort_by(|x, y| (x.0, x.1, x.2).cmp(&(y.0, y.1, y.2)));
        let mut best = vec![(0.0f32, false, 0usize)];
        for (i, s) in spans.iter().enumerate() {
            let before = spans[..i].partition_point(|x| x.0 <= s.1);
            let with = best[before].0 + s.3;
            best.push(if with > best[i].0 { (with, true, before) } else { (best[i].0, false, i) });
        }
        let mut picks = Vec::new();
        let mut i = spans.len();
        while i > 0 {
            let (_, taken, before) = best[i];
            if taken { let s = spans[i - 1]; picks.push((s.2, s.1 as usize, s.0 as usize)); }
            i = before;
        }
        picks.reverse();
        picks
    }

    pub fn decode(&self, heads: &Heads) -> Vec<Piece> {
        let costs = self.costs(heads);
        let mut last = RAW_BLANK;
        let mut chars = Vec::new();
        for (t, cost) in costs.iter().enumerate() {
            let k = (0..=RAW_BLANK).filter(|i| !self.cyrillic || !LATIN.contains(i))
                .min_by(|&a, &b| cost[a].total_cmp(&cost[b])).unwrap();
            if k != last && k != RAW_BLANK { chars.push((RAW[k], t)); }
            last = k;
        }
        let picks = self.find(&costs, &chars);
        // The best letters of every frame are right most of the time. Frequent words settle the rest.
        let mut raw = Vec::new();
        let mut from = 0;
        let mut before = 0;
        for (to, next, phrase) in picks.iter().map(|p| (p.1.saturating_sub(1), p.2, Some(p.0))).chain([(costs.len(), 0, None)]) {
            if to > from {
                let found = beam::decode(Words::get(), &costs[from..to], from, before, !self.cyrillic, self.limits.words);
                raw.extend(words(found.into_iter().map(|(k, t)| (RAW[k as usize], t))));
            }
            from = next;
            before = phrase.map_or(0, |p| {
                let last = self.phrases[p as usize].letters.rsplit(' ').next().unwrap_or("");
                Words::get().node(&last.chars().map(token).collect::<Vec<_>>())
            });
        }
        for &(p, a, b) in &picks {
            let phrase = &self.phrases[p as usize];
            // Frames of the replaced letters, for alignment with the punctuation head.
            let inside: Vec<_> = chars.iter().filter(|&&(c, t)| c != ' ' && t + 1 > a && t + 1 < b).collect();
            let (from, to) = match (inside.first(), inside.last()) { (Some(x), Some(y)) => (x.1, y.1), _ => (a, b.saturating_sub(2).max(a)) };
            let heard: String = inside_text(&chars, a, b);
            let at = raw.partition_point(|u| u.from < from);
            if phrase.plain && !raw[..at].last().is_some_and(|u| u.text.starts_with("карт")) {
                // Common words keep their ordinary spelling unless the speaker calls them a card.
                if heard == phrase.letters {
                    let own = words(chars.iter().copied().filter(|&(_, t)| t + 1 > a && t + 1 < b));
                    raw.splice(at..at, own);
                } else {
                    raw.insert(at, Unit { text: phrase.text.to_lowercase(), from, to, known: true });
                }
            } else {
                raw.insert(at, Unit { text: phrase.text.clone(), from, to, known: true });
            }
        }
        let table: Vec<char> = E2E.chars().collect();
        let mut last = E2E_BLANK;
        let mut chars = Vec::new();
        for (t, row) in heads.e2e.chunks_exact(E2E_BLANK + 1).enumerate() {
            let k = (0..=E2E_BLANK).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
            if k != last && k != E2E_BLANK { chars.push((table[k], t)); }
            last = k;
        }
        merge(raw, words(chars.into_iter()), self.cyrillic)
    }
}

/// Ordinary words the model hears from frame `from` without any hints.
pub fn heard_words(heads: &Heads, from: usize) -> usize {
    let mut last = RAW_BLANK;
    let mut chars = Vec::new();
    for (t, row) in heads.raw.chunks_exact(RAW_BLANK + 1).enumerate().skip(from) {
        let k = (0..=RAW_BLANK).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
        if k != last && k != RAW_BLANK { chars.push((RAW[k], t)); }
        last = k;
    }
    words(chars.into_iter()).iter().filter(|w| w.text.chars().count() > 2 && ordinary(&w.text)).count()
}

/// The speaker said a real word where the phrase has another one, or another form of the same words.
fn another_word(heard: &str, phrase: &Phrase) -> bool {
    if !phrase.letters.contains(' ') { return heard.split(' ').all(ordinary); }
    let same = |a: &str, b: &str| a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count();
    phrase.curated && heard != phrase.letters && heard.split(' ').count() == phrase.letters.split(' ').count()
        && heard.split(' ').zip(phrase.letters.split(' ')).all(|(h, p)| h == p || ordinary(h) && same(h, p) >= 3.max(p.chars().count().saturating_sub(3)))
}

fn children(nodes: &[Node], node: u32) -> std::ops::Range<u32> {
    let n = &nodes[node as usize];
    n.first..n.first + n.count
}

fn inside_text(chars: &[(char, usize)], a: usize, b: usize) -> String {
    let s: String = chars.iter().filter(|&&(_, t)| t + 1 > a && t + 1 < b).map(|x| x.0).collect();
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn words(chars: impl Iterator<Item = (char, usize)>) -> Vec<Unit> {
    let mut out: Vec<Unit> = Vec::new();
    let mut open = false;
    for (c, t) in chars {
        if c == ' ' { open = false; continue; }
        if !open { out.push(Unit { text: String::new(), from: t, to: t, known: false }); open = true; }
        let word = out.last_mut().unwrap();
        word.text.push(c);
        word.to = t;
    }
    out
}

/// Pairs that Russian speech and spelling mix up: (wanted, heard, extra cost).
fn confusions(l: Limits) -> Vec<(usize, usize, f32)> {
    let mut out = Vec::new();
    for (pairs, cost) in [("оаеиэейиеяия", l.vowel), ("бпвфгкдтжшзсшщыи", l.voice)] {
        let c: Vec<char> = pairs.chars().collect();
        for p in c.chunks_exact(2) {
            let (a, b) = (token(p[0]) as usize, token(p[1]) as usize);
            out.extend([(a, b, cost), (b, a, cost)]);
        }
    }
    out
}

fn normal(text: &str) -> String {
    text.chars().flat_map(char::to_lowercase).filter(|c| c.is_alphanumeric()).map(|c| if c == 'ё' { 'е' } else { c }).collect()
}

fn upper(text: &str) -> String {
    let mut c = text.chars();
    c.next().map_or(String::new(), |f| f.to_uppercase().chain(c).collect())
}

/// Latin spellings kept even when card names switch recognition to Cyrillic.
pub const LATIN_WORDS: &[&str] = &["youtube", "twitch", "discord", "telegram", "google", "steam", "obs", "blizzard", "hearthstone",
    "battlenet", "reddit", "tiktok", "boosty", "windows", "iphone", "android", "hsreplay", "firestone"];

/// Words come from `raw`, their case, ё, punctuation and long numbers from `rich`.
fn merge(raw: Vec<Unit>, rich: Vec<Unit>, cyrillic: bool) -> Vec<Piece> {
    let mut out: Vec<Piece> = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < raw.len() {
        // A dash or stray mark between two words belongs to the previous one.
        while j < rich.len() && rich[j].to < raw[i].from {
            if let (Some(p), "—") = (out.last_mut(), rich[j].text.as_str()) { p.text.push_str(" —"); }
            else if let Some(p) = out.last_mut() {
                if rich[j].text.chars().all(|c| ",.!?:;".contains(c)) && !p.text.ends_with(|c| ",.!?:;".contains(c)) { p.text.push_str(&rich[j].text); }
            }
            j += 1;
        }
        let (a, b) = (i, j);
        let mut to = raw[i].to;
        i += 1;
        loop {
            if j < rich.len() && rich[j].from <= to { to = to.max(rich[j].to.min(to + 12)); j += 1; }
            else if i < raw.len() && raw[i].from <= to { to = to.max(raw[i].to); i += 1; }
            else { break; }
        }
        out.extend(join(&raw[a..i], &rich[b..j], cyrillic));
    }
    for r in &rich[j..] {
        if let Some(p) = out.last_mut() {
            if r.text.chars().all(|c| ".!?".contains(c)) && !p.text.ends_with(|c| ",.!?:;".contains(c)) { p.text.push_str(&r.text); }
        }
    }
    out
}

fn join(raw: &[Unit], rich: &[Unit], cyrillic: bool) -> Option<Piece> {
    let (from, to) = (raw[0].from, raw.last()?.to);
    let spoken = raw.iter().map(|u| u.text.as_str()).collect::<Vec<_>>().join(" ");
    let written = rich.iter().map(|u| u.text.as_str()).collect::<Vec<_>>().join(" ");
    let tail: String = written.chars().rev().take_while(|c| "\",.!?:;".contains(*c)).filter(|&c| c != '"').collect::<String>().chars().rev().collect();
    let core = normal(&written);
    let known = raw.iter().any(|u| u.known);
    let capital = written.chars().find(|c| c.is_alphanumeric()).is_some_and(char::is_uppercase);
    let whole = if known || core.is_empty() { false }
        else if core == normal(&spoken) {
            // The spelling head may glue words: «из-забрана» for «из-за Бранна».
            written.split([' ', '-']).filter(|w| !normal(w).is_empty()).count() >= raw.len() || ordinary(&core)
        }
        else if core.chars().any(|c| c.is_ascii_digit()) {
            // «Два ролла», but «16 урона» and «2026 год».
            raw.len() > 1 && core.chars().filter(char::is_ascii_digit).count() > 1
                || core.parse::<u32>().is_ok_and(|n| n >= 10)
        }
        else if core.chars().any(|c| c.is_ascii_alphabetic()) { !cyrillic || LATIN_WORDS.contains(&core.as_str()) }
        else { false };
    // The spelling head wrote a digit, the spoken head has no ё.
    let small = [("трех", "трёх"), ("четырех", "четырёх"), ("трем", "трём"), ("четырем", "четырём")];
    let spoken = if known { spoken } else {
        small.iter().find(|(a, _)| core.chars().any(|c| c.is_ascii_digit()) && spoken == *a)
            .map_or_else(|| match spoken.strip_prefix("четверт") {
                Some(end) if !end.starts_with(['ь', 'и']) => format!("четвёрт{end}"),
                _ => spoken.clone(),
            }, |x| x.1.to_string())
    };
    let text = if whole { written } else {
        let known_first = raw[0].known;
        format!("{}{tail}", if capital && !(known_first && raw[0].text.starts_with(char::is_uppercase)) { upper(&spoken) } else { spoken })
    };
    Some(Piece { text, from, to })
}

/// Joins pieces with sentence case and paired quotes. `text` may already hold earlier speech.
pub fn append(text: &mut String, pieces: &[Piece]) {
    let mut line = String::new();
    for p in pieces {
        let start = if line.is_empty() { text.trim_end().is_empty() || text.trim_end().ends_with(['.', '!', '?']) } else { line.ends_with(['.', '!', '?']) };
        if !line.is_empty() { line.push(' '); }
        line.push_str(&if start { upper(&p.text) } else { p.text.clone() });
    }
    let count = line.matches('"').count();
    let mut left = count / 2 * 2;
    let mut opening = true;
    let line: String = line.chars().filter_map(|c| {
        if c != '"' { return Some(c); }
        if left == 0 { return None; }
        left -= 1;
        opening = !opening;
        Some(if opening { '»' } else { '«' })
    }).collect();
    if !text.is_empty() && !line.is_empty() { text.push(' '); }
    text.push_str(&line);
}

/// The widest pause suitable for closing a long stretch of speech, as a frame number.
pub fn pause(pieces: &[Piece], from: usize, to: usize) -> Option<usize> {
    pieces.windows(2).map(|w| (w[1].from.saturating_sub(w[0].to), (w[0].to + w[1].from).div_ceil(2)))
        .filter(|&(_, at)| (from..to).contains(&at)).max().map(|x| x.1)
}

pub const SECOND: usize = 16_000 / HOP;

/// FxHash. The keys are small integers and the maps live for one utterance.
#[derive(Default, Clone, Copy)]
pub struct Fx(u64);
pub type Fast = std::hash::BuildHasherDefault<Fx>;
impl std::hash::Hasher for Fx {
    fn finish(&self) -> u64 { self.0 }
    fn write(&mut self, bytes: &[u8]) { for &b in bytes { self.write_u32(b as u32); } }
    fn write_u32(&mut self, v: u32) { self.0 = (self.0.rotate_left(5) ^ v as u64).wrapping_mul(0x517c_c1b7_2722_0a95); }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two frames per letter. `spoken` may hold «а|о» groups: letters that sound equally likely.
    fn heads(spoken: &str, written: &str) -> Heads {
        let mut groups: Vec<Vec<char>> = Vec::new();
        let mut c = spoken.chars().peekable();
        while let Some(first) = c.next() {
            let mut group = vec![first];
            while c.next_if_eq(&'|').is_some() { group.push(c.next().unwrap()); }
            groups.push(group);
        }
        let frames = groups.len() * 2;
        let mut raw = vec![-12.0; frames * (RAW_BLANK + 1)];
        for (i, group) in groups.iter().enumerate() {
            for (n, &c) in group.iter().enumerate() { raw[i * 2 * (RAW_BLANK + 1) + token(c) as usize] = -0.1 - n as f32 * 0.4; }
            raw[(i * 2 + 1) * (RAW_BLANK + 1) + RAW_BLANK] = -0.01;
        }
        let mut e2e = vec![-12.0; frames * (E2E_BLANK + 1)];
        let table: Vec<char> = E2E.chars().collect();
        let count = written.chars().count();
        assert!(count <= frames);
        let mut last = None;
        for t in 0..frames { e2e[t * (E2E_BLANK + 1) + E2E_BLANK] = -0.5; }
        for (i, c) in written.chars().enumerate() {
            assert_ne!(last, Some(c), "a test sentence without double letters");
            last = Some(c);
            // Words of both heads must overlap in time. The tests keep them equally long.
            let t = i * 2;
            if t < frames { e2e[t * (E2E_BLANK + 1) + table.iter().position(|&x| x == c).unwrap()] = -0.01; }
        }
        Heads { frames, raw, e2e }
    }

    fn text(hints: &str, spoken: &str, written: &str) -> String {
        let mut out = String::new();
        append(&mut out, &Lexicon::new(hints, Limits::default()).decode(&heads(spoken, written)));
        out
    }

    #[test]
    fn marks_and_case_come_from_the_spelling_head() {
        assert_eq!(text("", "привет как дела", "Привет, как дел"), "Привет, как дела");
        assert_eq!(text("", "все еще", "Всё ещё"), "Всё ещё");
        assert_eq!(text("", "из за брана", "из-забрана"), "Из за брана");
        assert_eq!(text("", "так же тут", "также тут"), "Также тут");
    }

    #[test]
    fn a_name_needs_acoustic_support() {
        let hint = "\tБранн Бронзобород";
        assert_eq!(text(hint, "купил бран б|пронзаборот|д", "купил бран прона"), "Купил Бранн Бронзобород");
        assert_eq!(text(hint, "купил барабан и бороду", "купил барабан и"), "Купил барабан и бороду");
        assert_eq!(text("винрейт", "какой венрет тут", "какой венрет ту"), "Какой винрейт тут");
        // Every letter after «мех» is almost as likely to be nothing.
        let mut unsure = heads("вот механостадмиран", "вот механ");
        for t in 14..unsure.frames { unsure.raw[t * (RAW_BLANK + 1) + RAW_BLANK] = -0.2; }
        let mut out = String::new();
        let greedy = Weights { known: 0.0, common: 0.0, unknown: 0.0, letter: 5.0, width: 1 };
        append(&mut out, &Lexicon::new("мехи", Limits { words: greedy, ..Limits::default() }).decode(&unsure));
        assert_eq!(out, "Вот механостадмиран");
    }

    #[test]
    fn cards_of_the_current_game_need_less() {
        assert_eq!(text("\tРивендер", "без ревинтир тут", "без ревинтир тут"), "Без ревинтир тут");
        assert_eq!(text("\t\t\tРивендер", "без ревинтир тут", "без ревинтир тут"), "Без Ривендер тут");
    }

    #[test]
    fn a_long_name_does_not_swallow_a_short_word() {
        // «Хрономальная таверна» used to become «Хрономальная длань верна».
        let hint = "\t\t\tХрономальная длань\n\t\t\tХрономальная гниль";
        assert_eq!(text(hint, "вот хрономальная гиря тут", "вот хрономальная гиря т"), "Вот хрономальная гиря тут");
        assert_eq!(text(hint, "вот хрономальная тлань тут", "вот хрономальная тлань т"), "Вот Хрономальная длань тут");
    }

    #[test]
    fn an_abbreviation_is_heard_by_its_letters() {
        assert_eq!(text("ОТК=отэка", "колода отека тут", "колода отека тут"), "Колода ОТК тут");
    }

    #[test]
    fn a_word_follows_the_previous_one() {
        let words = Words::get();
        let node = |w: &str| words.node(&w.chars().map(token).collect::<Vec<_>>());
        assert!(words.after(node("боевой"), node("клич")) > words.frequency(node("клич")).unwrap());
        assert_eq!(words.after(node("клич"), node("новый")), 0.0);
        assert_eq!(text("", "вот новый клю|ич", "вот новый ключ"), "Вот новый ключ");
        assert_eq!(text("", "вот боевой клю|ич", "вот боевой ключ"), "Вот боевой клич");
    }

    #[test]
    fn frequent_words_settle_what_the_sound_does_not() {
        assert_eq!(text("", "это ка|онец", "это канец"), "Это конец");
        // An unknown word stays when it is heard well, double letters too.
        assert_eq!(text("", "это канец", "это канец"), "Это канец");
        assert_eq!(text("", "вот ванна зелибоба", "вот вана зелибоб"), "Вот ванна зелибоба");
    }

    #[test]
    fn a_real_word_is_not_a_mistake() {
        assert!(ordinary("роль") && !ordinary("бронзабород"));
        assert_eq!(text("ролль", "важная роль", "важная роль"), "Важная роль");
        assert_eq!(text("не апаем", "мы не опаем", "мы не опаем"), "Мы не апаем");
        assert_eq!(text("заморозить таверну", "он заморозил таверну", "он заморозил т"), "Он заморозил таверну");
    }

    #[test]
    fn common_words_become_a_card_only_when_called_one() {
        let hint = "\t\tМорской великан";
        assert_eq!(text(hint, "там морской великан", "там морской вел"), "Там морской великан");
        assert_eq!(text(hint, "карта морской великан", "карта морской вел"), "Карта Морской великан");
    }

    #[test]
    fn hints_never_break_the_protocol_rules() {
        let lexicon = Lexicon::new("\n\t\n12 карт\nнееет\nаб\n\tЗиллиакс\t\n\tЗиллиакс", Limits::default());
        assert_eq!(lexicon.accepted, 5);
        assert_eq!(lexicon.phrases.len(), 1);
        assert_eq!(letters("Кел'Тузад — Лич"), Some("келтузад лич".into()));
    }

    #[test]
    fn quotes_are_paired_and_sentences_start_with_a_capital() {
        let piece = |t: &str| Piece { text: t.into(), from: 0, to: 0 };
        let mut out = String::from("Раз.");
        append(&mut out, &[piece("читай"), piece("\"книгу\"."), piece("потом"), piece("\"спи")]);
        assert_eq!(out, "Раз. Читай «книгу». Потом спи");
    }

    #[test]
    fn the_widest_pause_closes_a_part() {
        let piece = |from, to| Piece { text: String::new(), from, to };
        let pieces = [piece(0, 10), piece(14, 20), piece(40, 50), piece(55, 60)];
        assert_eq!(pause(&pieces, 5, 58), Some(30));
        assert_eq!(pause(&pieces, 45, 58), Some(53));
        assert_eq!(pause(&pieces, 58, 60), None);
    }
}
