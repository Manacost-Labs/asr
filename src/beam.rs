//! Beam search over the letters of the spoken head that prefers frequent words of the dictionary.
//! The best letter of every frame alone often gives «канец» for «конец».
use crate::{giga::RAW_BLANK, spot::{Fast, LATIN, Row, SPACE, Words}};
use std::collections::HashMap;

/// Logarithms. A word of the dictionary costs `known` less `common` per decimal order of its frequency.
#[derive(Clone, Copy, Debug)]
pub struct Weights { pub known: f32, pub common: f32, pub unknown: f32, pub letter: f32, pub width: usize }

#[derive(Clone, Copy)]
struct Path {
    /// Letters so far, an index in the arena.
    text: u32,
    last: u8,
    /// Node of the unfinished word in the dictionary, 0 between words, `LOST` when there is no such word.
    node: u32,
    /// Node of the previous word, 0 when it is unknown.
    before: u32,
    words: f32,
    /// Sound of the paths that end with a blank and with a letter.
    blank: f32,
    letter: f32,
}

const LOST: u32 = u32::MAX;
const NO: f32 = f32::NEG_INFINITY;

fn add(a: f32, b: f32) -> f32 {
    let (x, y) = if a > b { (a, b) } else { (b, a) };
    if y == NO { x } else { x + (y - x).exp().ln_1p() }
}

impl Path {
    fn sound(&self) -> f32 { add(self.blank, self.letter) }
    fn total(&self) -> f32 { self.sound() + self.words }
    fn finish(&mut self, dictionary: &Words, w: &Weights) {
        if self.node == 0 { return; }
        self.before = if self.node == LOST { 0 } else {
            let f = dictionary.frequency(self.node);
            self.words -= f.map_or(w.unknown, |f| w.known - w.common * f.max(dictionary.after(self.before, self.node)));
            if f.is_some() { self.node } else { 0 }
        };
        self.node = 0;
    }
}

/// Letters with their frames. `costs` are the distances to the best letter of every frame, `start` is the first frame,
/// `before` is the node of the word before it.
pub fn decode(dictionary: &Words, costs: &[Row], start: usize, before: u32, latin: bool, w: Weights) -> Vec<(u8, usize)> {
    let mut arena: Vec<(u32, u8, u32)> = vec![(0, 0, 0)];
    let mut paths = vec![(0u64, Path { text: 0, last: SPACE as u8, node: 0, before, words: 0.0, blank: 0.0, letter: NO })];
    let mut next: HashMap<u64, Path, Fast> = HashMap::default();
    let allowed: Vec<usize> = (0..=RAW_BLANK).filter(|k| latin || !LATIN.contains(k)).collect();
    for (t, cost) in costs.iter().enumerate() {
        next.clear();
        for &(hash, p) in &paths {
            for k in allowed.iter().copied().filter(|&k| cost[k] < w.letter) {
                let same = |next: &mut HashMap<u64, Path, Fast>, blank: f32, letter: f32| {
                    let q = next.entry(hash).or_insert(Path { blank: NO, letter: NO, ..p });
                    q.blank = add(q.blank, blank);
                    q.letter = add(q.letter, letter);
                };
                if k == RAW_BLANK || k == SPACE && p.node == 0 { same(&mut next, p.sound() - cost[k], NO); continue; }
                let mut sound = p.sound() - cost[k];
                if k as u8 == p.last {
                    same(&mut next, NO, p.letter - cost[k]);
                    // A repeated letter needs a blank before it.
                    sound = p.blank - cost[k];
                }
                if sound == NO { continue; }
                let key = (hash ^ (k as u64 + 1)).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
                if let Some(q) = next.get_mut(&key) { q.letter = add(q.letter, sound); continue; }
                let mut q = Path { blank: NO, letter: sound, last: k as u8, ..p };
                if k == SPACE { q.finish(dictionary, &w); }
                else if p.node != LOST {
                    q.node = dictionary.step(p.node, k as u8).unwrap_or(LOST);
                    if q.node == LOST { q.words -= w.unknown; }
                }
                arena.push((p.text, k as u8, (start + t) as u32));
                q.text = arena.len() as u32 - 1;
                next.insert(key, q);
            }
        }
        paths.clear();
        paths.extend(next.iter().map(|(&h, &p)| (h, p)));
        if paths.len() > w.width {
            paths.select_nth_unstable_by(w.width, |a, b| b.1.total().total_cmp(&a.1.total()));
            paths.truncate(w.width);
        }
    }
    let best = paths.iter_mut().map(|(_, p)| { p.finish(dictionary, &w); *p }).max_by(|a, b| a.total().total_cmp(&b.total()));
    let mut out = Vec::new();
    let mut i = best.map_or(0, |p| p.text);
    while i != 0 {
        let (up, k, t) = arena[i as usize];
        out.push((k, t as usize));
        i = up;
    }
    out.reverse();
    out
}
