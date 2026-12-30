//! Shared model, PCM conversion and Russian session for both desktop and CLI.
use std::path::Path;
use tinyasr::{Event, Models, Options, Session, Word};

pub const MAX_BYTES: usize = 120 * 16_000 * 2;

pub fn pcm(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.is_empty() || bytes.len() > MAX_BYTES || bytes.len() % 2 != 0 {
        return Err("Expected 1 sample to 120 seconds of PCM16".into());
    }
    Ok(bytes.chunks_exact(2)
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32768.0)
        .collect())
}

pub fn append(out: &mut String, words: impl IntoIterator<Item = Word>) {
    for word in words {
        if !word.join && !out.is_empty() { out.push(' '); }
        out.push_str(&word.text);
    }
}

struct Cached {
    input: String,
    score: f32,
    graph: Option<tinyasr::PreparedContext>,
}

pub struct Engine(Models, std::cell::RefCell<Option<Cached>>);

impl Engine {
    pub fn load(asr: impl AsRef<Path>, vad: impl AsRef<Path>) -> Result<Self, String> {
        Models::load_file(asr, vad).map(|m| Self(m, std::cell::RefCell::new(None))).map_err(str::to_owned)
    }

    pub fn begin(&self, hints: &str, score: f32) -> Result<Dictation<'_>, String> {
        if hints.lines().count() > 32768 || !score.is_finite() || score <= 0.0 {
            return Err("Expected at most 32768 hints and a positive score".into());
        }
        let mut session = Session::new(&self.0, "ru", Options::default())?;
        let mut cache = self.1.borrow_mut();
        if let Some(entry) = cache.as_ref().filter(|x| x.input == hints && x.score == score) {
            session.reuse_context(entry.graph.clone());
        } else {
            let phrases: Vec<_> = hints.lines().filter(|s| !s.trim().is_empty()).collect();
            session.set_context_phrases(&phrases, score);
            *cache = Some(Cached { input: hints.to_owned(), score, graph: session.prepared_context() });
        }
        Ok(Dictation { session, text: String::new(), bytes: 0 })
    }
}

pub struct Dictation<'a> {
    session: Session<'a>,
    text: String,
    bytes: usize,
}

impl Dictation<'_> {
    fn apply(&mut self, events: Vec<Event>) {
        for event in events {
            match event {
                Event::Commit(words) => append(&mut self.text, words),
                Event::Replace(words) => {
                    self.text.clear();
                    append(&mut self.text, words);
                }
                _ => {}
            }
        }
    }

    pub fn accepted(&self) -> usize {
        self.session.prepared_context().map_or(0, |g| g.accepted)
    }

    pub fn push(&mut self, frame: &[u8]) -> Result<(), String> {
        if frame.len() > MAX_BYTES - self.bytes {
            return Err("Recording exceeds 120 seconds".into());
        }
        let samples = pcm(frame)?;
        self.bytes += frame.len();
        let events = self.session.push(&samples);
        self.apply(events);
        Ok(())
    }

    pub fn finish(mut self) -> String {
        let events = self.session.finish();
        self.apply(events);
        self.text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_pcm() {
        let v = pcm(&[0,128,0,0,255,127]).unwrap();
        assert_eq!(v, vec![-1.0, 0.0, 32767.0/32768.0]);
    }
    #[test]
    fn bad_pcm() {
        assert!(pcm(&[]).is_err());
        assert!(pcm(&[0]).is_err());
        assert!(pcm(&vec![0; MAX_BYTES+2]).is_err());
    }
}
