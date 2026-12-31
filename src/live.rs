//! Dictation and files on GigaAM. Long speech is closed at pauses, so the wait after
//! recording depends on the last seconds only.
use crate::{MAX_BYTES, giga::{Giga, HOP, Heads}, pcm, spot::{self, Lexicon, Limits, Piece, SECOND}};
use std::{cell::RefCell, path::Path, rc::Rc};
use tinyasr::{Vad, VadState};

/// Frames decoded together. A closed part leaves some audio behind as context for the next one.
const WINDOW: usize = 20 * SECOND;
const CONTEXT: usize = 3 * SECOND;
/// The model invents letters in silence and noise, and hints turn them into phrases.
/// A part without a voice counts only when the model itself hears words in it.
const VOICE: f32 = 0.35;
const NEAR: usize = 4_800;
/// Samples per answer of the voice detector.
const BLOCK: usize = 512;

pub struct Speech { giga: Giga, vad: Vad, lexicon: RefCell<Option<(String, Rc<Lexicon>)>> }

impl Speech {
    pub fn load(model: &Path, vad: &Path) -> Result<Self, String> {
        let vad = Vad::from_onnx(&std::fs::read(vad).map_err(|e| e.to_string())?)?;
        Ok(Self { giga: Giga::load(model)?, vad, lexicon: RefCell::new(None) })
    }

    pub fn heads(&self, samples: &[f32]) -> Result<Heads, String> { self.giga.run(samples) }

    pub fn live(&self, hints: &str) -> Live<'_> {
        let mut cache = self.lexicon.borrow_mut();
        let lexicon = match cache.as_ref() {
            Some((text, ready)) if text == hints => ready.clone(),
            _ => {
                let ready = Rc::new(Lexicon::new(hints, Limits::default()));
                *cache = Some((hints.to_owned(), ready.clone()));
                ready
            }
        };
        Live {
            speech: self, lexicon, samples: Vec::new(), skip: 0, dropped: 0,
            vad: VadState::new(), heard: 0, voiced: None, text: String::new(), sent: 0, bytes: 0,
        }
    }
}

pub struct Live<'a> {
    speech: &'a Speech,
    lexicon: Rc<Lexicon>,
    samples: Vec<f32>,
    /// Leading frames of `samples` whose words are already in `text`.
    skip: usize,
    /// Samples removed from the front of `samples`. The detector counts from the start of the recording.
    dropped: usize,
    vad: VadState,
    heard: usize,
    /// The last block with a voice.
    voiced: Option<usize>,
    text: String,
    sent: usize,
    bytes: usize,
}

impl Live<'_> {
    pub fn accepted(&self) -> usize { self.lexicon.accepted }

    fn pieces(&self) -> Result<Vec<Piece>, String> {
        let heads = self.speech.giga.run(&self.samples)?;
        let voice = self.voiced.is_some_and(|v| v + NEAR > self.dropped + self.skip * HOP);
        if !voice && spot::heard_words(&heads, self.skip) < 2 { return Ok(Vec::new()); }
        let mut pieces = self.lexicon.decode(&heads);
        pieces.retain(|p| p.from >= self.skip);
        if pieces.iter().all(|p| p.text.chars().filter(|c| c.is_alphanumeric()).count() < 2) { pieces.clear(); }
        Ok(pieces)
    }

    /// Raw PCM16 of one utterance, at most two minutes.
    pub fn push(&mut self, frame: &[u8]) -> Result<(), String> {
        if frame.len() > MAX_BYTES - self.bytes { return Err("Recording exceeds 120 seconds".into()); }
        self.bytes += frame.len();
        self.feed(&pcm(frame)?)
    }

    pub fn feed(&mut self, samples: &[f32]) -> Result<(), String> {
        self.samples.extend_from_slice(samples);
        while let Some(block) = self.samples.get(self.heard - self.dropped..self.heard - self.dropped + BLOCK) {
            if self.speech.vad.chunk(&mut self.vad, block) > VOICE { self.voiced = Some(self.heard); }
            self.heard += BLOCK;
        }
        while self.samples.len() >= (self.skip + WINDOW) * HOP { self.close()?; }
        Ok(())
    }

    fn close(&mut self) -> Result<(), String> {
        let end = self.samples.len() / HOP;
        let pieces = self.pieces()?;
        // Leave the newest words open: they still lack context on the right.
        let cut = match pieces.last() {
            None => end,
            Some(last) => spot::pause(&pieces, self.skip + WINDOW / 3, end - SECOND)
                .unwrap_or(if last.to + SECOND < end { end - SECOND / 2 } else { end - SECOND }),
        };
        let ready = pieces.iter().take_while(|p| p.from < cut).cloned().collect::<Vec<_>>();
        spot::append(&mut self.text, &ready);
        let keep = cut.saturating_sub(CONTEXT);
        self.samples.drain(..keep * HOP);
        self.dropped += keep * HOP;
        self.skip = cut - keep;
        Ok(())
    }

    pub fn preview(&self) -> Result<String, String> {
        let mut shown = self.text.clone();
        spot::append(&mut shown, &self.pieces()?);
        let start = shown.char_indices().rev().nth(1199).map_or(0, |(i, _)| i);
        Ok(shown[start..].to_string())
    }

    /// Text closed since the previous call.
    pub fn take(&mut self) -> String {
        let new = self.text[self.sent..].trim_start().to_string();
        self.sent = self.text.len();
        new
    }

    pub fn finish(&mut self) -> Result<String, String> {
        let pieces = self.pieces()?;
        spot::append(&mut self.text, &pieces);
        self.samples.clear();
        Ok(self.text.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs the model from tools/prepare.py.
    #[test]
    fn long_silence_is_empty_and_bounded() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("models").join(crate::giga::FILE);
        if !model.is_file() { eprintln!("No GigaAM model, skipped"); return; }
        let speech = Speech::load(&model, &model.with_file_name("silero_vad.onnx")).unwrap();
        let mut job = speech.live("\tЗиллиакс");
        for _ in 0..60 {
            job.feed(&[0.0; 16_000]).unwrap();
            assert!(job.samples.len() <= (WINDOW + CONTEXT) * HOP);
        }
        assert_eq!(job.take(), "");
        assert_eq!(job.finish().unwrap(), "");
        let mut live = speech.live("");
        assert_eq!(live.preview().unwrap(), "");
        live.push(&[0; 640]).unwrap();
        assert_eq!(live.finish().unwrap(), "");
        assert_eq!(speech.live("").finish().unwrap(), "");
        assert!(speech.live("").push(&vec![0; MAX_BYTES + 2]).is_err());
    }
}
