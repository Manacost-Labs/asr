//! Single utterance, mono signed 16-bit little-endian PCM at 16 kHz.
use std::{env, fs, io::{self, Read}, process::ExitCode};
use tinyasr::{Models, Transcription};

const MAX_BYTES: usize = 120 * 16000 * 2;

fn pcm(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.is_empty() || bytes.len() > MAX_BYTES || bytes.len() % 2 != 0 {
        return Err("Expected 1 sample to 120 seconds of PCM16".into());
    }
    Ok(bytes.chunks_exact(2)
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32768.0)
        .collect())
}

fn run() -> Result<(), String> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() != 4 {
        return Err("Usage: manacost-asr MODEL.tzf VAD.onnx HINTS.txt SCORE < audio.pcm".into());
    }
    let score: f32 = args[3].to_str().and_then(|s| s.parse().ok())
        .filter(|s: &f32| s.is_finite() && *s > 0.0).ok_or("Score must be positive")?;
    let text = fs::read_to_string(&args[2]).map_err(|e| e.to_string())?;
    let hints: Vec<_> = text.lines().map(str::trim).filter(|s| !s.is_empty()).collect();
    if hints.len() > 512 {
        return Err("Maximum 512 explicit phrases in the pilot".into());
    }
    let mut bytes = Vec::new();
    io::stdin().lock().take((MAX_BYTES + 1) as u64)
        .read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    let samples = pcm(&bytes)?;
    let models = Models::load_file(&args[0], &args[1]).map_err(|e| e.to_string())?;
    let mut decoder = Transcription::new(&models, "ru", 4)?;
    decoder.set_context_phrases(&hints, score);
    decoder.push(&samples);
    decoder.finish();
    let mut out = String::new();
    for word in decoder.flatten() {
        if !word.join && !out.is_empty() { out.push(' '); }
        out.push_str(&word.text);
    }
    println!("{out}");
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("{e}"); ExitCode::FAILURE }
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
