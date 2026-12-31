//! GigaAM v4 CTC on CPU: log-mel features, the shared encoder and its two character heads.
//! `raw` holds plain spoken words. `e2e` adds case, punctuation, ё and digits on the same frames.
use ort::{session::{Session, builder::GraphOptimizationLevel}, value::TensorRef};
use std::{cell::RefCell, path::Path};

pub const FILE: &str = "gigaam-v4-ctc.int8.onnx";
pub const RAW: [char; 60] = [
    ' ','\'','a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z',
    'а','б','в','г','д','е','ж','з','и','й','к','л','м','н','о','п','р','с','т','у','ф','х','ц','ч','ш','щ','ъ','ы','ь','э','ю','я',
];
pub const RAW_BLANK: usize = 60;
pub const E2E: &str = " !\"%&'+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz°ЁАБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдежзийклмнопрстуфхцчшщъыьэюяё—№";
pub const E2E_BLANK: usize = 145;
/// Samples per output frame: 10 ms hop, four times subsampled.
pub const HOP: usize = 640;
const FFT: usize = 320;
const BINS: usize = FFT / 2 + 1;
const MEL: usize = 64;

/// Row-major log probabilities, `raw` is `frames x 61` and `e2e` is `frames x 146`.
pub struct Heads { pub frames: usize, pub raw: Vec<f32>, pub e2e: Vec<f32> }

pub struct Giga {
    session: RefCell<Session>,
    window: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    /// First bin and weights of every triangular filter.
    mel: Vec<(usize, Vec<f32>)>,
}

impl Giga {
    pub fn load(path: &Path) -> Result<Self, String> {
        let threads = std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).clamp(1, 4));
        let env = ort::init().build().map_err(|e| e.to_string())?;
        let session = Session::builder(&env).map_err(|e| e.to_string())?
            .with_optimization_level(GraphOptimizationLevel::Level3).map_err(|e| e.to_string())?
            .with_intra_threads(threads).map_err(|e| e.to_string())?
            .commit_from_file(path).map_err(|e| e.to_string())?;
        let angle = |k: usize, n: usize| 2.0 * std::f64::consts::PI * ((k * n) % FFT) as f64 / FFT as f64;
        let table = |f: fn(f64) -> f64| (0..BINS).flat_map(|k| (0..BINS).map(move |n| f(angle(k, n)) as f32)).collect();
        Ok(Self {
            session: RefCell::new(session),
            window: (0..FFT).map(|n| (0.5 - 0.5 * angle(1, n).cos()) as f32).collect(),
            cos: table(f64::cos),
            sin: table(f64::sin),
            mel: filters(),
        })
    }

    /// `frames x 64`, frame count. Only complete 20 ms windows are used.
    fn features(&self, pcm: &[f32]) -> (Vec<f32>, usize) {
        let frames = (pcm.len() - FFT) / 160 + 1;
        let mut out = vec![0.0; frames * MEL];
        let (mut even, mut odd, mut power) = ([0f32; BINS], [0f32; BINS], [0f32; BINS]);
        for t in 0..frames {
            let x = &pcm[t * 160..t * 160 + FFT];
            let w = &self.window;
            // Real input: fold the mirrored halves, then two short dot products per bin.
            even[0] = x[0] * w[0];
            even[FFT / 2] = x[FFT / 2] * w[FFT / 2];
            for n in 1..FFT / 2 {
                let (a, b) = (x[n] * w[n], x[FFT - n] * w[FFT - n]);
                even[n] = a + b;
                odd[n] = a - b;
            }
            for (k, p) in power.iter_mut().enumerate() {
                let re = dot(&even, &self.cos[k * BINS..][..BINS]);
                let im = dot(&odd, &self.sin[k * BINS..][..BINS]);
                *p = re * re + im * im;
            }
            for (m, (first, weights)) in self.mel.iter().enumerate() {
                out[m * frames + t] = dot(&power[*first..first + weights.len()], weights).clamp(1e-9, 1e9).ln();
            }
        }
        (out, frames)
    }

    pub fn run(&self, pcm: &[f32]) -> Result<Heads, String> {
        // The encoder needs at least 100 ms.
        if pcm.len() < 1600 { return Ok(Heads { frames: 0, raw: Vec::new(), e2e: Vec::new() }); }
        let (data, frames) = self.features(pcm);
        let length = [frames as i64];
        let mut session = self.session.borrow_mut();
        let out = session.run(ort::inputs![
            "features" => TensorRef::from_array_view(([1i64, MEL as i64, frames as i64], data.as_slice())).map_err(|e| e.to_string())?,
            "feature_lengths" => TensorRef::from_array_view(([1i64], length.as_slice())).map_err(|e| e.to_string())?,
        ]).map_err(|e| e.to_string())?;
        let count = out["encoded_lengths"].try_extract_tensor::<i64>().map_err(|e| e.to_string())?.1[0] as usize;
        let head = |name: &str, width: usize| -> Result<Vec<f32>, String> {
            let (_, v) = out[name].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            v.get(..count * width).map(<[f32]>::to_vec).ok_or_else(|| "Unexpected model output".into())
        };
        Ok(Heads { frames: count, raw: head("raw_log_probs", RAW_BLANK + 1)?, e2e: head("e2e_log_probs", E2E_BLANK + 1)? })
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    let (x, y) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = x.remainder().iter().zip(y.remainder()).map(|(p, q)| p * q).sum();
    for (p, q) in x.zip(y) { for i in 0..8 { lanes[i] += p[i] * q[i]; } }
    lanes.iter().sum::<f32>() + tail
}

/// 64 HTK triangles over 0-8000 Hz without area normalisation.
fn filters() -> Vec<(usize, Vec<f32>)> {
    let top = 2595.0 * (1.0f64 + 8000.0 / 700.0).log10();
    let hz: Vec<f64> = (0..MEL + 2).map(|i| 700.0 * (10f64.powf(top * i as f64 / (MEL + 1) as f64 / 2595.0) - 1.0)).collect();
    (0..MEL).map(|m| {
        let weight = |k: usize| {
            let f = k as f64 * 50.0;
            ((f - hz[m]) / (hz[m + 1] - hz[m])).min((hz[m + 2] - f) / (hz[m + 2] - hz[m + 1])).max(0.0) as f32
        };
        let first = (0..BINS).find(|&k| weight(k) > 0.0).unwrap_or(0);
        (first, (first..BINS).map(weight).take_while(|&w| w > 0.0).collect())
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vocabularies() {
        assert_eq!(E2E.chars().count(), E2E_BLANK);
        assert_eq!((RAW[28], RAW[59]), ('а', 'я'));
        let e: Vec<char> = E2E.chars().collect();
        assert_eq!((e[9], e[10], e[23], e[77], e[78], e[142], e[144]), ('.', '/', '?', 'Ё', 'А', 'ё', '№'));
    }
    #[test]
    fn spectrum_of_a_tone_lands_in_one_filter() {
        let f = filters();
        assert_eq!(f.len(), MEL);
        let peak = f.iter().enumerate().max_by(|a, b| {
            let w = |x: &(usize, Vec<f32>)| 20usize.checked_sub(x.0).and_then(|i| x.1.get(i)).copied().unwrap_or(0.0);
            w(a.1).total_cmp(&w(b.1))
        }).unwrap().0;
        assert!((20..=24).contains(&peak), "1 kHz in filter {peak}");
    }
}
