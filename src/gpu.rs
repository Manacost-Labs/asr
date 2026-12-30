//! Calibrate each backend against TinyASR before using it. The decoder always runs on CPU.
use std::{path::Path, sync::Mutex, time::Instant};
#[cfg(target_os="macos")]
use crate::metal as backend;
#[cfg(windows)]
use crate::cuda as backend;
use backend::Device;

fn load(path: &Path) -> Option<Device> {
        let mut weights = tinyasr::Models::frontend_weights(path).ok()?;
        let hidden = weights.get(9)?.len();
        if !(8..=1024).contains(&hidden) || hidden % 8 != 0 { return None; }
        let lengths = [8*9,8,32*72,32,128*288,128,128*49,128,hidden*128,hidden,128*hidden,128];
        if weights.iter().map(Vec::len).ne(lengths) { return None; }
        // The mm kernel consumes tap-major columns, while TZF stores channel-major filters.
        for (slot, channels) in [(2,8),(4,32)] {
            let src=&weights[slot];
            weights[slot]=(0..src.len()).map(|i| {
                let col=i%(channels*9);
                src[i-col+(col%channels)*9+col/channels]
            }).collect();
        }
        Device::new(&weights,hidden)
}

fn encode(gpu:&mut Device,x:&[f32],t:usize) -> Option<Vec<f32>> {
    if !(16..=4096).contains(&t) || x.len()!=t*80 { return None; }
    let mut y=vec![0.0; ((t-5)/2-1)*19*128];
    gpu.run(x,t as u32,&mut y)?;
    y.iter().all(|v| v.is_finite()).then_some(y)
}

pub fn install(models: &mut tinyasr::Models, path: &Path) -> &'static str {
    // A device may be absent on virtualized Macs even though Metal is linked.
    if !backend::supported() { return "cpu-unavailable"; }
    let Some(mut gpu)=load(path) else {return "cpu-setup"};
    // Both even and odd lengths exercise padding, residuals and incomplete output tiles.
    let mut times=Vec::new();
    for t in [481, 1024, 1024, 1024] {
        let x: Vec<_>=(0..t*80).map(|i| ((i*97%313) as f32)*0.075-15.0).collect();
        let now=Instant::now();
        let Some(reference)=models.reference_front(&x,t) else { return "cpu-model" };
        let cpu=now.elapsed();
        let now=Instant::now();
        let Some(actual)=encode(&mut gpu,&x,t) else { return "cpu-device" };
        let elapsed=now.elapsed();
        if reference.len()!=actual.len() { return "cpu-shape"; }
        let delta:f32=actual.iter().zip(&reference).map(|(a,b)|(a-b).powi(2)).sum();
        let energy:f32=reference.iter().map(|v|v*v).sum();
        let rel=(delta/energy.max(1e-12)).sqrt();
        if !rel.is_finite() || rel>0.035 { return "cpu-parity"; }
        if t==1024 {times.push((cpu,elapsed));}
    }
    if times.iter().filter(|(cpu,elapsed)| elapsed < cpu).count()<2 { return "cpu-speed"; }
    let state=Mutex::new(Some(gpu));
    models.set_front(Some(Box::new(move |x,t| {
        let mut device=state.lock().ok()?;
        let answer=encode(device.as_mut()?,x,t);
        if answer.is_none() { *device=None; }
        answer
    })));
    if cfg!(windows) { "cuda" } else { "metal" }
}
