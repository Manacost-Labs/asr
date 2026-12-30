//! Optional Metal front end. One model per worker. No GPU decoder or language filtering.
use std::{ffi::{c_void, c_char, CString}, path::Path, sync::Mutex, time::Instant};

unsafe extern "C" {
    fn mc_support() -> i32;
    fn mc_create(src: *const c_char, weights: *const *const f32, lengths: *const usize, hidden: u32) -> *mut c_void;
    fn mc_drop(handle: *mut c_void);
    fn mc_encode(handle: *mut c_void, x: *const f32, t: u32, out: *mut f32) -> i32;
}

struct Device(*mut c_void);
// The retained Metal objects have no thread affinity. The mutex serializes scratch writes.
unsafe impl Send for Device {}
impl Drop for Device {
    fn drop(&mut self) { unsafe { mc_drop(self.0) } }
}

impl Device {
    fn load(path: &Path) -> Option<Self> {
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
        let shader=CString::new(include_str!("../metal/frontend.metal")).ok()?;
        let data: Vec<_> = weights.iter().map(|w| w.as_ptr()).collect();
        // All 12 lengths and the inner width were checked. mc_create copies these slices synchronously.
        let ptr = unsafe { mc_create(shader.as_ptr(),data.as_ptr(),lengths.as_ptr(),hidden as u32) };
        if ptr.is_null() { None } else { Some(Device(ptr)) }
    }

    fn encode(&mut self, x: &[f32], t: usize) -> Option<Vec<f32>> {
        if !(16..=4096).contains(&t) || x.len()!=t*80 { return None; }
        let mut y=vec![0.0; ((t-5)/2-1)*19*128];
        // Layouts are t x 80 and (((t - 5) / 2) - 1) x 19 x 128. No pointer escapes.
        let ok=unsafe { mc_encode(self.0,x.as_ptr(),t as u32,y.as_mut_ptr()) };
        (ok==1 && y.iter().all(|v| v.is_finite())).then_some(y)
    }
}

pub fn install(models: &mut tinyasr::Models, path: &Path) -> &'static str {
    // A device may be absent on virtualized Macs even though Metal is linked.
    if unsafe { mc_support() } == 0 { return "cpu-unavailable"; }
    let Some(mut gpu)=Device::load(path) else {return "cpu-setup"};
    // Both even and odd lengths exercise padding, residuals and incomplete output tiles.
    let mut faster=false;
    for t in [481, 1024] {
        let x: Vec<_>=(0..t*80).map(|i| ((i*97%313) as f32)*0.075-15.0).collect();
        let now=Instant::now();
        let Some(reference)=models.reference_front(&x,t) else { return "cpu-model" };
        let cpu=now.elapsed();
        let now=Instant::now();
        let Some(actual)=gpu.encode(&x,t) else { return "cpu-device" };
        let elapsed=now.elapsed();
        if reference.len()!=actual.len() { return "cpu-shape"; }
        let delta:f32=actual.iter().zip(&reference).map(|(a,b)|(a-b).powi(2)).sum();
        let energy:f32=reference.iter().map(|v|v*v).sum();
        let rel=(delta/energy.max(1e-12)).sqrt();
        if !rel.is_finite() || rel>0.035 { return "cpu-parity"; }
        faster=elapsed<cpu;
    }
    if !faster { return "cpu-speed"; }
    let state=Mutex::new(Some(gpu));
    models.set_front(Some(Box::new(move |x,t| {
        let mut device=state.lock().ok()?;
        let answer=device.as_mut()?.encode(x,t);
        if answer.is_none() { *device=None; }
        answer
    })));
    "metal"
}
