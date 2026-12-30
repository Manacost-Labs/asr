//! Optional Metal front end. One model per worker. No GPU decoder or language filtering.
use std::{ffi::{c_void, c_char, CString}, };

unsafe extern "C" {
    fn mc_support() -> i32;
    fn mc_create(src: *const c_char, weights: *const *const f32, lengths: *const usize, hidden: u32) -> *mut c_void;
    fn mc_drop(handle: *mut c_void);
    fn mc_encode(handle: *mut c_void, x: *const f32, t: u32, out: *mut f32) -> i32;
}

pub struct Device(*mut c_void);
// The retained Metal objects have no thread affinity. The mutex serializes scratch writes.
unsafe impl Send for Device {}
impl Drop for Device {
    fn drop(&mut self) { unsafe { mc_drop(self.0) } }
}

pub fn supported() -> bool { unsafe { mc_support()!=0 } }

impl Device {
    pub fn new(weights:&[Vec<f32>], hidden:usize) -> Option<Self> {
        let lengths:Vec<_>=weights.iter().map(Vec::len).collect();
        let shader=CString::new(include_str!("../metal/frontend.metal")).ok()?;
        let data: Vec<_> = weights.iter().map(|w| w.as_ptr()).collect();
        // All 12 lengths and the inner width were checked. mc_create copies these slices synchronously.
        let ptr = unsafe { mc_create(shader.as_ptr(),data.as_ptr(),lengths.as_ptr(),hidden as u32) };
        if ptr.is_null() { None } else { Some(Device(ptr)) }
    }

    pub fn run(&mut self, x:&[f32], t:u32, y:&mut [f32]) -> Option<()> {
        // Input and output lengths are checked by gpu::encode.
        let ok=unsafe { mc_encode(self.0,x.as_ptr(),t,y.as_mut_ptr()) };
        (ok==1).then_some(())
    }
}
