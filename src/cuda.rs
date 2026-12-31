// Windows x64 only. Load the installed driver from System32, never the working directory.
// CUDA contexts own the module and allocations. No CUDA runtime or toolkit is linked.
use std::{ffi::c_void, ptr::{null_mut,from_mut}, mem::{size_of_val,transmute}};

type Handle = *mut c_void;
type Address = u64;
#[link(name="kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(name:*const u16, file:Handle, flags:u32) -> Handle;
    fn GetProcAddress(lib:Handle, name:*const u8) -> Handle;
    fn FreeLibrary(lib:Handle) -> i32;
}

struct Module(Handle);
impl Drop for Module {
    fn drop(&mut self) { unsafe { FreeLibrary(self.0); } }
}

macro_rules! driver {
    ($($name:ident($($typ:ty),*)),+) => {
        #[allow(non_snake_case)]
        struct Driver {
            _lib:Module,
            $($name:unsafe extern "system" fn($($typ),*) -> i32),+
        }
        impl Driver {
            fn load() -> Option<Self> {
                let name:Vec<u16>="nvcuda.dll\0".encode_utf16().collect();
                // LOAD_LIBRARY_SEARCH_SYSTEM32
                let h=unsafe { LoadLibraryExW(name.as_ptr(),null_mut(),0x800) };
                if h.is_null() { return None; }
                let lib=Module(h);
                Some(Self {
                    $($name:{
                        let p=unsafe { GetProcAddress(h,concat!(stringify!($name),"\0").as_ptr()) };
                        if p.is_null() { return None; }
                        unsafe { transmute::<Handle,unsafe extern "system" fn($($typ),*)->i32>(p) }
                    },)+
                    _lib:lib,
                })
            }
        }
    };
}

driver! {
    cuInit(u32), cuDeviceGet(*mut i32,i32), cuDeviceGetName(*mut u8,i32,i32),
    cuCtxCreate_v2(*mut Handle,u32,i32), cuCtxDestroy_v2(Handle),
    cuCtxPushCurrent_v2(Handle), cuCtxPopCurrent_v2(*mut Handle),
    cuModuleLoadData(*mut Handle,*const c_void), cuModuleGetFunction(*mut Handle,Handle,*const u8),
    cuMemAlloc_v2(*mut Address,usize), cuMemFree_v2(Address),
    cuMemcpyHtoD_v2(Address,*const c_void,usize), cuMemcpyDtoH_v2(Handle,Address,usize),
    cuLaunchKernel(Handle,u32,u32,u32,u32,u32,u32,u32,Handle,*mut Handle,*mut Handle)
}

fn check(status:i32)->Option<()> { (status==0).then_some(()) }

pub fn supported() -> bool {
    let Some(d)=Driver::load() else { return false; };
    let mut device=0;
    unsafe { (d.cuInit)(0)==0 && (d.cuDeviceGet)(&mut device,0)==0 }
}

use crate::graph::{Arg,Layout,Plan,SLOTS};
use std::sync::{Mutex,atomic::{AtomicU64,AtomicBool,Ordering}};
use std::{path::Path,time::Instant,collections::BTreeMap};
use tinyasr::{Models,Accelerator};

static ADAPTER:std::sync::OnceLock<String>=std::sync::OnceLock::new();
pub fn adapter()->&'static str {
    ADAPTER.get().map(String::as_str).unwrap_or("")
}
static ENCODED:AtomicU64=AtomicU64::new(0);
static DECODED:AtomicU64=AtomicU64::new(0);
static FAILED:AtomicBool=AtomicBool::new(false);
pub fn usage()->String{
    format!("{} {} {}",ENCODED.load(Ordering::Relaxed),DECODED.load(Ordering::Relaxed),FAILED.load(Ordering::Relaxed) as u8)
}

struct Device {
    d:Driver,
    ctx:Handle,
    kernels:BTreeMap<&'static str,Handle>,
    weights:Address,
    scratch:Address,
    capacity:usize,
}
// Each submission claims the context on its calling thread under a mutex.
unsafe impl Send for Device {}
impl Drop for Device {
    fn drop(&mut self) { unsafe { (self.d.cuCtxDestroy_v2)(self.ctx); } }
}

impl Device {
    fn new(weights:&[f32])->Option<Self>{
        let d=Driver::load()?;
        let mut dev=0;
        let mut ctx=null_mut();
        let mut module=null_mut();
        let ptx=concat!(include_str!(concat!(env!("OUT_DIR"),"/frontend.ptx")),"\0");
        unsafe{
            check((d.cuInit)(0))?;
            check((d.cuDeviceGet)(&mut dev,0))?;
            let mut name=[0u8;256];
            if (d.cuDeviceGetName)(name.as_mut_ptr(),name.len() as i32,dev)==0 {
                let end=name.iter().position(|&b|b==0).unwrap_or(name.len());
                let _=ADAPTER.set(String::from_utf8_lossy(&name[..end]).into_owned());
            }
            check((d.cuCtxCreate_v2)(&mut ctx,0,dev))?;
            let mut s=Self{d,ctx,kernels:BTreeMap::new(),weights:0,scratch:0,capacity:0};
            check((s.d.cuModuleLoadData)(&mut module,ptx.as_ptr().cast()))?;
            for name in ["conv0","unfold","depth","linear","project","resize_rows","down",
                    "combine","position","scores","soft","normalize","gate","weighted","temporal",
                    "recurrence","prediction","joint"] {
                let key=std::ffi::CString::new(name).ok()?;
                let mut f=null_mut();
                check((s.d.cuModuleGetFunction)(&mut f,module,key.as_ptr().cast()))?;
                s.kernels.insert(name,f);
            }
            check((s.d.cuMemAlloc_v2)(&mut s.weights,size_of_val(weights)))?;
            check((s.d.cuMemcpyHtoD_v2)(s.weights,weights.as_ptr().cast(),size_of_val(weights)))?;
            check((s.d.cuCtxPopCurrent_v2)(&mut ctx))?;
            Some(s)
        }
    }

    fn dispatch(&mut self,p:&Plan,x:&[f32])->Option<Vec<f32>>{
        if x.len()!=p.sizes[0] || p.count>p.sizes[p.output]{return None}
        let mut total=0usize;
        let mut addr=[0;SLOTS];
        for (i,len) in p.sizes.iter().enumerate(){
            addr[i]=total as u64;
            total+=(len*4).next_multiple_of(256);
        }
        // All launch sizes are bounded by graph.rs before they reach the driver.
        if total>1024*1024*1024{return None}
        unsafe {
            if total>self.capacity {
                if self.capacity!=0 { check((self.d.cuMemFree_v2)(self.scratch))?; }
                check((self.d.cuMemAlloc_v2)(&mut self.scratch,total))?;
                self.capacity=total;
            }
            for a in &mut addr{*a+=self.scratch;}
            check((self.d.cuMemcpyHtoD_v2)(addr[0],x.as_ptr().cast(),size_of_val(x)))?;
            for op in &p.ops{
                // The driver copies 4-byte integer or 8-byte pointer arguments
                // from these little-endian Windows x64 slots at submission.
                let mut values=[0u64;12];
                if op.args.len()>values.len(){return None}
                for (v,arg) in values.iter_mut().zip(&op.args){
                    *v=match *arg{
                        Arg::Buffer(i)=>addr[i],Arg::Weight(n)=>self.weights+n as u64*4,
                        Arg::At(i,n)=>addr[i]+n as u64*4,Arg::Int(n)=>n as u64,
                    };
                }
                let mut args=values.each_mut().map(|v|from_mut(v).cast::<c_void>());
                let (bx,by)=if op.name=="linear"{(16,16)}else{(256,1)};
                check((self.d.cuLaunchKernel)(*self.kernels.get(op.name)?,op.grid.0 as u32,op.grid.1 as u32,1,
                      bx,by,1,0,null_mut(),args.as_mut_ptr(),null_mut()))?;
            }
            let mut y=vec![0.0f32;p.count];
            check((self.d.cuMemcpyDtoH_v2)(y.as_mut_ptr().cast(),addr[p.output],size_of_val(y.as_slice())))?;
            y.iter().all(|v|v.is_finite()).then_some(y)
        }
    }

    fn run(&mut self,p:&Plan,x:&[f32])->Option<Vec<f32>>{
        let mut ctx=null_mut();
        unsafe{check((self.d.cuCtxPushCurrent_v2)(self.ctx))?;}
        let y=self.dispatch(p,x);
        unsafe{check((self.d.cuCtxPopCurrent_v2)(&mut ctx))?;}
        y
    }
}

struct Runtime {layout:Layout, device:Mutex<Option<Device>>}
impl Runtime{
    fn submit(&self,p:Plan,x:&[f32])->Option<Vec<f32>>{
        let mut state=self.device.lock().ok()?;
        let y=state.as_mut()?.run(&p,x);
        if y.is_none(){FAILED.store(true,Ordering::Relaxed);*state=None;}
        y
    }
}
impl Accelerator for Runtime{
    fn encode(&self,x:&[f32],t:usize,lang:usize)->Option<Vec<f32>>{
        if lang!=self.layout.lang || FAILED.load(Ordering::Relaxed){return None}
        let y=self.submit(self.layout.encoder(t)?,x)?;
        ENCODED.fetch_add(1,Ordering::Relaxed);
        Some(y)
    }
    fn project(&self,name:&str,x:&[f32],rows:usize)->Option<Vec<f32>>{
        if FAILED.load(Ordering::Relaxed){return None}
        let y=self.submit(self.layout.projection(name,rows,x.len())?,x)?;
        if name=="joint"{DECODED.fetch_add(1,Ordering::Relaxed);}
        Some(y)
    }
}

fn similar(x:&[f32],y:&[f32],limit:f32)->bool{
    if x.len()!=y.len() || x.is_empty(){return false}
    let error=x.iter().zip(y).map(|(a,b)|(a-b).powi(2)).sum::<f32>();
    let norm=x.iter().map(|a|a*a).sum::<f32>();
    (error/norm.max(1e-10)).sqrt()<=limit
}

pub fn install(m:&mut Models,path:&Path,always:bool)->&'static str{
    if !supported(){return "cpu-unavailable"}
    let Some((layout,w))=m.network(path,"ru").ok().and_then(Layout::pack) else {return "cpu-model"};
    let Some(mut dev)=Device::new(&w) else{return "cpu-setup"};
    drop(w);
    let mut wins=0;
    for t in [161,512,512,512] {
        let x:Vec<_>=(0..t*80).map(|i|(i*97%313) as f32 *0.075-15.0).collect();
        let now=Instant::now();
        let expected=m.reference_encoder(&x,t,layout.lang);
        let cpu=now.elapsed();
        let now=Instant::now();
        let Some(y)=layout.encoder(t).and_then(|p|dev.run(&p,&x)) else{return "cpu-device"};
        if t==512 && now.elapsed()<cpu{wins+=1;}
        if !similar(&expected,&y,0.10){return "cpu-parity"}
    }
    let (a,b,c,d)=m.decoder_check(layout.lang);
    for (name,x,expected) in [("predict",a,b),("joint",c,d)]{
        let Some(y)=layout.projection(name,1,x.len()).and_then(|p|dev.run(&p,&x)) else{return "cpu-device"};
        if !similar(&expected,&y,0.05){return "cpu-parity"}
    }
    if !always && wins<2{return "cpu-speed"}
    m.accelerator(Box::new(Runtime{layout,device:Mutex::new(Some(dev))}));
    "cuda"
}
