// Windows x64 only. Load the installed driver from System32, never the working directory.
// CUDA contexts own the module and allocations. No CUDA runtime or toolkit is linked.
use std::{ffi::{c_void, CStr}, ptr::{null_mut,from_mut}, mem::{size_of_val,transmute}};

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
    cuInit(u32), cuDeviceGet(*mut i32,i32),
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

pub struct Device {
    d:Driver,
    ctx:Handle,
    kernels:[Handle;4],
    w:[Address;12],
    buffers:[(Address,usize);7],
    hidden:u32,
}

// Device access is serialized by the caller. Push/pop the context on each calling thread.
unsafe impl Send for Device {}
impl Drop for Device {
    fn drop(&mut self) { unsafe { (self.d.cuCtxDestroy_v2)(self.ctx); } }
}

impl Device {
    pub fn new(weights:&[Vec<f32>], hidden:usize) -> Option<Self> {
        let d=Driver::load()?;
        let mut dev=0;
        let mut ctx=null_mut();
        let mut module=null_mut();
        let ptx=concat!(include_str!(concat!(env!("OUT_DIR"),"/frontend.ptx")),"\0");
        unsafe {
            check((d.cuInit)(0))?;
            check((d.cuDeviceGet)(&mut dev,0))?;
            check((d.cuCtxCreate_v2)(&mut ctx,0,dev))?;
            let mut s=Self{d,ctx,kernels:[null_mut();4],w:[0;12],buffers:[(0,0);7],hidden:hidden as u32};
            check((s.d.cuModuleLoadData)(&mut module,ptx.as_ptr().cast()))?;
            let names:[&CStr;4]=[c"conv0",c"unfold",c"depth",c"linear"];
            for (fun,name) in s.kernels.iter_mut().zip(names) {
                check((s.d.cuModuleGetFunction)(fun,module,name.as_ptr().cast()))?;
            }
            for (ptr,v) in s.w.iter_mut().zip(weights) {
                let bytes=size_of_val(v.as_slice());
                check((s.d.cuMemAlloc_v2)(ptr,bytes))?;
                check((s.d.cuMemcpyHtoD_v2)(*ptr,v.as_ptr().cast(),bytes))?;
            }
            check((s.d.cuCtxPopCurrent_v2)(&mut ctx))?;
            Some(s)
        }
    }

    fn launch(&self,k:usize,grid:(u32,u32),block:(u32,u32),args:&mut [Handle])->Option<()> {
        // cuLaunchKernel copies parameter values before returning. All buffers live
        // through the synchronous device-to-host copy at the end of dispatch.
        unsafe { check((self.d.cuLaunchKernel)(self.kernels[k],grid.0,grid.1,1,block.0,block.1,1,
            0,null_mut(),args.as_mut_ptr(),null_mut())) }
    }

    fn dispatch(&mut self,x:&[f32],t:u32,y:&mut [f32])->Option<()> {
        let t0=t-2;
        let t1=(t-5)/2+1;
        let rows=(t1-2)*19;
        let hidden=self.hidden;
        if x.len()!=t as usize*80 || y.len()!=rows as usize*128 { return None; }
        let lengths=[t*80,t0*640,t1*39*32,(t1*39*72).max(rows*288),rows*128,rows*128,rows*hidden];
        for ((addr,cap),need) in self.buffers.iter_mut().zip(lengths) {
            let bytes=need as usize*4;
            if *cap<bytes {
                unsafe {
                    if *addr!=0 { check((self.d.cuMemFree_v2)(*addr))?; }
                    check((self.d.cuMemAlloc_v2)(addr,bytes))?;
                }
                *cap=bytes;
            }
        }
        let [input,c0,c1,col,c2,dw,h]=self.buffers.map(|b|b.0);
        let w=self.w;
        unsafe { check((self.d.cuMemcpyHtoD_v2)(input,x.as_ptr().cast(),size_of_val(x)))?; }
        // Keep typed parameters on the stack, including 64-bit device addresses.
        macro_rules! run {
            ($k:expr,$grid:expr,$block:expr,$($arg:expr),+) => {{
                let mut values=[$($arg as u64),+];
                // Windows x64 is little endian. Driver reads 4 or 8 bytes per PTX parameter.
                let mut args=values.each_mut().map(|v|from_mut(v).cast::<c_void>());
                self.launch($k,$grid,$block,&mut args)?;
            }};
        }
        macro_rules! mat {
            ($a:expr,$wi:expr,$out:expr,$m:expr,$n:expr,$p:expr,$act:expr) => {
                run!(3,(($p+31)/32,($m+31)/32),(16,16),$a,w[$wi],w[$wi+1],$out,$m,$n,$p,$act)
            };
        }
        run!(0,(lengths[1].div_ceil(256),1),(256,1),input,w[0],w[1],c0,lengths[1]);
        let n=t1*39*72;
        run!(1,(n.div_ceil(256),1),(256,1),c0,col,n,8,80,2);
        mat!(col,2,c1,t1*39,72,32,2);
        let n=rows*288;
        run!(1,(n.div_ceil(256),1),(256,1),c1,col,n,32,39,1);
        mat!(col,4,c2,rows,288,128,2);
        run!(2,((rows*128).div_ceil(256),1),(256,1),c2,w[6],w[7],dw,rows);
        mat!(dw,8,h,rows,128,hidden,1);
        mat!(h,10,c2,rows,hidden,128,0);
        unsafe { check((self.d.cuMemcpyDtoH_v2)(y.as_mut_ptr().cast(),c2,size_of_val(y))) }
    }

    pub fn run(&mut self,x:&[f32],t:u32,y:&mut [f32])->Option<()> {
        let mut prev=null_mut();
        unsafe { check((self.d.cuCtxPushCurrent_v2)(self.ctx))?; }
        let status=self.dispatch(x,t,y);
        unsafe { check((self.d.cuCtxPopCurrent_v2)(&mut prev))?; }
        status
    }
}
