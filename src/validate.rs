// Only built into Linux tests in CI.
use crate::graph::{Arg,Layout,Plan};
use std::ffi::CString;
use std::path::Path;
unsafe extern "C" {
    fn cpu_kernel(name:*const i8, blocks:i32, args:*const u64)->i32;
}
fn evaluate(plan:Plan, weights:&[f32],input:&[f32])->Vec<f32>{
    let mut buffers=plan.sizes.map(|n|vec![0f32;n]);
    buffers[0][..input.len()].copy_from_slice(input);
    let bases=buffers.each_mut().map(|b|b.as_mut_ptr() as u64);
    for op in &plan.ops {
        let args:Vec<_>=op.args.iter().map(|arg|match *arg{
            Arg::Weight(offset)=>weights[offset..].as_ptr() as u64,
            Arg::Int(i)=>i as u64,Arg::Buffer(slot)=>bases[slot],
        }).collect();
        let name=CString::new(op.name).unwrap();
        assert_eq!(unsafe{cpu_kernel(name.as_ptr(),op.grid.0 as i32,args.as_ptr())},1);
    }
    buffers[plan.output][..plan.count].to_vec()
}
#[test]
fn full_encoder_matches_russian_model(){
    let root=Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
    let file=root.join("en-ru-uk.tzf");
    let m=tinyasr::Models::load_file(&file,root.join("silero_vad.onnx")).unwrap();
    let (layout,weights)=Layout::pack(m.network(&file,"ru").unwrap()).unwrap();
    for t in [64,161,482]{
        let x:Vec<_>=(0..t*80).map(|i|(i*97%313) as f32 *0.075-15.0).collect();
        let expected=m.reference_encoder(&x,t,layout.lang);
        let y=evaluate(layout.encoder(t).unwrap(),&weights,&x);
        assert_eq!(y.len(),expected.len());
        let delta:f32=expected.iter().zip(&y).map(|(a,b)|(a-b).powi(2)).sum();
        let energy:f32=expected.iter().map(|a|a*a).sum();
        println!("Encoder {t} frames, relative RMS error {}",(delta/energy).sqrt());
        assert!((delta/energy).sqrt()<0.20);
    }
    for key in ["joiner.encoder_proj","joiner.output_linear","joiner.decoder_proj","joiner.duration_linear",
        "decoder.lstm.ih","decoder.lstm.hh","decoder.lstm_proj"]{
        let x=vec![0.4;512*4];
        let y=evaluate(layout.projection(key,4,x.len()).unwrap(),&weights,&x);
        assert!(y.iter().all(|v|v.is_finite()));
    }
}
