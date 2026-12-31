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
            Arg::At(i,n)=>bases[i]+4*n as u64,Arg::Int(i)=>i as u64,Arg::Buffer(slot)=>bases[slot],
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
    for t in [16,64,161,482,512]{
        let x:Vec<_>=(0..t*80).map(|i|(i*97%313) as f32 *0.075-15.0).collect();
        let expected=m.reference_encoder(&x,t,layout.lang);
        let y=evaluate(layout.encoder(t).unwrap(),&weights,&x);
        assert_eq!(y.len(),expected.len());
        let delta:f32=expected.iter().zip(&y).map(|(a,b)|(a-b).powi(2)).sum();
        let energy:f32=expected.iter().map(|a|a*a).sum();
        println!("Encoder {t} frames, relative RMS error {}",(delta/energy).sqrt());
        assert!((delta/energy).sqrt()<0.10);
    }
    let (a,b,c,d)=m.decoder_check(layout.lang);
    for (name,x,expected) in [("predict",a,b),("joint",c,d)]{
        let y=evaluate(layout.projection(name,1,x.len()).unwrap(),&weights,&x);
        let rel=(expected.iter().zip(&y).map(|(a,b)|(a-b).powi(2)).sum::<f32>()/
            expected.iter().map(|a|a*a).sum::<f32>()).sqrt();
        println!("Decoder {name} relative error {rel}");
        assert!(rel<0.05);
    }
}

// Replay a real speech waveform with the same model hooks and beam search as
// the desktop worker. No GPU is required for this indexing and wiring test.
use std::sync::{Arc,atomic::{AtomicUsize,Ordering}};

struct Simulated {
    layout: Layout,
    weights: Vec<f32>,
    calls: Arc<[AtomicUsize;3]>,
}

impl tinyasr::Accelerator for Simulated {
    fn encode(&self,x:&[f32],t:usize,lang:usize)->Option<Vec<f32>> {
        assert_eq!(lang,self.layout.lang);
        let plan=self.layout.encoder(t)?;
        self.calls[0].fetch_add(1,Ordering::Relaxed);
        Some(evaluate(plan,&self.weights,x))
    }
    fn project(&self,name:&str,x:&[f32],rows:usize)->Option<Vec<f32>> {
        let plan=self.layout.projection(name,rows,x.len())?;
        if name=="predict" {self.calls[1].fetch_add(1,Ordering::Relaxed);}
        if name=="joint" {self.calls[2].fetch_add(1,Ordering::Relaxed);}
        Some(evaluate(plan,&self.weights,x))
    }
}

#[test]
#[ignore = "requires a 16 kHz mono PCM16 speech fixture"]
fn russian_speech_replay(){
    let root=Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
    let file=root.join("en-ru-uk.tzf");
    let mut engine=crate::Engine::load(&file,root.join("silero_vad.onnx")).unwrap();
    let audio=std::fs::read(std::env::var("MANACOST_PCM").unwrap()).unwrap();
    let transcribe=|engine:&crate::Engine|{
        let mut job=engine.live("Поля сражений\nапать таверну\nтриплет",0.5,4).unwrap();
        for packet in audio.chunks(1280){job.push(packet).unwrap();}
        job.finish()
    };
    let original=transcribe(&engine);
    let (layout,weights)=Layout::pack(engine.0.network(&file,"ru").unwrap()).unwrap();
    let calls=Arc::new([AtomicUsize::new(0),AtomicUsize::new(0),AtomicUsize::new(0)]);
    engine.0.accelerator(Box::new(Simulated{layout,weights,calls:calls.clone()}));
    let output=transcribe(&engine);
    println!("Speech reference={original:?} graph={output:?} calls={calls:?}");
    assert!(calls.iter().all(|c|c.load(Ordering::Relaxed)>0));
    let words:Vec<_>=original.split_whitespace().collect();
    assert!(words.len()>=6 && output.split_whitespace().count()>=6);
    assert!(words.iter().filter(|w|output.contains(**w)).count()*4>=words.len()*3);
}
