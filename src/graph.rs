// Full-context Zipformer2 for the pinned en-ru-uk model. Build a checked launch
// list before submitting anything. A slot can be reused once its consumers finish.
use std::collections::BTreeMap;
use tinyasr::Network;

pub const SLOTS:usize=17;
#[derive(Clone,Copy,Debug)]
pub enum Arg { Buffer(usize), At(usize,usize), Weight(usize), Int(usize) }
use Arg::{Buffer as B, Weight as W, Int as I};
pub struct Op { pub name:&'static str, pub grid:(usize,usize), pub args:Vec<Arg> }
pub struct Plan {
    pub sizes:[usize;SLOTS],
    pub ops:Vec<Op>,
    pub output:usize,
    pub count:usize
}

const STEM:&str="encoder_embed";
const RES:usize=8;
const STACK:usize=9;
const POS:usize=10;
const ATTN:usize=11;
const FINAL:usize=12;
const H:usize=13;
const V:usize=14;
const Y:usize=15;
const Z:usize=16;

pub struct Layout {
    fields:BTreeMap<String,(usize,usize)>,
    pub lang:usize,
    pub outputs:usize,
}

fn repack(v:&mut [f32], cols:usize, perm:impl Fn(usize)->usize){
    for row in v.chunks_exact_mut(cols) {
        let copy=row.to_owned();
        for (i,x) in row.iter_mut().enumerate(){ *x=copy[perm(i)]; }
    }
}

impl Layout {
    pub fn pack(mut net:Network)->Option<(Self,Vec<f32>)>{
        for (key,n) in [("n_stacks",6),("pos_dim",48),("context",2),("decoder_dim",512),("joiner_dim",512)] {
            if net.config.get(key)!=Some(&n){return None}
        }
        let m=&mut net.weights;
        for (k,c) in [(4,8),(7,32)] {
            repack(m.get_mut(&format!("{STEM}.conv.{k}.weight"))?,9*c,|i|i%c*9+i/c);
        }
        repack(m.get_mut("encoder_embed.out.weight")?,19*128,|i|i%128*19+i/128);
        for (key,values) in m.iter_mut(){
            if key.ends_with("downsample.bias")||key=="encoder.downsample_output.bias" {
                let peak=values.iter().copied().reduce(f32::max)?;
                let sum=values.iter().map(|x|(x-peak).exp()).sum::<f32>();
                for v in values {*v=(*v-peak).exp()/sum;}
            }
        }
        // Keep the exact language-specific allowed token order used by CPU search.
        for (suffix,n) in [("weight",512),("bias",1)] {
            let raw=m.get_mut(&format!("joiner.output_linear.{suffix}"))?;
            let mut rows=Vec::new();
            for id in &net.ids {
                let start=*id as usize*n;
                rows.extend_from_slice(raw.get(start..start+n)?);
            }
            *raw=rows;
        }
        let lang=m.get("lang_embed.weight")?.get(net.lang*192..(net.lang+1)*192)?.to_vec();
        m.insert("ru".into(),lang);
        for key in ["ih","hh"] {
            let w=m.remove(&format!("decoder.lstm.weight_{key}_l0"))?;
            m.insert(format!("decoder.lstm.{key}.weight"),w);
        }
        let mut b=m.remove("decoder.lstm.bias_ih_l0")?;
        for (v,w) in b.iter_mut().zip(m.remove("decoder.lstm.bias_hh_l0")?) {*v+=w;}
        m.insert("decoder.lstm.ih.bias".into(),b);
        let a=m.remove("decoder.lstm.ih.weight")?;
        let b=m.remove("decoder.lstm.hh.weight")?;
        if a.len()!=2048*512||b.len()!=a.len(){return None}
        let mut both=Vec::with_capacity(a.len()*2);
        for (x,y) in a.chunks_exact(512).zip(b.chunks_exact(512)){
            both.extend_from_slice(x); both.extend_from_slice(y);
        }
        m.insert("gates.weight".into(),both);
        let gate_bias=m.remove("decoder.lstm.ih.bias")?;
        m.insert("gates.bias".into(),gate_bias);
        let lang=if let Some(ld)=m.get("lang_dec.weight"){
            ld.get(net.lang*512..(net.lang+1)*512)?.to_vec()
        }else{vec![0.;512]};
        m.insert("lang_dec".into(),lang);
        for part in ["weight","bias"]{
            let mut rows=m.remove(&format!("joiner.output_linear.{part}"))?;
            rows.extend(m.remove(&format!("joiner.duration_linear.{part}"))?);
            m.insert(format!("joint.{part}"),rows);
        }
        m.insert("zero".into(),vec![0.;4096]);
        let mut fields=BTreeMap::new();
        let mut flat=Vec::with_capacity(m.values().map(Vec::len).sum());
        for (name,data) in std::mem::take(m) {
            fields.insert(name,(flat.len(),data.len()));
            flat.extend_from_slice(&data);
        }
        let layout=Self{fields,lang:net.lang,outputs:net.ids.len()};
        Some((layout,flat))
    }

    fn w(&self,key:&str,n:usize)->Option<Arg>{
        let &(offset,len)=self.fields.get(key)?;
        (len==n).then_some(W(offset))
    }

    pub fn projection(&self,key:&str,rows:usize,len:usize)->Option<Plan>{
        if rows==0 || rows>4096 {return None}
        let n=rows*512;
        match key {
            "predict" if rows<=8 && len==4*n=>{
                let mut p=Plan::new(len,6,3*n);
                p.mat(self,"gates",0,1,rows,1024,2048,3)?;
                p.flat("recurrence",6,n,vec![B(0),B(1),Arg::At(6,n),I(rows)]);
                p.sizes[6]=3*n;
                p.mat(self,"decoder.lstm_proj",6,2,rows,512,512,3)?;
                p.ops.last_mut()?.args[0]=Arg::At(6,n);
                p.flat("prediction",3,n,vec![B(0),B(2),self.w("decoder.conv.weight",4096)?,
                    self.w("decoder.lstm_gate_m.g",1)?,self.w("lang_dec",512)?,B(3),I(rows)]);
                p.mat(self,"joiner.decoder_proj",3,6,rows,512,512,3)?;
                Some(p)
            }
            "joint" if rows<=8 && len==512+n=>{
                let mut p=Plan::new(len,2,rows*(self.outputs+5));
                p.flat("joint",1,n,vec![B(0),B(1),I(rows)]);
                p.mat(self,"joint",1,2,rows,512,self.outputs+5,3)?;
                Some(p)
            }
            "joiner.encoder_proj" if len==n=>{
                let mut p=Plan::new(len,1,n);
                p.mat(self,key,0,1,rows,512,512,3)?;
                Some(p)
            }
            _=>None,
        }
    }

    pub fn encoder(&self,frames:usize)->Option<Plan>{
        if !(16..=4096).contains(&frames){return None}
        let t1=(frames-5)/2+1;
        let t=t1-2;
        let rows=t*19;
        let mut p=Plan::new(frames*80,7,t.div_ceil(2)*512);
        let n=(frames-2)*640;
        p.flat("conv0",1,n,vec![B(0),self.w("encoder_embed.conv.0.weight",72)?,self.w("encoder_embed.conv.0.bias",8)?,B(1),I(n)]);
        for (idx,src,dst,c,width,stride,r,out) in [(4,1,2,8,80,2,t1*39,32),(7,2,4,32,39,1,rows,128)] {
            let n=r*c*9;
            p.flat("unfold",3,n,vec![B(src),B(3),I(n),I(c),I(width),I(stride)]);
            p.mat(self,&format!("{STEM}.conv.{idx}"),3,dst,r,9*c,out,2)?;
        }
        p.flat("depth",5,rows*128,vec![B(4),self.w("encoder_embed.convnext.depthwise_conv.weight",128*49)?,
            self.w("encoder_embed.convnext.depthwise_conv.bias",128)?,B(5),I(rows)]);
        p.mat(self,"encoder_embed.convnext.pointwise_conv1",5,6,rows,128,384,1)?;
        p.mat(self,"encoder_embed.convnext.pointwise_conv2",6,4,rows,384,128,0)?;
        p.mat(self,"encoder_embed.out",4,1,t,2432,192,3)?;
        p.norm(self,"encoder_embed.out_norm",1,t,192,true)?;
        let mut prev=192;
        // The second half of a wide stack's output is retained when the next
        // stack is narrower. At each step overwrite just the active prefix.
        for (s,(d,layers,ds,heads,k)) in [(192,2,1,4,31),(256,2,2,4,31),(384,3,4,4,15),
            (512,3,8,8,15),(384,3,4,4,15),(256,2,2,4,31)].into_iter().enumerate() {
            let base=format!("encoder.encoders.{s}");
            let m=t.div_ceil(ds);
            p.resize(1,STACK,t,prev,d,false);
            if ds==1 {p.resize(STACK,2,t,d,d,false);}
            else {p.down(self,&format!("{base}.downsample.bias"),STACK,2,t,d,ds)?;}
            let n=(2*m-1)*48;
            p.flat("position",POS,n,vec![B(POS),I(m),I(48)]);
            for i in 0..layers {
                let inner=if ds==1{""}else{".encoder"};
                let key=format!("{base}{inner}.layers.{i}");
                p.layer(self,&key,m,d,heads,k)?;
            }
            if ds==1 {p.resize(2,1,t,d,d,false);}
            else {p.combine(self,&format!("{base}.out_combiner.bypass_scale"),STACK,2,1,t,d,ds)?;}
            p.resize(1,FINAL,t,d,512,true);
            prev=d;
        }
        p.down(self,"encoder.downsample_output.bias",FINAL,7,t,512,2)?;
        Some(p)
    }
}

impl Plan {
    fn new(input:usize,output:usize,count:usize)->Self{
        let mut sizes=[0;SLOTS];sizes[0]=input;
        Self{ops:vec![],sizes,output,count}
    }
    fn add(&mut self,name:&'static str,dst:usize,n:usize,grid:(usize,usize),args:Vec<Arg>){
        self.sizes[dst]=self.sizes[dst].max(n);
        self.ops.push(Op{name,grid,args});
    }
    fn flat(&mut self,name:&'static str,dst:usize,n:usize,args:Vec<Arg>){
        self.add(name,dst,n,(n.div_ceil(256),1),args);
    }
    fn resize(&mut self,x:usize,y:usize,t:usize,d:usize,n:usize,merge:bool){
        self.flat("resize_rows",y,t*n,vec![B(x),B(y),I(t),I(d),I(n),I(merge as usize)]);
    }
    fn combine(&mut self,l:&Layout,name:&str,a:usize,x:usize,y:usize,t:usize,d:usize,ds:usize)->Option<()>{
        self.flat("combine",y,t*d,vec![B(a),B(x),l.w(name,d)?,B(y),I(t),I(d),I(ds)]);
        Some(())
    }
    fn down(&mut self,l:&Layout,name:&str,x:usize,y:usize,t:usize,d:usize,ds:usize)->Option<()>{
        self.flat("down",y,t.div_ceil(ds)*d,vec![B(x),B(y),l.w(name,ds)?,I(t),I(d),I(ds)]);
        Some(())
    }
    fn norm(&mut self,l:&Layout,key:&str,x:usize,t:usize,d:usize,add:bool)->Option<()>{
        self.add("normalize",x,t*d,(t,1),vec![B(x),l.w(&format!("{key}.bias"),d)?,
            l.w(&format!("{key}.log_scale"),1)?,l.w("ru",192)?,I(d),I(add as usize)]);
        Some(())
    }
    fn mat(&mut self,l:&Layout,key:&str,x:usize,y:usize,m:usize,k:usize,n:usize,act:usize)->Option<()>{
        let bias=if key.ends_with("linear_pos")||key=="decoder.lstm.hh"||key=="decoder.lstm_proj" {
            if n>4096{return None} l.w("zero",4096)?
        }else{l.w(&format!("{key}.bias"),n)?};
        let args=vec![B(x),l.w(&format!("{key}.weight"),n*k)?,bias,B(y),I(m),I(k),I(n),I(act)];
        if m<=8 && act==3 {
            self.add("project",y,m*n,((m*n).div_ceil(8),1),args);
        }else{
            self.add("linear",y,m*n,(n.div_ceil(32),m.div_ceil(32)),args);
        }
        Some(())
    }
    fn layer(&mut self,l:&Layout,key:&str,t:usize,d:usize,heads:usize,k:usize)->Option<()>{
        self.resize(2,RES,t,d,d,false);
        self.mat(l,&format!("{key}.self_attn_weights.in_proj"),2,H,t,d,heads*68,3)?;
        self.mat(l,&format!("{key}.self_attn_weights.linear_pos"),POS,V,2*t-1,48,heads*4,3)?;
        self.flat("scores",ATTN,t*t*heads,vec![B(H),B(V),B(ATTN),I(t),I(heads),I(32),I(4)]);
        self.add("soft",ATTN,t*t*heads,(t*heads,1),vec![B(ATTN),I(t)]);
        for stage in 1..=3 {
            let ff=format!("{key}.feed_forward{stage}");
            let hidden=l.fields.get(&format!("{ff}.in_proj.bias"))?.1;
            if hidden==0||hidden>4096{return None}
            self.mat(l,&format!("{ff}.in_proj"),2,H,t,d,hidden,1)?;
            self.mat(l,&format!("{ff}.out_proj"),H,2,t,hidden,d,0)?;
            if stage==3{break;}
            if stage==1 {
                let nl=format!("{key}.nonlin_attention");
                let r=3*d/4;
                self.mat(l,&format!("{nl}.in_proj"),2,Z,t,d,3*r,3)?;
                self.flat("gate",V,t*r,vec![B(Z),B(V),I(t),I(r),I(1)]);
                self.flat("weighted",Y,t*r,vec![B(ATTN),B(V),B(Z),B(Y),I(t),I(r),I(1),I(1)]);
                self.mat(l,&format!("{nl}.out_proj"),Y,2,t,r,d,0)?;
            }else{
                self.combine(l,&format!("{key}.bypass_mid.bypass_scale"),RES,2,2,t,d,1)?;
            }
            let sa=format!("{key}.self_attn{stage}");
            let r=heads*12;
            self.mat(l,&format!("{sa}.in_proj"),2,V,t,d,r,3)?;
            self.flat("weighted",Y,t*r,vec![B(ATTN),B(V),B(V),B(Y),I(t),I(r),I(heads),I(0)]);
            self.mat(l,&format!("{sa}.out_proj"),Y,2,t,r,d,0)?;
            let conv=format!("{key}.conv_module{stage}");
            self.mat(l,&format!("{conv}.in_proj"),2,H,t,d,d*2,3)?;
            self.flat("gate",V,t*d,vec![B(H),B(V),I(t),I(d),I(0)]);
            let dw=|s:&str,n|l.w(&format!("{conv}.depthwise_conv.{s}"),n);
            self.flat("temporal",Y,t*d,vec![B(V),dw("causal_conv.weight",d*(k/2+1))?,dw("causal_conv.bias",d)?,
                dw("chunkwise_conv.weight",d*k)?,dw("chunkwise_conv.bias",d)?,dw("chunkwise_conv_scale",d*k*2)?,
                B(Y),I(t),I(d),I(k)]);
            self.mat(l,&format!("{conv}.out_proj"),Y,2,t,d,d,0)?;
        }
        self.norm(l,&format!("{key}.norm"),2,t,d,false)?;
        self.combine(l,&format!("{key}.bypass.bypass_scale"),RES,2,2,t,d,1)
    }
}
