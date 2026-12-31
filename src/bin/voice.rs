//! Framed, local stdin/stdout protocol. The model stays loaded between sessions.
//! Frame: one opcode, little-endian u32 payload size, then payload.
use manacost_asr::{Engine,append,pcm};
use std::io::{self, Read, Write};

fn run() -> Result<(), String> {
    let dir = std::env::args_os().nth(1).ok_or("Pass the models directory")?;
    let dir = std::path::Path::new(&dir);
    let model=dir.join("en-ru-uk.tzf");
    let mut engine = Engine::load(&model, dir.join("silero_vad.onnx"))?;
    let force=cfg!(windows) && std::env::args_os().skip(2).any(|s|s=="--cuda-test");
    let status=if force || std::env::args_os().skip(2).any(|s| s==if cfg!(windows) {"--cuda"} else {"--metal"}) {
        engine.device(&model,force)
    } else { "" };
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut beam=4;
    let mut active = None;
    let mut file=None;
    let mut send = |code: u8, data: &[u8]| -> Result<(), String> {
        output.write_all(&[code])
            .and_then(|_| output.write_all(&(data.len() as u32).to_le_bytes()))
            .and_then(|_| output.write_all(data))
            .and_then(|_| output.flush()).map_err(|e| e.to_string())
    };
    send(b'R', status.as_bytes())?;
    let mut header = [0; 5];
    loop {
        if input.read(&mut header[..1]).map_err(|e| e.to_string())? == 0 { break; }
        input.read_exact(&mut header[1..]).map_err(|e| e.to_string())?;
        let n = u32::from_le_bytes(header[1..].try_into().unwrap()) as usize;
        if n > (if matches!(header[0], b'S'|b'D') { 2_097_152 } else { 131_072 }) { return Err("Oversized input frame".into()); }
        let mut data = vec![0; n];
        input.read_exact(&mut data).map_err(|e| e.to_string())?;
        match header[0] {
            b'I' if n==0 => send(b'I',engine.adapter().as_bytes())?,
            b'G' if n==0 => send(b'G',engine.usage().as_bytes())?,
            b'V' if active.is_none() && file.is_none() && matches!(data.as_slice(), [4] | [8]) => {
                beam=data[0] as usize;
            }
            b'D' if active.is_none() && file.is_none() => {
                let hints=std::str::from_utf8(&data).map_err(|e|e.to_string())?;
                file=Some(engine.file(hints,beam)?);
            }
            b'B' | b'E' if file.is_some() => {
                let job=file.as_mut().unwrap();
                if header[0]==b'E' { job.finish(); } else { job.push(&pcm(&data)?); }
                let mut piece=String::new();
                for words in job.by_ref() { append(&mut piece,words); }
                send(b'L',piece.as_bytes())?;
                if header[0]==b'E' {file=None;}
            }
            b'S' if active.is_none() && file.is_none() => {
                let hints = std::str::from_utf8(&data).map_err(|e| e.to_string())?;
                active = Some(engine.live(hints, 0.5,beam)?);
            }
            b'P' if n==0 => {
                let draft=active.as_ref().ok_or("No session")?.preview();
                send(b'P',draft.as_bytes())?;
            }
            b'?' if n == 0 => {
                let count = active.as_ref().ok_or("No session")?.accepted();
                send(b'C', &(count as u32).to_le_bytes())?;
            }
            b'A' => active.as_mut().ok_or("No active session")?.push(&data)?,
            b'F' if n == 0 => {
                let result = active.take().ok_or("No active session")?.finish();
                send(b'T', result.as_bytes())?;
            }
            b'X' if n == 0 => { active = None; file=None; }
            b'Q' if n == 0 => break,
            _ => return Err("Unexpected command".into()),
        }
    }
    Ok(())
}

fn main() -> Result<(), String> { run() }
