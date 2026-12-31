//! Framed, local stdin/stdout protocol. The model stays loaded between sessions.
//! Frame: one opcode, little-endian u32 payload size, then payload.
//! GigaAM serves every request when its file is installed, TinyASR otherwise.
use manacost_asr::{Dictation, Engine, append, giga, live::{Live, Speech}, pcm};
use std::io::{self, Read, Write};

enum Core { Tiny(Engine), Giga(Speech) }

enum Session<'a> { Tiny(Dictation<'a>), Giga(Live<'a>) }

enum File<'a> { Tiny(tinyasr::Transcription<'a>), Giga(Live<'a>) }

/// TinyASR has one lower weight and a limit on phrases. Drop declined names if GigaAM did not load.
fn short(hints: &str) -> String {
    hints.lines().filter(|l| !l.ends_with('\t'))
        .map(|l| if l.starts_with("\t\t") { &l[1..] } else { l }).collect::<Vec<_>>().join("\n")
}

impl Core {
    fn load(dir: &std::path::Path) -> Result<(Self, &'static str), String> {
        let file = dir.join(giga::FILE);
        let asked = std::env::var_os("MANACOST_ENGINE");
        if file.is_file() && asked.is_none_or(|v| v != "tiny") {
            match Speech::load(&file, &dir.join("silero_vad.onnx")) {
                Ok(speech) => return Ok((Self::Giga(speech), "giga")),
                Err(e) => eprintln!("GigaAM is unavailable, using TinyASR. {e}"),
            }
        }
        let model = dir.join("en-ru-uk.tzf");
        let mut engine = Engine::load(&model, dir.join("silero_vad.onnx"))?;
        let has = |name: &str| std::env::args_os().skip(2).any(|s| s == name);
        let force = cfg!(windows) && has("--cuda-test");
        let status = if force || has(if cfg!(windows) { "--cuda" } else { "--metal" }) { engine.device(&model, force) } else { "" };
        Ok((Self::Tiny(engine), status))
    }

    fn live(&self, hints: &str, beam: usize) -> Result<Session<'_>, String> {
        Ok(match self {
            Self::Tiny(e) => Session::Tiny(e.live(&short(hints), 0.5, beam)?),
            Self::Giga(s) => Session::Giga(s.live(hints)),
        })
    }

    fn file(&self, hints: &str, beam: usize) -> Result<File<'_>, String> {
        Ok(match self {
            Self::Tiny(e) => File::Tiny(e.file(&short(hints), beam)?),
            Self::Giga(s) => File::Giga(s.live(hints)),
        })
    }
}

impl Session<'_> {
    fn preview(&self) -> Result<String, String> { match self { Self::Tiny(s) => Ok(s.preview()), Self::Giga(s) => s.preview() } }
    fn accepted(&self) -> usize { match self { Self::Tiny(s) => s.accepted(), Self::Giga(s) => s.accepted() } }
    fn push(&mut self, data: &[u8]) -> Result<(), String> { match self { Self::Tiny(s) => s.push(data), Self::Giga(s) => s.push(data) } }
    fn finish(self) -> Result<String, String> { match self { Self::Tiny(s) => Ok(s.finish()), Self::Giga(mut s) => s.finish() } }
}

impl File<'_> {
    /// Text that became final after this block. An empty block ends the file.
    fn push(&mut self, data: &[u8]) -> Result<String, String> {
        match self {
            Self::Tiny(job) => {
                if data.is_empty() { job.finish(); } else { job.push(&pcm(data)?); }
                let mut piece = String::new();
                for words in job.by_ref() { append(&mut piece, words); }
                Ok(piece)
            }
            Self::Giga(job) => {
                if data.is_empty() { job.finish()?; } else { job.feed(&pcm(data)?)?; }
                Ok(job.take())
            }
        }
    }
}

fn run() -> Result<(), String> {
    let dir = std::env::args_os().nth(1).ok_or("Pass the models directory")?;
    let (core, status) = Core::load(std::path::Path::new(&dir))?;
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
        if n > (if matches!(header[0], b'S'|b'D') { 8_388_608 } else { 131_072 }) { return Err("Oversized input frame".into()); }
        let mut data = vec![0; n];
        input.read_exact(&mut data).map_err(|e| e.to_string())?;
        match header[0] {
            b'I' if n==0 => send(b'I',if let Core::Tiny(e)=&core {e.adapter()} else {""}.as_bytes())?,
            b'G' if n==0 => send(b'G',if let Core::Tiny(e)=&core {e.usage()} else {"0 0 0".into()}.as_bytes())?,
            b'V' if active.is_none() && file.is_none() && matches!(data.as_slice(), [4] | [8]) => {
                beam=data[0] as usize;
            }
            b'D' if active.is_none() && file.is_none() => {
                let hints=std::str::from_utf8(&data).map_err(|e|e.to_string())?;
                file=Some(core.file(hints,beam)?);
            }
            b'B' if n==0 => return Err("Expected audio".into()),
            b'B' | b'E' if file.is_some() => {
                let piece=file.as_mut().unwrap().push(if header[0]==b'E' {&[]} else {&data})?;
                send(b'L',piece.as_bytes())?;
                if header[0]==b'E' {file=None;}
            }
            b'S' if active.is_none() && file.is_none() => {
                let hints = std::str::from_utf8(&data).map_err(|e| e.to_string())?;
                active = Some(core.live(hints,beam)?);
            }
            b'P' if n==0 => {
                let draft=active.as_ref().ok_or("No session")?.preview()?;
                send(b'P',draft.as_bytes())?;
            }
            b'?' if n == 0 => {
                let count = active.as_ref().ok_or("No session")?.accepted();
                send(b'C', &(count as u32).to_le_bytes())?;
            }
            b'A' => active.as_mut().ok_or("No active session")?.push(&data)?,
            b'F' if n == 0 => {
                let result = active.take().ok_or("No active session")?.finish()?;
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
