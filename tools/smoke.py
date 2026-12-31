"""Integration with the actual worker. No microphone or private user audio."""

import json
import os
import struct
import subprocess
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
worker = ROOT / "target/release" / ("voice.exe" if os.name == "nt" else "voice")


def frame(cmd, payload=b""):
    return struct.pack("<cI", cmd, len(payload)) + payload


def main(engine):
    audio = bytes(32000)
    if len(sys.argv) > 1:
        with wave.open(sys.argv[1]) as w:
            assert (w.getframerate(), w.getsampwidth(), w.getnchannels()) == (16000, 2, 1)
            audio = w.readframes(w.getnframes())
    samples = b"".join(frame(b"A", audio[i : i + 3200]) for i in range(0, len(audio), 3200))
    hints = json.loads((ROOT / "data/bg_full.json").read_text(encoding="utf-8"))
    seq = frame(b"S") + frame(b"A", bytes(3200)) + frame(b"X")
    sys.path.insert(0, str(ROOT))
    from catalog import card_lines

    hints.extend(json.loads((ROOT / "data/constructed.json").read_text(encoding="utf-8")))
    hints.extend(card_lines().splitlines())
    profiles = (0, 64, 508, len(hints), len(hints))
    for size in profiles:
        seq += frame(b"S", "\n".join(hints[:size]).encode()) + frame(b"?") + samples + frame(b"F")
    seq += frame(b"Q")
    out = subprocess.run(
        [worker, ROOT / "models"],
        input=seq,
        stdout=subprocess.PIPE,
        timeout=90,
        check=True,
        env=os.environ | {"MANACOST_ENGINE": engine},
    ).stdout
    status = b"" if engine == "tiny" else b"giga"
    assert out.startswith(frame(b"R", status)), out[:50]
    out = out[5 + len(status) :]
    for size in profiles:
        op, n, accepted = struct.unpack_from("<cII", out)
        print("Graph", accepted, "/", size)
        assert op == b"C" and n == 4 and accepted == size
        out = out[9:]
        op, n = struct.unpack_from("<cI", out)
        assert op == b"T" and len(out) >= 5 + n
        text = out[5 : 5 + n].decode("utf-8")
        print(size, repr(text))
        if text and size:
            sys.path.insert(0, str(ROOT))
            from bg_text import format_bg

            print("Desktop", size, repr(format_bg(text)))
        assert bool(text.strip()) == (len(sys.argv) > 1)
        out = out[5 + n :]
    assert not out


if __name__ == "__main__":
    for name in ("giga", "tiny"):
        print("Engine", name)
        main(name)
