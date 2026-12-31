"""Integration check for partial, file, abort and optional Metal protocols."""

import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

from engine import FULL, ROOT, WORKER, Backend, phrases, receive
from tools.smoke import frame


def exercise(p, audio, spoken, engine):
    def send(code, data=b""):
        p.stdin.write(frame(code, data))
        p.stdin.flush()

    device = receive(p.stdout, b"R") or "cpu"
    send(b"I")
    print("Device", device, receive(p.stdout, b"I"))
    if engine == "giga":
        assert device == "giga"
    elif sys.platform == "win32":
        assert device in (
            "cuda",
            "cpu-unavailable",
            "cpu-setup",
            "cpu-parity",
            "cpu-speed",
            "cpu-device",
            "cpu-model",
        )
    send(b"V", bytes([8]))
    hints = phrases(FULL)
    send(b"D", hints)
    send(b"B", bytes(32000))
    assert not receive(p.stdout, b"L")
    send(b"X")
    send(b"S", hints)
    drafts = []
    for i in range(0, len(audio), 10240):
        send(b"A", audio[i : i + 10240])
        send(b"P")
        text = receive(p.stdout, b"P")
        if text and (not drafts or text != drafts[-1]):
            drafts.append(text)
    send(b"F")
    final = receive(p.stdout, b"T")
    assert bool(drafts) == spoken and bool(final) == spoken
    send(b"G")
    usage = list(map(int, receive(p.stdout, b"G").split()))
    assert len(usage) == 3 and (device == "cuda" or usage == [0, 0, 0])
    print("Live drafts", len(drafts), "final", repr(final))
    send(b"D", hints)
    pieces = []
    for i in range(0, len(audio), 64000):
        send(b"B", audio[i : i + 64000])
        pieces.append(receive(p.stdout, b"L"))
    send(b"E")
    pieces.append(receive(p.stdout, b"L"))
    assert any(pieces) == spoken
    print("File", repr(" ".join(filter(None, pieces))))
    send(b"S")
    send(b"P")
    assert receive(p.stdout, b"P") == ""
    send(b"X")
    send(b"Q")


if __name__ == "__main__":
    audio = bytes(64000)
    if len(sys.argv) > 1:
        with wave.open(sys.argv[1]) as w:
            audio = w.readframes(w.getnframes())
    for engine in ("giga", "tiny"):
        with subprocess.Popen(
            [WORKER, ROOT / "models", "--cuda" if sys.platform == "win32" else "--metal"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=os.environ | {"MANACOST_ENGINE": engine},
        ) as p:
            exercise(p, audio, len(sys.argv) > 1, engine)
            assert p.wait(timeout=45) == 0

    if len(sys.argv) > 1:
        from benchmark import Trial, compare

        trial = Trial()
        trial.run(audio, phrases(FULL), 4, False)
        events = list(iter(trial.events.get, ("done", None)))
        assert not any(k == "skip" for k, _ in events), events
        (reading,) = [v for k, v in events if k == "result"]
        assert reading.raw and reading.seconds > 0
        score = compare(
            "На полях сражений мы не будем апать таверну. Сейчас лучше собрать триплет.", reading.raw
        )
        print("Mic test replay", reading.device, reading.speed, "WER", score.wer)
    # Exercise the actual Python transport and decoding in a long, bounded-memory job.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "long.wav"
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes(audio)
            for _ in range(125):
                out.writeframes(bytes(32000))
            out.writeframes(audio)
        backend = Backend()
        try:
            assert backend.events.get(timeout=60)[0] == "ready"
            backend.import_file(path, phrases(FULL))
            count = 0
            while True:
                k, value = backend.events.get(timeout=90)
                if k == "file_progress":
                    count += 1
                else:
                    assert k == "file_done", (k, value)
                    transcript, duration, elapsed = value
                    assert duration > 120 and bool(transcript) == (len(sys.argv) > 1) and count > 60
                    if len(sys.argv) > 1:
                        assert len(transcript.split()) >= 2
                    print("Long file", duration, "seconds,", count, "blocks", repr(transcript))
                    break
            # Force idle eviction after file work and send all frames before
            # the replacement worker is ready, as during a quick utterance.
            backend.set_idle(0.1)
            assert backend.events.get(timeout=30)[0] == "sleep"
            assert backend.process is None
            backend.send(b"V", bytes([4]))
            backend.send(b"S", b"")
            backend.send(b"A", bytes(16000))
            backend.send(b"F")
            assert backend.events.get(timeout=60)[0] == "resumed"
            assert backend.events.get(timeout=60) == ("text", "")
            print("Worker unloaded and resumed with buffered audio")
        finally:
            backend.close()
