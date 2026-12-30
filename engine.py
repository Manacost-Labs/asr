"""Manacost ASR desktop. Mic runs only while recording. No audio files."""

import array
import json
import os
import queue
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

from catalog import all_hints

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
PROGRAM = "voice.exe" if os.name == "nt" else "voice"
WORKER = ROOT / PROGRAM if getattr(sys, "frozen", False) else ROOT / "target/release" / PROGRAM
FULL = "Весь Hearthstone"
PLAIN = "Без подсказок"
BG = "Поля сражений · 454"
PROFILES = {
    FULL: "bg_full.json",
    BG: "bg_full.json",
    "Базовый · 64": "bg_core_64.json",
    "Без подсказок": None,
}
LIMIT = 120 * 32_000


PERSONAL = Path.home() / ".manacost-asr" / "terms.txt"


def terms(text):
    result = {}
    for value in text.splitlines():
        word = " ".join(value.split())
        if word:
            if len(word) > 80:
                raise ValueError("Одна подсказка должна быть короче 81 символа.")
            result.setdefault(word.casefold(), word)
    if len(result) > 1000:
        raise ValueError("Доступно до 1000 личных подсказок.")
    return result


def phrases(profile, personal="", learned=()):
    name = PROFILES[profile]
    if not name:
        return b""
    words = json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))
    merged = {w.casefold(): w for w in words}
    merged.update(terms(personal))
    for word in learned:
        merged[word.casefold()] = word
    data = "\n".join(merged.values()).encode("utf-8")
    return all_hints(data) if profile == FULL else data


def receive(pipe, expected):
    def exact(n):
        data = pipe.read(n)
        if len(data) != n:
            raise RuntimeError("Движок остановился. Проверьте файлы моделей.")
        return data

    code, size = struct.unpack("<cI", exact(5))
    if code != expected or size > 1_000_000:
        raise RuntimeError("Неверный ответ движка")
    return exact(size).decode("utf-8")


class Backend:
    def __init__(self):
        self.commands = queue.SimpleQueue()
        self.events = queue.SimpleQueue()
        self.process = None
        self.closing = threading.Event()
        threading.Thread(target=self.run, daemon=True).start()

    def send(self, code, payload=b""):
        self.commands.put((code, payload))

    def close(self):
        self.closing.set()
        self.send(b"Q")
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()

    def run(self):
        try:
            if not WORKER.is_file():
                raise RuntimeError("Движок не найден. Выполните cargo build --release.")
            with subprocess.Popen(
                [WORKER, ROOT / "models"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ) as p:
                self.process = p
                if self.closing.is_set():
                    p.terminate()
                    return
                try:
                    receive(p.stdout, b"R")
                    self.events.put(("ready", ""))
                    while True:
                        code, data = self.commands.get()
                        if code == b"Q":
                            break
                        p.stdin.write(struct.pack("<cI", code, len(data)) + data)
                        p.stdin.flush()
                        if code == b"F":
                            self.events.put(("text", receive(p.stdout, b"T")))
                finally:
                    if p.poll() is None:
                        p.terminate()
        except Exception as exc:
            self.events.put(("error", str(exc)))


class Capture:
    def __init__(self, send):
        self.send = send
        self.device = None
        self.active = False
        self.size = 0
        self.level = 0
        self.last_packet = 0.0

    def chunks(self):
        while True:
            samples = yield
            if not self.active or self.size >= LIMIT:
                continue
            self.last_packet = time.monotonic()
            data = bytes(samples)[: LIMIT - self.size]
            if not data:
                continue
            self.level = max(map(abs, array.array("h", data)), default=0) / 32768
            self.size += len(data)
            self.send(b"A", data)

    def start(self, hints, factory=None, device_id=None):
        if self.device is not None:
            raise RuntimeError("Запись уже идёт")
        if factory is None:
            import miniaudio

            factory = miniaudio.CaptureDevice
        self.device = factory(nchannels=1, sample_rate=16000, buffersize_msec=40, device_id=device_id)
        self.size = self.level = 0
        self.last_packet = time.monotonic()
        gen = self.chunks()
        next(gen)
        self.active = True
        self.send(b"S", hints)
        try:
            self.device.start(gen)
        except Exception:
            self.stop(cancel=True)
            raise

    def stop(self, cancel=False):
        if self.device is None:
            return False
        self.active = False
        device, self.device = self.device, None
        try:
            device.close()  # waits for the audio callback to finish
        except Exception:
            self.send(b"X")
            raise
        submit = not cancel and self.size >= 6400
        self.send(b"F" if submit else b"X")
        return submit


def bundle_check():
    """Exercise all bundled resources without creating an audio device."""
    import miniaudio

    assert miniaudio.CaptureDevice
    hints = phrases(next(iter(PROFILES)))
    wire = (
        struct.pack("<cI", b"S", len(hints))
        + hints
        + struct.pack("<cI", b"A", 16000)
        + bytes(16000)
        + struct.pack("<cI", b"F", 0)
        + struct.pack("<cI", b"Q", 0)
    )
    data = subprocess.run(
        [WORKER, ROOT / "models"], input=wire, stdout=subprocess.PIPE, timeout=60, check=True
    ).stdout
    if data != b"R" + bytes(4) + b"T" + bytes(4):
        raise RuntimeError("Bundled engine failed to recognize silence")
