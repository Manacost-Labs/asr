"""Manacost ASR desktop. Mic runs only while recording. No microphone recordings are stored."""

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

from catalog import all_hints, spoken_forms

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
PROGRAM = "voice.exe" if os.name == "nt" else "voice"
WORKER = ROOT / PROGRAM if getattr(sys, "frozen", False) else ROOT / "target/release" / PROGRAM
GIGA = ROOT / "models/gigaam-v4-ctc.int8.onnx"
FULL = "Весь Hearthstone"
PLAIN = "Без подсказок"
RUSSIAN = "Русская речь"
BG = "Поля сражений"
PROFILES = {
    FULL: "bg_full.json",
    BG: "bg_full.json",
    "Базовый · 64": "bg_core_64.json",
    RUSSIAN: "",
    PLAIN: None,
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


def phrases(profile, personal="", learned=(), forms=None):
    """Hints for the worker. GigaAM also takes declined card names, TinyASR has no room for them."""
    name = PROFILES[profile]
    if name is None:
        return b""
    words = json.loads((ROOT / "data" / name).read_text(encoding="utf-8")) if name else []
    if profile == FULL:
        words.extend(json.loads((ROOT / "data/constructed.json").read_text(encoding="utf-8")))
    merged = {w.casefold(): w for w in words}
    merged.update(terms(personal))
    for word in learned:
        merged[word.casefold()] = word
    data = "\n".join(merged.values()).encode("utf-8")
    if profile not in (BG, FULL):
        return data
    category = "battlegrounds" if profile == BG else None
    if GIGA.is_file() if forms is None else forms:
        return data + b"\n" + spoken_forms(category).encode()
    return all_hints(data, category)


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


def write_frame(pipe, code, payload=b""):
    pipe.write(struct.pack("<cI", code, len(payload)) + payload)
    pipe.flush()


def transcribe_file(path, hints, stop, exchange, progress):
    """Feed bounded PCM blocks to the worker. Only finalized text is accumulated."""
    import miniaudio

    started = time.monotonic()
    size = 0
    pieces = []
    try:
        info = miniaudio.get_file_info(str(path))
        blocks = miniaudio.stream_file(str(path), nchannels=1, sample_rate=16000, frames_to_read=32000)
    except (OSError, miniaudio.MiniaudioError, ValueError) as exc:
        return ("file_error", f"Не удалось открыть аудиофайл. {exc}")
    exchange(b"D", hints)
    try:
        while not stop.is_set():
            try:
                block = next(blocks)
            except StopIteration:
                break
            except (OSError, miniaudio.MiniaudioError, ValueError) as exc:
                exchange(b"X", b"")
                return ("file_error", f"Ошибка декодирования аудио. {exc}")
            audio = bytes(block)
            if not audio:
                break
            size += len(audio)
            part = exchange(b"B", audio)
            if part:
                pieces.append(part)
            progress((size / 32000, info.duration, part))
        if stop.is_set():
            exchange(b"X", b"")
            return ("file_cancel", None)
        tail = exchange(b"E", b"")
        if tail:
            pieces.append(tail)
        return ("file_done", (" ".join(pieces), size / 32000, time.monotonic() - started))
    finally:
        blocks.close()


class Backend:
    def __init__(self, metal=False, cuda=False, force_cuda=False):
        self.commands = queue.SimpleQueue()
        self.events = queue.SimpleQueue()
        self.process = None
        self.idle_seconds = 120
        self.metal = metal
        self.cuda = cuda
        self.force_cuda = force_cuda
        self.closing = threading.Event()
        self.stop_file = threading.Event()
        threading.Thread(target=self.run, daemon=True).start()

    def send(self, code, payload=b""):
        self.commands.put((code, payload))

    def set_idle(self, seconds):
        self.commands.put(("idle", seconds))

    def import_file(self, path, hints):
        self.stop_file.clear()
        self.send(b"D", (path, hints))

    def close(self):
        self.closing.set()
        self.stop_file.set()
        self.send(b"Q")
        process = self.process
        if process is not None and process.poll() is None:
            process.terminate()

    def run(self):
        try:
            if not WORKER.is_file():
                raise RuntimeError("Движок не найден. Выполните cargo build --release.")
            args = [WORKER, ROOT / "models"]
            if self.cuda and sys.platform == "win32":
                args.append("--cuda-test" if self.force_cuda else "--cuda")
            elif self.metal:
                args.append("--metal")
            pending = None
            while not self.closing.is_set():
                self._serve(args, pending)
                self.process = None
                if self.closing.is_set():
                    return
                self.events.put(("sleep", None))
                # Waiting here costs no worker memory. Preserve the first command
                # and the FIFO order of audio arriving during a cold start.
                while True:
                    pending = self.commands.get()
                    if pending[0] == b"Q":
                        return
                    if pending[0] != "idle":
                        break
                    self.idle_seconds = pending[1]
                    if self.idle_seconds is None:
                        break
        except Exception as exc:
            if not self.closing.is_set():
                self.events.put(("error", str(exc)))

    def _serve(self, args, pending):
        with subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as p:
            self.process = p
            if self.closing.is_set():
                p.terminate()
                return

            def exchange(code, payload):
                write_frame(p.stdin, code, payload)
                if code in (b"B", b"E"):
                    return receive(p.stdout, b"L")

            try:
                device = receive(p.stdout, b"R")
                self.events.put(("resumed" if pending else "ready", device))
                if self.cuda:
                    write_frame(p.stdin, b"I")
                    name = receive(p.stdout, b"I")
                    if name:
                        self.events.put(("adapter", name))
                recording = False
                while not self.closing.is_set():
                    try:
                        code, data = pending or self.commands.get(
                            timeout=None if recording else self.idle_seconds
                        )
                    except queue.Empty:
                        return
                    pending = None
                    if code == "idle":
                        self.idle_seconds = data
                        continue
                    if code == b"S":
                        recording = True
                    elif code in (b"F", b"X"):
                        recording = False
                    if code == b"Q":
                        break
                    if code == b"D":
                        path, hints = data
                        event = transcribe_file(
                            path,
                            hints,
                            self.stop_file,
                            exchange,
                            lambda progress: self.events.put(("file_progress", progress)),
                        )
                        self.events.put(event)
                    elif code == b"P":
                        # Never leave unsolicited results in the pipe. Tag every preview
                        # so a cancelled utterance cannot overwrite the next one.
                        write_frame(p.stdin, b"P")
                        self.events.put(("preview", (data, receive(p.stdout, b"P"))))
                    else:
                        write_frame(p.stdin, code, data)
                        if code == b"F":
                            self.events.put(("text", receive(p.stdout, b"T")))
                    if device == "cuda" and code in (b"F", b"D"):
                        write_frame(p.stdin, b"G")
                        if receive(p.stdout, b"G").split()[-1] == "1":
                            device = "cpu"
                            self.events.put(("device_failed", None))
            finally:
                if p.poll() is None:
                    p.terminate()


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

    import context_lm
    import dictation_edit

    assert dictation_edit.polish("почему мы мы не апаем таверну") == "Почему мы не апаем таверну?"
    assert (
        dictation_edit.polish("сначала роллим потом апаем таверну стоп наоборот")
        == "Сначала апаем таверну, потом роллим."
    )
    assert context_lm.model()
    assert (
        context_lm.correct("Бранбронзебрат на Полях сражений.", bg=True)
        == "Бранн Бронзобород на Полях сражений."
    )
    assert context_lm.correct("Бармин Боб предлагает драконов.") == "Бармен Боб предлагает драконов."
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
    if data != struct.pack("<cI", b"R", 4) + b"giga" + b"T" + bytes(4):
        raise RuntimeError("Bundled engine failed to recognize silence")
