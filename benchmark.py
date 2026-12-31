"""Private in-memory A/B test using the same PCM and recognizer as normal dictation."""

import array
import math
import queue
import re
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass

from engine import ROOT, WORKER, receive, write_frame


def words(text):
    return re.findall(r"[а-яa-z0-9]+", text.casefold().replace("ё", "е"))


@dataclass(frozen=True)
class Score:
    total: int
    differences: tuple

    @property
    def wer(self):
        return len(self.differences) / self.total


def compare(reference, text):
    """Minimum word edits with a concrete, human-readable alignment."""
    a, b = words(reference), words(text)
    if not a or len(a) > 100 or len(b) > 1000:
        raise ValueError("Для теста нужен образец от 1 до 100 слов.")
    grid = [list(range(len(b) + 1))]
    for i, x in enumerate(a, 1):
        col = [i]
        for j, y in enumerate(b, 1):
            col.append(min(col[-1] + 1, grid[-1][j] + 1, grid[-1][j - 1] + int(x != y)))
        grid.append(col)
    i, j = len(a), len(b)
    errors = []
    while i or j:
        if i and j and a[i - 1] == b[j - 1]:
            i -= 1
            j -= 1
        elif i and j and grid[i][j] == grid[i - 1][j - 1] + 1:
            errors.append(f"{a[i - 1]} → {b[j - 1]}")
            i -= 1
            j -= 1
        elif i and grid[i][j] == grid[i - 1][j] + 1:
            errors.append("пропуск «" + a[i - 1] + "»")
            i -= 1
        else:
            errors.append("лишнее «" + b[j - 1] + "»")
            j -= 1
    return Score(len(a), tuple(reversed(errors)))


def signal_info(pcm):
    samples = array.array("h", pcm)
    if len(samples) < 8000:
        raise ValueError("Слишком короткая запись. Прочитайте фразу целиком.")
    peak = max(map(abs, samples))
    if peak < 65:
        raise ValueError("Почти тишина. Выберите другой микрофон или проверьте его громкость.")
    clipped = sum(abs(x) >= 32760 for x in samples)
    db = 20 * math.log10(peak / 32768)
    warning = ""
    if clipped >= max(3, len(samples) * 0.0001):
        warning = "Перегрузка. Уменьшите усиление микрофона."
    elif db < -24:
        warning = "Тихий сигнал. Подвиньте микрофон ближе."
    return db, warning


@dataclass(frozen=True)
class Reading:
    device: str
    raw: str
    seconds: float
    duration: float
    encodes: int
    decodes: int

    @property
    def speed(self):
        return self.duration / max(self.seconds, 1e-6)


REASONS = {
    "giga": "GigaAM работает на CPU и не использует CUDA.",
    "cpu-unavailable": "Драйвер NVIDIA или совместимая видеокарта не найдены.",
    "cpu-setup": "Не удалось запустить CUDA. Проверьте драйвер NVIDIA.",
    "cpu-parity": "Результат проверки CUDA отличается от CPU. Выбран CPU.",
    "cpu-device": "Видеокарта не прошла проверку вычислений.",
    "cpu-model": "Формат модели не поддерживается GPU.",
    "cpu-speed": "На контрольном примере CPU был быстрее.",
}


def transcribe(proc, audio, hints, cancel):
    if cancel.is_set():
        raise InterruptedError()
    write_frame(proc.stdin, b"S", hints)
    # Match the 40 ms packet size of Capture. No artificial real-time waits.
    for i in range(0, len(audio), 1280):
        if cancel.is_set():
            raise InterruptedError()
        write_frame(proc.stdin, b"A", audio[i : i + 1280])
    write_frame(proc.stdin, b"F")
    return receive(proc.stdout, b"T")


class Trial:
    def __init__(self):
        self.events = queue.SimpleQueue()
        self.stopped = threading.Event()
        self.proc = None
        self.timeout = False

    def stop(self):
        self.stopped.set()
        self.kill()

    def kill(self):
        p = self.proc
        if p is not None and p.poll() is None:
            try:
                p.terminate()
            except OSError:
                pass

    def expired(self):
        self.timeout = True
        self.kill()

    def start(self, audio, hints, beam, nvidia):
        threading.Thread(target=self.run, args=(audio, hints, beam, nvidia), daemon=True).start()

    def run(self, audio, hints, beam, nvidia):
        try:
            for cuda in [False, True] if nvidia else [False]:
                if self.stopped.is_set():
                    break
                device = "NVIDIA CUDA" if cuda else "CPU"
                self.events.put(("progress", device + "  ·  Загрузка и прогрев…"))
                args = [WORKER, ROOT / "models"]
                if cuda:
                    args.append("--cuda-test")
                with subprocess.Popen(
                    args,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                ) as p:
                    self.proc = p
                    timer = threading.Timer(150, self.expired)
                    timer.daemon = True
                    timer.start()
                    try:
                        if self.stopped.is_set():
                            return
                        status = receive(p.stdout, b"R")
                        if cuda and status != "cuda":
                            self.events.put(
                                ("skip", REASONS.get(status, "CUDA недоступна на этом компьютере."))
                            )
                            break
                        if cuda:
                            write_frame(p.stdin, b"I")
                            adapter = receive(p.stdout, b"I")
                            if adapter:
                                device = adapter + " · CUDA"
                        write_frame(p.stdin, b"V", bytes([beam]))
                        transcribe(p, audio, hints, self.stopped)
                        times = []
                        for i in range(3):
                            self.events.put(("progress", f"{device}  ·  Замер {i + 1} из 3"))
                            before = self.usage(p)
                            start = time.perf_counter()
                            text = transcribe(p, audio, hints, self.stopped)
                            elapsed = time.perf_counter() - start
                            end = self.usage(p)
                            enc, dec = end[0] - before[0], end[1] - before[1]
                            if cuda and end[2]:
                                self.events.put(
                                    ("skip", "Ошибка CUDA во время обработки. Показан только замер CPU.")
                                )
                                return
                            if cuda and min(enc, dec) <= 0:
                                self.events.put(
                                    (
                                        "skip",
                                        "Не подтверждён проход через энкодер и декодер CUDA. Повторите с более длинной фразой.",
                                    )
                                )
                                return
                            times.append(Reading(device, text, elapsed, len(audio) / 32000, enc, dec))
                        median = statistics.median(v.seconds for v in times)
                        self.events.put(("result", next(r for r in times if r.seconds == median)))
                    finally:
                        timer.cancel()
                        self.kill()
                        self.proc = None
        except Exception as exc:
            if not self.stopped.is_set():
                self.events.put(
                    ("skip", "Время теста истекло." if self.timeout else f"Не удалось выполнить тест. {exc}")
                )
        finally:
            self.events.put(("done", None))

    @staticmethod
    def usage(p):
        write_frame(p.stdin, b"G")
        enc, dec, fail = map(int, receive(p.stdout, b"G").split())
        return enc, dec, fail


def recommend(cpu, gpu):
    """Compare final text first. Prefer CPU when time differences are small."""
    a, qa = cpu
    b, qb = gpu
    if not a.raw.strip() or not b.raw.strip():
        return None
    if qa.wer != qb.wer:
        return qb.wer < qa.wer
    return b.seconds < a.seconds * 0.95
