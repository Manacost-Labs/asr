"""Manacost ASR desktop. Mic runs only while recording. No audio files."""
from pathlib import Path
import array
import json
import os
import queue
import struct
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
from bg_text import format_bg

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
PROGRAM = "voice.exe" if os.name == "nt" else "voice"
WORKER = ROOT / PROGRAM if getattr(sys, "frozen", False) else ROOT / "target/release" / PROGRAM
PROFILES = {"Поля сражений · 454": "bg_full.json", "Базовый · 64": "bg_core_64.json", "Без подсказок": None}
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
    if len(result) > 58:
        raise ValueError("Доступно до 58 личных подсказок.")
    return result


def phrases(profile, personal=""):
    name = PROFILES[profile]
    if not name:
        return b""
    words = json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))
    merged = {w.casefold(): w for w in words}
    merged.update(terms(personal))
    return "\n".join(merged.values()).encode("utf-8")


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
            with subprocess.Popen([WORKER, ROOT / "models"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as p:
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

    def chunks(self):
        while True:
            samples = yield
            if not self.active or self.size >= LIMIT:
                continue
            data = bytes(samples)[:LIMIT-self.size]
            if not data:
                continue
            self.level = max(map(abs, array.array("h", data)), default=0) / 32768
            self.size += len(data)
            self.send(b"A", data)

    def start(self, hints, factory=None):
        if self.device is not None:
            raise RuntimeError("Запись уже идёт")
        if factory is None:
            import miniaudio
            factory = miniaudio.CaptureDevice
        self.device = factory(nchannels=1, sample_rate=16000, buffersize_msec=40)
        self.size = self.level = 0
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


BG, CARD, TEXT, MUTED, GREEN = "#101720", "#192432", "#f0f5fc", "#a9bbce", "#76ebc3"


class Window:
    def __init__(self, root, backend):
        self.root, self.backend = root, backend
        self.capture = Capture(backend.send)
        self.phase = "loading"
        self.key = None
        self.pending = None
        self.profile = tk.StringVar(value=next(iter(PROFILES)))
        self.copy_after = tk.BooleanVar(value=False)
        self.normalize = tk.BooleanVar(value=True)
        root.title("Manacost ASR")
        root.geometry("610x510")
        root.minsize(500, 440)
        root.configure(bg=BG)
        font = "Segoe UI" if os.name == "nt" else "Helvetica"
        box = tk.Frame(root, bg=BG)
        box.pack(fill="both", expand=True, padx=24, pady=20)

        def label(parent, text, size, color, weight="normal"):
            return tk.Label(parent, text=text, bg=BG, fg=color, font=(font, size, weight), anchor="w")

        top = tk.Frame(box, bg=BG)
        top.pack(fill="x")
        label(top, "Manacost ASR", 18, TEXT, "bold").pack(side="left")
        label(top, "RU  •  Локально", 11, GREEN).pack(side="right")
        row = tk.Frame(box, bg=BG)
        row.pack(fill="x", pady=(18,12))
        label(row, "Словарь", 11, MUTED).pack(side="left")
        self.combo = ttk.Combobox(row, state="readonly", textvariable=self.profile, values=list(PROFILES), width=25)
        self.combo.pack(side="right")
        self.custom = ttk.Button(row, text="Мои слова", command=self.edit_terms)
        self.custom.pack(side="right", padx=8)
        self.status = label(box, "Загрузка модели…", 11, MUTED)
        self.status.configure(wraplength=460)
        self.status.pack(fill="x", pady=(0,8))
        self.meter = tk.Canvas(box, height=4, highlightthickness=0, bg=CARD)
        self.meter.pack(fill="x")
        self.bar = self.meter.create_rectangle(0,0,0,4, fill=GREEN, width=0)
        self.editor = tk.Text(box, height=5, wrap="word", undo=True, bg=CARD, fg=TEXT,
                              insertbackground=TEXT, relief="flat", padx=14, pady=14, font=(font,14))
        self.editor.pack(fill="both", expand=True, pady=(16,12))
        actions = tk.Frame(box, bg=BG)
        actions.pack(fill="x")
        self.button = ttk.Button(actions, text="Удерживайте для записи", state="disabled")
        self.button.pack(side="left", ipady=6)
        self.button.bind("<ButtonPress-1>", lambda e: self.start("mouse"))
        self.button.bind("<ButtonRelease-1>", lambda e: self.release("mouse"))
        ttk.Button(actions, text="Копировать", command=self.copy).pack(side="right", ipady=6)
        options = tk.Frame(box, bg=BG)
        options.pack(fill="x", pady=(12,6))
        ttk.Checkbutton(options, text="Копировать после записи", variable=self.copy_after).pack(side="left")
        ttk.Checkbutton(options, text="Правки БГ", variable=self.normalize).pack(side="right")
        label(box, "F8  •  держите для записи в этом окне      Esc  •  отмена", 10, MUTED).pack(fill="x")
        root.bind("<KeyPress-F8>", lambda e: self.start("keyboard"))
        root.bind("<KeyRelease-F8>", lambda e: self.queue_release())
        root.bind("<Escape>", lambda e: self.release(self.key, True))
        root.bind("<FocusOut>", lambda e: root.after_idle(self.focus_check))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.poll()

    def edit_terms(self):
        win = tk.Toplevel(self.root)
        win.title("Мои слова")
        win.geometry("470x390")
        win.transient(self.root)
        win.grab_set()
        ttk.Label(win, text="До 58 коротких фраз, каждая с новой строки.").pack(pady=(15,5))
        ttk.Label(win, text="Хранятся только на этом компьютере.").pack()
        editor = tk.Text(win, height=10, width=40, font=("Helvetica", 13), undo=True)
        editor.pack(fill="both", expand=True, padx=16, pady=8)
        note = ttk.Label(win, text="")
        note.pack()
        try:
            if PERSONAL.exists():
                editor.insert("1.0", PERSONAL.read_text(encoding="utf-8"))
        except (OSError, UnicodeError) as exc:
            note.config(text=str(exc))
            return
        def save():
            try:
                content = "\n".join(terms(editor.get("1.0","end")).values())
                PERSONAL.parent.mkdir(mode=0o700, exist_ok=True)
                temp = PERSONAL.with_suffix(".tmp")
                temp.write_text(content, encoding="utf-8")
                temp.replace(PERSONAL)
                win.destroy()
            except (OSError, ValueError) as exc:
                note.config(text=str(exc))
        ttk.Button(win, text="Сохранить", command=save).pack(pady=(5,14))
        editor.focus_set()

    def focus_check(self):
        if self.phase == "recording" and self.root.focus_displayof() is None:
            self.release(self.key, True)

    def start(self, key):
        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.pending = None
        if self.phase != "ready":
            return
        try:
            personal = PERSONAL.read_text(encoding="utf-8") if PERSONAL.exists() else ""
            self.capture.start(phrases(self.profile.get(), personal))
        except ValueError as e:
            self.status.config(text=str(e))
            return
        except Exception as e:
            self.status.config(text=f"Проверьте доступ к микрофону. {e}")
            return
        self.key = key
        self.phase = "recording"
        self.started = time.monotonic()
        self.custom.configure(state="disabled")
        self.combo.configure(state="disabled")
        self.button.configure(text="Отпустите для расшифровки")

    def queue_release(self):
        if self.key == "keyboard" and self.pending is None:
            self.pending = self.root.after(35, lambda: self.release("keyboard"))

    def release(self, key, cancel=False):
        if self.phase != "recording" or self.key != key:
            return
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        self.key = self.pending = None
        try:
            submit = self.capture.stop(cancel)
        except Exception as e:
            self.ready(str(e))
            return
        if submit:
            self.phase = "finishing"
            self.button.configure(state="disabled")
            self.status.config(text="Распознавание…", fg=MUTED)
        else:
            self.ready("Запись отменена" if cancel else "Слишком короткая запись")

    def ready(self, message):
        self.phase = "ready"
        self.custom.configure(state="normal")
        self.combo.configure(state="readonly")
        self.button.configure(text="Удерживайте для записи", state="normal")
        self.status.config(text=message, fg=MUTED)

    def copy(self):
        text = self.editor.get("1.0", "end-1c").strip()
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.status.config(text="Текст скопирован")

    def poll(self):
        while not self.backend.events.empty():
            kind, value = self.backend.events.get()
            if kind == "ready":
                self.ready("Микрофон выключен. Готово к записи.")
            elif kind == "text":
                self.ready("Готово" if value else "Речь не обнаружена")
                if value:
                    if self.normalize.get() and PROFILES[self.profile.get()]:
                        value = format_bg(value)
                    self.editor.delete("1.0","end")
                    self.editor.insert("1.0", value)
                    if self.copy_after.get():
                        self.copy()
            elif kind == "error":
                self.release(self.key, True)
                self.phase = "error"
                self.button.configure(state="disabled")
                self.status.config(text=value, fg="#ff9e93")
        level = 0
        if self.phase == "recording":
            elapsed = time.monotonic() - self.started
            self.status.config(text=f"●  Идёт запись   {elapsed:.1f} с", fg=GREEN)
            level = min(1.0, self.capture.level * 3)
            if self.capture.size >= LIMIT or elapsed >= 120:
                self.release(self.key)
        self.meter.coords(self.bar,0,0,level*self.meter.winfo_width(),4)
        self.root.after(40, self.poll)

    def close(self):
        try:
            self.capture.stop(True)
        finally:
            self.backend.close()
            self.root.destroy()


def bundle_check():
    """Exercise all bundled resources without creating an audio device."""
    import miniaudio
    assert miniaudio.CaptureDevice
    hints = phrases(next(iter(PROFILES)))
    wire = (struct.pack("<cI", b"S", len(hints)) + hints +
            struct.pack("<cI", b"A", 16000) + bytes(16000) +
            struct.pack("<cI", b"F", 0) + struct.pack("<cI", b"Q", 0))
    data = subprocess.run([WORKER, ROOT / "models"], input=wire, stdout=subprocess.PIPE,
                          timeout=60, check=True).stdout
    if data != b"R" + bytes(4) + b"T" + bytes(4):
        raise RuntimeError("Bundled engine failed to recognize silence")


if __name__ == "__main__":
    if "--check" in sys.argv:
        bundle_check()
        sys.exit(0)
    root = tk.Tk()
    Window(root, Backend())
    root.mainloop()
