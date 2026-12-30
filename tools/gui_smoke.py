"""Headless Tk interaction check with a simulated microphone."""
import queue
import tkinter as tk
from unittest.mock import patch
from array import array
from desktop import Window
from tests.test_desktop import FakeMic


class Stub:
    def __init__(self):
        self.events = queue.SimpleQueue()
        self.events.put(("ready",""))

    def send(self, code, payload=b""):
        if code == b"F":
            self.events.put(("text","Не апай таверну."))

    def close(self):
        pass


root = tk.Tk()
app = Window(root, Stub())
root.update()
with patch('miniaudio.CaptureDevice', FakeMic):
    app.start("keyboard")
    assert app.phase == "recording"
    app.release("keyboard", True)
    assert app.phase == "ready"
    app.start("mouse")
    app.capture.device.chunks.send(array('h',[120]*8000))
    app.release("mouse")
    app.poll()
    assert app.phase == "ready"
    assert app.editor.get("1.0", "end-1c") == "Не апай таверну."
    app.copy()
    assert root.clipboard_get() == "Не апай таверну."
app.close()
