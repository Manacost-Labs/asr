"""Simulate recording and external focus. No live microphone, OS keystrokes or persistent settings."""

import queue
import tempfile
from array import array
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QSettings

from desktop import PLAIN, Window, application
from tests.test_desktop import FakeMic


class Stub:
    def __init__(self):
        self.events = queue.SimpleQueue()
        self.events.put(("ready", ""))

    def send(self, code, payload=b""):
        if code == b"F":
            self.events.put(("text", "На полях сражений нужно опать таверну."))

    def close(self):
        pass


class Desktop:
    focus = 17
    held = False

    def __init__(self, owner, callback):
        self.pastes = []

    def set_key(self, name):
        if name == "F9":
            raise OSError("Занято")

    def target(self):
        return self.focus

    def modifiers(self):
        return self.held

    def paste(self, target):
        self.pastes.append(target)
        return True

    def close(self):
        pass


def check():
    app = application()
    with (
        tempfile.TemporaryDirectory() as folder,
        patch("miniaudio.CaptureDevice", FakeMic),
        patch("miniaudio.Devices"),
    ):
        path = Path(folder)
        prefs = QSettings(str(path / "settings.ini"), QSettings.IniFormat)
        w = Window(Stub(), prefs, Desktop, path / "words.txt")
        w.show()
        app.processEvents()
        w.poll()
        assert w.phase == "ready" and w.hot_ok
        w.shortcut.setCurrentText("F9")
        assert not w.hot_ok and w.hot_status.text() == "Занято"
        w.shortcut.setCurrentText("F8")
        assert w.hot_ok
        w.find_card()
        w.query.setText("2949")
        w.search()
        assert w.cards.rowCount() == 1 and w.cards.items[0][0] == "Бранн Бронзобород"
        w.favorite()
        assert w.personal.read_text(encoding="utf-8") == "Бранн Бронзобород"
        w.navigate(0)

        def speak():
            w.hotkey("down")
            w.hotkey("down")
            assert w.phase == "recording"
            w.capture.device.chunks.send(array("h", [120] * 8000))
            w.poll()
            w.hotkey("up")
            w.hotkey("up")

        w.hotkey("down")
        w.hotkey("cancel")
        assert w.phase == "ready"
        speak()
        w.cancel()
        w.poll()
        assert not w.native.pastes and not w.session
        w.native.held = True
        speak()
        w.poll()
        assert w.phase == "sending" and not w.native.pastes
        w.native.held = False
        w.poll()
        w.poll()
        assert w.native.pastes == [17] and len(w.session) == 1
        assert app.clipboard().text() == "На Полях сражений нужно апать таверну."
        app.clipboard().setText("marker")
        speak()
        w.native.focus = 18
        w.poll()
        assert w.native.pastes == [17] and app.clipboard().text() == "marker"
        w.autopaste.setChecked(False)
        w.profile.setCurrentText(PLAIN)
        speak()
        w.poll()
        assert "опать" in w.editor.toPlainText() and w.native.pastes == [17]
        w.navigate(3)
        w.filter_text.setText("апать")
        assert w.logmodel.rowCount() == 2
        w.reopen()
        assert "апать" in w.editor.toPlainText()
        w.keep.setChecked(False)
        assert not w.session
        w.record.click()
        w.capture.device.chunks.send(array("h", [120] * 8000))
        w.record.click()
        w.poll()
        assert w.phase == "ready" and not w.session and w.native.pastes == [17]
        w.shutdown()
        w.close()


if __name__ == "__main__":
    check()
