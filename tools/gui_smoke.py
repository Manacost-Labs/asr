"""Simulate recording and external focus. No live microphone, OS keystrokes or persistent settings."""

import os
import queue
import sys
import tempfile
import threading
import time
from array import array
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QPoint, QPointF, QSettings, Qt
from PySide6.QtGui import QFontInfo, QWheelEvent
from PySide6.QtTest import QTest

from benchmark import Reading
from controls import changed_words
from desktop import PLAIN, Window, application
from mic_test import MicTest
from tests.test_desktop import FakeMic


class Stub:
    def __init__(self):
        self.events = queue.SimpleQueue()
        self.events.put(("ready", ""))

    def import_file(self, path, hints):
        self.stop_file = threading.Event()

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
        self.typed = []

    def set_keys(self, choices):
        return {"hold": "Занято"} if choices.get("hold") == "F9" else {}

    def target(self):
        return self.focus

    def modifiers(self):
        return self.held

    def type_text(self, target, text):
        self.typed.append((target, text))
        return True

    def paste(self, target):
        self.pastes.append(target)
        return True

    def close(self):
        pass


def check():
    if sys.platform == "win32":
        # The offscreen platform finds no fonts by itself and draws wide boxes instead of letters.
        os.environ.setdefault("QT_QPA_FONTDIR", str(Path(os.environ["SystemRoot"], "Fonts")))
    app = application()
    with (
        tempfile.TemporaryDirectory() as folder,
        patch("miniaudio.CaptureDevice", FakeMic),
        patch("miniaudio.Devices"),
    ):
        path = Path(folder)
        prefs = QSettings(str(path / "settings.ini"), QSettings.IniFormat)
        with patch("desktop.NVIDIA", True):
            w = Window(Stub(), prefs, Desktop, path / "words.txt")
        w.show()
        app.processEvents()
        w.poll()
        assert w.phase == "ready" and w.hot_ok
        app.processEvents()
        assert w.editor.example.isVisible() and not w.copy_btn.isVisible()
        w.editor.example.click()
        assert w.review.edits and not w.session and not w.editor.paste_btn.isVisible()
        example = w.editor.toPlainText()
        w.focus_btn.click()
        assert w.deck.isHidden() and w.switch_row.isHidden()
        w.cancel()
        assert w.deck.isVisible() and w.editor.toPlainText() == example
        w.clear()
        w.record.setFocus()
        app.processEvents()
        assert w.editor.paste_btn.isVisible()
        app.clipboard().setText("Проверка буфера")
        w.editor.paste_btn.click()
        assert w.editor.toPlainText() == "Проверка буфера" and w.copy_btn.isVisible()
        w.copy_btn.click()
        assert w.copy_btn.text().strip() == "Скопировано"
        w.clear()
        w.focus_btn.click()
        w.set_phase("processing")
        assert not w.focus_btn.isChecked() and w.deck.isVisible() and w.editor.isReadOnly()
        w.idle("")
        # Teach one local model head via the same confirmation dialog as a desktop user.
        from PySide6.QtCore import QTimer

        def approve_example():
            d = app.activeModalWidget()
            assert d.adaptive()
            d.save.click()

        sample = "В таверне пора крутить до триплета."
        w.set_phase("processing")
        w.result(sample, 1)
        w.editor.setPlainText(sample.replace("крутить", "роллить"))
        QTimer.singleShot(50, approve_example)
        w.learn_btn.click()
        assert len(w.personal_model.rows) == 1 and not w.rules.rows
        alt = sample.replace("пора", "можно")
        w.set_phase("processing")
        w.result(alt, 1)
        assert w.editor.toPlainText() == alt.replace("крутить", "роллить")
        assert w.review.edits[0].kind == "Личное"
        w.review.flip.click()
        QTimer.singleShot(50, approve_example)
        w.learn_btn.click()
        assert w.corrected(alt, w.active_profile, []) == alt
        w.navigate(5)
        w.rule_filter.setCurrentIndex(1)
        w.rule_search.setText("крутить")
        assert len(w.rule_model.items) == 1
        w.drop_rule()
        assert not w.personal_model.rows
        w.rule_filter.setCurrentIndex(0)
        w.rule_search.clear()

        def confirm_demo():
            app.activeModalWidget().accept()
            QTimer.singleShot(50, approve_example)

        QTimer.singleShot(40, confirm_demo)
        w.demo_lesson()
        assert "роллить" in w.sandbox_output.text()
        w.use_model.click()
        assert "роллить" not in w.sandbox_output.text()
        w.use_model.click()
        w.drop_rule()
        w.sandbox.clear()
        assert not w.personal_model.rows
        w.navigate(0)
        w.clear()
        w.forget()
        # Phrase review, including a non-BMP character and length-changing edits.
        source = "В крайнюю правую позицию поставим титаривендера. Бармин Боб предлагает драконов."
        fixed = source.replace("титаривендера", "Тита Ривендера").replace("Бармин", "Бармен")
        w.append_mode.setChecked(True)
        w.editor.setPlainText("🎙 Начало")
        prefix = "🎙 Начало\n\n"
        w.set_phase("processing")
        w.result(source, 1)
        app.processEvents()
        assert w.editor.toPlainText() == prefix + fixed
        assert w.review.isVisible() and len(w.editor.extraSelections()) == 2
        w.review.flip.click()
        w.review.next.click()
        w.review.flip.click()
        assert w.editor.toPlainText() == prefix + source
        w.review.prev.click()
        w.review.flip.click()
        assert w.editor.toPlainText() == prefix + source.replace("титаривендера", "Тита Ривендера")
        w.append_mode.setChecked(False)
        w.context_mode.setCurrentIndex(1)
        w.set_phase("processing")
        w.result(source, 1)
        assert w.editor.toPlainText() == source and len(w.review.edits) == 2
        w.review.flip.click()
        w.review.next.click()
        w.review.flip.click()
        assert w.editor.toPlainText() == fixed and not w.native.pastes
        w.editor.insertPlainText("!")
        assert not w.review.edits and not w.editor.extraSelections()
        w.editor.setPlainText(source)
        w.check_btn.click()
        assert w.editor.toPlainText() == source and len(w.review.edits) == 2
        w.context_mode.setCurrentIndex(2)
        assert not w.review.isVisible() and not w.check_btn.isVisible()
        assert w.corrected(source, w.active_profile, []) == source
        w.context_mode.setCurrentIndex(0)
        w.profile.setCurrentText(PLAIN)
        assert not w.context_mode.isVisible() and w.corrected(source, PLAIN, []) == source
        w.profile.setCurrentText(w.active_profile)
        w.clear()
        w.forget()
        assert changed_words("🎤 опать таверну", "🎤 апать таверну") == [[(3, 8)], [(3, 8)]]
        assert changed_words("не апать", "апать") == [[(0, 2)], []]
        assert w.record.isEnabled() and w.wave.isVisible()
        w.theme_btn.click()
        assert w.dark and prefs.value("dark", type=bool)
        w.set_size(22)
        w.editor.insertPlainText("Правка")
        assert w.undo_btn.isEnabled()
        w.undo_btn.click()
        assert w.redo_btn.isEnabled() and not w.editor.toPlainText()
        w.redo_btn.click()
        assert w.editor.toPlainText() == "Правка"
        w.editor.clear()
        w.set_size(18)
        w.theme_btn.click()
        assert not w.dark
        w.key_tag.click()
        assert w.stack.currentIndex() == 6
        w.navigate(3)
        assert w.log_empty.isVisible() and not w.copy_row.isEnabled()
        w.navigate(0)
        w.shortcut.setCurrentText("F9")
        assert not w.hot_ok and w.hot_status.text() == "Занято"
        w.shortcut.setCurrentText("F8")
        assert w.hot_ok
        w.find_card()
        w.query.setText("жжжжжж999")
        w.search()
        assert w.no_cards.isVisible() and not w.table.isVisible()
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
        assert w.history_preview.toPlainText() == w.logmodel.items[0][2]
        w.log.selectRow(1)
        assert w.history_preview.toPlainText() == w.logmodel.items[1][2]
        w.filter_text.setText("нет_совпадений")
        assert w.log_empty.isVisible() and not w.history_preview.toPlainText()
        w.filter_text.setText("апать")
        w.reopen()
        assert "апать" in w.editor.toPlainText()
        w.keep.setChecked(False)
        assert not w.history_preview.toPlainText()
        assert not w.session
        w.record.click()
        w.capture.device.chunks.send(array("h", [120] * 8000))
        w.record.click()
        w.poll()
        assert w.phase == "ready" and not w.session and w.native.pastes == [17]
        # Global toggle, panel controls and explicit paste with target re-check.
        w.profile.setCurrentIndex(0)
        w.autopaste.setChecked(True)
        w.panel_btn.click()
        assert w.bar.isVisible()
        w.bar.buttons["toggle"].click()
        w.capture.device.chunks.send(array("h", [120] * 8000))
        w.hotkey("toggle")
        w.poll()
        assert w.native.pastes == [17, 18]
        w.hotkey("toggle")
        w.bar.buttons["cancel"].click()
        assert w.phase == "ready" and not w.session
        w.editor.setPlainText("Вставка номер два")
        w.native.held = True
        w.hotkey("paste")
        w.native.focus = 19
        w.native.held = False
        w.poll()
        assert w.native.pastes == [17, 18]
        w.bar.buttons["paste"].click()
        assert w.native.pastes == [17, 18, 19] and app.clipboard().text() == "Вставка номер два"
        w.hotkey("edit")
        w.baseline = "бран бронзабород"
        w.editor.setPlainText(w.baseline)
        w.editor.selectAll()
        w.find_card()
        assert w.cards.items[0][0] == "Бранн Бронзобород"
        w.replace_card()
        assert w.learn_btn.isEnabled() and w.editor.toPlainText() == "Бранн Бронзобород"
        from PySide6.QtCore import QTimer

        QTimer.singleShot(10, lambda: app.activeModalWidget().accept())
        w.learn_btn.click()
        assert w.rules.rows == [("бран бронзабород", "Бранн Бронзобород")]
        w.fix_names.setChecked(False)
        w.autopaste.setChecked(False)
        w.set_phase("processing")
        w.result("В таверне бран бронзабород.")
        assert w.editor.toPlainText() == "В таверне Бранн Бронзобород."
        w.profile.setCurrentText(PLAIN)
        w.active_profile = PLAIN
        w.set_phase("processing")
        w.result("В таверне бран бронзабород.")
        assert w.editor.toPlainText() == "В таверне бран бронзабород."
        w.navigate(5)
        w.rule_list.selectRow(0)
        w.drop_rule()
        assert not w.rules.rows
        w.hotkey("bar")
        assert not w.bar.isVisible()
        w.navigate(0)
        w.editor.setPlainText("Предыдущий текст")
        w.record.click()
        token = w.preview_token
        w.backend.events.put(("preview", (token, "Черновая фраза")))
        w.poll()
        assert w.draft.toPlainText() == "Черновая фраза"
        assert w.editor.toPlainText() == "Предыдущий текст"
        w.cancel()
        w.record.click()
        w.backend.events.put(("preview", (token, "Старая фраза")))
        w.poll()
        assert not w.draft.toPlainText()
        w.cancel()
        w.import_audio(path / "example.wav")
        w.backend.events.put(("file_progress", (30, 150, "Первая часть.")))
        w.poll()
        assert w.phase == "file" and w.file_progress.value() == 200
        w.cancel()
        assert w.backend.stop_file.is_set()
        w.backend.events.put(("file_done", ("Прервано", 75, 1)))
        w.poll()
        assert w.phase == "ready" and w.editor.toPlainText() == "Предыдущий текст"
        w.copy_after.setChecked(True)
        w.profile.setCurrentIndex(0)
        app.clipboard().setText("не менять")
        w.import_audio(path / "example.wav")
        w.backend.events.put(("file_done", ("Не опать таверну.", 180, 2)))
        w.poll()
        assert w.phase == "ready" and w.editor.toPlainText() == "Не апать таверну."
        assert w.clock.text() == "03:00" and app.clipboard().text() == "не менять"
        assert w.compare_btn.isVisible()
        QTimer.singleShot(10, lambda: app.activeModalWidget().accept())
        w.compare_btn.click()
        assert w.editor.toPlainText() == "Не опать таверну."
        w.editor.undo()
        assert w.editor.toPlainText() == "Не апать таверну."
        w.append_mode.setChecked(True)
        w.profile.setCurrentText("Русская речь")
        assert not w.normalize.isEnabled() and w.normalize.isHidden()
        w.quality.setCurrentIndex(1)
        with patch.object(w.backend, "send", wraps=w.backend.send) as spy:
            w.import_audio(path / "example.wav")
            spy.assert_called_once_with(b"V", bytes([8]))
        w.backend.events.put(("file_done", ("Из за ветра не опать таверну.", 2, 1)))
        w.poll()
        assert w.editor.toPlainText() == "Не апать таверну.\n\nИз-за ветра не опать таверну."
        assert app.clipboard().text() == "не менять"
        w.autopaste.setChecked(True)
        w.native.focus = 37
        speak()
        w.poll()
        assert w.native.pastes[-1] == 37
        assert w.editor.toPlainText().startswith("Не апать таверну.")
        assert app.clipboard().text() == "На полях сражений нужно опать таверну."
        w.clear()
        assert not w.compare_btn.isVisible()
        previous = w.editor.toPlainText(), list(w.session), app.clipboard().text(), list(w.native.pastes)
        assert w.test_btn.isEnabled()
        w.profile.setCurrentIndex(0)
        dialog = MicTest(w, True)
        dialog.setModal(True)
        dialog.show()
        app.processEvents()
        w.hotkey("down")
        assert w.phase == "ready"
        dialog.sample.setPlainText("Апать таверну")
        dialog.record.click()
        assert dialog.capture.active and not dialog.device.isEnabled()
        dialog.capture.device.chunks.send(array("h", [2000] * 16000))
        with patch("benchmark.Trial.start") as start:
            dialog.record.click()
            start.assert_called_once()
            assert start.call_args.args[2:] == (8, True)
        for name, elapsed in [("CPU", 1), ("NVIDIA CUDA", 0.3)]:
            dialog.trial.events.put(("result", Reading(name, "Апать таверну", elapsed, 1, 1, 1)))
        dialog.trial.events.put(("done", None))
        dialog.poll()
        assert dialog.chosen is True and "WER 0.0%" in dialog.report
        assert "WER после правил" in dialog.report
        dialog.sample.setPlainText("Не апать таверну")
        assert "пропуск «не»" in dialog.report
        with patch("miniaudio.PlaybackDevice") as device:
            dialog.listen.click()
            assert not dialog.record.isEnabled() and not dialog.retry.isEnabled()
            stream = device.return_value.start.call_args.args[0]
            assert bytes(stream.send(160)) == dialog.audio[:320]
            dialog.listen.click()
            device.return_value.close.assert_called_once()
            assert dialog.record.isEnabled()
        dialog.apply.click()
        assert dialog.selection is True and not dialog.audio and not dialog.buf
        assert previous == (w.editor.toPlainText(), w.session, app.clipboard().text(), w.native.pastes)
        QTimer.singleShot(20, lambda: app.activeModalWidget().reject())
        w.test_btn.click()
        with patch("desktop.NVIDIA", True), patch("desktop.backend_for", return_value=Stub()):
            w.gpu.setCurrentText("NVIDIA CUDA")
            assert w.phase == "loading" and not w.test_btn.isEnabled()
            assert prefs.value("gpu_mode") == "NVIDIA CUDA"
        w.poll()
        assert w.phase == "ready"
        # No-focus dock, transient overlay, clean speech, opt-out and focus-safe delivery.
        w.navigate(0)
        w.profile.setCurrentIndex(0)
        w.active_profile = w.profile.currentText()
        w.show_preview.setChecked(True)
        w.clean.setChecked(True)
        w.keep.setChecked(True)
        w.autopaste.setChecked(True)
        w.append_mode.setChecked(False)
        w.overlay.setChecked(True)
        w.show_bar.setChecked(False)
        w.bar.dismiss()
        w.native.focus = 42
        w.input_mode.setCurrentIndex(1)
        app.clipboard().setText("Оставить")
        raw = "Эээ, мы не будем м-м-м апать таверну."
        fixed = "Мы не будем апать таверну."
        assert w.corrected(raw, PLAIN, []) == raw
        w.clean.setChecked(False)
        assert w.corrected(raw, w.active_profile, []) == raw
        w.clean.setChecked(True)
        w.hotkey("toggle")
        assert w.bar.isVisible() and not w.bar.pinned and not w.bar.caption
        assert w.bar.testAttribute(Qt.WA_ShowWithoutActivating)
        assert w.bar.windowFlags() & Qt.WindowDoesNotAcceptFocus
        w.mini_preview.setChecked(True)
        w.show_draft(raw)
        assert w.bar.caption and w.bar.preview == fixed
        w.capture.device.chunks.send(array("h", [120] * 8000))
        w.bar.buttons["toggle"].click()
        assert w.phase == "processing"
        w.backend.events.get_nowait()
        w.result(raw)
        assert w.phase == "ready" and w.raw_text == raw and w.baseline == fixed
        assert w.native.typed == [(42, fixed)] and app.clipboard().text() == "Оставить"
        assert not w.bar.preview and w.session[0][2] == fixed
        w.bar.dismiss()
        assert not w.bar.isVisible()
        w.show_bar.setChecked(True)
        w.bar.buttons["more"].click()
        assert w.bar.buttons["copy"].isVisible() and w.bar.extra
        w.bar.buttons["toggle"].click()
        assert not w.bar.extra and w.bar.buttons["cancel"].isVisible()
        w.bar.buttons["cancel"].click()
        assert w.phase == "ready" and w.bar.buttons["toggle"].isVisible()
        prior = (w.raw_text, w.editor.toPlainText(), list(w.session))
        w.target = 42
        w.set_phase("processing")
        w.result("Эээ… ааа ооо!")
        assert prior == (w.raw_text, w.editor.toPlainText(), w.session)
        assert w.bar.notice == "Только паузы"
        w.native.held = True
        w.hotkey("paste")
        w.native.focus = 43
        w.native.held = False
        w.poll()
        assert w.native.typed == [(42, fixed)] and app.clipboard().text() == "Оставить"
        assert w.bar.notice == "Без вставки" and w.bar.buttons["copy"].isVisible()
        w.show_bar.setChecked(False)
        w.overlay.setChecked(False)
        w.hotkey("toggle")
        assert w.phase == "recording" and not w.bar.isVisible()
        w.cancel()
        # Final-only editing, in the same path used by the floating panel.
        w.overlay.setChecked(True)
        w.native.focus = 45
        assert w.autopunct.isChecked() and w.repairs.isChecked() and w.economy.isChecked()
        raw = "эээ я я думаю что надо апнуть таверну на пятом нет на шестом ходу"
        polished = "Я думаю, что надо апнуть таверну на шестом ходу."
        w.show_polish_example()
        assert polished in w.sandbox_output.text()
        assert w.meaning.isChecked()
        w.show_meaning_example()
        new_plan = w.sandbox.text()
        expected = "Ребят, сначала ставим Тита Ривендера, а потом Бранна Бронзоборода."
        assert expected in w.sandbox_output.text(), w.sandbox_output.text()
        assert w.corrected(new_plan, PLAIN, []) == new_plan
        w.meaning.setChecked(False)
        assert "наоборот" in w.corrected(new_plan, w.profile.currentText(), [])
        w.meaning.setChecked(True)
        w.sandbox.setText("свой текст")
        w.show_meaning_example()
        assert w.sandbox.text() == "свой текст"
        w.navigate(0)
        w.backend.events.put(("sleep", None))
        w.poll()
        assert w.phase == "ready" and "спит" in w.device_label.text()
        w.hotkey("toggle")
        w.backend.events.put(("resumed", ""))
        w.poll()
        assert w.phase == "recording" and w.target == 45
        w.capture.device.chunks.send(array("h", [120] * 8000))
        w.hotkey("toggle")
        w.backend.events.get_nowait()
        w.result(raw)
        assert w.native.typed[-1] == (45, polished) and w.raw_text == raw
        assert w.session[0][2] == polished and w.compare_btn.isVisible()
        assert w.corrected(raw, PLAIN, []) == raw
        w.set_phase("processing")
        w.target = 45
        w.result(new_plan)
        assert w.native.typed[-1] == (45, expected) and w.raw_text == new_plan
        w.autopunct.setChecked(False)
        w.repairs.setChecked(False)
        assert w.corrected("мы мы дома", w.active_profile, []) == "мы мы дома"
        w.autopunct.setChecked(True)
        w.repairs.setChecked(True)
        w.set_phase("processing")
        w.fix_names.setChecked(True)
        raw_card = "Бранбронзебрат один из лучших выборов на Полях сражений."
        expected_card = raw_card.replace("Бранбронзебрат", "Бранн Бронзобород")
        w.target = 45
        w.result(raw_card)
        assert w.native.typed[-1] == (45, expected_card) and w.raw_text == raw_card
        assert w.session[0][2] == expected_card and w.review.edits
        w.review.flip.click()
        assert w.editor.toPlainText() == raw_card
        trial = MicTest(w, False)
        trial.example.setCurrentText("Бранн и Тит")
        trial.signal = "Тест"
        trial.results = [Reading("CPU", raw_card + " В таверне появился Тит Ривендер.", 1, 6, 0, 0)]
        trial.render()
        assert "1 из 2 до правок" in trial.report and "2 из 2 после" in trial.report, trial.report
        trial.sample.setPlainText("Мой текст")
        assert "Имена карт" not in trial.report
        trial.close()
        w.set_phase("processing")
        w.result("я я думаю что Бармин Боб предлагает драконов")
        assert "Бармен Боб" in w.editor.toPlainText() and w.review.edits
        w.review.flip.click()
        assert "Бармин Боб" in w.editor.toPlainText()
        # Layout follows the window size. Icons keep their names when the rail is narrow.
        w.navigate(0)
        w.resize(w.minimumSize())
        app.processEvents()
        assert not w.nav[3].text() and w.nav[3].accessibleName() == "История"
        assert w.nav[3].toolTip().startswith("История  ·  ")
        needed = w.rail.width() + w.stack.widget(0).minimumSizeHint().width()
        assert needed <= w.width(), (needed, w.width(), QFontInfo(app.font()).family())
        w.resize(1140, 790)
        app.processEvents()
        assert w.nav[3].text().strip() == "История" and w.brand_text.isVisible()
        # The ribbons never stop on screen and cost nothing on another page.
        for _ in range(600):
            w.wave.step()
        flowed = w.wave.time
        w.wave.step()
        assert w.phase == "ready" and w.wave.timer.isActive() and w.wave.time > flowed
        w.navigate(4)
        assert not w.wave.timer.isActive()
        # A covered window only checks whether it is visible again.
        w.navigate(0)
        flowed = w.wave.time
        with patch.object(w.wave, "pace", return_value=w.wave.COVERED):
            w.wave.step()
        assert w.wave.time == flowed and w.wave.timer.interval() == w.wave.COVERED
        w.wave.step()
        assert w.wave.time > flowed and w.wave.timer.interval() < w.wave.COVERED
        convenience(app, w)
        # Long texts are edited in a thread. Cancelling keeps the previous text.
        long = "На полях сражений нужно опать таверну. " * 200
        for cancelled in (False, True):
            before = w.editor.toPlainText()
            w.discard = False
            w.set_phase("processing")
            w.result(long)
            assert w.phase == "processing" and w.editor.toPlainText() == before
            if cancelled:
                w.cancel()
            deadline = time.monotonic() + 20
            while w.phase == "processing" and time.monotonic() < deadline:
                w.poll()
                time.sleep(0.005)
            assert w.phase == "ready"
            if cancelled:
                assert w.editor.toPlainText() == before
            else:
                assert w.editor.toPlainText().count("апать таверну") == 200
        # A result that arrives after a failure must not land in the next phrase.
        before = w.editor.toPlainText()
        w.set_phase("processing")
        w.result(long.replace("опать", "роллить"))
        w.set_phase("error")
        w.set_phase("processing")
        deadline = time.monotonic() + 20
        while w.jobs.empty() and time.monotonic() < deadline:
            time.sleep(0.005)
        w.run_jobs()
        assert w.phase == "processing" and w.editor.toPlainText() == before
        w.idle("")
        # Space on the record button must not end up on «Отмена» while the engine is busy.
        w.record.setFocus()
        w.set_phase("processing")
        assert not w.abort.hasFocus() and not w.record.isEnabled()
        w.idle("")
        assert w.focusWidget() is w.record
        # A stopped engine can be started again from the same button.
        w.backend.events.put(("error", "Движок остановился."))
        w.poll()
        assert w.phase == "error" and w.record.isEnabled() and w.note.problem
        with patch("desktop.backend_for", return_value=Stub()):
            w.record.click()
        assert w.phase == "loading"
        w.poll()
        assert w.phase == "ready" and not w.note.problem
        w.shutdown()
        assert "Последнее слово" in w.personal.read_text(encoding="utf-8")
        w.close()


def convenience(app, w):
    """Small things that save the text, the settings and the time of the user."""

    def press(widget, key, modifier=Qt.NoModifier):
        w.activateWindow()  # the offscreen platform also activates the quick panel
        widget.setFocus()
        app.processEvents()
        QTest.keyClick(widget, key, modifier)

    # The wheel scrolls the page and leaves the settings alone.
    chosen = w.quality.currentIndex()
    spot = QPointF(w.quality.rect().center())
    for turn in (-120, 120):
        event = QWheelEvent(
            spot, w.quality.mapToGlobal(spot), QPoint(), QPoint(0, turn),
            Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False,
        )
        app.sendEvent(w.quality, event)
        assert w.quality.currentIndex() == chosen
    # A new recording offers the text it replaced, with the user's own edits.
    w.keep.setChecked(True)
    w.append_mode.setChecked(False)
    w.set_phase("processing")
    w.result("Первая фраза")
    first = w.editor.toPlainText() + " и моя правка"
    w.editor.setPlainText(first)
    baseline = w.baseline
    w.set_phase("processing")
    assert not w.previous_btn.isVisible()
    w.result("Вторая фраза")
    second = w.editor.toPlainText()
    assert w.previous_btn.isVisible() and w.previous_btn.accessibleName() == "Прежний текст"
    w.previous_btn.click()
    assert w.editor.toPlainText() == first and w.baseline == baseline and w.learn_btn.isEnabled()
    assert w.previous_btn.accessibleName() == "Новый текст"
    w.previous_btn.click()
    assert w.editor.toPlainText() == second and w.previous_btn.accessibleName() == "Прежний текст"
    w.clear()
    w.previous_btn.click()
    assert w.editor.toPlainText() == second and not w.previous_btn.isVisible()
    # Cleared history can be brought back. Switching it off forgets everything at once.
    records = list(w.session)
    assert len(records) > 1
    w.filter_text.clear()
    w.navigate(3)
    w.clear_history.click()
    assert not w.session and w.clear_history.isEnabled() and "Вернуть" in w.clear_history.text()
    w.clear_history.click()
    assert w.session == records and "Очистить" in w.clear_history.text()
    w.clear_history.click()
    w.drop_timer.timeout.emit()
    assert not w.session and not w.dropped and not w.clear_history.isEnabled()
    w.session[:] = records
    w.history()
    w.clear_history.click()
    w.keep.setChecked(False)
    assert not w.session and not w.dropped and w.previous is None
    w.keep.setChecked(True)
    w.session[:] = records
    w.history()
    # The keyboard reaches a record from the search field and opens it.
    press(w.filter_text, Qt.Key_Down)
    assert w.focusWidget() is w.log
    QTest.keyClick(w.log, Qt.Key_Down)
    assert w.log.currentIndex().row() == 1
    QTest.keyClick(w.log, Qt.Key_Return)
    assert w.stack.currentIndex() == 0 and w.editor.toPlainText() == records[1][2]
    w.navigate(3)
    w.copy_row.click()
    assert w.copy_row.text() == " Скопировано" and app.clipboard().text() == w.logmodel.items[0][2]
    # Pages open by number, in the order of the rail.
    for n, page in enumerate((0, 3, 1, 2, 5, 6, 4), 1):
        press(w, Qt.Key_0 + n, Qt.ControlModifier)
        assert w.stack.currentIndex() == page, (n, w.stack.currentIndex())
    w.navigate(0)
    # A muted microphone is reported during the recording, not after it.
    w.hotkey("down")
    assert w.phase == "recording"
    w.capture.size, w.capture.last_packet = 32000 * 4, time.monotonic()
    w.capture.level = 0
    w.poll()
    assert w.silent and w.bar.silent and "Не слышу" in w.key_help.text()
    w.capture.level = 0.2
    w.poll()
    assert not w.silent and not w.bar.silent and "Не слышу" not in w.key_help.text()
    w.cancel()
    assert w.phase == "ready"
    # Words typed just before the exit are not lost.
    w.words.setPlainText(w.words.toPlainText() + "\nПоследнее слово")


if __name__ == "__main__":
    check()
