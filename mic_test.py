"""Modal microphone test. Capture and replay are isolated from dictation and paste."""

import time
from html import escape, unescape

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QDialog, QPlainTextEdit, QProgressBar, QTextBrowser

from benchmark import Trial, compare, recommend, signal_info, words
from engine import BG, FULL, Capture
from ui import DIM, TEXT, WHITE, Combo, box, button, change_style, fit, label, panel, set_glyph, tone

EXAMPLES = {
    "Поля сражений": "На Полях сражений не будем апать таверну. Лучше собрать триплет, зафризить магазин и найти Бранна.",
    "Бранн и Тит": "Бранн Бронзобород один из лучших выборов на Полях сражений. В таверне появился Тит Ривендер.",
    "Карты БГ": "В таверне появились Пещерная гидра и Бродячий кот. Миллхаус Манашторм уже собрал триплет.",
    "Названия карт": "Сначала разыграем Бранна Бронзоборода. Сейчас нужен Тит Ривендер, а потом можно дайвить на шестой тир.",
    "Карты и сленг": "Бармен Боб предлагает драконов. Будем фризить эту пару в таверне. В крайнюю правую позицию поставим Тита Ривендера.",
    "Сложные имена": "Миллхаус Манашторм покупает существ в таверне. Разыграем Кел'Тузада и Йогг-Сарона. В колоде остался Зиллиакс.",
    "Обычная речь": "Сегодня вечером я закончу работу над статьёй, проверю заголовок и отправлю текст редактору. Не забудь про встречу.",
}
TARGETS = {
    "Бранн и Тит": ("Бранн Бронзобород", "Тит Ривендер"),
    "Карты БГ": ("Пещерная гидра", "Бродячий кот", "Миллхаус Манашторм"),
    "Названия карт": ("Бранна Бронзоборода", "Тит Ривендер"),
    "Сложные имена": ("Миллхаус Манашторм", "Кел'Тузада", "Йогг-Сарона", "Зиллиакс"),
}
LIMIT = 30 * 32000


def card_report(example, reference, raw, edited):
    targets = TARGETS.get(example)
    if not targets or reference != EXAMPLES[example]:
        return ""

    def misses(value):
        line = " " + " ".join(words(value)) + " "
        return [name for name in targets if " " + " ".join(words(name)) + " " not in line]

    missing = misses(edited)
    count = len(targets)
    result = f"Имена карт   {count - len(misses(raw))} из {count} до правок  →  {count - len(missing)} из {count} после"
    if missing:
        result += "   ·   Проверьте «" + "», «".join(missing) + "»"
    return result


class MicTest(QDialog):
    def __init__(self, owner, nvidia):
        super().__init__(owner)
        self.owner = owner
        self.nvidia = nvidia
        self.setWindowTitle("Manacost  ·  Тест микрофона")
        self.setObjectName("review")
        fit(self, 880, 680)
        self.buf = bytearray()
        self.audio = b""
        self.capture = Capture(self.packet)
        self.trial = None
        self.results = []
        self.warning = ""
        self.chosen = None
        self.report = ""
        self.selection = None
        self.player = None
        self.active_profile = owner.profile.currentText()
        layout = box(self, False, 22, 12)
        top = box(None, True)
        top.addWidget(label("Тест микрофона", "headline"))
        top.addStretch()
        top.addWidget(label(self.active_profile + "   ·   " + owner.quality.currentText(), "category"))
        layout.addLayout(top)
        controls = box(None, True, 0, 8)
        self.device = Combo()
        self.device.setSizeAdjustPolicy(Combo.AdjustToMinimumContentsLengthWithIcon)
        self.device.setMinimumContentsLength(12)
        self.device.addItems([owner.devices.itemText(i) for i in range(owner.devices.count())])
        self.device.setCurrentIndex(owner.devices.currentIndex())
        self.device.setAccessibleName("Микрофон для теста")
        self.device.currentIndexChanged.connect(self.device_changed)
        controls.addWidget(self.device, 3)
        self.example = Combo()
        self.example.addItems(list(EXAMPLES))
        if self.active_profile not in (FULL, BG):
            self.example.setCurrentText("Обычная речь")
        self.example.setAccessibleName("Пример для чтения")
        controls.addWidget(self.example, 2)
        layout.addLayout(controls)
        pane = panel()
        col = box(pane, False, 16, 8)
        col.addWidget(label("Прочитайте вслух или впишите свой текст", "item"))
        self.sample = QPlainTextEdit()
        self.sample.setObjectName("sample")
        self.sample.setAccessibleName("Эталон для сравнения")
        self.sample.document().setDocumentMargin(1)
        self.sample.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.sample.setPlainText(EXAMPLES[self.example.currentText()])
        self.sample.setFixedHeight(72)
        self.sample.textChanged.connect(self.changed)
        self.example.currentTextChanged.connect(lambda key: self.sample.setPlainText(EXAMPLES[key]))
        col.addWidget(self.sample)
        row = box(None, True, 0, 10)
        self.record = button(" Записать тест", self.toggle, "mic", "primary")
        self.time = label("00:00", "sub")
        self.level = QProgressBar()
        self.level.setTextVisible(False)
        self.level.setRange(0, 100)
        self.level.setValue(0)
        self.level.setAccessibleName("Уровень микрофона")
        self.cancel = button(" Отмена", self.abort, "close", "flat", DIM)
        self.retry = button(" Повторить замер", self.run_trial, "refresh")
        self.retry.setToolTip("Распознать ту же запись ещё раз")
        row.addWidget(self.record)
        row.addWidget(self.time)
        row.addWidget(self.level, 1)
        self.listen = button(" Прослушать", self.playback, "play")
        self.listen.setAutoDefault(False)
        self.listen.setToolTip("Прослушать запись через системное устройство вывода")
        row.addWidget(self.listen)
        row.addWidget(self.retry)
        row.addWidget(self.cancel)
        col.addLayout(row)
        layout.addWidget(pane)
        self.hint = label(
            "Нажмите «Записать тест», прочитайте текст и завершите запись. Лимит — 30 секунд.", "dim"
        )
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.details = QTextBrowser()
        self.details.setOpenLinks(False)
        self.details.setObjectName("testReport")
        self.details.setMinimumHeight(124)
        layout.addWidget(self.details, 1)
        footer = box(None, True)
        self.copy = button(" Копировать отчёт", self.copy_report, "copy", "flat", DIM)
        self.apply = button("", self.apply_choice, None, "primary")
        self.close_btn = button("Закрыть", self.reject)
        footer.addWidget(self.copy)
        footer.addStretch()
        footer.addWidget(self.apply)
        footer.addWidget(self.close_btn)
        layout.addLayout(footer)
        for btn in (self.record, self.copy, self.retry, self.apply, self.close_btn, self.cancel):
            btn.setAutoDefault(False)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(45)
        self.finished.connect(self.cleanup)
        self.empty()

    def empty(self):
        compare_line = (
            "На Windows тест сравнит CPU и NVIDIA CUDA, если видеокарта доступна."
            if self.nvidia
            else "На этой системе тест измеряет скорость CPU."
        )
        self.details.setHtml(f"""<p style="font-size:16px;color:{tone("accent")}"><b>Скорость и точность</b></p>
        <p>Одна запись, прогрев и три замера. {compare_line}</p>
        <p style="color:{tone("dim")}">Ошибки считаются по словам без учёта регистра, пунктуации и различий е/ё.
        Запись хранится в памяти до закрытия теста. Текст никуда не вставляется.</p>""")
        self.results = []
        self.report = ""
        self.chosen = None
        self.controls()

    def device_changed(self, index):
        self.owner.devices.setCurrentIndex(index)
        self.audio = b""
        self.time.setText("00:00")
        self.level.setValue(0)
        self.empty()
        self.hint.setText("Выбранный микрофон будет использоваться и для диктовки.")

    def controls(self):
        live = self.capture.active
        busy = self.trial is not None
        ready = not live and not busy
        playing = self.player is not None
        self.listen.setVisible(ready and bool(self.audio))
        self.listen.setText(" Остановить" if playing else " Прослушать")
        set_glyph(self.listen, "stop" if playing else "play", TEXT)
        self.device.setEnabled(ready and not playing)
        self.retry.setEnabled(not playing)
        self.example.setEnabled(ready)
        self.sample.setReadOnly(not ready)
        self.record.setEnabled(not busy and not playing)
        self.record.setText(
            " Завершить" if live else (" Записать заново" if self.audio else " Записать тест")
        )
        set_glyph(self.record, "stop" if live else "mic", WHITE)
        change_style(self.record, "stop" if live else "primary")
        self.retry.setVisible(ready and bool(self.audio))
        self.cancel.setVisible(not ready)
        self.copy.setEnabled(ready and bool(self.report))
        self.apply.setVisible(ready and self.chosen is not None)
        if self.chosen is not None:
            self.apply.setText("Использовать " + ("NVIDIA CUDA" if self.chosen else "CPU"))

    def stop_player(self):
        player, self.player = self.player, None
        if player:
            try:
                player.close()
            except Exception:
                self.hint.setText("Не удалось закрыть аудиоустройство.")
        self.controls()

    def playback(self):
        if self.player:
            self.stop_player()
            return
        if not self.audio or self.trial or self.capture.active:
            return
        import miniaudio

        try:
            self.player = miniaudio.PlaybackDevice(nchannels=1, sample_rate=16000, buffersize_msec=40)
            self.player.start(miniaudio.stream_raw_pcm_memory(self.audio, 1, 2))
        except Exception as exc:
            self.stop_player()
            self.hint.setText(f"Ошибка воспроизведения. {exc}")
        self.controls()

    def changed(self):
        if self.results and self.trial is None:
            self.render()

    def packet(self, code, block=b""):
        if code == b"A" and len(self.buf) < LIMIT:
            self.buf.extend(block[: LIMIT - len(self.buf)])

    def valid(self):
        if not 1 <= len(words(self.sample.toPlainText())) <= 100:
            self.hint.setText("Введите эталонный текст от 1 до 100 слов.")
            return False
        return True

    def toggle(self):
        if self.trial is not None:
            return
        if self.capture.active:
            try:
                self.capture.stop()
                self.audio = bytes(self.buf)
                self.buf.clear()
                self.run_trial()
            except Exception as exc:
                self.hint.setText(f"Ошибка микрофона. {exc}")
                self.controls()
            return
        if not self.valid():
            return
        self.audio = b""
        self.time.setText("00:00")
        self.level.setValue(0)
        self.buf.clear()
        self.empty()
        try:
            self.capture.start(b"", device_id=self.owner.device_ids[self.device.currentIndex()])
            self.hint.setText("Идёт запись. Читайте в обычном темпе, затем нажмите «Завершить».")
        except Exception as exc:
            self.hint.setText(f"Проверьте доступ к микрофону. {exc}")
        self.controls()

    def run_trial(self):
        if not self.valid():
            return
        self.warning = ""
        try:
            peak, self.warning = signal_info(self.audio)
            hints = self.owner.hints_for(self.active_profile)
        except (ValueError, OSError) as exc:
            self.audio = b""
            self.hint.setText(str(exc))
            self.controls()
            return
        self.results = []
        self.report = ""
        self.chosen = None
        self.signal = f"{len(self.audio) / 32000:.1f} с   ·   Пик {peak:.1f} дБFS"
        self.time.setText("00:%02d" % (len(self.audio) // 32000))
        self.level.setValue(round(100 * 10 ** (peak / 20)))
        self.details.setPlainText(self.signal + "\n" + self.warning)
        self.trial = Trial()
        self.controls()
        self.trial.start(self.audio, hints, 8 if self.owner.quality.currentIndex() == 1 else 4, self.nvidia)

    def poll(self):
        if self.player and not self.player.running:
            self.stop_player()
        if self.capture.active:
            self.level.setValue(min(100, int(100 * self.capture.level**0.6)))
            self.time.setText("00:%02d" % (len(self.buf) // 32000))
            if len(self.buf) >= LIMIT:
                self.toggle()
            elif time.monotonic() - self.capture.last_packet > 4:
                self.abort()
                self.hint.setText("Нет данных микрофона. Проверьте устройство и разрешения.")
        while self.trial and not self.trial.events.empty():
            kind, value = self.trial.events.get()
            if kind == "progress":
                self.hint.setText(value)
            if kind == "skip":
                self.warning = (self.warning + " " + value).strip()
            if kind == "result":
                self.results.append(value)
                self.render()
            if kind == "done":
                self.trial = None
                self.render()

    def render(self):
        self.chosen = None
        self.report = ""
        if not self.valid():
            self.details.clear()
            self.controls()
            return
        if not self.results:
            self.hint.setText(self.warning or "Не удалось измерить скорость.")
            self.controls()
            return
        reference = self.sample.toPlainText()
        lines = [
            self.signal,
            "Микрофон — " + self.device.currentText(),
            "Словарь — " + self.active_profile + " · " + self.owner.quality.currentText(),
            "Образец — " + reference,
        ]
        html = [
            f'<span style="color:{tone("dim")}">{escape(self.signal)}   ·   Медиана трёх замеров   ·   Скорость относительно длительности записи</span>'
        ]
        scores = []
        for r in self.results:
            prior = self.owner.by_rules(r.raw, self.active_profile, [])
            changes = []
            start = time.perf_counter()
            edited = self.owner.with_context(prior, self.active_profile, changes)
            elapsed = (time.perf_counter() - start) * 1000
            try:
                score = compare(reference, edited)
                raw = compare(reference, r.raw)
                rules = compare(reference, prior)
            except ValueError:
                self.hint.setText("Слишком длинная расшифровка. Повторите запись с более коротким примером.")
                self.details.clear()
                self.controls()
                return
            scores.append((r, score))
            header = f"{r.device}   ·   {r.seconds * 1000:.0f} мс   ·   {r.speed:.1f}×"
            measures = f"Ошибки по словам   {len(score.differences)} на {score.total}   ·   WER {score.wer:.1%}   ·   до правок {raw.wer:.1%}"
            if self.active_profile in (BG, FULL) and self.owner.context_mode.currentIndex() != 2:
                title = "Замен" if self.owner.context_mode.currentIndex() == 0 else "Подсказок"
                measures += f"<br>WER после правил {rules.wer:.1%}   ·   {title} по контексту {len(changes)}   ·   Проверка {elapsed:.2f} мс"
                personal = sum(e.kind == "Личное" for e in changes)
                if personal:
                    measures += f"   ·   Из личной модели {personal}"
            cards = card_report(self.example.currentText(), reference, r.raw, edited)
            if cards:
                measures += "<br>" + escape(cards)
            diff = "   ·   ".join(score.differences) or "Совпадение по всем словам"
            text = edited or "Речь не обнаружена"
            color = tone("warn") if score.differences else tone("accent")
            html.append(
                f'<div style="font-size:16px;color:{tone("accent")}"><b>{header}</b></div><div style="color:{tone("dim")}">{measures}</div><div>{escape(text)}</div><div style="color:{color}">{escape(diff)}</div>'
            )
            lines.extend(
                [
                    header,
                    unescape(measures.replace("<br>", "\n")),
                    "Распознано — " + r.raw,
                    "После правок — " + text,
                    diff,
                ]
            )
            if r.encodes:
                lines.append(f"CUDA · проходов энкодера {r.encodes}, совместных оценок декодера {r.decodes}")
        advice = ""
        if len(scores) == 2:
            self.chosen = recommend(*scores)
            if self.chosen is not None:
                advice = "Для этой записи лучше " + ("NVIDIA CUDA" if self.chosen else "CPU") + ". "
                a, b = self.results
                if scores[0][1].wer != scores[1][1].wer:
                    advice += "Меньше ошибок в тексте."
                elif b.seconds < a.seconds * 0.95:
                    advice += (
                        f"Распознавание быстрее в {a.seconds / b.seconds:.2f} раза при той же доле ошибок."
                    )
                elif a.seconds < b.seconds * 0.95:
                    advice += (
                        f"Распознавание быстрее в {b.seconds / a.seconds:.2f} раза при той же доле ошибок."
                    )
                else:
                    advice += "Скорость и доля ошибок сопоставимы."
        if self.warning:
            advice = (advice + " " + self.warning).strip()
        if not self.trial:
            self.hint.setText(
                advice
                or "Медиана трёх прогонов после прогрева. Множитель показывает скорость относительно длительности записи."
            )
        lines.extend(
            [advice, "Медиана трёх прогонов без загрузки модели. WER не учитывает пунктуацию и регистр."]
        )
        self.report = "\n".join(lines)
        self.details.setHtml("<br>".join(html))
        self.controls()

    def copy_report(self):
        if self.report:
            self.owner.copy_text(self.report)
            self.hint.setText(self.owner.note.text())

    def apply_choice(self):
        if self.chosen is not None and not self.trial:
            self.selection = self.chosen
            self.accept()

    def abort(self):
        self.stop_player()
        if self.trial:
            self.trial.stop()
        self.trial = None
        try:
            self.capture.stop(True)
        except Exception:
            pass
        self.buf.clear()
        self.audio = b""
        self.time.setText("00:00")
        self.level.setValue(0)
        self.empty()
        self.hint.setText("Запись удалена из памяти. Можно начать заново.")

    def cleanup(self, *_):
        self.timer.stop()
        self.abort()
