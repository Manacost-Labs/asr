"""Manacost ASR desktop for Windows and macOS."""

import sys
import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSettings, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QDesktopServices,
    QFont,
    QGuiApplication,
    QIcon,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QFrame,
    QHeaderView,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPlainTextEdit,
    QScrollArea,
    QStackedWidget,
    QSystemTrayIcon,
    QTableView,
    QWidget,
)

import catalog
import native
from bg_text import format_bg
from engine import (
    FULL,
    LIMIT,
    PERSONAL,
    PLAIN,
    PROFILES,
    Backend,
    Capture,
    bundle_check,
    phrases,
    terms,
)
from ui import (
    DIM,
    MINT,
    STYLE,
    Combo,
    Switch,
    Table,
    Wave,
    box,
    button,
    icon,
    label,
    mark,
    panel,
)

PAGES = ("Диктовка", "Карты", "Мои слова", "История", "Настройки")
GLYPHS = ("mic", "cards", "book", "history", "settings")


def pretty(n):
    return f"{n:,}".replace(",", " ")


def stamp(seconds):
    s = int(seconds)
    return f"{s // 60:02d}:{s % 60:02d}"


def change_style(widget, name):
    widget.setObjectName(name)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def table(headers):
    v = QTableView()
    model = Table(headers)
    v.setModel(model)
    v.verticalHeader().hide()
    v.verticalHeader().setDefaultSectionSize(44)
    v.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    v.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    v.setSelectionBehavior(QAbstractItemView.SelectRows)
    v.setSelectionMode(QAbstractItemView.SingleSelection)
    v.setEditTriggers(QAbstractItemView.NoEditTriggers)
    v.setShowGrid(False)
    v.setWordWrap(False)
    return v, model


class Bubble(QFrame):
    def __init__(self):
        super().__init__(
            None,
            Qt.ToolTip
            | Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.WindowDoesNotAcceptFocus
            | Qt.WindowTransparentForInput,
        )
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(300, 54)
        row = box(self, True, 0)
        base = panel("bubble")
        row.addWidget(base)
        content = box(base, True, 10)
        self.status = label("●  00:00", "mint")
        self.wave = Wave(True)
        content.addWidget(self.status)
        content.addWidget(self.wave, 1)

    def display(self, text):
        self.status.setText(text)
        if not self.isVisible():
            screen = QGuiApplication.screenAt(self.cursor().pos()) or QGuiApplication.primaryScreen()
            work = screen.availableGeometry()
            self.move(work.center().x() - self.width() // 2, work.bottom() - self.height() - 38)
            self.show()


class Window(QMainWindow):
    def __init__(self, backend, prefs=None, platform=native.install, personal=PERSONAL):
        super().__init__()
        self.backend = backend
        self.prefs = prefs if prefs is not None else QSettings("Manacost", "ASR")
        self.personal = personal
        self.capture = Capture(backend.send)
        self.phase = "loading"
        self.key = None
        self.target = None
        self.session = []
        self.device_ids = [None]
        self.active_profile = FULL
        self.native = None
        self.hot_ok = False
        self.tray = None
        self.setWindowTitle("Manacost ASR")
        self.setMinimumSize(900, 660)
        self.resize(1060, 730)
        self.setWindowIcon(QIcon(mark(128)))
        base = QWidget()
        base.setObjectName("bodyRoot")
        self.setCentralWidget(base)
        shell = box(base, True, 0, 0)
        rail = panel("rail")
        rail.setFixedWidth(217)
        shell.addWidget(rail)
        left = box(rail, False, 16, 6)
        left.setContentsMargins(15, 26, 15, 20)
        brand = box(None, True, 0, 10)
        brand.setContentsMargins(9, 0, 0, 0)
        logo = label()
        logo.setPixmap(mark(84).scaled(40, 40, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        brand.addWidget(logo)
        title = box(None, False, 0, 1)
        title.addWidget(label("Manacost", "logo"))
        title.addWidget(label("VOICE  /  ASR", "brand"))
        brand.addLayout(title, 1)
        left.addLayout(brand)
        left.addSpacing(32)
        left.addWidget(label("   РАБОЧАЯ ОБЛАСТЬ", "caption"))
        left.addSpacing(5)
        self.nav = []
        for i, name in enumerate(PAGES):
            if i == 4:
                left.addStretch()
            b = button("  " + name, lambda checked=False, n=i: self.navigate(n), GLYPHS[i], "nav")
            b.setCheckable(True)
            b.setIconSize(QSize(20, 20))
            self.nav.append(b)
            left.addWidget(b)
        left.addSpacing(10)
        left.addWidget(label("   TinyASR   ·   RU", "dim"))
        left.addWidget(label("   Версия 0.2   /   Офлайн", "muted"))
        area = box(None, False, 0, 17)
        area.setContentsMargins(30, 25, 30, 22)
        shell.addLayout(area, 1)
        heading = box(None, True)
        self.page_title = label("", "title")
        heading.addWidget(self.page_title)
        heading.addStretch()
        self.state = label("Подготовка…", "pill")
        heading.addWidget(self.state)
        area.addLayout(heading)
        self.stack = QStackedWidget()
        area.addWidget(self.stack, 1)
        self.bubble = Bubble()
        self.make_voice()
        self.make_catalog()
        self.make_terms()
        self.make_history()
        self.make_settings()
        self.navigate(0)
        self.note = label("Запуск движка…", "dim")
        self.note.setWordWrap(True)
        self.profile.currentTextChanged.connect(lambda value: self.normalize.setEnabled(value != PLAIN))
        area.addWidget(self.note)
        self.bubble_timer = QTimer(self)
        self.bubble_timer.setSingleShot(True)
        self.bubble_timer.timeout.connect(self.bubble.hide)
        try:
            self.native = platform(self, self.hotkey)
        except Exception as exc:
            self.hot_status.setText(str(exc))
        self.register()
        self.make_tray()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(35)
        self.escape = QShortcut(QKeySequence("Esc"), self)
        self.escape.activated.connect(self.cancel)
        self.find = QShortcut(QKeySequence.StandardKey.Find, self)
        self.find.activated.connect(self.find_card)
        self.refresh_devices()

    def page(self, name=""):
        page = QWidget()
        self.stack.addWidget(page)
        layout = box(page, False, 0, 16)
        if name:
            layout.addWidget(label(name, "dim"))
        return layout

    def choice(self, key, items):
        w = Combo()
        w.addItems(items)
        w.setCurrentText(self.prefs.value(key, items[0]))
        w.currentTextChanged.connect(lambda value: self.prefs.setValue(key, value))
        return w

    def switch(self, key, default):
        w = Switch(self.prefs.value(key, default, type=bool))
        w.toggled.connect(lambda value: self.prefs.setValue(key, value))
        return w

    def make_voice(self):
        layout = self.page()
        deck = panel("record")
        body = box(deck, False, 20, 7)
        top = box(None, True)
        self.mic_name = label("Системный микрофон", "dim")
        mic = label()
        mic.setPixmap(icon("mic", MINT).pixmap(19, 19))
        top.addWidget(mic)
        top.addWidget(self.mic_name, 1)
        self.profile = self.choice("profile", list(PROFILES))
        self.profile.setFixedWidth(222)
        top.addWidget(self.profile)
        body.addLayout(top)
        self.wave = Wave()
        self.wave.setMinimumHeight(83)
        self.wave.setMaximumHeight(155)
        body.addWidget(self.wave, 1)
        self.clock = label("00:00", "clock")
        body.addWidget(self.clock, 0, Qt.AlignHCenter)
        controls = box(None, True)
        controls.addStretch()
        self.record = button("  Начать запись", self.toggle, "mic", "go", "#0b362b")
        self.record.setEnabled(False)
        controls.addWidget(self.record)
        self.abort = button("Отмена", self.cancel, None, "flat")
        self.abort.hide()
        controls.addWidget(self.abort)
        controls.addStretch()
        body.addLayout(controls)
        shortcut = box(None, True, 0, 7)
        shortcut.addStretch()
        self.key_help = label("Или удерживайте", "dim")
        self.key_tag = label("", "keycap")
        shortcut.addWidget(self.key_help)
        shortcut.addWidget(self.key_tag)
        shortcut.addStretch()
        body.addSpacing(2)
        body.addLayout(shortcut)
        layout.addWidget(deck, 6)
        card = panel()
        cardbody = box(card, False, 19, 10)
        caption = box(None, True)
        caption.addWidget(label("Расшифровка", "sub"))
        self.count = label("0 слов", "muted")
        caption.addWidget(self.count)
        caption.addStretch()
        for title, fn, glyph in [
            ("Сохранить текст", self.export, "export"),
            ("Очистить", self.clear, "trash"),
        ]:
            b = button("", fn, glyph, "flat", DIM)
            b.setToolTip(title)
            b.setAccessibleName(title)
            caption.addWidget(b)
        self.copy_btn = button(" Копировать", self.copy, "copy")
        caption.addWidget(self.copy_btn)
        cardbody.addLayout(caption)
        self.editor = QPlainTextEdit()
        self.editor.setObjectName("editor")
        self.editor.setPlaceholderText("Здесь появится текст. Его можно отредактировать перед отправкой.")
        self.editor.setMinimumHeight(65)
        self.editor.textChanged.connect(self.counter)
        cardbody.addWidget(self.editor, 1)
        footer = box(None, True)
        self.autopaste = self.switch("paste", True)
        self.autopaste.setAccessibleName("Вставлять в исходное окно")
        footer.addWidget(self.autopaste)
        footer.addWidget(label("Автовставка", "dim"))
        footer.addStretch()
        self.normalize = self.switch("normalize", True)
        self.normalize.setAccessibleName("Исправления Полей сражений")
        footer.addWidget(self.normalize)
        footer.addWidget(label("Правки БГ", "dim"))
        cardbody.addLayout(footer)
        layout.addWidget(card, 4)
        self.counter()

    def make_catalog(self):
        layout = self.page(
            f"{pretty(len(catalog.rows()))} ID  ·  {pretty(len(catalog.card_lines().splitlines()))} русских названия  ·  База на устройстве"
        )
        line = box(None, True)
        self.query = QLineEdit()
        self.query.setPlaceholderText("Название на русском или английском, ID")
        self.query.setClearButtonEnabled(True)
        line.addWidget(self.query, 1)
        self.group = Combo()
        self.group.addItem("Все карты", None)
        for key, value in catalog.GROUPS.items():
            self.group.addItem(value, key)
        line.addWidget(self.group)
        layout.addLayout(line)
        surface = panel()
        inside = box(surface, False, 12, 10)
        self.table, self.cards = table(["Название", "English", "ID", "Группа"])
        header = self.table.horizontalHeader()
        for i, width in ((2, 78), (3, 144)):
            header.setSectionResizeMode(i, QHeaderView.Fixed)
            header.resizeSection(i, width)
        self.table.doubleClicked.connect(self.copy_card)
        inside.addWidget(self.table, 1)
        foot = box(None, True)
        self.found = label("", "dim")
        foot.addWidget(self.found)
        foot.addStretch()
        foot.addWidget(button(" Название", self.copy_card, "copy"))
        foot.addWidget(button(" В мои слова", self.favorite, "star", "primary", "#113a31"))
        inside.addLayout(foot)
        layout.addWidget(surface, 1)
        self.search_timer = QTimer(self)
        self.search_timer.setSingleShot(True)
        self.search_timer.timeout.connect(self.search)
        self.query.textChanged.connect(lambda: self.search_timer.start(140))
        self.group.currentIndexChanged.connect(self.search)

    def make_terms(self):
        layout = self.page("Храните здесь имена, игровой сленг и фразы, которые часто диктуете.")
        frame = panel()
        inside = box(frame, False, 22, 14)
        inside.addWidget(label("Личные подсказки", "sub"))
        inside.addWidget(label("По одной на строку. Активны во всех профилях, кроме «Без подсказок».", "dim"))
        self.words = QPlainTextEdit()
        self.words.setPlaceholderText("Манакост\nДайвить на шестёрку\nТит Ривендер")
        self.words_total = label("", "dim")
        self.words.textChanged.connect(self.count_terms)
        self.personal_text = ""
        self.words_error = ""
        try:
            if self.personal.exists():
                self.personal_text = self.personal.read_text(encoding="utf-8")
        except (OSError, ValueError) as exc:
            self.words_error = str(exc)
        self.words.setPlainText(self.personal_text)
        self.count_terms()
        inside.addWidget(self.words, 1)
        row = box(None, True)
        row.addWidget(self.words_total)
        row.addStretch()
        row.addWidget(
            button("Отменить правки", lambda: self.words.setPlainText(self.personal_text), None, "flat")
        )
        row.addWidget(button(" Сохранить", self.save_terms, "check", "primary", "#0a352a"))
        inside.addLayout(row)
        layout.addWidget(frame)

    def make_history(self):
        layout = self.page("Последние 50 записей этой сессии. После выхода история исчезнет.")
        self.filter_text = QLineEdit()
        self.filter_text.setClearButtonEnabled(True)
        self.filter_text.setPlaceholderText("Найти фразу в расшифровках")
        self.filter_text.textChanged.connect(self.history)
        layout.addWidget(self.filter_text)
        area = panel()
        col = box(area, False, 14)
        self.log, self.logmodel = table(["Время", "Длина", "Расшифровка"])
        for i in [0, 1]:
            self.log.horizontalHeader().setSectionResizeMode(i, QHeaderView.Fixed)
            self.log.horizontalHeader().resizeSection(i, 86)
        self.log.doubleClicked.connect(self.reopen)
        col.addWidget(self.log)
        row = box(None, True)
        row.addWidget(button(" Очистить историю", self.forget, "trash", "flat", DIM))
        row.addStretch()
        row.addWidget(button(" Копировать", self.copy_history, "copy"))
        row.addWidget(button("В редактор", self.reopen, None, "primary"))
        col.addLayout(row)
        layout.addWidget(area)

    def make_settings(self):
        layout = self.page()
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.NoFrame)
        view = QWidget()
        view.setObjectName("bodyRoot")
        sc.setWidget(view)
        layout.addWidget(sc)
        col = box(view, False, 0, 12)

        def entry(title, hint, w, extra=None):
            card = panel()
            inner = box(card, True, 16)
            lines = box(None, False, 0, 4)
            lines.addWidget(label(title, "sub"))
            sub = label(hint, "dim")
            sub.setWordWrap(True)
            lines.addWidget(sub)
            inner.addLayout(lines, 1)
            inner.addWidget(w)
            w.setAccessibleName(title)
            if extra:
                inner.addWidget(extra)
            col.addWidget(card)
            return sub

        self.global_on = self.switch("global", True)
        self.shortcut = self.choice("key", list(native.SHORTCUTS))
        self.hot_status = entry("Глобальная клавиша", "", self.shortcut, self.global_on)
        self.shortcut.currentTextChanged.connect(self.register)
        self.global_on.toggled.connect(self.register)
        self.devices = Combo()
        self.devices.setFixedWidth(245)
        self.devices.currentIndexChanged.connect(self.set_device)
        reload_btn = button("", self.refresh_devices, "refresh", "flat")
        reload_btn.setToolTip("Обновить список микрофонов")
        entry("Микрофон", "Звук обрабатывается на устройстве.", self.devices, reload_btn)
        self.copy_after = self.switch("copy", False)
        entry(
            "Копировать результат",
            "При автовставке буфер обмена всегда заменяется текстом диктовки.",
            self.copy_after,
        )
        self.overlay = self.switch("overlay", True)
        entry("Индикатор записи", "Показывать таймер и уровень звука поверх других окон.", self.overlay)
        self.keep = self.switch("history", True)
        self.keep.toggled.connect(lambda enabled: None if enabled else self.forget())
        entry("История сеанса", "При отключении список сразу очистится.", self.keep)
        self.minimize = self.switch("tray", False)
        entry(
            "Сворачивать при закрытии",
            "Если доступен системный трей, окно можно вернуть через значок.",
            self.minimize,
        )
        if sys.platform == "darwin":
            entry(
                "Автовставка в macOS",
                "Разрешите универсальный доступ для Manacost ASR.",
                button(
                    "Открыть настройки",
                    lambda: QDesktopServices.openUrl(
                        QUrl("x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")
                    ),
                ),
            )
        col.addStretch()

    def navigate(self, index):
        self.stack.setCurrentIndex(index)
        self.page_title.setText(PAGES[index])
        for i, b in enumerate(self.nav):
            b.setChecked(i == index)
            b.setIcon(icon(GLYPHS[i], MINT if i == index else DIM))
        if index == 1:
            self.search()
            self.query.setFocus()
        elif index == 3:
            self.history()

    def find_card(self):
        self.navigate(1)
        self.query.selectAll()

    def search(self):
        rows = catalog.search(self.query.text(), self.group.currentData())
        self.cards.replace([(ru, en, num, catalog.GROUPS[g]) for ru, en, num, g in rows])
        self.found.setText(f"Найдено  ·  {pretty(len(rows))}" if rows else "Нет совпадений")
        if rows:
            self.table.selectRow(0)
            self.table.scrollToTop()

    def selected(self, view, model, column):
        row = view.currentIndex().row()
        if 0 <= row < len(model.items):
            return model.items[row][column]
        return ""

    def copy_card(self):
        self.copy_text(self.selected(self.table, self.cards, 0))

    def favorite(self):
        name = self.selected(self.table, self.cards, 0)
        if not name:
            return
        try:
            if name.casefold() in terms(self.words.toPlainText()):
                self.note.setText("Название уже есть в личном словаре.")
                return
        except ValueError as exc:
            self.note.setText(str(exc))
            return
        dirty = self.words.toPlainText() != self.personal_text
        self.words.appendPlainText(name)
        if dirty:
            self.navigate(2)
            self.note.setText("Название добавлено к черновику. Сохраните изменения.")
        else:
            self.save_terms()

    def count_terms(self):
        text = self.words.toPlainText()
        try:
            count = len(terms(text))
            dirty = "  ·  Не сохранено" if text != self.personal_text else ""
            self.words_total.setText(f"{count} из 1 000{dirty}")
        except ValueError as exc:
            self.words_total.setText(str(exc))

    def save_terms(self):
        try:
            cleaned = "\n".join(terms(self.words.toPlainText()).values())
            self.personal.parent.mkdir(parents=True, exist_ok=True)
            from tempfile import NamedTemporaryFile

            with NamedTemporaryFile(dir=self.personal.parent, mode="w", encoding="utf-8", delete=False) as f:
                f.write(cleaned)
            Path(f.name).replace(self.personal)
            self.personal_text = cleaned
            self.words_error = ""
            self.words.setPlainText(cleaned)
            self.note.setText("Личный словарь сохранён. Изменения действуют со следующей записи.")
        except (ValueError, OSError) as exc:
            self.note.setText(str(exc))

    def history(self):
        q = self.filter_text.text().strip().casefold()
        rows = [r for r in self.session if q in r[2].casefold()]
        self.logmodel.replace(rows)
        if rows:
            self.log.selectRow(0)

    def reopen(self):
        text = self.selected(self.log, self.logmodel, 2)
        if text:
            self.editor.setPlainText(text)
            self.navigate(0)

    def copy_history(self):
        self.copy_text(self.selected(self.log, self.logmodel, 2))

    def forget(self):
        self.session.clear()
        self.history()

    def counter(self):
        n = len(self.editor.toPlainText().split())
        tail = "слов"
        if not 11 <= n % 100 <= 14:
            if n % 10 == 1:
                tail = "слово"
            elif 2 <= n % 10 <= 4:
                tail = "слова"
        self.count.setText(f"{pretty(n)} {tail}")
        self.copy_btn.setEnabled(bool(n))

    def copy_text(self, text):
        if not text:
            return False
        clipboard = QApplication.clipboard()
        clipboard.setText(text)
        if clipboard.text() != text:
            self.note.setText("Буфер обмена недоступен. Текст остался в приложении.")
            return False
        self.note.setText("Скопировано в буфер обмена.")
        return True

    def copy(self):
        self.copy_text(self.editor.toPlainText())

    def clear(self):
        self.editor.clear()

    def export(self):
        text = self.editor.toPlainText()
        if not text.strip():
            self.note.setText("Редактор пуст.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить текст", "Manacost.txt", "Текст (*.txt)")
        if path:
            try:
                Path(path).write_text(text, encoding="utf-8")
                self.note.setText("Текст сохранён.")
            except OSError as exc:
                self.note.setText(str(exc))

    def refresh_devices(self):
        chosen = self.prefs.value("device", "")
        self.devices.blockSignals(True)
        self.devices.clear()
        self.device_ids = [None]
        self.devices.addItem("Системный микрофон")
        try:
            import miniaudio

            for device in miniaudio.Devices().get_captures():
                self.device_ids.append(device["id"])
                self.devices.addItem(device["name"])
        except Exception:
            self.note.setText("Не удалось получить список микрофонов. Выбран системный.")
        self.devices.setCurrentIndex(max(0, self.devices.findText(chosen)))
        self.devices.blockSignals(False)
        self.set_device()

    def set_device(self):
        name = self.devices.currentText()
        self.prefs.setValue("device", name)
        self.mic_name.setToolTip(name)
        self.mic_name.setText(self.mic_name.fontMetrics().elidedText(name, Qt.ElideRight, 290))

    def register(self):
        name = self.shortcut.currentText() if self.global_on.isChecked() else None
        self.hot_ok = False
        info = "Глобальная клавиша выключена."
        if self.native:
            try:
                self.native.set_key(name)
                if name:
                    info = "Удерживайте для записи в любом приложении. Отпустите для вставки."
                    self.hot_ok = True
            except OSError as exc:
                info = str(exc)
        elif name:
            info = self.hot_status.text() or "Глобальная клавиша недоступна на этой системе."
        self.hot_status.setText(info)
        self.shortcut.setEnabled(bool(name))
        self.key_help.setText("Или удерживайте" if self.hot_ok else info)
        self.key_help.setWordWrap(True)
        self.key_tag.setText(name or "")
        self.key_tag.setVisible(self.hot_ok)

    def make_tray(self):
        if not QSystemTrayIcon.isSystemTrayAvailable():
            self.minimize.setEnabled(False)
            return
        self.tray = QSystemTrayIcon(self.windowIcon(), self)
        self.tray.setToolTip("Manacost ASR")
        self.menu = QMenu(self)
        self.menu.addAction("Открыть", self.restore)
        self.menu.addAction("Выйти", QApplication.quit)
        self.tray.setContextMenu(self.menu)
        self.tray.activated.connect(
            lambda reason: self.restore() if reason == QSystemTrayIcon.Trigger else None
        )
        self.tray.show()

    def restore(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, event):
        if self.tray and self.minimize.isChecked():
            self.cancel()
            self.hide()
            event.ignore()
        else:
            event.accept()
            QApplication.quit()

    def shutdown(self):
        self.timer.stop()
        self.bubble.hide()
        if self.tray:
            self.tray.hide()
        if self.native:
            self.native.close()
        try:
            self.capture.stop(True)
        finally:
            self.backend.close()

    def hotkey(self, action):
        if action == "down" and self.hot_ok and not QApplication.activeModalWidget():
            self.start("global")
        elif action in ("up", "cancel"):
            self.release("global", action == "cancel")

    def toggle(self):
        if self.phase == "ready":
            self.start("button")
        elif self.phase == "recording":
            self.release(self.key)

    def cancel(self):
        if self.phase == "recording":
            self.release(self.key, True)
        elif self.phase == "processing":
            self.discard = True
            self.target = None
            self.bubble.hide()
            self.note.setText("Запись отменена.")
        elif self.phase == "sending":
            self.idle("Вставка отменена.")

    def set_phase(self, phase):
        self.phase = phase
        live = phase == "recording"
        ready = phase == "ready"
        self.state.setText(
            {
                "ready": "●  Готово",
                "recording": "●  Запись",
                "processing": "Распознавание…",
                "sending": "Вставка…",
                "error": "Ошибка движка",
            }[phase]
        )
        self.record.setEnabled(live or ready)
        self.record.setText("  Завершить" if live else "  Начать запись")
        self.record.setIcon(icon("stop" if live else "mic", "#391619" if live else "#0b362b"))
        change_style(self.record, "stop" if live else "go")
        self.abort.setVisible(live or phase in ("processing", "sending"))
        for w in (self.profile, self.stack.widget(4), self.normalize, self.autopaste):
            w.setEnabled(ready or phase == "error")
        self.normalize.setEnabled(ready and self.profile.currentText() != PLAIN)

    def idle(self, message, short=""):
        self.pending_text = ""
        self.target = self.key = None
        self.set_phase("ready")
        self.note.setText(message)
        if short and self.bubble.isVisible():
            self.bubble.display(short)
            self.bubble_timer.start(1600)
        else:
            self.bubble.hide()

    def start(self, key):
        if self.phase != "ready":
            return
        self.discard = False
        self.active_profile = self.profile.currentText()
        self.target = None
        if key == "global" and self.autopaste.isChecked():
            try:
                self.target = self.native.target()
            except Exception:
                self.target = None
        try:
            hints = phrases(self.active_profile, self.personal_text)
            self.capture.start(hints, device_id=self.device_ids[self.devices.currentIndex()])
        except Exception as exc:
            self.idle(f"Запись не началась. Проверьте микрофон и словарь. {exc}")
            if key == "global" and self.overlay.isChecked():
                self.bubble.display("Ошибка записи")
                self.bubble_timer.start(2000)
            return
        self.key = key
        self.clock.setText("00:00")
        self.set_phase("recording")
        self.note.setText("Идёт запись. Лимит одной фразы — 2 минуты.")
        self.bubble_timer.stop()
        if key == "global" and self.overlay.isChecked():
            self.bubble.display("●  00:00")
        else:
            self.bubble.hide()

    def release(self, key, cancel=False):
        if self.phase != "recording" or self.key != key:
            return
        try:
            submitted = self.capture.stop(cancel)
        except Exception as exc:
            self.idle(str(exc))
            return
        if not submitted:
            self.idle("Запись отменена." if cancel else "Слишком короткая запись.")
            return
        self.set_phase("processing")
        self.note.setText("Распознавание на устройстве…")
        if self.bubble.isVisible():
            self.bubble.display("Распознаю…")

    def result(self, text):
        if self.phase != "processing":
            return
        if self.discard or not text.strip():
            self.idle(
                "Запись отменена." if self.discard else "Речь не обнаружена.",
                "Нет речи" if not self.discard else "",
            )
            return
        if self.normalize.isChecked() and self.active_profile != PLAIN:
            text = format_bg(text)
        self.editor.setPlainText(text)
        if self.keep.isChecked():
            self.session.insert(0, (datetime.now().strftime("%H:%M"), stamp(self.capture.size / 32000), text))
            del self.session[50:]
            self.history()
        if self.target is not None:
            self.set_phase("sending")
            self.pending_text = text
            self.deadline = time.monotonic() + 1.5
            self.deliver()
        elif self.copy_after.isChecked() and self.copy_text(text):
            self.idle("Текст скопирован.", "Скопировано")
        elif self.key == "global" and self.autopaste.isChecked():
            self.idle("Не удалось определить поле ввода. Текст в редакторе Manacost.", "В редакторе")
        else:
            self.idle("Текст готов к редактированию.", "Готово")

    def deliver(self):
        try:
            if self.target is not None and self.target == self.native.target():
                if self.native.modifiers() and time.monotonic() < self.deadline:
                    return
                if not self.native.modifiers() and self.copy_text(self.pending_text):
                    if self.native.paste(self.target):
                        self.idle("Отправлена команда вставки. Текст также в буфере обмена.", "Готово")
                        return
        except Exception:
            pass
        self.idle("Вставка пропущена. Текст остался в редакторе Manacost.", "Без вставки")

    def poll(self):
        while not self.backend.events.empty():
            kind, value = self.backend.events.get()
            if kind == "ready":
                self.idle(self.words_error or "Звук обрабатывается локально. Записи не сохраняются.")
            elif kind == "error":
                try:
                    self.capture.stop(True)
                except Exception:
                    pass
                self.target = None
                self.bubble.hide()
                self.set_phase("error")
                self.note.setText(value)
            elif kind == "text":
                self.result(value)
        active = self.phase == "recording"
        if active:
            duration = self.capture.size / 32000
            self.clock.setText(stamp(duration))
            if self.bubble.isVisible():
                self.bubble.display("●  " + stamp(duration))
            if self.capture.size >= LIMIT:
                self.release(self.key)
            elif time.monotonic() - self.capture.last_packet > 4:
                self.cancel()
                self.note.setText("Микрофон не отвечает. Проверьте устройство в настройках.")
        elif self.phase == "sending":
            self.deliver()
        self.wave.tick(active, self.capture.level)
        self.bubble.wave.tick(active, self.capture.level)


def application():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    if sys.platform == "win32":
        app.setFont(QFont("Segoe UI"))
    app.setStyleSheet(STYLE)
    app.setApplicationName("Manacost ASR")
    return app


if __name__ == "__main__":
    if "--check" in sys.argv:
        app = application()
        owner = QWidget()
        adapter = native.install(owner, lambda _: None)
        if adapter:
            try:
                adapter.set_key(native.SHORTCUTS[0])
                app.processEvents()
                adapter.set_key(None)
            finally:
                adapter.close()
        bundle_check()
    else:
        app = application()
        root = Window(Backend())
        app.aboutToQuit.connect(root.shutdown)
        root.show()
        sys.exit(app.exec())
