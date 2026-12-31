"""Manacost ASR desktop for Windows and macOS."""

import platform as system_platform
import sys
import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSettings, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QDesktopServices,
    QFont,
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
    QProgressBar,
    QScrollArea,
    QStackedWidget,
    QSystemTrayIcon,
    QTableView,
    QWidget,
)

import adaptive
import catalog
import context_lm
import dictation_edit
import native
import punctuate
from bg_text import format_bg, format_russian
from context_review import ContextReview
from controls import Review
from engine import (
    BG,
    FULL,
    LIMIT,
    PERSONAL,
    PLAIN,
    PROFILES,
    RUSSIAN,
    Backend,
    Capture,
    bundle_check,
    phrases,
    terms,
)
from learning import Rules, proposals
from mic_test import MicTest
from quickbar import QuickBar
from speech_cleanup import clean_speech
from studio import RecordButton, Signal, Transcript
from training_ui import Badge, LessonDialog, ModelBanner
from ui import (
    ACCENT,
    DIM,
    Combo,
    SearchBox,
    Switch,
    Table,
    apply_theme,
    box,
    button,
    icon,
    label,
    mark,
    panel,
)

NVIDIA = sys.platform == "win32" and system_platform.machine().lower() in ("amd64", "x86_64")
APPLE_GPU = sys.platform == "darwin" and system_platform.machine() == "arm64"

PAGES = ("Диктовка", "Карты", "Мои слова", "История", "Настройки", "Исправления", "Горячие клавиши")
GLYPHS = ("voice", "cards", "book", "history", "gear", "learn", "key")


GPU_MODES = ["Автовыбор", "Только CPU", "NVIDIA CUDA"]


def gpu_mode(prefs):
    default = GPU_MODES[0 if prefs.value("cuda", True, type=bool) else 1]
    mode = prefs.value("gpu_mode", default)
    return mode if mode in GPU_MODES else default


def backend_for(prefs):
    mode = gpu_mode(prefs)
    return Backend(
        metal=APPLE_GPU and prefs.value("metal", False, type=bool),
        cuda=NVIDIA and mode != GPU_MODES[1],
        force_cuda=NVIDIA and mode == GPU_MODES[2],
    )


def pretty(n):
    return f"{n:,}".replace(",", " ")


def stamp(seconds):
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600}:{(s // 60) % 60:02d}:{s % 60:02d}"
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


class Window(QMainWindow):
    def __init__(self, backend, prefs=None, platform=native.install, personal=PERSONAL):
        super().__init__()
        self.backend = backend
        self.prefs = prefs if prefs is not None else QSettings("Manacost", "ASR")
        self.dark = self.prefs.value("dark", False, type=bool)
        apply_theme(QApplication.instance(), self.dark)
        self.personal = personal
        self.personal_model = adaptive.PersonalModel(personal.with_name("personal_model.json"))
        self.accepted = []
        self.training_profile = FULL
        self.rules = Rules(personal.with_name("corrections.json"))
        self.applied = []
        self.baseline = ""
        self.pick = None
        self.capture = Capture(backend.send)
        self.phase = "loading"
        self.preview_token = 0
        self.next_preview = 0
        self.awaiting_preview = False
        self.discard = False
        self.key = None
        self.target = None
        self.session = []
        self.device_ids = [None]
        self.active_profile = FULL
        self.native = None
        self.hot_ok = False
        self.tray = None
        self.setWindowTitle("Manacost ASR")
        self.setMinimumSize(920, 640)
        self.resize(1140, 790)
        self.setWindowIcon(QIcon(mark(128)))
        base = QWidget()
        base.setObjectName("bodyRoot")
        self.setCentralWidget(base)
        shell = box(base, True, 0, 0)
        rail = panel("rail")
        rail.setFixedWidth(222)
        shell.addWidget(rail)
        left = box(rail, False, 16, 4)
        left.setContentsMargins(15, 23, 15, 16)
        brand = box(None, True, 0, 10)
        brand.setContentsMargins(9, 0, 0, 0)
        logo = label()
        logo.setPixmap(mark(84).scaled(40, 40, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        brand.addWidget(logo)
        title = box(None, False, 0, 1)
        title.addWidget(label("Manacost", "logo"))
        title.addWidget(label("Voice   ·   0.14", "muted"))
        brand.addLayout(title, 1)
        left.addLayout(brand)
        left.addSpacing(24)
        left.addWidget(label("   ИНСТРУМЕНТЫ", "caption"))
        left.addSpacing(5)
        self.nav = [None] * len(PAGES)
        for i in (0, 3, 1, 2, 5, 6, 4):
            name = PAGES[i]
            if i == 1:
                self.test_btn = button("  Тест микрофона", self.test_mic, "mic", "nav", DIM)
                self.test_btn.setEnabled(False)
                self.test_btn.setToolTip("Проверить скорость и точность распознавания  ·  Ctrl+M")
                self.test_btn.setIconSize(QSize(20, 20))
                left.addWidget(self.test_btn)
                left.addSpacing(20)
                left.addWidget(label("   СЛОВАРЬ", "caption"))
            if i == 6:
                left.addStretch()
                left.addWidget(panel("divider"))
                left.addSpacing(6)
            b = button("  " + name, lambda checked=False, n=i: self.navigate(n), GLYPHS[i], "nav")
            b.setCheckable(True)
            b.setIconSize(QSize(20, 20))
            self.nav[i] = b
            left.addWidget(b)
        left.addSpacing(10)
        self.device_label = button("  Движок…", lambda: self.navigate(4), "cpu", "hardware", ACCENT)
        bottom = box(None, True, 0, 6)
        bottom.addWidget(self.device_label, 1)
        self.theme_btn = button("", self.toggle_theme, None, "hardware")
        self.theme_btn.setFixedSize(40, 40)
        self.theme_btn.setStyleSheet("padding:4px;text-align:center;")
        self.refresh_theme_button()
        bottom.addWidget(self.theme_btn)
        left.addLayout(bottom)
        self.area = area = box(None, False, 0, 16)
        area.setContentsMargins(30, 23, 30, 17)
        shell.addLayout(area, 1)
        heading = box(None, True)
        self.page_title = label("", "title")
        heading.addWidget(self.page_title)
        heading.addStretch()
        self.state = label("Подготовка…", "pill")
        self.panel_btn = button(" Мини-панель", lambda: self.show_bar.toggle(), "panel")
        self.panel_btn.setToolTip("Плавающие кнопки поверх других окон")
        self.file_btn = button(" Открыть аудио", self.open_audio, "upload")
        self.file_btn.setEnabled(False)
        self.file_btn.setToolTip("Распознать WAV, MP3, FLAC или Ogg Vorbis")
        heading.addWidget(self.file_btn)
        heading.addWidget(self.panel_btn)
        heading.insertWidget(1, self.state, 0, Qt.AlignVCenter)
        area.addLayout(heading)
        self.stack = QStackedWidget()
        area.addWidget(self.stack, 1)
        self.bar = QuickBar(self)
        self.make_voice()
        self.make_catalog()
        self.make_terms()
        self.make_history()
        self.make_settings()
        self.make_rules()
        self.make_keys()
        self.navigate(0)
        self.note = label("Запуск движка…", "dim")
        self.note.setWordWrap(True)

        status = box(None, True, 0, 7)
        self.privacy = label()
        self.privacy.setPixmap(icon("local", DIM).pixmap(17, 17))
        self.privacy.setToolTip("Обработка на этом компьютере")
        status.addWidget(self.privacy)
        status.addWidget(self.note, 1)
        area.addLayout(status)
        try:
            self.native = platform(self, self.hotkey)
        except Exception as exc:
            self.hot_status.setText(str(exc))
        self.register()
        self.make_tray()
        self.bar.show_bar(self.show_bar.isChecked())
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(100)
        self.escape = QShortcut(QKeySequence("Esc"), self)
        self.escape.activated.connect(self.cancel)
        self.find = QShortcut(QKeySequence.StandardKey.Find, self)
        self.find.activated.connect(self.focus_search)
        self.save_shortcut = QShortcut(QKeySequence.StandardKey.Save, self)
        self.save_shortcut.activated.connect(
            lambda: (
                self.export() if self.stack.currentIndex() == 0 and self.phase in ("ready", "error") else None
            )
        )
        self.zoom_shortcuts = []
        for key, delta in (("Ctrl+=", 2), ("Ctrl++", 2), ("Ctrl+-", -2), ("Ctrl+0", 0)):
            shortcut = QShortcut(QKeySequence(key), self.stack.widget(0))
            shortcut.activated.connect(
                lambda change=delta: self.set_size(self.editor_size + change if change else 18)
            )
            self.zoom_shortcuts.append(shortcut)
        self.test_shortcut = QShortcut(QKeySequence("Ctrl+M"), self)
        self.test_shortcut.activated.connect(self.test_mic)
        self.check_shortcut = QShortcut(QKeySequence("Ctrl+Return"), self.stack.widget(0))
        self.check_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self.check_shortcut.activated.connect(self.check_context)
        self.refresh_devices()
        self.set_phase("loading")
        geometry = self.prefs.value("window_geometry")
        if geometry:
            self.restoreGeometry(geometry)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not hasattr(self, "cardbody"):
            return
        compact = self.height() < 730
        self.model_link.setVisible(self.width() >= 1110 and self.profile.currentText() in (FULL, BG))
        self.area.setSpacing(9 if compact else 16)
        self.area.setContentsMargins(
            26 if compact else 30, 12 if compact else 23, 26 if compact else 30, 9 if compact else 17
        )
        self.stack.widget(0).layout().setSpacing(9 if compact else 17)
        self.cardbody.setSpacing(6 if compact else 10)
        self.cardbody.setContentsMargins(*((14, 10, 14, 10) if compact else (17, 17, 17, 17)))
        self.record.setFixedHeight(110 if compact else 142)
        self.wave.setMinimumHeight(155 if compact else 184)

    def refresh_theme_button(self):
        title = "Светлая тема" if self.dark else "Тёмная тема"
        self.theme_btn.setIcon(icon("sun" if self.dark else "moon"))
        self.theme_btn.setToolTip(title)
        self.theme_btn.setAccessibleName(title)

    def toggle_theme(self):
        self.dark = not self.dark
        self.prefs.setValue("dark", self.dark)
        apply_theme(QApplication.instance(), self.dark)
        self.refresh_theme_button()
        self.privacy.setPixmap(icon("local", DIM).pixmap(17, 17))
        self.wave.update()
        self.review.render()
        self.empty_badge.setPixmap(icon("learn", ACCENT, 30).pixmap(30, 30))
        self.model_mark.setPixmap(icon("spark", ACCENT, 30).pixmap(30, 30))
        for i, b in enumerate(self.nav):
            b.setIcon(icon(GLYPHS[i], ACCENT if b.isChecked() else DIM))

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
        layout.setSpacing(17)
        self.deck = deck = panel("deck")
        outer = box(deck, False, 1, 0)
        self.wave = Signal()
        body = box(self.wave, False, 0, 6)
        body.setContentsMargins(20, 0, 20, 11)
        self.record = RecordButton(self.toggle)
        self.record.setEnabled(False)
        self.record.setToolTip("Нажмите для записи, ещё раз — для завершения")
        body.addStretch()
        body.addWidget(self.record, 0, Qt.AlignHCenter)
        self.file_title = label("Расшифровка аудио", "sub")
        body.addWidget(self.file_title, 0, Qt.AlignCenter)
        self.file_progress = QProgressBar()
        self.file_progress.setRange(0, 1000)
        self.file_progress.setTextVisible(False)
        self.file_progress.setFixedHeight(10)
        body.addWidget(self.file_progress)
        shortcut = box(None, True, 0, 8)
        shortcut.addStretch()
        self.key_help = label("Удерживайте", "dim")
        self.key_tag = button("", lambda: self.navigate(6), None, "keycap")
        self.key_tag.setToolTip("Настроить горячие клавиши")
        shortcut.addWidget(self.key_help)
        shortcut.addWidget(self.key_tag)
        self.clock = label("00:00", "clock")
        self.clock.setMinimumWidth(78)
        self.clock.setAlignment(Qt.AlignCenter)
        shortcut.addWidget(self.clock)
        self.abort = button(" Отмена", self.cancel, "close", "flat", "#ffffff")
        shortcut.addWidget(self.abort)
        shortcut.addStretch()
        body.addLayout(shortcut)
        body.addStretch()
        outer.addWidget(self.wave, 1)
        outer.addWidget(panel("divider"))
        inputs = box(None, True, 0, 8)
        inputs.setContentsMargins(12, 4, 12, 4)
        self.devices = Combo()
        self.devices.setMinimumContentsLength(8)
        self.devices.setSizeAdjustPolicy(Combo.AdjustToMinimumContentsLengthWithIcon)
        self.devices.currentIndexChanged.connect(self.set_device)
        if self.prefs.value("profile") == "Поля сражений · 454":
            self.prefs.setValue("profile", BG)
        self.profile = self.choice("profile", list(PROFILES))
        self.quality = self.choice("beam_policy", ["Обычный", "Расширенный"])
        self.quality.setToolTip(
            "Обычный режим сравнивает 4 варианта, расширенный — 8. Для сложной речи попробуйте оба."
        )
        for title, field, weight, glyph in (
            ("Микрофон", self.devices, 5, "mic"),
            ("Словарь", self.profile, 4, "book"),
            ("Режим", self.quality, 3, "sliders"),
        ):
            if field is not self.devices:
                inputs.addWidget(panel("vertical"), 0, Qt.AlignVCenter)
            field.setAccessibleName(title)
            field.symbol(glyph)
            inputs.addWidget(field, weight)
            if field is self.devices:
                self.reload_btn = button("", self.refresh_devices, "refresh", "flat", DIM)
                self.reload_btn.setToolTip("Обновить список микрофонов")
                self.reload_btn.setAccessibleName("Обновить список микрофонов")
                self.reload_btn.setFixedSize(30, 32)
                inputs.addWidget(self.reload_btn)
        self.profile.setToolTip("Словарь распознавания")
        outer.addLayout(inputs)
        layout.addWidget(deck, 4)
        self.switch_row = QWidget()
        switches = box(self.switch_row, True, 0, 8)
        switches.setContentsMargins(4, 0, 4, 0)
        self.autopaste = self.switch("paste", True)
        self.autopaste.setAccessibleName("Вставлять в исходное окно")
        self.autopaste.setToolTip(
            "Вводить итог диктовки в исходное поле. Способ ввода выбирается в настройках."
        )
        self.normalize = self.switch("normalize", True)
        self.normalize.setAccessibleName("Исправлять игровой сленг")
        self.normalize.setToolTip("Исправлять лексику Hearthstone и Полей сражений в игровых профилях.")
        self.append_mode = self.switch("append", False)
        self.append_mode.setAccessibleName("Добавлять расшифровку с нового абзаца")
        self.append_mode.setToolTip(
            "Добавлять каждую запись с нового абзаца. Во внешнее окно вставляется только новая фраза."
        )
        for flag, caption in (
            (self.autopaste, "Автовставка"),
            (self.normalize, "Игровой сленг"),
            (self.append_mode, "Дописывать"),
        ):
            switches.addWidget(flag)
            description = button(caption, flag.click, None, "switchText")
            description.setToolTip(flag.toolTip() or flag.accessibleName())
            if flag is self.normalize:
                self.slang_label = description
                self.profile.currentTextChanged.connect(self.update_slang)
            switches.addWidget(description)
            switches.addSpacing(12)
        switches.addStretch()
        self.model_link = button(" Личная модель", lambda: self.navigate(5), "learn", "flat", ACCENT)
        self.model_link.setToolTip("Обучение на примерах и управление личными исправлениями")
        switches.addWidget(self.model_link)
        self.context_mode = self.choice("context_mode", ["Контекст · Авто", "Подсказки", "Без контекста"])
        self.context_mode.symbol("spark")
        self.context_mode.setFixedSize(184, 34)
        self.context_mode.setAccessibleName("Контекстное исправление")
        self.context_mode.setToolTip(
            "Локальная модель учитывает соседние слова.\n"
            "Авто — применять замены до вставки.\n"
            "Подсказки — предложить варианты только в редакторе.\n"
            "Без контекста — оставить обычные правила."
        )
        self.context_mode.currentIndexChanged.connect(self.update_slang)
        switches.addWidget(self.context_mode)
        layout.addWidget(self.switch_row)
        self.card = card = panel()
        self.cardbody = cardbody = box(card, False, 17, 10)
        caption = box(None, True, 0, 7)
        self.transcript_title = label("Расшифровка", "sub")
        caption.addWidget(self.transcript_title)
        self.edit_actions = []
        self.count = label("0 слов", "wordCount")
        caption.addWidget(self.count)
        caption.addStretch()
        self.raw_text = ""
        self.compare_btn = button(" Сравнить", self.compare_text, "compare", "flat", ACCENT)
        self.compare_btn.setToolTip("Посмотреть исходное распознавание и итоговый текст")
        caption.addWidget(self.compare_btn)
        for title, fn, glyph in [
            ("Сохранить текст", self.export, "export"),
            ("Очистить", self.clear, "trash"),
        ]:
            b = button("", fn, glyph, "flat", DIM)
            b.setToolTip(title)
            b.setAccessibleName(title)
            self.edit_actions.append(b)
            caption.addWidget(b)
        self.copy_btn = button(" Копировать", self.copy, "copy", "primary")
        self.copy_timer = QTimer(self)
        self.copy_timer.setSingleShot(True)
        self.copy_timer.timeout.connect(self.reset_copy)
        caption.addWidget(self.copy_btn)
        self.focus_btn = button("", self.focus_editor, "expand", "flat", DIM)
        self.focus_btn.setCheckable(True)
        self.focus_btn.setFixedSize(34, 34)
        self.focus_btn.setAccessibleName("Развернуть редактор")
        self.focus_btn.setToolTip("Развернуть редактор  ·  F11")
        caption.addWidget(self.focus_btn)
        self.focus_key = QShortcut(QKeySequence("F11"), self)
        self.focus_key.activated.connect(
            lambda: self.focus_btn.click() if self.stack.currentIndex() == 0 else None
        )
        cardbody.addLayout(caption)
        cardbody.addWidget(panel("divider"))
        self.editor = Transcript()
        self.editor.example.clicked.connect(self.show_example)
        self.editor.paste_btn.clicked.connect(self.paste_empty)
        self.editor.setObjectName("editor")
        self.editor.setAccessibleName("Редактор расшифровки")
        self.editor.setMinimumHeight(42)
        self.editor.setAcceptDrops(False)
        self.draft = QPlainTextEdit()
        self.draft.setObjectName("editor")
        self.draft.setReadOnly(True)
        self.draft.setMinimumHeight(42)
        self.draft.setAcceptDrops(False)
        self.setAcceptDrops(True)
        self.output = QStackedWidget()
        self.output.setObjectName("transcript")
        self.output.addWidget(self.editor)
        self.output.addWidget(self.draft)
        cardbody.addWidget(self.output, 1)
        self.review = ContextReview(self.editor)
        cardbody.addWidget(self.review)
        cardbody.addWidget(panel("divider"))
        footer = box(None, True, 0, 6)
        self.undo_btn = button("", self.editor.undo, "undo", "flat", DIM)
        self.redo_btn = button("", self.editor.redo, "redo", "flat", DIM)
        for action, title in ((self.undo_btn, "Отменить правку"), (self.redo_btn, "Повторить правку")):
            action.setToolTip(title)
            action.setAccessibleName(title)
            action.setEnabled(False)
            footer.addWidget(action)
        self.editor.undoAvailable.connect(self.update_undo)
        self.editor.redoAvailable.connect(self.update_undo)
        footer.addWidget(panel("vertical"), 0, Qt.AlignVCenter)
        self.type_btn = button("", self.size_menu, "type", "flat", DIM)
        self.type_btn.setToolTip("Размер текста")
        self.type_btn.setAccessibleName("Размер текста")
        footer.addWidget(self.type_btn)
        self.set_size(self.prefs.value("editor_size", 18, type=int))
        footer.addStretch()
        self.check_btn = button(" Проверить", self.check_context, "spark", "flat", ACCENT)
        self.check_btn.setToolTip("Предложить исправления карт и сленга в редакторе (Ctrl+Enter)")
        footer.addWidget(self.check_btn)
        self.lookup_btn = button(" Найти карту", self.find_card, "cards", "flat", DIM)
        self.lookup_btn.setToolTip("Выделите фразу в редакторе, чтобы заменить её на название из каталога.")
        footer.addWidget(self.lookup_btn)
        self.learn_btn = button(" Запомнить правки", self.learn, "learn", "flat", ACCENT)
        self.learn_btn.setToolTip("Исправьте текст, затем выберите замены для следующих записей.")
        footer.addWidget(self.learn_btn)
        cardbody.addLayout(footer)
        layout.addWidget(card, 5)
        self.editor.textChanged.connect(self.counter)
        self.editor.textChanged.connect(self.reset_copy)
        self.editor.selectionChanged.connect(
            lambda: self.lookup_btn.setText(
                " Заменить картой" if self.editor.textCursor().hasSelection() else " Найти карту"
            )
        )
        self.counter()

    def focus_editor(self, expanded):
        self.deck.setVisible(not expanded)
        self.switch_row.setVisible(not expanded)
        self.focus_btn.glyph = "shrink" if expanded else "expand"
        self.focus_btn.setIcon(icon(self.focus_btn.glyph, DIM))
        title = "Свернуть редактор" if expanded else "Развернуть редактор"
        self.focus_btn.setAccessibleName(title)
        self.focus_btn.setToolTip(title + "  ·  F11")
        if expanded and not self.editor.document().isEmpty():
            self.editor.setFocus()

    def paste_empty(self):
        if self.editor.isReadOnly() or not self.editor.document().isEmpty():
            return
        if not QApplication.clipboard().text():
            self.note.setText("В буфере обмена нет текста.")
            return
        self.clear()
        self.editor.setFocus()
        self.editor.paste()
        self.note.setText("Текст из буфера обмена можно отредактировать здесь.")

    def show_example(self):
        if self.phase != "ready" or not self.editor.document().isEmpty():
            return
        gaming = self.profile.currentText() in (FULL, BG)
        text = (
            "Бармин Боб предлагает драконов. Пора бафать крайних существ. В таверне можно ролить до пары."
            if gaming
            else "Сегодня я закончу черновик статьи и отправлю его редактору. Завтра проверю заголовок и иллюстрации."
        )
        self.applied = []
        self.accepted = []
        self.training_profile = self.profile.currentText()
        self.raw_text = ""
        self.baseline = text
        self.editor.insertPlainText(text)
        if gaming and self.check_btn.isVisible():
            self.check_context()
        self.note.setText("Пример для редактирования. В историю он не добавлен.")
        if self.review.edits:
            self.note.setText("Пример   ·   Выберите подсвеченную фразу и нажмите «Применить».")

    def update_undo(self):
        can_edit = self.phase in ("ready", "error")
        self.undo_btn.setEnabled(can_edit and self.editor.document().isUndoAvailable())
        self.redo_btn.setEnabled(can_edit and self.editor.document().isRedoAvailable())

    def set_size(self, size):
        self.editor_size = max(14, min(26, size))
        self.prefs.setValue("editor_size", self.editor_size)
        self.type_btn.setToolTip(f"Размер текста · {self.editor_size} px   (Ctrl + / Ctrl −)")
        for field in (self.editor, self.draft):
            field.setStyleSheet(f"QPlainTextEdit#editor {{font-size:{self.editor_size}px;}}")

    def size_menu(self):
        menu = QMenu(self)
        for n in (14, 16, 18, 20, 22, 24, 26):
            action = menu.addAction(f"{n} px")
            action.setCheckable(True)
            action.setChecked(n == self.editor_size)
            action.triggered.connect(lambda checked=False, size=n: self.set_size(size))
        menu.exec(self.type_btn.mapToGlobal(self.type_btn.rect().topLeft()))
        menu.deleteLater()

    def compare_text(self):
        if not self.raw_text or self.phase != "ready":
            return
        from controls import Comparison

        dialog = Comparison(self, self.raw_text, self.editor.toPlainText())
        if dialog.exec():
            cursor = self.editor.textCursor()
            cursor.select(cursor.SelectionType.Document)
            cursor.insertText(self.raw_text)
            self.editor.setTextCursor(cursor)
            self.note.setText("Исходный текст возвращён. Можно отменить через меню редактора.")
        dialog.deleteLater()

    def dropped_audio(self, event):
        urls = event.mimeData().urls()
        if self.phase == "ready" and len(urls) == 1 and urls[0].isLocalFile():
            path = Path(urls[0].toLocalFile())
            if path.suffix.lower() in (".mp3", ".ogg", ".flac", ".wav") and path.is_file():
                return path

    def dragEnterEvent(self, event):
        if self.dropped_audio(event):
            if self.stack.currentIndex() == 0:
                change_style(self.card, "dropTarget")
            event.acceptProposedAction()

    def dragLeaveEvent(self, event):
        change_style(self.card, "panel")
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        change_style(self.card, "panel")
        path = self.dropped_audio(event)
        if path:
            event.acceptProposedAction()
            self.import_audio(path)

    def make_catalog(self):
        layout = self.page()
        self.catalog_summary = label("", "dim")
        layout.addWidget(self.catalog_summary)
        line = box(None, True)
        self.query = SearchBox()
        self.query.setPlaceholderText("Название на русском или английском, ID")
        self.query.setMaxLength(100)
        self.query.returnPressed.connect(self.confirm_card)
        line.addWidget(self.query, 1)
        self.phonetic = self.switch("phonetic", True)
        line.addWidget(self.phonetic)
        line.addWidget(label("По звучанию", "dim"))
        self.phonetic.setAccessibleName("Искать по звучанию")
        self.phonetic.toggled.connect(self.search)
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
        self.table.doubleClicked.connect(self.confirm_card)
        inside.addWidget(self.table, 1)
        self.no_cards = label("Нет совпадений. Попробуйте часть названия или смените группу карт.", "dim")
        self.no_cards.setAlignment(Qt.AlignCenter)
        inside.addWidget(self.no_cards, 1)
        foot = box(None, True)
        self.found = label("", "dim")
        foot.addWidget(self.found)
        foot.addStretch()
        self.use_card = button("Заменить", self.replace_card)
        self.use_card.hide()
        foot.addWidget(self.use_card)
        self.copy_name = button(" Копировать", self.copy_card, "copy")
        self.star_name = button(" В мои слова", self.favorite, "star", "primary")
        foot.addWidget(self.copy_name)
        foot.addWidget(self.star_name)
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
        self.filter_text = SearchBox()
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
        self.log_empty = label("Здесь будут последние расшифровки этого сеанса.", "dim")
        self.log_empty.setAlignment(Qt.AlignCenter)
        col.addWidget(self.log_empty, 1)
        col.addWidget(self.log, 1)
        self.history_preview = QPlainTextEdit()
        self.history_preview.setObjectName("historyPreview")
        self.history_preview.setAccessibleName("Текст выбранной расшифровки")
        self.history_preview.setReadOnly(True)
        self.history_preview.setFixedHeight(116)
        col.addWidget(self.history_preview)
        self.log.selectionModel().currentRowChanged.connect(self.preview_history)
        row = box(None, True)
        self.clear_history = button(" Очистить историю", self.forget, "trash", "flat", DIM)
        row.addWidget(self.clear_history)
        row.addStretch()
        self.copy_row = button(" Копировать", self.copy_history, "copy")
        self.restore_row = button("В редактор", self.reopen, None, "primary")
        row.addWidget(self.copy_row)
        row.addWidget(self.restore_row)
        self.history()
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

        self.autopunct = self.switch("punctuation", True)
        description = entry(
            "Умная пунктуация",
            "Локальная модель добавляет запятые, точки и вопросительные знаки. Сравнить с оригиналом можно в редакторе.",
            self.autopunct,
        )
        if not punctuate.model():
            self.autopunct.setEnabled(False)
            description.setText("Модель пунктуации недоступна. Проверьте файлы приложения.")
        self.repairs = self.switch("repairs", True)
        entry(
            "Повторы и оговорки",
            "Убирать случайные повторы и учитывать явные поправки вроде «на пятом, нет, на шестом ходу».",
            self.repairs,
            button("Пример", self.show_polish_example, None, "decide"),
        )
        self.meaning = self.switch("semantic", True)
        entry(
            "Смысловые правки",
            "Учитывать смену плана и переставлять действия после «стоп, наоборот». Исходная фраза доступна в «Сравнить».",
            self.meaning,
            button("Пример", self.show_meaning_example, None, "decide"),
        )
        self.economy = self.switch("economy", True)
        self.economy.toggled.connect(self.update_economy)
        self.update_economy()
        entry(
            "Экономия памяти",
            "Выгружать движок после 2 минут простоя. Следующая запись начнётся сразу, результат может появиться позже.",
            self.economy,
        )
        self.clean = self.switch("clean_speech", True)
        entry(
            "Чистая речь",
            "Убирать паузы вроде «эээ», «а-а-а» и «эмм». Исходная фраза доступна в «Сравнить». Режим «Без подсказок» сохраняет всё.",
            self.clean,
        )
        self.input_mode = self.choice("input_mode", ["Через буфер", "Ввод текста"])
        entry(
            "Ввод в другие приложения",
            "Буфер заменяется текстом диктовки. Если вставка не работает, выберите «Ввод текста» для одной строки до 1 000 символов без буфера.",
            self.input_mode,
        )
        self.show_preview = self.switch("preview", True)
        entry(
            "Живой черновик",
            "Показывать речь по мере распознавания. Вставляется только итоговый текст.",
            self.show_preview,
        )
        self.overlay = self.switch("overlay", True)
        entry("Индикатор записи", "Показывать таймер и уровень звука поверх других окон.", self.overlay)
        self.mini_preview = self.switch("mini_preview", False)
        entry(
            "Текст над мини-панелью",
            "Показывать последние слова поверх других приложений во время диктовки. Требуется живой черновик.",
            self.mini_preview,
        )
        self.mini_preview.setEnabled(self.show_preview.isChecked())
        self.show_preview.toggled.connect(self.mini_preview.setEnabled)
        self.mini_preview.toggled.connect(self.bar.layout_bar)
        self.show_preview.toggled.connect(self.bar.layout_bar)
        if NVIDIA:
            self.gpu = Combo()
            self.gpu.addItems(GPU_MODES)
            self.gpu.setCurrentText(gpu_mode(self.prefs))
            self.gpu_hint = entry(
                "Ускорение распознавания",
                "Автовыбор проверит скорость CUDA. Для сравнения на своей записи откройте «Тест микрофона».",
                self.gpu,
            )
            self.gpu.currentTextChanged.connect(self.change_gpu)
        elif APPLE_GPU:
            self.gpu = self.switch("metal", False)
            self.gpu_hint = entry(
                "Metal  ·  экспериментально",
                "Часть энкодера на GPU для длинных фрагментов.",
                self.gpu,
            )
            self.gpu.toggled.connect(self.change_gpu)
        self.russian = self.switch("russian", True)
        entry(
            "Русская орфография",
            "Ставить дефисы и убирать лишние пробелы. В профиле «Без подсказок» текст остаётся исходным.",
            self.russian,
        )
        self.fix_names = self.switch("names", True)
        entry(
            "Названия карт",
            "Распознавать составные имена. Для слитных названий выберите «Контекст · Авто» в игровом профиле.",
            self.fix_names,
        )
        entry(
            "Горячие клавиши",
            "Управление диктовкой из других приложений.",
            button("Настроить", lambda: self.navigate(6)),
        )
        entry(
            "Микрофон и словарь",
            "Выберите устройство и профиль на экране диктовки.",
            button("К диктовке", lambda: self.navigate(0)),
        )
        self.copy_after = self.switch("copy", False)
        entry(
            "Копировать результат",
            "Копировать результат, когда автовставка не используется.",
            self.copy_after,
        )
        self.keep = self.switch("history", True)
        self.keep.toggled.connect(lambda enabled: self.history() if enabled else self.forget())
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

    def make_rules(self):
        page = self.page()
        page.setSpacing(12)
        banner = ModelBanner()
        banner.setFixedHeight(94)
        bar = box(banner, True, 20, 12)
        self.model_mark = label()
        self.model_mark.setPixmap(icon("spark", ACCENT, 30).pixmap(30, 30))
        bar.addWidget(self.model_mark)
        info = box(None, False, 0, 4)
        info.addWidget(label("Личная модель", "sub"))
        self.rule_count = label("", "dim")
        info.addWidget(self.rule_count)
        bar.addLayout(info)
        bar.addStretch()
        self.use_model = self.switch("apply_model", True)
        self.use_model.setAccessibleName("Применять обучение по контексту")
        self.use_model.setToolTip(
            "Использовать подтверждённые примеры в игровых профилях. При отключении данные сохраняются."
        )
        bar.addWidget(self.use_model)
        page.addWidget(banner)
        main = panel()
        body = box(main, False, 15, 12)
        top = box(None, True, 0, 8)
        self.rule_filter = Combo()
        self.rule_filter.addItems(["Все правки", "По контексту", "Точные"])
        self.rule_filter.setAccessibleName("Тип исправления")
        top.addWidget(self.rule_filter)
        self.rule_search = SearchBox()
        self.rule_search.setPlaceholderText("Найти слово или фразу")
        top.addWidget(self.rule_search, 1)
        self.add_exact = button(" Замена", lambda: self.toggle_entry(), "plus")
        self.add_exact.setToolTip("Добавить точную замену во всех профилях с подсказками")
        top.addWidget(self.add_exact)
        top.addWidget(button(" Обучить", self.example_dialog, "spark", "primary"))
        body.addLayout(top)
        self.entry_box = panel("suggestion")
        part = box(self.entry_box, True, 8, 8)
        self.before, self.after = QLineEdit(), QLineEdit()
        self.before.setPlaceholderText("Как распознано")
        self.after.setPlaceholderText("Как правильно")
        part.addWidget(self.before, 1)
        part.addWidget(label("→", "mint"))
        part.addWidget(self.after, 1)
        part.addWidget(button("Добавить", self.manual, None, "primary"))
        self.after.returnPressed.connect(self.manual)
        body.addWidget(self.entry_box)
        self.entry_box.hide()
        self.rule_list, self.rule_model = table(["Как распознано", "Результат", "Режим", "Примеров"])
        self.rule_list.setObjectName("training")
        self.rule_list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.rule_list.setItemDelegateForColumn(2, Badge(self.rule_list))
        head = self.rule_list.horizontalHeader()
        for i, width in ((2, 148), (3, 85)):
            head.setSectionResizeMode(i, QHeaderView.Fixed)
            head.resizeSection(i, width)
        self.rule_empty = label("", "dim")
        self.rule_empty.setAlignment(Qt.AlignCenter)
        self.rule_empty.setWordWrap(True)
        self.empty_training = QWidget()
        empty = box(self.empty_training, False, 0, 9)
        empty.addStretch()
        self.empty_badge = label()
        self.empty_badge.setPixmap(icon("learn", ACCENT, 30).pixmap(30, 30))
        empty.addWidget(self.empty_badge, 0, Qt.AlignCenter)
        empty.addWidget(self.rule_empty)
        self.show_lesson = button("Попробовать на примере", self.demo_lesson, None, "decide")
        empty.addWidget(self.show_lesson, 0, Qt.AlignCenter)
        empty.addStretch()
        body.addWidget(self.empty_training, 1)
        body.addWidget(self.rule_list, 1)
        foot = box(None, True)
        self.use_rules = self.switch("apply_rules", True)
        self.use_rules.setAccessibleName("Применять точные замены")
        foot.addWidget(self.use_rules)
        foot.addWidget(label("Точные замены", "dim"))
        foot.addStretch()
        self.remove_rule = button(" Удалить", self.drop_rule, "trash", "flat")
        foot.addWidget(self.remove_rule)
        body.addLayout(foot)
        page.addWidget(main, 1)
        test = panel()
        col = box(test, False, 16, 9)
        row = box(None, True)
        row.addWidget(label("Проверить фразу", "sub"))
        row.addStretch()
        self.test_profile = Combo()
        self.test_profile.addItems([FULL, BG])
        self.test_profile.setCurrentText(self.profile.currentText())
        self.test_profile.setAccessibleName("Игровой профиль для проверки и обучения")
        row.addWidget(self.test_profile)
        col.addLayout(row)
        self.sandbox = QLineEdit()
        self.sandbox.setMaxLength(300)
        self.sandbox.setPlaceholderText("Введите текст с ошибкой, чтобы увидеть результат")
        self.sandbox.setClearButtonEnabled(True)
        col.addWidget(self.sandbox)
        self.sandbox_output = label("", "mint")
        self.sandbox_output.setWordWrap(True)
        self.sandbox_output.setMaximumHeight(42)
        col.addWidget(self.sandbox_output)
        page.addWidget(test)
        self.rule_search.textChanged.connect(self.refresh_rules)
        self.rule_filter.currentIndexChanged.connect(self.refresh_rules)
        self.sandbox.textChanged.connect(self.try_example)
        self.test_profile.currentIndexChanged.connect(self.try_example)
        self.use_rules.toggled.connect(self.try_example)
        self.use_model.toggled.connect(self.refresh_rules)
        self.refresh_rules()

    def show_meaning_example(self):
        self.show_sample("Ребят, сначала ставим Бранна Бронзоборода, а потом Тита Ривендера, стоп, наоборот")

    def show_polish_example(self):
        self.show_sample("эээ я я думаю что надо апнуть таверну на пятом нет на шестом ходу")

    def show_sample(self, text):
        self.navigate(5)
        if not self.sandbox.text() or self.sandbox.text() == getattr(self, "_last_demo", None):
            self._last_demo = text
            self.sandbox.setText(text)
        self.try_example()
        self.sandbox.setFocus()
        self.sandbox.selectAll()

    def try_example(self):
        text = self.sandbox.text().strip()
        profile = self.test_profile.currentText()
        if not text:
            result = "Проверка с автокоррекцией. Введённый текст не сохраняется."
        else:
            prior = self.by_rules(text, profile, [])
            result = self.with_context(prior, profile, preview=True)
            result = "→   " + result if text != result else "Изменений нет"
        self.sandbox_output.setText(result)
        self.sandbox_output.setToolTip(result)

    def toggle_entry(self):
        self.entry_box.setVisible(self.entry_box.isHidden())
        if self.entry_box.isVisible():
            self.before.setFocus()

    def refresh_rules(self):
        query = self.rule_search.text().strip().casefold()
        filt = self.rule_filter.currentIndex()
        records = []
        if filt != 2:
            for r in self.personal_model.rows:
                records.append(
                    (
                        (
                            r.before,
                            r.after if r.before != r.after else "Без изменений",
                            "Поля сражений" if r.bg else "Hearthstone",
                            str(r.count),
                        ),
                        r,
                    )
                )
        if filt != 1:
            for a, b in self.rules.rows:
                records.append(((a, b, "Точная", "—"), None))
        self.rule_records = [rec for rec in records if query in " ".join(rec[0]).casefold()]
        self.rule_model.replace([rec[0] for rec in self.rule_records])
        count = sum(r.count for r in self.personal_model.rows)
        self.rule_count.setText(
            self.personal_model.error or f"Примеров   {count}     ·     Точных замен   {len(self.rules.rows)}"
        )
        found = bool(self.rule_records)
        self.rule_empty.setText(
            "Совпадений нет"
            if query
            else "Добавьте пример через «Обучить» или исправьте диктовку\nи нажмите «Запомнить правки»."
        )
        self.empty_training.setVisible(not found)
        self.show_lesson.setVisible(not query)
        self.rule_list.setVisible(found)
        self.remove_rule.setEnabled(found)
        if found:
            self.rule_list.selectRow(0)
        self.model_link.setText(
            (" Личная модель" + (f"  ·  {count}" if count else ""))
            if self.use_model.isChecked()
            else " Модель выключена"
        )
        self.try_example()

    def drop_rule(self):
        idx = self.rule_list.currentIndex().row()
        if 0 <= idx < len(self.rule_records):
            record, lesson = self.rule_records[idx]
            try:
                if lesson:
                    self.personal_model.remove(lesson)
                else:
                    self.rules.remove(record[0])
                self.refresh_rules()
                self.note.setText("Примеры для этой пары удалены." if lesson else "Замена удалена.")
            except (OSError, ValueError) as exc:
                self.note.setText(str(exc))

    def demo_lesson(self):
        self.example_dialog(demo=True)

    def example_dialog(self, checked=False, demo=False):
        profile = self.test_profile.currentText()
        dialog = LessonDialog(self, profile)
        if demo:
            dialog.source.setText("В таверне пора крутить до триплета.")
            dialog.target.setText("В таверне пора роллить до триплета.")
        elif self.sandbox.text():
            dialog.source.setText(self.sandbox.text())
            dialog.target.setText(self.sandbox.text())
            dialog.target.setFocus()
        if dialog.exec():
            source = dialog.source.text().strip()
            if self.confirm_training(source, dialog.target.text().strip(), profile):
                self.sandbox.setText(source)
        dialog.deleteLater()

    def save_rules(self, pairs):
        if not pairs:
            return False
        try:
            self.rules.add(pairs)
            self.rule_filter.setCurrentIndex(0)
            self.rule_search.clear()
            self.refresh_rules()
            self.note.setText(
                f"Сохранено замен — {len(pairs)}. Посмотреть или удалить их можно в «Исправлениях»."
            )
            return True
        except (ValueError, OSError) as exc:
            self.note.setText(str(exc))
            return False

    def manual(self):
        if self.save_rules([(self.before.text(), self.after.text())]):
            self.before.clear()
            self.after.clear()
            self.entry_box.hide()

    def confirm_training(self, source, edited, profile, applied=(), accepted=()):
        pairs = proposals(source, edited, applied)
        if not pairs:
            self.note.setText("Выберите фразу и замените в ней одно или несколько слов.")
            return False
        options = adaptive.lessons(source, edited, accepted, profile == BG) if profile in (FULL, BG) else {}
        review = Review(self, pairs, options, profile)
        ok = False
        if review.exec() and review.selected():
            if review.adaptive():
                selected = [options[pair] for pair in review.selected()]
                try:
                    self.personal_model.train(selected)
                    self.rule_filter.setCurrentIndex(0)
                    self.rule_search.clear()
                    self.refresh_rules()
                    self.note.setText(
                        f"Модель обучена  ·  {profile}  ·  Подтверждено примеров — {len(selected)}."
                        if self.use_model.isChecked()
                        else "Пример сохранён. Личная модель выключена в «Исправлениях»."
                    )
                    ok = True
                except (ValueError, OSError) as exc:
                    self.note.setText(str(exc))
            else:
                ok = self.save_rules(review.selected())
        review.deleteLater()
        return ok

    def learn(self):
        if self.confirm_training(
            self.baseline, self.editor.toPlainText(), self.training_profile, self.applied, self.accepted
        ):
            self.applied = []
            self.accepted = []
            self.baseline = self.editor.toPlainText()
            self.counter()

    def make_keys(self):
        page = self.page()
        head = box(None, True)
        self.global_on = self.switch("global", True)
        self.global_on.setAccessibleName("Глобальные клавиши")
        head.addWidget(self.global_on)
        head.addWidget(label("Глобальные клавиши", "dim"))
        head.addStretch()
        self.show_bar = self.switch("bar", False)
        self.show_bar.setAccessibleName("Плавающая панель")
        self.show_bar.toggled.connect(self.bar.show_bar)
        head.addWidget(self.show_bar)
        head.addWidget(label("Плавающая панель", "dim"))
        page.addLayout(head)
        surface = panel()
        col = box(surface, False, 15, 7)
        self.key_boxes = {}
        self.key_warnings = {}
        for action, (title, default) in native.ACTIONS.items():
            line = box(None, True)
            w = Combo()
            w.setFixedWidth(212)
            w.addItems([*native.SHORTCUTS, native.OFF])
            key = "key" if action == "hold" else "bind_" + action
            w.setCurrentText(self.prefs.value(key, default))
            w.setAccessibleName(title)
            w.currentTextChanged.connect(lambda value, k=key: self.prefs.setValue(k, value))
            w.currentTextChanged.connect(self.register)
            self.key_boxes[action] = w
            line.addWidget(label(title))
            line.addStretch()
            warning = label("", "warning")
            self.key_warnings[action] = warning
            line.addWidget(warning)
            line.addWidget(w)
            col.addLayout(line)
        self.shortcut = self.key_boxes["hold"]
        self.hot_status = label("", "dim")
        self.hot_status.setWordWrap(True)
        self.global_on.toggled.connect(self.register)
        page.addWidget(surface)
        page.addWidget(self.hot_status)
        page.addStretch()

    def navigate(self, index):
        if index != 1:
            if self.stack.currentIndex() == 1:
                self.search_timer.stop()
                self.cards.replace([])
                catalog.release_search()
            self.pick = None
            self.use_card.hide()
        if hasattr(self, "note") and self.phase == "ready" and self.stack.currentIndex() != index:
            self.note.setText("Звук обрабатывается локально. Записи не сохраняются.")
        self.stack.setCurrentIndex(index)
        self.page_title.setText(PAGES[index])
        self.file_btn.setVisible(index == 0)
        self.panel_btn.setVisible(index == 0)
        self.state.setVisible(index == 0)
        for i, b in enumerate(self.nav):
            b.setChecked(i == index)
            b.setIcon(icon(GLYPHS[i], ACCENT if i == index else DIM))
        if index == 1:
            if not self.catalog_summary.text():
                self.catalog_summary.setText(
                    f"{pretty(len(catalog.rows()))} ID  ·  {pretty(len(catalog.card_lines().splitlines()))} русских названия  ·  База на устройстве"
                )
            self.search()
            self.query.setFocus()
        elif index == 3:
            self.history()
        elif index == 5:
            self.test_profile.setCurrentText(self.profile.currentText())
            self.try_example()
            self.note.setText(
                self.personal_model.error
                or "Примеры обрабатываются на этом устройстве. В модель записываются выбранные пары и числовые признаки."
            )

    def focus_search(self):
        field = {1: self.query, 3: self.filter_text, 5: self.rule_search}.get(self.stack.currentIndex())
        if field is None:
            self.find_card()
            return
        field.setFocus()
        field.selectAll()

    def find_card(self):
        self.pick = None
        cursor = self.editor.textCursor()
        if self.stack.currentIndex() == 0 and cursor.hasSelection() and len(cursor.selectedText()) <= 80:
            self.pick = (cursor, self.editor.toPlainText())
            self.query.setText(cursor.selectedText())
        self.use_card.setVisible(bool(self.pick))
        self.navigate(1)
        self.query.selectAll()

    def confirm_card(self):
        if self.search_timer.isActive():
            self.search_timer.stop()
            self.search()
        if self.pick:
            self.replace_card()
        else:
            self.copy_card()

    def replace_card(self):
        name = self.selected(self.table, self.cards, 0)
        if not name or not self.pick:
            return
        cursor, original = self.pick
        self.pick = None
        self.use_card.hide()
        if original != self.editor.toPlainText() or not cursor.hasSelection():
            self.note.setText("Текст изменился. Выберите фрагмент ещё раз.")
            return
        cursor.insertText(name)
        self.navigate(0)
        self.note.setText("Название заменено. Чтобы сохранить замену, нажмите «Запомнить правки».")

    def search(self):
        self.search_timer.stop()
        query, group = self.query.text(), self.group.currentData()
        if self.phonetic.isChecked():
            rows, extra = catalog.by_ear(query, group)
        else:
            rows, extra = catalog.search(query, group), 0
        self.cards.replace([(ru, en, num, catalog.GROUPS[g]) for ru, en, num, g in rows])
        for b in (self.copy_name, self.star_name, self.use_card):
            b.setEnabled(bool(rows))
        self.table.setVisible(bool(rows))
        self.no_cards.setVisible(not rows)
        self.found.setText(f"Найдено  ·  {pretty(len(rows))}" if rows else "")
        if extra:
            self.found.setText(f"Найдено {len(rows)}  ·  На слух {extra}")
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
        self.log.setVisible(bool(rows))
        self.history_preview.setVisible(bool(rows))
        self.log_empty.setVisible(not rows)
        self.log_empty.setText(
            "Совпадений нет. Измените запрос."
            if q
            else (
                "Здесь появятся расшифровки этого сеанса."
                if not hasattr(self, "keep") or self.keep.isChecked()
                else "История выключена. Включите её в настройках."
            )
        )
        self.copy_row.setEnabled(bool(rows))
        self.restore_row.setEnabled(bool(rows))
        self.clear_history.setEnabled(bool(self.session))
        if rows:
            self.log.selectRow(0)
        else:
            self.history_preview.clear()

    def preview_history(self):
        self.history_preview.setPlainText(self.selected(self.log, self.logmodel, 2))

    def reopen(self):
        text = self.selected(self.log, self.logmodel, 2)
        if text:
            self.applied = []
            self.accepted = []
            self.training_profile = self.profile.currentText()
            self.baseline = text
            self.raw_text = ""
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
        show_actions = bool(n) and self.phase in ("ready", "error")
        self.count.setVisible(show_actions)
        for action in (self.copy_btn, *self.edit_actions):
            action.setVisible(show_actions)
            action.setEnabled(show_actions)
        self.editor.example.setEnabled(self.phase == "ready")
        self.editor.layout_actions()
        self.compare_btn.setVisible(
            bool(self.raw_text and self.phase == "ready" and self.raw_text != self.editor.toPlainText())
        )
        editable = bool(n and self.baseline and self.editor.toPlainText() != self.baseline)
        self.check_btn.setEnabled(bool(n) and self.phase == "ready")
        self.learn_btn.setEnabled(editable and self.phase == "ready")
        style = "decide" if self.learn_btn.isEnabled() else "flat"
        if self.learn_btn.objectName() != style:
            change_style(self.learn_btn, style)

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

    def reset_copy(self):
        if self.copy_btn.text() == " Копировать":
            return
        self.copy_timer.stop()
        self.copy_btn.setText(" Копировать")
        self.copy_btn.setIcon(icon("copy", "#ffffff"))

    def copy(self):
        if self.copy_text(self.editor.toPlainText()):
            self.copy_btn.setText(" Скопировано")
            self.copy_btn.setIcon(icon("check", "#ffffff"))
            self.copy_timer.start(1400)

    def clear(self):
        self.accepted = []
        self.applied = []
        self.baseline = ""
        self.raw_text = ""
        cursor = self.editor.textCursor()
        cursor.select(cursor.SelectionType.Document)
        cursor.removeSelectedText()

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
        self.devices.setToolTip(name)

    def register(self):
        active = self.global_on.isChecked()
        choices = {a: w.currentText() for a, w in self.key_boxes.items()} if active else {}
        errors = self.native.set_keys(choices) if self.native else {}
        for a, w in self.key_boxes.items():
            w.setEnabled(active)
            self.key_warnings[a].setText("Занято" if a in errors else "")
            self.key_warnings[a].setToolTip(errors.get(a, ""))
        name = choices.get("hold", native.OFF)
        self.hot_ok = bool(self.native and name != native.OFF and "hold" not in errors)
        info = "На Mac клавиша Alt обозначена Option. Занятые сочетания можно переназначить."
        if not active:
            info = "Глобальные клавиши выключены."
        elif not self.native:
            info = "Глобальные клавиши недоступны на этом устройстве."
        elif errors:
            info = next(iter(errors.values()))
        self.hot_status.setText(info)
        hint = errors.get("hold", "Запись по кнопке или через плавающую панель")
        self.key_help.setText("или удерживайте" if self.hot_ok else hint)
        self.key_help.setWordWrap(True)
        self.key_tag.setText(name.replace("Space", "Пробел"))
        self.key_tag.setVisible(self.hot_ok and self.phase == "ready")

    def make_tray(self):
        if not QSystemTrayIcon.isSystemTrayAvailable():
            self.minimize.setEnabled(False)
            return
        self.tray = QSystemTrayIcon(self.windowIcon(), self)
        self.tray.setToolTip("Manacost ASR")
        self.menu = QMenu(self)
        self.menu.addAction("Открыть", self.restore)
        self.menu.addAction("Показать / скрыть панель", self.show_bar.toggle)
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
        self.prefs.setValue("window_geometry", self.saveGeometry())
        self.timer.stop()
        self.bar.hide()
        if self.tray:
            self.tray.hide()
        if self.native:
            self.native.close()
        try:
            self.capture.stop(True)
        finally:
            self.backend.close()

    def hotkey(self, action):
        if QApplication.activeModalWidget():
            return
        if action == "bar":
            self.show_bar.toggle()
        elif action == "cancel":
            self.cancel()
        elif action == "up":
            self.release("global")
        elif action == "toggle" and self.phase == "recording":
            self.release(self.key)
        elif self.phase == "ready":
            if action == "down" and self.hot_ok:
                self.start("global")
            elif action == "toggle":
                self.start("toggle")
            elif action == "paste":
                self.paste_again()
            elif action == "copy":
                if self.editor.toPlainText().strip():
                    self.bar.feedback(
                        "Скопировано" if self.copy_text(self.editor.toPlainText()) else "Ошибка буфера", True
                    )
                else:
                    self.bar.feedback("Нет текста", True)
            elif action in ("edit", "search"):
                self.restore()
                if action == "edit":
                    self.navigate(0)
                    self.editor.setFocus()
                else:
                    self.find_card()

    def get_target(self):
        try:
            return self.native.target() if self.native else None
        except Exception:
            return None

    def paste_again(self):
        text = self.editor.toPlainText()
        target = self.get_target()
        if not text.strip() or target is None:
            message = "Нет текста" if not text.strip() else "Нет поля ввода"
            self.note.setText(message)
            self.bar.feedback(message, True)
            return
        self.target = target
        self.bar.reveal()
        self.send_text(text)

    def send_text(self, text):
        self.set_phase("sending")
        self.pending_text = text
        self.deadline = time.monotonic() + 1.5
        self.deliver()

    def toggle(self):
        if self.phase == "ready":
            self.start("button")
        elif self.phase == "recording":
            self.release(self.key)

    def cancel(self):
        if self.focus_btn.isChecked() and self.stack.currentIndex() == 0:
            self.focus_btn.click()
            return
        if self.phase == "file":
            self.discard = True
            self.backend.stop_file.set()
            self.note.setText("Отменяю расшифровку…")
        elif self.phase == "recording":
            self.release(self.key, True)
        elif self.phase == "processing":
            self.discard = True
            self.target = None
            self.note.setText("Запись отменена.")
            self.bar.dismiss()
        elif self.phase == "sending":
            self.idle("Вставка отменена.")

    def set_phase(self, phase):
        if phase not in ("ready", "error") and self.focus_btn.isChecked():
            self.focus_btn.click()
        self.phase = phase
        if hasattr(self, "timer"):
            self.timer.setInterval(100 if phase in ("ready", "error") else 35)
        self.focus_btn.setEnabled(phase in ("ready", "error"))
        self.bar.set_phase(phase)
        live = phase == "recording"
        ready = phase == "ready"
        self.test_btn.setEnabled(ready)
        self.state.setText(
            {
                "loading": "Подготовка…",
                "ready": "●  Готово",
                "recording": "●  Запись",
                "file": "Обработка файла…",
                "processing": "Распознавание…",
                "sending": "Вставка…",
                "error": "Ошибка движка",
            }[phase]
        )
        self.file_btn.setEnabled(ready)
        self.editor.setReadOnly(not ready and phase != "error")
        self.lookup_btn.setEnabled(ready or phase == "error")
        file = phase == "file"
        preview = file or (self.show_preview.isChecked() and phase in ("recording", "processing"))
        self.transcript_title.setText("Черновик" if preview else "Расшифровка")
        self.output.setCurrentWidget(self.draft if preview else self.editor)
        self.draft.setPlaceholderText(
            "Разбиваю аудио по паузам…" if file else "Текст будет уточняться по ходу записи…"
        )
        if not preview:
            self.draft.clear()
        self.file_progress.setVisible(file)
        self.file_title.setVisible(file)
        self.record.setVisible(not file)
        self.key_help.setVisible(ready)
        self.key_tag.setVisible(ready and self.hot_ok)
        self.stack.widget(3).setEnabled(ready or phase == "error")
        self.record.setEnabled(live or ready)
        self.wave.phase = self.record.phase = phase
        self.wave.update()
        self.record.setText(
            {
                "ready": "Начать запись",
                "recording": "Завершить",
                "error": "Движок недоступен",
                "processing": "Распознаю…",
                "sending": "Вставляю текст…",
            }.get(phase, "Подготовка…")
        )
        self.clock.setVisible(file or live or phase == "processing")
        change_style(self.state, "live" if live or phase == "error" else "pill")
        self.update_undo()
        self.abort.setVisible(file or live or phase in ("processing", "sending"))
        for w in (
            self.profile,
            self.devices,
            self.reload_btn,
            self.quality,
            self.append_mode,
            self.stack.widget(4),
            self.stack.widget(5),
            self.stack.widget(6),
            self.normalize,
            self.autopaste,
            self.input_mode,
            self.clean,
        ):
            w.setEnabled(ready or phase == "error")
        self.update_slang()

    def update_slang(self):
        gaming = self.profile.currentText() not in (PLAIN, RUSSIAN)
        self.normalize.setEnabled(self.phase == "ready" and gaming)
        self.slang_label.setVisible(gaming)
        self.normalize.setVisible(gaming)
        context = self.profile.currentText() in (BG, FULL)
        self.model_link.setVisible(self.width() >= 1110 and context)
        self.context_mode.setVisible(context)
        available = context_lm.model() is not None
        self.context_mode.setEnabled(available and self.phase == "ready")
        if not available:
            self.context_mode.setToolTip("Модель недоступна. Работают обычные правила.")
        enabled = context and available and self.context_mode.currentIndex() != 2
        self.check_btn.setVisible(enabled)
        if not enabled:
            self.review.clear()
        self.review.setVisible(self.phase == "ready" and bool(self.review.edits))
        self.counter()

    def idle(self, message, short=""):
        self.pending_text = ""
        self.target = self.key = None
        self.set_phase("ready")
        self.note.setText(message)
        self.bar.feedback(short)

    def open_audio(self):
        if self.phase != "ready":
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Расшифровать аудиофайл", "", "Аудио (*.wav *.mp3 *.flac *.ogg)"
        )
        if path:
            self.import_audio(Path(path))

    def select_beam(self):
        self.backend.send(b"V", bytes([8 if self.quality.currentIndex() == 1 else 4]))

    def update_economy(self):
        if hasattr(self.backend, "set_idle"):
            self.backend.set_idle(120 if self.economy.isChecked() else None)

    def change_gpu(self, mode):
        if self.phase not in ("ready", "error"):
            return
        if NVIDIA:
            self.prefs.setValue("gpu_mode", mode)
        self.set_phase("loading")
        self.device_label.setToolTip("")
        self.device_label.setText("  Проверка…")
        self.gpu_hint.setText("Загружаем движок…")
        self.backend.close()
        self.backend = backend_for(self.prefs)
        self.update_economy()
        self.capture = Capture(self.backend.send)

    def test_mic(self):
        if self.phase != "ready" or QApplication.activeModalWidget():
            return
        dialog = MicTest(self, NVIDIA)
        if dialog.exec() and NVIDIA and dialog.selection is not None:
            self.gpu.setCurrentIndex(2 if dialog.selection else 1)
        dialog.deleteLater()

    def current_hints(self):
        return self.hints_for(self.active_profile)

    def hints_for(self, profile):
        learned = [b for a, b in self.rules.rows] if self.use_rules.isChecked() else []
        return phrases(profile, self.personal_text, learned)

    def import_audio(self, path):
        if self.phase != "ready":
            return
        self.active_profile = self.profile.currentText()
        try:
            hints = self.current_hints()
        except (ValueError, OSError) as exc:
            self.note.setText(str(exc))
            return
        self.target = None
        self.key = "file"
        self.discard = False
        self.bar.dismiss()
        self.navigate(0)
        self.file_progress.setRange(0, 1000)
        self.file_progress.setValue(0)
        self.draft.clear()
        self.clock.setText("00:00")
        self.set_phase("file")
        self.note.setText(f"Читаю аудио  ·  {path.name[:62]}")
        self.select_beam()
        self.backend.import_file(path, hints)

    def show_draft(self, text):
        if self.clean.isChecked() and self.active_profile != PLAIN:
            text = clean_speech(text)
        if self.phase == "recording":
            self.bar.set_preview(text)
        self.draft.setPlainText(text)
        bar = self.draft.verticalScrollBar()
        bar.setValue(bar.maximum())

    def file_event(self, kind, value):
        if self.phase != "file":
            return
        if kind == "file_progress":
            if self.discard:
                return
            elapsed, total, piece = value
            self.clock.setText(stamp(elapsed))
            if total > 0:
                self.file_progress.setValue(min(999, round(elapsed / total * 1000)))
            if piece:
                self.show_draft((self.draft.toPlainText() + " " + piece)[-1800:])
            self.note.setText(
                "Обработано  ·  " + stamp(elapsed) + (" из " + stamp(total) if total > 0 else "")
            )
        elif self.discard or kind == "file_cancel":
            self.idle("Расшифровка отменена.")
        elif kind == "file_error":
            self.idle(value)
        elif kind == "file_done":
            text, duration, seconds = value
            if not text.strip():
                self.idle("В файле не обнаружена речь.")
                return
            self.clock.setText(stamp(duration))
            self.set_phase("processing")
            self.result(text, duration, seconds)

    def start(self, key):
        if self.phase != "ready":
            return
        self.discard = False
        self.active_profile = self.profile.currentText()
        self.target = None
        if key in ("global", "toggle") and self.autopaste.isChecked():
            self.target = self.get_target()
        try:
            hints = self.current_hints()
            self.select_beam()
            self.capture.start(hints, device_id=self.device_ids[self.devices.currentIndex()])
        except Exception as exc:
            self.idle(f"Запись не началась. Проверьте микрофон и словарь. {exc}")
            if key in ("global", "toggle"):
                self.bar.feedback("Ошибка записи", True)
            return
        self.key = key
        self.preview_token += 1
        self.awaiting_preview = False
        self.next_preview = 10240
        self.draft.clear()
        self.clock.setText("00:00")
        self.set_phase("recording")
        self.note.setText("Идёт запись. Лимит одной фразы — 2 минуты.")
        if key in ("global", "toggle"):
            self.bar.reveal()
        else:
            self.bar.dismiss()

    def release(self, key, cancel=False):
        if self.phase != "recording" or self.key != key:
            return
        try:
            submitted = self.capture.stop(cancel)
        except Exception as exc:
            self.idle(str(exc), "Ошибка записи")
            return
        if not submitted:
            self.idle(
                "Запись отменена." if cancel else "Слишком короткая запись.",
                "Отменено" if cancel else "Слишком коротко",
            )
            return
        self.set_phase("processing")
        self.note.setText("Распознавание на устройстве…")

    def with_context(self, text, profile, edits=None, suggest=False, preview=False):
        if profile not in (FULL, BG) or (not preview and self.context_mode.currentIndex() == 2):
            return text
        protect = self.personal_text.splitlines()
        if self.use_rules.isChecked():
            protect.extend(b for a, b in self.rules.rows)
        result = context_lm.correct(
            text,
            bg=profile == BG,
            names=self.fix_names.isChecked(),
            slang=self.normalize.isChecked(),
            protect=protect,
            personal=self.personal_model if self.use_model.isChecked() else None,
            edits=edits,
        )
        return text if suggest or (not preview and self.context_mode.currentIndex() == 1) else result

    def check_context(self):
        if self.phase != "ready" or not self.check_btn.isVisible() or not self.check_btn.isEnabled():
            return
        text = self.editor.toPlainText()
        if len(text) > 32000:
            self.note.setText("Для проверки вставьте фрагмент до 32 000 символов.")
            return
        if not self.baseline:
            self.training_profile = self.profile.currentText()
            self.baseline = text
            self.counter()
        if not (
            self.normalize.isChecked()
            or self.fix_names.isChecked()
            or self.use_model.isChecked()
            and self.personal_model.rows
        ):
            self.note.setText("Включите «Игровой сленг» или исправление названий карт в настройках.")
            return
        edits = []
        self.with_context(text, self.profile.currentText(), edits, suggest=True)
        if not edits:
            self.note.setText("Новых предложений по контексту нет.")
            return
        self.review.load(edits, applied=False)
        self.review.show()
        self.review.render(jump=True)
        self.note.setText("Выберите подсвеченную фразу. Изменения останутся в редакторе.")

    def corrected(self, text, profile, applied, edits=None):
        return self.with_context(self.by_rules(text, profile, applied), profile, edits)

    def by_rules(self, text, profile, applied):
        if self.clean.isChecked() and profile != PLAIN:
            text = clean_speech(text)
        if self.russian.isChecked() and profile != PLAIN:
            text = format_russian(text)
        if self.normalize.isChecked() and profile not in (PLAIN, RUSSIAN):
            text = format_bg(text)
        if profile in (FULL, BG) and self.fix_names.isChecked():
            text = catalog.restore_names(text, "battlegrounds" if profile == BG else None)
        if profile != PLAIN and self.use_rules.isChecked():
            text = self.rules.apply(text, applied)
        if profile != PLAIN:
            protected = self.personal_text.splitlines()
            if self.use_rules.isChecked():
                protected.extend(b for a, b in self.rules.rows)
            text = dictation_edit.polish(
                text,
                gaming=profile in (FULL, BG),
                personal=protected,
                punctuate=self.autopunct.isChecked(),
                repairs=self.repairs.isChecked(),
                meaning=self.meaning.isChecked(),
            )
        return text

    def result(self, text, file_seconds=None, processing_seconds=None):
        if self.phase != "processing":
            return
        if self.discard or not text.strip():
            self.idle(
                "Запись отменена." if self.discard else "Речь не обнаружена.",
                "Нет речи" if not self.discard else "",
            )
            return
        previous = self.editor.toPlainText() if self.append_mode.isChecked() else ""
        prefix = previous.rstrip() + "\n\n" if previous.strip() else ""
        raw = text
        applied = []
        edits = []
        text = self.corrected(raw, self.active_profile, applied, edits)
        if not text.strip():
            self.idle("В записи только паузы. Предыдущий текст сохранён.", "Только паузы")
            return
        self.raw_text = prefix + raw
        self.applied = applied
        self.training_profile = self.active_profile
        self.accepted = (
            [
                context_lm.Edit(e.start + len(prefix), e.end + len(prefix), e.before, e.after, e.kind)
                for e in edits
            ]
            if self.context_mode.currentIndex() == 0
            else []
        )
        self.baseline = prefix + text
        self.editor.setPlainText(self.baseline)
        self.review.load(edits, len(prefix), self.context_mode.currentIndex() == 0)
        if prefix:
            self.editor.moveCursor(self.editor.textCursor().MoveOperation.End)
        if self.keep.isChecked():
            self.session.insert(
                0,
                (
                    datetime.now().strftime("%H:%M"),
                    stamp(file_seconds if file_seconds is not None else self.capture.size / 32000),
                    text,
                ),
            )
            del self.session[50:]
            self.history()
        if file_seconds is not None:
            message = "Файл распознан."
            if processing_seconds is not None:
                message = f"Аудио {stamp(file_seconds)}  ·  Распознано за {processing_seconds:.1f} с  ·  {file_seconds / max(processing_seconds, 0.001):.1f}×"
            self.idle(message)
        elif self.target is not None:
            self.send_text(text)
        elif self.copy_after.isChecked() and self.copy_text(text):
            self.idle("Текст скопирован.", "Скопировано")
        elif self.key in ("global", "toggle") and self.autopaste.isChecked():
            self.idle("Не удалось определить поле ввода. Текст в редакторе Manacost.", "В редакторе")
        else:
            self.idle("Текст готов к редактированию.", "Готово")

    def deliver(self):
        try:
            if self.target is not None and self.target == self.native.target():
                if self.native.modifiers():
                    if time.monotonic() < self.deadline:
                        return
                    self.idle("Отпустите клавиши и повторите вставку.", "Без вставки")
                    return
                if self.input_mode.currentIndex() == 1:
                    if self.native.type_text(self.target, self.pending_text):
                        self.idle("Команда ввода отправлена без замены буфера обмена.", "Введено")
                    else:
                        self.idle(
                            "Проверьте поле ввода. Для длинного текста и абзацев выберите ввод через буфер.",
                            "Без вставки",
                        )
                    return
                if self.copy_text(self.pending_text):
                    if self.native.paste(self.target):
                        self.idle("Отправлена команда вставки. Текст также в буфере обмена.", "Готово")
                        return
        except Exception:
            pass
        self.idle("Вставка пропущена. Текст остался в редакторе Manacost.", "Без вставки")

    def poll(self):
        while not self.backend.events.empty():
            kind, value = self.backend.events.get()
            if kind == "preview":
                token, text = value
                if token == self.preview_token:
                    self.awaiting_preview = False
                    if self.phase == "recording" and self.show_preview.isChecked():
                        self.show_draft(text)
            elif kind.startswith("file_"):
                self.file_event(kind, value)
            elif kind == "adapter" and NVIDIA:
                self.device_label.setToolTip(value)
                self.gpu_hint.setText(value + "  ·  " + self.gpu_hint.text())
            elif kind == "device_failed" and NVIDIA:
                self.device_label.setText("  TinyASR  ·  CPU")
                self.gpu_hint.setText("Ошибка CUDA. Движок перешёл на CPU. Для повтора переключите режим.")
            elif kind == "sleep":
                self.device_label.setText("  Движок спит")
                self.device_label.setToolTip("Модель выгружена из памяти. Запустится при следующей диктовке.")
            elif kind in ("ready", "resumed"):
                self.device_label.setToolTip("")
                self.device_label.setText(
                    "  " + {"cuda": "NVIDIA CUDA", "metal": "Metal + CPU"}.get(value, "TinyASR  ·  CPU")
                )
                if APPLE_GPU or NVIDIA:
                    backend = "CUDA" if NVIDIA else "Metal"
                    desc = {
                        "": "Используется CPU. Сравнить скорость можно в разделе «Тест микрофона».",
                        "cpu-model": "Эта модель не поддерживает CUDA. Используется CPU.",
                        "cuda": "Энкодер и нейросетевые слои декодера работают на NVIDIA. Черновики и поиск по словарю — на CPU.",
                        "metal": "Проверка пройдена. Metal включён для длинных фрагментов.",
                        "cpu-setup": "Не удалось загрузить GPU. Используется CPU. Проверьте драйвер видеокарты.",
                        "cpu-unavailable": f"{backend} недоступен. Используется CPU.",
                        "cpu-speed": "На контрольном примере CPU был быстрее. Используется CPU.",
                        "cpu-parity": "Результаты GPU и CPU различаются. Используется CPU.",
                    }
                    self.gpu_hint.setText(
                        desc.get(value, f"Проверка {backend} не пройдена. Используется CPU.")
                    )
                if kind == "resumed":
                    continue
                self.idle(
                    self.rules.error
                    or self.words_error
                    or "Звук обрабатывается локально. Записи не сохраняются."
                )
            elif kind == "error":
                try:
                    self.capture.stop(True)
                except Exception:
                    pass
                self.target = None
                self.set_phase("error")
                self.bar.feedback("Ошибка движка")
                self.note.setText(value)
            elif kind == "text":
                self.result(value)
        active = self.phase == "recording"
        if active:
            if (
                self.show_preview.isChecked()
                and not self.awaiting_preview
                and self.capture.size >= self.next_preview
            ):
                self.backend.send(b"P", self.preview_token)
                self.awaiting_preview = True
                self.next_preview = self.capture.size + 10240
            duration = self.capture.size / 32000
            self.clock.setText(stamp(duration))
            self.bar.tick(stamp(duration), self.capture.level)
            if self.capture.size >= LIMIT:
                self.release(self.key)
            elif time.monotonic() - self.capture.last_packet > 4:
                self.cancel()
                self.note.setText("Микрофон не отвечает. Проверьте устройство в настройках.")
                self.bar.feedback("Нет сигнала")
        elif self.phase == "sending":
            self.deliver()
        self.wave.tick(active, self.capture.level)


def application():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    if sys.platform == "win32":
        app.setFont(QFont("Segoe UI"))
    apply_theme(app, False)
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
        prefs = QSettings("Manacost", "ASR")
        root = Window(backend_for(prefs), prefs)
        app.aboutToQuit.connect(root.shutdown)
        root.show()
        sys.exit(app.exec())
