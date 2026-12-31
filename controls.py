"""Focus-preserving toolbar and local correction review."""

import re
from difflib import SequenceMatcher

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QCursor, QGuiApplication, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QScrollArea,
    QTextEdit,
    QWidget,
)

from ui import TEXT, Combo, box, button, icon, label, panel, tone


class QuickBar(QFrame):
    def __init__(self, owner):
        super().__init__(
            None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(398, 62)
        self.owner = owner
        self.drag = None
        self.placed = False
        content = panel("bubble")
        box(self, True, 0).addWidget(content)
        row = box(content, True, 10, 3)
        grip = label("⋮", "dim")
        grip.setCursor(Qt.SizeAllCursor)
        grip.setToolTip("Перетащите панель")
        row.addWidget(grip)
        self.buttons = {}
        self.time = label("00:00", "mint")
        self.time.setFixedWidth(52)
        for action, title, glyph in (
            ("toggle", "Начать или завершить диктовку", "mic"),
            ("cancel", "Отмена", "close"),
            ("paste", "Вставить текст редактора", "paste"),
            ("copy", "Копировать", "copy"),
            ("edit", "Открыть редактор", "text"),
            ("search", "Найти карту", "cards"),
            ("bar", "Скрыть панель", "hide"),
        ):
            main = action == "toggle"
            b = button(
                "",
                lambda checked=False, a=action: owner.hotkey(a),
                glyph,
                "primary" if main else "flat",
                "#ffffff" if main else TEXT,
            )
            b.setFixedSize(40, 38)
            b.setFocusPolicy(Qt.NoFocus)
            b.setToolTip(title)
            b.setAccessibleName(title)
            self.buttons[action] = b
            row.addWidget(b)
            if main:
                row.addWidget(self.time)
        self.set_phase("loading")

    def set_phase(self, phase):
        live = phase == "recording"
        self.buttons["toggle"].setIcon(icon("stop" if live else "mic", "#ffffff"))
        self.buttons["toggle"].setStyleSheet("background:#d52a50;padding:5px;" if live else "padding:5px;")
        for a, b in self.buttons.items():
            b.setEnabled(
                a == "bar"
                or (a == "cancel" and phase in ("recording", "processing", "sending", "file"))
                or (a == "toggle" and live)
                or (phase == "ready" and a != "cancel")
            )
        if not live:
            self.time.setText("…" if phase in ("processing", "sending", "file") else "00:00")

    def show_bar(self, enabled):
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        if enabled and (
            not self.placed
            or not any(
                s.availableGeometry().contains(self.frameGeometry().center())
                for s in QGuiApplication.screens()
            )
        ):
            area = screen.availableGeometry()
            self.move(area.right() - self.width() - 24, area.bottom() - self.height() - 24)
            self.placed = True
        self.setVisible(enabled)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drag = event.globalPosition().toPoint() - self.pos()

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            self.move(event.globalPosition().toPoint() - self.drag)

    def mouseReleaseEvent(self, event):
        self.drag = None


class Review(QDialog):
    def __init__(self, owner, pairs, lessons=None, profile=""):
        super().__init__(owner)
        self.setWindowTitle("Запомнить исправления")
        self.setObjectName("review")
        self.resize(600, min(630, 224 + len(pairs) * 52))
        body = box(self, False, 22, 14)
        self.lessons = lessons or {}
        self.profile = profile
        bar = box(None, True)
        bar.addWidget(label("Запомнить правки", "sub"))
        bar.addStretch()
        self.mode = Combo()
        if self.lessons:
            self.mode.addItem("По контексту")
        self.mode.addItem("Точная замена")
        self.mode.setAccessibleName("Способ обучения")
        bar.addWidget(self.mode)
        body.addLayout(bar)
        self.sub = label("", "dim")
        self.sub.setWordWrap(True)
        body.addWidget(self.sub)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.NoFrame)
        view = QWidget()
        view.setObjectName("bodyRoot")
        sc.setWidget(view)
        rows = box(view, False, 0, 6)
        self.options = []
        for pair in pairs:
            check = QCheckBox(f"{pair[0]}    →    {pair[1]}")
            check.setChecked(True)
            check.setToolTip(check.text())
            self.options.append((check, pair))
            rows.addWidget(check)
        rows.addStretch()
        body.addWidget(sc, 1)
        footer = box(None, True)
        footer.addStretch()
        footer.addWidget(button("Отмена", self.reject, None, "flat"))
        self.save = button(" Запомнить", self.accept, "check", "primary")
        footer.addWidget(self.save)
        for check, _ in self.options:
            check.toggled.connect(lambda: self.save.setEnabled(bool(self.selected())))
        self.mode.currentIndexChanged.connect(self.update_mode)
        self.update_mode()
        body.addLayout(footer)

    def adaptive(self):
        return self.mode.currentText() == "По контексту"

    def update_mode(self):
        contextual = self.adaptive()
        hint = f"Профиль «{self.profile}». Модель учтёт соседние слова. На устройстве останутся выбранные пары и числовые признаки контекста."
        if len(self.lessons) < len(self.options):
            hint += " Для остальных пар выберите точную замену."
        self.sub.setText(
            hint
            if contextual
            else "Эти замены будут применяться независимо от соседних слов во всех профилях с подсказками."
        )
        self.save.setText(" Обучить модель" if contextual else " Сохранить")
        for check, pair in self.options:
            learned = self.lessons.get(pair) if contextual else None
            check.setEnabled(not contextual or bool(learned))
            before, after = (learned.before, learned.after) if learned else pair
            text = f"Оставлять «{before}» без изменений" if before == after else f"{before}    →    {after}"
            check.setText(text)
            check.setToolTip(text)
        self.save.setEnabled(bool(self.selected()))

    def selected(self):
        return [pair for check, pair in self.options if check.isEnabled() and check.isChecked()]


def changed_words(before, after):
    """Align short transcripts and map word offsets to Qt's UTF-16 indices."""
    if max(len(before), len(after)) > 30000:
        return [], []
    parts = [list(re.finditer(r"\w+|[^\w\s]", s)) for s in (before, after)]
    if any(len(side) > 2000 for side in parts):
        return [], []
    offsets = []
    for text in (before, after):
        table = [0]
        for c in text:
            table.append(table[-1] + 1 + (ord(c) > 65535))
        offsets.append(table)
    changes = [[], []]
    words = [[m[0] for m in side] for side in parts]
    for op, a, b, c, d in SequenceMatcher(None, *words, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        for i, (start, end) in enumerate(((a, b), (c, d))):
            if start < end:
                changes[i].append((offsets[i][parts[i][start].start()], offsets[i][parts[i][end - 1].end()]))
    return changes


class Comparison(QDialog):
    """Review raw speech before replacing the editor. No clipboard or paste side effects."""

    def __init__(self, owner, raw, edited):
        from PySide6.QtWidgets import QPlainTextEdit

        super().__init__(owner)
        self.setObjectName("review")
        self.setWindowTitle("Сравнить текст")
        self.resize(820, 445)
        col = box(self, False, 22, 16)
        col.addWidget(label("Что изменилось", "title"))
        text = box(None, True, 0, 14)
        changed = changed_words(raw, edited)
        for side, (name, value) in enumerate((("Распознано", raw), ("В редакторе", edited))):
            part = box(None, False, 0, 8)
            part.addWidget(label(name, "mint" if value == edited else "dim"))
            view = QPlainTextEdit()
            view.setReadOnly(True)
            view.setPlainText(value)
            highlights = []
            for start, end in changed[side]:
                span = QTextEdit.ExtraSelection()
                span.cursor = view.textCursor()
                span.cursor.setPosition(start)
                span.cursor.setPosition(end, QTextCursor.KeepAnchor)
                span.format.setBackground(QColor(tone("okbg" if side else "redbg")))
                span.format.setForeground(QColor(tone("ok" if side else "red")))
                highlights.append(span)
            view.setExtraSelections(highlights)
            part.addWidget(view)
            text.addLayout(part)
        col.addLayout(text, 1)
        actions = box(None, True)
        actions.addWidget(button("Вернуть исходный текст", self.accept, "refresh"))
        actions.addStretch()
        close = button("Оставить правки", self.reject, None, "primary")
        close.setDefault(True)
        actions.addWidget(close)
        col.addLayout(actions)
