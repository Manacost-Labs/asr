"""Focus-preserving toolbar and local correction review."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QCursor, QGuiApplication
from PySide6.QtWidgets import QCheckBox, QDialog, QFrame, QScrollArea, QWidget

from ui import TEXT, box, button, icon, label, panel


class QuickBar(QFrame):
    def __init__(self, owner):
        super().__init__(
            None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(392, 62)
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
        self.time.setFixedWidth(46)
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
                "#113a31" if main else TEXT,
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
        self.buttons["toggle"].setIcon(icon("stop" if live else "mic", "#113a31"))
        self.buttons["toggle"].setStyleSheet("background:#ff9899;padding:5px;" if live else "padding:5px;")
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
    def __init__(self, owner, pairs):
        super().__init__(owner)
        self.setWindowTitle("Запомнить исправления")
        self.setObjectName("review")
        self.resize(550, min(550, 210 + len(pairs) * 48))
        body = box(self, False, 22, 14)
        body.addWidget(label("Какие замены запомнить?", "sub"))
        sub = label(
            "Только выбранные пары сохранятся на устройстве. Во время диктовки они будут заменяться автоматически.",
            "dim",
        )
        sub.setWordWrap(True)
        body.addWidget(sub)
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
        footer.addWidget(button(" Запомнить", self.accept, "check", "primary", "#143927"))
        body.addLayout(footer)

    def selected(self):
        return [pair for check, pair in self.options if check.isChecked()]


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
        for name, value in (("Распознано", raw), ("В редакторе", edited)):
            part = box(None, False, 0, 8)
            part.addWidget(label(name, "mint" if value == edited else "dim"))
            view = QPlainTextEdit()
            view.setReadOnly(True)
            view.setPlainText(value)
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
