"""Review local phrase predictions without changing already delivered text."""

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QColor, QTextCursor
from PySide6.QtWidgets import QFrame, QSizePolicy, QTextEdit

from ui import ACCENT, DIM, box, button, label, tone


def qt_position(text, index):
    return len(text[:index].encode("utf-16-le")) // 2


class ContextReview(QFrame):
    def __init__(self, editor):
        super().__init__()
        self.editor = editor
        self.setObjectName("suggestion")
        self.edits = []
        self.changing = False
        self.expected = ""
        self.hide()
        row = box(self, True, 0, 6)
        row.setContentsMargins(6, 4, 6, 4)

        def tool(name, hint, action):
            w = button("", action, name, "step", DIM)
            w.setAccessibleName(hint)
            w.setToolTip(hint)
            w.setFixedSize(26, 26)
            row.addWidget(w)
            return w

        self.prev = tool("previous", "Предыдущая правка", lambda: self.step(-1))
        self.number = label("", "fraction")
        row.addWidget(self.number)
        self.next = tool("following", "Следующая правка", lambda: self.step(1))
        row.addSpacing(5)
        self.kind = label("", "category")
        row.addWidget(self.kind)
        self.before = label("", "oldPhrase")
        self.after = label("", "newPhrase")
        for w in (self.before, self.after):
            w.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            w.setMinimumWidth(15)
        row.addWidget(self.before, 1)
        self.before.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(label("→", "muted"))
        row.addWidget(self.after, 1)
        self.flip = button("", self.toggle, None, "decide", ACCENT)
        self.flip.setToolTip("Изменить только текст в редакторе. Уже вставленный текст останется прежним.")
        row.addWidget(self.flip)
        tool("dismiss", "Скрыть подсветку и оставить текущий текст", self.clear)
        editor.textChanged.connect(self.validate)
        editor.viewport().installEventFilter(self)

    def validate(self):
        if self.edits and not self.changing and self.editor.toPlainText() != self.expected:
            self.clear()

    def clear(self):
        self.edits = []
        self.expected = ""
        self.editor.setExtraSelections([])
        self.hide()

    def load(self, edits, prefix=0, applied=True):
        self.clear()
        if not edits:
            return
        self.expected = self.editor.toPlainText()
        self.index = 0
        self.applied = [applied] * len(edits)
        self.starts = []
        for edit in edits:
            start = edit.start + prefix
            phrase = edit.after if applied else edit.before
            if not self.expected.startswith(phrase, start):
                self.clear()
                return
            self.starts.append(start)
            if not applied:
                prefix += len(edit.before) - len(edit.after)
        self.edits = edits
        self.render()

    def eventFilter(self, obj, event):
        if (
            self.edits
            and self.isVisible()
            and event.type() == QEvent.MouseButtonRelease
            and event.button() == Qt.LeftButton
            and not self.editor.textCursor().hasSelection()
        ):
            pos = self.editor.cursorForPosition(event.position().toPoint()).position()
            for i, (start, end) in enumerate(self.ranges):
                if start <= pos < end:
                    self.index = i
                    self.render()
                    break
        return False

    def step(self, delta):
        if self.edits:
            self.index = (self.index + delta) % len(self.edits)
            self.render(jump=True)

    def toggle(self):
        self.validate()
        if not self.edits or self.editor.isReadOnly():
            return
        i = self.index
        e = self.edits[i]
        replacement = e.before if self.applied[i] else e.after
        self.changing = True
        try:
            self.selection(i).insertText(replacement)
            self.expected = self.editor.toPlainText()
        finally:
            self.changing = False
        self.applied[i] = not self.applied[i]
        shift = (len(e.after) - len(e.before)) * (1 if self.applied[i] else -1)
        for j in range(i + 1, len(self.starts)):
            self.starts[j] += shift
        self.render(jump=True)

    def selection(self, i):
        cursor = QTextCursor(self.editor.document())
        a, b = self.ranges[i]
        cursor.setPosition(a)
        cursor.setPosition(b, QTextCursor.KeepAnchor)
        return cursor

    def render(self, jump=False):
        if not self.edits:
            return
        i = self.index
        edit = self.edits[i]
        self.prev.setEnabled(len(self.edits) > 1)
        self.next.setEnabled(len(self.edits) > 1)
        self.number.setText(f"{i + 1} / {len(self.edits)}")
        self.kind.setText(edit.kind)
        self.kind.setObjectName("personalTag" if edit.kind == "Личное" else "category")
        self.kind.style().unpolish(self.kind)
        self.kind.style().polish(self.kind)
        self.flip.setText("Вернуть исходное" if self.applied[i] else "Применить")
        self.fit_text()
        self.ranges = []
        selections = []
        prev = pos = 0
        for j, e in enumerate(self.edits):
            start = self.starts[j]
            pos += qt_position(self.expected[prev:start], start - prev)
            prev = start
            self.ranges.append((pos, pos + len(e.after if self.applied[j] else e.before)))
            s = QTextEdit.ExtraSelection()
            s.cursor = self.selection(j)
            personal = e.kind == "Личное"
            s.format.setBackground(QColor(tone(("okbg" if personal else "tint") if j == i else "field")))
            s.format.setForeground(QColor(tone("ok" if personal else "accent")))
            s.format.setFontUnderline(j == i or not self.applied[j])
            selections.append(s)
        self.editor.setExtraSelections(selections)
        if jump:
            cursor = self.selection(i)
            cursor.clearSelection()
            self.editor.setTextCursor(cursor)
            self.editor.ensureCursorVisible()

    def fit_text(self):
        if self.edits:
            edit = self.edits[self.index]
            for w, text in [(self.before, edit.before), (self.after, edit.after)]:
                w.setText(w.fontMetrics().elidedText(text, Qt.ElideRight, w.width()))
                w.setToolTip(text)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_text()
