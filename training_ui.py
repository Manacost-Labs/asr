"""Small views for reviewing local training and testing corrections."""

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QDialog, QLineEdit, QStyledItemDelegate

from ui import box, button, fit, label, tone


class Badge(QStyledItemDelegate):
    def paint(self, p, option, index):
        if index.column() == 2:
            self.badge(p, option, index)
        else:
            super().paint(p, option, index)

    def badge(self, p, option, index):
        from PySide6.QtWidgets import QStyle

        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        selected = bool(option.state & QStyle.State_Selected)
        p.fillRect(option.rect, QColor(tone("tint" if selected else "surface")))
        text = index.data()
        fg, bg = ("ok", "okbg") if text == "Точная" else ("accent", "tint")
        font = p.font()
        font.setPixelSize(12)
        font.setWeight(font.Weight.DemiBold)
        p.setFont(font)
        rect = QRectF(
            option.rect.x() + 6,
            option.rect.center().y() - 12,
            p.fontMetrics().horizontalAdvance(text) + 20,
            24,
        )
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(tone("surface" if selected else bg)))
        p.drawRoundedRect(rect, 6, 6)
        p.setPen(QColor(tone(fg)))
        p.drawText(rect, Qt.AlignCenter, text)
        p.setPen(QColor(tone("line")))
        p.drawLine(option.rect.bottomLeft(), option.rect.bottomRight())
        p.restore()


class LessonDialog(QDialog):
    def __init__(self, parent, profile):
        super().__init__(parent)
        self.setObjectName("review")
        self.setWindowTitle("Обучение на примере")
        fit(self, 620, 320)
        col = box(self, False, 22, 12)
        col.addWidget(label("Покажите модели, как писать", "headline"))
        sub = label(
            "Введите фразу с ошибкой и исправьте только нужные слова. Затем выберите, какие изменения запомнить.",
            "dim",
        )
        sub.setWordWrap(True)
        col.addWidget(sub)
        col.addSpacing(4)
        col.addWidget(label("Исходная фраза", "item"))
        self.source = QLineEdit()
        self.source.setMaxLength(300)
        self.source.setPlaceholderText("В таверне пора крутить до триплета")
        col.addWidget(self.source)
        col.addWidget(label("Исправленный вариант", "item"))
        self.target = QLineEdit()
        self.target.setMaxLength(300)
        self.target.setPlaceholderText("В таверне пора роллить до триплета")
        col.addWidget(self.target)

        def mirror(value):
            if not self.target.isModified():
                self.target.setText(value)

        self.source.textEdited.connect(mirror)
        col.addStretch()
        row = box(None, True, 0, 8)
        row.addWidget(label("Профиль  ·  " + profile, "dim"))
        row.addStretch()
        row.addWidget(button("Отмена", self.reject))
        self.submit = button(" Выбрать правки", self.accept, "spark", "primary")
        self.submit.setEnabled(False)

        def check():
            self.submit.setEnabled(
                bool(
                    self.source.text().strip()
                    and self.target.text().strip()
                    and self.source.text() != self.target.text()
                )
            )

        self.source.textChanged.connect(check)
        self.target.textChanged.connect(check)
        row.addWidget(self.submit)
        col.addLayout(row)
