"""Small views for reviewing local training and testing corrections."""

import math

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QDialog, QLineEdit, QStyledItemDelegate, QWidget

import ui
from ui import box, button, label, tone


class ModelBanner(QWidget):
    """Layered contours around the local model control."""

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QPainterPath()
        r.addRoundedRect(QRectF(self.rect()), 18, 18)
        p.setClipPath(r)
        g = QLinearGradient(0, 0, self.width(), self.height())
        for stop, color in enumerate(
            ("#24253d", "#322751", "#23314c") if ui.DARK else ("#eef2ff", "#eee8ff", "#e1efff")
        ):
            g.setColorAt(stop / 2, QColor(color))
        p.fillPath(r, g)
        for k in range(20):
            path = QPainterPath()
            for i in range(101):
                t = i / 100
                x = self.width() - 80 - t * min(315, self.width() * 0.4)
                y = (
                    self.height() * 0.59
                    + (k - 10) * 1.48
                    + math.sin(t * 7 + k * 0.055) * 32 * math.sin(math.pi * t)
                )
                if i:
                    path.lineTo(x, y)
                else:
                    path.moveTo(x, y)
            color = QColor(tone("accent"))
            fade = QLinearGradient(self.width() - 80, 0, self.width() - 80 - min(315, self.width() * 0.4), 0)
            for x, alpha in ((0, 0), (0.35, 86), (0.7, 69), (1, 0)):
                color.setAlpha(alpha)
                fade.setColorAt(x, color)
            p.setPen(QPen(fade, 1))
            p.drawPath(path)
        p.end()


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
            option.rect.x() + 7,
            option.rect.center().y() - 12,
            p.fontMetrics().horizontalAdvance(text) + 20,
            24,
        )
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(tone("surface" if selected else bg)))
        p.drawRoundedRect(rect, 8, 8)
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
        self.resize(615, 320)
        col = box(self, False, 22, 12)
        col.addWidget(label("Покажите модели, как писать", "sub"))
        sub = label(
            "Введите фразу с ошибкой и исправьте только нужные слова. Затем выберите, какие изменения запомнить.",
            "dim",
        )
        sub.setWordWrap(True)
        col.addWidget(sub)
        col.addWidget(label("Исходная фраза", "mint"))
        self.source = QLineEdit()
        self.source.setMaxLength(300)
        self.source.setPlaceholderText("В таверне пора крутить до триплета")
        col.addWidget(self.source)
        col.addWidget(label("Исправленный вариант", "mint"))
        self.target = QLineEdit()
        self.target.setMaxLength(300)
        self.target.setPlaceholderText("В таверне пора роллить до триплета")
        col.addWidget(self.target)

        def mirror(value):
            if not self.target.isModified():
                self.target.setText(value)

        self.source.textEdited.connect(mirror)
        row = box(None, True)
        row.addWidget(label(profile, "dim"))
        row.addStretch()
        row.addWidget(button("Отмена", self.reject, None, "flat"))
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
