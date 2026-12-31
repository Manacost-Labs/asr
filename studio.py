"""Dictation canvas. The idle illustration is cached. Recording draws real PCM peaks."""

from collections import deque

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QPlainTextEdit, QPushButton, QWidget

import ui
from ui import icon, tone


class Signal(QWidget):
    """The two sides meet behind the microphone. Never animate simulated audio."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(177)
        self.live = False
        self.levels = deque(maxlen=150)
        self.cache_key = None
        self.phase = "loading"

    def tick(self, active, level):
        if not active and not self.live:
            return
        self.live = active
        if active:
            self.levels.append(min(1, level**0.55 * 1.55))
        else:
            self.levels.clear()
        self.update()

    def background(self):
        scale = self.devicePixelRatioF()
        key = (self.size(), scale, ui.DARK, self.phase)
        if key == self.cache_key:
            return
        self.cache_key = key
        w, h = self.width(), self.height()
        self.bg = QPixmap(self.size() * scale)
        self.bg.setDevicePixelRatio(scale)
        self.bg.fill(Qt.transparent)
        p = QPainter(self.bg)
        p.setRenderHint(QPainter.Antialiasing)
        r = QPainterPath()
        r.addRoundedRect(QRectF(0, 0, w, h + 22), 17, 17)
        p.setClipPath(r)
        p.fillRect(self.rect(), QColor(tone("surface")))
        cy = (h - 62) * 0.5
        for x, t, color in ((0.1, 0.38, "#7194ff"), (0.56, 0.3, "#a18bff"), (0.96, 0.43, "#cc8aff")):
            g = QRadialGradient(w * x, h * t, w * 0.42)
            c = QColor(color)
            c.setAlpha(31 if ui.DARK else 36)
            g.setColorAt(0, c)
            c.setAlpha(0)
            g.setColorAt(1, c)
            p.fillRect(self.rect(), g)
        if self.phase not in ("recording", "file"):
            for side in (-1, 1):
                p.save()
                p.translate(w / 2, cy)
                p.scale(side * w / 2 / 440, min(1.25, cy / 64))
                for j in range(38):
                    t = j / 37
                    v = 2 * t - 1
                    path = QPainterPath(QPointF(0, 0))
                    path.cubicTo(95, 4 * v, 100, -76 + 46 * t, 184, -8 + 27 * t)
                    path.cubicTo(264, 65 - 24 * t, 283, -87 + 74 * t, 359, -19 + 24 * t)
                    path.cubicTo(390, 8 - 8 * t, 423, 26 * v, 445, 10 + 32 * v)
                    if side < 0:
                        path = QPainterPath(QPointF(0, 0))
                        path.cubicTo(93, 20 * v, 100, 57 - 68 * t, 171, 18 - 35 * t)
                        path.cubicTo(221, -12 - 66 * t, 260, -64 + 125 * t, 326, -13 + 22 * t)
                        path.cubicTo(378, 30 - 50 * t, 402, 17 - 10 * t, 445, 2 + 31 * v)
                    g = QLinearGradient(0, 0, 440, 0)
                    for x, colour in (
                        (0, "#7251ff"),
                        (0.42, "#8852ff"),
                        (0.83, "#519cfc" if side < 0 else "#d162ea"),
                        (1, "#7896ff" if side < 0 else "#b982fa"),
                    ):
                        c = QColor(colour)
                        c.setAlpha(
                            round((120 if ui.DARK else 103) * (1 - 0.68 * t) * (0.55 if x == 1 else 1))
                        )
                        g.setColorAt(x, c)
                    p.setPen(QPen(g, 1.15))
                    p.drawPath(path)
                p.restore()
        p.end()

    def paintEvent(self, event):
        self.background()
        p = QPainter(self)
        p.drawPixmap(0, 0, self.bg)
        if self.phase == "recording":
            p.setRenderHint(QPainter.Antialiasing)
            half = self.width() / 2
            cy = (self.height() - 62) * 0.5
            n = max(1, int((half - 72) / 6))
            for i, peak in enumerate(reversed(self.levels)):
                if i >= n:
                    break
                c = QColor("#fa537f" if i < n * 0.45 else tone("accent"))
                c.setAlphaF(1 - 0.8 * i / n)
                p.setPen(QPen(c, 3.2, Qt.SolidLine, Qt.RoundCap))
                amplitude = max(1, peak * min(cy - 6, 48))
                for side in (-1, 1):
                    x = half + side * (64 + 6 * i)
                    p.drawLine(QPointF(x, cy - amplitude), QPointF(x, cy + amplitude))
        p.end()


class RecordButton(QPushButton):
    def __init__(self, fn):
        super().__init__()
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(250, 142)
        self.setObjectName("recorder")
        self.clicked.connect(fn)
        self.phase = "loading"

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if self.height() < 142:
            p.translate(self.width() * (1 - 0.77) / 2, 0)
            p.scale(0.77, 0.77)
        center = QPointF(self.width() / 2, 59)
        recording = self.phase == "recording"
        color = "#e93766" if recording else "#7043f4"
        p.setPen(Qt.NoPen)
        for radius, alpha in ((57, 24), (49, 38)):
            c = QColor(color)
            c.setAlpha(alpha + int(self.underMouse() and self.isEnabled()) * 17)
            p.setBrush(c)
            p.drawEllipse(center, radius, radius)
        g = QLinearGradient(90, 17, 144, 99)
        g.setColorAt(0, QColor("#ff7793" if recording else "#9872ff"))
        g.setColorAt(1, QColor("#df2152" if recording else "#512be0"))
        r = 38 if self.isDown() else (43 if self.underMouse() and self.isEnabled() else 41)
        if self.hasFocus():
            p.setPen(QPen(QColor(tone("accent")), 2, Qt.DotLine))
            p.drawEllipse(center, 54, 54)
            p.setPen(Qt.NoPen)
        p.setBrush(g)
        p.drawEllipse(center, r, r)
        if recording:
            p.setBrush(Qt.white)
            p.drawRoundedRect(QRectF(center.x() - 12, center.y() - 12, 24, 24), 5, 5)
        else:
            icon("mic" if self.phase == "ready" else "voice", "#ffffff", 36).paint(p, 107, 41, 36, 36)
        font = self.font()
        font.setPixelSize(21 if self.height() < 142 else 18)
        font.setWeight(font.Weight.DemiBold)
        p.setFont(font)
        p.setPen(QColor(tone("text")))
        p.drawText(0, 116, self.width(), 26, Qt.AlignCenter, self.text().strip())
        p.end()


class Transcript(QPlainTextEdit):
    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.document().isEmpty() or self.hasFocus():
            return
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.viewport().width(), self.viewport().height()
        y = h // 2
        if h > 108:
            p.setBrush(QColor(tone("tint")))
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(QRectF(w // 2 - 22, y - 48, 44, 44), 14, 14)
            icon("doc", "accent", 23).paint(p, w // 2 - 12, y - 38, 24, 24)
            y += 24
        font = p.font()
        font.setPixelSize(16)
        font.setWeight(font.Weight.DemiBold)
        p.setFont(font)
        p.setPen(QColor(tone("text")))
        p.drawText(0, y - 18, w, 24, Qt.AlignCenter, "Здесь появится текст")
        font.setWeight(font.Weight.Normal)
        font.setPixelSize(13)
        p.setFont(font)
        p.setPen(QColor(tone("dim")))
        p.drawText(0, y + 7, w, 22, Qt.AlignCenter, "Начните запись, введите текст или перетащите аудиофайл")
        p.end()
