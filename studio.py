"""Cached artwork for the dictation surface and a live microphone level display."""

import random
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

from ui import ACCENT, button, icon, tone


def halo(p, x, y, radius, hexcode, opacity):
    g = QRadialGradient(x, y, radius)
    c = QColor(hexcode)
    c.setAlpha(opacity)
    g.setColorAt(0, c)
    c.setAlpha(0)
    g.setColorAt(1, c)
    p.setBrush(g)
    p.setPen(Qt.NoPen)
    p.drawEllipse(QPointF(x, y), radius, radius)


def ribbon(p, w, cy, side):
    """Layer fine contours around two continuous, asymmetric curves."""
    p.save()
    p.setBrush(Qt.NoBrush)
    p.translate(w / 2, cy)
    p.scale(side * w / 880, min(1.35, cy / 73))
    ink = QLinearGradient(0, 0, 445, 0)
    palette = (
        ("#a395ff", "#927fff", "#7282ff", "#49ddff", "#6784ff")
        if side < 0
        else ("#aa94ff", "#9a76ff", "#d482ff", "#ff8be3", "#9b76ff")
    )
    for x, c in zip((0, 0.24, 0.55, 0.81, 1), palette):
        ink.setColorAt(x, QColor(c))
    for j in range(37):
        t = j / 36
        path = QPainterPath(QPointF(0, 1))
        if side < 0:
            path.cubicTo(95, 4, 125, 63 - 62 * t, 208, 6 - 30 * t)
            path.cubicTo(285, -47, 292, -52 + 105 * t, 361, -4 + 27 * t)
            path.cubicTo(396, 20 - 12 * t, 417, 51 - 50 * t, 450, 42 - 82 * t)
        else:
            path.cubicTo(83, -3, 125, -56 + 50 * t, 194, -20 + 43 * t)
            path.cubicTo(259, 15 + 34 * t, 290, 70 - 129 * t, 358, 5 - 36 * t)
            path.cubicTo(395, -30 + 12 * t, 409, -24 + 50 * t, 451, -45 + 100 * t)
        p.setOpacity(0.18 + 0.45 * (1 - t) ** 3)
        p.setPen(QPen(ink, 0.85))
        p.drawPath(path)
        if j == 0:
            for width, opacity in ((18, 0.04), (9, 0.07), (4, 0.16), (1.6, 0.6)):
                p.setOpacity(opacity)
                p.setPen(QPen(ink, width))
                p.drawPath(path)
    p.restore()


class Signal(QWidget):
    """Idle art is static and never represents microphone activity."""

    def __init__(self):
        super().__init__()
        self.setObjectName("studio")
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
        key = (self.size(), scale, self.phase)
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
        r.addRoundedRect(QRectF(0, 0, w, h + 22), 18, 18)
        p.setClipPath(r)
        cy = (h - 62) * 0.5
        base = QLinearGradient(0, 0, w, h)
        for t, hexcode in ((0, "#171e48"), (0.42, "#1d1949"), (0.65, "#241c52"), (1, "#301c4e")):
            base.setColorAt(t, QColor(hexcode))
        p.fillRect(self.rect(), base)
        live = self.phase == "recording"
        halo(p, w * 0.12, cy - 5, w * 0.29, "#2563eb", 99)
        halo(p, w * 0.87, cy - 17, w * 0.27, "#a136ec", 82)
        halo(p, w * 0.5, cy, w * 0.37, "#fc527c" if live else "#7356ff", 100)
        halo(p, w * 0.52, h + 74, 155, "#120e38", 135)
        dots = random.Random(18)
        for _ in range(round(w * 0.17)):
            x = dots.uniform(0, w)
            y = dots.uniform(0, h)
            if abs(x - w / 2) < 117:
                continue
            radius = dots.uniform(0.38, 1.08)
            p.setBrush(QColor(210, 205, 255, dots.randint(35, 145)))
            p.drawEllipse(QPointF(x, y), radius, radius)
        if self.phase not in ("recording", "file", "error"):
            for side in (-1, 1):
                ribbon(p, w, cy, side)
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
                c = QColor("#ff8faa" if i < n * 0.38 else "#cdbaff")
                c.setAlphaF(1 - 0.75 * i / n)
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
            p.translate(self.width() * 0.115, 0)
            p.scale(0.77, 0.77)
        center = QPointF(self.width() / 2, 59)
        recording = self.phase == "recording"
        hover = self.underMouse() and self.isEnabled()
        for radius, alpha in ((57, 22), (49, 42)):
            p.setPen(QPen(QColor(255, 255, 255, 88 if hover else 48), 1))
            p.setBrush(QColor(245, 233, 255, alpha + 15 * hover))
            p.drawEllipse(center, radius, radius)
        if self.hasFocus():
            p.setPen(QPen(Qt.white, 2, Qt.DotLine))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(center, 55, 55)
        radius = 38 if self.isDown() else (43 if hover else 41)
        g = QLinearGradient(106, 18, 139, 99)
        for t, hexcode in enumerate(
            ("#ffb099", "#ff466d", "#e3275e") if recording else ("#ffffff", "#f8f6ff", "#d5caff")
        ):
            g.setColorAt(t / 2, QColor(hexcode))
        p.setPen(QPen(QColor(255, 255, 255, 195), 1.2))
        p.setBrush(g)
        p.drawEllipse(center, radius, radius)
        if recording:
            p.setPen(Qt.NoPen)
            p.setBrush(Qt.white)
            p.drawRoundedRect(QRectF(center.x() - 12, center.y() - 12, 24, 24), 6, 6)
        else:
            icon("mic" if self.phase == "ready" else "voice", "#5935cf", 40).paint(p, 105, 39, 40, 40)
        font = self.font()
        font.setPixelSize(21 if self.height() < 142 else 18)
        font.setWeight(font.Weight.DemiBold)
        p.setFont(font)
        p.setPen(Qt.white)
        p.drawText(0, 116, self.width(), 26, Qt.AlignCenter, self.text().strip())
        p.end()


class Transcript(QPlainTextEdit):
    """The editor stays editable under the empty-state illustration and shortcuts."""

    def __init__(self):
        super().__init__()
        self.paste_btn = button(" Вставить текст", None, "pasteText", "emptyAction", ACCENT)
        self.example = button(" Пример", None, "spark", "emptyAction", ACCENT)
        for b in (self.paste_btn, self.example):
            b.setParent(self.viewport())
            b.setFixedHeight(34)
            b.setFocusPolicy(Qt.StrongFocus)
        self.example.setToolTip("Открыть пример для проверки словаря")
        self.paste_btn.setToolTip("Вставить текст из буфера обмена")

    def layout_actions(self):
        if not hasattr(self, "paste_btn"):
            return
        h, w = self.viewport().height(), self.viewport().width()
        visible = self.document().isEmpty() and not self.isReadOnly() and not self.hasFocus() and h >= 104
        x = (w - 268) // 2
        for b, offset, width in ((self.paste_btn, 0, 154), (self.example, 162, 106)):
            b.setGeometry(x + offset, h // 2 + (47 if h >= 176 else 12), width, 34)
            b.setVisible(visible)
        self.viewport().update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.layout_actions()

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self.layout_actions()

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self.layout_actions()

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.document().isEmpty() or self.hasFocus() or self.isReadOnly():
            return
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.viewport().width(), self.viewport().height()
        y = h // 2
        if h >= 176:
            p.save()
            p.translate(w / 2, y - 46)
            p.setPen(Qt.NoPen)
            for a, x, shade in ((-14, -9, "tint"), (11, 10, "line"), (0, 0, "surface")):
                p.save()
                p.translate(x, 0)
                p.rotate(a)
                p.setBrush(QColor(tone(shade)))
                p.setPen(QPen(QColor(tone("stroke")), 1))
                p.drawRoundedRect(QRectF(-19, -24, 38, 48), 7, 7)
                p.restore()
            p.setPen(QPen(QColor(tone("accent")), 2.4, Qt.SolidLine, Qt.RoundCap))
            for off, peak in enumerate((3, 7, 5, 10, 3)):
                x = (off - 2) * 5
                p.drawLine(x, -peak, x, peak)
            p.restore()
            y += 5
        elif h >= 104:
            y -= 32
        font = p.font()
        font.setPixelSize(17)
        font.setWeight(font.Weight.DemiBold)
        p.setFont(font)
        p.setPen(QColor(tone("text")))
        p.drawText(0, y - 18, w, 24, Qt.AlignCenter, "Здесь появится расшифровка")
        if h > 65:
            font.setWeight(font.Weight.Normal)
            font.setPixelSize(13)
            p.setFont(font)
            p.setPen(QColor(tone("dim")))
            p.drawText(0, y + 7, w, 22, Qt.AlignCenter, "Начните запись или перетащите аудиофайл в окно")
        p.end()
