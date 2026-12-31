"""The animated recorder scene, its round button and the transcript editor."""

import math
import random
from collections import deque

from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import (
    QColor,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
    QRegion,
)
from PySide6.QtWidgets import QPlainTextEdit, QPushButton, QWidget

from ui import ACCENT, KEYBOARD, MOTION, blend, button, icon, tone

BUSY = ("loading", "processing", "sending", "file")
# The scene is the same night sky in both themes, so its inks are fixed.
GLOW = {"recording": "#fc527c", "error": "#f0a03c"}
CONTOURS = 37
LAYERS = 3
RIBBONS = {
    -1: ("#a395ff", "#927fff", "#7282ff", "#49ddff", "#6784ff"),
    1: ("#aa94ff", "#9a76ff", "#d482ff", "#ff8be3", "#9b76ff"),
}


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


def ribbon(side):
    """Fine contours around one continuous curve: path, opacity, width and the layer they move with."""
    for j in range(CONTOURS):
        t = j / (CONTOURS - 1)
        path = QPainterPath(QPointF(0, 1))
        if side < 0:
            path.cubicTo(95, 4, 125, 63 - 62 * t, 208, 6 - 30 * t)
            path.cubicTo(285, -47, 292, -52 + 105 * t, 361, -4 + 27 * t)
            path.cubicTo(396, 20 - 12 * t, 417, 51 - 50 * t, 450, 42 - 82 * t)
        else:
            path.cubicTo(83, -3, 125, -56 + 50 * t, 194, -20 + 43 * t)
            path.cubicTo(259, 15 + 34 * t, 290, 70 - 129 * t, 358, 5 - 36 * t)
            path.cubicTo(395, -30 + 12 * t, 409, -24 + 50 * t, 451, -45 + 100 * t)
        layer = j * LAYERS // CONTOURS
        yield path, 0.18 + 0.45 * (1 - t) ** 3, 0.85, layer
        if j == 0:
            for width, opacity in ((18, 0.04), (9, 0.07), (4, 0.16), (1.6, 0.6)):
                yield path, opacity, width, layer


class Scene(QWidget):
    """The recorder surface: ribbons while idle or busy, live microphone levels while recording.

    The ribbons never stop while the window is on screen, and hurry while the engine works.
    A covered or minimised window only checks now and then whether it is back.

    Stroking the contours takes tens of milliseconds, so they are drawn once, in layers.
    A frame only shifts narrow strips of these layers up and down, which takes about one.
    """

    STEP = 6
    STRIP = 4
    SWING = 9
    FRAME, CALM, COVERED = 33, 50, 500  # ms per frame: in use, behind another window, not visible

    def __init__(self):
        super().__init__()
        self.setObjectName("studio")
        self.phase = "loading"
        self.levels = deque(maxlen=240)
        self.centered = True
        self.record = self.words = self.corner = None
        self.time = 0.0
        self.flow = 0.0  # current speed, eased
        self.ribbons = 1.0  # opacity of the ribbons, eased
        self.skies = {}
        self.sheets = {}
        self.canvas = QPixmap()
        self.composed = None
        self.built = False
        self.mood = self.last_mood = "idle"
        self.mix = 1.0
        self.timer = QTimer(self)
        self.timer.setInterval(self.FRAME)
        self.timer.timeout.connect(self.step)

    def set_phase(self, phase):
        if phase == "recording" and self.phase != "recording":
            self.levels.clear()
        self.phase = phase
        mood = phase if phase in GLOW else "idle"
        if mood != self.mood:
            self.last_mood, self.mood = self.mood, mood
            self.mix = 0.0
        self.wake()

    def clear(self):
        self.levels.clear()
        self.update()

    def update_sides(self):
        """Repaint only the moving part, not the button and the words."""
        x, cy = self.axis()
        reach = round(min(cy, 100))
        band = QRect(0, round(cy) - reach, self.width(), 2 * reach)
        if self.centered:
            band.setBottom(min(band.bottom(), self.words.y() - 1))
            self.update(QRegion(band) - QRegion(self.record.geometry()))
        else:
            band.setLeft(round(x))
            self.update(band)

    def tick(self, active, level):
        if active:
            self.levels.append(min(1, level**0.55 * 1.55))
            self.update_sides()

    def wake(self):
        if self.isVisible() and not self.timer.isActive():
            self.timer.start()
        self.update()

    def pace(self):
        handle = self.window().windowHandle()
        if handle and not handle.isExposed():
            return self.COVERED
        return self.FRAME if self.isActiveWindow() or self.phase in BUSY else self.CALM

    def step(self):
        pace = self.pace()
        if pace != self.timer.interval():
            self.timer.setInterval(pace)
        if pace == self.COVERED:
            return
        dt = pace / 1000
        shown = 0.0 if self.phase in GLOW else 1.0
        target = (2.4 if self.phase in BUSY else 1.0) * shown
        self.flow += (target - self.flow) * (0.12 if target else 0.05)
        self.ribbons += (shown - self.ribbons) * 0.2
        self.mix = min(1.0, self.mix + dt * 4)
        self.time += self.flow * dt
        if self.flow > 0.5 and not self.built:
            self.sky("recording")  # ready before the first press
        fading = self.phase != "recording" and self.levels
        if fading:
            # The last phrase settles instead of vanishing.
            for i, level in enumerate(self.levels):
                self.levels[i] = level * 0.82
            if max(self.levels) < 0.03:
                self.levels.clear()
        if not target and self.flow < 0.02 and self.mix >= 1 and not fading and self.ribbons < 0.01:
            # Recording and errors have no ribbons.
            self.flow = self.ribbons = 0.0
            self.timer.stop()
        if self.mix < 1:
            self.update()
        else:
            self.update_sides()

    def event(self, event):
        if event.type() == QEvent.WindowActivate and self.timer.isActive():
            self.timer.start(self.FRAME)
        return super().event(event)

    def showEvent(self, event):
        super().showEvent(event)
        self.wake()

    def hideEvent(self, event):
        super().hideEvent(event)
        self.timer.stop()
        if self.window().isHidden():
            # In the tray for hours. Another page of the same window is only a short break.
            self.sheets.clear()
            self.canvas = QPixmap()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.place()

    def place(self):
        """Keep the result badge in the corner, or on the axis when the scene is one line."""
        if self.corner:
            self.corner.adjustSize()
            y = 14 if self.centered else (self.height() - self.corner.height()) // 2
            self.corner.move(self.width() - self.corner.width() - 14, y)

    def axis(self):
        c = QRectF(self.record.geometry()).center()
        if self.centered:
            return c.x(), c.y()
        return self.words.geometry().right() + 12.0, self.height() / 2

    def sky(self, mood):
        """A cached backdrop for each mood."""
        x, cy = self.axis()
        w, h, scale = self.width(), self.height(), self.devicePixelRatioF()
        key = (w, h, scale, self.centered, round(cy))
        if key != self.skies.get("key"):
            self.skies = {"key": key}
        if mood in self.skies:
            return self.skies[mood]
        bg = self.skies[mood] = QPixmap(self.size() * scale)
        bg.setDevicePixelRatio(scale)
        bg.fill(Qt.transparent)
        p = QPainter(bg)
        p.setRenderHint(QPainter.Antialiasing)
        r = QPainterPath()
        r.addRoundedRect(QRectF(0, 0, w, h + 22), 11, 11)
        p.setClipPath(r)
        base = QLinearGradient(0, 0, w, h)
        for t, hexcode in ((0, "#171e48"), (0.42, "#1d1949"), (0.65, "#241c52"), (1, "#301c4e")):
            base.setColorAt(t, QColor(hexcode))
        p.fillRect(self.rect(), base)
        middle = w / 2 if self.centered else QRectF(self.record.geometry()).center().x()
        halo(p, w * 0.12, cy - 5, w * 0.29, "#2563eb", 99)
        halo(p, w * 0.87, cy - 17, w * 0.27, "#a136ec", 82)
        halo(p, middle, cy, w * 0.37, GLOW.get(mood, "#7356ff"), 70 if mood == "error" else 100)
        halo(p, middle, h + 74, 155, "#120e38", 135)
        dots = random.Random(18)
        for _ in range(round(w * 0.17)):
            x, y = dots.uniform(0, w), dots.uniform(0, h)
            radius, light = dots.uniform(0.38, 1.08), dots.randint(35, 145)
            if self.centered and abs(x - w / 2) < 117:
                continue
            p.setBrush(QColor(210, 205, 255, light))
            p.drawEllipse(QPointF(x, y), radius, radius)
        p.end()
        return bg

    def sheet(self, layer, part):
        """One layer of contours, drawn a fraction of a pixel lower for smooth slow movement."""
        x, cy = self.axis()
        w, scale = self.width(), self.devicePixelRatioF()
        key = (w, self.height(), scale, self.centered, round(x), round(cy))
        if key != self.sheets.get("key"):
            self.sheets = {"key": key}
        if (layer, part) in self.sheets:
            return self.sheets[layer, part]
        if part:
            # One extra copy per frame, so neither the start nor a resize causes a hitch.
            if self.built:
                return self.sheet(layer, 0)
            self.built = True
        height = math.ceil(2 * self.half() * scale)
        px = self.sheets[layer, part] = QPixmap(math.ceil(w * scale), height)
        px.fill(Qt.transparent)
        p = QPainter(px)
        p.setRenderHint(QPainter.Antialiasing)
        p.scale(scale, scale)
        reach = w / 2 if self.centered else w - x
        for side in (-1, 1) if self.centered else (1,):
            ink = QLinearGradient(0, 0, 445, 0)
            for at, c in zip((0, 0.24, 0.55, 0.81, 1), RIBBONS[side]):
                ink.setColorAt(at, QColor(c))
            p.save()
            p.translate(x, self.half() + part / self.parts(scale) / scale)
            p.scale(side * reach / 440, self.stretch())
            for path, opacity, width, owner in ribbon(side):
                if owner == layer:
                    p.setOpacity(opacity)
                    p.setPen(QPen(ink, width))
                    p.drawPath(path)
            p.restore()
        p.end()
        return px

    @staticmethod
    def parts(scale):
        """Copies per pixel. A dense screen needs fewer to look smooth."""
        return 2 if scale >= 1.5 else 3

    def stretch(self):
        return min(1.35, self.axis()[1] / 73)

    def half(self):
        """Half the height of the ribbon band."""
        return 62 * self.stretch() + 4

    def draw_ribbons(self, p):
        scale = self.devicePixelRatioF()
        middle = self.compose(scale)
        size = self.canvas.size()
        p.setOpacity(self.ribbons)
        top = round((self.axis()[1] - self.half()) * scale - middle) / scale
        p.drawPixmap(QRectF(0, top, size.width() / scale, size.height() / scale), self.canvas, QRectF(self.canvas.rect()))
        p.setOpacity(1)

    def compose(self, scale):
        """Shift the strips into one picture. Drawing them in the window would clip each one."""
        x = self.axis()[0]
        step = max(2, round(self.STRIP * scale))
        count = self.parts(scale)
        self.built = False
        sheets = [[self.sheet(layer, part) for part in range(count)] for layer in range(LAYERS)]
        first = sheets[0][0]
        size = QSize(first.width(), first.height() + 2 * math.ceil(self.SWING * 1.35 * scale))
        middle = (size.height() - first.height()) / 2
        # The button repaints this widget too. The picture changes only with time.
        key = self.time, self.sheets["key"], len(self.sheets)
        if key == self.composed and self.canvas.size() == size:
            return middle
        if self.canvas.size() != size:
            self.canvas = QPixmap(size)
        self.canvas.fill(Qt.transparent)
        swing = self.SWING * self.stretch() * scale
        now, sin, high = self.time, math.sin, first.height()
        layers = [(n * 0.4 + now * 1.25, n * 0.8 + now * 0.8, sheets[n]) for n in range(LAYERS)]
        self.composed = key
        painter = QPainter(self.canvas)
        draw = painter.drawPixmap
        for start in range(0 if self.centered else max(0, int(x * scale)), size.width(), step):
            away = (start + step / 2) / scale - x
            # Still at the button, free at the edges. The wave travels outwards.
            t = min(1.0, abs(away) / 240)
            power = swing * t * t * (3 - 2 * t)
            place = abs(away) / 88 + (1.3 if away < 0 else 0)
            for slow, fast, parts in layers:
                y = middle + power * (0.65 * sin(place - slow) + 0.35 * sin(place * 0.55 + fast))
                whole = int(y)
                draw(start, whole, parts[int((y - whole) * count)], start, 0, step, high)
        painter.end()
        return middle

    def paintEvent(self, event):
        p = QPainter(self)
        if self.mix < 1:
            p.drawPixmap(0, 0, self.sky(self.last_mood))
            p.setOpacity(self.mix)
        p.drawPixmap(0, 0, self.sky(self.mood))
        p.setOpacity(1)
        if self.ribbons > 0.01:
            self.draw_ribbons(p)
        if self.levels:
            self.draw_levels(p)
        p.end()

    def draw_levels(self, p):
        """Newest sound next to the button. Bars are drawn off the window, where nothing clips them."""
        x, cy = self.axis()
        gap = self.record.width() / 2 + 8 if self.centered else 6
        reach = (self.width() / 2 if self.centered else self.width() - x) - gap - 10
        count = max(1, int(reach / self.STEP))
        peak = min(cy - 6, 48)
        width, scale = count * self.STEP, self.devicePixelRatioF()
        strip = QPixmap(math.ceil(width * scale), math.ceil((peak * 2 + 6) * scale))
        strip.setDevicePixelRatio(scale)
        strip.fill(Qt.transparent)
        q = QPainter(strip)
        q.setRenderHint(QPainter.Antialiasing)
        middle = peak + 3
        for i, level in zip(range(count), reversed(self.levels)):
            c = QColor("#ff8faa" if i < count * 0.38 else "#cdbaff")
            c.setAlphaF(1 - 0.75 * i / count)
            q.setPen(QPen(c, 3.2, Qt.SolidLine, Qt.RoundCap))
            size = max(1, level * peak)
            at = self.STEP * i + 2
            q.drawLine(QPointF(at, middle - size), QPointF(at, middle + size))
        q.end()
        p.drawPixmap(QPointF(x + gap - 2, cy - middle), strip)
        if self.centered:
            # The left side is a mirror image.
            p.save()
            p.translate(x - gap + 2, cy - middle)
            p.scale(-1, 1)
            p.drawPixmap(0, 0, strip)
            p.restore()


class RecordButton(QPushButton):
    """One round control. Shape, colour and icon tell the phase; a ring shows work in progress."""

    def __init__(self, fn):
        super().__init__()
        self.setObjectName("recorder")
        self.setCursor(Qt.PointingHandCursor)
        self.setAttribute(Qt.WA_Hover)
        self.clicked.connect(fn)
        self.phase = "loading"
        self.level = 0
        self.ring = False
        self.angle = 0
        self.hover = 0.0
        self.set_size(116)
        self.morph = self.animation(1.0)
        self.morph.valueChanged.connect(lambda _: self.update())
        self.swell = self.animation(1.0)
        self.swell.valueChanged.connect(self.set_hover)
        # Runs only while the engine is busy and the button is on screen.
        self.spinner = QTimer(self)
        self.spinner.setInterval(33)
        self.spinner.timeout.connect(self.spin)

    def animation(self, end):
        a = QVariantAnimation(self)
        a.setDuration(MOTION)
        a.setStartValue(0.0)
        a.setEndValue(end)
        return a

    def set_size(self, side):
        self.setFixedSize(side, side)

    def set_hover(self, value):
        self.hover = value
        self.update()

    def set_phase(self, phase):
        changed = (phase == "recording") != (self.phase == "recording")
        self.phase = phase
        self.level = 0
        self.morph.stop()
        if changed and self.isVisible():
            self.morph.start()
        self.sync()
        self.update()

    def sync(self):
        if self.phase in BUSY and self.isVisible():
            self.spinner.start()
        else:
            self.spinner.stop()

    def showEvent(self, event):
        super().showEvent(event)
        self.sync()

    def hideEvent(self, event):
        super().hideEvent(event)
        self.sync()

    def event(self, event):
        if event.type() in (QEvent.HoverEnter, QEvent.HoverLeave):
            self.swell.stop()
            self.swell.setStartValue(self.hover)
            self.swell.setEndValue(1.0 if event.type() == QEvent.HoverEnter else 0.0)
            self.swell.start()
        return super().event(event)

    def spin(self):
        self.angle = (self.angle + 9) % 360
        self.update()

    def tick(self, level):
        self.level += (min(1, level**0.55 * 1.55) - self.level) * 0.5
        self.update()

    def focusInEvent(self, event):
        self.ring = event.reason() in KEYBOARD
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self.ring = False
        super().focusOutEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        side = self.width()
        p.scale(side / 116, side / 116)
        center = QPointF(58, 58)
        recording, busy = self.phase == "recording", self.phase in BUSY
        hover = self.hover if self.isEnabled() else 0
        t = self.morph.currentValue() if self.morph.state() == self.morph.State.Running else 1.0
        # Two glass rings breathe with the voice.
        for radius, alpha, grow in ((52, 22, 5), (47, 42, 4)):
            p.setPen(QPen(QColor(255, 255, 255, round(48 + 40 * hover)), 1))
            p.setBrush(QColor(245, 233, 255, round(alpha + 15 * hover + 40 * self.level)))
            r = radius + grow * self.level
            p.drawEllipse(center, r, r)
        if busy:
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#ffffff"), 3.5, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(QRectF(8, 8, 100, 100), -self.angle * 16, 90 * 16)
        elif self.ring:
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(Qt.white, 3))
            p.drawEllipse(center, 55, 55)
        radius = 38 if self.isDown() else 41 + 2 * hover
        g = QLinearGradient(48, 18, 78, 99)
        calm = ("#ffd9a0", "#ffc46b", "#f0a03c") if self.phase == "error" else ("#ffffff", "#f8f6ff", "#d5caff")
        hot = ("#ffb099", "#ff466d", "#e3275e")
        warm = t if recording else 1 - t if self.phase not in ("error",) else 0
        for i, (a, b) in enumerate(zip(calm, hot)):
            g.setColorAt(i / 2, blend(a, b, warm))
        p.setOpacity(0.82 if busy else 1)
        p.setPen(QPen(QColor(255, 255, 255, 195), 1.2))
        p.setBrush(g)
        p.drawEllipse(center, radius, radius)
        p.setOpacity(1)
        if recording:
            size = 34 - 10 * t
            p.setPen(Qt.NoPen)
            p.setBrush(Qt.white)
            p.drawRoundedRect(QRectF(58 - size / 2, 58 - size / 2, size, size), 6, 6)
        else:
            glyph = "voice" if busy else "refresh" if self.phase == "error" else "mic"
            icon(glyph, "#5a3404" if self.phase == "error" else "#5935cf", 40).paint(p, 38, 38, 40, 40)
        p.end()


class Transcript(QPlainTextEdit):
    """The editor stays editable under the empty-state hint and shortcuts."""

    def __init__(self):
        super().__init__()
        self.paste_btn = button(" Вставить текст", None, "pasteText", "action", ACCENT)
        self.example = button(" Пример", None, "spark", "action", ACCENT)
        for b in (self.paste_btn, self.example):
            b.setParent(self.viewport())
            b.setFocusPolicy(Qt.StrongFocus)
        self.example.setToolTip("Открыть пример для проверки словаря")
        self.paste_btn.setToolTip("Вставить текст из буфера обмена")

    def layout_actions(self):
        if not hasattr(self, "paste_btn"):
            return
        h, w = self.viewport().height(), self.viewport().width()
        visible = self.document().isEmpty() and not self.isReadOnly() and not self.hasFocus() and h >= 104
        sizes = [b.sizeHint() for b in (self.paste_btn, self.example)]
        x = (w - sum(s.width() for s in sizes) - 8) // 2
        for b, size in zip((self.paste_btn, self.example), sizes):
            b.setGeometry(x, h // 2 + 14, size.width(), size.height())
            b.setVisible(visible)
            x += size.width() + 8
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
        w, h = self.viewport().width(), self.viewport().height()
        y = h // 2 - (46 if h >= 104 else 22)
        font = p.font()
        font.setPixelSize(16)
        font.setWeight(font.Weight.DemiBold)
        p.setFont(font)
        p.setPen(QColor(tone("text")))
        p.drawText(0, y, w, 24, Qt.AlignCenter, "Здесь появится текст")
        if h > 48:
            font.setWeight(font.Weight.Normal)
            font.setPixelSize(13)
            p.setFont(font)
            p.setPen(QColor(tone("dim")))
            hint = "Начните запись или перетащите аудиофайл в окно"
            p.drawText(0, y + 25, w, 20, Qt.AlignCenter, p.fontMetrics().elidedText(hint, Qt.ElideRight, w))
        p.end()
