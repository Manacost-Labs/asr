"""Small visual primitives shared by the recorder, library and floating meter."""

import math
from collections import deque
from functools import lru_cache

from PySide6.QtCore import (
    QAbstractTableModel,
    QEasingCurve,
    QModelIndex,
    QPointF,
    QRectF,
    QSize,
    Qt,
    QVariantAnimation,
)
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

# Icons use semantic colours, resolved when a theme is applied.
ACCENT = "accent"
DIM = "dim"
TEXT = "text"
DARK = False
PALETTES = [
    dict(
        bg="#f4f5fb",
        surface="#ffffff",
        rail="#ffffff",
        stroke="#e1e4f0",
        line="#ebecf2",
        text="#1d203b",
        dim="#565d79",
        soft="#686f8b",
        accent="#603ee0",
        tint="#eeeaff",
        hover="#f2f3f9",
        field="#fafafd",
        off="#c3c6d3",
        ok="#117d60",
        okbg="#e2f8ee",
        red="#bd304e",
        redbg="#ffeaef",
        warn="#a35212",
        shadow="#dee0ef",
    ),
    dict(
        bg="#10121e",
        surface="#1a1d30",
        rail="#151727",
        stroke="#303550",
        line="#303247",
        text="#f4f3fc",
        dim="#b8bcd1",
        soft="#a1a6c1",
        accent="#b7a4ff",
        tint="#332c59",
        hover="#282a3e",
        field="#141623",
        off="#5b607e",
        ok="#7ce7ba",
        okbg="#15372f",
        red="#ff9aac",
        redbg="#482534",
        warn="#ffc488",
        shadow="#10121e",
    ),
]


def tone(key):
    return PALETTES[DARK].get(key, key)


PATHS = {
    "expand": "M9 4H4v5M15 4h5v5M20 15v5h-5M4 15v5h5",
    "shrink": "M4 9h5V4M15 4v5h5M20 15h-5v5M9 20v-5H4",
    "pasteText": "M9 5H6a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2h-3M9 3h6v4H9zM8 12h8M8 16h5",
    "timer": "M21 13a9 9 0 1 0-18 0 9 9 0 1 0 18 0M12 8v5l3 2M9 2h6",
    "arrow": "M4 12h16M14 6l6 6-6 6",
    "folder": "M3 8V5a1 1 0 0 1 1-1h5l3 3h8a1 1 0 0 1 1 1v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2zM3 10h18",
    "spark": "M10 4C11 10 12 11 18 12C12 13 11 14 10 21C9 14 8 13 2 12C8 11 9 10 10 4ZM19 2V8M16 5H22M19 17V21M17 19H21",
    "previous": "M15 6L9 12L15 18",
    "following": "M9 6L15 12L9 18",
    "dismiss": "M6 6L18 18M6 18L18 6",
    "voice": "M3 10v4m4-8v12m5-15v18m5-14v10m4-7v4",
    "mic": "M9 5a3 3 0 0 1 6 0v7a3 3 0 0 1-6 0z M5 10v2a7 7 0 0 0 14 0v-2 M12 19v3 M9 22h6",
    "history": "M3 11a9 9 0 1 1 2 7M3 5v6h6M12 7v5l4 2",
    "cards": "M10 5h10a1 1 0 0 1 1 1v14H10zM7 17l-4-1L6 2l10 2M15.5 9l2.5 3.5-2.5 3.5-2.5-3.5z",
    "book": "M4 19V6a3 3 0 0 1 3-3h13v18H6a2 2 0 0 1 0-4h14M9 8h6M9 12h4",
    "settings": "M3 6h4m4 0h10M3 18h10m4 0h4M3 12h12m4 0h2M7 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0M15 12a2 2 0 1 0 4 0 2 2 0 1 0-4 0M13 18a2 2 0 1 0 4 0 2 2 0 1 0-4 0",
    "copy": "M9 9h11v12H9zM5 15H3V3h12v2",
    "trash": "M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7",
    "export": "M12 3v12m-5-5 5 5 5-5M4 15v6h16v-6",
    "paste": "M8 5H5v16h14V5h-3M8 3h8v4H8zM9 12h6M9 16h4",
    "key": "M2 5h20v14H2zM6 9h.2M10 9h.2M14 9h.2M18 9h.2M6 12h.2M10 12h.2M14 12h.2M18 12h.2M8 15h8",
    "check": "M4 12l5 5L20 6",
    "close": "M6 6l12 12M6 18 18 6",
    "plus": "M5 12h14M12 5v14",
    "stop": "M6 6h12v12H6z",
    "refresh": "M4 11a8 8 0 0 1 14-4l2 3M20 5v5h-5M20 13a8 8 0 0 1-14 4l-2-3M4 19v-5h5",
    "local": "M12 2l8 3v6q0 7-8 11-8-4-8-11V5zM8 12l3 3 5-6",
    "text": "M5 3h10l4 4v14H5zM9 11h6M9 15h5",
    "star": "M12 3l2.8 5.7L21 10l-4.5 4.4 1 6.1-5.5-3-5.5 3 1-6.1L3 10l6.2-1.3z",
}


PATHS["hide"] = "M5 8l7 7 7-7"
PATHS["learn"] = "M5 4h14v16H5zM8 9h8M8 13h3M14 15l2 2 4-5"
PATHS["file"] = "M5 3h9l5 5v13H5zM14 3v6h5M8 14v2m4-4v6m4-4v2"
PATHS["compare"] = "M3 5h7v14H3zM14 5h7v14h-7z"
PATHS["cpu"] = "M5 5h14v14H5zM9 9h6v6H9zM9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"
PATHS["play"] = "M6 4l13 8L6 20z"
PATHS.update(
    {
        "moon": "M20 14A9 9 0 0 1 10 3a9 9 0 1 0 10 11z",
        "sun": "M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1 1M18 18l1 1M5 19l1-1M18 6l1-1M17 12a5 5 0 1 1-10 0a5 5 0 1 1 10 0z",
        "panel": "M4 4h16q2 0 2 2v12q0 2-2 2H4q-2 0-2-2V6q0-2 2-2M11 11h8v6h-8z",
        "upload": "M5 17v2q0 2 2 2h10q2 0 2-2v-2M12 15V3m-5 5 5-5 5 5",
        "undo": "M8 5L3 10l5 5M3 10h11a6 6 0 0 1 6 6v2",
        "redo": "M16 5l5 5-5 5m5-5H10a6 6 0 0 0-6 6v2",
        "sliders": "M3 8h4m4 0h10M3 16h10m4 0h4M7 8a2 2 0 1 0 4 0a2 2 0 1 0-4 0M13 16a2 2 0 1 0 4 0a2 2 0 1 0-4 0",
        "type": "M2 19L8 4l6 15M4 14h8M15 12q5-4 6 0v7m0-5q-7-1-6 3t6 0",
        "doc": "M5 3h10l4 4v14H5zM14 3v5h5M9 12h6M9 16h4",
        "search": "M16 16l5 5M18 10a8 8 0 1 1-16 0a8 8 0 1 1 16 0",
        "dots": "M5 12h.2M12 12h.2M19 12h.2",
        "gear": "M10 3l.5-1h3l.5 2 2 .8 2-1 2.2 2.2-1 2 .8 2 2 .5v3l-2 .5-.8 2 1 2-2.2 2.2-2-1-2 .8-.5 2h-3l-.5-2-2-.8-2 1L3.8 18l1-2-.8-2-2-.5v-3l2-.5.8-2-1-2L6 3.8l2 1 2-.8zM15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0",
    }
)


def icon(kind, color=DIM, size=20):
    return svg_icon(kind, tone(color), size)


@lru_cache(maxsize=180)
def svg_icon(kind, color, size):
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        f'<path d="{PATHS[kind]}" stroke="{color}" stroke-width="1.8" fill="none" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )
    px = QPixmap(size * 2, size * 2)
    px.fill(Qt.transparent)
    p = QPainter(px)
    QSvgRenderer(svg.encode()).render(p)
    p.end()
    px.setDevicePixelRatio(2)
    result = QIcon(px)
    # Native grey-out can produce white-on-white icons with a custom palette.
    if color == "#ffffff":
        result.addPixmap(svg_icon(kind, tone("soft"), size).pixmap(size, size), QIcon.Disabled)
    return result


def mark(size):
    px = QPixmap(size, size)
    px.fill(Qt.transparent)
    p = QPainter(px)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(size / 48, size / 48)
    grad = QLinearGradient(0, 0, 44, 48)
    grad.setColorAt(0, QColor("#977aff"))
    grad.setColorAt(1, QColor("#5836dd"))
    p.setBrush(grad)
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(QRectF(1, 1, 46, 46), 14, 14)
    p.setPen(QPen(QColor("#ffffff"), 3.6, Qt.SolidLine, Qt.RoundCap))
    for j, h in enumerate((4, 10, 6, 12, 4)):
        x = 11 + j * 6.5
        p.drawLine(QPointF(x, 24 - h), QPointF(x, 24 + h))
    p.end()
    return px


def box(widget=None, horizontal=False, margin=0, gap=10):
    layout = (QHBoxLayout if horizontal else QVBoxLayout)(widget)
    layout.setContentsMargins(margin, margin, margin, margin)
    layout.setSpacing(gap)
    return layout


def panel(name="panel"):
    v = QFrame()
    v.setObjectName(name)
    return v


def label(text="", name="body"):
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(name)
    return w


def button(text, fn, glyph=None, name="action", color=TEXT):
    b = QPushButton(text)
    b.setObjectName(name)
    b.setCursor(Qt.PointingHandCursor)
    if glyph:
        b.glyph = glyph
        b.glyph_color = "#ffffff" if name in ("primary", "go") else color
        b.setIcon(icon(glyph, b.glyph_color))
        b.setIconSize(QSize(18, 18))
    if fn is not None:
        b.clicked.connect(fn)
    return b


class Switch(QCheckBox):
    def __init__(self, value=False):
        super().__init__()
        self.setFixedSize(36, 22)
        self.setChecked(value)
        self.setCursor(Qt.PointingHandCursor)

        self.slide = QVariantAnimation(self)
        self.slide.setDuration(125)
        self.slide.setEasingCurve(QEasingCurve.OutCubic)
        self.slide.valueChanged.connect(lambda _: self.update())
        self.toggled.connect(self.move_handle)

    def handle_x(self):
        if self.slide.state() == self.slide.State.Running:
            return self.slide.currentValue()
        return 18 if self.isChecked() else 4

    def move_handle(self, on):
        start = self.handle_x() if self.slide.state() == self.slide.State.Running else (4 if on else 18)
        self.slide.stop()
        if self.isVisible():
            self.slide.setStartValue(start)
            self.slide.setEndValue(18 if on else 4)
            self.slide.start()

    def hitButton(self, pos):
        return self.rect().contains(pos)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if not self.isEnabled():
            p.setOpacity(0.63)
        p.setPen(QColor(tone(TEXT)) if self.hasFocus() else Qt.NoPen)
        p.setBrush(
            QColor(("#7453f4" if self.isEnabled() else "#9d8bd9") if self.isChecked() else tone("off"))
        )
        p.drawRoundedRect(1, 1, 34, 20, 10, 10)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(self.handle_x(), 4, 14, 14)
        p.end()


class SearchBox(QLineEdit):
    def __init__(self):
        super().__init__()
        self.search_icon = self.addAction(icon("search", DIM), QLineEdit.LeadingPosition)
        self.setClearButtonEnabled(True)


class Combo(QComboBox):
    glyph = None

    def symbol(self, name):
        self.glyph = name
        if name != "spark":
            self.setFixedHeight(50)
        self.setObjectName("choice")
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(2)

    def paintEvent(self, event):
        if not self.glyph:
            super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if self.glyph:
            if self.glyph == "spark":
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(tone("tint" if self.currentIndex() != 2 else "line")))
                p.drawRoundedRect(self.rect(), 10, 10)
            if self.isEnabled() and (self.underMouse() or self.hasFocus()):
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(tone("hover")))
                p.drawRoundedRect(self.rect(), 9, 9)
            icon(self.glyph, ACCENT if self.isEnabled() else DIM).paint(
                p, 8, (self.height() - 18) // 2, 18, 18
            )
            p.setPen(
                QColor(
                    tone(
                        (ACCENT if self.glyph == "spark" and self.currentIndex() != 2 else TEXT)
                        if self.isEnabled()
                        else DIM
                    )
                )
            )
            available = self.width() - 59
            text = self.currentText()
            if self.fontMetrics().horizontalAdvance(text) > available:
                text = {"Системный микрофон": "По умолчанию", "Весь Hearthstone": "Hearthstone"}.get(
                    text, text
                )
            shown = self.fontMetrics().elidedText(text, Qt.ElideRight, max(1, available))
            top = 0
            if self.glyph != "spark":
                p.save()
                font = self.font()
                font.setPixelSize(12)
                p.setFont(font)
                p.setPen(QColor(tone(DIM)))
                p.drawText(34, 5, available, 17, Qt.AlignLeft | Qt.AlignVCenter, self.accessibleName())
                p.restore()
                top = 15
            p.drawText(34, top, available, self.height() - top, Qt.AlignLeft | Qt.AlignVCenter, shown)
        p.setPen(QPen(QColor(tone(DIM)), 1.6))
        x, y = self.width() - 18, self.height() // 2
        p.drawLine(x - 4, y - 2, x, y + 2)
        p.drawLine(x, y + 2, x + 4, y - 2)
        p.end()


class Wave(QWidget):
    def __init__(self, small=False):
        super().__init__()
        self.small = small
        self.levels = deque(maxlen=150)
        self.live = False
        self.setMinimumHeight(28 if small else 70)

    def tick(self, active, level):
        if not active and not self.live:
            return
        self.live = active
        if active:
            self.levels.append(min(1, level**0.6 * 1.6))
        else:
            self.levels.clear()
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        grad = QLinearGradient(0, 0, w, 0)
        for t, c in ((0, "#7951ec"), (0.5, "#ad70f7"), (1, "#5c82ee")):
            grad.setColorAt(t, QColor(c))
        width = 2.5 if self.small else 3.8
        pen = QPen(grad, width, Qt.SolidLine, Qt.RoundCap)
        p.setPen(pen)
        n = max(2, int(w / (5 if self.small else 7)))
        for i in range(n):
            x = i / (n - 1)
            if self.live:
                amp = self.levels[-(n - i)] if n - i <= len(self.levels) else 0
            else:
                amp = sum(
                    a * math.exp(-(((x - b) / c) ** 2))
                    for a, b, c in (
                        (0.34, 0.16, 0.054),
                        (0.86, 0.30, 0.066),
                        (0.4, 0.42, 0.04),
                        (0.5, 0.56, 0.05),
                        (0.94, 0.69, 0.07),
                        (0.3, 0.84, 0.04),
                    )
                )
                amp *= 0.62 + 0.24 * math.sin(48 * x) + 0.14 * math.cos(164 * x)
            xx = 3 + (w - 6) * x
            y = max(0.15, amp * (h / 2 - 3))
            p.drawLine(QPointF(xx, h / 2 - y), QPointF(xx, h / 2 + y))
        p.end()


class Table(QAbstractTableModel):
    def __init__(self, columns):
        super().__init__()
        self.columns = columns
        self.items = []

    def replace(self, items):
        self.beginResetModel()
        self.items = items
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.items)

    def columnCount(self, parent=QModelIndex()):
        return len(self.columns)

    def data(self, index, role=Qt.DisplayRole):
        if index.isValid() and role in (Qt.DisplayRole, Qt.ToolTipRole):
            return self.items[index.row()][index.column()]

    def headerData(self, section, orientation, role):
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return self.columns[section]


STYLE = """
QWidget { color:@text; font-size:14px; }
QMainWindow, QWidget#bodyRoot, QStackedWidget, QDialog#review, QScrollArea {background:@bg;}
QFrame#rail {background:@rail; border-right:1px solid @stroke;}
QFrame#panel, QFrame#record {background:@surface;border:1px solid @stroke;border-radius:18px;}
QFrame#suggestion {background:@field;border:1px solid @line;border-radius:11px;}
QLabel#fraction, QLabel#category {color:@dim;font-size:12px;font-weight:600;}
QLabel#category {background:@tint;color:@accent;border-radius:6px;padding:4px 8px;}
QLabel#personalTag {background:@okbg;color:@ok;border-radius:6px;padding:4px 8px;font-size:12px;font-weight:600;}
QLabel#oldPhrase {color:@dim;font-size:14px;}
QLabel#newPhrase {color:@accent;font-size:14px;font-weight:600;}
QPushButton#step, QPushButton#decide {background:transparent;border:0;border-radius:7px;padding:2px;}
QPushButton#decide {color:@accent;background:@tint;padding:7px 12px;font-size:13px;font-weight:600;}
QPushButton#step:hover, QPushButton#step:focus {background:@tint;}
QPushButton#decide:hover, QPushButton#decide:focus {background:@accent;color:@surface;}
QFrame#record {background:@tint;}
QFrame#bubble {background:@surface;border:1px solid @stroke;border-radius:19px;}
QFrame#divider {background:@line; min-height:1px;max-height:1px;}
QFrame#vertical {background:@stroke; min-width:1px; max-width:1px;min-height:22px;max-height:22px;}
QLabel {background:transparent;}
QLabel#title {font-size:28px;font-weight:700;letter-spacing:-.7px;}
QLabel#logo {font-size:20px;font-weight:700;letter-spacing:-.5px;}
QLabel#sub {font-size:16px;font-weight:600;}
QLabel#clock {font-size:19px;font-weight:600;letter-spacing:1px;}
QLabel#dim { color:@dim;font-size:13px;}
QLabel#muted { color:@soft;font-size:12px;}
QLabel#caption {color:@soft;font-size:10px;font-weight:600;letter-spacing:1px;}
QLabel#mint {color:@accent;font-size:13px;font-weight:600;}
QLabel#pill, QLabel#live {color:@ok;background:@okbg;border-radius:12px;padding:5px 11px;font-size:12px;font-weight:600;}
QLabel#live {color:@red;background:@redbg;}
QLabel#warning {color:@warn;font-size:13px;}
QPushButton#keycap {background:@surface;border:1px solid @stroke;border-bottom:2px solid @stroke;border-radius:6px;color:@dim;padding:3px 8px;font-size:12px;font-weight:600;}
QPushButton, QComboBox {background:@surface;border:1px solid @stroke;border-radius:10px;padding:10px 14px;font-weight:500;}
QPushButton:hover, QComboBox:hover {background:@hover; border-color:@off;}
QPushButton:pressed {background:@tint;}
QPushButton:focus, QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus {border-color:@accent;}
QPushButton#nav {padding:12px 13px;text-align:left;background:transparent;color:@dim;border:none;border-radius:10px;font-size:14px;}
QPushButton#nav:hover, QPushButton#flat:hover {background:@hover;color:@text;}
QPushButton#nav:checked {background:@tint;color:@accent;font-weight:600;}
QPushButton#emptyAction {padding:5px 11px;color:@accent;background:@field;border:1px solid @stroke;font-size:13px;font-weight:600;}
QPushButton#emptyAction:hover,QPushButton#emptyAction:focus {background:@tint;border:1px solid @accent;}
QFrame#deck {border:1px solid @stroke;border-radius:19px;background:@surface;}
QLabel#wordCount {background:@field;color:@dim;border-radius:8px;font-size:12px;padding:4px 8px;}
QFrame#dropTarget {background:@tint;border:2px dashed @accent;border-radius:18px;}
QWidget#studio QLabel {color:white;}
QWidget#studio QLabel#dim {color:#dfdbff;}
QWidget#studio QPushButton#keycap {background:rgba(255,255,255,24);border:1px solid rgba(255,255,255,65);color:#ffffff;border-radius:7px;padding:4px 8px;font-size:12px;}
QWidget#studio QPushButton#keycap:hover,QWidget#studio QPushButton#keycap:focus {background:rgba(255,255,255,52);border:1px solid #d6ceff;}
QWidget#studio QPushButton#flat {color:white;background:rgba(255,255,255,24);}
QWidget#studio QPushButton#flat:hover {background:rgba(255,255,255,53);}
QWidget#studio QProgressBar {background:#494573;border-radius:5px;}
QWidget#studio QProgressBar::chunk {background:#b4a1ff;border-radius:5px;}
QPushButton#flat {border:0;background:transparent;padding:7px 8px;color:@dim;font-size:13px;}
QPushButton#hardware {text-align:left;background:@field;border:1px solid @stroke;color:@text;font-size:13px;padding:10px;}
QPushButton#hardware:hover {background:@tint;}
QPushButton#switchText {background:transparent;border:none;padding:2px 0;color:@dim;font-size:13px;}
QPushButton#switchText:hover {color:@accent;}
QPushButton#keycap:hover {color:@accent;border-color:@accent;}
QPushButton#recorder {border:0;background:transparent;padding:0;}
QPushButton#primary, QPushButton#go, QPushButton#stop {color:#ffffff;background:#6541e6;border:none;font-weight:600;}
QPushButton#go, QPushButton#stop {border-radius:12px;font-size:15px;padding:14px 20px;min-width:139px;}
QPushButton#go:hover,QPushButton#primary:hover {background:#5630d8;}
QPushButton#stop {background:#db365b;}
QPushButton:disabled,QPushButton#primary:disabled,QPushButton#go:disabled,QComboBox:disabled {background:@hover;color:@soft;}
QPushButton#switchText:disabled, QPushButton#flat:disabled, QPushButton#nav:disabled {background:transparent;color:@soft;}
QPushButton#flat:focus {background:@tint;}
QPushButton#nav:focus:!checked {background:@hover;}
QComboBox {padding:8px 31px 8px 12px;min-width:76px;}
QComboBox#choice {padding:10px 30px 10px 36px;background:transparent;border:none;font-size:14px;}
QComboBox#choice:hover, QComboBox#choice:focus {background:@hover;}
QComboBox::drop-down{border:none;width:24px;} QComboBox::down-arrow {image:none;}
QComboBox QAbstractItemView, QMenu {background:@surface;border:1px solid @stroke;selection-background-color:@tint;selection-color:@accent;outline:none;padding:6px;}
QComboBox QAbstractItemView::item {min-height:28px;}
QMenu::item {padding:8px 18px;} QMenu::item:selected {background:@tint;}
QMenu::separator {height:1px;background:@stroke;margin:5px;}
QLineEdit,QPlainTextEdit,QTextBrowser#testReport {background:@surface;border:1px solid @stroke;border-radius:11px;padding:11px;selection-background-color:#7555e8;selection-color:white;}
QPlainTextEdit {font-size:16px;}
QPlainTextEdit#historyPreview {background:@field;border:1px solid @line;border-radius:12px;padding:12px;}
QPlainTextEdit#editor {background:transparent;border:none;padding:4px 1px;font-size:18px;}
QTableView {background:@surface;gridline-color:@line;border:none;selection-background-color:@tint;selection-color:@accent;outline:0;}
QTableView#training::item:selected {color:@text;background:@tint;}
QTableView#training::item:hover:!selected {background:@hover;}
QTableView#training {selection-background-color:@tint;selection-color:@text;}
QTableView::item:hover:!selected {background:@hover;}
QTableView::item {padding-left:6px;border-bottom:1px solid @line;}
QHeaderView::section {background:@field;color:@dim;padding:11px 6px;border:none;font-size:12px;font-weight:600;}
QScrollBar:vertical {background:transparent;width:8px;} QScrollBar::handle:vertical {background:@off;min-height:32px;border-radius:4px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical {background:none;}
QToolTip {color:@text;background:@surface;border:1px solid @stroke;padding:6px;}
QDialog#review QCheckBox {background:@surface;padding:12px;border-radius:8px;spacing:10px;}
QDialog#review QCheckBox::indicator {width:15px;height:15px;border:1px solid @dim;border-radius:5px;}
QDialog#review QCheckBox::indicator:checked {background:@accent;border:3px solid @tint;width:11px;height:11px;}
QProgressBar {background:@off;border:0;border-radius:5px;}
QProgressBar::chunk {background:@accent;border-radius:5px;}
QStackedWidget#transcript {background:transparent;}
"""


def apply_theme(app, dark):
    global DARK
    DARK = dark
    sheet = STYLE
    for name, value in sorted(PALETTES[DARK].items(), key=lambda pair: -len(pair[0])):
        sheet = sheet.replace("@" + name, value)
    app.setStyleSheet(sheet)
    for w in QApplication.allWidgets():
        if isinstance(w, QPushButton) and getattr(w, "glyph", None):
            w.setIcon(icon(w.glyph, w.glyph_color))
        if isinstance(w, SearchBox):
            w.search_icon.setIcon(icon("search", DIM))
        if isinstance(w, (Switch, Combo)):
            w.update()
