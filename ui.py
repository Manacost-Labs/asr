"""Small visual primitives shared by the recorder, library and floating meter."""

import math
from collections import deque
from functools import lru_cache

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

MINT = "#65edc2"
TEXT = "#eef3fb"
DIM = "#9caabd"
RED = "#ff898c"
VIOLET = "#b4a1ff"
PATHS = {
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


@lru_cache(maxsize=100)
def icon(kind, color=DIM, size=20):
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
    return QIcon(px)


def mark(size):
    px = QPixmap(size, size)
    px.fill(Qt.transparent)
    p = QPainter(px)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(size / 48, size / 48)
    grad = QLinearGradient(0, 0, 44, 48)
    grad.setColorAt(0, QColor("#9ffbd0"))
    grad.setColorAt(1, QColor("#36d6bf"))
    p.setBrush(grad)
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(QRectF(1, 1, 46, 46), 14, 14)
    p.setPen(QPen(QColor("#092d2b"), 3.6, Qt.SolidLine, Qt.RoundCap))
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
        b.setIcon(icon(glyph, color))
        b.setIconSize(QSize(18, 18))
    b.clicked.connect(fn)
    return b


class Switch(QCheckBox):
    def __init__(self, value=False):
        super().__init__()
        self.setFixedSize(44, 26)
        self.setChecked(value)
        self.setCursor(Qt.PointingHandCursor)

    def hitButton(self, pos):
        return self.rect().contains(pos)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QColor(TEXT) if self.hasFocus() else Qt.NoPen)
        p.setBrush(QColor(MINT if self.isChecked() else "#394454"))
        p.drawRoundedRect(1, 1, 42, 24, 12, 12)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#112b28" if self.isChecked() else TEXT))
        p.drawEllipse(22 if self.isChecked() else 4, 4, 18, 18)
        p.end()


class Combo(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(DIM), 1.6))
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
        for t, c in ((0, "#29655d"), (0.24, "#63f3bb"), (0.53, "#50d7e7"), (0.78, "#ae94ff"), (1, "#50406d")):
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
QWidget { color: #eef3fb; font-size: 14px; }
QMainWindow, QWidget#bodyRoot, QStackedWidget { background: #10141d; }
QFrame#rail { background:#151b27; border-right:1px solid #252e3d; }
QFrame#panel, QFrame#record { background:#191f2c; border:1px solid #2a3445; border-radius:18px; }
QFrame#record { background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #162d31,stop:0.51 #182633,stop:1 #24223c);border-color:#304053; }
QFrame#bubble { background:#111c29; border:1px solid #416960; border-radius:21px; }
QLabel {background:transparent;}
QLabel#title {font-size:27px;font-weight:700;letter-spacing:-.7px;}
QLabel#logo {font-size:18px;font-weight:700;}
QLabel#brand {color:#72e8c1;font-size:11px;letter-spacing:1.9px;font-weight:700;}
QLabel#sub {font-size:16px;font-weight:600;}
QLabel#clock {font-size:33px;font-weight:600;letter-spacing:1px;}
QLabel#dim { color:#a5b2c7;font-size:13px;}
QLabel#muted { color:#93a3ba;font-size:12px;}
QLabel#caption {color:#8495ad;font-size:11px;font-weight:600;letter-spacing:1.1px;}
QLabel#mint {color:#65edc2;font-size:13px;font-weight:600;}
QLabel#pill {color:#6beabe;background:#18312e;border-radius:12px;padding:5px 11px;font-size:12px;font-weight:600;}
QLabel#warning {color:#ffb990;font-size:13px;}
QLabel#keycap {background:#232e3c;border:1px solid #344357;border-radius:6px;color:#d9e3f2;padding:4px 8px;font-size:12px;}
QPushButton, QComboBox {background:#263043;border:1px solid #354258; border-radius:9px;padding:9px 14px;font-weight:500;}
QPushButton:hover, QComboBox:hover {background:#324056;}
QPushButton:pressed {background:#374862;}
QPushButton#nav {padding:12px 13px;text-align:left;background:transparent;color:#aab8cd;border:none;border-radius:10px;}
QPushButton#nav:hover, QPushButton#flat:hover {background:#242e3e;color:white;}
QPushButton#nav:checked {background:#1b3839;color:#78f3cd;font-weight:600;}
QPushButton#flat {border:0;background:transparent;padding:7px 9px;color:#b1bfd4;}
QPushButton#primary, QPushButton#go {color:#0a2b27; background:#67edc3;border:none;font-weight:600;}
QPushButton#go, QPushButton#stop {border-radius:21px; font-size:15px; padding:13px 27px;min-width:139px;}
QPushButton#go:hover,QPushButton#primary:hover {background:#9df7d8;}
QPushButton#stop {background:#ff9899;color:#371015;border:none;}
QPushButton:disabled,QPushButton#go:disabled,QComboBox:disabled {background:#273142;color:#7a8aa0;}
QComboBox {padding:8px 32px 8px 12px;min-width:110px;}
QComboBox::drop-down{border:none;width:24px;} QComboBox::down-arrow {image:none;}
QComboBox QAbstractItemView,QMenu { background:#222d3e; border:1px solid #38445b; selection-background-color:#285052; padding:5px; }
QMenu::item {padding:8px 18px;} QMenu::item:selected {background:#2b4850;}
QLineEdit,QPlainTextEdit {background:#141a26;border:1px solid #303c50;border-radius:10px;padding:10px;selection-background-color:#24665d;}
QPlainTextEdit {font-size:16px;}
QPlainTextEdit#editor {background:transparent;border:none;padding:1px;font-size:17px;}
QLineEdit:focus,QPlainTextEdit:focus{border-color:#4bcaa6;}
QTableView {background:#191f2c;gridline-color:#283140;border:none;selection-background-color:#214344;selection-color:#acffe0;outline:0;}
QTableView::item {padding-left:6px;border-bottom:1px solid #283140;}
QHeaderView::section {background:#202939;color:#aab8cd;padding:10px 6px;border:none;font-size:12px;font-weight:600;}
QScrollBar:vertical {background:transparent;width:8px;} QScrollBar::handle:vertical {background:#39465b;min-height:32px;border-radius:4px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical {background:none;}
QToolTip {color:white;background:#202b3a;border:1px solid #38445b;padding:5px;}
"""

PATHS["hide"] = "M5 8l7 7 7-7"
PATHS["learn"] = "M5 4h14v16H5zM8 9h8M8 13h3M14 15l2 2 4-5"
STYLE += """
QDialog#review {background:#10141d;}
QDialog#review QCheckBox {background:#1b2635;padding:12px;border-radius:8px;spacing:10px;}
QDialog#review QCheckBox::indicator {width:15px;height:15px;border:1px solid #576d80;border-radius:5px;}
QDialog#review QCheckBox::indicator:checked {background:#68eac2;border:3px solid #245047;width:11px;height:11px;}
QPushButton#flat:disabled {background:transparent;}
"""

PATHS["file"] = "M5 3h9l5 5v13H5zM14 3v6h5M8 14v2m4-4v6m4-4v2"
STYLE += """
QProgressBar {background:#334154;border:0;border-radius:5px;}
QProgressBar::chunk {background:#68eac2;border-radius:5px;}
"""
STYLE += "QStackedWidget#transcript {background:transparent;}"

PATHS["compare"] = "M3 5h7v14H3zM14 5h7v14h-7z"
PATHS["cpu"] = "M5 5h14v14H5zM9 9h6v6H9zM9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"
STYLE += """
QFrame#divider {background:#2c3546; min-height:1px;max-height:1px;}
QFrame#record {background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #162f32,stop:.55 #182735,stop:1 #23283d);border-radius:16px;}
QLabel#clock {font-size:26px;letter-spacing:0.5px;}
QPushButton#go, QPushButton#stop {border-radius:13px;font-size:15px; padding:15px 20px;}
QPushButton#flat:disabled {color:#738399;}
QPushButton#flat:enabled:hover {color:#86f5d3;}
QLabel#pill {border-radius:10px;}
QPushButton#hardware {text-align:left;background:#1e2836;border:1px solid #2c394c;color:#b9cadd;font-size:13px;padding:10px;}
QPushButton#hardware:hover {background:#2a3848;}
QPlainTextEdit#editor {font-size:18px;padding:6px 1px;}
QComboBox {min-width:76px;}
"""

PATHS["play"] = "M6 4l13 8L6 20z"
