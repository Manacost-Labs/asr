"""Design tokens and small visual primitives shared by every screen."""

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
)

# Icons use semantic colours, resolved when a theme is applied.
ACCENT = "accent"
DIM = "dim"
TEXT = "text"
WHITE = "onfill"
DARK = False
# One set of names for both themes. Text pairs keep at least 4.5:1 on bg, surface and sunken.
PALETTES = [
    dict(
        bg="#f5f5f8",
        surface="#ffffff",
        rail="#fbfbfd",
        sunken="#f4f4f8",
        stroke="#dfdfe8",
        line="#ebebf1",
        text="#1c1b26",
        dim="#54536a",
        soft="#6b6a80",
        faint="#a2a1b3",
        off="#8d8ca1",
        hover="#f0f0f5",
        press="#e6e6ee",
        accent="#5a3ed2",
        tint="#efecfc",
        tinthover="#e5e0fa",
        tintpress="#d9d2f7",
        fill="#5f43da",
        fillhover="#5136c8",
        fillpress="#442bb0",
        onfill="#ffffff",
        ring="#c5b9ff",
        ok="#11704d",
        okbg="#e2f5eb",
        red="#b92544",
        redbg="#fdeef1",
        danger="#cc2f50",
        dangerhover="#b62443",
        dangerpress="#9d1b38",
        warn="#8f4e0a",
        warnbg="#fcf0df",
    ),
    dict(
        bg="#131219",
        surface="#1c1b24",
        rail="#17161e",
        sunken="#16151d",
        stroke="#34323f",
        line="#292833",
        text="#eeedf4",
        dim="#b5b3c4",
        soft="#9a98ab",
        faint="#666478",
        off="#747287",
        hover="#272631",
        press="#312f3d",
        accent="#ac9aff",
        tint="#2b2649",
        tinthover="#352f59",
        tintpress="#40386b",
        fill="#6b50e6",
        fillhover="#7459ea",
        fillpress="#5a40cf",
        onfill="#ffffff",
        ring="#d5ccff",
        ok="#72dcb0",
        okbg="#17342a",
        red="#ff93a5",
        redbg="#33191f",
        danger="#c93252",
        dangerhover="#d63a5a",
        dangerpress="#b02845",
        warn="#f3ba75",
        warnbg="#382a16",
    ),
]
# Type scale, corner radii and motion. Widgets take sizes from here instead of literals.
METRICS = {
    "fs-xs": "12px",
    "fs-s": "13px",
    "fs-m": "14px",
    "fs-l": "16px",
    "fs-xl": "20px",
    "fs-title": "24px",
    "radius-s": "6px",
    "radius-m": "8px",
    "radius-l": "12px",
}
MOTION = 130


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
PATHS["alert"] = "M12 3L2.5 20h19zM12 10v4M12 17v.2"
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
    return svg_icon(kind, tone(color), tone("faint"), size)


@lru_cache(maxsize=240)
def svg_icon(kind, color, disabled, size):
    # Native grey-out ignores a custom palette, so the disabled state is drawn too.
    result = QIcon()
    for mode, ink in ((QIcon.Normal, color), (QIcon.Disabled, disabled)):
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
            f'<path d="{PATHS[kind]}" stroke="{ink}" stroke-width="1.7" fill="none" '
            'stroke-linecap="round" stroke-linejoin="round"/></svg>'
        )
        px = QPixmap(size * 2, size * 2)
        px.fill(Qt.transparent)
        p = QPainter(px)
        QSvgRenderer(svg.encode()).render(p)
        p.end()
        px.setDevicePixelRatio(2)
        result.addPixmap(px, mode)
    return result


def mark(size):
    px = QPixmap(size, size)
    px.fill(Qt.transparent)
    p = QPainter(px)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(size / 48, size / 48)
    grad = QLinearGradient(0, 0, 44, 48)
    grad.setColorAt(0, QColor("#8468f5"))
    grad.setColorAt(1, QColor("#5136c8"))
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


def change_style(widget, name):
    if widget.objectName() != name:
        widget.setObjectName(name)
        repolish(widget)


def repolish(widget):
    widget.style().unpolish(widget)
    widget.style().polish(widget)


KEYBOARD = (Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.ShortcutFocusReason)


class Button(QPushButton):
    """The focus ring follows the keyboard. A mouse click leaves no outline behind."""

    def focusInEvent(self, event):
        super().focusInEvent(event)
        if event.reason() in KEYBOARD:
            self.setProperty("ring", True)
            repolish(self)

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        if self.property("ring"):
            self.setProperty("ring", False)
            repolish(self)


def fit(dialog, width, height):
    """Open at a comfortable size, but never larger than the screen."""
    room = (dialog.screen() or QApplication.primaryScreen()).availableGeometry()
    dialog.resize(min(width, room.width() - 24), min(height, room.height() - 48))


def button(text, fn, glyph=None, name="action", color=TEXT):
    b = Button(text)
    b.setObjectName(name)
    b.setCursor(Qt.PointingHandCursor)
    if glyph:
        b.setIconSize(QSize(18, 18))
        set_glyph(b, glyph, WHITE if name in ("primary", "stop") else color)
    if fn is not None:
        b.clicked.connect(fn)
    return b


def set_glyph(b, glyph, color):
    """Remember the semantic colour so a theme change can redraw the icon."""
    b.glyph, b.glyph_color = glyph, color
    b.setIcon(icon(glyph, color))


def blend(a, b, t):
    a, b = QColor(a), QColor(b)
    return QColor.fromRgbF(*(x + (y - x) * t for x, y in zip(a.getRgbF()[:3], b.getRgbF()[:3])))


class Switch(QCheckBox):
    def __init__(self, value=False):
        super().__init__()
        self.setFixedSize(40, 26)
        self.setChecked(value)
        self.setCursor(Qt.PointingHandCursor)
        self.setAttribute(Qt.WA_Hover)
        self.ring = False
        self.slide = QVariantAnimation(self)
        self.slide.setDuration(MOTION)
        self.slide.setEasingCurve(QEasingCurve.OutCubic)
        self.slide.valueChanged.connect(lambda _: self.update())
        self.toggled.connect(self.move_handle)

    def position(self):
        if self.slide.state() == self.slide.State.Running:
            return self.slide.currentValue()
        return float(self.isChecked())

    def move_handle(self, on):
        start = self.position() if self.slide.state() == self.slide.State.Running else float(not on)
        self.slide.stop()
        if self.isVisible():
            self.slide.setStartValue(start)
            self.slide.setEndValue(float(on))
            self.slide.start()

    def hitButton(self, pos):
        return self.rect().contains(pos)

    def focusInEvent(self, event):
        self.ring = event.reason() in KEYBOARD
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self.ring = False
        super().focusOutEvent(event)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if self.ring:
            p.setPen(QPen(QColor(tone(ACCENT)), 2))
            p.drawRoundedRect(QRectF(1, 1, 38, 24), 12, 12)
        if not self.isEnabled():
            p.setOpacity(0.45)
        t = self.position()
        hover = self.underMouse() and self.isEnabled()
        track = blend(tone("off"), tone("fillhover" if hover else "fill"), t)
        p.setPen(Qt.NoPen)
        p.setBrush(track)
        p.drawRoundedRect(QRectF(3, 3, 34, 20), 10, 10)
        p.setBrush(QColor("#ffffff"))
        grow = 1 if hover else 0
        p.drawEllipse(QRectF(6 + 14 * t, 6, 14, 14).adjusted(-grow, -grow, grow, grow))
        p.end()


class Line(QLabel):
    """One line of text that shortens to fit instead of being cut off."""

    def __init__(self, text="", name="dim"):
        super().__init__(text)
        self.setTextFormat(Qt.PlainText)
        self.setObjectName(name)

    def minimumSizeHint(self):
        return QSize(24, super().minimumSizeHint().height())

    def paintEvent(self, event):
        shown = self.fontMetrics().elidedText(self.text(), Qt.ElideRight, self.width())
        p = QPainter(self)
        p.setPen(self.palette().color(self.foregroundRole()))
        p.drawText(self.rect(), self.alignment() | Qt.AlignVCenter, shown)
        p.end()


class Note(QLabel):
    """Status line. Problems are marked by colour and icon until the next message."""

    def __init__(self, text=""):
        super().__init__(text)
        self.setObjectName("dim")
        self.setTextFormat(Qt.PlainText)
        self.setWordWrap(True)
        self.badge = label()
        self.problem = False
        self.refresh()

    def refresh(self):
        self.badge.setPixmap(
            icon("alert" if self.problem else "local", "warn" if self.problem else DIM).pixmap(17, 17)
        )

    def mark(self, problem):
        if self.problem != problem:
            self.problem = problem
            change_style(self, "warning" if problem else "dim")
            self.refresh()

    def setText(self, text):
        self.mark(False)
        super().setText(text)

    def alert(self, text):
        super().setText(text)
        self.mark(True)


class SearchBox(QLineEdit):
    def __init__(self):
        super().__init__()
        self.search_icon = self.addAction(icon("search", DIM), QLineEdit.LeadingPosition)
        self.setClearButtonEnabled(True)


class Combo(QComboBox):
    glyph = None

    def symbol(self, name):
        self.glyph = name
        self.setFixedHeight(32 if name == "spark" else 48)
        self.setObjectName("choice")
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(2)

    def wheelEvent(self, event):
        """Scroll the page. The wheel must not change a setting that happens to be under the pointer."""
        event.ignore()

    def paintEvent(self, event):
        if not self.glyph:
            super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        on = self.isEnabled()
        ink = TEXT if on else "faint"
        if self.glyph:
            tonal = self.glyph == "spark" and self.currentIndex() != 2
            hover = on and (self.underMouse() or self.hasFocus())
            if tonal and on:
                ink = ACCENT
            area = QRectF(self.rect()).adjusted(1, 1, -1, -1)
            p.setPen(QPen(QColor(tone(ACCENT)), 2) if on and self.hasFocus() else Qt.NoPen)
            if tonal:
                p.setBrush(QColor(tone(("tinthover" if hover else "tint") if on else "sunken")))
            else:
                p.setBrush(QColor(tone("hover")) if hover else Qt.NoBrush)
            p.drawRoundedRect(area, 8, 8)
            icon(self.glyph, (ACCENT if tonal else DIM) if on else "faint").paint(
                p, 9, (self.height() - 18) // 2, 18, 18
            )
            available = self.width() - 60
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
                p.setPen(QColor(tone("soft" if on else "faint")))
                p.drawText(35, 5, available, 17, Qt.AlignLeft | Qt.AlignVCenter, self.accessibleName())
                p.restore()
                top = 17
            p.setPen(QColor(tone(ink)))
            p.drawText(35, top, available, self.height() - top - (4 if top else 0), Qt.AlignVCenter, shown)
        p.setPen(QPen(QColor(tone(DIM if on else "faint")), 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        x, y = self.width() - 17, self.height() / 2
        p.drawPolyline([QPointF(x - 4, y - 2), QPointF(x, y + 2), QPointF(x + 4, y - 2)])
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


# name: vertical and horizontal padding, background, text, border, hover, pressed
BUTTONS = {
    "": (8, 13, "@surface", "@text", "@stroke", "@hover", "@press"),
    "#primary": (8, 14, "@fill", "@onfill", "@fill", "@fillhover", "@fillpress"),
    "#stop": (8, 14, "@danger", "@onfill", "@danger", "@dangerhover", "@dangerpress"),
    "#decide": (6, 12, "@tint", "@accent", "@tint", "@tinthover", "@tintpress"),
    "#flat": (6, 9, "transparent", "@dim", "transparent", "@hover", "@press"),
    "#step": (2, 2, "transparent", "@dim", "transparent", "@hover", "@press"),
    "#nav": (8, 11, "transparent", "@dim", "transparent", "@hover", "@press"),
    "#navSlim": (8, 0, "transparent", "@dim", "transparent", "@hover", "@press"),
    "#hardware": (8, 10, "transparent", "@dim", "@stroke", "@hover", "@press"),
    "#glass": (3, 12, "@surface", "@text", "@stroke", "@hover", "@press"),
    "#keycap": (2, 8, "@surface", "@dim", "@stroke", "@hover", "@press"),
    "#switchText": (4, 2, "transparent", "@text", "transparent", "transparent", "transparent"),
}


def button_rules():
    """Every button shares one set of states: hover, pressed, keyboard focus and disabled."""
    rules = []
    for name, (y, x, bg, ink, border, hover, press) in BUTTONS.items():
        me = "QPushButton" + name
        solid = name in ("#primary", "#stop")
        quiet = bg == "transparent"
        edge = f"border-color:{hover};" if solid or name == "#decide" else ""
        rules += [
            f"{me} {{background:{bg};color:{ink};border:1px solid {border};padding:{y}px {x}px;}}",
            f"{me}:hover {{background:{hover};{edge}}}",
            f"{me}:pressed {{background:{press};}}",
            f'{me}[ring="true"] {{border:2px solid {"@ring" if solid else "@accent"};'
            f"padding:{max(0, y - 1)}px {max(0, x - 1)}px;}}",
            f"{me}:disabled {{background:{'transparent' if quiet else '@sunken'};color:@faint;"
            f"border-color:{'transparent' if quiet and border == 'transparent' else '@line'};}}",
        ]
    return "\n".join(rules)


STYLE = (
    """
QWidget {color:@text;font-size:@fs-m;}
QMainWindow,QDialog,QWidget#bodyRoot,QStackedWidget,QScrollArea {background:@bg;}
QStackedWidget#transcript,QLabel {background:transparent;}
QFrame#rail {background:@rail;border:0;border-right:1px solid @stroke;}
QFrame#panel,QFrame#deck {background:@surface;border:1px solid @stroke;border-radius:@radius-l;}
QFrame#dropTarget {background:@tint;border:2px dashed @accent;border-radius:@radius-l;}
QFrame#suggestion {background:@sunken;border:1px solid @line;border-radius:@radius-m;}
QFrame#divider {background:@line;border:0;min-height:1px;max-height:1px;}
QFrame#vertical {background:@stroke;border:0;min-width:1px;max-width:1px;min-height:22px;max-height:22px;}

QLabel#title {font-size:@fs-title;font-weight:700;}
QLabel#logo {font-size:@fs-l;font-weight:700;}
QLabel#headline {font-size:@fs-xl;font-weight:600;}
QLabel#sub {font-size:@fs-l;font-weight:600;}
QLabel#item {font-size:@fs-m;font-weight:600;}
QLabel#clock,QLabel#clockLimit {font-size:22px;font-weight:600;}
QLabel#dim {color:@dim;font-size:@fs-s;}
QLabel#muted,QLabel#fraction,QLabel#wordCount {color:@soft;font-size:@fs-xs;}
QLabel#caption {color:@soft;font-size:@fs-xs;font-weight:600;}
QLabel#mint {color:@accent;font-size:@fs-s;font-weight:600;}
QLabel#warning {color:@warn;font-size:@fs-s;}
QLabel#oldPhrase {color:@dim;}
QLabel#newPhrase {color:@accent;font-weight:600;}
QLabel#pill,QLabel#live,QLabel#attention,QLabel#category,QLabel#personalTag {border-radius:@radius-s;padding:4px 9px;font-size:@fs-xs;font-weight:600;}
QLabel#pill,QLabel#personalTag {color:@ok;background:@okbg;}
QLabel#live {color:@red;background:@redbg;}
QLabel#attention {color:@warn;background:@warnbg;}
QLabel#category {color:@accent;background:@tint;}

QPushButton {border-radius:@radius-m;font-weight:500;}
"""
    + button_rules()
    + """
QPushButton#primary,QPushButton#stop,QPushButton#decide {font-weight:600;}
QPushButton#flat,QPushButton#decide,QPushButton#switchText,QPushButton#hardware {font-size:@fs-s;}
QPushButton#nav {text-align:left;}
QPushButton#hardware {text-align:left;}
QPushButton#nav:checked,QPushButton#navSlim:checked {background:@tint;color:@accent;font-weight:600;}
QPushButton#flat:checked {background:@tint;}
QPushButton#action:checked {background:@tint;color:@accent;border-color:@accent;}
QPushButton#keycap {border-bottom-width:2px;border-radius:@radius-s;font-size:@fs-xs;font-weight:600;}
QPushButton#switchText:hover {color:@accent;}
QWidget#studio QLabel#headline,QWidget#studio QLabel#clock {color:#ffffff;}
QWidget#studio QLabel#clockLimit,QWidget#studio QLabel#warning {color:#ffd479;}
QWidget#studio QLabel#dim {color:#dfdbff;}
QWidget#studio QPushButton#keycap,QWidget#studio QPushButton#glass {background:rgba(255,255,255,26);color:#ffffff;border:1px solid rgba(255,255,255,66);}
QWidget#studio QPushButton#keycap:hover,QWidget#studio QPushButton#glass:hover {background:rgba(255,255,255,54);}
QWidget#studio QPushButton#keycap:pressed,QWidget#studio QPushButton#glass:pressed {background:rgba(255,255,255,80);}
QWidget#studio QPushButton#keycap[ring="true"],QWidget#studio QPushButton#glass[ring="true"] {border:2px solid #ffffff;}
QWidget#studio QProgressBar {background:rgba(255,255,255,40);}
QWidget#studio QProgressBar::chunk {background:#b4a1ff;}
QPushButton#recorder,QPushButton#recorder:hover,QPushButton#recorder:disabled {border:0;background:transparent;padding:0;}

QComboBox {background:@surface;border:1px solid @stroke;border-radius:@radius-m;padding:8px 30px 8px 12px;font-weight:500;}
QComboBox:hover {background:@hover;}
QComboBox:disabled {background:@sunken;color:@faint;border-color:@line;}
QComboBox#choice {padding:8px 30px 8px 35px;background:transparent;border:0;}
QComboBox::drop-down {border:0;width:24px;}
QComboBox::down-arrow {image:none;}
QComboBox QAbstractItemView,QMenu {background:@surface;border:1px solid @stroke;selection-background-color:@tint;selection-color:@accent;outline:0;padding:5px;}
QComboBox QAbstractItemView::item {min-height:30px;}
QMenu::item {padding:8px 20px;border-radius:@radius-s;}
QMenu::item:selected {background:@tint;color:@accent;}
QMenu::separator {height:1px;background:@line;margin:5px;}

QLineEdit,QPlainTextEdit,QTextBrowser {background:@surface;border:1px solid @stroke;border-radius:@radius-m;padding:8px 10px;selection-background-color:@fill;selection-color:@onfill;}
QLineEdit:focus,QPlainTextEdit:focus,QTextBrowser:focus,QComboBox:focus {border-color:@accent;}
QLineEdit:disabled,QPlainTextEdit:disabled {background:@sunken;color:@soft;}
QPlainTextEdit#historyPreview {background:@sunken;border-color:@line;}
QPlainTextEdit#editor {background:transparent;border:0;padding:2px 0;font-size:18px;}
QPlainTextEdit#sample {background:transparent;border:0;padding:0;font-size:@fs-l;}

QTableView {background:@surface;border:0;selection-background-color:@tint;selection-color:@text;outline:0;}
QTableView::item {padding-left:6px;border-bottom:1px solid @line;}
QTableView::item:hover:!selected {background:@hover;}
QTableView::item:selected {background:@tint;color:@text;}
QHeaderView {background:@surface;}
QHeaderView::section {background:@surface;color:@soft;padding:8px 6px 8px 9px;border:0;border-bottom:1px solid @stroke;font-size:@fs-xs;font-weight:600;}
QScrollBar {background:transparent;margin:0;}
QScrollBar:vertical {width:10px;}
QScrollBar:horizontal {height:10px;}
QScrollBar::handle {background:@stroke;border-radius:3px;margin:2px;}
QScrollBar::handle:vertical {min-height:36px;}
QScrollBar::handle:horizontal {min-width:36px;}
QScrollBar::handle:hover {background:@off;}
QScrollBar::add-line,QScrollBar::sub-line {width:0;height:0;}
QScrollBar::add-page,QScrollBar::sub-page {background:none;}
QProgressBar {background:@press;border:0;border-radius:3px;min-height:6px;max-height:6px;}
QProgressBar::chunk {background:@accent;border-radius:3px;}
QToolTip {color:@text;background:@surface;border:1px solid @stroke;padding:6px 8px;font-size:@fs-s;}
"""
)


def apply_theme(app, dark):
    global DARK
    DARK = dark
    sheet = STYLE
    for name, value in sorted((PALETTES[DARK] | METRICS).items(), key=lambda pair: -len(pair[0])):
        sheet = sheet.replace("@" + name, value)
    app.setStyleSheet(sheet)
    for w in QApplication.allWidgets():
        if isinstance(w, QPushButton) and getattr(w, "glyph", None):
            w.setIcon(icon(w.glyph, w.glyph_color))
        elif isinstance(w, SearchBox):
            w.search_icon.setIcon(icon("search", DIM))
        elif isinstance(w, Note):
            w.refresh()
        elif isinstance(w, (Switch, Combo)):
            w.update()
