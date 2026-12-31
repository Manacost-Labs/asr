"""One focus-free dictation surface for pinned controls and transient feedback."""

from collections import deque

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QCursor,
    QGuiApplication,
    QPainter,
    QPen,
)
from PySide6.QtWidgets import QAbstractButton, QWidget

from ui import PALETTES, blend, icon

# The panel sits on top of games and other apps, so it always uses the dark palette.
INK = PALETTES[1]
WHITE = INK["text"]
LILAC = INK["accent"]
PINK = INK["red"]


def text(p, rect, value, size=14, color=WHITE, align=Qt.AlignCenter):
    font = p.font()
    font.setPixelSize(size)
    font.setWeight(font.Weight.DemiBold)
    p.setFont(font)
    p.setPen(QColor(color))
    p.drawText(rect, align, value)


class Action(QAbstractButton):
    def __init__(self, parent, name, title, glyph):
        super().__init__(parent)
        self.name = name
        self.glyph = glyph
        self.setCursor(Qt.PointingHandCursor)
        self.setAttribute(Qt.WA_Hover)
        self.setFocusPolicy(Qt.NoFocus)
        self.setAccessibleName(title)
        self.setToolTip(title)
        self.clicked.connect(lambda: parent.activate(name))

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(Qt.NoPen)
        if not self.isEnabled():
            p.setOpacity(0.38)
        if self.name == "toggle":
            live = self.parent().phase == "recording"
            key = "danger" if live else "fill"
            state = "press" if self.isDown() else ("hover" if self.underMouse() else "")
            p.setBrush(QColor(INK[key + state]))
            p.drawRoundedRect(r, 20, 20)
            if live:
                p.setBrush(QColor(WHITE))
                p.drawRoundedRect(r.adjusted(11, 11, -11, -11), 4, 4)
            else:
                icon("mic", WHITE).paint(p, 10, 10, 20, 20)
                text(p, QRectF(33, 0, r.width() - 37, 40), "Диктовать", 14)
        else:
            if self.underMouse() or self.name == "cancel" or self.isChecked():
                p.setBrush(QColor(255, 255, 255, 56 if self.isDown() else (38 if self.underMouse() else 20)))
                p.drawRoundedRect(r, 18, 18)
            ink = WHITE if self.underMouse() else INK["dim"]
            if self.name == "more" and not self.isChecked():
                p.setBrush(QColor(ink))
                for i in (-6, 0, 6):
                    p.drawEllipse(r.center() + QPointF(i, 0), 1.75, 1.75)
            else:
                icon(self.glyph, ink).paint(p, (self.width() - 20) // 2, (self.height() - 20) // 2, 20, 20)
        p.end()


class QuickBar(QWidget):
    """Anchor changes of size at the bottom centre, even across monitors."""

    def __init__(self, owner):
        super().__init__(
            None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_MacAlwaysShowToolWindow)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFocusPolicy(Qt.NoFocus)
        self.setAttribute(Qt.WA_QuitOnClose, False)
        self.owner = owner
        self.pinned = False
        self.temporary = False
        self.drag = None
        self.anchor = owner.prefs.value("mini_anchor", None)
        if not isinstance(self.anchor, QPoint):
            self.anchor = None
        self.levels = deque(maxlen=32)
        self.silent = False
        self.seconds = "00:00"
        self.preview = ""
        self.notice = ""
        self.frame = 0
        self.buttons = {}
        self.timeout = QTimer(self)
        self.timeout.setSingleShot(True)
        self.timeout.timeout.connect(self.dismiss)
        self.spinner = QTimer(self)
        self.spinner.setInterval(50)
        self.spinner.timeout.connect(self.advance)
        for action, title, glyph in (
            ("toggle", "Начать диктовку", "mic"),
            ("cancel", "Отменить диктовку", "close"),
            ("paste", "Вставить текст редактора в активное поле", "paste"),
            ("more", "Дополнительные действия", "hide"),
            ("copy", "Копировать текст редактора", "copy"),
            ("edit", "Открыть редактор", "text"),
            ("search", "Найти карту", "cards"),
            ("settings", "Настройки диктовки", "gear"),
            ("bar", "Скрыть панель", "close"),
        ):
            self.buttons[action] = Action(self, action, title, glyph)
        self.buttons["more"].setCheckable(True)
        self.set_phase("loading")

    def activate(self, action):
        if action == "more":
            self.notice = ""
            self.timeout.stop()
            self.layout_bar()
        elif action == "settings":
            self.buttons["more"].setChecked(False)
            self.layout_bar()
            self.owner.restore()
            self.owner.navigate(4)
        else:
            if action in ("edit", "search"):
                self.buttons["more"].setChecked(False)
                self.layout_bar()
            self.owner.hotkey(action)

    def advance(self):
        self.frame = (self.frame + 1) % 24
        self.update()

    def set_phase(self, phase):
        self.phase = phase
        self.notice = ""
        self.timeout.stop()
        self.buttons["more"].setChecked(False)
        if phase != "processing":
            self.preview = ""
        if phase != "recording":
            self.levels.clear()
        if phase == "recording":
            self.seconds = "00:00"
            self.silent = False
        title = "Завершить диктовку" if phase == "recording" else "Начать диктовку"
        self.buttons["toggle"].setAccessibleName(title)
        self.buttons["toggle"].setToolTip(title)
        self.layout_bar()

    def show_bar(self, enabled):
        self.pinned = enabled
        if not enabled:
            self.notice = ""
        self.temporary = False
        self.buttons["more"].setChecked(False)
        self.layout_bar()

    def reveal(self):
        if not self.pinned and self.owner.overlay.isChecked():
            self.temporary = True
            self.layout_bar()

    def feedback(self, message, force=False):
        if force:
            self.reveal()
        self.temporary = bool(self.temporary and message)
        self.notice = message if self.pinned or self.temporary else ""
        if self.notice:
            self.buttons["more"].setChecked(False)
        if self.notice:
            self.timeout.start(1750)
        self.layout_bar()

    def dismiss(self):
        self.notice = ""
        self.temporary = False
        self.layout_bar()

    def tick(self, elapsed, level, silent=False):
        if not self.isVisible() or self.phase != "recording":
            return
        self.seconds = elapsed
        self.silent = silent
        self.levels.append(min(1, 1.55 * level**0.55))
        self.update()

    def set_preview(self, value):
        self.preview = " ".join(value[-220:].split()) if self.caption and self.isVisible() else ""
        self.update()

    def layout_bar(self):
        visible = self.pinned or self.temporary
        if not visible:
            self.preview = ""
            self.caption = False
            self.hide()
            self.spinner.stop()
            return
        busy = self.phase in ("loading", "processing", "sending", "file")
        if busy:
            self.spinner.start()
        else:
            self.spinner.stop()
        self.live = self.phase == "recording"
        self.toast = bool(self.pinned and self.notice and self.phase == "ready")
        self.extra = self.buttons["more"].isChecked() and self.phase == "ready" and not self.notice
        self.caption = (
            self.phase in ("recording", "processing")
            and self.owner.mini_preview.isChecked()
            and self.owner.show_preview.isChecked()
        )
        if not self.caption:
            self.preview = ""
        self.dimensions = width = 280 if self.live else 232
        self.top = 10 + (49 if self.caption or self.extra or self.toast else 0)
        if self.caption:
            width = 346
        self.setFixedSize(width + 20, self.top + 64)
        self.place()
        self.setAccessibleName(
            self.notice
            or {
                "ready": "Панель диктовки",
                "recording": "Идёт запись",
                "processing": "Распознавание",
                "file": "Чтение файла",
                "sending": "Вставка",
                "loading": "Подготовка",
                "error": "Ошибка движка",
            }[self.phase]
        )
        y = self.top + 7
        x = (self.width() - self.dimensions) // 2
        items = {}
        if self.live:
            items = {"cancel": (x + 10, y + 2, 36, 36), "toggle": (x + 232, y, 40, 40)}
        elif self.phase == "ready" and (not self.notice or self.toast):
            items = {
                "toggle": (x + 24, y, 122, 40),
                "paste": (x + 150, y + 2, 36, 36),
                "more": (x + 188, y + 2, 36, 36),
            }
            if self.toast and self.notice in ("В редакторе", "Без вставки", "Нет поля ввода"):
                items["copy"] = (x + 184, 13, 36, 36)
            if self.extra:
                for i, name in enumerate(("copy", "edit", "search", "settings", "bar")):
                    items[name] = (x + 12 + i * 43, 13, 36, 36)
        elif busy and self.phase != "loading":
            items = {"cancel": (x + 186, y + 2, 36, 36)}
        elif self.phase == "error":
            items = {"bar": (x + 186, y + 2, 36, 36)}
        elif self.notice in ("В редакторе", "Без вставки", "Нет поля ввода"):
            items = {"copy": (x + 185, y + 2, 36, 36)}
        for name, b in self.buttons.items():
            b.setVisible(name in items)
            if name in items:
                b.setGeometry(*items[name])
                b.update()
        self.show()
        self.update()

    def place(self):
        at = self.anchor or QCursor.pos()
        screen = QGuiApplication.screenAt(at)
        if not screen:
            self.anchor = None
            screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        a = screen.availableGeometry()
        pt = self.anchor or QPoint(a.center().x(), a.bottom() - 13)
        self.move(
            max(a.left(), min(a.right() - self.width() + 1, pt.x() - self.width() // 2)),
            max(a.top(), min(a.bottom() - self.height() + 1, pt.y() - self.height())),
        )

    def closeEvent(self, event):
        self.owner.show_bar.setChecked(False)
        self.dismiss()
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drag = event.globalPosition().toPoint()
            self.origin = self.pos() + QPoint(self.width() // 2, self.height())
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            self.anchor = self.origin + event.globalPosition().toPoint() - self.drag
            screen = QGuiApplication.screenAt(event.globalPosition().toPoint())
            if screen:
                area = screen.availableGeometry()
                self.anchor.setX(max(area.left(), min(area.right(), self.anchor.x())))
                self.anchor.setY(max(area.top(), min(area.bottom(), self.anchor.y())))
            self.place()

    def mouseReleaseEvent(self, event):
        if self.drag is not None:
            if self.anchor is not None:
                self.owner.prefs.setValue("mini_anchor", self.anchor)
        self.drag = None
        self.unsetCursor()

    def mouseDoubleClickEvent(self, event):
        self.drag = None
        self.unsetCursor()
        self.anchor = None
        self.owner.prefs.remove("mini_anchor")
        self.place()

    def shell(self, p, r):
        for i in range(9, 0, -1):
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(8, 7, 14, 4 + (9 - i) * 2))
            p.drawRoundedRect(
                r.adjusted(-i / 1.35, 2 - i / 1.35, i / 1.35, 2 + i / 1.35),
                r.height() / 2 + i * 0.7,
                r.height() / 2 + i * 0.7,
            )
        p.setPen(QPen(QColor(INK["off"]), 1))
        p.setBrush(QColor(INK["surface"]))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)

    def draw_notice(self, p, x, y, msg):
        p.save()
        p.translate(x, y)
        ok = msg in ("Готово", "Скопировано", "Введено")
        failed = "Ошибка" in msg or msg == "Нет сигнала"
        glyph, ink, back = (
            ("check", "ok", "okbg") if ok else (("alert", "warn", "warnbg") if failed else ("text", "accent", "tint"))
        )
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(INK[back]))
        p.drawEllipse(QPointF(26, 0), 14, 14)
        icon(glyph, INK[ink]).paint(p, 17, -9, 18, 18)
        text(p, QRectF(48, -20, 172, 40), msg, 14, WHITE, Qt.AlignLeft | Qt.AlignVCenter)
        p.restore()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        x = (self.width() - self.dimensions) // 2
        y = self.top
        if self.caption or self.extra or self.toast:
            self.shell(p, QRectF(10, 10, self.width() - 20, 42))
            if self.toast:
                self.draw_notice(p, 10, 31, self.notice)
            if self.caption:
                message = self.preview or ("Говорите…" if self.live else "Уточняю текст…")
                font = p.font()
                font.setPixelSize(14)
                font.setWeight(font.Weight.DemiBold)
                p.setFont(font)
                shown = p.fontMetrics().elidedText(message, Qt.ElideLeft, self.width() - 58)
                text(p, QRectF(26, 10, self.width() - 52, 42), shown, 14, WHITE if self.preview else LILAC)
        self.shell(p, QRectF(x, y, self.dimensions, 54))
        p.translate(x, y)
        if self.live:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(PINK))
            p.drawEllipse(QPointF(59, 27), 3.7, 3.7)
            text(p, QRectF(65, 0, 52, 54), self.seconds, 15, PINK if self.seconds >= "01:50" else WHITE)
            if self.silent:
                text(p, QRectF(119, 0, 108, 54), "Нет звука", 14, INK["warn"])
            for i in range(0 if self.silent else 23):
                level = self.levels[-1 - i] if i < len(self.levels) else 0
                height = 0.3 + level * 14
                p.setPen(QPen(blend(PINK, INK["off"], i / 22), 2.7, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(QPointF(221 - i * 4.3, 27 - height), QPointF(221 - i * 4.3, 27 + height))
        elif (self.notice and not self.toast) or self.phase == "error":
            msg = self.notice or "Ошибка движка"
            self.draw_notice(p, 0, 27, msg)
        elif self.phase == "ready":
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(INK["off"]))
            for yy in (22, 27, 32):
                for xx in (12, 17):
                    p.drawEllipse(QPointF(xx, yy), 1.25, 1.25)
            p.setPen(QColor(INK["stroke"]))
            p.drawLine(187, 17, 187, 37)
        else:
            p.setPen(QPen(QColor(LILAC), 2.6, Qt.SolidLine, Qt.RoundCap))
            p.setBrush(Qt.NoBrush)
            p.drawArc(QRectF(21, 18, 18, 18), -self.frame * 240, 4100)
            msg = {
                "processing": "Распознаю…",
                "loading": "Подготовка…",
                "file": "Читаю аудио…",
                "sending": "Вставляю…",
            }.get(self.phase, "")
            text(p, QRectF(53, 0, 134, 54), msg, 14, WHITE, Qt.AlignLeft | Qt.AlignVCenter)
        p.end()
