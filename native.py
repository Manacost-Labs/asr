"""App-specific registered shortcuts; never install a system-wide keyboard listener."""

import ctypes as c
import os
import sys
from ctypes import wintypes as wt

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication, QTimer

# (Windows modifiers, Windows VK, macOS hardware key code, Carbon modifiers)
CODES = {
    "Ctrl + Shift + Space": (6, 32, 49, 4608),
    "Ctrl + Alt + Space": (3, 32, 49, 6144),
    "Ctrl + Shift + R": (6, 82, 15, 4608),
    "Ctrl + Alt + V": (3, 86, 9, 6144),
    "Ctrl + Alt + E": (3, 69, 14, 6144),
    "Ctrl + Alt + K": (3, 75, 40, 6144),
    "Ctrl + Alt + X": (3, 88, 7, 6144),
    "Ctrl + Alt + C": (3, 67, 8, 6144),
    "Ctrl + Alt + B": (3, 66, 11, 6144),
    "Ctrl + Shift + F8": (6, 119, 100, 4608),
    "Ctrl + Shift + F9": (6, 120, 101, 4608),
    "F6": (0, 117, 97, 0),
    "F7": (0, 118, 98, 0),
    "F8": (0, 119, 100, 0),
    "F9": (0, 120, 101, 0),
    "F10": (0, 121, 109, 0),
}
SHORTCUTS = tuple(CODES)
OFF = "Отключено"
ACTIONS = {
    "hold": ("Удерживать для записи", SHORTCUTS[0]),
    "toggle": ("Начать / завершить", "Ctrl + Alt + Space"),
    "paste": ("Вставить текст редактора", "Ctrl + Shift + F8"),
    "edit": ("Открыть редактор", "Ctrl + Shift + F9"),
    "search": ("Найти карту", OFF),
    "cancel": ("Отменить диктовку", OFF),
    "copy": ("Скопировать текст", OFF),
    "bar": ("Показать / скрыть панель", OFF),
}


class Bindings:
    def set_key(self, name):
        errors = self.set_keys({"hold": name} if name else {})
        if errors:
            raise OSError(errors["hold"])

    def set_keys(self, choices):
        self.clear()
        self.generation = getattr(self, "generation", 0) + 1
        used = set()
        errors = {}
        for number, action in enumerate(ACTIONS, 1):
            name = choices.get(action)
            if not name or name == OFF:
                continue
            if name in used:
                errors[action] = "Повтор сочетания. Выберите другое."
            elif name not in CODES or not self.add(number, name):
                errors[action] = "Сочетание занято. Выберите другое."
            else:
                used.add(name)
        return errors

    def dispatch(self, number, down):
        if not (1 <= number <= len(ACTIONS)):
            return
        action = list(ACTIONS)[number - 1]
        if action == "hold":
            action = "down" if down else "up"
        elif not down:
            return
        token = self.generation
        QTimer.singleShot(0, lambda: self.callback(action) if token == self.generation else None)


P = c.c_void_p
U = c.c_uint32
I = c.c_int32


def bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, result
    return fn


def unicode_chunks(text):
    """Single-line literal input. Never synthesize Return, Tab or shortcuts."""
    if not text.strip() or len(text) > 1000 or not text.isprintable():
        return
    for start in range(0, len(text), 8):
        raw = text[start : start + 8].encode("utf-16-le")
        yield (c.c_uint16 * (len(raw) // 2)).from_buffer_copy(raw)


class Keys(c.Structure):
    _fields_ = [("vk", c.c_uint16), ("scan", c.c_uint16), ("flags", U), ("time", U), ("extra", P)]


class Data(c.Union):
    _fields_ = [("keys", Keys), ("pad", c.c_byte * (32 if c.sizeof(P) == 8 else 24))]


class Input(c.Structure):
    _fields_ = [("kind", U), ("data", Data)]


class Windows(QAbstractNativeEventFilter, Bindings):
    def __init__(self, owner, callback):
        super().__init__()
        self.owner = int(owner.winId())
        self.callback = callback
        self.lib = lib = c.WinDLL("user32", use_last_error=True)
        self.register = bind(lib, "RegisterHotKey", I, P, I, U, U)
        self.unregister = bind(lib, "UnregisterHotKey", I, P, I)
        self.pressed = bind(lib, "GetAsyncKeyState", c.c_short, I)
        self.foreground = bind(lib, "GetForegroundWindow", P)
        self.thread = bind(lib, "GetWindowThreadProcessId", U, P, c.POINTER(U))
        self.details = bind(lib, "GetGUIThreadInfo", I, U, P)
        self.send = bind(lib, "SendInput", U, U, P, I)
        self.bound = set()
        self.held = False
        self.timer = QTimer(owner)
        self.timer.timeout.connect(self.check_release)
        QCoreApplication.instance().installNativeEventFilter(self)

    def clear(self):
        for number in self.bound:
            self.unregister(self.owner, 0x4D40 + number)
        self.bound.clear()
        self.held = False
        self.timer.stop()

    def add(self, number, name):
        mods, vk, _, _ = CODES[name]
        if not self.register(self.owner, 0x4D40 + number, 0x4000 | mods, vk):
            return False
        if number == 1:
            self.vk = vk
        self.bound.add(number)
        return True

    def nativeEventFilter(self, kind, message):
        if self.bound and bytes(kind).startswith(b"windows"):
            msg = wt.MSG.from_address(int(message))
            number = msg.wParam - 0x4D40
            if msg.message == 0x0312 and number in self.bound and msg.hWnd == self.owner:
                if number != 1 or not self.held:
                    if number == 1:
                        self.held = True
                        self.timer.start(20)
                    self.dispatch(number, True)
                return True, 0
        return False, 0

    def check_release(self):
        cancel = bool(self.pressed(27) & 0x8000)
        if cancel or not self.pressed(self.vk) & 0x8000:
            self.timer.stop()
            self.held = False
            self.callback("cancel" if cancel else "up")

    def target(self):
        class Gui(c.Structure):
            _fields_ = [
                ("size", U),
                ("flags", U),
                ("active", P),
                ("focus", P),
                ("other", P * 4),
                ("rect", wt.RECT),
            ]

        hwnd = self.foreground()
        if not hwnd:
            return None
        pid = U()
        thread = self.thread(hwnd, c.byref(pid))
        if not thread or pid.value == os.getpid():
            return None
        gui = Gui()
        gui.size = c.sizeof(gui)
        if not self.details(thread, c.byref(gui)) or not gui.focus:
            return None
        return pid.value, hwnd, gui.focus

    def modifiers(self):
        return any(self.pressed(k) & 0x8000 for k in (16, 17, 18, 91, 92))

    def paste(self, target):
        if self.target() != target or self.modifiers():
            return False

        def key(vk, up):
            return Input(1, Data(keys=Keys(vk, 0, 2 if up else 0, 0, None)))

        keys = (Input * 4)(key(17, False), key(86, False), key(86, True), key(17, True))
        count = self.send(4, keys, c.sizeof(Input))
        if 0 < count < 4:
            self.send(2, (Input * 2)(keys[2], keys[3]), c.sizeof(Input))
        return count == 4

    def type_text(self, target, text):
        sent = False
        for units in unicode_chunks(text):
            if target is None or self.target() != target or self.modifiers():
                return False
            events = [
                Input(1, Data(keys=Keys(0, unit, flags, 0, None))) for unit in units for flags in (4, 6)
            ]
            batch = (Input * len(events))(*events)
            if self.send(len(batch), batch, c.sizeof(Input)) != len(batch):
                return False
            sent = True
        return sent

    def close(self):
        self.set_key(None)
        QCoreApplication.instance().removeNativeEventFilter(self)


class Pair(c.Structure):
    _fields_ = [("kind", U), ("number", U)]


class Mac(Bindings):
    def __init__(self, owner, callback):
        def framework(name):
            return c.CDLL(f"/System/Library/Frameworks/{name}.framework/{name}")

        carbon = framework("Carbon")
        ax = framework("ApplicationServices")
        core = framework("CoreFoundation")
        cg = framework("CoreGraphics")
        self.drop = bind(core, "CFRelease", None, P)
        self.equal = bind(core, "CFEqual", c.c_bool, P, P)
        self.string = bind(core, "CFStringCreateWithCString", P, P, c.c_char_p, U)
        self.trusted = bind(ax, "AXIsProcessTrusted", c.c_bool)
        self.system = bind(ax, "AXUIElementCreateSystemWide", P)
        self.get = bind(ax, "AXUIElementCopyAttributeValue", I, P, P, c.POINTER(P))
        self.pid = bind(ax, "AXUIElementGetPid", I, P, c.POINTER(I))
        self.flags = bind(cg, "CGEventSourceFlagsState", c.c_uint64, I)
        self.make = bind(cg, "CGEventCreateKeyboardEvent", P, P, c.c_uint16, c.c_bool)
        self.set_flags = bind(cg, "CGEventSetFlags", None, P, c.c_uint64)
        self.set_unicode = bind(
            cg, "CGEventKeyboardSetUnicodeString", None, P, c.c_size_t, c.POINTER(c.c_uint16)
        )
        self.post = bind(cg, "CGEventPostToPid", None, I, P)
        self.register = bind(carbon, "RegisterEventHotKey", I, U, U, Pair, P, U, c.POINTER(P))
        self.unregister = bind(carbon, "UnregisterEventHotKey", I, P)
        self.remove = bind(carbon, "RemoveEventHandler", I, P)
        self.dispatcher = bind(carbon, "GetEventDispatcherTarget", P)()
        self.hot = {}
        self.pressed = set()
        self.callback = callback
        self.handler = P()
        kind = bind(carbon, "GetEventKind", U, P)
        code = int.from_bytes(b"keyb", "big")
        events = (Pair * 2)(Pair(code, 5), Pair(code, 6))
        callback_type = c.CFUNCTYPE(I, P, P, P)
        read_id = bind(carbon, "GetEventParameter", I, P, U, U, P, U, P, P)
        self.signature = int.from_bytes(b"McAs", "big")

        def handle(_, event, user):
            tag = Pair()
            if (
                read_id(event, 0x2D2D2D2D, 0x686B6964, None, 8, None, c.byref(tag))
                or tag.kind != self.signature
            ):
                return -9874
            if tag.number not in self.hot:
                return -9874
            down = kind(event) == 5
            if down:
                if tag.number in self.pressed:
                    return 0
                self.pressed.add(tag.number)
            else:
                self.pressed.discard(tag.number)
            self.dispatch(tag.number, down)
            return 0

        self.proc = callback_type(handle)
        install = bind(carbon, "InstallEventHandler", I, P, callback_type, U, P, P, c.POINTER(P))
        if install(self.dispatcher, self.proc, 2, events, None, c.byref(self.handler)):
            raise OSError("Не удалось подключить сочетание клавиш macOS.")

    def clear(self):
        for handle in self.hot.values():
            self.unregister(handle)
        self.hot.clear()
        self.pressed.clear()

    def add(self, number, name):
        _, _, key, mods = CODES[name]
        handle = P()
        if self.register(key, mods, Pair(self.signature, number), self.dispatcher, 0, c.byref(handle)):
            return False
        self.hot[number] = handle
        return True

    def target(self):
        if not self.trusted():
            return None
        system, attr, result = self.system(), self.string(None, b"AXFocusedUIElement", 0x08000100), P()
        try:
            if self.get(system, attr, c.byref(result)) or not result.value:
                return None
            pid = I()
            if self.pid(result, c.byref(pid)) or pid.value == os.getpid():
                self.drop(result)
                return None
            return MacTarget(self, pid.value, result)
        finally:
            self.drop(attr)
            self.drop(system)

    def modifiers(self):
        return bool(self.flags(1) & 0x1E0000)

    def paste(self, target):
        if self.modifiers() or self.target() != target:
            return False
        for down in (True, False):
            event = self.make(None, 9, down)
            if not event:
                return False
            self.set_flags(event, 1 << 20)
            self.post(target.pid, event)
            self.drop(event)
        return True

    def type_text(self, target, text):
        sent = False
        for units in unicode_chunks(text):
            if target is None or self.target() != target or self.modifiers():
                return False
            down = self.make(None, 0, True)
            up = self.make(None, 0, False)
            try:
                if not down or not up:
                    return False
                for event in (down, up):
                    self.set_flags(event, 0)
                    self.set_unicode(event, len(units), units)
                    self.post(target.pid, event)
                sent = True
            finally:
                for event in (down, up):
                    if event:
                        self.drop(event)
        return sent

    def close(self):
        self.set_key(None)
        if self.handler.value:
            self.remove(self.handler)
            self.handler = P()


class MacTarget:
    def __init__(self, api, pid, ref):
        self.api, self.pid, self.ref = api, pid, ref

    def __eq__(self, other):
        return isinstance(other, MacTarget) and self.pid == other.pid and self.api.equal(self.ref, other.ref)

    def __del__(self):
        self.api.drop(self.ref)


def install(owner, callback):
    if sys.platform == "win32":
        return Windows(owner, callback)
    if sys.platform == "darwin":
        return Mac(owner, callback)
    return None
