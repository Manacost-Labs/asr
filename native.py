"""One registered shortcut; never install a system-wide keyboard listener."""

import ctypes as c
import os
import sys
from ctypes import wintypes as wt

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication, QTimer

SHORTCUTS = ("Ctrl + Shift + Space", "F8", "F9", "Ctrl + Shift + R")
P = c.c_void_p
U = c.c_uint32
I = c.c_int32


def bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, result
    return fn


class Windows(QAbstractNativeEventFilter):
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
        self.active = self.held = False
        self.timer = QTimer(owner)
        self.timer.timeout.connect(self.check_release)
        QCoreApplication.instance().installNativeEventFilter(self)

    def set_key(self, name):
        if self.active:
            self.unregister(self.owner, 0x4D41)
        self.active = self.held = False
        self.timer.stop()
        if not name:
            return
        mods, self.vk = [(6, 32), (0, 119), (0, 120), (6, 82)][SHORTCUTS.index(name)]
        if not self.register(self.owner, 0x4D41, 0x4000 | mods, self.vk):
            raise OSError("Сочетание занято. Выберите другое.")
        self.active = True

    def nativeEventFilter(self, kind, message):
        if self.active and bytes(kind).startswith(b"windows"):
            msg = wt.MSG.from_address(int(message))
            if msg.message == 0x0312 and msg.wParam == 0x4D41 and msg.hWnd == self.owner:
                if not self.held:
                    self.held = True
                    self.timer.start(20)
                    QTimer.singleShot(0, lambda: self.callback("down"))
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

        class Keys(c.Structure):
            _fields_ = [("vk", c.c_uint16), ("scan", c.c_uint16), ("flags", U), ("time", U), ("extra", P)]

        class Data(c.Union):
            _fields_ = [("keys", Keys), ("pad", c.c_byte * (32 if c.sizeof(P) == 8 else 24))]

        class Input(c.Structure):
            _fields_ = [("kind", U), ("data", Data)]

        def key(vk, up):
            return Input(1, Data(keys=Keys(vk, 0, 2 if up else 0, 0, None)))

        keys = (Input * 4)(key(17, False), key(86, False), key(86, True), key(17, True))
        count = self.send(4, keys, c.sizeof(Input))
        if 0 < count < 4:
            self.send(2, (Input * 2)(keys[2], keys[3]), c.sizeof(Input))
        return count == 4

    def close(self):
        self.set_key(None)
        QCoreApplication.instance().removeNativeEventFilter(self)


class Pair(c.Structure):
    _fields_ = [("kind", U), ("number", U)]


class Mac:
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
        self.post = bind(cg, "CGEventPostToPid", None, I, P)
        self.register = bind(carbon, "RegisterEventHotKey", I, U, U, Pair, P, U, c.POINTER(P))
        self.unregister = bind(carbon, "UnregisterEventHotKey", I, P)
        self.remove = bind(carbon, "RemoveEventHandler", I, P)
        self.dispatcher = bind(carbon, "GetEventDispatcherTarget", P)()
        self.hot = P()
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
            action = "down" if kind(event) == 5 else "up"
            QTimer.singleShot(0, lambda: callback(action))
            return 0

        self.proc = callback_type(handle)
        install = bind(carbon, "InstallEventHandler", I, P, callback_type, U, P, P, c.POINTER(P))
        if install(self.dispatcher, self.proc, 2, events, None, c.byref(self.handler)):
            raise OSError("Не удалось подключить сочетание клавиш macOS.")

    def set_key(self, name):
        if self.hot.value:
            self.unregister(self.hot)
            self.hot = P()
        if not name:
            return
        key, mods = [(49, 4608), (100, 0), (101, 0), (15, 4608)][SHORTCUTS.index(name)]
        if self.register(key, mods, Pair(self.signature, 1), self.dispatcher, 0, c.byref(self.hot)):
            raise OSError("Сочетание занято. Выберите другое.")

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
