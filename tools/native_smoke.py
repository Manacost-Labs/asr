"""Check OS registration and local delivery without synthesizing system keystrokes."""

import ctypes as c
import sys
import time

from PySide6.QtWidgets import QApplication, QWidget

from native import SHORTCUTS, I, P, Pair, U, bind, install


def emit_mac(adapter, kind, number=1):
    carbon = c.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")
    create = bind(carbon, "CreateEvent", I, P, U, U, c.c_double, U, c.POINTER(P))
    param = bind(carbon, "SetEventParameter", I, P, U, U, U, P)
    dispatch = bind(carbon, "SendEventToEventTarget", I, P, P)
    release = bind(carbon, "ReleaseEvent", None, P)
    event = P()
    assert create(None, int.from_bytes(b"keyb", "big"), kind, 0, 0, c.byref(event)) == 0
    try:
        tag = Pair(adapter.signature, number)
        assert param(event, 0x2D2D2D2D, 0x686B6964, 8, c.byref(tag)) == 0
        assert dispatch(event, adapter.dispatcher) == 0
    finally:
        release(event)


def main():
    app = QApplication([])
    owner = QWidget()
    seen = []
    adapter = install(owner, seen.append)
    try:
        adapter.set_key(SHORTCUTS[0])
        if sys.platform == "win32":
            post = bind(adapter.lib, "PostMessageW", I, P, U, c.c_size_t, c.c_ssize_t)
            assert post(adapter.owner, 0x0312, 0x4D41, (32 << 16) | 6)
        elif sys.platform == "darwin":
            emit_mac(adapter, 5)
            emit_mac(adapter, 6)
        end = time.monotonic() + 2
        while len(seen) < 2 and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.005)
        assert seen == ["down", "up"], seen
        # Register several commands together. A duplicate must leave the others usable.
        errors = adapter.set_keys(
            {
                "hold": SHORTCUTS[0],
                "toggle": "Ctrl + Alt + Space",
                "paste": "Ctrl + Shift + F8",
                "edit": "Ctrl + Shift + F9",
                "copy": SHORTCUTS[0],
            }
        )
        assert list(errors) == ["copy"], errors
        for number in [2, 3, 4]:
            if sys.platform == "win32":
                assert post(adapter.owner, 0x0312, 0x4D40 + number, 0)
            else:
                emit_mac(adapter, 5, number)
                emit_mac(adapter, 6, number)
            for _ in range(4):
                app.processEvents()
        assert seen == ["down", "up", "toggle", "paste", "edit"], seen
        adapter.set_key(None)
        print("Shortcut registered, dispatched to app, released and unregistered")
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
