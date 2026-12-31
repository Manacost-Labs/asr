"""Inspect native text events without targeting an application or posting keys."""

import ctypes as c
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from native import Input, Mac, Windows, unicode_chunks


class LiteralInputTests(unittest.TestCase):
    def test_control_keys_are_not_typed(self):
        for phrase in ("", " ", "нет\r", "текст\nещё", "пуск\t", "нет\x00", "а" * 1001):
            self.assertEqual(list(unicode_chunks(phrase)), [])

    def test_windows_utf16(self):
        target = (1, 2, 3)
        os = SimpleNamespace(target=lambda: target, modifiers=lambda: False)
        events = []

        def send(n, batch, size):
            self.assertEqual(size, c.sizeof(Input))
            self.assertEqual(size, 40 if c.sizeof(c.c_void_p) == 8 else 28)
            for e in batch:
                self.assertEqual((e.kind, e.data.keys.vk), (1, 0))
                events.append((e.data.keys.scan, e.data.keys.flags))
            return n

        os.send = send
        phrase = "Не апай 🎤 таверну, а ролль."
        self.assertTrue(Windows.type_text(os, target, phrase))
        self.assertEqual([f for _, f in events], [4, 6] * (len(events) // 2))
        self.assertEqual(
            b"".join(k.to_bytes(2, "little") for k, _ in events[::2]), phrase.encode("utf-16-le")
        )

    def test_mac_unicode(self):
        target = SimpleNamespace(pid=27)
        os = SimpleNamespace(
            target=lambda: target,
            modifiers=lambda: False,
            make=Mock(side_effect=[50, 51]),
            set_flags=Mock(),
            post=Mock(),
            drop=Mock(),
        )
        events = []
        os.set_unicode = lambda event, n, data: events.append((event, n, bytes(data).decode("utf-16-le")))
        self.assertTrue(Mac.type_text(os, target, "Я 🎤"))
        self.assertEqual(events, [(50, 4, "Я 🎤"), (51, 4, "Я 🎤")])
        self.assertEqual(os.drop.call_count, 2)
        self.assertEqual(os.post.call_count, 2)

    def test_stop_after_focus_change(self):
        target = (1, 2, 3)
        os = SimpleNamespace(
            target=Mock(side_effect=[target, None]), modifiers=lambda: False, send=Mock(return_value=16)
        )
        self.assertFalse(Windows.type_text(os, target, "Длинная фраза"))
        self.assertEqual(os.send.call_count, 1)
        os.target = lambda: target
        os.modifiers = lambda: True
        self.assertFalse(Windows.type_text(os, target, "Привет"))
        self.assertFalse(Mac.type_text(os, target, "Привет"))
        self.assertEqual(os.send.call_count, 1)
