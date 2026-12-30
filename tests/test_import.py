import tempfile
import threading
import unittest
import wave
from pathlib import Path

from engine import transcribe_file


class AudioImportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "Аудио пример.wav"
        with wave.open(str(self.path), "wb") as w:
            w.setparams((2, 2, 48000, 0, "NONE", ""))
            w.writeframes(bytes(48000 * 4 * 5))
        self.stop = threading.Event()
        self.steps = []
        self.parts = []

    def exchange(self, code, block):
        self.steps.append((code, len(block)))
        return {b"B": "фраза", b"E": "итог"}.get(code)

    def test_resample(self):
        kind, data = transcribe_file(self.path, b"abc", self.stop, self.exchange, self.parts.append)
        self.assertEqual(kind, "file_done")
        self.assertEqual(data[0], "фраза фраза фраза итог")
        self.assertAlmostEqual(data[1], 5, places=2)
        self.assertEqual(self.steps[0], (b"D", 3))
        self.assertEqual(self.steps[-1], (b"E", 0))
        self.assertTrue(all(0 < s <= 64000 for c, s in self.steps if c == b"B"))

    def test_cancel(self):
        kind, _ = transcribe_file(self.path, b"", self.stop, self.exchange, lambda event: self.stop.set())
        self.assertEqual(kind, "file_cancel")
        self.assertEqual([x[0] for x in self.steps], [b"D", b"B", b"X"])

    def test_bad_file(self):
        self.path.write_bytes(b"not audio")
        kind, _ = transcribe_file(self.path, b"", self.stop, self.exchange, self.parts.append)
        self.assertEqual(kind, "file_error")
        self.assertFalse(self.steps)
