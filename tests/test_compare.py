import csv
import tempfile
import unittest
import wave
from pathlib import Path

from tools import compare as app
from tools.check_bg import distance, found, tokens


class CompareTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.wav = self.directory / "35.wav"
        self.output = self.directory / "results.csv"

    def record(self, rate=16000):
        with wave.open(str(self.wav), "wb") as w:
            w.setparams((1, 2, rate, 0, "NONE", ""))
            w.writeframes(b"\x00\x80\xff\x7f" * 600)

    def test_dictionary(self):
        base, core, full, cards = app.profiles()
        self.assertEqual(list(map(len, (base, core, full, cards))), [0, 64, 508, 14841])
        for phrase in ("Поля сражений", "апать таверну", "дайвить"):
            self.assertIn(phrase, core)
            self.assertIn(phrase, full)

    def test_compare_four_profiles(self):
        self.record()
        inputs = []

        def fake(model, vad, path, score, pcm):
            words = path.read_text(encoding="utf-8").splitlines()
            inputs.append((len(words), pcm))
            return f"Текст {len(words)}"

        self.assertEqual(app.compare(self.directory, self.output, None, None, 0.5, fake), 1)
        self.assertEqual([x[0] for x in inputs], [0, 64, 508, 14841])
        self.assertEqual(len(set(x[1] for x in inputs)), 1)
        with self.output.open(encoding="utf-8-sig", newline="") as src:
            header, row = list(csv.reader(src, delimiter=";"))
        self.assertEqual(row[0], "35")
        self.assertEqual(len(row), len(header))
        self.assertEqual(row[4:], ["Текст 0", "Текст 64", "Текст 508", "Текст 14841"])
        with self.assertRaises(FileExistsError):
            app.compare(self.directory, self.output, None, None, 0.5, fake)

    def test_empty_directory(self):
        with self.assertRaises(ValueError):
            app.compare(self.directory, self.output, None, None, 0.5)

    def test_reject_sample_rate(self):
        self.record(44100)
        with self.assertRaises(ValueError):
            app.read_pcm(self.wav)

    def test_truncated(self):
        self.record()
        self.wav.write_bytes(self.wav.read_bytes()[:-32])
        with self.assertRaises(ValueError):
            app.read_pcm(self.wav)

    def test_errors(self):
        self.assertFalse(found("дай Вите", tokens("Дайвите на пятёрку")))
        self.assertFalse(found("не апай таверну", tokens("Апай таверну")))
        self.assertEqual(distance(tokens("Сейчас не дайвим"), tokens("Сейчас дайвим")), 1)

    def test_cases(self):
        with (app.ROOT / "data/bg_test.csv").open(encoding="utf-8-sig", newline="") as f:
            header, *rows = csv.reader(f, delimiter=";")
        self.assertEqual([int(r[0]) for r in rows], list(range(1, 51)))
        for r in rows:
            self.assertEqual(len(header), len(r))
            for part in r[3].split("/"):
                self.assertTrue(found(part, tokens(r[2])))
