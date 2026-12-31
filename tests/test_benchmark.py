from array import array
from io import BytesIO
from unittest import TestCase
from unittest.mock import MagicMock, patch

from benchmark import Reading, Trial, compare, recommend, signal_info
from engine import write_frame


class MicrophoneTest(TestCase):
    def test_alignment(self):
        self.assertEqual(compare("Ёжик, тут!", "ежик тут").wer, 0)
        self.assertEqual(compare("апать таверну", "опать таверну").differences, ("апать → опать",))
        self.assertEqual(compare("не апать таверну", "апать таверну").differences, ("пропуск «не»",))
        self.assertEqual(compare("тир", "шестой тир").differences, ("лишнее «шестой»",))
        self.assertEqual(compare("раз", "раз два три").wer, 2)
        self.assertEqual(compare("битва боб", "").wer, 1)
        for ref in ("...", "я " * 101):
            with self.assertRaises(ValueError):
                compare(ref, "битва")

    def test_signal(self):
        for pcm in (bytes(700), bytes(32000)):
            with self.assertRaises(ValueError):
                signal_info(pcm)
        for value, text in [(120, "Тихий"), (-32768, "Перегрузка"), (4000, "")]:
            peak, warning = signal_info(array("h", [value] * 16000).tobytes())
            self.assertLessEqual(peak, 0)
            self.assertEqual(warning.split(".")[0].split(" ")[0], text)

    def test_prefer_fewer_errors(self):
        def pair(time, text):
            return Reading("", text, time, 1, 1, 1), compare("апать", text)

        self.assertFalse(recommend(pair(1, "апать"), pair(0.1, "опать")))
        self.assertTrue(recommend(pair(0.1, "опать"), pair(1, "апать")))
        self.assertFalse(recommend(pair(1, "апать"), pair(0.98, "апать")))
        self.assertTrue(recommend(pair(1, "апать"), pair(0.8, "апать")))
        self.assertIsNone(recommend(pair(1, "апать"), pair(1, "")))

    def test_devices_and_fallback(self):
        def process(status, counts):
            data = BytesIO()
            write_frame(data, b"R", status)
            if status == b"cuda":
                write_frame(data, b"I", b"NVIDIA Test")
            write_frame(data, b"T", b"warm")
            for n in range(3):
                write_frame(data, b"G", b"1 1 0")
                write_frame(data, b"T", b"test")
                write_frame(data, b"G", counts)
            data.seek(0)
            manager = MagicMock()
            proc = manager.__enter__.return_value
            proc.stdout = data
            proc.stdin = BytesIO()
            return manager

        for status, usage, success in [
            (b"cuda", b"2 9 0", True),
            (b"cuda", b"1 3 0", False),
            (b"cuda", b"2 1 0", False),
            (b"cuda", b"2 9 1", False),
            (b"cpu-parity", b"2 9 0", False),
        ]:
            cpu = process(b"", b"1 1 0")
            gpu = process(status, usage)
            t = Trial()
            with (
                patch("benchmark.subprocess.Popen", side_effect=[cpu, gpu]),
                patch("benchmark.time.perf_counter", side_effect=[0, 5, 10, 12, 20, 23] * 2),
            ):
                t.run(b"audio", b"slang", 8, True)
            events = list(iter(t.events.get, ("done", None)))
            results = [v for k, v in events if k == "result"]
            self.assertEqual(results[0].seconds, 3)
            self.assertEqual(len(results), 2 if success else 1)
            self.assertEqual(any(k == "skip" for k, v in events), not success)
            if success:
                self.assertEqual(
                    cpu.__enter__.return_value.stdin.getvalue(),
                    gpu.__enter__.return_value.stdin.getvalue()[5:],
                )

    def test_no_launch_after_cancel(self):
        t = Trial()
        t.stop()
        with patch("benchmark.subprocess.Popen") as popen:
            t.run(bytes(32000), b"", 4, True)
            popen.assert_not_called()
        self.assertEqual(t.events.get(), ("done", None))
