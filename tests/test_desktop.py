import io
import unittest
from array import array

from engine import BG, FULL, LIMIT, PROFILES, Capture, phrases, receive
from tools.smoke import frame


class FakeMic:
    def __init__(self, **options):
        self.options = options
        self.closed = False

    def start(self, chunks):
        self.chunks = chunks

    def close(self):
        self.closed = True


class DesktopTests(unittest.TestCase):
    def setUp(self):
        self.queue = []
        self.mic = Capture(lambda code, data=b"": self.queue.append((code, data)))
        self.mic.start(b"test", FakeMic)
        self.device = self.mic.device

    def test_sizes(self):
        self.assertEqual([len(phrases(p, forms=False).splitlines()) for p in PROFILES], [14841, 3815, 64, 0, 0])

    def test_once(self):
        self.assertEqual(self.device.options["sample_rate"], 16000)
        self.assertEqual(self.device.options["nchannels"], 1)
        self.device.chunks.send(array("h", [1200] * 4400))
        self.assertTrue(self.mic.stop())
        self.assertFalse(self.mic.stop())
        self.assertTrue(self.device.closed)
        self.assertEqual([x[0] for x in self.queue], [b"S", b"A", b"F"])

    def test_escape(self):
        self.device.chunks.send(array("h", [0] * 5000))
        self.mic.stop(True)
        self.device.chunks.send(array("h", [1] * 100))
        self.assertEqual([x[0] for x in self.queue], [b"S", b"A", b"X"])

    def test_empty(self):
        self.assertFalse(self.mic.stop())
        self.assertEqual(self.queue[-1][0], b"X")

    def test_limit(self):
        self.mic.size = LIMIT - 2
        self.device.chunks.send(array("h", [1] * 100))
        self.assertEqual(len(self.queue[-1][1]), 2)
        self.assertTrue(self.mic.stop())

    def test_fail_closed(self):
        class Broken(FakeMic):
            def start(self, chunks):
                raise OSError("permission denied")

        self.mic.stop()
        with self.assertRaises(OSError):
            self.mic.start(b"", Broken)
        self.assertIsNone(self.mic.device)
        self.assertEqual(self.queue[-1][0], b"X")

    def test_protocol(self):
        payload = "Не апай таверну".encode()
        self.assertEqual(receive(io.BytesIO(frame(b"T", payload)), b"T"), payload.decode())
        with self.assertRaises(RuntimeError):
            receive(io.BytesIO(frame(b"T", payload)[:-1]), b"T")

    def test_personal(self):
        _, full, basic, russian, none = list(PROFILES)
        self.assertEqual(len(phrases(full, "дайвить\nАпать таверну\nМой термин", forms=False).splitlines()), 3816)
        self.assertEqual(phrases(none, "Бранн"), b"")
        with self.assertRaises(ValueError):
            phrases(basic, "\n".join(f"карта {i}" for i in range(1001)))

    def test_spoken_forms(self):
        """GigaAM takes declined names. The tiers in front of them are part of the worker protocol."""
        full, bg = (phrases(p, forms=True).decode().split("\n") for p in (FULL, BG))
        self.assertGreater(len(full), 60000)
        self.assertGreater(len(bg), 15000)
        for hints in (full, bg):
            self.assertIn("\tБранна Бронзоборода\t", ["\t" + h.lstrip("\t") for h in hints])
            self.assertIn("не апаем", hints)
            # Mechanics are not cards, they come from the strings of the game.
            self.assertIn("хрономальная таверна", [h.strip() for h in hints])
            self.assertIn("хронума", [h.strip() for h in hints])
            self.assertIn("ОТК=отэка", hints)
        # Cards of the current game are marked, their short names are added.
        self.assertGreater(sum(h.startswith("\t\t\t") for h in bg), 1000)
        self.assertGreater(sum(h.startswith("\t\t\t") and " " not in h for h in bg), 300)
        self.assertLess(max(len(h) - len(h.lstrip("\t")) for h in full), 5)
        self.assertIn("\tМорского великана\t", ["\t" + h.lstrip("\t") for h in full])
        self.assertLess(len("\n".join(full).encode()), 8 << 20)
        self.assertEqual(phrases("Без подсказок", "Бранн", forms=True), b"")

    def test_bg_typography(self):
        from bg_text import format_bg

        self.assertEqual(
            format_bg("На полях сражений мы не будем опать таверну."),
            "На Полях сражений мы не будем апать таверну.",
        )
        for line in [
            "Опять таверну закрыли.",
            "Дай Вите второй наушник.",
            "Не надо дайвить.",
            "Снова копать таверну?",
            "Не апай таверну.",
            "Опать в этом примере.",
            "Нужно опаять контакты.",
            "Опять в таверну?",
            "Запаять таверну из жести.",
        ]:
            self.assertEqual(format_bg(line), line)
        self.assertEqual(format_bg("Опать таверну?"), "Апать таверну?")
        self.assertEqual(format_bg("Беру карту и ролью дальше."), "Беру карту и роллю дальше.")
        self.assertEqual(format_bg("Я ролью до пары."), "Я роллю до пары.")
        for line in ["Он доволен своей ролью в команде.", "С этой ролью дальше не справиться."]:
            self.assertEqual(format_bg(line), line)

    def test_upgrade_transcriptions(self):
        from bg_text import format_bg

        for phrase in ("опать", "опаять", "апать"):
            text = f"Сегодня не будем {phrase} таверну."
            fixed = format_bg(text)
            self.assertEqual(fixed, "Сегодня не будем апать таверну.")
            self.assertEqual(format_bg(fixed), fixed)

    def test_game_context_is_local(self):
        from bg_text import format_bg

        self.assertEqual(
            format_bg("На полях сражения мы не будем опать таверну. Сейчас лучше собрать триплет."),
            "На Полях сражений мы не будем апать таверну. Сейчас лучше собрать триплет.",
        )
        self.assertEqual(format_bg("На полях сражения собери триплет."), "На Полях сражений собери триплет.")
        for line in [
            "На полях сражения остались следы.",
            "Покинули пределы поля сражения. Он собрал триплет.",
            "Собери триплет. На полях сражения остались следы.",
            "На поле сражения возвели таверну.",
        ]:
            self.assertEqual(format_bg(line), line)
