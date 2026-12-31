import tempfile
import unittest
from pathlib import Path

import catalog
from bg_text import format_bg
from engine import FULL, PLAIN, phrases
from learning import Rules, changes, proposals


class SearchTests(unittest.TestCase):
    def test_examples(self):
        for spoken, name in [
            ("бран бронзабород", "Бранн Бронзобород"),
            ("тит ривэндер", "Тит Ривендер"),
            ("йог сарон", "Йогг-Сарон"),
            ("к тун", "К'Тун"),
            ("рено джексан", "Рено Джексон"),
            ("барон ривиндер", "Барон Ривендер"),
            ("малигоз", "Малигос"),
        ]:
            hits, n = catalog.by_ear(spoken)
            self.assertGreater(n, 0)
            self.assertEqual(hits[0][0], name)
            self.assertEqual(len(hits), len({h[2] for h in hits}))

    def test_exact(self):
        for query in ("2949", "Brann Bronzebeard", "бр", ""):
            self.assertEqual(catalog.by_ear(query), (catalog.search(query), 0))
        self.assertTrue(
            all(h[3] == "battlegrounds" for h in catalog.by_ear("бран бронзабород", "battlegrounds")[0])
        )

    def test_battlegrounds_filter(self):
        self.assertEqual(
            catalog.restore_names("тит ривэндер и император тауриссан", "battlegrounds"),
            "Тит Ривендер и император тауриссан",
        )

    def test_name_repair(self):
        self.assertEqual(
            catalog.restore_names("Не бран бронзабород, а тит ривэндер!"),
            "Не Бранн Бронзобород, а Тит Ривендер!",
        )
        for phrase in (
            "Там лежит топор.",
            "Рено не Джексон.",
            "Тит. Ривендер.",
            "Мама купила малигоз.",
            "Не надо дайвить.",
        ):
            self.assertEqual(catalog.restore_names(phrase), phrase)


class SlangTests(unittest.TestCase):
    def test_slang(self):
        for a, b in (
            ("Не дай вить на шестёрку.", "Не дайвить на шестёрку."),
            ("Дай вим на пятый тир.", "Дайвим на пятый тир."),
            ("Опнуть таверну?", "Апнуть таверну?"),
            ("Не будем ролить магазин.", "Не будем роллить магазин."),
            ("Собрал три плет и решил за фризить стол.", "Собрал триплет и решил зафризить стол."),
            ("Давай бафать мурлоков.", "Давай баффать мурлоков."),
        ):
            self.assertEqual(format_bg(a), b)
            self.assertEqual(format_bg(b), b)

    def test_controls(self):
        for line in [
            "Дай Вите на шестёрку.",
            "Дай вить гнездо.",
            "Три плети на столе.",
            "За фризить я не отвечаю.",
            "Надо опнуть пример.",
            "Пойдем за роллами?",
        ]:
            self.assertEqual(format_bg(line), line)


class LearningTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "local" / "corrections.json"
        self.rules = Rules(self.path)

    def test_diff(self):
        self.assertEqual(
            changes("Я взял макс на и бранна.", "Я взял Мексну и Бранна!"),
            [("макс на", "Мексну"), ("бранна", "Бранна")],
        )
        self.assertEqual(changes("Не апай таверну", "Апай таверну"), [])
        self.assertEqual(changes("Я взял карту", "Я взял новую карту."), [])
        self.assertEqual(changes("Привет!", "Привет."), [])

    def test_local(self):
        self.rules.add(
            [("дай вить", "дайвить"), ("дай вить сейчас", "дайвить прямо сейчас"), ("дайвить", "нырять")]
        )
        reloaded = Rules(self.path)
        self.assertEqual(reloaded.apply("Дай вить сейчас и дай вить."), "Дайвить прямо сейчас и дайвить.")
        self.assertEqual(
            reloaded.apply("Недай вить. Дай, вить! Дай\nвить?"), "Недай вить. Дай, вить! Дай\nвить?"
        )
        reloaded.add([("дай вить", "нырнуть")])
        self.assertEqual(len(reloaded.rows), 3)
        self.assertEqual(reloaded.apply("дай вить"), "нырнуть")
        reloaded.remove("дай вить")
        self.assertEqual(Rules(self.path).apply("дай вить"), "дай вить")

    def test_revision(self):
        self.rules.add([("фирма макс", "Максим")])
        applied = []
        first = self.rules.apply("Рядом фирма макс.", applied)
        self.assertEqual(first, "Рядом Максим.")
        self.rules.add(proposals(first, "Рядом Максима.", applied))
        self.assertEqual(self.rules.apply("Рядом фирма макс."), "Рядом Максима.")
        self.assertEqual(len(self.rules.rows), 1)

    def test_protection(self):
        for a, b in (
            ("никогда", "всегда"),
            ("не играть", "играть"),
            ("а", "б"),
            ("слово", ""),
            ("слово", "123"),
        ):
            with self.assertRaises(ValueError):
                self.rules.add([(a, b)])
        self.assertFalse(self.path.exists())
        self.path.parent.mkdir()
        self.path.write_text("invalid", encoding="utf-8")
        bad = Rules(self.path)
        self.assertTrue(bad.error)
        with self.assertRaises(ValueError):
            bad.add([("мана кост", "Манакост")])
        self.assertEqual(self.path.read_text(), "invalid")

    def test_decoder_hints(self):
        self.assertIn("Манакост".encode(), phrases(FULL, learned=["Манакост"]).splitlines())
        self.assertEqual(phrases(PLAIN, learned=["Манакост"]), b"")
