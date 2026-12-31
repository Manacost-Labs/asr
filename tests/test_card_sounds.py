from unittest import TestCase

import catalog
from context_lm import correct, shape, title_index
from engine import BG, phrases
from tools.eval_card_boundaries import examples


class CardSpans(TestCase):
    def test_screenshot_both_profiles(self):
        raw = "Бранбронзебрат один из лучших выборов на Полях сражений."
        expected = "Бранн Бронзобород один из лучших выборов на Полях сражений."
        for bg in (False, True):
            edits = []
            self.assertEqual(correct(raw, bg=bg, edits=edits), expected)
            self.assertEqual(len(edits), 1)
            self.assertEqual(edits[0].kind, "Карта")
            self.assertEqual(edits[0].undo(expected), raw)
            self.assertEqual(correct(expected, bg=bg), expected)
        self.assertEqual(correct(raw, protect=["Бранбронзебрат"]), raw)
        self.assertEqual(correct(raw, names=False), raw)

    def test_merged_and_split_names(self):
        for phrase, want in (
            ("Бранбронзебрат.", "Бранн Бронзобород."),
            ("Бран бронзе брат.", "Бранн Бронзобород."),
            ("Я хочу купить бранна бронзебрада.", "Я хочу купить Бранна Бронзоборода."),
            ("Надо поставить Бранна бронзоборода.", "Надо поставить Бранна Бронзоборода."),
            ("Милхауз мана шторм на Полях сражений.", "Миллхаус Манашторм на Полях сражений."),
            ("Бранн, бронзобород удваивает боевые кличи.", "Бранн Бронзобород удваивает боевые кличи."),
            (
                "Бран бронзе брат и Титривендр на Полях сражений.",
                "Бранн Бронзобород и Тит Ривендер на Полях сражений.",
            ),
            (
                "Бранбронзебрат один из лучших вариантов в текущем патче на Полях сражений.",
                "Бранн Бронзобород один из лучших вариантов в текущем патче на Полях сражений.",
            ),
            ("В колоду добавили Магни бронзебрат.", "В колоду добавили Магни Бронзобород."),
            ("В таверне появился Милхаусманашторм.", "В таверне появился Миллхаус Манашторм."),
            ("В таверне сегодня самоотверженаягероиня.", "В таверне сегодня Самоотверженная героиня."),
            ("В таверне бродячийкот.", "В таверне Бродячий кот."),
            ("В таверне появился корольлич.", "В таверне появился Король-лич."),
            ("Играем через мурлокаполководца.", "Играем через Мурлока-полководца."),
            ("В колоду добавил пещернуюгидру.", "В колоду добавил Пещерную гидру."),
            ("Поставь Бранабронзебрада в таверне.", "Поставь Бранна Бронзоборода в таверне."),
            (
                "Мы играем с браном бронзебродом на Полях сражений.",
                "Мы играем с Бранном Бронзобородом на Полях сражений.",
            ),
        ):
            with self.subTest(phrase=phrase):
                edits = []
                actual = correct(phrase, edits=edits)
                self.assertEqual(actual, want)
                self.assertEqual(correct(actual), actual)
                for edit in reversed(edits):
                    actual = edit.undo(actual)
                self.assertEqual(actual, phrase)

    def test_synthesized_variants(self):
        for phrase, want in (
            (
                "Бранзоборот — один из лучших выборов на Полях сражений.",
                "Бранн Бронзобород — один из лучших выборов на Полях сражений.",
            ),
            (
                "Бранн, бронзоборот, один из лучших выборов на Полях сражений.",
                "Бранн Бронзобород, один из лучших выборов на Полях сражений.",
            ),
            (
                "Мелефисент монашторм собирает механизмы в этом лобби.",
                "Миллифисент Манашторм собирает механизмы в этом лобби.",
            ),
            ("Милхаус, монашторм уже собрал триплет.", "Миллхаус Манашторм уже собрал триплет."),
            (
                "На Полях сражений мне попался Магний бранзобород.",
                "На Полях сражений мне попался Магни Бронзобород.",
            ),
            ("На Полях сражений мне нравится Бронзобород.", "На Полях сражений мне нравится Бронзобород."),
            ("Бранзоборот купил билет на концерт.", "Бранзоборот купил билет на концерт."),
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(correct(phrase, bg=True), want)

    def test_split_surname(self):
        for raw, want in (
            ("Бран заборот", "Бранн Бронзобород"),
            ("Бран за бород", "Бранн Бронзобород"),
            ("Магний бан за бород", "Магни Бронзобород"),
            ("Магни Бронзобород", "Магни Бронзобород"),
            ("Бран не за бород", "Бран не за бород"),
        ):
            self.assertEqual(correct(raw + " на Полях сражений.", bg=True), want + " на Полях сражений.")

    def test_truncated_ending(self):
        phrase = "Бранн Бранзобор это один из лучших выборов на Полях сражений."
        self.assertEqual(correct(phrase, bg=True), phrase.replace("Бранзобор", "Бронзобород"))
        for raw, want in [
            ("Бранн Бранзобор", "Бранн Бронзобород"),
            ("Бранбронзобор", "Бранн Бронзобород"),
            ("Бранн Бронзожабр", "Бранн Бронзожабр"),
            ("Мелефисент монаштером", "Миллифисент Манашторм"),
            ("Миллифисент Мехашторм", "Миллифисент Мехашторм"),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(correct(raw + " на Полях сражений."), want + " на Полях сражений.")

    def test_abstain(self):
        for example in (
            "Бранбронзебрат купил билет на концерт.",
            "На полях растет пшеница, мой брат работает агрономом.",
            "В таверне Бранн не бронзобород.",
            "Нет, мы не собираемся менять название карты.",
            "Бранбронзебрат@почта.ру в колоде.",
            "В таверне https://example.com/бранбронзебрат.",
            "В колоду добавил Алекстраза, Хранительница жизни.",
            "Бранбронзебрат купил билет. На Полях сражений есть таверна.",
            "В таверне Бранн. Бронзебрат пришёл.",
            "Бранбронзебрат42 в колоде.",
            "В колоде Бранн Бронзобород и Магни Бронзобород.",
        ):
            with self.subTest(example=example):
                self.assertEqual(correct(example), example)
        s = "В колоде морскойвеликан."
        self.assertEqual(correct(s, bg=True), s)
        self.assertEqual(correct(s), "В колоде Морской великан.")

    def test_retrieval(self):
        # Exercise the actual catalogue without depending on the order of its ID rows.
        hints = phrases(BG, forms=False).decode().splitlines()
        self.assertIn("Бранн Бронзобород", hints)
        self.assertIn("\tПещерная гидра", hints)
        self.assertNotIn("\tМорской великан", hints)
        self.assertEqual(len(set(hints)), len(hints))
        self.assertNotEqual(
            shape(catalog.sound("Бранна Бронзоборода")), shape(catalog.sound("Бранн Бронзобород"))
        )
        self.assertIn(-1, title_index()[0].values())

    def test_missing_vowel(self):
        count = 0
        for title, broken in examples():
            source = f"В колоду добавил {broken}."
            actual = correct(source)
            self.assertIn(actual, (source, f"В колоду добавил {title}."))
            count += actual != source
        self.assertGreaterEqual(count, 1450)
