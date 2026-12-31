from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import adaptive
from context_lm import correct, model, special_names


class LocalAdaptation(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "personal_model.json"
        self.m = adaptive.PersonalModel(self.path)
        self.text = "В таверне пора крутить до триплета."
        self.item = adaptive.sample(self.text, "крутить", "роллить", True)

    def apply(self, s):
        return correct(s, bg=True, personal=self.m)

    def test_learning_and_unlearning(self):
        self.assertEqual(self.apply(self.text), self.text)
        self.m.train([self.item])
        stored = self.path.read_text(encoding="utf-8")
        self.assertNotIn("таверне", stored)
        self.assertNotIn("триплета", stored)
        self.m = adaptive.PersonalModel(self.path)
        self.assertEqual(
            self.apply("В таверне можно крутить до триплета."), "В таверне можно роллить до триплета."
        )
        for s in (
            "Крутить руль автомобиля.",
            "В таверне пора крутить руль.",
            "Крутить.",
            "В таверне пора. Крутить руль.",
            "В таверне пора крутить@пример.ру до триплета.",
        ):
            self.assertEqual(self.apply(s), s)
        self.assertEqual(correct(self.text, bg=False, personal=self.m), self.text)
        self.assertEqual(correct(self.text, protect=["крутить"], bg=True, personal=self.m), self.text)
        self.m.remove(self.m.rows[0])
        self.assertEqual(self.apply(self.text), self.text)
        self.assertEqual(adaptive.PersonalModel(self.path).rows, [])

    def test_training_updates_weights_with_more_than_one_context(self):
        self.m.train([self.item])
        old = self.m.rows[0].weights.copy()
        more = "В таверне можно крутить до пары."
        self.assertEqual(self.apply(more), more)
        self.m.train([adaptive.sample(more, "крутить", "роллить", True)])
        self.assertNotEqual(old, self.m.rows[0].weights)
        self.assertEqual(len(self.m.rows), 1)
        self.assertEqual(self.m.rows[0].count, 2)
        self.assertEqual(self.apply(more), more.replace("крутить", "роллить"))
        self.assertEqual(self.apply(self.text), self.text.replace("крутить", "роллить"))

    def test_multiple_senses(self):
        other = "В колоде мага стоит крутить заклинания."
        self.m.train([self.item, adaptive.sample(other, "крутить", "перебирать", True)])
        self.assertEqual(self.apply(other), other.replace("крутить", "перебирать"))
        self.assertEqual(self.apply(self.text), self.text.replace("крутить", "роллить"))
        self.m.train([adaptive.sample(other, "крутить", "искать", True)])
        self.assertEqual(self.apply(other), other.replace("крутить", "искать"))
        self.assertEqual(len(self.m.rows), 2)

    def test_declined_auto_edit(self):
        s = "В таверне пора ролить до пары."
        edits = []
        revised = correct(s, bg=True, edits=edits)
        self.assertNotEqual(revised, s)
        rows = adaptive.lessons(revised, s, edits, True)
        self.m.train(list(rows.values()))
        self.assertEqual(self.apply(s), s)
        self.m.remove(self.m.rows[0])
        self.assertEqual(self.apply(s), revised)

    def test_safety_and_corruption(self):
        for phrase in ("крутить", "В таверне крутить и крутить."):
            self.assertIsNone(adaptive.sample(phrase, "крутить", "роллить", True))
        with self.assertRaises(ValueError):
            adaptive.sample("Не крутить до пары.", "Не крутить", "роллить", True)
        self.path.write_text("broken")
        failed = adaptive.PersonalModel(self.path)
        self.assertTrue(failed.error)
        with self.assertRaises(ValueError):
            failed.train([self.item])
        self.assertEqual(self.path.read_text(), "broken")
        self.m.train([self.item])
        with patch("pathlib.Path.replace", side_effect=OSError):
            with self.assertRaises(OSError):
                self.m.remove(self.m.rows[0])
        self.assertEqual(len(self.m.rows), 1)

    def test_vowel_reduction(self):
        for raw, actual in (
            ("Латхиба", "Лотхиба"),
            ("Кильтузат", "Кел'Тузад"),
            ("Дрожеглота", "Дрыжеглота"),
            ("Зельякса", "Зиллиакса"),
            ("Мюлхаус Монашторм", "Миллхаус Манашторм"),
        ):
            phrase = f"В колоду добавил {raw}."
            self.assertEqual(correct(phrase), phrase.replace(raw, actual))
            self.assertEqual(correct(phrase, names=False), phrase)
            self.assertEqual(correct(f"На концерте выступил {raw}."), f"На концерте выступил {raw}.")
        self.assertEqual(correct("В колоду добавил Латхиба.", bg=True), "В колоду добавил Латхиба.")

    def test_card_and_slang(self):
        for a, b in (
            ("В колоду добавил кел тузада.", "В колоду добавил Кел'Тузада."),
            ("В руке у нас йог сарона.", "В руке у нас Йогг-Сарона."),
            ("Я играю за героя Милхаус Манашторм.", "Я играю за героя Миллхаус Манашторм."),
            (
                "Титри Вендера так важен для композиции зверей.",
                "Тит Ривендер так важен для композиции зверей.",
            ),
            ("В таверне ищу Калес госа.", "В таверне ищу Калесгоса."),
            ("Пора бафать крайних существ.", "Пора баффать крайних существ."),
            ("В таверне Барминьбуп прячет пиратов.", "В таверне Бармен Боб прячет пиратов."),
            ("У зверя с предсмертным крипом.", "У зверя с предсмертным хрипом."),
            ("Нельзя давить на пятёрку в школе.", "Нельзя давить на пятёрку в школе."),
            ("В старых сборках паладина был Зелекс.", "В старых сборках паладина был Зиллиакс."),
            ("Не будем крутить руль.", "Не будем крутить руль."),
        ):
            with self.subTest(a=a):
                self.assertEqual(correct(a), b)
                self.assertEqual(correct(b), b)
        self.assertGreater(len(special_names()), 100)
        self.assertEqual(len(model().labels), 23)
