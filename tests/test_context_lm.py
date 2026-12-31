from unittest import TestCase
from unittest.mock import patch

import context_lm as lm
from bg_text import format_bg, format_russian


class PhraseModel(TestCase):
    def test_masked_probabilities(self):
        net = lm.model()
        self.assertIsNotNone(net)
        a = net.predict(["пробуем"], ["на", "шестой", "тир"])
        b = net.predict(["пробуем"], ["на", "педаль"])
        self.assertAlmostEqual(sum(a.values()), 1)
        self.assertGreater(a["дайвить"], b["дайвить"] + 0.6)
        self.assertGreater(b["обычное"], a["обычное"])
        self.assertLess(lm.MODEL.stat().st_size, 128 * 1024)

    def test_both_sides(self):
        for phrase, want in [
            ("В колоду добавил Лероя Джейкинса.", "В колоду добавил Лироя Дженкинса."),
            (
                "Рагнарас может попасть прямо в героя противника.",
                "Рагнарос может попасть прямо в героя противника.",
            ),
            ("Поставь титаривендера на край стола.", "Поставь Тита Ривендера на край стола."),
            ("Бармин Боб предлагает драконов.", "Бармен Боб предлагает драконов."),
            ("Мы будем фрезить эту пару в таверне.", "Мы будем фризить эту пару в таверне."),
            ("Бранн удваивает боевые отличия существ", "Бранн удваивает боевые кличи существ"),
            ("Не давить сразу на шестой тир.", "Не дайвить сразу на шестой тир."),
            ("В таверне пора ролить до пары", "В таверне пора роллить до пары"),
        ]:
            self.assertEqual(lm.correct(phrase), want)
            self.assertEqual(lm.correct(want), want)

    def test_ordinary_and_no_cross_sentence(self):
        for s in [
            "Рагнарас купил билет на концерт.",
            "Иван Бармин Боб работает в офисе.",
            "Рагнарас.",
            "Не давить на человека.",
            "Не давить на педаль. На шестой тир.",
            "Бармин Боб. Предлагает драконов.",
            "Заказали роллы на ужин.",
            "Не ставь Титари. Вендера на край стола.",
            "Нельзя давить сразу на кнопку в таверне.",
            "В колоду добавил Лероя не Джейкинса.",
            "Поставь титаривендера@пример.рф на край стола.",
            "На кухне будем фрезить эту пару досок для таверны.",
            "Титари\nВендера на край стола.",
            "В колоду добавил Лероя 5 Джейкинса.",
        ]:
            self.assertEqual(lm.correct(s), s)

    def test_disabled_scopes_and_user_choice(self):
        card = "В колоду добавил Лероя Джейкинса."
        phrase = "Не давить сразу на шестой тир."
        self.assertEqual(lm.correct(card, bg=True), card)
        self.assertEqual(lm.correct(card, names=False), card)
        self.assertEqual(lm.correct(phrase, slang=False), phrase)
        self.assertEqual(lm.correct(card, protect=["Лероя Джейкинса"]), card)
        custom = "В таверне Бармин Боб TV предлагает драконов."
        self.assertEqual(lm.correct(custom, protect=["Бармин Боб TV"]), custom)
        with patch("context_lm.model", return_value=None):
            self.assertEqual(lm.correct(card), card)
        with patch.object(lm.model(), "predict", return_value={"обычное": 0.99}):
            self.assertEqual(lm.correct(card), card)
            self.assertEqual(lm.correct(phrase), phrase)

    def test_keep_all_catalogue_names(self):
        names = {row[0] for row in lm.catalog.rows()}
        changed = []
        for name in sorted(names):
            phrase = f"В колоду добавил {name}."
            actual = lm.correct(lm.catalog.restore_names(format_bg(format_russian(phrase))))
            if lm.catalog.normalize(actual) != lm.catalog.normalize(phrase):
                changed.append((name, actual))
        self.assertEqual(changed, [])

    def test_positions(self):
        s = "🎤 В колоду добавил Лероя Джейкинса. Бармин Боб предлагает драконов."
        edits = []
        result = lm.correct(s, edits=edits)
        self.assertEqual(len(edits), 2)
        for e in reversed(edits):
            result = e.undo(result)
        self.assertEqual(result, s)
        with self.assertRaises(ValueError):
            edits[0].undo("изменено")
