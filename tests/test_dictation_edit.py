import unittest
from unittest.mock import patch

import catalog
from dictation_edit import polish
from engine import BG, phrases
from punctuate import MODEL, model
from speech_cleanup import clean_speech


class DictationEditingTests(unittest.TestCase):
    def test_questions_and_clauses(self):
        for before, after in (
            ("мы забрали Кел'Тузада но не нашли пару", "Мы забрали Кел'Тузада, но не нашли пару."),
            ("пришли пожалуйста документы на почту", "Пришли, пожалуйста, документы на почту."),
            (
                "я хочу сделать приложение которое будет работать",
                "Я хочу сделать приложение, которое будет работать.",
            ),
            ("ты будешь апать таверну или роллить", "Ты будешь апать таверну или роллить?"),
            ("можешь помочь с этим", "Можешь помочь с этим?"),
            ("привет как дела", "Привет, как дела?"),
            ("когда выйдет патч", "Когда выйдет патч?"),
            ("почему мы не апаем таверну", "Почему мы не апаем таверну?"),
            ("я хочу знать когда выйдет патч", "Я хочу знать, когда выйдет патч."),
            ("подскажи как собрать триплет", "Подскажи, как собрать триплет."),
            ("мы апаем таверну потому что есть золото", "Мы апаем таверну, потому что есть золото."),
            ("я думаю что надо роллить но не сейчас", "Я думаю, что надо роллить, но не сейчас."),
            ("если есть золото то можно апнуть таверну", "Если есть золото, то можно апнуть таверну."),
            (
                "мы нашли триплет теперь можно апнуть таверну",
                "Мы нашли триплет. Теперь можно апнуть таверну.",
            ),
            ("я хочу апнуть таверну что делать дальше", "Я хочу апнуть таверну. Что делать дальше?"),
            ("мы уже в игре\n\nкогда будет патч", "Мы уже в игре.\n\nКогда будет патч?"),
        ):
            with self.subTest(before=before):
                self.assertEqual(polish(before), after)
                self.assertEqual(polish(after), after)

    def test_repairs(self):
        for before, after in (
            ("мы мы роллим роллим таверну", "Мы роллим таверну."),
            (
                "я хочу я хочу апнуть таверну на пятом нет на шестом ходу",
                "Я хочу апнуть таверну на шестом ходу.",
            ),
            ("я хочу на пятом ходу нет на шестом апнуть таверну", "Я хочу на шестом ходу апнуть таверну."),
            ("встретимся в пятницу, нет, в субботу", "Встретимся в субботу."),
            (
                "поставь Бранна Бронзоборода, точнее Тита Ривендера на край стола",
                "Поставь Тита Ривендера на край стола.",
            ),
            ("возьми три нет четыре карты", "Возьми четыре карты."),
            ("на столе 5 вернее 6 существ", "На столе 6 существ."),
            ("мы будем роллить нет точнее апать таверну", "Мы будем апать таверну."),
        ):
            with self.subTest(before=before):
                self.assertEqual(polish(before), after)

    def test_limits_and_opt_out(self):
        self.assertTrue(model())
        self.assertLess(MODEL.stat().st_size, 32 * 1024)
        self.assertEqual(polish("мы мы дома", repairs=False), "Мы мы дома.")
        self.assertEqual(polish("мы мы дома", punctuate=False), "мы дома")
        self.assertEqual(polish("мы мы дома", personal=["мы мы"]), "мы мы дома.")
        with patch("punctuate.model", return_value=None):
            self.assertEqual(polish("мы мы дома"), "мы дома")

    def test_no_loss(self):
        for sample in (
            "Нет, нет, очень очень важно не продать Кел'Тузада.",
            "Я не несу карту и не хочу менять колоду.",
            "У меня сегодня нет завтра будет.",
            "Не на пятом, а на шестом ходу.",
            "Контакты https://example.com/да/да и me@example.com",
            "Цена 3.14. Версия 2.0.",
            "Очень очень давно. Да да. Нет нет.",
            "Я сказал «я я» два раза.",
            "В колоде два два три.",
            "Проверь карту Мргл мргл ня ня.",
            "Нужно лучше и точнее описать механики БГ.",
            "Не апать таверну, пока не найдём пару.",
        ):
            with self.subTest(sample=sample):
                self.assertEqual(polish(sample), sample)

    def test_catalogue_and_game_hints(self):
        for source in (catalog.card_lines(), phrases(BG, forms=False).decode()):
            for line in source.splitlines():
                sentence = f"Я выбрал {line.strip()} для следующего хода."
                self.assertEqual(polish(clean_speech(sentence)), sentence)

    def test_repeated_input_is_bounded(self):
        self.assertEqual(polish("я " * 5000 + "играю"), "Я играю.")
