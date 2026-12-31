import unittest

from bg_text import format_bg, format_russian
from catalog import restore_names
from engine import BG, FULL, PLAIN, RUSSIAN, phrases


class QualityTests(unittest.TestCase):
    def test_domain_boundaries(self):
        for phrase in (
            "Давить на пятёрку.",
            "Дай Вите второй наушник.",
            "Сборка шкафа. Давим на шестёрку.",
            "Роллы на ужин.",
            "Не надо давить на коллег.",
            "Давить на газ.",
            "Опять таверну закрыли.",
            "Это боевой ключ от шкафа.",
            "Пара монет на столе.",
        ):
            self.assertEqual(format_bg(phrase), phrase)

    def test_context_and_inflections(self):
        for phrase, target in [
            ("Я паю таверну.", "Я апаю таверну."),
            ("Не опнули таверну?", "Не апнули таверну?"),
            ("Если стол позволяет, давим на пятёрку.", "Если стол позволяет, дайвим на пятёрку."),
            ("Не давить на шестой тир.", "Не дайвить на шестой тир."),
            ("Не будем доявить на шестой тир.", "Не будем дайвить на шестой тир."),
            ("Бафнули дракона.", "Баффнули дракона."),
            ("Фрисим магазин.", "Фризим магазин."),
            ("Сборка не будет скилиться.", "Сборка не будет скейлиться."),
            ("Роллем, пока не найдём триплет.", "Роллим, пока не найдём триплет."),
            ("Не раллить до последней монеты.", "Не роллить до последней монеты."),
            ("Сработал боевой ключ существа.", "Сработал боевой клич существа."),
            ("На мулигане не оставляем ре мувал в руке.", "На муллигане не оставляем ремувал в руке."),
            ("Вин рейт колоды растёт.", "Винрейт колоды растёт."),
        ]:
            with self.subTest(phrase=phrase):
                self.assertEqual(format_bg(phrase), target)
                self.assertEqual(format_bg(target), target)

    def test_general(self):
        for phrase, expected in [
            ("Из за погоды не пойдём ,ладно?", "Из-за погоды не пойдём, ладно?"),
            ("Кто нибудь говорит по русски?", "Кто-нибудь говорит по-русски?"),
            ("Всё таки я не согласен.", "Всё-таки я не согласен."),
            (
                "12,5 и 3.14.\nНе трогай URL https://example.org",
                "12,5 и 3.14.\nНе трогай URL https://example.org",
            ),
            ("Из\nза угла.", "Из\nза угла."),
            ("Не знаю, что это за карта.", "Не знаю, что это за карта."),
        ]:
            self.assertEqual(format_russian(phrase), expected)
            self.assertEqual(format_russian(expected), expected)

    def test_profiles(self):
        self.assertEqual(phrases(RUSSIAN), b"")
        self.assertEqual(phrases(RUSSIAN, "Манакост", ["Варшава"]).decode(), "Манакост\nВаршава")
        self.assertEqual(phrases(PLAIN, "Манакост"), b"")
        full = phrases(FULL).decode().splitlines()
        self.assertIn("на муллигане", full)
        self.assertNotIn("на муллигане", phrases(BG, forms=False).decode().splitlines())
        self.assertIn("не апаем", full)

    def test_proper_names(self):
        for phrase, expected in [
            ("Тид Ревендер", "Тит Ривендер"),
            ("Не продавай тита ревендера!", "Не продавай Тита Ривендера!"),
            ("С бароном ривэндером", "С Бароном Ривендером"),
            ("Тит не Ревендер", "Тит не Ревендер"),
            ("Тита ревендером", "Тита ревендером"),
        ]:
            self.assertEqual(restore_names(phrase), expected)
