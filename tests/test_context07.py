from unittest import TestCase

from bg_text import format_bg


class ContextTest(TestCase):
    def test_slang_near_tiers(self):
        for raw, expected in [
            ("Не доявить на шестой этир", "Не дайвить на шестой тир"),
            ("Дай вить на пятый этир", "Дайвить на пятый тир"),
            ("Аптаверне за две монеты", "Ап таверны за две монеты"),
            ("Не опнули тавернув", "Не апнули таверну"),
            ("Не ставь провокацию рядом с Пранном", "Не ставь провокацию рядом с Бранном"),
        ]:
            self.assertEqual(format_bg(raw), expected)
            self.assertEqual(format_bg(expected), expected)

    def test_no_unanchored_guesses(self):
        for line in [
            "Мария Пранн написала статью. В таверне тихо.",
            "Здесь был Пранн. Его провокация не удалась.",
            "Нельзя давить на шестой отдел.",
            "Не переключай эфир на пятый канал.",
            "Вчера на БФМ говорили о картах.",
            "Поле сражений осталось пустым.",
        ]:
            self.assertEqual(format_bg(line), line)
