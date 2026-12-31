import unittest

import catalog
from engine import FULL, phrases


class CatalogTests(unittest.TestCase):
    def test_snapshot(self):
        rows = catalog.rows()
        self.assertEqual(len(rows), 21494)
        self.assertEqual(len(set(row[2] for row in rows)), len(rows))
        self.assertEqual(len(set(row[0] for row in rows)), 14233)
        self.assertEqual(set(row[3] for row in rows), set(catalog.GROUPS))
        self.assertEqual(len(catalog.card_lines().splitlines()), 14233)

    def test_search(self):
        self.assertEqual(
            catalog.search("2949"), [("Бранн Бронзобород", "Brann Bronzebeard", "2949", "cards")]
        )
        self.assertEqual(
            catalog.search("Brann Bronzebeard", "cards"), catalog.search("бранн бронзобород", "cards")
        )
        self.assertEqual(catalog.search("2949", "battlegrounds"), [])
        self.assertEqual(catalog.normalize("  Ёж  "), "еж")

    def test_weights(self):
        items = phrases(FULL, "Бранн Бронзобород", forms=False).decode().splitlines()
        for term in ["дайвить", "апать таверну", "Поля сражений", "Бранн Бронзобород", "\tБранн Бронзобород"]:
            self.assertIn(term, items)
