"""Conservative Russian Battlegrounds typography for final desktop transcripts."""
import re

MODE = re.compile(r"\b(поля|полей|полях|полям|полями)(\s+)сражений\b", re.I)
UPGRADE = re.compile(r"\bопать(?=\s+таверну\b)", re.I)


def format_bg(text):
    text = MODE.sub(lambda m: m[1].capitalize() + m[2] + "сражений", text)
    return UPGRADE.sub(lambda m: "Апать" if m[0][0].isupper() else "апать", text)
