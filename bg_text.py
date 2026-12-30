"""Conservative Russian Battlegrounds typography for final desktop transcripts."""

import re

MODE = re.compile(r"\b(поля|полей|полях|полям|полями)(\s+)сражений\b", re.I)
UPGRADE = re.compile(r"\bопа(?:я)?ть(?=\s+таверну\b)", re.I)
# Singular «сражения» is grammatical in unrelated contexts. Require a game
# anchor within this sentence, never just a matching string elsewhere.
VARIANT = re.compile(r"\b(полях|полям|полями)(\s+)сражения\b", re.I)
GAME = re.compile(
    r"\b(?:ап(?:ать|нуть|ай|аем|аю|аешь|нул[аи]?)\s+таверну|"
    r"триплет(?:а|ов|ы|ом)?|бармен(?:а|ом|у)?\s+боб(?:а|у|ом)?|хар[т]?стоун[ае]?)\b",
    re.I,
)
SENTENCE = re.compile(r"[^.!?…\n]+")


def fix_variant(match):
    line = match[0]
    if GAME.search(line):
        return VARIANT.sub(lambda m: m[1].capitalize() + m[2] + "сражений", line)
    return line


def format_bg(text):
    text = slang(text)
    text = MODE.sub(lambda m: m[1].capitalize() + m[2] + "сражений", text)
    text = UPGRADE.sub(lambda m: "Апать" if m[0][0].isupper() else "апать", text)
    return SENTENCE.sub(fix_variant, text)


# Each expression requires a specific game object or a tier. Preserve word boundaries,
# conjugation and any negatives immediately preceding the matched verb.
TIER = r"(?:на|в)\s+(?:пят[её]рку|шест[её]рку|четв[её]рку|(?:четв[её]ртый|пятый|шестой)\s+тир)"
SHOP = r"(?:таверну|магазин|лавку|стол|триплет)"
UNIT = r"(?:стол|мурлок(?:а|ов)?|дракон(?:а|ов)?|демон(?:а|ов)?|пират(?:а|ов)?|существ(?:о|а)?)"
SLANG = [
    (r"дай\s+вить|дай\s+видь|дайвидь|даивить", "дайвить", TIER),
    (r"дай\s+вим|даивим", "дайвим", TIER),
    (r"дай\s+внуть|даивнуть", "дайвнуть", TIER),
    (r"опнуть|абнуть|ап\s+нуть", "апнуть", r"таверну|уровень\s+таверны|" + TIER),
    (r"опаем|ап\s+аем", "апаем", r"таверну"),
    (r"опаю|ап\s+аю", "апаю", r"таверну"),
    (r"опай|ап\s+ай", "апай", r"таверну"),
    (r"за\s+фризить|зафрисить|зафрезить", "зафризить", SHOP),
    (r"фрезить|фрисить", "фризить", SHOP),
    (r"ролить|рол\s+лить", "роллить", SHOP),
    (r"ролим", "роллим", SHOP),
    (r"бафать|баф\s+ать", "баффать", UNIT),
    (r"бафнуть|баф\s+нуть", "баффнуть", UNIT),
    (r"бафаем", "баффаем", UNIT),
]
RULES = [
    (re.compile(r"\b(?:" + variants + r")\b(?=[ \t]+(?:" + context + r")\b)", re.I), target)
    for variants, target, context in SLANG
]
TRIPLE = re.compile(
    r"\b(собрать|собираем|собрал[аи]?|наш[её]л|ищем|купить)([ \t]+)(?:три[ \t]+плет|триплэт|трипл[еэ]д)\b",
    re.I,
)


def slang(text):
    for pattern, target in RULES:
        text = pattern.sub(lambda m: target.capitalize() if m[0][0].isupper() else target, text)
    return TRIPLE.sub(lambda m: m[1] + m[2] + "триплет", text)
