"""Conservative Russian Battlegrounds typography for final desktop transcripts."""

import re

MODE = re.compile(r"\b(поля|полей|полях|полям|полями)(\s+)сражений\b", re.I)
UPGRADE = re.compile(r"\bопа(?:я)?ть(?=\s+таверну\b)", re.I)
# Singular «сражения» is grammatical in unrelated contexts. Require a game
# anchor within this sentence, never just a matching string elsewhere.
VARIANT = re.compile(r"\b(полях|полям|полями)(\s+)сражения\b", re.I)
GAME = re.compile(
    r"\b(?:ап(?:ать|нуть|ай|аем|аю|аешь|нул[аи]?)\s+таверну|"
    r"баф{1,2}ать(?: сразу)?(?: всех)? (?:драконов|мурлоков|существ|пиратов)|"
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
    return SENTENCE.sub(lambda m: contextual(fix_variant(m)), text)


# Each expression requires a specific game object or a tier. Preserve word boundaries,
# conjugation and any negatives immediately preceding the matched verb.
TIER = r"(?:на|в)\s+(?:пят[её]рку|шест[её]рку|четв[её]рку|(?:четв[её]ртый|пятый|шестой)\s+тир)"
SHOP = r"(?:таверну|магазин|лавку|стол|триплет)"
UNIT = r"(?:стол|мурлок(?:а|ов)?|дракон(?:а|ов)?|демон(?:а|ов)?|пират(?:а|ов)?|существ(?:о|а)?)"
SLANG = [
    (r"д[еэо]й?вить|доявить|дай\s+вить|дай\s+видь|дайвидь|даивить", "дайвить", TIER),
    (r"д[еэ]вим|доявим|дай\s+вим|даивим", "дайвим", TIER),
    (r"дай\s+внуть|даивнуть", "дайвнуть", TIER),
    (r"опнул|ап[ \t]+нул", "апнул", r"таверну"),
    (r"опнули|ап[ \t]+нули", "апнули", r"таверну"),
    (r"опнула|ап[ \t]+нула", "апнула", r"таверну"),
    (r"опнешь|опнёшь", "апнёшь", r"таверну"),
    (r"опнем|опнём|ап[ \t]+нем", "апнем", r"таверну"),
    (r"опнуть|абнуть|ап\s+нуть", "апнуть", r"таверну|уровень\s+таверны|" + TIER),
    (r"опаем|ап\s+аем", "апаем", r"таверну"),
    (r"опаю|ап\s+аю", "апаю", r"таверну"),
    (r"опай|ап\s+ай", "апай", r"таверну"),
    (r"за\s+фризить|зафрисить|зафрезить", "зафризить", SHOP),
    (r"фрезить|фрисить", "фризить", SHOP),
    (
        r"ролить|раллить|ралить|рол\s+лить",
        "роллить",
        SHOP + r"|до (?:последней монеты|триплета)|за (?:золото|монету)",
    ),
    (r"за[ \t]+фризим|зафрисим", "зафризим", SHOP),
    (r"фрезим|фрисим", "фризим", SHOP),
    (r"ре[ \t]+роллить|реролить", "рероллить", SHOP),
    (r"пробафать|про[ \t]+бафать", "пробаффать", UNIT),
    (r"ролим", "роллим", SHOP),
    (r"ролью|ролю", "роллю", SHOP + r"|до (?:последней монеты|триплета|пары)|за (?:золото|монету)"),
    (r"(?<=\bи )ролью", "роллю", r"дальше"),
    (r"бафать|баф\s+ать", "баффать", UNIT),
    (r"бафнуть|баф\s+нуть", "баффнуть", UNIT),
    (r"бафаем", "баффаем", UNIT),
    (r"бафнул", "баффнул", UNIT),
    (r"бафнули", "баффнули", UNIT),
    (r"бафает", "баффает", UNIT),
    (r"мулли[ \t]+ган|мулиган", "муллиган", r"против|в матче"),
    (r"топ[ \t]+дек", "топдек", r"карты|на летал"),
    (r"ре[ \t]+мувал", "ремувал", r"в руке|против|за"),
    (r"вин[ \t]+рейт", "винрейт", r"колоды|архетипа|героя"),
    (r"боевой[ \t]+ключ", "боевой клич", r"существа|карты|срабатывает|да[её]т"),
    (r"пред[ \t]+смертный хрип", "предсмертный хрип", r"существа|карты|срабатывает|да[её]т"),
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
    # Resolve joined words before the verb rules inspect their right context.
    text = re.sub(
        r"\b([ао]пнул(?:а|и)?|апать|апнуть)([ \t]+)тавернув\b",
        r"\1\2таверну",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"\b(доявить|дайвить|дай[ \t]+вить|дайвим|давить)([ \t]+на[ \t]+(?:шестой|пятый|четв[её]ртый)[ \t]+)этир\b",
        r"\1\2тир",
        text,
        flags=re.I,
    )
    for pattern, target in RULES:
        text = pattern.sub(lambda m: target.capitalize() if m[0][0].isupper() else target, text)
    return TRIPLE.sub(lambda m: m[1] + m[2] + "триплет", text)


def format_russian(text):
    """High precision edits only. Preserve paragraphs, decimals, case and negatives."""
    text = re.sub(r"(?<=[а-яё])[ \t]+(?=[,!?…:;])", "", text, flags=re.I)
    text = re.sub(r"(?<=[а-яё])([,!?;])(?=[а-яё])", r"\1 ", text, flags=re.I)
    text = re.sub(r"\b(из)[ \t]+(за|под)\b", r"\1-\2", text, flags=re.I)
    text = re.sub(r"\b(вс[её]|так)[ \t]+(таки)\b", r"\1-\2", text, flags=re.I)
    text = re.sub(
        r"\b(кто|что|как|где|когда|почему|куда|кого|кому|кем|чем|чего|какой|какая|какие|какую|какого|каких|каким|какое)[ \t]+(нибудь|либо)\b",
        r"\1-\2",
        text,
        flags=re.I,
    )
    return re.sub(r"\b(по)[ \t]+(русски|английски|польски|немецки|украински)\b", r"\1-\2", text, flags=re.I)


ANCHOR = re.compile(
    r"\b(?:таверн[аеуы]|да[йи]в\w+|триплет\w*|ролл(?:им|ить|а|ов)?|мурлок\w*|"
    r"лобби|мидгейм\w*|лейтгейм\w*|сборк[аиу]|бафф\w*|провокаци[яию]|статы|(?:четв[её]ртый|пятый|шестой) тир|"
    r"стол позволяет|полях сражений|боевой клич|предсмертный хрип|божественный щит)\b",
    re.I,
)
DIVING = re.compile(r"\b(давить|давим|давишь|давят)(?=[ \t]+(?:" + TIER + r"))", re.I)


def as_case(match, word):
    return word.capitalize() if match[0][0].isupper() else word


def contextual(line):
    """Ambiguous words require a separate cue within the same sentence."""
    line = re.sub(r"\b(я[ \t]+)паю(?=[ \t]+таверну\b)", r"\1апаю", line, flags=re.I)
    line = re.sub(
        r"\bа[бп][ \t]*таверн[ые](?=[ \t]+(?:стоит|за|на|обойдётся)\b)",
        lambda m: as_case(m, "ап таверны"),
        line,
        flags=re.I,
    )
    line = re.sub(
        r"\bс[ \t]*три[ \t]*плета(?=[, \t]+(?:хотим |можно )?раскопать\b)",
        lambda m: as_case(m, "с триплета"),
        line,
        flags=re.I,
    )
    line = re.sub(r"\b(два|три|четыре)[ -]три[ \t]+плета(?=[ \t]+за ход\b)", r"\1 триплета", line, flags=re.I)
    line = re.sub(r"\b(на[ \t]+)мулигане\b", r"\1муллигане", line, flags=re.I)
    line = re.sub(
        r"\b(в[ \t]+)(мид|лейт)[ \t]+гейме\b", lambda m: m[1] + m[2].lower() + "гейме", line, flags=re.I
    )
    if not ANCHOR.search(line):
        return line
    if re.search(
        r"\b(?:боевой клич|провокаци[яию]\s+(?:рядом|подальше|слева|справа)|триплет\w*|мурлок\w*|таверн[ауые])\b",
        line,
        re.I,
    ):
        line = re.sub(r"\bпранн(а|у|ом|е)?\b", lambda m: "Бранн" + (m[1] or "").lower(), line, flags=re.I)
    line = DIVING.sub(lambda m: as_case(m, "дайв" + m[0][3:].lower()), line)
    line = re.sub(r"\bроллем\b", lambda m: as_case(m, "роллим"), line, flags=re.I)
    line = re.sub(
        r"\bск[ие]лл?(иться|ится|ятся|инг[ау]?)\b",
        lambda m: as_case(m, "скейл" + m[1].lower()),
        line,
        flags=re.I,
    )
    return line
