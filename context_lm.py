"""Small bidirectional phrase LM and constrained rescoring for Russian Hearthstone dictation."""

import base64
import json
import math
import re
import struct
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import catalog
from learning import NEGATIONS, key

MODEL = catalog.ROOT / "data/context_ru.json"
TOKEN = re.compile(r"\b[а-яё]+\b", re.I)
BOUNDARY = re.compile(r"[^\n.!?…;:]+")
WINDOW = 6


def features(left, right):
    """Masked phrase is excluded. Shared word stems plus nearer, directional features."""
    out = set()
    for side, words in (("<", left[::-1]), (">", right)):
        for distance, w in enumerate(words[:WINDOW]):
            if len(w) < 3 or w in (
                "что",
                "или",
                "это",
                "если",
                "как",
                "мне",
                "нас",
                "уже",
                "сейчас",
                "тут",
                "для",
                "теперь",
                "потом",
                "ещё",
                "еще",
                "будем",
                "надо",
                "лучше",
                "снова",
                "пока",
                "его",
            ):
                continue
            stem = w[:5]
            out.add(stem)
            if distance <= 2:
                out.add(side + stem)
            if distance == 0:
                out.add(side + "=" + w)
    return out


class LanguageModel:
    """One hidden layer, integer weights on disk, no Python ML runtime dependency."""

    def __init__(self, file):
        data = json.loads(file.read_text(encoding="utf-8"))
        self.labels = data["targets"]
        width = data["width"]
        if data["version"] != 1 or width != 32 or not self.labels or self.labels[0] != "обычное":
            raise ValueError("Invalid LM header")
        rows = len(data["vocab"]) + len(self.labels) + 1
        raw = base64.b64decode(data["q8"], validate=True)
        if len(raw) != rows * width or len(data["bias"]) != len(self.labels):
            raise ValueError("Invalid LM dimensions")
        matrix = list(struct.iter_unpack(f"{width}b", raw))
        self.embedding = dict(zip(data["vocab"], matrix))
        self.offset = matrix[-1]
        self.outputs = matrix[-len(self.labels) - 1 : -1]
        self.bias = data["bias"]
        self.scale = data["scale"]
        if not CARD_LABELS.issubset(self.labels) or not set(SLANG).issubset(self.labels):
            raise ValueError("Invalid labels")
        if not 0 < self.scale < 1 or not all(math.isfinite(b) for b in self.bias):
            raise ValueError("Invalid LM scale")

    def encode(self, left, right):
        known = [self.embedding[f] for f in features(left, right) if f in self.embedding]
        if not known:
            return []
        return [math.tanh(self.scale * sum(col)) for col in zip(self.offset, *known)]

    def predict(self, left, right):
        hidden = self.encode(left, right)
        if not hidden:
            return {k: float(k == "обычное") for k in self.labels}
        logits = [
            b + self.scale * sum(v * w for v, w in zip(hidden, row))
            for b, row in zip(self.bias, self.outputs)
        ]
        peak = max(logits)
        weights = [math.exp(z - peak) for z in logits]
        total = sum(weights)
        return {name: x / total for name, x in zip(self.labels, weights)}


@lru_cache(maxsize=1)
def model():
    try:
        return LanguageModel(MODEL)
    except (OSError, ValueError, TypeError, KeyError, IndexError, struct.error, OverflowError):
        return None


# Pronunciation alternatives are retrieval keys only. They never authorize a change.
# Each output is a fixed lexical unit, a catalogue entry or an attested inflection.
SLANG = {
    "дайвить": {
        "дайвить": "давить|даявить|даевить|дай выть|даивить|доявить|дай вить|девить|дай видь|дайвит|дэйвить",
        "дайвим": "давим|дай вим|дойвим|девим",
        "дайвлю": "давлю|дай влю",
        "дайвнуть": "дай внуть|давнуть",
    },
    "апать": {
        "апать": "опать|опаять|а пать|аппать",
        "апнуть": "опнуть|абнуть|ап нуть",
        "апаем": "опаем|аппаем",
        "апнул": "опнул|ап нул",
    },
    "роллить": {
        "роллить": "ролить|ролли ть|рол лить|ралить",
        "роллим": "ролим|роллем",
        "роллю": "ролю|рол лю",
    },
    "фризить": {
        "фризить": "фрезить|фрисить|фри зить",
        "зафризить": "за фризить|зафрезить|зафрисить",
        "зафризим": "за фризим|зафрезим",
        "фризим": "фрезим|фрисим",
    },
    "триплет": {
        "триплет": "три плет|три плед|триплэд|триплед|триплэт",
        "триплета": "три плета|трипледа",
        "триплеты": "три плеты|триплэты",
    },
    "баффать": {
        "баффать": "бафать|баф ать|бафф ать",
        "баффаем": "бафаем",
        "баффнуть": "бафнуть|баф нуть",
    },
    "скейлинг": {
        "скейлинг": "скелинг|скиллинг|скилинг|скей линк|скеллинг",
        "скейлинга": "скилинга|скиллинга|скей линга",
    },
    "мурлок": {"мурлоков": "мувлоков|мурлаков|мур локов", "мурлок": "мувлок|мурлак|мур лок"},
    "клич": {
        "боевые кличи": "боевые отличия|боевые кличия|боевые ключи|боевые клики",
        "боевой клич": "боевой ключ|боевой клик",
    },
    "муллиган": {"муллиган": "мулиган|мулли ган|малиган"},
    "летал": {"летал": "литал|ли тал"},
    "ремувал": {"ремувал": "ремовал|ре мувал|ремувол"},
    "хрип": {
        f"предсмертн{a} хрип{b}": f"предсмертн{a} крип{b}|пред смертн{a} хрип{b}|предсмертн{a} грип{b}"
        for a, b in (("ый", ""), ("ым", "ом"), ("ого", "а"), ("ые", "ы"), ("ых", "ов"), ("ыми", "ами"))
    },
    "ресурсы": {
        "реролл": "ре ролл|ре рол|рерол",
        "рероллить": "реролить|ре ролить|ре роллить",
        "дискавер": "дис кавер|дисковер|диска вер",
        "топдек": "топ дек|топ дэк",
        "муллигане": "мулигане|мулли гане",
        "ремувала": "ремовала|ре мувала",
        "винрейтом": "вин рейтом|вин рейдам",
        "баффами": "бафами|баф ами",
        "баффы": "бафы|ба фы",
        "зафризил": "за фризил|зафрезил",
        "скейлить": "скелить|скилить|скей лить",
        "триплетов": "три плетов|трипледов",
        "триплетом": "три плетом|трипледом",
    },
    "винрейт": {"винрейт": "вин рейт|вин рейд|винрейд"},
}
CARD_LABELS = {"карта", "бранн", "боб", "рагнарос", "ривендер", "лирой", "сильвана"}
FORMS = {
    "Тит Ривендер": "ривендер",
    "Барон Ривендер": "ривендер",
    "Бранн Бронзобород": "бранн",
    "Бармен Боб": "боб",
    "Лирой Дженкинс": "лирой",
    "Сильвана Ветрокрылая": "сильвана",
    "Аллерия Ветрокрылая": "карта",
    "Рагнарос": "рагнарос",
    "Кадгар": "карта",
    "Малигос": "карта",
    "Зиллиакс": "карта",
    "Дрыжеглот": "карта",
    "Сир Денатрий": "карта",
    "Йогг-Сарон": "карта",
    "Алекстраза": "карта",
    **dict.fromkeys(
        (
            "Кел'Тузад",
            "К'Тун",
            "Н'Зот",
            "Вол'джин",
            "Гул'дан",
            "Кил'джеден",
            "Калесгос",
            "Миллхаус Манашторм",
            "Эдвин ван Клиф",
            "Рено Джексон",
            "Галакронд",
            "Магни Бронзобород",
            "Доктор Бум",
            "Лотхиб",
            "Синдрагоса",
            "Куртрус",
            "Иллидан",
            "Смертокрыл",
            "Лоскутик",
            "Медив",
            "Зефрис Великий",
        ),
        "карта",
    ),
}


def inflected(name):
    yield name
    # Decline just the curated entries. Preserve the player's choice of case.
    if name.endswith("Ветрокрылая"):
        first = name.split()[0][:-1]
        for x, y in (
            ("у", "ую"),
            ("ы" if first.endswith("н") else "и", "ой"),
            ("е" if first.endswith("н") else "и", "ой"),
            ("ой", "ой"),
        ):
            yield first + x + " Ветрокрыл" + y
    elif name == "Зефрис Великий":
        for end in ("а Великого", "у Великому", "ом Великим", "е Великом"):
            yield "Зефрис" + end
    elif name in ("Алекстраза", "Синдрагоса"):
        for end in ("у", "ы", "е", "ой"):
            yield name[:-1] + end
    elif name == "Йогг-Сарон":
        for end in ("а", "у", "ом", "е"):
            yield name + end
    else:
        for i in range(4):
            parts = []
            for word in name.split():
                if word in ("ван", "Рено", "Магни"):
                    parts.append(word)
                elif word.endswith("й"):
                    parts.append(word[:-1] + ("я", "ю", "ем", "и" if word.endswith("ий") else "е")[i])
                else:
                    parts.append(word + ("а", "у", "ом", "е")[i])
            yield " ".join(parts)


@dataclass(frozen=True)
class Entry:
    text: str
    label: str
    bg: bool


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    before: str
    after: str
    kind: str

    def undo(self, text):
        if text[self.start : self.end] != self.after:
            raise ValueError("Text changed")
        return text[: self.start] + self.before + text[self.end :]


def joined(text):
    return "".join(TOKEN.findall(text.casefold().replace("ё", "е")))


@lru_cache(maxsize=1)
def vocabulary():
    catalog.literal_index()
    vowel_variants()
    catalogue = {}
    for ru, _, _, group in catalog.rows():
        catalogue[ru] = catalogue.get(ru, False) or group == "battlegrounds"
    index = defaultdict(list)
    known = set()
    for name in sorted(set(catalog.proper_names().values()) | FORMS.keys()):
        if name not in catalogue:
            continue
        for form in inflected(name) if name in FORMS else [name]:
            raw = joined(form)
            if len(raw) < 7 and name not in FORMS:
                continue
            ph = catalog.sound(raw)
            index[ph[:3].replace("е", "и"), len(ph)].append(
                (ph, raw, Entry(form, FORMS.get(name, "карта"), catalogue[name]))
            )
            known.add(catalog.normalize(form))
    slang = {}
    for label, terms in SLANG.items():
        for term, aliases in terms.items():
            for alias in aliases.split("|"):
                slang[alias] = Entry(
                    term,
                    label,
                    label not in {"муллиган", "винрейт", "ремувал", "летал"}
                    and term not in {"топдек", "муллигане", "ремувала", "винрейтом"},
                )
    return index, known, slang


# Do not match short words by themselves, URLs, numbers, or cross punctuation.
LOCK = NEGATIONS | {
    "да",
    "но",
    "из",
    "и",
    "а",
    "в",
    "на",
    "или",
    "у",
    "за",
    "до",
    "от",
    "со",
    "по",
    "это",
    "для",
    "он",
    "она",
    "то",
    "мы",
    "вы",
    "я",
    "с",
}
LINK = re.compile(r"@|://|www\.|[/\\]|_", re.I)
GAME = re.compile(
    r"^(?:таверн|оппонент|композиц|предсмертн|раскоп|руке$|ман[ауые]|урон|клич|хрип|карт[уыае]|колод|лобби|мурлок|мувлок|провокац|соперник|противни|заклинан|триплет|ролл|бафф|геро[йяею]|дракон|звер[иеяюь]|существ|тир[аеуы]?$|механи[зк]|пират|сборк|стат[ыа]|нежит|элементал|фриз|броню|летал|щито|мага$|друид|жрец|воин|токен|муллиган|шестерк|пятерк|четверк|апн|разыгр|золот|монет|бг$|трипл|полях|хар[т]?стоун)"
)
STRONG_ACTION = re.compile(
    r"^(?:постави|выстав|добави|позиц|предлага|купил|продай|раскоп|поставь|ищем|атаку|удваива|повторя|скопир|возьм|призыв|добир|продат|сыгра)"
)


# Unambiguous spoken forms for hard names. This second index also handles
# apostrophes, soft signs, split/merged words and inflected forms.
VARIANTS = {
    "Бармен Боб": ("бармин боб", "бармин буб", "бармин буп", "бармен буб", "бармэн боп", "бармен боп"),
    "Тит Ривендер": ("тит ривендер", "тит ревендер", "тит ривэндер", "тит ривендр"),
    "Бранн Бронзобород": ("бран бронзабород", "бран бранзобород", "бран бронза бород"),
    "Зиллиакс": ("зилиакс", "зилиекс", "зилеакс", "зельекс", "зелекс", "зеликс"),
    "Йогг-Сарон": ("йог сарон", "йок сарон", "йог сорен", "йог сорон"),
    "Кел'Тузад": ("кель тузад", "кел тузат", "кел ту зад", "кель тузат"),
    "Кил'джеден": ("кил джеден", "кил джедэн", "кил джейден", "кил джедин"),
    "Миллхаус Манашторм": ("милхаус манашторм", "мил хаус мана шторм", "милхаус монашторм"),
    "Калесгос": ("калес гос", "калесгоз", "колесгос", "калес гас"),
    "Дрыжеглот": ("дрыже глот", "дрыжи глот", "дрыжиглод"),
    "Лирой Дженкинс": ("лерой джейкинс", "лерой дженкинс", "лирой дженкинз"),
    "Рагнарос": ("рагнарос", "рогнарос", "рагнарас", "рогнарас", "рагнароз"),
    "Н'Зот": ("эн зот", "эн зод", "нзод"),
    "К'Тун": ("ка тун", "катун"),
    "Гул'дан": ("гуль дан", "гул дан"),
    "Вол'джин": ("вольджин", "вол джин"),
    "Сир Денатрий": ("сир динатрий", "сэр денатрий", "сир денатри"),
    "Рено Джексон": ("рено джэксон", "рена джексон"),
    "Алекстраза": ("алекс траза", "алекстразза"),
    "Сильвана Ветрокрылая": ("сильвана ветра крылая", "силвана ветрокрылая"),
}


def speech_key(text):
    return re.sub(r"(.)\1+", r"\1", joined(text).replace("ь", ""))


@lru_cache(maxsize=1)
def special_names():
    out = defaultdict(set)
    groups = defaultdict(set)
    for ru, _, _, group in catalog.rows():
        groups[ru].add(group)
    for name, label in FORMS.items():
        if name not in groups:
            continue
        targets = list(inflected(name))
        for raw in (name, *VARIANTS.get(name, ())):
            forms = (
                inflected(raw)
                if raw == name or len(raw.split()) == len(name.split()) and not name.endswith(("а", "ий"))
                else [raw]
            )
            for src, dst in zip(forms, targets):
                out[speech_key(src)].add(Entry(dst, label, "battlegrounds" in groups[name]))
    return {k: next(iter(rows)) for k, rows in out.items() if len(rows) == 1}


VOWELS = re.compile("[аеиоуыэюяё]+")


def consonant_key(spoken):
    # Reduce vowel clusters without collapsing inflectional endings.
    sound = catalog.sound(spoken)
    return VOWELS.sub("_", sound), spoken[-1] if spoken[-1] in "аяуюеыи" else ""


@lru_cache(maxsize=1)
def vowel_variants():
    index = defaultdict(set)
    for spoken, entry in special_names().items():
        if len(spoken) >= 6:
            index[consonant_key(spoken)].add(entry)
    return {k: next(iter(group)) for k, group in index.items() if len(group) == 1}


def spoken_name(text):
    raw = speech_key(text)
    direct = special_names().get(raw)
    if direct or len(raw) < 6 or len(raw) > 32:
        return direct
    near = vowel_variants().get(consonant_key(raw))
    if near:
        canonical = speech_key(near.text)
        if abs(len(raw) - len(canonical)) > 1:
            return None
        length = max(len(raw), len(canonical))
        limit = 1 if length < 8 else 2 if length < 12 else 3
        if catalog.near(catalog.sound(raw), catalog.sound(canonical), limit) <= limit:
            return near
    return None


def names_for(original, bg, index, known, right=()):
    if catalog.normalize(original) in known:
        return []
    raw = joined(original)
    # A fused first name can falsely acquire an oblique ending. Require nominative agreement.
    if right and right[0] in ("так", "очень", "всегда", "сейчас", "снова", "опять"):
        right = right[1:]
    if right and right[0] in (
        "важен",
        "нужен",
        "стоит",
        "дает",
        "удваивает",
        "повторяет",
        "усиливает",
        "промахнулся",
        "ударил",
        "попал",
        "бьет",
        "наносит",
        "атакует",
    ):
        raw = {
            "титривендера": "титривендер",
            "титревендера": "титривендер",
            "рогнара": "рагнарос",
            "рагнара": "рагнарос",
        }.get(raw, raw)
    special = spoken_name(raw)
    if special and (not bg or special.bg) and special.text.casefold() != original.casefold():
        return [special]
    if not 6 <= len(raw) <= 48:
        return []
    ph = catalog.sound(raw)
    # Ambiguous spellings and grammatical case endings must not be changed by length alone.
    limit = 0 if len(ph) < 7 else 1 if len(ph) < 12 else 2
    best = 99
    result = []
    for size in range(len(ph) - limit, len(ph) + limit + 1):
        for other, word, entry in index.get((ph[:3].replace("е", "и"), size), ()):
            if bg and not entry.bg:
                continue
            if entry.label == "карта" and len(original.split()) == 1 and raw != word:
                continue
            if len(entry.text.split()) == 1 and len(original.split()) > 1:
                continue
            if word[-1] != raw[-1] and word[-1] in "аяуюеыи" and raw[-1] in "аяуюеыи":
                continue
            if word.endswith(("ом", "ем")) != raw.endswith(("ом", "ем")):
                continue
            distance = catalog.near(other, ph, limit)
            if distance > limit:
                continue
            maxedit = 1 if len(raw) < 9 else 2 if len(raw) < 13 else 3
            spelling = catalog.near(word, raw, maxedit)
            if spelling > maxedit:
                continue
            if original.casefold().replace("ё", "е") == entry.text.casefold().replace("ё", "е"):
                continue
            if len(original.split()) != len(entry.text.split()) and len(raw) < 9:
                continue
            if raw != word and (word.startswith(raw) or raw.startswith(word)):
                continue
            rank = distance * 2 + spelling
            if rank < best:
                best = rank
                result = []
            if rank == best:
                result.append(entry)
    return result


def decide(lm, candidates, left, right, original=""):
    context = left + right
    game = any(GAME.match(w) for w in context)
    action = any(STRONG_ACTION.match(w) for w in context)
    if not game and not action:
        return None
    if any(
        w
        in {
            "досок",
            "фрезой",
            "станке",
            "фрезер",
            "детали",
            "доски",
            "педаль",
            "клавишу",
            "кнопку",
            "человека",
            "ребенка",
            "сотрудника",
            "клиента",
            "пациента",
            "рычаг",
            "родителей",
            "школе",
            "уроке",
            "экзамен",
            "оценку",
            "учеников",
            "ученика",
            "студента",
            "учителя",
            "концерт",
            "адрес",
        }
        for w in context
    ):
        return None
    scores = lm.predict(left, right)
    if scores["обычное"] > 0.65:
        return None
    if game and len(candidates) == 1:
        candidate = candidates[0]
        if candidate.label in CARD_LABELS and (
            spoken_name(original) == candidate
            or candidate.label in ("ривендер", "рагнарос")
            and joined(original) in {"титривендера", "титревендера", "рогнара", "рагнара"}
        ):
            return candidate
        if candidate.label in {
            "хрип",
            "ресурсы",
            "скейлинг",
            "баффать",
            "мурлок",
            "клич",
            "винрейт",
            "муллиган",
            "триплет",
        }:
            return candidate
    if scores["обычное"] > 0.15:
        return None
    choices = []
    for candidate in candidates:
        target = candidate.label
        if target in CARD_LABELS:
            family = sum(scores[k] for k in CARD_LABELS)
            if not game and (target == "карта" or scores[target] < 0.56):
                continue
            value = scores[target] + 0.65 * family
            if value < 0.49 and not (game and family > 0.28 and target != "карта"):
                continue
        else:
            if not game:
                continue
            value = scores.get(target, 0)
            if value < 0.22:
                continue
        choices.append((value, candidate))
    choices.sort(key=lambda t: -t[0])
    if not choices or len(choices) > 1 and choices[0][0] - choices[1][0] < 0.24:
        return None
    return choices[0][1]


def correct(text, *, bg=False, names=True, slang=True, protect=(), edits=None, personal=None):
    """Apply non-overlapping alternatives once. Edits use output-space code point offsets."""
    if personal and not personal.rows:
        personal = None
    if len(text) > 32000:
        return text
    lm = model()
    if lm is None or not (names or slang or personal) or not text:
        return text
    index, known, aliases = vocabulary()
    # Match personal phrases before generating candidates, including mixed-language terms.
    locked = defaultdict(set)
    for term in protect:
        normalized = key(term)
        if normalized:
            locked[normalized.split()[0]].add(normalized)
    literal = catalog.literal_starts(text)
    reserved = set()
    if locked:
        parts = list(re.finditer(r"[\w’'-]+", text))
        for i, part in enumerate(parts):
            terms = locked.get(key(part[0]))
            if not terms:
                continue
            for end in range(i, min(i + 7, len(parts))):
                if key(text[part.start() : parts[end].end()]) in terms:
                    reserved.update(range(part.start(), parts[end].end()))
    out = []
    cursor = shift = 0
    links = (token for token in re.finditer(r"\S+", text) if LINK.search(token[0]))
    link = next(links, None)
    for sentence in BOUNDARY.finditer(text):
        tokens = list(TOKEN.finditer(text, *sentence.span()))
        words = [m[0].casefold().replace("ё", "е") for m in tokens]
        if len(tokens) < 2 or not any(
            GAME.match(w) or STRONG_ACTION.match(w) or personal and w in personal.starts for w in words
        ):
            continue
        blocked = {i for i, t in enumerate(tokens) if t.start() in reserved}
        for i, tok in enumerate(tokens):
            a = tok.start()
            if a < cursor or i in blocked:
                continue
            custom = personal and words[i] in personal.starts
            if not custom and (words[i] in LOCK or len(words[i]) < 2 and words[i] not in ("н", "к")):
                continue
            for j in range(min(len(tokens), i + (7 if custom else 4)), i, -1):
                b = tokens[j - 1].end()
                if b - a > 80 or any(k in blocked for k in range(i, j)):
                    continue
                original = text[a:b]
                if not re.fullmatch(r"[а-яё]+(?:[ -][а-яё]+)*", original, re.I):
                    continue
                while link and link.end() <= a:
                    link = next(links, None)
                if link and link.start() < b:
                    continue
                left, right = words[max(0, i - WINDOW) : i], words[j : j + WINDOW]
                value = personal.predict(original, left, right, bg) if custom else None
                kind = "Личное"
                if not value:
                    if j - i > 4 or any(w in LOCK for w in words[i:j]):
                        continue
                    if any(w in ("к", "н") for w in words[i:j]) and not (
                        j == i + 2
                        and words[i] in ("к", "н")
                        and re.fullmatch("тун(а|у|ом|е)?|зот(а|у|ом|е)?", words[i + 1])
                    ):
                        continue
                    alias = aliases.get(" ".join(words[i:j])) if slang else None
                    if alias and bg and not alias.bg:
                        alias = None
                    if any(t.start() in literal for t in tokens[i:j]):
                        # Never change a valid part of a title. Allow a longer known name
                        # only when every protected word would stay in its original position.
                        exact = spoken_name(original) if names and not alias else None
                        expected = TOKEN.findall(exact.text.casefold()) if exact else []
                        if len(expected) != j - i or any(
                            t.start() in literal and expected[k] != words[i + k]
                            for k, t in enumerate(tokens[i:j])
                        ):
                            continue
                    candidates = (
                        [alias] if alias else names_for(original, bg, index, known, right) if names else []
                    )
                    if not candidates:
                        continue
                    chosen = decide(lm, candidates, left, right, original)
                    if not chosen:
                        continue
                    value = chosen.text
                    kind = "Сленг" if alias else "Карта"
                    if alias and i == 0 and original[0].isupper():
                        value = value.capitalize()
                if value == original:
                    # An explicit lesson kept this whole phrase unchanged.
                    out.append(text[cursor:b])
                    cursor = b
                    break
                out.extend((text[cursor:a], value))
                if edits is not None:
                    edits.append(Edit(a + shift, a + shift + len(value), original, value, kind))
                shift += len(value) - len(original)
                cursor = b
                break
    return "".join(out) + text[cursor:]
