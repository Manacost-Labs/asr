"""Score source-span edits for explicit spoken revisions, without generating words."""

import json
import re
from functools import lru_cache

import catalog
from learning import NEGATIONS

MODEL = catalog.ROOT / "data/semantic_ru.json"
MARK = re.compile(
    r"\b(?:(?:ой|хотя|стоп|подожди|погоди|так)[, ]+нет|нет|стоп|поправка|ой|точнее|вернее|"
    r"я (?:имела? в виду|хотела? сказать)|я передумал[а]?)"
    r"(?:[, ]+(?:точнее|вернее|я имела? в виду|я хотела? сказать))?\b",
    re.I,
)
BREAK = re.compile(r"[.!?…;\n]|(?<!\d):")
JOIN = re.compile(r"[\s,–—-]+")
TIME = re.compile(
    r"(?:(?:на |в |во |к )?(?:понедельник|вторник|среду|четверг|пятницу|субботу|воскресенье|"
    r"сегодня|завтра|послезавтра|выходные|(?:первом|втором|третьем|четвертом|пятом|шестом|седьмом|восьмом|девятом|десятом) ходу)"
    r"(?: (?:утром|вечером|днем|ночью))?)"
    r"(?: (?:в|к|на) (?:полдень|полночь|час|два|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|\d{1,2}(?::\d{2})?)"
    r"(?: (?:часа|часов|утра|вечера|дня))?)?"
)
POSITION = {
    "слева",
    "справа",
    "первым",
    "последним",
    "по центру",
    "в центре",
    "на край",
    "в центр",
    "на левый край",
    "на правый край",
}
LINKS = set("если пока потому когда который чтобы или но зато хотя а так как ведь".split())
CONTRAST = set(
    "есть будет было будут была были появится осталось хватает доступен имеется нашелся нашлась смогу могу получится ли".split()
)
START = set(
    "я мы ты вы он она они нам мне нужно надо можно стоит лучше давай давайте хочу предлагаю будем можем что".split()
)
STYLE = set("блин короче походу вообще наверное пожалуй типа по-моему ребят вроде кажется реально".split())
COMMANDS = set(
    "поставить взять купить забрать сыграть оставить продать кинуть разыграть выбрать найти поставь поставим ставим поставлю бери берем возьми забери купи покупаем оставь оставим продай продаем разыграй играем выбери выбираем кинь поставьте".split()
)
TRIBES = set(
    "зверей драконов демонов пиратов элементалей нежить мурлоков механизмы мехов свинобразов наг наги зверя дракона демона пирата мурлока меха".split()
)
CLASSES = set("воина жреца чернокнижника охотника мага паладина шамана друида разбойника дк дх".split())
BUILDS = {"за": CLASSES, "через": TRIBES, "в": TRIBES}
IMPERATIVE = COMMANDS | set(
    "напиши отправь скинь позвони перенеси отмени запланируй покажи добавь убери открой закрой заморозь зафризи апни ролль".split()
)


@lru_cache(maxsize=1)
def model():
    try:
        obj = json.loads(MODEL.read_text(encoding="utf-8"))
        w = obj["weights"]
        if (
            obj["schema"] == 1
            and isinstance(w, dict)
            and "bias" in w
            and all(type(i) is int and abs(i) < 32768 for i in w.values())
        ):
            return w
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def verb(w):
    if w in {
        "идти",
        "найти",
        "уйти",
        "войти",
        "зайти",
        "дойти",
        "выйти",
        "прийти",
        "пойти",
        "перейти",
        "подойти",
        "отойти",
        "пройти",
        "учесть",
        "сесть",
        "прочесть",
        "съесть",
    }:
        return "inf"
    if w in CONTRAST or w in STYLE:
        return ""
    if w in {"зафрижу", "апну", "ролльну", "возьму", "заберу", "поставлю", "сыграю", "куплю", "продам"}:
        return "i"
    if w in {"хотим", "будем", "можем", "хочу", "нужно"}:
        return ""
    if w.endswith(("ать", "ять", "ить", "еть", "нуть", "ться", "сти", "чь")) and w not in {
        "пять",
        "шесть",
        "девять",
        "десять",
        "опять",
        "часть",
        "есть",
        "сеть",
        "мать",
        "кровать",
        "память",
    }:
        return "inf"
    if (
        w.endswith(("аем", "яем", "уем", "им", "нем", "дем", "ем"))
        and len(w) > 4
        and w
        not in {
            "зачем",
            "совсем",
            "затем",
            "почему",
            "перед",
            "которым",
            "вечером",
            "днем",
            "видимым",
            "третьем",
            "последнем",
        }
    ):
        return "we"
    if w in IMPERATIVE:
        return "command"
    if w.endswith(("лю", "аю", "ую", "яю", "шу", "ьму", "йду", "еру")) and len(w) > 4:
        return "i"
    return ""


def features(kind, before, old, cue, new, lead, after):
    """Only roles and local context. Never encode a title or a personal phrase."""
    prefix = 0
    for a, b in zip(old, new):
        if a != b:
            break
        prefix += 1
    f = [
        "bias",
        kind,
        "marker=" + cue,
        "edge=" + (before[-1] if before and before[-1] in START else "other" if before else "initial"),
    ]
    if prefix:
        f.append("echo")
    if prefix >= 2:
        f.append("shared_head")
    if lead:
        f.append("preference")
    if cue not in {"нет", "ой"}:
        f.append("explicit")
    if any(w in CONTRAST for w in (new[1:] if kind == "clause" else after[:3])):
        f.append("contrast")
    if any(w in LINKS | {"и", "либо"} for w in before[-1:]):
        f.append("linked")
    if any(w in LINKS or w == "и" for w in old):
        f.append("coordination")
    if any(w in STYLE for w in old):
        f.append("aside")
    if any(w in ("сначала", "потом", "затем") for w in old):
        f.append("order")
    if before and before[-1] in STYLE:
        f.append("style_before")
    if before and verb(before[-1]):
        f.append("nested")
    if len(old) > 6:
        f.append("long")
    if len(new) == 1:
        f.append("single")
    if new and new[0] in START:
        f.append("subject")
    if old and new and verb(old[0]) and verb(old[0]) == verb(new[0]):
        f.append("parallel")
    if old and new and old[0] in START and old[0] == new[0]:
        f.append("restart")
    if any(w in {"может", "возможно", "кажется", "наверное", "вроде", "пожалуй"} for w in before[-2:]):
        f.append("hedge")
    return f


def reverse_order(words, span, card, gaming):
    # Move complete actions, or move just the two objects under a shared verb.
    if words.count("слева") == words.count("справа") == words.count("а") == 1:
        pivot = words.index("а")
        # «Ставим X слева, а Y справа» or «слева X, а справа Y».
        if 1 < pivot < len(words) - 2 and {words[pivot - 1], words[-1]} == {"слева", "справа"}:
            for a in range(max(0, pivot - 7), pivot - 1):
                if card(a, pivot - 1) and card(pivot + 1, len(words) - 1):
                    yield (
                        a,
                        f"{span(pivot + 1, len(words) - 1)} {words[pivot - 1]}, а {span(a, pivot - 1)} {words[-1]}",
                    )
                    return
        if pivot + 1 < len(words) and words[pivot + 1] in {"слева", "справа"}:
            a = min(words.index("слева"), words.index("справа")) + 1
            if card(a, pivot) and card(pivot + 2, len(words)):
                yield a, f"{span(pivot + 2, len(words))}, а {words[pivot + 1]} {span(a, pivot)}"
                return
    if sum(w in {"потом", "затем"} for w in words) != 1:
        return
    k = next(i for i, w in enumerate(words) if w in {"потом", "затем"})
    if words.count("сначала") == 1:
        a = words.index("сначала") + 1
    elif "сначала" not in words and k > 1 and words[k - 1] == "а":
        a = 0
        while a < k and words[a] in STYLE | {"давай", "давайте", "мы", "я"}:
            a += 1
    else:
        return
    b = k - int(k > 0 and words[k - 1] == "а")
    c = k + 1
    if not (a < b and c < len(words)):
        return
    if any(w in LINKS | {"и", "что"} for w in words[a:b] + words[c:]):
        return
    if words[a] in {"я", "мы"} and a + 1 < b:
        if words[c] == words[a] and c + 1 < len(words):
            if verb(words[a + 1]) and verb(words[a + 1]) == verb(words[c + 1]):
                yield a, span(c, len(words)) + ", " + span(b, c) + " " + span(a, b)
            return
        a += 1
    first, second = words[a], words[c]
    if gaming and second in BUILDS and len(words) - c == 2:
        # Keep a shared predicate in place when reversing two builds or classes.
        if verb(first):
            a += 1
        if b - a != 2 or words[a] != second or not {words[a + 1], words[c + 1]} <= BUILDS[second]:
            return
    elif card(c, len(words)):
        if first in COMMANDS or verb(first):
            a += 1
        if not card(a, b):
            return
    elif not verb(first) or verb(first) != verb(second):
        return
    yield a, span(c, len(words)) + ", " + span(b, c) + " " + span(a, b)


def proposals(line, tokens, left, right, marker, card_name):
    """Yield (start, end, literal replacement, feature list) inside one bounded clause."""
    w = [catalog.normalize(t[0]) for t in tokens]
    n = len(w)

    def span(a, b):
        return line[tokens[a].start() : tokens[b - 1].end()] if a < b else ""

    def card(a, b):
        return card_name and a < b and card_name(catalog.normalize(span(a, b)))

    def data(kind, a, j, end, lead=False):
        return features(kind, w[:a], w[a:left], marker, w[j:end], lead, w[end:])

    if w[right:] == ["наоборот"] and marker not in {"ой"}:
        for a, new in reverse_order(w[:left], span, card, bool(card_name)):
            yield a, n, new, data("swap", a, right, n)
        return
    i = right
    if w[i] == "а" and w[i + 1 : i + 2] == ["лучше"]:
        i += 1
    lead = w[i] == "лучше"
    j = i + int(lead)
    if j >= n or w[j] in NEGATIONS:
        return
    if card_name and j + 1 < n and left >= 2 and w[left - 2] == w[j]:
        group = BUILDS.get(w[j], ())
        if w[left - 1] in group and w[j + 1] in group and w[left - 1] != w[j + 1]:
            yield left - 2, n, span(j, n), data("build", left - 2, j, j + 2, lead)
            return
    action = j + 1 + int(w[j + 1 : j + 2] == ["лучше"])
    for a in range(left - 1, max(-1, left - 13), -1):
        old = w[a:left]
        if a and w[a - 1] in NEGATIONS or any(x in NEGATIONS for x in old):
            break
        if (
            w[a] in {"нужно", "стоит", "надо", "можно"}
            and a + 1 < left
            and verb(w[a + 1]) == "inf"
            and w[j] in {"давай", "давайте"}
            and action < n
            and verb(w[action]) in {"we", "inf"}
            and (not a or w[a - 1] not in {"мне", "нам", "ему", "ей", "тебе", "им", "вам"})
            and not any(x in LINKS | STYLE | {"и"} for x in old)
        ):
            if a and w[a - 1] == "что":
                if action > j + 1 and verb(w[action]) == "we":
                    yield a, n, span(j + 1, n), data("clause", a, j, n, lead)
            else:
                yield a, n, span(j, n), data("clause", a, j, n, lead)
        # A repeated subject or verb can anchor a complete restart with new objects.
        role = verb(w[a])
        same_role = role and role == verb(w[j])
        echo = w[a] == w[j] and w[a] in START and len(old) > 1 and j + 1 < n
        if (
            echo
            and w[a] in {"я", "мы", "вы", "ты", "он", "она", "они"}
            and (w[a + 1] in {"и", "или", "но", "с"} or w[j + 1] in LINKS | {"и", "с"})
        ):
            continue
        if (same_role or echo) and not any(
            x in LINKS | STYLE | {"и", "потом", "сначала", "затем"} for x in old
        ):
            if lead and (w[a] in {"я", "мы", "что"} or (a and w[a - 1] == "лучше")):
                continue
            if "что" in old[1:] or old == w[j:]:
                continue
            if (
                w[a] in {"он", "она", "они", "ты", "вы", "я", "мы"}
                and w[a + 1] != w[j + 1]
                and marker in {"нет", "ой", "стоп"}
            ):
                continue
            if w[a] in {"мне", "нам"} and w[a + 1] not in START:
                continue
            if (
                a
                and role
                and not echo
                and w[a - 1]
                in {"из", "для", "у", "от", "до", "о", "об", "к", "в", "за", "на", "про", "с", "со"}
            ):
                continue
            if (
                role
                and w[a] != w[j]
                and marker in {"точнее", "вернее"}
                and not lead
                and "," not in line[tokens[left - 1].end() : tokens[right].start()]
            ):
                continue
            if w[a] == "что" and (not a or w[a - 1] not in {"сказать", "думаю", "считаю", "кажется"}):
                continue
            if role and a and verb(w[a - 1]) == "inf" and role == "inf":
                continue
            if marker in {"нет", "ой"} and not lead and not echo and not (same_role and w[a] == w[j]):
                continue
            if any(x in CONTRAST for x in w[j : j + 2]) and marker == "нет" and not lead:
                continue
            if any(x.isdecimal() for x in old) and not any(x.isdecimal() for x in w[j:]):
                continue
            begin = a
            if lead and a and w[a - 1] in {"нужно", "надо", "стоит", "можно"} and role == "inf":
                begin -= 1
            if lead and a and w[a - 1] in {"хочу", "хочешь", "хотим"} and role == "inf":
                yield a, n, span(j, n), data("clause", a, j, n, lead)
            else:
                yield begin, n, span(i, n), data("clause", a, j, n, lead)
        value = catalog.normalize(span(a, left))
        if a and w[a - 1] in {"в", "во", "к", "на"}:
            continue
        if TIME.fullmatch(value):
            for end in range(min(n, j + 7), j, -1):
                dest = catalog.normalize(span(j, end))
                if not TIME.fullmatch(dest) or dest == value:
                    continue
                if ("ходу" in dest) != ("ходу" in value):
                    break
                if end < n and w[end] in {"в", "к", "на"}:
                    break
                if any(x in CONTRAST for x in w[end : end + 3]):
                    break
                # A correction of the day alone must keep an existing clock time.
                clock = re.search(r"\s+(?:в|к|на)\s+(?:\d|\w+)", span(a, left), re.I)
                if clock and not re.search(r" (?:в|к|на) (?:\d|\w+)", dest):
                    yield (
                        a,
                        end,
                        span(j, end) + span(a, left)[clock.start() :],
                        data("schedule", a, j, end, lead),
                    )
                    break
                yield a, end, span(j, end), data("schedule", a, j, end, lead)
                break
        if value in POSITION and (not a or w[a - 1] not in {"и", "или"}):
            for end in range(min(n, j + 3), j, -1):
                if catalog.normalize(span(j, end)) in POSITION and not any(
                    x in CONTRAST for x in w[end : end + 2]
                ):
                    yield a, end, span(j, end), data("place", a, j, end, lead)
                    break
        if a and w[a - 1] in COMMANDS and j < n:
            for b in range(left, max(a, left - 4), -1):
                if b < left and catalog.normalize(span(b, left)) not in POSITION:
                    continue
                if not card(a, b):
                    continue
                for end in range(min(n, j + 6), j, -1):
                    if not card(j, end):
                        continue
                    if any(x in CONTRAST for x in w[end : end + 2]):
                        break
                    if b != left and not any(
                        catalog.normalize(span(end, k)) in POSITION
                        for k in range(end + 1, min(n, end + 3) + 1)
                    ):
                        yield a, end, span(j, end) + " " + span(b, left), data("object", a, j, end, lead)
                    else:
                        yield a, end, span(j, end), data("object", a, j, end, lead)
                    break
                break


def candidates(line, tokens, protected, quoted, card_name):
    """Stop at a sentence boundary, an opaque literal or another correction."""
    idx = 0
    base = 0
    for cue in MARK.finditer(line):
        while idx < len(tokens) and tokens[idx].start() < cue.start():
            idx += 1
        left = idx
        while idx < len(tokens) and tokens[idx].start() < cue.end():
            idx += 1
        right = idx
        if (
            not left
            or right == len(tokens)
            or not JOIN.fullmatch(line, tokens[left - 1].end(), cue.start())
            or not JOIN.fullmatch(line, cue.end(), tokens[right].start())
        ):
            continue
        a = left - 1
        while a > base and left - a < 18 and not BREAK.search(line, tokens[a - 1].end(), tokens[a].start()):
            a -= 1
        base = right
        b = right + 1
        while (
            b < len(tokens)
            and b - right <= 24
            and not BREAK.search(line, tokens[b - 1].end(), tokens[b].start())
        ):
            b += 1
        if line[tokens[b - 1].end() :].lstrip().startswith("?"):
            continue
        if b - right > 24 or any(t.start() in quoted for t in tokens[a:b]):
            continue
        if any(catalog.normalize(t[0]) in {"если", "либо", "или"} for t in tokens[a:left]):
            continue
        if any(t.start() in protected for t in tokens[left:right]):
            continue
        if any(catalog.normalize(t[0]) in NEGATIONS for t in tokens[a:left]):
            continue
        next_cue = MARK.search(line, tokens[right].end(), tokens[b - 1].end())
        if next_cue:
            while b > right and tokens[b - 1].start() >= next_cue.start():
                b -= 1
        if any(catalog.normalize(t[0]) in NEGATIONS for t in tokens[right:b]):
            continue
        if a and not BREAK.search(line, tokens[a - 1].end(), tokens[a].start()) and left - a >= 18:
            continue
        marker = catalog.normalize(cue[0].replace(",", " "))
        for start, end, new, feats in proposals(line, tokens[a:b], left - a, right - a, marker, card_name):
            first = a + start
            last = a + end
            # Never splice through a multi-word title or silently drop a symbol.
            if first and tokens[first - 1].start() in protected and tokens[first].start() in protected:
                continue
            if (
                last < len(tokens)
                and tokens[last - 1].start() in protected
                and tokens[last].start() in protected
            ):
                continue
            if re.search(r"[^\w\s’'‑,:–—-]", line[tokens[first].start() : tokens[right - 1].end()]):
                continue
            if any(
                catalog.normalize(t[0]) in {"если", "пока", "когда", "между", "либо"} for t in tokens[a:first]
            ):
                continue
            if (
                first == a
                and not new[0].isupper()
                and tokens[first][0].istitle()
                and tokens[first].start() not in protected
            ):
                new = new[0].upper() + new[1:]
            yield tokens[first].start(), tokens[last - 1].end(), new, feats


def revise(line, tokens, protected, quoted, card_name):
    if len(tokens) > 160 or not MARK.search(line) or not (weights := model()):
        return line
    best = None
    for start, end, new, f in candidates(line, tokens, protected, quoted, card_name):
        score = sum(weights.get(key, 0) for key in f)
        if score >= 200 and (not best or score > best[0]):
            best = (score, start, end, new)
    if not best:
        return line
    _, a, b, new = best
    return line[:a] + new + line[b:]
