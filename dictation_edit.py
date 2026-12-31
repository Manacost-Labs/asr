"""Constrained post-editing of Russian transcripts. Never generate replacement facts."""

import re
from collections import defaultdict
from functools import lru_cache

import catalog
import context_lm
import semantic
from learning import NEGATIONS
from punctuate import WORD, model, predict, punctuation

LITERAL = re.compile(r'«[^»]*»|"[^"]*"|“[^”]*”|`[^`]*`|(?<!\S)\S*(?:@|://|www\.|\w\.\w|[/\\]|_)\S*')
CUE = re.compile(
    r"\b(?:нет[, ]+точнее|нет[, ]+вернее|нет[, ]+я имел[а]? в виду|я имел[а]? в виду|точнее|вернее|нет)\b",
    re.I,
)
SEPARATOR = re.compile(r"[ \t,–—-]+")
GROUPS = (
    "первом втором третьем четвертом пятом шестом седьмом восьмом девятом десятом",
    "первый второй третий четвертый пятый шестой седьмой восьмой девятый десятый",
    "один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать",
    "понедельник вторник среду четверг пятницу субботу воскресенье",
    "сегодня завтра послезавтра вчера позавчера",
    "утром вечером днем ночью",
    "апать роллить фризить дайвить баффать",
    "апнуть ролльнуть зафризить",
    "апаем роллим фризим дайвим баффаем",
    "слева справа",
)
UNITS = set("ходу ход тир тире монеты монет золота карты карт часов".split())
CLASS = {w: i for i, row in enumerate(GROUPS) for w in row.split()}
KEEP = NEGATIONS | set(
    "да вот ну так очень совсем едва чуть долго много мало больше меньше сильно правда хорошо плохо точно еще раз только снова быстро тихо еле дальше вперед стоп давай все".split()
)
NUMBERS = set(GROUPS[2].split())


@lru_cache(maxsize=1)
def forms():
    return {catalog.normalize(v) for name in context_lm.FORMS for v in context_lm.inflected(name)}


def category(value, gaming):
    if value in CLASS and (gaming or CLASS[value] not in (6, 7, 8)):
        return CLASS[value]
    if value.isdecimal() and len(value) <= 2:
        return "digit"
    if gaming and (value in forms() or (len(value.split()) >= 2 and value in catalog.literal_index()[1])):
        return "card"
    return None


def card_name(value):
    return category(value, True) == "card"


def locks(line, tokens, gaming, personal):
    reserved = catalog.literal_starts(line) if gaming else set()
    spans = iter(LITERAL.finditer(line))
    span = next(spans, None)
    quoted = set()
    for i, tok in enumerate(tokens):
        while span and span.end() <= tok.start():
            span = next(spans, None)
        if span and span.start() <= tok.start():
            quoted.add(tok.start())
        for size in personal.get(catalog.normalize(tok[0]), ()):
            end = i + size
            if (
                end <= len(tokens)
                and catalog.normalize(line[tok.start() : tokens[end - 1].end()])
                in personal[catalog.normalize(tok[0])][size]
            ):
                quoted.update(t.start() for t in tokens[i:end])
    return reserved | quoted, quoted


def repair_features(cue, before, after, repeated):
    # The model sees the surroundings, never the two proposed card names.
    features = ["bias", "cue=" + cue, "prep" if repeated else "bare"]
    if cue != "нет":
        features.append("explicit")
    if before:
        features.append("left=" + before[-1])
    if after:
        features.append("right=" + after[0])
    if any(w in NEGATIONS for w in before[-3:]):
        features.append("negative")
    if any(
        w
        in {
            "нет",
            "есть",
            "будет",
            "было",
            "были",
            "будут",
            "осталось",
            "имеется",
            "нашелся",
            "появится",
            "доступен",
        }
        for w in after[:2]
    ):
        features.append("contrast")
    return features


def repair(line, tokens, quoted, gaming):
    """Only erase an abandoned alternative if the speaker supplied a compatible one."""
    out = []
    cursor = 0
    idx = 0
    if not model():
        return line
    for cue in CUE.finditer(line):
        while idx < len(tokens) and tokens[idx].start() < cue.start():
            idx += 1
        left = idx
        while idx < len(tokens) and tokens[idx].start() < cue.end():
            idx += 1
        if not left or idx == len(tokens):
            continue
        if not SEPARATOR.fullmatch(line, tokens[left - 1].end(), cue.start()) or not SEPARATOR.fullmatch(
            line, cue.end(), tokens[idx].start()
        ):
            continue
        if cue.start() in quoted:
            continue
        right = idx
        # Optional shared unit, e.g. «на пятом ходу, нет, на шестом».
        unit = catalog.normalize(tokens[left - 1][0])
        has_unit = left > 1 and unit in UNITS
        if has_unit:
            left -= 1
        # Match repeated prepositions, e.g. «на пятом, нет, на шестом».
        prep = catalog.normalize(tokens[right][0])
        repeated = prep in {"в", "на", "к", "за", "до", "после", "с", "во"}
        if repeated:
            right += 1
        if right >= len(tokens):
            continue
        match = None
        for start in range(max(0, left - 4), left):
            t = tokens[start]
            if t.start() < cursor:
                continue
            if repeated and (not start or catalog.normalize(tokens[start - 1][0]) != prep):
                continue
            if start and catalog.normalize(tokens[start - 1][0]) in NEGATIONS:
                continue
            old = catalog.normalize(line[t.start() : tokens[left - 1].end()])
            kind = category(old, gaming)
            if kind is None:
                continue
            for end in range(min(len(tokens), right + 4), right, -1):
                new = catalog.normalize(line[tokens[right].start() : tokens[end - 1].end()])
                if old == new or kind != category(new, gaming):
                    continue
                if any(tok.start() in quoted for tok in tokens[start:end]):
                    continue
                if kind == "digit" and start and line[t.start() - 1] in ".,:":
                    continue
                if kind == "digit" and re.match(
                    r"[.,:]\d", line[tokens[end - 1].end() : tokens[end - 1].end() + 2]
                ):
                    continue
                before = [catalog.normalize(t[0]) for t in tokens[max(0, start - 3) : start]]
                after = [catalog.normalize(t[0]) for t in tokens[end : end + 2]]
                marker = catalog.normalize(cue[0].replace(",", " "))
                if not predict("repair", repair_features(marker, before, after, repeated)):
                    continue
                suffix = ""
                if has_unit and (end == len(tokens) or catalog.normalize(tokens[end][0]) != unit):
                    if end < len(tokens) and catalog.normalize(tokens[end][0]) in UNITS:
                        continue
                    suffix = " " + unit
                match = (t.start(), tokens[right].start(), tokens[end - 1].end(), suffix)
                break
            if match:
                break
        if match:
            a, b, end, suffix = match
            out.append(line[cursor:a] + line[b:end] + suffix)
            cursor = end
    return "".join(out) + line[cursor:]


def deduplicate(line, tokens, protected):
    """Collapse adjacent matching runs only. Commas and emphasis are intentional."""
    words = [catalog.normalize(t[0]) for t in tokens]
    keep = []
    drop = set()
    for i, word in enumerate(words):
        if i and not line[tokens[i - 1].end() : tokens[i].start()].isspace():
            keep.clear()
        keep.append(i)
        for size in range(min(4, len(keep) // 2), 0, -1):
            a = keep[-size * 2 : -size]
            b = keep[-size:]
            if any(words[j] != words[k] for j, k in zip(a, b)):
                continue
            if size == 1 and (word in KEEP or word in NUMBERS):
                continue
            if any(
                words[k] in NEGATIONS or not words[k].isalpha() or tokens[k].start() in protected
                for k in a + b
            ):
                continue
            drop.update(b)
            del keep[-size:]
            break
    if not drop:
        return line
    parts = []
    cursor = 0
    for i in sorted(drop):
        parts.append(line[cursor : tokens[i - 1].end()])
        cursor = tokens[i].end()
    parts.append(line[cursor:])
    return "".join(parts)


def polish(text, *, gaming=True, personal=(), punctuate=True, repairs=True, meaning=True):
    if not (punctuate or repairs or meaning) or not text.strip():
        return text
    custom = defaultdict(lambda: defaultdict(set))
    for value in personal:
        words = WORD.findall(value)
        if words:
            custom[catalog.normalize(words[0])][len(words)].add(catalog.normalize(value))
    result = []
    for line in text.split("\n"):
        tokens = list(WORD.finditer(line))
        if not tokens or len(line) > 32000:
            result.append(line)
            continue
        protected, quoted = locks(line, tokens, gaming, custom)
        if meaning:
            for _ in range(3):
                fixed = semantic.revise(line, tokens, protected, quoted, card_name if gaming else None)
                if fixed == line:
                    break
                line = fixed
                tokens = list(WORD.finditer(line))
                protected, quoted = locks(line, tokens, gaming, custom)
        if repairs:
            if CUE.search(line):
                fixed = repair(line, tokens, quoted, gaming)
                if line != fixed:
                    line = fixed
                    tokens = list(WORD.finditer(line))
                    protected, quoted = locks(line, tokens, gaming, custom)
            fixed = deduplicate(line, tokens, protected)
            if fixed != line:
                line = fixed
                tokens = list(WORD.finditer(line))
                protected, quoted = locks(line, tokens, gaming, custom)
        if punctuate and not LITERAL.search(line):
            # Internal boundaries of card titles and user phrases are immutable.
            line = punctuation(line, protected)
        result.append(line)
    return "\n".join(result)
