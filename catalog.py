"""Offline Hearthstone catalogue and TinyASR phrase encoding."""

import gzip
import json
import re
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
GROUPS = {"cards": "Коллекция", "battlegrounds": "Поля сражений", "related": "Связанные"}


def normalize(text):
    return " ".join(text.casefold().replace("ё", "е").replace("’", "'").split())


def spoken(text):
    return " ".join(text.translate(str.maketrans({"’": "'", "–": "-", **{c: " " for c in '()[]"'}})).split())


@lru_cache(maxsize=1)
def rows():
    with gzip.open(ROOT / "data/cards.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def index():
    return [(normalize(ru + " " + en), ru, en, str(dbf), group) for ru, en, dbf, group in rows()]


def search(query="", category=None):
    query = normalize(query)
    matches = []
    for key, ru, en, num, g in index():
        if category and g != category:
            continue
        if query.isdecimal():
            if query != num:
                continue
        elif query not in key:
            continue
        matches.append((ru, en, num, g))
    if query:
        matches.sort(
            key=lambda r: (
                query not in (normalize(r[0]), normalize(r[1])),
                not normalize(r[0]).startswith(query),
            )
        )
    return matches


@lru_cache(maxsize=2)
def card_lines(category=None):
    # A leading tab selects the lower, capped weight in our TinyASR patch.
    return "\n".join(
        "\t" + s for s in dict.fromkeys(spoken(r[0]) for r in rows() if not category or r[3] == category)
    )


@lru_cache(maxsize=2)
def spoken_forms(category=None):
    """Names in every case and player slang. Leading tabs select the tier, see src/spot.rs."""
    with gzip.open(ROOT / "data/forms.json.gz", "rt", encoding="utf-8") as f:
        items = json.load(f)
    bit = 1 if category == "battlegrounds" else 3
    tier = ("\t", "\t\t", "", "\t\t\t", "\t\t\t\t")
    return "\n".join(tier[kind] + form + "\t" * declined for form, mask, kind, declined in items if mask & bit)


def all_hints(core, category=None):
    return (core + b"\n" if core else b"") + card_lines(category).encode()


# Approximate Russian pronunciation. Collapse spelling variants, not every vowel:
# short queries remain useful and the index keeps distinct card names separate.

LETTERS = str.maketrans("оыэяюёбвгджзщ", "аиеауа" + "пфктшсш", "ьъ")
SOUND_PARTS = re.compile(r"[а-яё]+")
REPEAT = re.compile(r"(.)\1+")


def sound(text):
    parts = "".join(SOUND_PARTS.findall(text.casefold()))
    parts = parts.replace("тся", "ца").replace("дс", "ц").replace("тс", "ц")
    return REPEAT.sub(r"\1", parts.translate(LETTERS))


@lru_cache(maxsize=1)
def sounds():
    by_sound = defaultdict(list)
    for row in index():
        ru = row[1]
        key = sound(ru)
        if key:
            by_sound[key].append(row)
    return dict(by_sound)


def near(a, b, limit):
    """Bounded Levenshtein, including a fast path for one extra or missing sound."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    if a == b:
        return 0
    if limit == 0:
        return 1
    if len(a) > len(b):
        a, b = b, a
    start = 0
    while start < len(a) and a[start] == b[start]:
        start += 1
    if start == len(a):
        return len(b) - len(a)
    if limit == 1:
        return 1 if a[start + 1 if len(a) == len(b) else start :] == b[start + 1 :] else 2
    a, b = a[start:], b[start:]
    return 1 + min(near(a[1:], b[1:], limit - 1), near(a, b[1:], limit - 1), near(a[1:], b, limit - 1))


def by_ear(query, category=None):
    """Suggest card IDs grouped by name. Exact spelling and ID always stay first."""
    hits = search(query, category)
    if not re.fullmatch(r"[а-яёА-ЯЁ \-–'’.,!]+", query.strip()):
        return hits, 0
    q = sound(query)
    if not 4 <= len(q) <= 60:
        return hits, 0
    exact = {h[2] for h in hits}
    ranked = []
    limit = 0 if len(q) < 5 else (1 if len(q) < 10 else 2)
    for key, values in sounds().items():
        if q in key:
            score = (0 if q == key else 1, key.index(q) > 0, len(key))
        elif abs(len(key) - len(q)) <= limit and limit:
            # At least one of these disjoint parts must survive limit edits.
            pieces = limit + 1
            if not any(q[len(q) * i // pieces : len(q) * (i + 1) // pieces] in key for i in range(pieces)):
                continue
            edits = near(q, key, limit)
            if edits > limit:
                continue
            score = (edits + 1, False, len(key))
        else:
            continue
        for _, ru, en, num, g in values:
            if num not in exact and (not category or g == category):
                ranked.append((score, ru, en, num, g))
    extra = [(ru, en, num, g) for _, ru, en, num, g in sorted(ranked)[:100]]
    # A full spoken name such as "к тун" outranks incidental substrings.
    combined = hits + extra
    combined.sort(key=lambda r: 0 if normalize(r[0]) == normalize(query) else 1 if sound(r[0]) == q else 2)
    return combined, len(extra)


@lru_cache(maxsize=1)
def _proper_groups():
    # Keep only useful names. Never retain the full bilingual search index for dictation.
    proper = re.compile(r"[А-ЯЁ][а-яё]{2,}(?:[ -][А-ЯЁ][а-яё]{2,}){1,2}")
    candidates = {sound(name): name for name, *_ in rows() if proper.fullmatch(name)}
    groups = defaultdict(set)
    for name, _, _, group in rows():
        key = sound(name)
        if key in candidates:
            if name != candidates[key] or len(key) < 8:
                del candidates[key]
            else:
                groups[key].add(group)
    return {key: (name, groups[key]) for key, name in candidates.items()}


@lru_cache(maxsize=2)
def proper_names(category=None):
    return {k: name for k, (name, groups) in _proper_groups().items() if not category or category in groups}


def release_search():
    sounds.cache_clear()
    index.cache_clear()


@lru_cache(maxsize=1)
def literal_index():
    """Store distinct lengths as small bit masks instead of thousands of Python sets."""
    masks = {}
    titles = set()
    for title, *_ in rows():
        if "–" in title or "’" in title:
            titles.add(normalize(spoken(title).strip(".!?…")))
        tokens = list(re.finditer(r"\w+", title))
        if tokens:
            first = normalize(tokens[0][0])
            masks[first] = masks.get(first, 0) | (1 << len(tokens))
            titles.add(normalize(title[tokens[0].start() : tokens[-1].end()]))
    lengths = {m: tuple(n for n in range(1, m.bit_length()) if m & (1 << n)) for m in set(masks.values())}
    return {first: lengths[mask] for first, mask in masks.items()}, titles


def literal_starts(text):
    """All word starts inside exact catalogue spans. Never replace part of a longer title."""
    sizes, titles = literal_index()
    tokens = list(re.finditer(r"\w+", text))
    keep = set()
    for i, t in enumerate(tokens):
        for size in sizes.get(normalize(t[0]), ()):
            end = i + size
            if end <= len(tokens) and normalize(text[t.start() : tokens[end - 1].end()]) in titles:
                keep.update(w.start() for w in tokens[i:end])
    return keep


def restore_names(text, category=None):
    names = proper_names(category)
    text = RIVENDARE.sub(lambda m: restore_inflected(m, names), text)
    parts = list(re.finditer(r"\b[а-яёА-ЯЁ]+\b", text))
    protected = literal_starts(text)
    start = 0
    out = []
    for i, word in enumerate(parts):
        if word.start() < start:
            continue
        for end in range(min(len(parts), i + 4), i + 1, -1):
            segment = text[word.start() : parts[end - 1].end()]
            if not re.fullmatch(r"[а-яёА-ЯЁ]+(?:[ -][а-яёА-ЯЁ]+)+", segment):
                continue
            if any(w.group().lower() in {"не", "ни", "нет", "без"} for w in parts[i:end]):
                continue
            name = names.get(sound(segment))
            if (
                name
                and normalize(segment) != normalize(name)
                and any(part.start() in protected for part in parts[i:end])
            ):
                continue
            if name and len(name.split()) <= end - i:
                # Final spelling must also be close: no changes based on sound alone.
                a = re.sub("[ -]", "", name.lower())
                b = re.sub("[ -]", "", segment.lower())
                if near(a, b, 2) <= 2:
                    out.extend([text[start : word.start()], name])
                    start = parts[end - 1].end()
                    break
    return "".join(out) + text[start:]


# Accept inflected proper names only as a pair, with matching case endings.
RIVENDARE = re.compile(r"\b(ти[тд]|барон)(а|у|ом|е)?[ \t]+р[ие]в[еэи]нд[еэ]р(а|у|ом|е)?\b", re.I)


def restore_inflected(match, names):
    first = "Тит" if match[1].casefold().startswith("ти") else "Барон"
    ending = (match[2] or "").lower()
    if ending != (match[3] or "").lower() or sound(first + " Ривендер") not in names:
        return match[0]
    return first + ending + " Ривендер" + ending
