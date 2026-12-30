"""Offline Hearthstone catalogue and TinyASR phrase encoding."""
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
GROUPS = {"cards": "Коллекция", "battlegrounds": "Поля сражений", "related": "Связанные"}


def normalize(text):
    return " ".join(text.casefold().replace("ё","е").replace("’","'").split())


def spoken(text):
    return " ".join(text.translate(str.maketrans({"’": "'", "–": "-", **{c: " " for c in '()[]"'}})).split())


@lru_cache(maxsize=1)
def rows():
    with gzip.open(ROOT / "data/cards.json.gz","rt", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def index():
    return [(normalize(ru + " " + en), ru, en, str(dbf), group) for ru,en,dbf,group in rows()]


def search(query="", category=None):
    query = normalize(query)
    matches = []
    for key,ru,en,num,g in index():
        if category and g != category:
            continue
        if query.isdecimal():
            if query != num:
                continue
        elif query not in key:
            continue
        matches.append((ru,en,num,g))
    if query:
        matches.sort(key=lambda r: (query not in (normalize(r[0]),normalize(r[1])), not normalize(r[0]).startswith(query)))
    return matches


@lru_cache(maxsize=1)
def card_lines():
    # A leading tab selects the lower, capped weight in our TinyASR patch.
    return "\n".join("\t"+s for s in dict.fromkeys(spoken(r[0]) for r in rows()))


def all_hints(core):
    return (core + b"\n" if core else b"") + card_lines().encode()
