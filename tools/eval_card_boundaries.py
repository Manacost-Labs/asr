"""Reproducible word-boundary stress test, no TTS or recordings."""

import re
from collections import Counter

import catalog
from context_lm import correct

PERSON = re.compile(r"[А-ЯЁ][а-яё]+(?:[ -][А-ЯЁ][а-яё]+){1,2}")


def examples():
    # Keep one initial vowel and the case ending; delete an internal vowel
    # from the last component to simulate a reduced unstressed syllable.
    for title in sorted({r[0] for r in catalog.rows()}):
        if not PERSON.fullmatch(title) or len(catalog.sound(title)) < 10:
            continue
        parts = re.split("[ -]", title.lower())
        last = parts[-1]
        vowels = [i for i, c in enumerate(last) if c in "аоуыэиеёюя" and 0 < i < len(last) - 1]
        if len(vowels) < 2:
            continue
        i = vowels[1]
        broken = "".join(parts[:-1]) + last[:i] + last[i + 1 :]
        if broken not in catalog.literal_index()[1]:
            yield title, broken


def main():
    stats = Counter()
    for title, broken in examples():
        prefix = "В колоду добавил "
        phrase = prefix + broken + "."
        fixed = correct(phrase)
        if fixed == prefix + title + ".":
            stats["restored"] += 1
        elif fixed == phrase:
            stats["unchanged"] += 1
        else:
            stats["other"] += 1
            if stats["other"] <= 5:
                print(title, broken, fixed)
    print(sum(stats.values()), dict(stats))


if __name__ == "__main__":
    main()
