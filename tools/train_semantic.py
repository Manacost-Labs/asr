"""Reproduce the CPU-only edit scorer. Development dependencies only."""

import json
from itertools import permutations

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from dictation_edit import category
from punctuate import WORD
from semantic import MODEL, candidates


def corpus():
    actions = [
        ("давай", "апнем таверну", "заморозим стол", "сыграем в темп", "заберем пару"),
        ("мне нужно", "закончить текст", "подготовить новость", "отправить письмо", "проверить почту"),
        (
            "ребята",
            "я хочу взять мурлока",
            "я хочу купить пирата",
            "я хочу копить золото",
            "я хочу собрать пару",
        ),
        ("кажется", "мы будем играть", "мы будем работать", "мы будем спать", "мы будем тренироваться"),
        ("пожалуйста", "напиши в чат", "отправь письмо", "перенеси встречу", "скинь ссылку"),
        ("мы", "ставим существо", "фризим стол", "апаем таверну", "покупаем карту"),
    ]
    for cue in (
        "нет",
        "ой",
        "я имела в виду",
        "точнее",
        "вернее",
        "хотя нет",
        "стоп",
        "поправка",
        "ой нет",
        "я передумал",
    ):
        for prefix, *group in actions:
            for a, b in permutations(group, 2):
                for lead in ("", "лучше "):
                    if lead and b.startswith(("я ", "мы ")):
                        continue
                    target = prefix + " " + lead + b
                    if lead and prefix == "мне нужно":
                        target = "мне " + lead + b
                    yield f"{prefix} {a} {cue} {lead}{b}", target
                    yield f"{prefix} {a} и {a} {cue} {lead}{b}", None
                    yield f"{prefix} {a} или {a} {cue} {lead}{b}", None
                    yield f"{prefix} {a} {cue} {lead}{b} есть время", None
        for prefix, group in [
            (
                "встречаемся",
                ("завтра в три", "в понедельник в два", "в среду в десять", "во вторник в восемь"),
            ),
            ("поставь карту", ("слева", "справа", "по центру", "на левый край")),
            ("поставь", ("Кадгара слева", "Малигоса справа", "Зиллиакса в центре", "Рагнароса на край")),
        ]:
            for a, b in permutations(group, 2):
                for lead in ("", "лучше "):
                    yield f"{prefix} {a} {cue} {lead}{b}", prefix + " " + b
                    yield f"{prefix} {a} {cue} {lead}{b} есть", None
        for prefix, *group in actions:
            if prefix not in ("мы", "мне нужно", "давай", "пожалуйста"):
                continue
            for a, b in permutations(group, 2):
                yield f"{prefix} сначала {a} потом {b} {cue} наоборот", f"{prefix} сначала {b}, потом {a}"
                yield f"{prefix} сначала {a} а затем {b} {cue} наоборот", f"{prefix} сначала {b}, а затем {a}"


def main():
    x, y = [], []
    count = 0
    for line, target in corpus():
        count += 1
        for start, end, new, f in candidates(
            line, list(WORD.finditer(line)), set(), set(), lambda s: category(s, True) == "card"
        ):
            x.append(dict.fromkeys(f, 1))
            y.append(line[:start] + new + line[end:] == target)
    vec = DictVectorizer()
    clf = LogisticRegression(C=2, max_iter=500, fit_intercept=False).fit(vec.fit_transform(x), y)
    weights = {k: round(100 * v) for k, v in zip(vec.get_feature_names_out(), clf.coef_[0]) if round(100 * v)}
    MODEL.write_text(
        json.dumps(dict(schema=1, examples=count, weights=weights), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(count, len(y), sum(y), MODEL.stat().st_size)


if __name__ == "__main__":
    main()
