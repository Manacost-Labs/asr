"""Incremental cosine classifier on a frozen phrase encoder and local lexical features."""

import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from tempfile import NamedTemporaryFile

import context_lm as lm
from learning import LIMIT, changes, key, validate

# Only complete, reviewable replacements are eligible. No recording or sentence is stored.
WORDS = re.compile(r"[а-яё]+(?:[ -][а-яё]+){0,6}", re.I)


def unit(data):
    norm = math.sqrt(sum(x * x for x in data.values()))
    return {i: x / norm for i, x in data.items()} if norm else {}


def vector(left, right):
    encoder = lm.model()
    if not encoder:
        return {}
    fillers = {
        "можно",
        "пора",
        "надо",
        "лучше",
        "сейчас",
        "будем",
        "хочу",
        "просто",
        "давай",
        "нужно",
        "опять",
    }
    left = [w for w in left[-lm.WINDOW :] if w not in fillers]
    right = [w for w in right[: lm.WINDOW] if w not in fillers]
    lexical = {}
    for token in lm.features(left, right):
        # Sparse feature IDs let the classifier retain cues absent from the bundled vocabulary.
        idx = "w" + hashlib.blake2s(token.encode(), digest_size=8).hexdigest()
        lexical[idx] = 1 if token[0] in "<>" else 1.6
    if not lexical:
        return {}
    hidden = unit({str(i): x for i, x in enumerate(encoder.encode(left, right))})
    return unit({**unit(lexical), **{k: 0.72 * v for k, v in hidden.items()}})


@dataclass
class Example:
    before: str
    after: str
    bg: bool
    weights: dict
    count: int = 1

    def identity(self):
        return key(self.before), key(self.after), self.bg


def sample(text, before, after, bg):
    """Use one unambiguous source occurrence, bounded by the current sentence."""
    if before == after:
        if len(before) < 3 or len(before) > 80:
            return
    else:
        validate(before, after)
    if len(text) > 32000 or not WORDS.fullmatch(before) or not WORDS.fullmatch(after):
        return
    if len(lm.TOKEN.findall(before)) > 7:
        return
    matches = []
    for sentence in lm.BOUNDARY.finditer(text):
        tokens = list(lm.TOKEN.finditer(text, *sentence.span()))
        words = [t[0].casefold().replace("ё", "е") for t in tokens]
        length = len(lm.TOKEN.findall(before))
        for i in range(len(words) - length + 1):
            end = i + length
            if key(text[tokens[i].start() : tokens[end - 1].end()]) != key(before):
                continue
            v = vector(words[:i], words[end:])
            matches.append(Example(before, after, bg, v))
            if len(matches) > 1:
                return
    if matches and matches[0].weights:
        return matches[0]


class PersonalModel:
    """One learned output vector per source/target/profile. Each update adds a normalized
    training vector to the sufficient statistics for that class, then renormalizes at inference."""

    def __init__(self, path):
        self.path = path
        self.error = ""
        self.install([])
        try:
            if not path.exists():
                return
            data = json.loads(path.read_text(encoding="utf-8"))
            if (
                not isinstance(data, dict)
                or data.get("schema") != 1
                or not isinstance(data.get("classes"), list)
            ):
                raise ValueError("Неверная версия модели.")
            self.install([Example(**row) for row in data["classes"]])
        except (ValueError, TypeError, OverflowError, OSError) as exc:
            self.error = f"Не удалось загрузить личную модель. {exc}"

    def install(self, rows):
        if len(rows) > LIMIT:
            raise ValueError(f"Доступно до {LIMIT} вариантов.")
        index = defaultdict(list)
        for row in rows:
            if row.before != row.after:
                validate(row.before, row.after)
            if not (3 <= len(row.before) <= 80):
                raise ValueError("Неверная длина примера.")
            if (
                not WORDS.fullmatch(row.before)
                or not WORDS.fullmatch(row.after)
                or type(row.bg) != bool
                or type(row.count) != int
                or row.count < 1
                or not isinstance(row.weights, dict)
                or not row.weights
                or not all(
                    type(v) in (float, int) and math.isfinite(v) and abs(v) <= row.count
                    for v in row.weights.values()
                )
            ):
                raise ValueError("Повреждены данные обучения.")
            index[(key(row.before), row.bg)].append((row, unit(row.weights)))
        self.rows = rows
        self.index = index
        self.starts = {lm.TOKEN.search(k)[0].replace("ё", "е") for k, bg in index}

    def write(self, rows):
        if self.error:
            raise ValueError(self.error)
        old = self.rows
        tmp = None
        self.install(rows)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self.path.parent, mode="w", encoding="utf-8", delete=False) as out:
                tmp = self.path.parent / out.name
                json.dump(
                    {"schema": 1, "classes": [asdict(r) for r in rows]},
                    out,
                    ensure_ascii=False,
                    allow_nan=False,
                )
            tmp.replace(self.path)
        except (OSError, ValueError, TypeError):
            self.install(old)
            if tmp:
                tmp.unlink(missing_ok=True)
            raise

    def train(self, samples):
        if not samples:
            return
        entries = {r.identity(): r for r in self.rows}
        for e in samples:
            # Supersede a contradictory lesson given for the same context.
            for k, prev in list(entries.items()):
                if k[0] == key(e.before) and k[2] == e.bg and k != e.identity():
                    v = unit(prev.weights)
                    if sum(v.get(f, 0) * x for f, x in e.weights.items()) > 0.97:
                        del entries[k]
            old = entries.pop(e.identity(), None)
            if old:
                weights = dict(old.weights)
                for k, v in e.weights.items():
                    weights[k] = weights.get(k, 0) + v
                # Bound each sparse head, retaining the strongest accumulated evidence.
                if len(weights) > 512:
                    weights = dict(sorted(weights.items(), key=lambda x: -abs(x[1]))[:512])
                e = Example(e.before, e.after, e.bg, weights, old.count + 1)
            entries = {e.identity(): e, **entries}
        self.write(list(entries.values()))

    def remove(self, row):
        self.write([r for r in self.rows if r.identity() != row.identity()])

    def predict(self, original, left, right, bg):
        candidates = self.index.get((key(original), bg))
        if not candidates:
            return
        v = vector(left, right)
        if not v:
            return
        ranked = []
        for row, weights in candidates:
            score = sum(value * weights.get(k, 0) for k, value in v.items())
            ranked.append((score, row))
        ranked.sort(key=lambda x: -x[0])
        score, best = ranked[0]
        if score < (0.62 if best.count == 1 else 0.54):
            return
        if len(ranked) > 1 and score - ranked[1][0] < 0.14:
            return
        if best.before == best.after:
            return original
        value = best.after
        if original[0].isupper() and value[0].islower():
            value = value[0].upper() + value[1:]
        return value


def lessons(baseline, edited, accepted, bg):
    """Learn against the pre-model phrase, including rejection of an automatic edit."""
    options = {}
    if not baseline or len(baseline) > 32000:
        return options
    source = baseline
    for edit in reversed(accepted):
        source = edit.undo(source)
    for before, after in changes(baseline, edited):
        original = before
        matching = [e for e in accepted if key(e.after) == key(before)]
        if len(matching) == 1 and key(baseline).count(key(before)) == 1:
            original = matching[0].before
        try:
            row = sample(source, original, after, bg)
        except ValueError:
            continue
        if row:
            options[before, after] = row
    return options
