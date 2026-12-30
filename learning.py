"""Explicit, local phrase corrections. No keystroke or clipboard monitoring."""

import json
import re
from difflib import SequenceMatcher
from tempfile import NamedTemporaryFile

TOKEN = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
NEGATIONS = {"не", "ни", "нет", "без", "нельзя", "никогда", "ничего", "никто"}
LIMIT = 1000


def key(phrase):
    return " ".join(phrase.casefold().replace("’", "'").split())


def validate(before, after):
    for text in (before, after):
        if not isinstance(text, str) or not text or len(text) > 80 or len(text.split()) > 7:
            raise ValueError("Укажите с каждой стороны от 1 до 7 слов, до 80 символов.")
        if " ".join(TOKEN.findall(text)) != text or not any(c.isalpha() for c in text):
            raise ValueError("Нужны слова без знаков препинания. Допускаются дефис и апостроф.")
    if before == after or len(key(before)) < 3:
        raise ValueError("Укажите разные варианты. Исходная фраза должна содержать хотя бы 3 символа.")

    def negatives(t):
        return [s for s in key(t).split() if s in NEGATIONS]

    if negatives(before) != negatives(after):
        raise ValueError("Нельзя добавлять или убирать отрицание в автоматической замене.")


def changes(source, edited):
    """Offer replacements only. Discard inserted clauses, punctuation and deletions."""
    a, b = TOKEN.findall(source), TOKEN.findall(edited)
    if not a or not b or len(a) > 800 or len(b) > 800:
        return []
    found = {}
    for tag, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "replace":
            continue
        x, y = " ".join(a[i:j]), " ".join(b[k:l])
        try:
            validate(x, y)
        except ValueError:
            continue
        if key(x) in found and found[key(x)] != (x, y):
            found[key(x)] = None
        else:
            found[key(x)] = (x, y)
    return [pair for pair in found.values() if pair]


class Rules:
    def __init__(self, path):
        self.path = path
        self.error = ""
        self.rows = []
        self.lookup = {}
        try:
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, list) or not all(isinstance(r, list) and len(r) == 2 for r in data):
                    raise ValueError("Неверный формат замен.")
                self.install([tuple(r) for r in data])
        except (ValueError, OSError) as exc:
            self.error = f"Не удалось прочитать замены. {exc}"

    def install(self, rows):
        if len(rows) > LIMIT:
            raise ValueError(f"Доступно до {LIMIT} замен.")
        for a, b in rows:
            validate(a, b)
        self.rows = rows
        self.lookup = {key(a): b for a, b in rows}

    def write(self, rows):
        if self.error:
            raise ValueError(self.error)
        old = self.rows
        self.install(rows)
        tmp = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self.path.parent, mode="w", encoding="utf-8", delete=False) as out:
                tmp = self.path.parent / out.name
                json.dump(rows, out, ensure_ascii=False, indent=2)
            tmp.replace(self.path)
        except OSError:
            self.install(old)
            if tmp:
                tmp.unlink(missing_ok=True)
            raise

    def add(self, pairs):
        new = {}
        for before, after in pairs:
            a, b = " ".join(before.split()), " ".join(after.split())
            validate(a, b)
            new[key(a)] = (a, b)
        self.write(list(new.values()) + [r for r in self.rows if key(r[0]) not in new])

    def remove(self, before):
        self.write([r for r in self.rows if key(r[0]) != key(before)])

    def apply(self, text, applied=None):
        if not self.lookup:
            return text
        tokens = list(TOKEN.finditer(text))
        out = []
        start = 0
        for i, tok in enumerate(tokens):
            if tok.start() < start:
                continue
            for j in range(min(len(tokens), i + 7), i, -1):
                end = tokens[j - 1].end()
                segment = text[tok.start() : end]
                if "\n" in segment or len(segment) > 100:
                    continue
                replacement = self.lookup.get(key(segment))
                if replacement:
                    if applied is not None:
                        applied.append((" ".join(segment.split()), replacement))
                    if segment[0].isupper() and replacement[0].islower():
                        replacement = replacement[0].upper() + replacement[1:]
                    out.extend([text[start : tok.start()], replacement])
                    start = end
                    break
        return "".join(out) + text[start:]


def proposals(source, edited, applied):
    """Update an earlier correction at its source instead of chaining two substitutions."""
    result = changes(source, edited)
    if not applied:
        return result
    targets = {}
    for original, replacement in applied:
        targets.setdefault(key(replacement), set()).add(original)
    pairs = []
    for before, after in result:
        original = targets.get(key(before), set())
        if len(original) == 1 and key(source).count(key(before)) == 1:
            raw = next(iter(original))
            if key(raw) != key(after):
                before = raw
        pairs.append((before, after))
    return pairs
