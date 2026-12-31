"""Conservative Russian hesitation removal for ASR output only."""

import re

# Match isolated sounds only. A single а, о, и or у is a real Russian word.
_SOUND = re.compile(
    r"(?<![\w@./+#-])(?:(?P<split>[эаоум])(?:[ \t]+(?P=split)){2,}|(?P<pair>[аоуы])[-‑–](?P=pair)|э(?:[-‑–]?э)+(?:[-‑–]?м)*|э[-‑–]?м+|"
    r"э|м(?:[-‑–]?м)+|(?P<vowel>[аоуы])(?:[-‑–]?(?P=vowel)){2,})"
    r"(?![\w@/+#-]|\.\w)",
    re.I,
)
_PROTECTED = re.compile(r'«[^»]*»|“[^”]*”|„[^“]*“|"[^"]*"|`[^`]*`|(?<!\S)\S*(?:@|://)\S*')
_METALANGUAGE = re.compile(
    r"\b(?:слов[оа]|букв[ауые]|звук[аи]?|напиши|означает|сокращение|произнеси)\s*$", re.I
)
_CLAUSE = re.compile(r"(?:что|чтобы|если|но|когда|хотя|как|где|потому|а|котор\w+)\b", re.I)
_LEAD = re.compile(r"^[ \t,;:…!?\.–—-]*")
_BETWEEN = re.compile(r"[ \t,;:…!?\.–—-]*")
_TRAIL = re.compile(r"[ \t,…\.]*")


def _sounds(line):
    spans = iter(_PROTECTED.finditer(line))
    protected = next(spans, None)
    for m in _SOUND.finditer(line):
        start, end = m.span()
        while protected and protected.end() <= start:
            protected = next(spans, None)
        if protected and protected.start() <= start:
            continue
        if m[0].lower() == "э" and (m[0] == "Э" and start > 0 or start > 0 and line[start - 1] in "–‑"):
            continue
        if m[0] in ("ООО", "ААА", "МММ", "ММ", "ЭМ"):
            continue
        if m[0].lower() == "мм" and line[max(0, start - 12) : start].rstrip()[-1:].isdigit():
            continue
        if _METALANGUAGE.search(line[max(0, start - 26) : start]):
            continue
        # Company names are sometimes returned in lower case.
        if m[0].lower() == "ооо" and re.match(r'\s*[«"„“]', line[end : end + 8]):
            continue
        yield start, end


def _line(line):
    groups = []
    for start, end in _sounds(line):
        if groups and _BETWEEN.fullmatch(line, groups[-1][1], start):
            groups[-1] = (groups[-1][0], end)
        else:
            groups.append((start, end))
    if not groups:
        return line
    parts = []
    cursor = 0
    capitalize = False
    for start, end in groups:
        left = line[cursor:start].rstrip(" \t")
        if capitalize and re.match("[а-яё]", left):
            left = left[0].upper() + left[1:]
        right = _TRAIL.match(line, end).end()
        if cursor == 0 and _LEAD.fullmatch(left):
            right = _BETWEEN.match(line, end).end()
            left = ""
        else:
            suffix = line[end:right]
            clause = _CLAUSE.match(line, right) or re.search(
                r"\b(?:думаю|кажется|значит|наверное|конечно|кстати|например|да|нет|о),$", left, re.I
            )
            sentence_end = right == len(line) or ("." in suffix and line[right].isupper())
            if left.endswith(",") and (sentence_end or line[right] in "!?;:" or not clause):
                left = left[:-1].rstrip(" \t")
            if sentence_end and left and "." in suffix and left[-1] not in ".!?":
                left += "."
            if left and right < len(line) and line[right] not in "!?;:.)»":
                left += " "
        capitalize = not left or left.rstrip().endswith((".", "!", "?"))
        parts.append(left)
        cursor = right
    last = line[cursor:]
    parts.append(last[0].upper() + last[1:] if capitalize and re.match("[а-яё]", last) else last)
    result = "".join(parts)
    if not re.search(r"\w", result):
        return ""
    return result


def clean_speech(text):
    """Keep punctuation and paragraph boundaries outside the edited spans."""
    if not _SOUND.search(text):
        return text
    lines = [_line(line) for line in text.split("\n")]
    return "\n".join(lines).strip("\n")
