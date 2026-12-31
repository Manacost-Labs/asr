"""Small, local phrase-boundary classifiers. No runtime ML packages."""

import json
import re
from functools import lru_cache

import catalog

MODEL = catalog.ROOT / "data/punct_ru.json"
WORD = re.compile(r"[\w]+(?:[’'‑-][\w]+)*")
SENTENCE = re.compile(r"[^.!?…\n]+(?:[.!?…]+|$)")
QUESTION = set(
    "кто что где когда почему зачем куда откуда сколько какой какая какие какого какую которым как чем кому кого можно нужно стоит надо есть будет будем взять сможешь правда успеем хочешь разве неужели".split()
)
LINKS = set(
    "а но зато однако чтобы если когда хотя пока потому которое которой которому котором которыми которым который которые которых которая которого которую где почему зачем как что ли пусть ведь".split()
)
REPORT = set(
    "объясни объясните объяснил сказать сказано договорились предлагаю решите заметили подозреваю жаль надеемся боюсь допустить признаю получается ожидаю уверен решил посмотри проверь забыл забудь забывай напоминаю написано говорится боюсь важно верю видел видно вижу вопрос говорили говорю говорят думаешь думал думаю заметил знаем знает знаешь знать знаю интересно кажется надеюсь написал напомни оказалось пишут подскажи покажи помнишь помню понимаю понял похоже предположим проверим проверить прочитал расскажи расскажите рассказать решат решил решили решим скажем скажи скажите сказал сказала сказали слышал спроси спросил спросить считаем считаешь считаю уверен уверена узнаем узнал узнать".split()
)
TRANSITION = set("затем теперь дальше потом давайте давай сначала сегодня".split())
CLAUSE = set("если когда хотя пока".split())
LI = set("можно надо стоит нужно есть будет будем успеем правда".split())


CANDIDATES = LINKS | QUESTION | TRANSITION


def asks_choice(words):
    return (
        words[0] in ("ты", "вы")
        and "или" in words
        and words[1] in {"будешь", "будете", "хочешь", "хотите", "берешь", "берете", "пойдешь", "пойдете"}
    )


def question_features(words):
    first = words[0]
    return [
        "bias",
        "first=" + first,
        "request"
        if first in {"можешь", "можете"} or (first in {"ты", "вы"} and words[1:2] in (["можешь"], ["можете"]))
        else "statement",
        "choice" if asks_choice(words) else "regular",
        "ask" if first in QUESTION - LI else "other",
        "li" if "ли" in words[1:4] else "plain",
        "indirect" if first in REPORT else "direct",
        "conditional"
        if first in CLAUSE
        and any(x in words[3:] for x in ("то", "тогда", "мы", "я", "вы", "лучше", "можно", "давайте"))
        else "simple",
        "intro"
        if first == "как" and words[1:2] in (["только"], ["всегда"], ["обычно"], ["правило"])
        else "normal",
    ]


def gap_features(words, i):
    a, b = words[i - 1 : i + 1]
    c = words[i + 1] if i + 1 < len(words) else ""
    features = ["bias", "after=" + a, "before=" + b, "next=" + c]
    if a == "то" and b == "что":
        features.append("relative")
    if a in REPORT:
        features.append("report")
        if b in QUESTION or b == "что":
            features.append("indirect")
    if b.startswith("котор"):
        features.append("relative")
    if b == "пока" and c == "не":
        features.append("until" if words[0] == "не" and i >= 3 else "wait")
    if a == "пожалуйста" or b == "пожалуйста":
        features.append("please")
    if (
        b in TRANSITION
        and i >= 2
        and c
        in {
            "мы",
            "я",
            "давай",
            "давайте",
            "нужно",
            "можно",
            "лучше",
            "надо",
            "берем",
            "будем",
            "апаем",
            "проверим",
            "выбираем",
            "смотрим",
        }
    ):
        features.append("new_step")
    if (
        b == "что"
        and a not in {"то", "это", "вот", "только", "за", "потому", "про", "на", "ни", "во", "еще", "если"}
        and c
        in {"я", "мы", "он", "она", "надо", "ты", "вы", "будет", "нужно", "можно", "завтра", "это", "все"}
    ):
        features.append("that")
    if b in LINKS:
        features.append("link")
    if b in QUESTION - LI:
        features.append("question")
    if b in TRANSITION:
        features.append("transition")
    if b in CLAUSE:
        features.append("clause")
    if b == "потому" and c == "что":
        features.append("because")
    if b == "что" and a == "потому":
        features.append("inside")
    if (
        words[0] in CLAUSE
        and i >= 3
        and b
        in {"то", "тогда", "мы", "я", "вы", "ты", "давай", "давайте", "нужно", "можно", "лучше", "стоит"}
    ):
        features.append("return")
    if b in {"но", "а", "однако", "зато"}:
        features.append("contrast")
    if i >= 3:
        features.append("long")
    if c == "ли":
        features.append("li")
    return features


@lru_cache(maxsize=1)
def model():
    try:
        data = json.loads(MODEL.read_text(encoding="utf-8"))
        if data.get("schema") == 1 and all(
            isinstance(data.get(k), dict) for k in ("comma", "break", "ask", "repair")
        ):
            return data
    except (OSError, ValueError, AttributeError):
        pass
    return None


def predict(head, features):
    weights = model()[head]
    return sum(weights.get(f, 0) for f in features) > 0


def punctuation(line, protected):
    """Predict boundaries at word gaps, and question intonation at sentence ends."""
    if not model() or not line.strip():
        return line
    out = []
    cursor = 0
    previous_title = False
    for part in SENTENCE.finditer(line):
        tokens = list(WORD.finditer(line, *part.span()))
        if not tokens:
            continue
        words = [catalog.normalize(t[0]) for t in tokens]
        begin = 0
        returned = False
        greeting = words[0] in {"привет", "здравствуйте", "добрый"} and len(words) > 2
        for i, tok in enumerate(tokens):
            a = tok.start()
            if i:
                gap = line[tokens[i - 1].end() : a]
                if not gap.isspace() and "," in gap:
                    returned = True
                    if greeting and words[i] in QUESTION:
                        begin = i
                if not gap.isspace() or a in protected:
                    continue
                b = words[i]
                if (
                    greeting
                    and i == (2 if words[0] == "добрый" and words[1] in {"день", "вечер"} else 1)
                    and b in QUESTION
                ):
                    out.append(line[cursor : tokens[i - 1].end()] + ",")
                    cursor = tokens[i - 1].end()
                    begin = i
                    continue
                if (
                    i == 1
                    and words[0] in {"ребят", "короче", "походу"}
                    and b in {"сначала", "давай", "давайте", "мы", "я", "надо", "нам"}
                    and tokens[0].start() not in protected
                ):
                    out.append(line[cursor : tokens[0].end()] + ",")
                    cursor = tokens[0].end()
                    returned = True
                    continue
                if b == "пожалуйста" and words[i - 1] == "и":
                    continue
                please = words[i - 1] == "пожалуйста" or b == "пожалуйста"
                if not please and b not in CANDIDATES and (returned or words[begin] not in CLAUSE):
                    continue
                if i >= 2 and words[i - 2 : i + 1] in (["вместо", "того", "чтобы"], ["для", "того", "чтобы"]):
                    continue
                if b == "что" and words[i - 1] == "то" and i >= 2 and words[i - 2] in {"только", "за"}:
                    continue
                features = gap_features(words, i)
                if returned and "return" in features:
                    features.remove("return")
                if b == "что" and words[i - 1] == "потому":
                    continue
                if (
                    (
                        i - begin >= 3
                        or (
                            i - begin == 2
                            and b in TRANSITION
                            and ("new_step" in features or words[i - 1] == "привет")
                        )
                    )
                    and i + 1 < len(words)
                    and b in TRANSITION | QUESTION
                    and words[i - 1] not in {"и", "а", "но", "что", "чтобы", "или", "если", "когда"}
                    and words[i - 1] not in REPORT
                    and predict("break", features)
                ):
                    out.append(line[cursor : tokens[i - 1].end()] + ". ")
                    cursor = a
                    returned = False
                    begin = i
                elif predict("comma", features):
                    returned = True
                    out.append(line[cursor : tokens[i - 1].end()] + ",")
                    cursor = tokens[i - 1].end()
                    continue
                else:
                    continue
            if re.match("[а-яё]", tok[0]) and a not in protected and (i or not previous_title):
                out.append(line[cursor:a] + line[a].upper())
                cursor = a + 1
        tail = part.end()
        last = tokens[-1].end()
        previous_title = tokens[-1].start() in protected and bool(re.search("[.!?…]", line[last:tail]))
        request = words[begin] in {"можешь", "можете"} or (
            words[begin] in {"ты", "вы"}
            and words[begin + 1 : begin + 2] in (["можешь"], ["можете"])
            and (len(words) - begin > 2 and words[begin + 2] not in {"не", "просто", "также", "всегда"})
        )
        question = (
            request
            or asks_choice(words[begin:])
            or words[begin] in QUESTION
            or "ли" in words[begin + 1 : begin + 4]
        )
        question = (
            question
            and tokens[begin].start() not in protected
            and len(words) - begin > 1
            and predict("ask", question_features(words[begin:]))
        )
        if question and line[last:tail] == ".":
            out.append(line[cursor:last] + "?")
            cursor = tail
        elif tail == len(line) and not line[last:tail].strip():
            out.append(line[cursor:last] + ("?" if question else "."))
            cursor = last
    return "".join(out) + line[cursor:]
