"""Regenerate the small Russian boundary classifier. Training only, never imported by the app."""

import json
from itertools import product

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from dictation_edit import repair_features
from punctuate import MODEL, REPORT, TRANSITION, WORD, gap_features, question_features


def examples():
    phrases = [
        "мы апаем таверну",
        "всё получится",
        "можно брать триплет",
        "стоит подождать",
        "я приду завтра",
        "мы уже на месте",
        "нужно проверить статью",
        "вы успеете",
        "будем играть через драконов",
        "есть время",
        "ты готов",
        "я хочу роллить",
    ]
    questions = [
        "что делать дальше",
        "как собрать триплет",
        "почему ты не отвечаешь",
        "где моя колода",
        "какую карту взять",
        "зачем нам это",
        "когда будет патч",
        "кто сейчас ходит",
        "куда поставить Бранна",
        "сколько стоит подписка",
        "можно ли апать таверну",
        "стоит ли брать пару",
        "надо ли идти",
        "есть ли у нас время",
        "будем ли мы играть",
        "успеем ли мы",
        "ты готов ли начать",
        "разве это работает",
        "неужели это возможно",
        "откуда у тебя дракон",
        "какой сейчас тир",
        "какая карта сильнее",
        "какие карты взять",
        "чем лучше играть",
        "кого оставить",
        "кому дать щит",
    ]
    for subject in ("ты можешь", "вы можете", "можете", "можешь"):
        for request in (
            "прислать отчет",
            "помочь с игрой",
            "ответить мне",
            "объяснить правила",
            "показать пример",
            "проверить текст",
        ):
            yield f"{subject} {request}?"
    for subject in ("ты будешь", "вы хотите", "ты берешь", "вы пойдете"):
        for options in (
            "играть или спать",
            "писать или читать",
            "брать дракона или пирата",
            "роллить или апать",
            "сегодня или завтра",
        ):
            yield f"{subject} {options}?"
    for action in ("пришли", "посмотри", "напиши", "сделай", "проверь", "отправь", "покажи"):
        for obj in ("мой файл", "документы", "мне гайд", "эту карту", "нашу колоду"):
            yield f"{action}, пожалуйста, {obj}."
            yield f"пожалуйста, {action} {obj}."
            yield f"{action} {obj}, пожалуйста."
    for start in ("мы победили", "всем привет", "я вернулся", "мы готовы", "все получилось"):
        for step in ("теперь", "потом", "дальше", "затем", "сегодня"):
            for action in ("мы проверим", "можно поиграть", "нужно идти", "давайте обсудим"):
                yield f"{start}. {step} {action}."
    for s in phrases:
        yield s + "."
        for other in ("не нашли пару", "не получилось", "не сегодня", "не будем рисковать", "не сейчас"):
            yield f"{s}, но {other}."
            yield f"{s}, а {other}."
        for action in ("покупай эту карту", "начинай запись", "отправляй письмо", "играй за него"):
            yield f"не {action}, пока не проверишь результат."
        for intro in ("я хочу сказать", "они решили", "мы договорились", "мне кажется", "мы думаем"):
            yield f"{intro}, что {s}."
        for q in [
            "как дела",
            "когда выйдет патч",
            "когда обновление",
            "когда играть",
            "сколько маны",
            "кто победит",
        ]:
            yield q + "?"
            yield f"{s}. {q}?"
        for step in ("теперь", "потом", "затем", "дальше"):
            for action in (
                "мы играем",
                "я проверю",
                "можно апать",
                "нужно выбирать",
                "берем карту",
                "надо роллить",
                "смотрим результат",
            ):
                yield f"{s}. {step} {action}."
        for intro in ("лучше", "нам", "вы", "я", "он", "мы"):
            yield f"{intro} пока не готовы и {s}."
        for clause in (
            "которое мы ждем",
            "которой не хватает",
            "которому я верю",
            "котором речь",
            "которыми мы играем",
            "которым мы рады",
            "которая дает три маны",
            "которые нужны",
            "который остался",
            "которую хочу",
            "которых много",
            "которого надо найти",
        ):
            yield f"{s}, {clause}."
        for intro in (
            "мне сказали",
            "я хочу знать",
            "мы решили",
            "я хотел бы узнать",
            "ты знаешь",
            "расскажи",
            "я хочу понять",
        ):
            for q in [
                "что будет завтра",
                "когда выйдет патч",
                "где колода",
                "как играть",
                "стоит ли апать",
                "почему мы проиграли",
            ]:
                yield f"{intro}, {q}."
    for q in questions:
        yield q + "?"
    for first in (
        "что",
        "где",
        "почему",
        "зачем",
        "сколько",
        "когда",
        "куда",
        "как",
        "кто",
        "кого",
        "чем",
        "кому",
        "какой",
        "какая",
        "какие",
        "какую",
        "откуда",
    ):
        for second in (
            "ты думаешь",
            "вы предлагаете",
            "можно купить",
            "нужно взять",
            "мы играем",
            "происходит",
            "купить на пятом ходу",
            "будет завтра",
            "стоит брать",
            "делать сейчас",
            "выйдет новый патч",
            "осталось на столе",
        ):
            yield first + " " + second + "?"
    for intro in ("как обычно", "как правило", "как всегда", "как только пришел Бранн"):
        for s in phrases:
            yield f"{intro}, {s}."
    for s in phrases:
        yield f"это то, что {s}."
        yield f"мы выбрали то, что {s}."

    for s, t in product(phrases, phrases):
        for link in ("но", "а", "зато", "однако", "хотя", "если", "когда", "пока", "чтобы", "потому что"):
            yield f"{s}, {link} {t}."
        yield f"{s} и {t}."
    for s in phrases:
        for report in sorted(REPORT):
            yield f"я {report}, что {s}."
        for lead in ("если", "когда", "хотя", "пока"):
            for after in (
                "то я приду",
                "тогда мы успеем",
                "мы успеем",
                "я проверю",
                "лучше подождать",
                "можно брать пару",
                "давайте начнём",
                "вы сможете ответить",
            ):
                yield f"{lead} {s}, {after}."
        for q in questions:
            yield f"{s}. {q}?"
            for report in ("скажи", "подскажи", "знаю", "помню", "понимаю", "интересно", "покажи"):
                yield f"{report}, {q}."
        for step in sorted(TRANSITION):
            yield f"{s}. {step} проверим результат."
            yield f"давай {step} возьмём карту."
        for extra in (
            "которую я ждал",
            "которые мы ищем",
            "который помогает",
            "которых мы знаем",
            "которая нам нужна",
            "которого мы нашли",
        ):
            yield f"я вижу карту, {extra}."
    for t in (
        "пока не стоит",
        "играем теперь вместе",
        "мы можем играть дальше",
        "вот что нужно",
        "и что мы увидим",
        "вот что будет завтра",
        "для этого нужно много маны",
        "что если мы проиграем",
        "за что мы платим",
        "нужно проверить как-нибудь",
        "я сейчас играю как Бранн",
        "это очень похоже на то что мы видели",
        "пока не стоит",
        "я играю как профессионал",
        "это как в прошлый раз",
        "я хочу узнать что-то новое",
        "я пока не готов",
        "на сколько ходов хватит",
        "вот что нужно сделать",
        "я сегодня дома",
        "я потом напишу",
        "я не знаю что-то важное",
        "продолжай как раньше",
        "а теперь апаем таверну",
        "вроде как можно",
        "если не получается, то попробуй ещё раз",
        "в колоде есть карта",
        "на пятом ходу можно роллить",
        "нам нужно взять то что стоит дешевле",
        "всё будет хорошо",
        "мы будем играть дальше",
        "на этом ходу мы пока не будем апать таверну",
    ):
        yield t + "."


def fit(rows):
    x, y = zip(*rows)
    vector = DictVectorizer()
    matrix = vector.fit_transform([dict.fromkeys(f, 1) for f in x])
    clf = LogisticRegression(
        C=5, fit_intercept=False, max_iter=200, tol=1e-7, solver="liblinear", random_state=42
    ).fit(matrix, y)
    return {
        f: round(float(w) * 100)
        for f, w in zip(vector.get_feature_names_out(), clf.coef_[0])
        if abs(w) > 0.02
    }


def train():
    rows = {"comma": [], "break": [], "ask": []}
    examples_seen = set(examples())
    for line in sorted(examples_seen):
        tokens = list(WORD.finditer(line))
        words = [t[0].lower() for t in tokens]
        if "." not in line[:-1]:
            rows["ask"].append((question_features(words), line.endswith("?")))
        for i in range(1, len(words)):
            sep = line[tokens[i - 1].end() : tokens[i].start()]
            features = gap_features(words, i)
            for head, delimiter in [("comma", ","), ("break", ".")]:
                rows[head].append((features, delimiter in sep))
    repairs = []
    for cue, lead, repeat in product(
        ("нет", "точнее", "вернее", "нет точнее", "я имел в виду"),
        ("я хочу", "ставь", "берем", "на", "в", "я", "у нас", "встреча", "давай", ""),
        (True, False),
    ):
        for end in ("ходу", "завтра", "тир", "карты", "существ", "на стол", "вечером", "мы сыграем", ""):
            repairs.append((repair_features(cue, lead.split(), end.split(), repeat), True))
        for end in ("будет", "было", "есть", "уже есть", "нет", "будут", "еще осталось", "появится"):
            repairs.append((repair_features(cue, lead.split(), end.split(), repeat), cue != "нет"))
        for negative in ("не на", "не в", "нельзя", "не хочу", "без"):
            repairs.append((repair_features(cue, negative.split(), [], repeat), False))
    rows["repair"] = repairs
    data = {
        "schema": 1,
        "examples": len(examples_seen),
        "repairContexts": len(repairs),
        **{h: fit(row) for h, row in rows.items()},
    }
    MODEL.write_text(
        json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    print(len(examples_seen), MODEL.stat().st_size)


if __name__ == "__main__":
    train()
