"""Build data/forms.json.gz, data/words_ru.bin and data/pairs_ru.bin for the acoustic phrase search.

Development only. Needs pymorphy3 (OpenCorpora dictionary) and wordfreq.
Usage: python tools/build_forms.py CARDS.json STRINGS TEXTS
CARDS.json is https://api.hearthstonejson.com/v1/latest/ruRU/cards.json, which marks the cards of the current game.
STRINGS is the folder Strings/ruRU of https://github.com/HearthSim/hsdata with the names of the game mechanics.
TEXTS is a folder of guides in Russian, *.md or *.txt. Only counts of words and of pairs of words are kept.
"""

import collections
import gzip
import json
import math
import os
import re
import sys
from pathlib import Path

import pymorphy3
import wordfreq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import context_lm  # noqa: E402
from catalog import rows, spoken  # noqa: E402

# Players mostly talk about the cards they meet. Update together with the format.
STANDARD = {"CORE", "EMERALD_DREAM", "THE_LOST_CITY", "TIME_TRAVEL", "CATACLYSM", "ESCAPEFROM_VIOLET_HOLD"}
POOL = ("isBattlegroundsPoolMinion", "isBattlegroundsPoolSpell", "battlegroundsHero")
PLAYED = {"MINION", "SPELL", "WEAPON", "LOCATION"}
CASES = ("gent", "datv", "accs", "ablt", "loct")
NAMES = {"Name", "Surn", "Patr", "Geox", "Orgn", "Trad"}
WORD = re.compile(r"[А-Яа-яЁё]+")
HARD = re.compile(r"[А-ЯЁ][а-яё]*[бвгджзклмнпрстфхцчшщ]")
morph = pymorphy3.MorphAnalyzer()
# Rarer words are not in the dictionary.
RARE = 3e-8


class Invented:
    """A masculine name unknown to the dictionary: «Бранн», «Бронзобород»."""

    ENDINGS = {"gent": "а", "datv": "у", "accs": "а", "ablt": "ом", "loct": "е"}

    def __init__(self, word):
        self.word = word
        self.tag = morph.parse("герой")[0].tag

    def inflect(self, want):
        case = next(c for c in self.ENDINGS if c in want)
        return Invented(self.word.lower() + self.ENDINGS[case])


def nominative(word, pos):
    options = morph.parse(word)
    for p in options:
        if p.tag.POS in pos and "nomn" in p.tag:
            return p
    if "NOUN" in pos and HARD.fullmatch(word) and not any(p.is_known for p in options):
        return Invented(word)
    return None


def spelled(form, source):
    """Keep ё and capitals of the card in the shared part: «Йогг-Сарона», not «Йогг-сарона»."""
    n = 0
    while n < min(len(form), len(source)) and form[n].replace("ё", "е") == source[n].lower().replace("ё", "е"):
        n += 1
    return source[:n] + form[n:]


def declined(name):
    """All words up to the head noun, then capitalised nouns in apposition: «Тит Ривендер»."""
    # «Калесгос, аспект магии» is declined and spoken by its first part.
    first, mark, rest = re.match(r"([^,:]+)([,:]?)(.*)", name).groups()
    if mark:
        yield first
        for form in declined(first):
            yield form
            yield form + mark + rest
        return
    words = name.split()
    if not all(WORD.fullmatch(w) for part in words for w in part.split("-")):
        return
    chosen = {}
    head = None
    for i, w in enumerate(words):
        if head is None:
            noun = nominative(w, {"NOUN"})
            adjective = nominative(w, {"ADJF", "PRTF"})
            if adjective and (not noun or i + 1 < len(words) and nominative(words[i + 1], {"NOUN"})):
                chosen[i] = adjective
            elif noun:
                chosen[i] = head = noun
            else:
                return
        elif (
            w[0].isupper()
            and i == max(chosen) + 1
            and (p := nominative(w, {"NOUN"}) or nominative(w, {"ADJF", "PRTF"}))
            and p.tag.number == head.tag.number
        ):
            chosen[i] = p
        else:
            break
    if head is None:
        return
    genitive = None
    for case in CASES:
        out = list(words)
        for i, p in chosen.items():
            want = {case}
            if p.tag.POS != "NOUN" and case == "accs":
                want.add(head.tag.animacy or "inan") if head.tag.number == "plur" or head.tag.gender == "masc" else None
            form = p.inflect(want)
            if form is None:
                break
            out[i] = spelled(form.word, words[i])
        else:
            if case == "gent":
                genitive = out
            elif case == "accs" and genitive and any(out[i] == genitive[i] != words[i] for i in chosen):
                # The dictionary takes unknown surnames for things: «Бранна Бронзобород».
                out = [genitive[i] if w == words[i] else w for i, w in enumerate(out)]
            yield " ".join(out)


def common(name):
    """Every word is an ordinary dictionary word, not a personal or place name."""
    return all(
        any(p.is_known and not NAMES & set(p.tag.grammemes) for p in morph.parse(w)[:1]) for w in WORD.findall(name)
    )


# Player vocabulary that general dictionaries lack or rate too low.
VERBS = """апать апнуть дайвить дайвнуть роллить зароллить пророллить рероллить фризить зафризить баффать баффнуть
забаффать пробаффать дебаффать нерфить понерфить скейлить заскейлить скейлиться грейдить грейдиться грейднуть грейднуться
топдекнуть хайроллить лоуроллить контрить законтрить дропать дропнуть стакать застакать спамить сейвить засейвить
раскопать тильтовать хилить похилить агрить сапортить мулиганить муллиганить апаться апнуться проапать триплить затриплить
чекать чекнуть скипать скипнуть пикать пикнуть свапать свапнуть фармить стримить крафтить скрафтить заспамить
залеталить засноуболлить сетапить засетапить разбаффать топдекать синергировать""".split()
NOUNS = """ролл реролл тир триплет бафф дебафф нерф скейл скейлинг билд композиция мурлок элементаль наг нага квилбор
свинобраз мех таунт клив топдек муллиган летал дискавер спелл спеллкрафт миньон легендарка ремувал винрейт архетип
мидгейм лейтгейм эрлигейм лобби тильт хайролл лоуролл токен аксессуар аномалия ладдер дека комбо контроль агро темпо
мидрендж хрип перерождение провокация самоцвет раскопка таверна рекрут абилка статы хилка дроп стак грейд фриз дайв
контрпик патч ротация мета лоутир хайтир топ-четыре ап анлак матчап мисплей мисклик миррор комбек винстрик лузстрик
бурст бёрн тутор раш чардж бустер стрим ивент баттлпасс контрплей аутплей тринкет бадди пивот добор размен юнит
синергия финишер хант прист локк андед зоолок хэндлок квестлайн декбилдинг заспам мидрейндж эпик фатиг сетап тайминг
хэндбафф баффер эволв резурект миракл рандом борд свинг таймварп хрономалка гиперролл""".split()
FIXED = """ап таверны|апать таверну|на муллигане|топ один|топ четыре|топ восемь|кровавый самоцвет|кровавые самоцветы
кровавых самоцветов|боевой клич|боевые кличи|боевых кличей|предсмертный хрип|предсмертные хрипы|предсмертных хрипов|предсмертным хрипом
божественный щит|божественным щитом|божественного щита|божественные щиты|дайвить на шестой тир|дайвить на пятый тир|дайвить на пятёрку
дайвить на шестёрку|дайвим на шестой тир|дайвим на пятый тир|дайвим на шестёрку|дайвят на шестёрку|дайвят на пятёрку|баффать стол
баффать существ|баффать мурлоков|баффать драконов|баффаем мурлоков|баффаем драконов|баффаем стол|на последнем ролле|на роллах
через элементалей|через мурлоков|через мехов|через драконов|через демонов|через пиратов|через зверей|через нежить|через наг
через квилборов|бармен Боб|бармена Боба|у Боба|вольный формат|вольном формате|стандартный формат|в стандарте|сила героя|силу героя|велью
катка|катки|катке|катку|каткой|катках|фейс хант|фейс ханта|шадоу прист|шадоу приста|холи паладин|рамп друид|рамп друида
спелл друид|спелл маг|миракл разбойник|бист хант|бист ханта|андед прист|андед приста|тир лист|тир листа|тир листе|топ меты|в дуо|у наг|на нагах"""
# Abbreviations are read by the names of their letters.
SPOKEN = {"ОТК": "отэка", "АоЕ": "аоэ", "ДХ": "дэха", "СПД": "эспэдэ", "ммр": "эмэмэр", "хп": "хэпэ"}
# Mechanics that players name differently from the game. The official names come from its strings.
TERMS = """хрономальный|хронум|хрономальная таверна|малая хрономалия|большая хрономалия|ключевая хрономалия|первая хрономалия|вторая хрономалия
хрономальная карта|хрономальные карты|хрономальное существо|хрономальные существа|хрономальное заклинание|хрономальные заклинания
большой аксессуар|малый аксессуар|большие аксессуары|малые аксессуары|лавка аксессуаров|заклинание таверны|заклинания таверны
уровень таверны|улучшение таверны|обновление таверны|темный дар|темные дары|бонусное свойство|бонусные свойства|сила героя
компаньон героя|серия заклинаний|конец хода|начало хода|цепочка заданий"""


def conjugated(verb):
    back = verb.endswith("ся")
    base = verb.removesuffix("ся")
    if base.endswith("нуть"):
        stem, ends = base[:-3], "у ёшь ёт ём ёте ут ул ула уло ули и ите ув уть"
    elif base.endswith("овать"):
        stem, ends = base[:-5], "ую уешь ует уем уете уют овал овала овало овали уй уйте овать"
    elif base.endswith("ать"):
        stem, ends = base[:-2], "ю ешь ет ем ете ют л ла ло ли й йте в ть"
    else:
        stem, ends = base[:-3], "ю ишь ит им ите ят ил ила ило или ь ьте ив ить"
        if stem[-1] in "бвпфм":
            ends = "л" + ends
    for end in ends.split():
        word = stem + end
        yield word + ("" if not back else "сь" if word[-1] in "аеёиоуюя" else "ся")


def slang():
    for verb in VERBS:
        yield from conjugated(verb)
    for noun in NOUNS:
        parsed = nominative(noun, {"NOUN"}) or Invented(noun)
        lexeme = [f.word for f in parsed.lexeme] if hasattr(parsed, "lexeme") else []
        yield from lexeme or [noun, *(noun + e for e in "а у ом е ы ов ам ами ах".split())]
    for line in FIXED.splitlines():
        yield from line.split("|")


def ordinary():
    """Known words of the language with their frequency."""
    found = {}
    for w, f in wordfreq.get_frequency_dict("ru", wordlist="large").items():
        if f >= RARE and re.fullmatch("[а-яё]+", w) and morph.word_is_known(w):
            w = w.replace("ё", "е")
            found[w] = max(found.get(w, 0), f)
    return found


def strings(folder):
    """Texts of the game by their key."""
    found = {}
    for path in sorted(Path(folder).glob("*.txt")):
        if "AUDIO" not in path.name and "CREDITS" not in path.name:
            rows = (line.split("\t") for line in path.read_text(encoding="utf-8-sig").splitlines())
            found |= {row[0]: row[1] for row in rows if len(row) > 1}
    return found


def sentences(text):
    """Unbroken runs of Russian words."""
    text = re.sub(r"<[^>]+>|\[x\]|[$#\u00ad]|\\n", " ", text.lower().replace("ё", "е"))
    for part in re.split(r"[^а-я \n\xa0-]+", text):
        if words := re.findall("[а-я]+", part):
            yield words


def guides(folder):
    for path in sorted(p for p in Path(folder).iterdir() if p.suffix in (".md", ".txt")):
        text = re.sub(r"\A---\n.*?\n---\n", "", path.read_text(encoding="utf-8"), flags=re.S)
        # Lines of a printed page: a divided word, then a sentence that goes on.
        yield from re.sub(r"\n(?=[а-яё])", " ", re.sub(r"([а-яё])-\s*\n([а-яё])", r"\1\2", text)).split("\n")


def vocabulary(general, game, texts):
    """Frequency classes of words, and of words after another word, in the speech of players."""
    pairs, before, seen = collections.Counter(), collections.Counter(), collections.Counter()
    for source, weight, enough in ((game, 0.5, 3), (texts, 1, 4)):
        own = collections.Counter()
        for words in (w for text in source for w in sentences(text)):
            own.update(words)
            for pair in zip(["", *words], words):
                pairs[pair] += weight
                before[pair[0]] += weight
        for w, n in own.items():
            # A word that no dictionary has may be a misprint.
            seen[w] += n >= enough
    # «Клич» is frequent only after «боевой», so different neighbours count, not repetitions.
    count = collections.Counter(b for _, b in pairs)
    total = count.total()
    own = {w: n / total for w, n in count.items() if w in general or len(w) > 2 and (seen[w] or morph.word_is_known(w))}
    words = {w: order(0.8 * general.get(w, 0) + 0.2 * own.get(w, 0)) for w in general.keys() | own.keys()}
    after = collections.defaultdict(dict)
    for (a, b), n in pairs.items():
        if n >= 1 and a in own and b in own and (f := order((n - 0.6) / before[a] / 2)) > words[b] + 2:
            after[a][b] = f
    return words, after


def order(f):
    """Frequency class, tenths of a decimal order above the threshold."""
    return min(127, max(0, round(10 * math.log10(max(f, RARE) / RARE))))


def packed(words):
    """Sorted words: length of the prefix shared with the previous word, other letters from 1, class + 128."""
    out = bytearray()
    last = ""
    for w in sorted(words):
        n = len(os.path.commonprefix((last, w)))
        out += bytes([n, *(ord(c) - ord("а") + 1 for c in w[n:]), 128 + words[w]])
        last = w
    return bytes(out)


def packed_pairs(words, after):
    """See PAIRS in src/spot.rs."""
    place = {w: i for i, w in enumerate(sorted(words))}
    out = bytearray()

    def number(n):
        while n > 127:
            out.append(n & 127 | 128)
            n >>= 7
        out.append(n)

    number(len(after))
    first = 0
    for a in sorted(after):
        number(place[a] - first)
        number(len(after[a]))
        first, second = place[a], 0
        for b in sorted(after[a]):
            number(place[b] - second)
            number(after[a][b])
            second = place[b]
    return bytes(out)


def mechanics(texts):
    """Official names of keywords and sets, and what players make of them."""
    yield from (t for line in TERMS.splitlines() for t in line.split("|"))
    for key, text in texts.items():
        keyword = re.fullmatch("GLOBAL_KEYWORD_[A-Z0-9_]+", key) and not key.endswith("_TEXT")
        if (keyword or key.startswith("GLOBAL_CARD_SET_")) and re.fullmatch("[А-ЯЁ][а-яё]+(?: [А-ЯЁа-яё]+){0,3}", text):
            yield text.lower() if keyword else text


def current(path):
    """Names of the Battlegrounds pool and of the Standard format."""
    found = {}
    for card in json.loads(Path(path).read_text(encoding="utf-8")):
        if any(card.get(k) for k in POOL):
            bit = 1
        elif card.get("collectible") and card.get("set") in STANDARD and card["type"] in PLAYED:
            bit = 2
        else:
            continue
        name = spoken(card["name"])
        found[name] = found.get(name, 0) | bit
    return found


def short(name, common_words):
    """Players say «Ривендер», not «Тит Ривендер». Only invented nouns are enough on their own."""
    if " " not in name:
        return
    for w in re.findall(r"[А-ЯЁ][а-яё]+(?:[-'’][А-ЯЁа-яё]+)*", name):
        p = morph.parse(w)[0]
        if len(w) < 4 or w.lower().replace("ё", "е") in common_words or p.tag.POS not in ("NOUN", None):
            continue
        if "nomn" in p.tag or not p.is_known:
            yield w
            yield from declined(w)


def main():
    playing = current(sys.argv[1])
    found = {}
    for ru, _, _, group in rows():
        name = spoken(ru)
        if not WORD.search(name) or re.search(r"\d", name):
            continue
        bit = 1 if group == "battlegrounds" else 2
        plain = common(name)
        now = bool(playing.get(name, 0) & bit)
        extra = context_lm.inflected(name) if name in context_lm.FORMS else ()
        for form in dict.fromkeys((name, *declined(name), *extra)):
            if form != name and re.match(r"[^,:]+[,:]", name) and not re.search("[,:]", form) and plain:
                continue  # «Охотник: рекрут» must not make every «охотник» a card
            mask, kind, inflected = found.get(form, (0, 1, 1))
            # Kinds: 0 an invented name, 1 ordinary words, 2 slang, 3 and 4 like 0 and 1 for the current game.
            # The last mark is a declined form: the name itself wins when both sound alike.
            found[form] = [
                mask | bit,
                int(plain and kind % 3 == 1) + 3 * (now or kind > 2),
                int(form != name and inflected),
            ]
    common_words = ordinary()
    texts = strings(sys.argv[2])
    for name in dict.fromkeys(mechanics(texts)):
        # «Хрономалия» is unknown to dictionaries, «боевой раж» is made of ordinary words.
        kind = int(all(w.lower().replace("ё", "е") in common_words for w in WORD.findall(name)))
        if kind and " " not in name:
            continue
        single = [f.word for f in morph.parse(name)[0].lexeme] if " " not in name and name.islower() else ()
        for form in dict.fromkeys((name, *(single or declined(name)))):
            found.setdefault(form, [3, kind, int(form != name)])
    for text, letters in SPOKEN.items():
        found[f"{text}={letters}"] = [3, 2, 0]
    for form in slang():
        # Ordinary words are recognised without help. «Дайвите» sounds like «дай Вите».
        if form.replace("ё", "е") not in common_words and form != "дайвите":
            found[form] = [3, 2, 0]
    taken = {form.casefold(): form for form in found}
    for name, bit in playing.items():
        for i, form in enumerate(short(name, common_words)):
            same = found.get(taken.setdefault(form.casefold(), form))
            if same:
                same[0] |= bit
            else:
                found[form] = [bit, 3, int(i > 0)]
    cards = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    game = sorted({c[k] for c in cards for k in ("name", "text") if k in c} | set(texts.values()))
    words, after = vocabulary(common_words, game, guides(sys.argv[3]))
    for name, bits in (("words", packed(words)), ("pairs", packed_pairs(words, after))):
        (ROOT / f"data/{name}_ru.bin").write_bytes(bits)
        print(name, len(bits), "bytes")
    data = json.dumps([[k, *v] for k, v in found.items()], ensure_ascii=False, separators=(",", ":")).encode()
    target = ROOT / "data/forms.json.gz"
    target.write_bytes(gzip.compress(data, 9, mtime=0))
    print(len(found), "forms,", sum(v[1] > 2 for v in found.values()), "of the current game,", target.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
