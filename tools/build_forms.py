"""Build data/forms.json.gz and data/words_ru.bin for the acoustic phrase search.

Development only. Needs pymorphy3 (OpenCorpora dictionary) and wordfreq.
Usage: python tools/build_forms.py CARDS.json
with https://api.hearthstonejson.com/v1/latest/ruRU/cards.json, which marks the cards of the current game.
"""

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
чекать чекнуть скипать скипнуть пикать пикнуть свапать свапнуть фармить стримить""".split()
NOUNS = """ролл реролл тир триплет бафф дебафф нерф скейл скейлинг билд композиция мурлок элементаль наг нага квилбор
свинобраз мех таунт клив топдек муллиган летал дискавер спелл спеллкрафт миньон легендарка ремувал винрейт архетип
мидгейм лейтгейм эрлигейм лобби тильт хайролл лоуролл токен аксессуар аномалия ладдер дека комбо контроль агро темпо
мидрендж хрип перерождение провокация самоцвет раскопка таверна рекрут абилка статы хилка дроп стак грейд фриз дайв
контрпик патч ротация мета лоутир хайтир топ-четыре ап анлак матчап мисплей мисклик миррор комбек винстрик лузстрик
бурст бёрн тутор раш чардж бустер стрим ивент баттлпасс контрплей аутплей тринкет бадди пивот""".split()
FIXED = """ап таверны|апать таверну|на муллигане|топ один|топ четыре|топ восемь|кровавый самоцвет|кровавые самоцветы
кровавых самоцветов|боевой клич|боевые кличи|боевых кличей|предсмертный хрип|предсмертные хрипы|предсмертных хрипов|предсмертным хрипом
божественный щит|божественным щитом|божественного щита|божественные щиты|дайвить на шестой тир|дайвить на пятый тир|дайвить на пятёрку
дайвить на шестёрку|дайвим на шестой тир|дайвим на пятый тир|дайвим на шестёрку|дайвят на шестёрку|дайвят на пятёрку|баффать стол
баффать существ|баффать мурлоков|баффать драконов|баффаем мурлоков|баффаем драконов|баффаем стол|на последнем ролле|на роллах
через элементалей|через мурлоков|через мехов|через драконов|через демонов|через пиратов|через зверей|через нежить|через наг
через квилборов|бармен Боб|бармена Боба|у Боба|вольный формат|вольном формате|стандартный формат|в стандарте|сила героя|силу героя|велью
катка|катки|катке|катку|каткой|катках"""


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
    """Known words with their frequency class, tenths of a decimal order above the threshold."""
    found = {}
    for w, f in wordfreq.get_frequency_dict("ru", wordlist="large").items():
        if f >= 3e-8 and re.fullmatch("[а-яё]+", w) and morph.word_is_known(w):
            w = w.replace("ё", "е")
            found[w] = max(found.get(w, 0), min(127, round(10 * math.log10(f / 3e-8))))
    return found


def packed(words):
    """Sorted words: length of the prefix shared with the previous word, other letters from 1, class + 128."""
    out = bytearray()
    last = ""
    for w in sorted(words):
        n = len(os.path.commonprefix((last, w)))
        out += bytes([n, *(ord(c) - ord("а") + 1 for c in w[n:]), 128 + words[w]])
        last = w
    return bytes(out)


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
    bits = packed(common_words)
    (ROOT / "data/words_ru.bin").write_bytes(bits)
    print(len(common_words), "ordinary words,", len(bits), "bytes")
    data = json.dumps([[k, *v] for k, v in found.items()], ensure_ascii=False, separators=(",", ":")).encode()
    target = ROOT / "data/forms.json.gz"
    target.write_bytes(gzip.compress(data, 9, mtime=0))
    print(len(found), "forms,", sum(v[1] > 2 for v in found.values()), "of the current game,", target.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
