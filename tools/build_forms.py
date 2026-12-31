"""Build data/forms.json.gz and data/words_ru.bin for the acoustic phrase search.

Development only. Needs pymorphy3 (OpenCorpora dictionary) and wordfreq.
"""

import gzip
import json
import re
import sys
from pathlib import Path

import pymorphy3
import wordfreq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import context_lm  # noqa: E402
from catalog import rows, spoken  # noqa: E402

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
    return {
        w.replace("ё", "е")
        for w, f in wordfreq.get_frequency_dict("ru", wordlist="large").items()
        if f >= 3e-8 and re.fullmatch("[а-яё]+", w) and morph.word_is_known(w)
    }


def packed(common):
    """Bloom filter. Unknown letters in a transcript hint at an invented name."""
    bits = bytearray(len(common) * 10 // 8 + 1)
    for w in common:
        for i in places(w, len(bits) * 8):
            bits[i >> 3] |= 1 << (i & 7)
    return bytes(bits)


def places(word, size):
    h = 0xCBF29CE484222325
    for b in word.encode():
        h = (h ^ b) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    a, b = h & 0xFFFFFFFF, h >> 32 | 1
    return [(a + i * b) % size for i in range(7)]


def main():
    found = {}
    for ru, _, _, group in rows():
        name = spoken(ru)
        if not WORD.search(name) or re.search(r"\d", name):
            continue
        bit = 1 if group == "battlegrounds" else 2
        plain = common(name)
        extra = context_lm.inflected(name) if name in context_lm.FORMS else ()
        for form in dict.fromkeys((name, *declined(name), *extra)):
            if form != name and re.match(r"[^,:]+[,:]", name) and not re.search("[,:]", form) and plain:
                continue  # «Охотник: рекрут» must not make every «охотник» a card
            old = found.get(form)
            # The third mark is a declined form: the name itself wins when both sound alike.
            found[form] = [
                (old[0] if old else 0) | bit,
                int(plain and (not old or old[1])),
                int(form != name and (not old or old[2])),
            ]
    common_words = ordinary()
    for form in slang():
        # Ordinary words are recognised without help. «Дайвите» sounds like «дай Вите».
        if form.replace("ё", "е") not in common_words and form != "дайвите":
            found[form] = [3, 2, 0]
    bits = packed(common_words)
    (ROOT / "data/words_ru.bin").write_bytes(bits)
    print(len(common_words), "ordinary words,", len(bits), "bytes")
    data = json.dumps([[k, *v] for k, v in found.items()], ensure_ascii=False, separators=(",", ":")).encode()
    target = ROOT / "data/forms.json.gz"
    target.write_bytes(gzip.compress(data, 9, mtime=0))
    print(len(found), "forms,", sum(v[1] == 1 for v in found.values()), "of common words,", target.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
