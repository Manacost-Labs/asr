"""Conservative Russian Battlegrounds typography for final desktop transcripts."""
import re

MODE = re.compile(r"\b(поля|полей|полях|полям|полями)(\s+)сражений\b", re.I)
UPGRADE = re.compile(r"\bопа(?:я)?ть(?=\s+таверну\b)", re.I)
# Singular «сражения» is grammatical in unrelated contexts. Require a game
# anchor within this sentence, never just a matching string elsewhere.
VARIANT = re.compile(r"\b(полях|полям|полями)(\s+)сражения\b", re.I)
GAME = re.compile(
    r"\b(?:ап(?:ать|нуть|ай|аем|аю|аешь|нул[аи]?)\s+таверну|"
    r"триплет(?:а|ов|ы|ом)?|бармен(?:а|ом|у)?\s+боб(?:а|у|ом)?|хар[т]?стоун[ае]?)\b", re.I
)
SENTENCE = re.compile(r"[^.!?…\n]+")


def fix_variant(match):
    line = match[0]
    if GAME.search(line):
        return VARIANT.sub(lambda m: m[1].capitalize() + m[2] + "сражений", line)
    return line


def format_bg(text):
    text = MODE.sub(lambda m: m[1].capitalize() + m[2] + "сражений", text)
    text = UPGRADE.sub(lambda m: "Апать" if m[0][0].isupper() else "апать", text)
    return SENTENCE.sub(fix_variant, text)
