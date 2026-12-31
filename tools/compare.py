"""Run four independent local decodes for each numbered recording."""

import argparse
import csv
import json
import math
import os
import subprocess
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target/release" / ("manacost-asr.exe" if os.name == "nt" else "manacost-asr")


def profiles():
    sets = [[]]
    for name, count in (("bg_core_64", 64), ("bg_full", 508)):
        phrases = json.loads((ROOT / "data" / (name + ".json")).read_text(encoding="utf-8"))
        if any(not isinstance(p, str) or not p.strip() or len(p.splitlines()) != 1 for p in phrases):
            raise ValueError(f"{name}: invalid phrase")
        if len(phrases) != count or len(set(p.casefold() for p in phrases)) != count:
            raise ValueError(f"{name}: duplicate or missing phrase")
        sets.append(phrases)
    if not set(sets[1]).issubset(sets[2]):
        raise ValueError("Full profile must include core")
    import sys

    sys.path.insert(0, str(ROOT))
    from catalog import card_lines

    constructed = json.loads((ROOT / "data/constructed.json").read_text(encoding="utf-8"))
    sets.append(sets[-1] + constructed + card_lines().splitlines())
    return sets


def read_pcm(file):
    with wave.open(str(file), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getcomptype()) != (16000, 1, 2, "NONE"):
            raise ValueError(f"{file}: expected 16 kHz mono PCM16")
        frames = w.getnframes()
        if not 0 < frames <= 120 * 16000:
            raise ValueError(f"{file}: invalid duration")
        data = w.readframes(frames)
        if len(data) != 2 * frames:
            raise ValueError(f"{file}: truncated WAV")
        return data


def decode(model, vad, hints, score, audio):
    result = subprocess.run(
        [BINARY, model, vad, hints, str(score)], input=audio, stdout=subprocess.PIPE, check=True, timeout=300
    )
    return result.stdout.decode("utf-8").strip() or "∅"


def compare(folder, output, model, vad, score, runner=decode):
    if not math.isfinite(score) or score <= 0:
        raise ValueError("Score must be positive")
    with (ROOT / "data/bg_test.csv").open(encoding="utf-8-sig", newline="") as src:
        head, *rows = csv.reader(src, delimiter=";")
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        hints = []
        for words in profiles():
            path = Path(tmp) / f"{len(words)}.txt"
            path.write_text("\n".join(words), encoding="utf-8")
            hints.append(path)
        for row in rows:
            wav = folder / f"{int(row[0]):02}.wav"
            if not wav.is_file():
                continue
            pcm = read_pcm(wav)
            results.append(row[:4] + [runner(model, vad, h, score, pcm) for h in hints])
    if not results:
        raise ValueError("No matching recordings. Use 01.wav through 50.wav")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf-8-sig", newline="") as out:
        csv.writer(out, delimiter=";").writerows([head[:7] + ["Весь Hearthstone"], *results])
    return len(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "models/en-ru-uk.tzf")
    parser.add_argument("--vad", type=Path, default=ROOT / "models/silero_vad.onnx")
    parser.add_argument("--score", type=float, default=0.5)
    args = parser.parse_args()
    print(compare(**vars(args)), "of 50 recordings processed")
