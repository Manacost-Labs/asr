"""Paired evaluation on synthetic Russian utterances. No local recordings or uploads."""

import csv
import subprocess
from collections import Counter

from piper import PiperVoice

import catalog
from bg_text import format_bg, format_russian
from engine import FULL, ROOT, WORKER, phrases, receive, write_frame
from tools.check_bg import distance, found, tokens


def main():
    voice = PiperVoice.load("ru_RU-irina-medium.onnx")
    hints = phrases(FULL)
    totals = {}
    with open(ROOT / "data/bg_test.csv", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f, delimiter=";"))[1:]
    with subprocess.Popen([WORKER, ROOT / "models"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        assert receive(p.stdout, b"R") == ""
        for num, group, expected, fragments, *_ in rows:
            data = b"".join(chunk.audio_int16_bytes for chunk in voice.synthesize(expected))
            pcm = subprocess.run(
                [
                    "sox",
                    "-t",
                    "raw",
                    "-b",
                    "16",
                    "-e",
                    "signed",
                    "-r",
                    str(voice.config.sample_rate),
                    "-c",
                    "1",
                    "-",
                    "-t",
                    "raw",
                    "-r",
                    "16000",
                    "-",
                ],
                input=data,
                capture_output=True,
                check=True,
            ).stdout
            ref = tokens(expected)
            for beam in (4, 8):
                write_frame(p.stdin, b"V", bytes([beam]))
                write_frame(p.stdin, b"S", hints)
                for i in range(0, len(pcm), 3200):
                    write_frame(p.stdin, b"A", pcm[i : i + 3200])
                write_frame(p.stdin, b"F")
                raw = receive(p.stdout, b"T")
                fixed = catalog.restore_names(format_bg(format_russian(raw)))
                print("Pair", num, beam, repr(raw), repr(fixed), flush=True)
                if group == "Контроль":
                    assert distance(ref, tokens(fixed)) <= distance(ref, tokens(raw)), (raw, fixed)
                assert tokens(raw).count("не") == tokens(fixed).count("не")
                for result, label in ((raw, "raw"), (fixed, "edited")):
                    tally = totals.setdefault((beam, label), Counter())
                    hyp = tokens(result)
                    tally["words"] += len(ref)
                    tally["errors"] += distance(ref, hyp)
                    tally["negatives_lost"] += max(0, ref.count("не") - hyp.count("не"))
                    for frag in fragments.split("/"):
                        tally["terms"] += 1
                        tally["hits"] += int(found(frag, hyp))
                    if group == "Контроль":
                        tally["control_errors"] += distance(ref, hyp)
        write_frame(p.stdin, b"Q")
        assert p.wait(timeout=10) == 0
    for key, counts in sorted(totals.items()):
        print("Speech metrics", key, dict(counts))
        assert counts["words"] > 0 and counts["hits"] > 0


if __name__ == "__main__":
    main()
