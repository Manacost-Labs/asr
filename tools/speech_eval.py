"""Paired evaluation on synthetic Russian utterances. No local recordings or uploads."""

import csv
import statistics
import subprocess
import time
from collections import Counter

from piper import PiperVoice

import catalog
import context_lm
from bg_text import format_bg, format_russian
from engine import BG, FULL, ROOT, WORKER, phrases, receive, write_frame
from tools.check_bg import distance, found, tokens


def evaluate(dataset, beams, profile=FULL):
    voice = PiperVoice.load("ru_RU-irina-medium.onnx")
    hints = phrases(profile)
    totals = {}
    latency = []
    assert context_lm.model()
    context_lm.vocabulary()
    groups = {}
    with open(ROOT / "data" / dataset, encoding="utf-8-sig") as f:
        rows = list(csv.reader(f, delimiter=";"))[1:]
    with subprocess.Popen([WORKER, ROOT / "models"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        if receive(p.stdout, b"R") == "giga":
            beams = beams[:1]  # GigaAM has no beam to choose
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
            for beam in beams:
                write_frame(p.stdin, b"V", bytes([beam]))
                write_frame(p.stdin, b"S", hints)
                for i in range(0, len(pcm), 1280):
                    write_frame(p.stdin, b"A", pcm[i : i + 1280])
                write_frame(p.stdin, b"F")
                raw = receive(p.stdout, b"T")
                prior = catalog.restore_names(
                    format_bg(format_russian(raw)), "battlegrounds" if profile == BG else None
                )
                start = time.perf_counter_ns()
                fixed = context_lm.correct(prior, bg=profile == BG)
                latency.append((time.perf_counter_ns() - start) / 1e6)
                if fixed != prior:
                    print("Context delta", dataset, num, beam, repr(prior), repr(fixed))
                print(dataset, "Pair", num, beam, repr(raw), repr(fixed), flush=True)
                if group == "Контроль":
                    assert distance(ref, tokens(fixed)) <= distance(ref, tokens(raw)), (raw, fixed)
                assert tokens(raw).count("не") == tokens(fixed).count("не")
                for result, label in ((raw, "raw"), (prior, "rules"), (fixed, "edited")):
                    tally = totals.setdefault((beam, label), Counter())
                    hyp = tokens(result)
                    part = groups.setdefault((group, beam, label), Counter())
                    part["words"] += len(ref)
                    part["errors"] += distance(ref, hyp)
                    part["utterances"] += 1
                    part["exact"] += int(hyp == ref)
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
        print("Speech metrics", dataset, key, dict(counts))
        assert counts["words"] > 0 and counts["hits"] > 0

    print(
        "LM ms",
        dataset,
        "median",
        statistics.median(latency),
        "p95",
        statistics.quantiles(latency, n=20, method="inclusive")[18],
    )
    if dataset in ("eval_ru_08.csv", "eval_ru_09.csv", "holdout_ru_09.csv"):
        for key, counts in sorted(groups.items()):
            print("Fresh phrases", key, dict(counts))


if __name__ == "__main__":
    evaluate("bg_test.csv", (4, 8))
    evaluate("eval_ru_07.csv", (4,))
    evaluate("eval_ru_08.csv", (4,))
    evaluate("eval_ru_09.csv", (4,))
    evaluate("holdout_ru_09.csv", (4,))
    evaluate("card_audio_ru_14.csv", (4,), BG)
