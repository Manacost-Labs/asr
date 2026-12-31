"""Warm text-only regression benchmark. No audio device or speech engine."""

from statistics import median, quantiles
from time import perf_counter_ns

from dictation_edit import polish
from tests.test_semantic import EXAMPLES, KEEP


def main():
    for enabled in (False, True):
        matches = sum(polish(x, meaning=enabled) == y for x, y in EXAMPLES)
        preserved = sum(polish(x, meaning=enabled, punctuate=False) == x for x in KEEP)
        times = []
        for _ in range(50):
            for source, _ in EXAMPLES:
                start = perf_counter_ns()
                polish(source, meaning=enabled)
                times.append((perf_counter_ns() - start) / 1e6)
        print(
            f"meaning={enabled} exact={matches}/{len(EXAMPLES)} preserved={preserved}/{len(KEEP)} "
            f"median={median(times):.3f}ms p95={quantiles(times, n=100)[94]:.3f}ms"
        )


if __name__ == "__main__":
    main()
