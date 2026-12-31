"""Rebuild from a local checkout of Manacost-Labs/hearthstone-i18n."""
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def build(source):
    cards = {}
    for group in ('cards', 'battlegrounds', 'related'):
        for row in json.loads((source / (group+'.json')).read_text(encoding="utf-8-sig")):
            key = row["dbfId"]
            if key in cards:
                raise ValueError(f"Duplicate dbfId {key}")
            cards[key] = [row['ru'],row['en'],key,group]
    if not cards:
        raise ValueError("Empty dictionary")
    blob = json.dumps(sorted(cards.values()),ensure_ascii=False,separators=(',',':')).encode()
    (ROOT / 'data/cards.json.gz').write_bytes(gzip.compress(blob,mtime=0))
    print(len(cards), 'IDs,', len(set(r[0] for r in cards.values())), 'Russian names')


if __name__ == '__main__':
    build(Path(sys.argv[1]))
