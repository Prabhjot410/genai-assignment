import json
import logging
from pathlib import Path

from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("build_corpus")

DATASET = "microsoft/ms_marco"
CONFIG = "v1.1"
SPLIT = "train[:5000]"
OUT_PATH = Path("data/msmarco_corpus.jsonl")


def build():
    log.info("loading %s %s (%s)", DATASET, CONFIG, SPLIT)
    ds = load_dataset(DATASET, CONFIG, split=SPLIT)
    log.info("got %d queries", len(ds))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    written = 0
    gold = 0
    with OUT_PATH.open("w") as f:
        for row in ds:
            p = row["passages"]
            for text, is_selected, url in zip(p["passage_text"], p["is_selected"], p["url"]):
                text = text.strip()
                if not text or text in seen:
                    continue
                seen.add(text)
                record = {
                    "id": written,
                    "text": text,
                    "is_gold": bool(is_selected),
                    "url": url,
                    "query": row["query"],
                    "query_id": row["query_id"],
                }
                f.write(json.dumps(record) + "\n")
                written += 1
                if is_selected:
                    gold += 1
            if written and written % 5000 == 0:
                log.info("written %d passages so far", written)

    log.info("done: %d unique passages (%d gold) -> %s", written, gold, OUT_PATH)


if __name__ == "__main__":
    build()
