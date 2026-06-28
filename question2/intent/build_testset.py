import logging
import random
from collections import defaultdict

from common.io import read_jsonl, write_json

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("intent_testset")

TEST_TRIPLES = "data/multiwoz_test.jsonl"
OUT_PATH = "tests/intent_testset.json"
PER_CLASS = 10
SEED = 42

NOVEL = [
    {"user_message": "what is the weather forecast for tomorrow morning ?", "intent_label": "out_of_scope"},
    {"user_message": "can you book me a flight to paris next friday ?", "intent_label": "out_of_scope"},
    {"user_message": "recommend a good movie to watch tonight", "intent_label": "out_of_scope"},
    {"user_message": "what is the latest news headline today ?", "intent_label": "out_of_scope"},
    {"user_message": "convert 50 us dollars to euros for me", "intent_label": "out_of_scope"},
]


def main():
    random.seed(SEED)
    triples = read_jsonl(TEST_TRIPLES)

    by_intent = defaultdict(list)
    seen = set()
    for t in triples:
        msg = t["user_message"]
        if len(msg) < 10 or msg in seen:
            continue
        seen.add(msg)
        by_intent[t["intent_label"]].append(t)

    sampled = []
    for intent, items in sorted(by_intent.items()):
        picks = random.sample(items, min(PER_CLASS, len(items)))
        for p in picks:
            sampled.append({
                "user_message": p["user_message"],
                "intent_label": intent,
                "response": p["response"],
                "is_novel": False,
            })
        log.info("%-12s sampled %d", intent, len(picks))

    for n in NOVEL:
        sampled.append({**n, "response": "", "is_novel": True})

    write_json(OUT_PATH, sampled)
    log.info("wrote %d utterances (%d sampled + %d novel) -> %s",
             len(sampled), len(sampled) - len(NOVEL), len(NOVEL), OUT_PATH)


if __name__ == "__main__":
    main()
