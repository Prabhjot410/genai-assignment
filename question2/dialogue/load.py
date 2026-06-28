import json
import logging
from collections import Counter
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("multiwoz_load")

SRC_DIR = Path("data/MultiWOZ2.4/data/mwz2.4")
OUT_DIR = Path("data")
SPLITS = {"train": "train_dials.json", "dev": "dev_dials.json", "test": "test_dials.json"}


def triples_from_dialogue(dialogue):
    turns = dialogue["dialogue"]
    for i, turn in enumerate(turns):
        user = turn["transcript"].strip()
        if not user:
            continue
        response = ""
        if i + 1 < len(turns):
            response = turns[i + 1]["system_transcript"].strip()
        yield {
            "dialogue_idx": dialogue["dialogue_idx"],
            "turn_idx": turn["turn_idx"],
            "user_message": user,
            "intent_label": turn["domain"],
            "response": response,
        }


def process_split(name, filename):
    src = SRC_DIR / filename
    log.info("loading %s", src)
    dialogues = json.load(src.open())

    out_path = OUT_DIR / f"multiwoz_{name}.jsonl"
    intents = Counter()
    turn_count = 0
    with out_path.open("w") as f:
        for dialogue in dialogues:
            for triple in triples_from_dialogue(dialogue):
                f.write(json.dumps(triple) + "\n")
                intents[triple["intent_label"]] += 1
                turn_count += 1

    avg_turns = turn_count / len(dialogues) if dialogues else 0
    log.info(
        "%s: %d dialogues, %d triples, %d intents, avg %.1f turns/dialogue -> %s",
        name, len(dialogues), turn_count, len(intents), avg_turns, out_path,
    )
    return intents


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total = Counter()
    for name, filename in SPLITS.items():
        total.update(process_split(name, filename))

    log.info("intent distribution across all splits:")
    for intent, count in total.most_common():
        log.info("  %-12s %d", intent, count)


if __name__ == "__main__":
    main()
