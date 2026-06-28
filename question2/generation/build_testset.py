import logging

from datasets import load_dataset

from common.io import write_json

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("generation_testset")

OUT_PATH = "tests/generation_testset.json"
N_TURNS = 30


def main():
    log.info("loading microsoft/ms_marco v1.1")
    ds = load_dataset("microsoft/ms_marco", "v1.1", split="train[:5000]")

    turns = []
    for row in ds:
        answers = [a for a in row["answers"] if a.strip() and a.lower() != "no answer present."]
        if not answers:
            continue
        p = row["passages"]
        gold = [t for t, s in zip(p["passage_text"], p["is_selected"]) if s]
        context = gold[0] if gold else p["passage_text"][0]
        turns.append({"query": row["query"], "context": context, "reference": answers[0]})
        if len(turns) >= N_TURNS:
            break

    write_json(OUT_PATH, turns)
    log.info("wrote %d grounded turns -> %s", len(turns), OUT_PATH)


if __name__ == "__main__":
    main()
