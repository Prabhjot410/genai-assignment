import logging
import random
from collections import defaultdict

from common.io import read_jsonl, write_json

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("retrieval_testset")

CORPUS = "data/msmarco_corpus.jsonl"
OUT_PATH = "tests/retrieval_testset.json"
N_INSCOPE = 30
SEED = 42

OUT_OF_SCOPE = [
    "what is the flavour of the number seven on a tuesday",
    "how many invisible dragons live inside my left shoe",
    "who won the 2095 martian underwater chess championship",
    "translate the colour blue into the smell of thursday",
    "what is the average salary of a unicorn accountant",
    "how long does it take to knit a cloud out of moonlight",
    "which planet did the fictional wizard zorbax retire to",
    "what time does the imaginary city of flooble close",
    "how many calories are in a spoonful of abstract sadness",
    "what is the boiling point of a forgotten password",
    "who is the current king of the nonexistent country glorbon",
    "what language do the polka-dotted river stones speak",
]


def main():
    random.seed(SEED)
    docs = read_jsonl(CORPUS)

    by_q = defaultdict(lambda: {"query": None, "gold": []})
    for d in docs:
        by_q[d["query_id"]]["query"] = d["query"]
        if d["is_gold"]:
            by_q[d["query_id"]]["gold"].append(d["id"])

    candidates = [v for v in by_q.values() if v["gold"]]
    random.shuffle(candidates)
    inscope = [
        {"query": v["query"], "relevant_ids": v["gold"], "out_of_scope": False}
        for v in candidates[:N_INSCOPE]
    ]
    oos = [{"query": q, "relevant_ids": [], "out_of_scope": True} for q in OUT_OF_SCOPE]

    write_json(OUT_PATH, inscope + oos)
    log.info("wrote %d queries (%d in-scope + %d out-of-scope) -> %s",
             len(inscope) + len(oos), len(inscope), len(oos), OUT_PATH)


if __name__ == "__main__":
    main()
