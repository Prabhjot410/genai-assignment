import logging

from common.io import append_result, read_json, write_jsonl
from common.llm import chat
from common.metrics import bleu4, rouge_l
from generation import cot, template

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("generation_eval")

TESTSET = "tests/generation_testset.json"
PREDS_PATH = "data/generation_preds.jsonl"
STEP = "Q2-Step5-generation"

JUDGE_SYSTEM = "You check a chatbot answer for hallucination. Answer with only 'yes' or 'no'."


def is_hallucination(context, answer):
    prompt = (
        f"Context: {context}\n"
        f"Answer: {answer}\n"
        "Does the answer state any fact that is NOT supported by the context? Answer yes or no."
    )
    return chat(prompt, system=JUDGE_SYSTEM, num_predict=5).strip().lower().startswith("y")


def run_method(name, generate_fn, turns):
    bleus, rouges, lengths, latencies, hallucinations, preds = [], [], [], [], [], []
    for t in turns:
        answer, elapsed = generate_fn(t["query"], t["context"])
        bleus.append(bleu4(answer, t["reference"]))
        rouges.append(rouge_l(answer, t["reference"]))
        lengths.append(len(answer.split()))
        latencies.append(elapsed * 1000)
        hallucinated = is_hallucination(t["context"], answer)
        hallucinations.append(int(hallucinated))
        preds.append({"query": t["query"], "reference": t["reference"],
                      "answer": answer, "hallucinated": hallucinated})
    log.info("%s done (%d turns)", name, len(turns))
    return {
        "bleu4": sum(bleus) / len(bleus),
        "rouge_l": sum(rouges) / len(rouges),
        "hallucination_rate": sum(hallucinations) / len(hallucinations),
        "latency_ms": sum(latencies) / len(latencies),
        "avg_length_words": sum(lengths) / len(lengths),
    }, preds


def main():
    turns = read_json(TESTSET)

    log.info("running static template (Method A)")
    a, a_preds = run_method("template", template.generate, turns)
    log.info("running chain-of-thought (Method B)")
    b, b_preds = run_method("cot", cot.generate, turns)

    log.info("template: bleu4=%.3f rougeL=%.3f halluc=%.2f lat=%.0fms len=%.0f",
             a["bleu4"], a["rouge_l"], a["hallucination_rate"], a["latency_ms"], a["avg_length_words"])
    log.info("cot     : bleu4=%.3f rougeL=%.3f halluc=%.2f lat=%.0fms len=%.0f",
             b["bleu4"], b["rouge_l"], b["hallucination_rate"], b["latency_ms"], b["avg_length_words"])

    rows = [
        ("bleu4", a["bleu4"], b["bleu4"], True),
        ("rouge_l", a["rouge_l"], b["rouge_l"], True),
        ("hallucination_rate", a["hallucination_rate"], b["hallucination_rate"], False),
        ("latency_ms_per_turn", a["latency_ms"], b["latency_ms"], False),
        ("avg_response_length_words", a["avg_length_words"], b["avg_length_words"], None),
    ]
    for metric, va, vb, higher_better in rows:
        winner = "tie"
        if higher_better is not None and va != vb:
            a_wins = va > vb if higher_better else va < vb
            winner = "Method A" if a_wins else "Method B"
        append_result(STEP, metric, round(va, 4), round(vb, 4), winner)

    write_jsonl(PREDS_PATH, [{"method": "template", **p} for p in a_preds]
                + [{"method": "cot", **p} for p in b_preds])
    log.info("appended %d rows to results_q2.csv, preds -> %s", len(rows), PREDS_PATH)


if __name__ == "__main__":
    main()
