import logging
import time

import numpy as np

from common.io import append_result, read_json, write_jsonl
from common.metrics import precision_at_k, recall_at_k
from retrieval.bm25 import BM25Retriever
from retrieval.hybrid import HybridRetriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("retrieval_eval")

TESTSET = "tests/retrieval_testset.json"
PREDS_PATH = "data/retrieval_preds.jsonl"
STEP = "Q2-Step4-retrieval"
K = 3
OOS_PERCENTILE = 10


def evaluate_method(name, retriever, items):
    recalls, precisions, latencies, tops, preds = [], [], [], [], []
    for it in items:
        start = time.perf_counter()
        results = retriever.retrieve(it["query"], k=K)
        latencies.append((time.perf_counter() - start) * 1000)
        ids = [r[0] for r in results]
        tops.append(results[0][1] if results else 0.0)
        if not it["out_of_scope"]:
            recalls.append(recall_at_k(ids, it["relevant_ids"], K))
            precisions.append(precision_at_k(ids, it["relevant_ids"], K))
        preds.append({"query": it["query"], "out_of_scope": it["out_of_scope"],
                      "retrieved": ids, "top_score": results[0][1] if results else 0.0})
    log.info("%s done (%d queries)", name, len(items))

    in_tops = [t for t, it in zip(tops, items) if not it["out_of_scope"]]
    oos_tops = [t for t, it in zip(tops, items) if it["out_of_scope"]]
    threshold = float(np.percentile(in_tops, OOS_PERCENTILE))
    detection = sum(1 for t in oos_tops if t < threshold) / len(oos_tops) if oos_tops else 0.0

    return {
        "recall_at_3": sum(recalls) / len(recalls),
        "precision_at_3": sum(precisions) / len(precisions),
        "oos_detection_rate": detection,
        "latency_ms": sum(latencies) / len(latencies),
    }, preds


def main():
    items = read_json(TESTSET)

    log.info("building BM25 retriever (Method A)")
    a, a_preds = evaluate_method("bm25", BM25Retriever(), items)
    log.info("building hybrid retriever (Method B)")
    b, b_preds = evaluate_method("hybrid", HybridRetriever(), items)

    log.info("bm25  : recall@3=%.3f precision@3=%.3f oos=%.2f lat=%.2fms",
             a["recall_at_3"], a["precision_at_3"], a["oos_detection_rate"], a["latency_ms"])
    log.info("hybrid: recall@3=%.3f precision@3=%.3f oos=%.2f lat=%.2fms",
             b["recall_at_3"], b["precision_at_3"], b["oos_detection_rate"], b["latency_ms"])

    rows = [
        ("recall_at_3", a["recall_at_3"], b["recall_at_3"], True),
        ("precision_at_3", a["precision_at_3"], b["precision_at_3"], True),
        ("oos_detection_rate", a["oos_detection_rate"], b["oos_detection_rate"], True),
        ("latency_ms_per_query", a["latency_ms"], b["latency_ms"], False),
    ]
    for metric, va, vb, higher_better in rows:
        winner = "tie"
        if va != vb:
            a_wins = va > vb if higher_better else va < vb
            winner = "Method A" if a_wins else "Method B"
        append_result(STEP, metric, round(va, 4), round(vb, 4), winner)

    write_jsonl(PREDS_PATH, [{"method": "bm25", **p} for p in a_preds]
                + [{"method": "hybrid", **p} for p in b_preds])
    log.info("appended %d rows to results_q2.csv, preds -> %s", len(rows), PREDS_PATH)


if __name__ == "__main__":
    main()
