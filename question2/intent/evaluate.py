import csv
import logging

from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from common.io import append_result, read_json, write_jsonl
from intent import distilbert, zero_shot

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("intent_eval")

TESTSET = "tests/intent_testset.json"
PREDS_PATH = "data/intent_preds.jsonl"
PER_CLASS_PATH = "data/intent_per_class.csv"
STEP = "Q2-Step2-intent"


def run_method(name, predict_fn, items):
    preds, latencies = [], []
    for it in items:
        label, elapsed = predict_fn(it["user_message"])
        preds.append(label)
        latencies.append(elapsed * 1000)
    log.info("%s done (%d predictions)", name, len(preds))
    return preds, latencies


def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def per_class_table(y_true, a_pred, b_pred):
    classes = sorted(set(y_true))
    a = precision_recall_fscore_support(y_true, a_pred, labels=classes, zero_division=0)
    b = precision_recall_fscore_support(y_true, b_pred, labels=classes, zero_division=0)
    with open(PER_CLASS_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["intent", "support", "zero_shot_f1", "distilbert_f1"])
        for i, c in enumerate(classes):
            writer.writerow([c, int(a[3][i]), round(a[2][i], 4), round(b[2][i], 4)])
            log.info("  %-11s support=%2d  zs_f1=%.2f  db_f1=%.2f", c, int(a[3][i]), a[2][i], b[2][i])
    log.info("per-class F1 table -> %s", PER_CLASS_PATH)


def main():
    items = read_json(TESTSET)
    main_items = [it for it in items if not it["is_novel"]]
    novel_items = [it for it in items if it["is_novel"]]

    a_pred, a_lat = run_method("zero_shot", zero_shot.predict, items)
    b_pred, b_lat = run_method("distilbert", distilbert.predict, items)

    a_main = [p for p, it in zip(a_pred, items) if not it["is_novel"]]
    b_main = [p for p, it in zip(b_pred, items) if not it["is_novel"]]
    a_novel = [p for p, it in zip(a_pred, items) if it["is_novel"]]
    b_novel = [p for p, it in zip(b_pred, items) if it["is_novel"]]

    y_main = [it["intent_label"] for it in main_items]
    y_novel = [it["intent_label"] for it in novel_items]

    a = scores(y_main, a_main)
    b = scores(y_main, b_main)
    a_lat_avg = sum(a_lat) / len(a_lat)
    b_lat_avg = sum(b_lat) / len(b_lat)
    a_gen = accuracy_score(y_novel, a_novel)
    b_gen = accuracy_score(y_novel, b_novel)

    log.info("zero_shot : acc=%.3f macro_f1=%.3f lat=%.1fms novel_acc=%.3f",
             a["accuracy"], a["macro_f1"], a_lat_avg, a_gen)
    log.info("distilbert: acc=%.3f macro_f1=%.3f lat=%.1fms novel_acc=%.3f",
             b["accuracy"], b["macro_f1"], b_lat_avg, b_gen)

    log.info("per-class F1:")
    per_class_table(y_main, a_main, b_main)

    rows = [
        ("accuracy", a["accuracy"], b["accuracy"], True),
        ("macro_f1", a["macro_f1"], b["macro_f1"], True),
        ("latency_ms_per_utterance", a_lat_avg, b_lat_avg, False),
        ("novel_intent_accuracy", a_gen, b_gen, True),
    ]
    for metric, va, vb, higher_better in rows:
        winner = "tie"
        if va != vb:
            a_wins = va > vb if higher_better else va < vb
            winner = "Method A" if a_wins else "Method B"
        append_result(STEP, metric, round(va, 4), round(vb, 4), winner)

    write_jsonl(PREDS_PATH, [
        {**it, "zero_shot": zp, "distilbert": dp}
        for it, zp, dp in zip(items, a_pred, b_pred)
    ])
    log.info("appended %d rows to results_q2.csv, preds -> %s", len(rows), PREDS_PATH)


if __name__ == "__main__":
    main()
