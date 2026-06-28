import csv
import json
from pathlib import Path

RESULTS_PATH = Path("results_q2.csv")
RESULTS_FIELDS = ["step", "metric", "method_a", "method_b", "winner"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2)


def append_result(step, metric, method_a, method_b, winner, path=RESULTS_PATH):
    path = Path(path)
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULTS_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "step": step,
            "metric": metric,
            "method_a": method_a,
            "method_b": method_b,
            "winner": winner,
        })
