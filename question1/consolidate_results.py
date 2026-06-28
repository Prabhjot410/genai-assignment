"""
D2 — build a single results_q1.csv covering all 7 steps.
Columns: step, metric, method_A, method_B, winner
Reads step2_results.json … step7_results.json (+ step1_stats.json if present).

Winner is decided per metric by its direction (higher-better vs lower-better).
"""
import json
import csv
import os

HIGHER = "higher"   # higher value wins
LOWER  = "lower"    # lower value wins
NONE   = "none"     # not a comparison (informational)


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def winner(a, b, direction):
    try:
        a = float(a); b = float(b)
    except (TypeError, ValueError):
        return "-"
    if direction == HIGHER:
        return "A" if a > b else ("B" if b > a else "tie")
    if direction == LOWER:
        return "A" if a < b else ("B" if b < a else "tie")
    return "-"


rows = []   # (step, metric, method_A, method_B, winner)


def add(step, metric, a, b, direction):
    rows.append((step, metric, a, b, winner(a, b, direction)))


# ── Step 1 — dataset stats (no A/B comparison) ──────────────────────────────
s1 = load("step1_stats.json")
if s1:
    add(1, "total_documents",     s1.get("total_documents", "-"),     "-", NONE)
    add(1, "avg_document_length", s1.get("avg_document_length", "-"), "-", NONE)
    add(1, "vocabulary_size",     s1.get("vocabulary_size", "-"),     "-", NONE)

# ── Step 2 — chunking ───────────────────────────────────────────────────────
s2 = load("step2_results.json")
if s2:
    a, b = s2["method_A"], s2["method_B"]
    add(2, "total_chunks",          a["total_chunks"],          b["total_chunks"],          NONE)
    add(2, "avg_chunk_length",      a["avg_chunk_length"],      b["avg_chunk_length"],      NONE)
    add(2, "std_chunk_length",      a["std_chunk_length"],      b["std_chunk_length"],      LOWER)
    add(2, "intra_chunk_coherence", a["intra_chunk_coherence"], b["intra_chunk_coherence"], HIGHER)

# ── Step 3 — embedding & index (all 4 metrics: lower is better) ─────────────
s3 = load("step3_results.json")
if s3:
    a, b = s3["method_A"], s3["method_B"]
    add(3, "embed_time_per_100_chunks_s", a["embed_per_100"], b["embed_per_100"], LOWER)
    add(3, "index_build_time_s",          a["build_time"],    b["build_time"],    LOWER)
    add(3, "index_size_mb",               a["index_size_mb"], b["index_size_mb"], LOWER)
    add(3, "retrieval_time_ms",           a["retrieval_ms"],  b["retrieval_ms"],  LOWER)

# ── Step 4 — retrieval ──────────────────────────────────────────────────────
s4 = load("step4_results.json")
if s4:
    a, b = s4["metrics"]["method_a"], s4["metrics"]["method_b"]
    add(4, "recall@3",       a["recall@3"],       b["recall@3"],       HIGHER)
    add(4, "recall@5",       a["recall@5"],       b["recall@5"],       HIGHER)
    add(4, "precision@5",    a["precision@5"],    b["precision@5"],    HIGHER)
    add(4, "mrr",            a["mrr"],            b["mrr"],            HIGHER)
    add(4, "avg_latency_ms", a["avg_latency_ms"], b["avg_latency_ms"], LOWER)

# ── Step 5 — query rewriting ────────────────────────────────────────────────
s5 = load("step5_results.json")
if s5:
    a, b = s5["metrics"]["method_a_hyde"], s5["metrics"]["method_b_multiquery"]
    add(5, "recall@5",            a["recall@5"],   b["recall@5"],   HIGHER)
    add(5, "avg_llm_calls_query", a["llm_calls"],  b["llm_calls"],  LOWER)
    add(5, "avg_latency_ms",      a["latency_ms"], b["latency_ms"], LOWER)

# ── Step 6 — grading ────────────────────────────────────────────────────────
s6 = load("step6_results.json")
if s6:
    a, b = s6["metrics"]["method_a_cosine"], s6["metrics"]["method_b_llm"]
    add(6, "false_positive_rate",    a["false_positive_rate"],    b["false_positive_rate"],    LOWER)
    add(6, "faithfulness",           a["faithfulness"],           b["faithfulness"],           HIGHER)
    add(6, "re_retrieval_rate_pct",  a["re_retrieval_rate_pct"],  b["re_retrieval_rate_pct"],  LOWER)
    add(6, "grade_lat_per_chunk_ms", a["grade_lat_per_chunk_ms"], b["grade_lat_per_chunk_ms"], LOWER)

# ── Step 7 — generation ─────────────────────────────────────────────────────
s7 = load("step7_results.json")
if s7:
    a, b = s7["metrics"]["method_a_stuffing"], s7["metrics"]["method_b_mapreduce"]
    add(7, "rouge_l",            a["rouge_l"],            b["rouge_l"],            HIGHER)
    add(7, "hallucination_rate", a["hallucination_rate"], b["hallucination_rate"], LOWER)
    add(7, "answer_length_words", a["word_count"],        b["word_count"],         NONE)
    add(7, "llm_calls_query",    a["llm_calls"],          b["llm_calls"],          LOWER)
    add(7, "end_to_end_time_s",  a["time_seconds"],       b["time_seconds"],       LOWER)


def fmt(v):
    return round(v, 4) if isinstance(v, float) else v


with open("results_q1.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "metric", "method_A", "method_B", "winner"])
    for step, metric, a, b, win in rows:
        w.writerow([step, metric, fmt(a), fmt(b), win])

print(f"Wrote results_q1.csv with {len(rows)} metric rows across "
      f"{len(set(r[0] for r in rows))} steps.")
