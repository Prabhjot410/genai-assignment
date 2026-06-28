"""
Step 4 — Retrieval Strategy Comparison
  Method A: Dense-only (FAISS FlatIP, all-MiniLM-L6-v2)
  Method B: Hybrid BM25 + Dense with RRF fusion (FAISS HNSWFlat, BAAI/bge-base-en-v1.5)

Metrics: Recall@3, Recall@5, Precision@5, MRR, Query latency (ms)
"""

import json
import time
import csv
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from rag_common import load_test_queries


print("[Step 4] Loading indexes and metadata ...")

index_a = faiss.read_index("index_a.faiss")
index_b = faiss.read_index("index_b.faiss")

with open("meta_a.json") as f:
    meta_a = json.load(f)   # list of dicts with at least {"chunk_id": ..., "text": ...}

with open("meta_b.json") as f:
    meta_b = json.load(f)

# Build plain text lists (for BM25 and lookup)
texts_a = [m["text"] for m in meta_a]   # Method A corpus
texts_b = [m["text"] for m in meta_b]   # Method B corpus (same chunks, different embeddings)

chunk_ids_a = [f"{m['doc_id']}_{m['chunk_index']}" for m in meta_a]
chunk_ids_b = [f"{m['doc_id']}_{m['chunk_index']}" for m in meta_b]

print(f"  Loaded {len(texts_b):,} chunks for BM25 corpus")


print("[Step 4] Loading embedding models ...")

model_a = SentenceTransformer("all-MiniLM-L6-v2")
model_b = SentenceTransformer("BAAI/bge-base-en-v1.5")


print("[Step 4] Building BM25 index ...")
tokenized_corpus = [t.lower().split() for t in texts_b]
bm25 = BM25Okapi(tokenized_corpus)
print("  BM25 index ready.")

# ─────────────────────────────────────────────
# 3. 20 hand-crafted test queries with known relevant chunk_ids
#
#    IMPORTANT: Edit the "relevant" lists to match your actual corpus.
#    Each entry maps a natural-language query to a set of chunk_ids
#    that are considered ground-truth relevant for that query.
#    If your meta JSON uses a different key (e.g. "id"), update
#    chunk_ids_a / chunk_ids_b lookups below accordingly.
# ─────────────────────────────────────────────
# Ground-truth relevant IDs use format  "doc_id_chunk_index"  e.g. "0704.0047_0"
# To discover real chunk IDs for a topic, run:
#   python -c "
#   import json
#   for m in json.load(open('meta_b.json')):
#       if 'KEYWORD' in m['text'].lower():
#           print(m['doc_id']+'_'+str(m['chunk_index']), m['text'][:80])
#   "
TEST_QUERIES = load_test_queries()   # 20 hand-crafted queries from test_queries.json (D3)

# ─────────────────────────────────────────────
# 4. Retrieval helpers
# ─────────────────────────────────────────────
TOP_K   = 5
TOP_BM25_POOL = 20
TOP_DENSE_POOL = 20
RRF_K   = 60

def dense_retrieve(query: str, model, index, chunk_ids: list, top_k: int):
    """Encode query and retrieve top_k chunk_ids by cosine similarity."""
    vec = model.encode([query], normalize_embeddings=True).astype("float32")
    _, I = index.search(vec, top_k)
    return [chunk_ids[i] for i in I[0] if i >= 0]

def hybrid_retrieve_rrf(query: str, top_k: int = TOP_K):
    """BM25 + dense retrieval merged with Reciprocal Rank Fusion."""
    tokens = query.lower().split()

    # BM25 top pool
    bm25_scores = bm25.get_scores(tokens)
    bm25_top_idx = np.argsort(bm25_scores)[::-1][:TOP_BM25_POOL]
    bm25_ranked  = [chunk_ids_b[i] for i in bm25_top_idx]   # ordered list

    # Dense top pool
    vec = model_b.encode([query], normalize_embeddings=True).astype("float32")
    _, I = index_b.search(vec, TOP_DENSE_POOL)
    dense_ranked = [chunk_ids_b[i] for i in I[0] if i >= 0]

    # RRF fusion over union of candidates
    candidates = dict.fromkeys(bm25_ranked + dense_ranked)
    rrf_scores  = {}
    for cid in candidates:
        score = 0.0
        if cid in bm25_ranked:
            score += 1.0 / (RRF_K + bm25_ranked.index(cid) + 1)
        if cid in dense_ranked:
            score += 1.0 / (RRF_K + dense_ranked.index(cid) + 1)
        rrf_scores[cid] = score

    ranked = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
    return ranked[:top_k]

# ─────────────────────────────────────────────
# 5. Metric helpers
# ─────────────────────────────────────────────
def recall_at_k(retrieved: list, relevant: set, k: int) -> float:
    return len(set(retrieved[:k]) & relevant) / len(relevant) if relevant else 0.0

def precision_at_k(retrieved: list, relevant: set, k: int) -> float:
    return len(set(retrieved[:k]) & relevant) / k if k else 0.0

def reciprocal_rank(retrieved: list, relevant: set) -> float:
    for rank, cid in enumerate(retrieved, start=1):
        if cid in relevant:
            return 1.0 / rank
    return 0.0

# ─────────────────────────────────────────────
# 6. Evaluate both methods
# ─────────────────────────────────────────────
print("\n[Step 4] Evaluating retrieval methods ...")
print(f"  Queries: {len(TEST_QUERIES)}  |  top-k: {TOP_K}\n")

results_a = []
results_b = []
latencies_a = []
latencies_b = []

for item in TEST_QUERIES:
    q       = item["query"]
    relevant = set(item["relevant"])

    # --- Method A: Dense-only ---
    t0 = time.perf_counter()
    ret_a = dense_retrieve(q, model_a, index_a, chunk_ids_a, TOP_K)
    latencies_a.append((time.perf_counter() - t0) * 1000)

    results_a.append({
        "query":        q,
        "retrieved":    ret_a,
        "relevant":     list(relevant),
        "recall@3":     recall_at_k(ret_a, relevant, 3),
        "recall@5":     recall_at_k(ret_a, relevant, 5),
        "precision@5":  precision_at_k(ret_a, relevant, 5),
        "mrr":          reciprocal_rank(ret_a, relevant),
        "latency_ms":   latencies_a[-1],
    })

    # --- Method B: Hybrid BM25 + Dense (RRF) ---
    t0 = time.perf_counter()
    ret_b = hybrid_retrieve_rrf(q, TOP_K)
    latencies_b.append((time.perf_counter() - t0) * 1000)

    results_b.append({
        "query":        q,
        "retrieved":    ret_b,
        "relevant":     list(relevant),
        "recall@3":     recall_at_k(ret_b, relevant, 3),
        "recall@5":     recall_at_k(ret_b, relevant, 5),
        "precision@5":  precision_at_k(ret_b, relevant, 5),
        "mrr":          reciprocal_rank(ret_b, relevant),
        "latency_ms":   latencies_b[-1],
    })

# ─────────────────────────────────────────────
# 7. Aggregate metrics
# ─────────────────────────────────────────────
def agg(rows, key):
    return np.mean([r[key] for r in rows])

metrics = {
    "method_a": {
        "recall@3":      agg(results_a, "recall@3"),
        "recall@5":      agg(results_a, "recall@5"),
        "precision@5":   agg(results_a, "precision@5"),
        "mrr":           agg(results_a, "mrr"),
        "avg_latency_ms": np.mean(latencies_a),
    },
    "method_b": {
        "recall@3":      agg(results_b, "recall@3"),
        "recall@5":      agg(results_b, "recall@5"),
        "precision@5":   agg(results_b, "precision@5"),
        "mrr":           agg(results_b, "mrr"),
        "avg_latency_ms": np.mean(latencies_b),
    },
}

# ─────────────────────────────────────────────
# 8. Print comparison table
# ─────────────────────────────────────────────
ma = metrics["method_a"]
mb = metrics["method_b"]

def delta(a, b):
    """Signed absolute delta (B - A) and relative %."""
    d = b - a
    pct = (d / a * 100) if a else 0
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:+.4f}  ({sign}{pct:.1f}%)"

print("\n" + "=" * 72)
print("  STEP 4 — RETRIEVAL STRATEGY COMPARISON")
print("=" * 72)
header = f"  {'Metric':<25}  {'Method A':>14}  {'Method B':>14}  {'Δ (B−A)':>22}"
print(header)
print("  " + "-" * 68)

METRIC_ROWS = [
    ("Recall@3",           "recall@3"),
    ("Recall@5",           "recall@5"),
    ("Precision@5",        "precision@5"),
    ("MRR",                "mrr"),
    ("Avg latency (ms)",   "avg_latency_ms"),
]
for label, key in METRIC_ROWS:
    a_val = ma[key]
    b_val = mb[key]
    d_str = delta(a_val, b_val)
    print(f"  {label:<25}  {a_val:>14.4f}  {b_val:>14.4f}  {d_str:>22}")

r5_gap = mb["recall@5"] - ma["recall@5"]
print("\n" + "=" * 72)
print(f"  Recall@5 gap (B − A): {r5_gap:+.4f}  "
      f"({'above' if r5_gap >= 0 else 'below'} expected 8–15% uplift range)")

winner_quality = "Method B (Hybrid)" if r5_gap > 0 else "Method A (Dense-only)"
winner_speed   = "Method A (Dense-only)" if ma["avg_latency_ms"] < mb["avg_latency_ms"] else "Method B (Hybrid)"
print(f"\n  Best retrieval quality -> {winner_quality}")
print(f"  Fastest query latency  -> {winner_speed}")
print("=" * 72 + "\n")

# ─────────────────────────────────────────────
# 9. Save results
# ─────────────────────────────────────────────
step4_results = {
    "metrics":    metrics,
    "per_query_a": results_a,
    "per_query_b": results_b,
}
with open("step4_results.json", "w") as f:
    json.dump(step4_results, f, indent=2)
print("[Step 4] Results saved -> step4_results.json")

# Append summary row to CSV
csv_row = {
    "step": 4,
    "method_a_recall3":     ma["recall@3"],
    "method_a_recall5":     ma["recall@5"],
    "method_a_precision5":  ma["precision@5"],
    "method_a_mrr":         ma["mrr"],
    "method_a_latency_ms":  ma["avg_latency_ms"],
    "method_b_recall3":     mb["recall@3"],
    "method_b_recall5":     mb["recall@5"],
    "method_b_precision5":  mb["precision@5"],
    "method_b_mrr":         mb["mrr"],
    "method_b_latency_ms":  mb["avg_latency_ms"],
    "recall5_gap":          r5_gap,
}
csv_path = "results_q4.csv"
import os
write_header = not os.path.exists(csv_path)
with open(csv_path, "a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=csv_row.keys())
    if write_header:
        writer.writeheader()
    writer.writerow(csv_row)
print(f"[Step 4] Appended to   -> {csv_path}")
print("\n[DONE] Step 4 complete.")
print("       Files produced:")
print("         step4_results.json")
print("       Next -> python step5_<next_step>.py")