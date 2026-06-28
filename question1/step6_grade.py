"""
Step 6 — Retrieval Grading Agent (Self-Correction Loop)
  Method A: Cosine similarity threshold filter (≥ 0.60 to pass)
            If < 2 chunks pass → rewrite query → retry (max 2 retries)
  Method B: LLM-based relevance grader (Mistral-7B scores each chunk 1–5)
            Discard chunks rated ≤ 2; if avg rating < 3 → rewrite → retry (max 2 retries)

LLM backend : HuggingFace Inference API  (mistralai/Mistral-7B-Instruct-v0.2)
Retrieval   : FAISS index_b (BGE-base 768-dim, HNSWFlat)
Embedding   : BAAI/bge-base-en-v1.5

Metrics:
  • False positive rate   — irrelevant chunks that passed grading (chunk not in relevant set)
  • Faithfulness score    — fraction of final chunks that are in the relevant set
  • Re-retrieval rate     — % of queries that triggered ≥1 retry
  • Grading latency (ms) — time spent purely in the grading step, per chunk
"""

import json, time, csv, os, re
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rag_common import load_test_queries, ollama_generate, OLLAMA_MODEL

# ─────────────────────────────────────────────────────────────
# 0. Config
# ─────────────────────────────────────────────────────────────
HF_MODEL   = OLLAMA_MODEL   # local Ollama model (mistral:7b)

TOP_K             = 5      # chunks to retrieve per attempt
COSINE_THRESHOLD  = 0.60   # Method A: minimum cosine similarity to pass
MIN_PASS_A        = 2      # Method A: retry if fewer than this many chunks pass
LLM_PASS_SCORE    = 2      # Method B: discard chunks with score <= this
LLM_RETRY_AVG     = 3.0    # Method B: retry if avg score < this
MAX_RETRIES       = 2      # both methods: max self-correction loops
MAX_NEW_TOK       = 8      # grader only needs a single digit

REWRITE_PREFIX    = "detailed explanation of"   # appended on retry

# ─────────────────────────────────────────────────────────────
# 1. Load index + metadata
# ─────────────────────────────────────────────────────────────
print("[Step 6] Loading index and metadata ...")
index = faiss.read_index("index_b.faiss")

with open("meta_b.json") as f:
    meta = json.load(f)

texts     = [m["text"] for m in meta]
chunk_ids = [f"{m['doc_id']}_{m['chunk_index']}" for m in meta]
cid2text  = dict(zip(chunk_ids, texts))

print(f"  {len(chunk_ids):,} chunks loaded.")

# ─────────────────────────────────────────────────────────────
# 2. Embedding model
# ─────────────────────────────────────────────────────────────
print("[Step 6] Loading BGE-base embedding model ...")
embedder = SentenceTransformer("BAAI/bge-base-en-v1.5")

# ─────────────────────────────────────────────────────────────
# 3. Test queries  (same 20 as Steps 4 & 5)
# ─────────────────────────────────────────────────────────────
TEST_QUERIES = load_test_queries()   # same 20 queries as Steps 4 & 5 (test_queries.json)

# ─────────────────────────────────────────────────────────────
# 4. Core helpers
# ─────────────────────────────────────────────────────────────
def embed_query(text: str) -> np.ndarray:
    """Return normalised float32 (1, dim) array."""
    return embedder.encode([text], normalize_embeddings=True).astype("float32")

def retrieve_with_scores(query_vec: np.ndarray, top_k: int = TOP_K
                         ) -> list[tuple[str, float]]:
    """FAISS search → [(chunk_id, cosine_score), ...]."""
    scores, idxs = index.search(query_vec, top_k)
    return [(chunk_ids[i], float(scores[0][j]))
            for j, i in enumerate(idxs[0]) if i >= 0]

def rewrite_query(query: str, attempt: int) -> str:
    """Simple deterministic rewrite: prepend prefix on attempt 1, add 'overview' on attempt 2."""
    if attempt == 1:
        return f"{REWRITE_PREFIX} {query}"
    return f"{REWRITE_PREFIX} {query} overview and background"

def llm_call(prompt: str, max_new_tokens: int = MAX_NEW_TOK) -> str:
    """Local Ollama call (deterministic — temperature 0 for grading)."""
    return ollama_generate(prompt, max_new_tokens=max_new_tokens, temperature=0.0)

def parse_rating(raw: str) -> int:
    """Extract first digit 1-5 from LLM output; default 3 on parse failure."""
    m = re.search(r"[1-5]", raw)
    return int(m.group()) if m else 3

# ─────────────────────────────────────────────────────────────
# 5A. Method A — cosine threshold filter + self-correction
# ─────────────────────────────────────────────────────────────
GRADE_PROMPT_B = (
    "[INST] Rate the relevance of the following passage to the query on a scale of 1 to 5, "
    "where 1 = completely irrelevant and 5 = perfectly relevant. "
    "Reply with ONLY the single digit number.\n\n"
    "Query: {query}\n\n"
    "Passage: {passage}\n\n"
    "Rating: [/INST]"
)

def method_a_grade(query: str, top_k: int = TOP_K
                   ) -> dict:
    """
    Retrieve → filter by cosine ≥ COSINE_THRESHOLD → retry if < MIN_PASS_A pass.
    Returns result dict including per-chunk grading latencies.
    """
    current_query = query
    retries       = 0
    all_chunks    = []       # final accepted (chunk_id, score) pairs
    grade_lats    = []       # latency per chunk grading call (ms)
    triggered_retry = False

    for attempt in range(MAX_RETRIES + 1):
        qvec = embed_query(current_query)
        hits = retrieve_with_scores(qvec, top_k)

        # Grade: cosine threshold (instant — measure per-chunk overhead)
        passed = []
        for cid, score in hits:
            t0 = time.perf_counter()
            accepted = score >= COSINE_THRESHOLD
            grade_lats.append((time.perf_counter() - t0) * 1000)
            if accepted:
                passed.append((cid, score))

        if len(passed) >= MIN_PASS_A or attempt == MAX_RETRIES:
            all_chunks = passed if passed else hits[:1]  # fallback: keep best
            break

        # Retry
        triggered_retry = True
        retries        += 1
        current_query   = rewrite_query(query, attempt + 1)

    return {
        "final_chunks":     [cid for cid, _ in all_chunks],
        "scores":           [s   for _, s   in all_chunks],
        "retries":          retries,
        "triggered_retry":  triggered_retry,
        "grade_lat_per_chunk_ms": np.mean(grade_lats) if grade_lats else 0.0,
        "rewritten_query":  current_query if retries > 0 else None,
    }


# ─────────────────────────────────────────────────────────────
# 5B. Method B — LLM relevance grader + self-correction
# ─────────────────────────────────────────────────────────────
def method_b_grade(query: str, top_k: int = TOP_K) -> dict:
    """
    Retrieve → LLM grades each chunk 1-5 → discard ≤ LLM_PASS_SCORE →
    retry if avg rating < LLM_RETRY_AVG.
    """
    current_query = query
    retries       = 0
    all_chunks    = []
    all_ratings   = []
    grade_lats    = []
    triggered_retry = False
    llm_calls     = 0

    for attempt in range(MAX_RETRIES + 1):
        qvec = embed_query(current_query)
        hits = retrieve_with_scores(qvec, top_k)

        # Grade each chunk with LLM
        rated = []
        for cid, score in hits:
            passage = cid2text.get(cid, "")[:600]   # truncate to save tokens
            prompt  = GRADE_PROMPT_B.format(query=query, passage=passage)
            t0 = time.perf_counter()
            try:
                raw    = llm_call(prompt)
                rating = parse_rating(raw)
            except Exception:
                rating = 3   # neutral fallback on API error
            llm_calls += 1
            grade_lats.append((time.perf_counter() - t0) * 1000)
            rated.append((cid, score, rating))

        passed   = [(cid, s, r) for cid, s, r in rated if r > LLM_PASS_SCORE]
        avg_rating = np.mean([r for _, _, r in rated]) if rated else 0.0

        if (passed and avg_rating >= LLM_RETRY_AVG) or attempt == MAX_RETRIES:
            all_chunks  = passed if passed else rated[:1]
            all_ratings = [r for _, _, r in all_chunks]
            break

        triggered_retry = True
        retries        += 1
        current_query   = rewrite_query(query, attempt + 1)

    return {
        "final_chunks":     [cid for cid, _, _ in all_chunks],
        "scores":           [s   for _, s, _   in all_chunks],
        "ratings":          [r   for _, _, r   in all_chunks],
        "retries":          retries,
        "triggered_retry":  triggered_retry,
        "llm_calls":        llm_calls,
        "grade_lat_per_chunk_ms": np.mean(grade_lats) if grade_lats else 0.0,
        "rewritten_query":  current_query if retries > 0 else None,
    }

# ─────────────────────────────────────────────────────────────
# 6. Metric helpers
# ─────────────────────────────────────────────────────────────
def false_positive_rate(retrieved: list, relevant: set) -> float:
    """Fraction of retrieved chunks that are NOT in the relevant set."""
    if not retrieved:
        return 1.0
    fp = sum(1 for c in retrieved if c not in relevant)
    return fp / len(retrieved)

def faithfulness(retrieved: list, relevant: set) -> float:
    """Fraction of retrieved chunks that ARE in the relevant set (precision-like)."""
    if not retrieved:
        return 0.0
    return sum(1 for c in retrieved if c in relevant) / len(retrieved)

# ─────────────────────────────────────────────────────────────
# 7. Evaluation loop
# ─────────────────────────────────────────────────────────────
print(f"\n[Step 6] Evaluating {len(TEST_QUERIES)} queries ...\n")
print(f"  LLM  : {HF_MODEL} (local Ollama)\n")

results_a, results_b = [], []

for idx, item in enumerate(TEST_QUERIES, 1):
    q        = item["query"]
    relevant = set(item["relevant"])
    print(f"  [{idx:02d}/{len(TEST_QUERIES)}] {q[:70]}")

    # ── Method A: cosine filter ──────────────────────────────
    t0_total = time.perf_counter()
    try:
        ra   = method_a_grade(q)
        err_a = None
    except Exception as e:
        ra    = {"final_chunks": [], "scores": [], "retries": 0,
                 "triggered_retry": False, "grade_lat_per_chunk_ms": 0.0,
                 "rewritten_query": None}
        err_a = str(e)
    lat_a = (time.perf_counter() - t0_total) * 1000

    fpr_a   = false_positive_rate(ra["final_chunks"], relevant)
    faith_a = faithfulness(ra["final_chunks"], relevant)

    results_a.append({
        "query":                  q,
        "method":                 "CosineFilter",
        "final_chunks":           ra["final_chunks"],
        "relevant":               list(relevant),
        "false_positive_rate":    fpr_a,
        "faithfulness":           faith_a,
        "triggered_retry":        ra["triggered_retry"],
        "retries":                ra["retries"],
        "grade_lat_per_chunk_ms": ra["grade_lat_per_chunk_ms"],
        "total_latency_ms":       lat_a,
        "error":                  err_a,
    })

    # ── Method B: LLM grader ─────────────────────────────────
    t0_total = time.perf_counter()
    try:
        rb   = method_b_grade(q)
        err_b = None
    except Exception as e:
        rb    = {"final_chunks": [], "scores": [], "ratings": [], "retries": 0,
                 "triggered_retry": False, "llm_calls": 0,
                 "grade_lat_per_chunk_ms": 0.0, "rewritten_query": None}
        err_b = str(e)
    lat_b = (time.perf_counter() - t0_total) * 1000

    fpr_b   = false_positive_rate(rb["final_chunks"], relevant)
    faith_b = faithfulness(rb["final_chunks"], relevant)

    results_b.append({
        "query":                  q,
        "method":                 "LLMGrader",
        "final_chunks":           rb["final_chunks"],
        "ratings":                rb.get("ratings", []),
        "relevant":               list(relevant),
        "false_positive_rate":    fpr_b,
        "faithfulness":           faith_b,
        "triggered_retry":        rb["triggered_retry"],
        "retries":                rb["retries"],
        "llm_calls":              rb.get("llm_calls", 0),
        "grade_lat_per_chunk_ms": rb["grade_lat_per_chunk_ms"],
        "total_latency_ms":       lat_b,
        "error":                  err_b,
    })

    print(f"       CosineFilter  FPR={fpr_a:.2f}  faith={faith_a:.2f}  "
          f"retry={ra['triggered_retry']}  grade_lat={ra['grade_lat_per_chunk_ms']:.3f}ms")
    print(f"       LLMGrader     FPR={fpr_b:.2f}  faith={faith_b:.2f}  "
          f"retry={rb['triggered_retry']}  grade_lat={rb['grade_lat_per_chunk_ms']:.1f}ms  "
          f"llm_calls={rb.get('llm_calls',0)}")

# ─────────────────────────────────────────────────────────────
# 8. Aggregate metrics
# ─────────────────────────────────────────────────────────────
def agg(rows, key):
    vals = [r[key] for r in rows
            if r.get("error") is None and isinstance(r.get(key), (int, float))]
    return float(np.mean(vals)) if vals else float("nan")

def retry_rate(rows):
    return np.mean([1 if r["triggered_retry"] else 0 for r in rows]) * 100

ma = {
    "false_positive_rate":    agg(results_a, "false_positive_rate"),
    "faithfulness":           agg(results_a, "faithfulness"),
    "re_retrieval_rate_pct":  retry_rate(results_a),
    "grade_lat_per_chunk_ms": agg(results_a, "grade_lat_per_chunk_ms"),
    "total_latency_ms":       agg(results_a, "total_latency_ms"),
}
mb = {
    "false_positive_rate":    agg(results_b, "false_positive_rate"),
    "faithfulness":           agg(results_b, "faithfulness"),
    "re_retrieval_rate_pct":  retry_rate(results_b),
    "grade_lat_per_chunk_ms": agg(results_b, "grade_lat_per_chunk_ms"),
    "total_latency_ms":       agg(results_b, "total_latency_ms"),
}

def delta_str(a, b):
    d = b - a
    sign = "+" if d >= 0 else ""
    pct  = f"  ({d/a*100:+.1f}%)" if a else ""
    return f"{sign}{d:.4f}{pct}"

# ─────────────────────────────────────────────────────────────
# 9. Print comparison table
# ─────────────────────────────────────────────────────────────
lat_ratio = mb["grade_lat_per_chunk_ms"] / ma["grade_lat_per_chunk_ms"] \
            if ma["grade_lat_per_chunk_ms"] > 0 else float("nan")

print("\n" + "=" * 76)
print("  STEP 6 — RETRIEVAL GRADING AGENT COMPARISON")
print("=" * 76)
print(f"  {'Metric':<32}  {'Method A (Cosine)':>17}  {'Method B (LLM)':>15}  {'Δ (B−A)':>18}")
print("  " + "-" * 72)

ROWS = [
    ("False positive rate",        "false_positive_rate"),
    ("Faithfulness score",         "faithfulness"),
    ("Re-retrieval rate (%)",      "re_retrieval_rate_pct"),
    ("Grade latency/chunk (ms)",   "grade_lat_per_chunk_ms"),
    ("Avg total latency (ms)",     "total_latency_ms"),
]
for label, key in ROWS:
    a_val, b_val = ma[key], mb[key]
    print(f"  {label:<32}  {a_val:>17.4f}  {b_val:>15.4f}  {delta_str(a_val, b_val):>18}")

print(f"\n  LLM grader is {lat_ratio:.1f}x slower per chunk than cosine filter")
print(f"\n  Key tradeoffs:")
fpr_gap = ma["false_positive_rate"] - mb["false_positive_rate"]
if fpr_gap > 0:
    print(f"    LLM grader reduces false positives by {fpr_gap:.4f} ({fpr_gap/ma['false_positive_rate']*100:.1f}%)")
else:
    print(f"    Cosine filter matched or beat LLM grader on false positive rate")
print(f"    Cosine filter grading overhead : ~{ma['grade_lat_per_chunk_ms']:.3f} ms/chunk (near-instant)")
print(f"    LLM grader overhead            : ~{mb['grade_lat_per_chunk_ms']:.1f} ms/chunk (network + inference)")
print(f"    Cosine risk : embedding-similar but topically irrelevant chunks may pass")
print(f"    LLM risk    : high latency & cost; inconsistent 1-5 ratings under paraphrase")
print("=" * 76 + "\n")

# ─────────────────────────────────────────────────────────────
# 10. Save outputs
# ─────────────────────────────────────────────────────────────
step6_out = {
    "config": {
        "llm_model":        HF_MODEL,
        "cosine_threshold": COSINE_THRESHOLD,
        "min_pass_a":       MIN_PASS_A,
        "llm_pass_score":   LLM_PASS_SCORE,
        "llm_retry_avg":    LLM_RETRY_AVG,
        "max_retries":      MAX_RETRIES,
        "top_k":            TOP_K,
    },
    "metrics": {
        "method_a_cosine": ma,
        "method_b_llm":    mb,
        "llm_speed_ratio": lat_ratio,
    },
    "per_query_a": results_a,
    "per_query_b": results_b,
}
with open("step6_results.json", "w") as f:
    json.dump(step6_out, f, indent=2)
print("[Step 6] Results saved -> step6_results.json")

# Append to shared CSV
csv_row = {
    "step":                    6,
    "cosine_fpr":              ma["false_positive_rate"],
    "cosine_faithfulness":     ma["faithfulness"],
    "cosine_retry_rate_pct":   ma["re_retrieval_rate_pct"],
    "cosine_grade_lat_ms":     ma["grade_lat_per_chunk_ms"],
    "llm_fpr":                 mb["false_positive_rate"],
    "llm_faithfulness":        mb["faithfulness"],
    "llm_retry_rate_pct":      mb["re_retrieval_rate_pct"],
    "llm_grade_lat_ms":        mb["grade_lat_per_chunk_ms"],
    "llm_speed_ratio":         lat_ratio,
}
csv_path = "results_q6.csv"
write_header = not os.path.exists(csv_path)
with open(csv_path, "a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=csv_row.keys())
    if write_header:
        writer.writeheader()
    writer.writerow(csv_row)
print(f"[Step 6] Appended to   -> {csv_path}")
print("\n[DONE] Step 6 complete.")
print("       Files produced:")
print("         step6_results.json")
print("       Next -> python step7_<next_step>.py")