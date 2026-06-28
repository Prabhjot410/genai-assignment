"""
Step 5 — Query Rewriting Agent
  Method A: HyDE  — embed a *hypothetical* answer passage instead of the raw query
  Method B: Multi-query decomposition — split query into 2-3 sub-questions,
            retrieve for each, merge via score averaging

LLM backend : HuggingFace Inference API  (mistralai/Mistral-7B-Instruct-v0.2)
              Set  HF_TOKEN  env-var for authenticated (higher rate-limit) access.
Retrieval   : FAISS index_b (BGE-base 768-dim, HNSWFlat) — best quality from Step 4
Embedding   : BAAI/bge-base-en-v1.5  (same as Step 4 Method B)

Metrics vs Step 4 baseline (dense-only on same index):
  • Recall@5
  • Answer completeness  (manual 1-5 rating slot — auto-filled as None; fill after review)
  • LLM calls per query  (cost proxy)
  • End-to-end latency   (ms)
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

TOP_K       = 5      # final chunks returned per query
TOP_K_SUB   = 3      # chunks per sub-query in Method B
MAX_NEW_TOK = 256    # max tokens for LLM generation

STEP4_BASELINE_RECALL5 = None   # set to your Step 4 Method B Recall@5 value, e.g. 0.72

# ─────────────────────────────────────────────────────────────
# 1. Load FAISS index + metadata  (BGE-base from Step 3/4)
# ─────────────────────────────────────────────────────────────
print("[Step 5] Loading index and metadata ...")
index = faiss.read_index("index_b.faiss")

with open("meta_b.json") as f:
    meta = json.load(f)

texts     = [m["text"]  for m in meta]
chunk_ids = [f"{m['doc_id']}_{m['chunk_index']}" for m in meta]
cid2text  = dict(zip(chunk_ids, texts))

print(f"  {len(chunk_ids):,} chunks loaded.")

# ─────────────────────────────────────────────────────────────
# 2. Load embedding model
# ─────────────────────────────────────────────────────────────
print("[Step 5] Loading BGE-base embedding model ...")
embedder = SentenceTransformer("BAAI/bge-base-en-v1.5")

# ─────────────────────────────────────────────────────────────
# 3. Same 20 test queries as Step 4
#    (copy your filled TEST_QUERIES from step4_retrieve.py here)
# ─────────────────────────────────────────────────────────────
TEST_QUERIES = load_test_queries()   # same 20 queries as Step 4 (test_queries.json)

# ─────────────────────────────────────────────────────────────
# 4. LLM helper  (HuggingFace Inference API)
# ─────────────────────────────────────────────────────────────
_llm_call_count = 0   # global counter reset per query inside eval loop

def llm_generate(prompt: str, max_new_tokens: int = MAX_NEW_TOK) -> str:
    """Call local Ollama (mistral:7b); return generated text string."""
    global _llm_call_count
    _llm_call_count += 1
    return ollama_generate(prompt, max_new_tokens=max_new_tokens, temperature=0.2)

# ─────────────────────────────────────────────────────────────
# 5. Retrieval helpers
# ─────────────────────────────────────────────────────────────
def embed_and_search(text: str, top_k: int) -> list[tuple[str, float]]:
    """Embed text, search FAISS, return [(chunk_id, score), ...]."""
    vec = embedder.encode([text], normalize_embeddings=True).astype("float32")
    scores, idxs = index.search(vec, top_k)
    return [(chunk_ids[i], float(scores[0][j]))
            for j, i in enumerate(idxs[0]) if i >= 0]

def recall_at_k(retrieved: list, relevant: set, k: int) -> float:
    return len(set(retrieved[:k]) & relevant) / len(relevant) if relevant else 0.0

# ─────────────────────────────────────────────────────────────
# 6A. Method A — HyDE
# ─────────────────────────────────────────────────────────────
HYDE_PROMPT = (
    "[INST] Write a short technical passage (3-5 sentences) that directly answers "
    "the following question. Do NOT include the question itself.\n\n"
    "Question: {query}\n\n"
    "Passage: [/INST]"
)

def hyde_retrieve(query: str, top_k: int = TOP_K) -> tuple[list[str], int]:
    """
    1. Generate a hypothetical answer passage with the LLM.
    2. Embed the passage.
    3. Retrieve top_k chunks.
    Returns (ranked_chunk_ids, llm_calls_used).
    """
    global _llm_call_count
    _llm_call_count = 0

    prompt   = HYDE_PROMPT.format(query=query)
    hyp_text = llm_generate(prompt)

    hits = embed_and_search(hyp_text, top_k)
    ranked = [cid for cid, _ in hits]
    return ranked, _llm_call_count

# ─────────────────────────────────────────────────────────────
# 6B. Method B — Multi-query decomposition
# ─────────────────────────────────────────────────────────────
DECOMPOSE_PROMPT = (
    "[INST] Break the following question into exactly 2 or 3 simpler, "
    "self-contained sub-questions. Output ONLY a numbered list, one per line, "
    "no preamble.\n\n"
    "Question: {query}\n\n"
    "Sub-questions: [/INST]"
)

def parse_subqueries(raw: str) -> list[str]:
    """Extract numbered lines from LLM output."""
    lines = [re.sub(r"^\s*\d+[\.\)]\s*", "", l).strip()
             for l in raw.splitlines() if re.match(r"^\s*\d+", l)]
    return [l for l in lines if l][:3]   # cap at 3

def multiquery_retrieve(query: str, top_k: int = TOP_K) -> tuple[list[str], int]:
    """
    1. Decompose query into 2-3 sub-questions.
    2. Retrieve top_k_sub chunks per sub-question.
    3. Merge by averaging scores across sub-queries; return top_k.
    Returns (ranked_chunk_ids, llm_calls_used).
    """
    global _llm_call_count
    _llm_call_count = 0

    prompt   = DECOMPOSE_PROMPT.format(query=query)
    raw      = llm_generate(prompt)
    subqs    = parse_subqueries(raw)

    if not subqs:          # fallback: treat original as only sub-query
        subqs = [query]

    # Retrieve for each sub-query; accumulate scores
    score_map: dict[str, list[float]] = {}
    for sq in subqs:
        hits = embed_and_search(sq, TOP_K_SUB)
        for cid, score in hits:
            score_map.setdefault(cid, []).append(score)

    # Average scores; break ties by number of sub-queries that returned the chunk
    averaged = {cid: (np.mean(scores), len(scores))
                for cid, scores in score_map.items()}
    ranked = sorted(averaged, key=lambda c: (averaged[c][0], averaged[c][1]), reverse=True)

    return ranked[:top_k], _llm_call_count

# ─────────────────────────────────────────────────────────────
# 7. Evaluation loop
# ─────────────────────────────────────────────────────────────
print(f"\n[Step 5] Evaluating {len(TEST_QUERIES)} queries ...\n")
print(f"  LLM : {HF_MODEL} (local Ollama)\n")

results_a, results_b = [], []

for idx, item in enumerate(TEST_QUERIES, 1):
    q       = item["query"]
    relevant = set(item["relevant"])
    print(f"  [{idx:02d}/{len(TEST_QUERIES)}] {q[:70]}")

    # ── Method A: HyDE ──────────────────────────────────────
    t0 = time.perf_counter()
    try:
        ret_a, llm_calls_a = hyde_retrieve(q)
        err_a = None
    except Exception as e:
        ret_a, llm_calls_a, err_a = [], 1, str(e)
    lat_a = (time.perf_counter() - t0) * 1000

    results_a.append({
        "query":              q,
        "method":             "HyDE",
        "retrieved":          ret_a,
        "relevant":           list(relevant),
        "recall@5":           recall_at_k(ret_a, relevant, 5),
        "llm_calls":          llm_calls_a,
        "latency_ms":         lat_a,
        "completeness_1to5":  None,   # fill manually after reviewing retrieved chunks
        "error":              err_a,
    })

    # ── Method B: Multi-query ────────────────────────────────
    t0 = time.perf_counter()
    try:
        ret_b, llm_calls_b = multiquery_retrieve(q)
        err_b = None
    except Exception as e:
        ret_b, llm_calls_b, err_b = [], 1, str(e)
    lat_b = (time.perf_counter() - t0) * 1000

    results_b.append({
        "query":              q,
        "method":             "MultiQuery",
        "retrieved":          ret_b,
        "relevant":           list(relevant),
        "recall@5":           recall_at_k(ret_b, relevant, 5),
        "llm_calls":          llm_calls_b,
        "latency_ms":         lat_b,
        "completeness_1to5":  None,
        "error":              err_b,
    })

    print(f"       HyDE      Recall@5={results_a[-1]['recall@5']:.2f}  "
          f"LLM calls={llm_calls_a}  lat={lat_a:.0f}ms")
    print(f"       MultiQuery Recall@5={results_b[-1]['recall@5']:.2f}  "
          f"LLM calls={llm_calls_b}  lat={lat_b:.0f}ms")

# ─────────────────────────────────────────────────────────────
# 8. Aggregate & print comparison table
# ─────────────────────────────────────────────────────────────
def agg(rows, key):
    vals = [r[key] for r in rows if r[key] is not None and r["error"] is None]
    return np.mean(vals) if vals else float("nan")

ma = {
    "recall@5":    agg(results_a, "recall@5"),
    "llm_calls":   agg(results_a, "llm_calls"),
    "latency_ms":  agg(results_a, "latency_ms"),
}
mb = {
    "recall@5":    agg(results_b, "recall@5"),
    "llm_calls":   agg(results_b, "llm_calls"),
    "latency_ms":  agg(results_b, "latency_ms"),
}

def delta(a, b, pct=True):
    d = b - a
    s = f"{d:+.4f}"
    if pct and a:
        s += f"  ({d/a*100:+.1f}%)"
    return s

baseline_str = f"{STEP4_BASELINE_RECALL5:.4f}" if STEP4_BASELINE_RECALL5 else "N/A (set STEP4_BASELINE_RECALL5)"

print("\n" + "=" * 76)
print("  STEP 5 — QUERY REWRITING AGENT COMPARISON")
print("=" * 76)
print(f"  Step 4 Recall@5 baseline: {baseline_str}")
print(f"  {'Metric':<28}  {'Method A (HyDE)':>16}  {'Method B (MultiQ)':>18}  {'Δ (B−A)':>18}")
print("  " + "-" * 72)

ROWS = [
    ("Recall@5",            "recall@5"),
    ("Avg LLM calls/query", "llm_calls"),
    ("Avg latency (ms)",    "latency_ms"),
]
for label, key in ROWS:
    print(f"  {label:<28}  {ma[key]:>16.4f}  {mb[key]:>18.4f}  {delta(ma[key], mb[key]):>18}")

# Deltas vs Step 4 baseline
if STEP4_BASELINE_RECALL5:
    da = ma["recall@5"] - STEP4_BASELINE_RECALL5
    db = mb["recall@5"] - STEP4_BASELINE_RECALL5
    print(f"\n  Recall@5 vs Step 4 baseline:")
    print(f"    HyDE       {da:+.4f}  ({da/STEP4_BASELINE_RECALL5*100:+.1f}%)")
    print(f"    MultiQuery {db:+.4f}  ({db/STEP4_BASELINE_RECALL5*100:+.1f}%)")

r5_gap = mb["recall@5"] - ma["recall@5"]
call_ratio = mb["llm_calls"] / ma["llm_calls"] if ma["llm_calls"] else float("nan")
print(f"\n  Recall@5 gap (MultiQ − HyDE) : {r5_gap:+.4f}")
print(f"  LLM call ratio (MultiQ / HyDE): {call_ratio:.1f}x")
print(f"\n  Tradeoff summary:")
if r5_gap > 0:
    print(f"    Multi-query improves Recall@5 by {r5_gap:.4f} at {call_ratio:.1f}x the LLM cost.")
else:
    print(f"    HyDE matches or beats Multi-query on Recall@5 with fewer LLM calls.")
print(f"    HyDE risk: hallucinated passage direction may mislead retrieval.")
print(f"    Multi-query risk: sub-question drift; higher latency & token cost.")
print("=" * 76 + "\n")

# ─────────────────────────────────────────────────────────────
# 9. Manual completeness rating reminder
# ─────────────────────────────────────────────────────────────
print("  ── Manual rating reminder ─────────────────────────────────────────────")
print("  Open step5_results.json, review each 'retrieved' list, and fill in")
print("  'completeness_1to5' (1=poor, 5=fully answers the query) for both methods.")
print("  Re-run aggregation or compute average manually after filling scores.")
print("  ───────────────────────────────────────────────────────────────────────\n")

# ─────────────────────────────────────────────────────────────
# 10. Save outputs
# ─────────────────────────────────────────────────────────────
step5_out = {
    "config": {
        "llm_model":   HF_MODEL,
        "top_k":       TOP_K,
        "top_k_sub":   TOP_K_SUB,
        "max_new_tok": MAX_NEW_TOK,
    },
    "metrics": {"method_a_hyde": ma, "method_b_multiquery": mb},
    "per_query_a": results_a,
    "per_query_b": results_b,
}
with open("step5_results.json", "w") as f:
    json.dump(step5_out, f, indent=2)
print("[Step 5] Results saved -> step5_results.json")

# Append to shared CSV
csv_row = {
    "step": 5,
    "hyde_recall5":        ma["recall@5"],
    "hyde_llm_calls":      ma["llm_calls"],
    "hyde_latency_ms":     ma["latency_ms"],
    "multiquery_recall5":  mb["recall@5"],
    "multiquery_llm_calls": mb["llm_calls"],
    "multiquery_latency_ms": mb["latency_ms"],
    "recall5_gap_bma":     r5_gap,
    "llm_call_ratio":      call_ratio,
}
csv_path = "results_q5.csv"
write_header = not os.path.exists(csv_path)
with open(csv_path, "a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=csv_row.keys())
    if write_header:
        writer.writeheader()
    writer.writerow(csv_row)
print(f"[Step 5] Appended to   -> {csv_path}")
print("\n[DONE] Step 5 complete.")
print("       Files produced:")
print("         step5_results.json")
print("       Next -> python step6_<next_step>.py")