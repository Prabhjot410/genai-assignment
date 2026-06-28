"""
Step 7 — Answer Generation
  Method A: Context stuffing — all top-5 chunks in one prompt, one LLM call
  Method B: Map-reduce synthesis — per-chunk fact extraction (N calls) + final synthesis (1 call)

LLM backend : HuggingFace Inference API  (mistralai/Mistral-7B-Instruct-v0.2)
Retrieval   : re-uses Step 6 Method A (cosine-filtered chunks) via direct FAISS + threshold

Metrics  (same 20 queries):
  • ROUGE-L vs reference answers
  • Hallucination rate  (facts not grounded in any retrieved chunk — auto-flagged heuristic)
  • Answer length       (words)
  • Total LLM calls     per query
  • End-to-end time     (seconds)

Decision rule: if Method A hallucination rate > 20% → recommend Method B as default.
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

TOP_K            = 5      # chunks fed to generator
COSINE_THRESHOLD = 0.60   # inherit Step 6 Method A filter
MAX_ANS_TOK      = 300    # max tokens for final answer
MAX_FACT_TOK     = 150    # max tokens per map (fact extraction) call
CHUNK_CHAR_LIMIT = 800    # truncate each chunk before sending to LLM

# ─────────────────────────────────────────────────────────────
# 1. Load index + metadata
# ─────────────────────────────────────────────────────────────
print("[Step 7] Loading index and metadata ...")
index = faiss.read_index("index_b.faiss")

with open("meta_b.json") as f:
    meta = json.load(f)

chunk_ids = [f"{m['doc_id']}_{m['chunk_index']}" for m in meta]
texts     = [m["text"] for m in meta]
cid2text  = dict(zip(chunk_ids, texts))
print(f"  {len(chunk_ids):,} chunks loaded.")

# ─────────────────────────────────────────────────────────────
# 2. Embedding model
# ─────────────────────────────────────────────────────────────
print("[Step 7] Loading BGE-base embedding model ...")
embedder = SentenceTransformer("BAAI/bge-base-en-v1.5")

# ─────────────────────────────────────────────────────────────
# 3. Test queries + reference answers
#    Fill 'reference' with a short gold-standard answer for each query.
#    ROUGE-L is computed against this string.
# ─────────────────────────────────────────────────────────────
TEST_QUERIES = load_test_queries()   # same 20 queries (+ reference answers) as Steps 4-6

# ─────────────────────────────────────────────────────────────
# 4. LLM helper
# ─────────────────────────────────────────────────────────────
def llm_call(prompt: str, max_new_tokens: int) -> str:
    """Local Ollama call (mistral:7b)."""
    return ollama_generate(prompt, max_new_tokens=max_new_tokens, temperature=0.2)

# ─────────────────────────────────────────────────────────────
# 5. Retrieval helper  (Step 6 Method A: cosine-filtered)
# ─────────────────────────────────────────────────────────────
def retrieve_graded_chunks(query: str, top_k: int = TOP_K) -> list[str]:
    """Return chunk texts that pass the cosine threshold (Step 6 Method A logic)."""
    vec = embedder.encode([query], normalize_embeddings=True).astype("float32")
    scores, idxs = index.search(vec, top_k)
    passed = [chunk_ids[i] for j, i in enumerate(idxs[0])
              if i >= 0 and float(scores[0][j]) >= COSINE_THRESHOLD]
    # fallback: if nothing passes, use top-1
    if not passed:
        passed = [chunk_ids[idxs[0][0]]] if idxs[0][0] >= 0 else []
    return [cid2text.get(c, "")[:CHUNK_CHAR_LIMIT] for c in passed]

# ─────────────────────────────────────────────────────────────
# 6A. Method A — Context stuffing
# ─────────────────────────────────────────────────────────────
STUFF_PROMPT = (
    "[INST] Answer the question using ONLY the context provided below. "
    "Do not add information not present in the context. "
    "Be concise (2-4 sentences).\n\n"
    "Context:\n{context}\n\n"
    "Question: {query}\n\n"
    "Answer: [/INST]"
)

def method_a_generate(query: str, chunks: list[str]) -> tuple[str, int]:
    """One LLM call with all chunks concatenated. Returns (answer, llm_calls)."""
    context = "\n\n---\n\n".join(chunks)
    prompt  = STUFF_PROMPT.format(context=context, query=query)
    answer  = llm_call(prompt, MAX_ANS_TOK)
    return answer, 1

# ─────────────────────────────────────────────────────────────
# 6B. Method B — Map-reduce synthesis
# ─────────────────────────────────────────────────────────────
MAP_PROMPT = (
    "[INST] Extract the key facts relevant to the question from the passage below. "
    "Be brief — bullet points only, no preamble.\n\n"
    "Question: {query}\n\n"
    "Passage: {chunk}\n\n"
    "Relevant facts: [/INST]"
)

REDUCE_PROMPT = (
    "[INST] Synthesize a concise answer (2-4 sentences) to the question below "
    "using ONLY the extracted facts provided. Do not add outside knowledge.\n\n"
    "Question: {query}\n\n"
    "Extracted facts:\n{facts}\n\n"
    "Answer: [/INST]"
)

def method_b_generate(query: str, chunks: list[str]) -> tuple[str, int]:
    """
    Map: extract facts from each chunk (N calls).
    Reduce: synthesize final answer (1 call).
    Returns (answer, llm_calls).
    """
    llm_calls = 0
    extracted = []
    for chunk in chunks:
        prompt = MAP_PROMPT.format(query=query, chunk=chunk)
        facts  = llm_call(prompt, MAX_FACT_TOK)
        llm_calls += 1
        if facts:
            extracted.append(facts)

    combined_facts = "\n\n".join(extracted) if extracted else "No relevant facts found."
    reduce_prompt  = REDUCE_PROMPT.format(query=query, facts=combined_facts)
    answer = llm_call(reduce_prompt, MAX_ANS_TOK)
    llm_calls += 1

    return answer, llm_calls

# ─────────────────────────────────────────────────────────────
# 7. Metrics
# ─────────────────────────────────────────────────────────────
def rouge_l(hypothesis: str, reference: str) -> float:
    """
    Sentence-level ROUGE-L (LCS-based F1).
    Pure Python — no external rouge library needed.
    """
    def lcs_len(a: list, b: list) -> int:
        m, n = len(a), len(b)
        dp = [[0] * (n + 1) for _ in range(2)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if a[i-1] == b[j-1]:
                    dp[i % 2][j] = dp[(i-1) % 2][j-1] + 1
                else:
                    dp[i % 2][j] = max(dp[(i-1) % 2][j], dp[i % 2][j-1])
        return dp[m % 2][n]

    hyp_tok = hypothesis.lower().split()
    ref_tok = reference.lower().split()
    if not hyp_tok or not ref_tok:
        return 0.0
    lcs = lcs_len(hyp_tok, ref_tok)
    precision = lcs / len(hyp_tok)
    recall    = lcs / len(ref_tok)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def hallucination_rate(answer: str, chunks: list[str]) -> float:
    """
    Heuristic: split answer into sentences; for each sentence check if
    any 4-gram appears in the retrieved chunks. Sentences with zero
    4-gram overlap are flagged as potentially hallucinated.
    Returns fraction of sentences flagged (0.0 = no hallucination).
    """
    def ngrams(text: str, n: int) -> set:
        tokens = text.lower().split()
        return {tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)}

    corpus_4grams: set = set()
    for chunk in chunks:
        corpus_4grams |= ngrams(chunk, 4)

    sentences = [s.strip() for s in re.split(r'[.!?]', answer) if len(s.strip().split()) >= 5]
    if not sentences:
        return 0.0

    flagged = sum(1 for s in sentences if not ngrams(s, 4) & corpus_4grams)
    return flagged / len(sentences)


def word_count(text: str) -> int:
    return len(text.split())

# ─────────────────────────────────────────────────────────────
# 8. Evaluation loop
# ─────────────────────────────────────────────────────────────
print(f"\n[Step 7] Evaluating {len(TEST_QUERIES)} queries ...\n")
print(f"  LLM  : {HF_MODEL} (local Ollama)\n")

results_a, results_b = [], []

for idx, item in enumerate(TEST_QUERIES, 1):
    q         = item["query"]
    reference = item.get("reference", "")
    print(f"  [{idx:02d}/{len(TEST_QUERIES)}] {q[:70]}")

    # Shared retrieval (both methods use same graded chunks)
    chunks = retrieve_graded_chunks(q)

    # ── Method A: context stuffing ───────────────────────────
    t0 = time.perf_counter()
    try:
        ans_a, calls_a = method_a_generate(q, chunks)
        err_a = None
    except Exception as e:
        ans_a, calls_a, err_a = "", 1, str(e)
    time_a = time.perf_counter() - t0

    rl_a   = rouge_l(ans_a, reference) if reference else None
    hall_a = hallucination_rate(ans_a, chunks)
    wc_a   = word_count(ans_a)

    results_a.append({
        "query":            q,
        "method":           "ContextStuffing",
        "answer":           ans_a,
        "reference":        reference,
        "rouge_l":          rl_a,
        "hallucination_rate": hall_a,
        "word_count":       wc_a,
        "llm_calls":        calls_a,
        "time_seconds":     time_a,
        "chunks_used":      len(chunks),
        "error":            err_a,
    })

    # ── Method B: map-reduce ─────────────────────────────────
    t0 = time.perf_counter()
    try:
        ans_b, calls_b = method_b_generate(q, chunks)
        err_b = None
    except Exception as e:
        ans_b, calls_b, err_b = "", len(chunks)+1, str(e)
    time_b = time.perf_counter() - t0

    rl_b   = rouge_l(ans_b, reference) if reference else None
    hall_b = hallucination_rate(ans_b, chunks)
    wc_b   = word_count(ans_b)

    results_b.append({
        "query":            q,
        "method":           "MapReduce",
        "answer":           ans_b,
        "reference":        reference,
        "rouge_l":          rl_b,
        "hallucination_rate": hall_b,
        "word_count":       wc_b,
        "llm_calls":        calls_b,
        "time_seconds":     time_b,
        "chunks_used":      len(chunks),
        "error":            err_b,
    })

    print(f"       Stuffing  ROUGE-L={rl_a:.3f}  hall={hall_a:.2f}  "
          f"words={wc_a}  calls={calls_a}  t={time_a:.1f}s")
    print(f"       MapReduce ROUGE-L={rl_b:.3f}  hall={hall_b:.2f}  "
          f"words={wc_b}  calls={calls_b}  t={time_b:.1f}s")

# ─────────────────────────────────────────────────────────────
# 9. Aggregate metrics
# ─────────────────────────────────────────────────────────────
def agg(rows, key):
    vals = [r[key] for r in rows
            if r.get("error") is None and isinstance(r.get(key), (int, float))]
    return float(np.mean(vals)) if vals else float("nan")

ma = {k: agg(results_a, k) for k in
      ["rouge_l", "hallucination_rate", "word_count", "llm_calls", "time_seconds"]}
mb = {k: agg(results_b, k) for k in
      ["rouge_l", "hallucination_rate", "word_count", "llm_calls", "time_seconds"]}

def delta_str(a, b):
    d = b - a
    pct = f"  ({d/a*100:+.1f}%)" if a else ""
    return f"{d:+.4f}{pct}"

# ─────────────────────────────────────────────────────────────
# 10. Print comparison table
# ─────────────────────────────────────────────────────────────
call_ratio = mb["llm_calls"] / ma["llm_calls"] if ma["llm_calls"] else float("nan")

print("\n" + "=" * 76)
print("  STEP 7 — ANSWER GENERATION COMPARISON")
print("=" * 76)
print(f"  {'Metric':<30}  {'Method A (Stuffing)':>19}  {'Method B (MapReduce)':>20}  {'Δ (B−A)':>16}")
print("  " + "-" * 72)

ROWS = [
    ("ROUGE-L",                "rouge_l"),
    ("Hallucination rate",     "hallucination_rate"),
    ("Avg answer length (words)", "word_count"),
    ("LLM calls / query",      "llm_calls"),
    ("End-to-end time (s)",    "time_seconds"),
]
for label, key in ROWS:
    print(f"  {label:<30}  {ma[key]:>19.4f}  {mb[key]:>20.4f}  {delta_str(ma[key], mb[key]):>16}")

hall_a_pct = ma["hallucination_rate"] * 100
print(f"\n  LLM call ratio (MapReduce / Stuffing): {call_ratio:.1f}x")
print(f"\n  Decision rule: hallucination rate > 20% → recommend MapReduce")
print(f"    Method A hallucination rate: {hall_a_pct:.1f}%  "
      f"→  {'⚠  RECOMMEND METHOD B' if hall_a_pct > 20 else '✓  Method A is acceptable'}")

print(f"\n  Key tradeoffs:")
print(f"    Context stuffing : {ma['llm_calls']:.0f} LLM call/query  "
      f"| fast ({ma['time_seconds']:.1f}s avg) | risk: over-long context dilutes signal")
print(f"    Map-reduce       : {mb['llm_calls']:.0f} LLM calls/query "
      f"| slower ({mb['time_seconds']:.1f}s avg) | risk: fact extraction may miss implicit info")
print(f"    ROUGE-L gap      : {mb['rouge_l']-ma['rouge_l']:+.4f}  "
      f"(positive = MapReduce produces more reference-aligned answers)")
print("=" * 76 + "\n")

# ─────────────────────────────────────────────────────────────
# 11. Save outputs
# ─────────────────────────────────────────────────────────────
step7_out = {
    "config": {
        "llm_model":        HF_MODEL,
        "top_k":            TOP_K,
        "cosine_threshold": COSINE_THRESHOLD,
        "max_ans_tokens":   MAX_ANS_TOK,
        "max_fact_tokens":  MAX_FACT_TOK,
    },
    "metrics": {
        "method_a_stuffing":  ma,
        "method_b_mapreduce": mb,
        "llm_call_ratio":     call_ratio,
        "recommend_mapreduce": hall_a_pct > 20,
    },
    "per_query_a": results_a,
    "per_query_b": results_b,
}
with open("step7_results.json", "w") as f:
    json.dump(step7_out, f, indent=2)
print("[Step 7] Results saved -> step7_results.json")

csv_row = {
    "step":                    7,
    "stuffing_rouge_l":        ma["rouge_l"],
    "stuffing_hallucination":  ma["hallucination_rate"],
    "stuffing_word_count":     ma["word_count"],
    "stuffing_llm_calls":      ma["llm_calls"],
    "stuffing_time_s":         ma["time_seconds"],
    "mapreduce_rouge_l":       mb["rouge_l"],
    "mapreduce_hallucination": mb["hallucination_rate"],
    "mapreduce_word_count":    mb["word_count"],
    "mapreduce_llm_calls":     mb["llm_calls"],
    "mapreduce_time_s":        mb["time_seconds"],
    "llm_call_ratio":          call_ratio,
    "recommend_mapreduce":     hall_a_pct > 20,
}
csv_path = "results_q7.csv"
write_header = not os.path.exists(csv_path)
with open(csv_path, "a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=csv_row.keys())
    if write_header:
        writer.writeheader()
    writer.writerow(csv_row)
print(f"[Step 7] Appended to   -> {csv_path}")
print("\n[DONE] Step 7 complete.")
print("       Files produced:")
print("         step7_results.json")
print("       Next -> python step8_<next_step>.py")