"""
Step 8 — D4 Ablation: remove the grading agent (Step 6) and re-run Step 7.

Step 7 retrieves chunks through the Step-6 cosine-threshold grading filter.
Here we retrieve RAW top-5 chunks (NO grading, no threshold, no retry), re-run
both generation methods, and report how hallucination rate and ROUGE-L change
versus the graded run (step7_results.json).

LLM: local Ollama (mistral:7b) via rag_common.
"""
import json, time
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rag_common import load_test_queries, ollama_generate

TOP_K            = 5
MAX_ANS_TOK      = 300
MAX_FACT_TOK     = 150
CHUNK_CHAR_LIMIT = 800

# ── Load index + metadata (same as step 7) ──────────────────────────────────
print("[Step 8] Loading index and metadata ...")
index = faiss.read_index("index_b.faiss")
meta  = json.load(open("meta_b.json"))
chunk_ids = [f"{m['doc_id']}_{m['chunk_index']}" for m in meta]
cid2text  = dict(zip(chunk_ids, (m["text"] for m in meta)))
print(f"  {len(chunk_ids):,} chunks loaded.")

print("[Step 8] Loading BGE-base embedding model ...")
embedder = SentenceTransformer("BAAI/bge-base-en-v1.5")

TEST_QUERIES = load_test_queries()

# ── RAW retrieval — NO grading filter (this is the ablation) ─────────────────
def retrieve_raw_chunks(query: str, top_k: int = TOP_K) -> list:
    """Plain top-k dense retrieval — no cosine threshold, no grading."""
    vec = embedder.encode([query], normalize_embeddings=True).astype("float32")
    _, idxs = index.search(vec, top_k)
    return [cid2text.get(chunk_ids[i], "")[:CHUNK_CHAR_LIMIT]
            for i in idxs[0] if i >= 0]

# ── Generation methods (identical prompts to step 7) ─────────────────────────
STUFF_PROMPT = (
    "[INST] Answer the question using ONLY the context provided below. "
    "Do not add information not present in the context. Be concise (2-4 sentences).\n\n"
    "Context:\n{context}\n\nQuestion: {query}\n\nAnswer: [/INST]"
)
MAP_PROMPT = (
    "[INST] Extract the key facts relevant to the question from the passage below. "
    "Be brief — bullet points only, no preamble.\n\n"
    "Question: {query}\n\nPassage: {chunk}\n\nRelevant facts: [/INST]"
)
REDUCE_PROMPT = (
    "[INST] Synthesize a concise answer (2-4 sentences) to the question below "
    "using ONLY the extracted facts provided. Do not add outside knowledge.\n\n"
    "Question: {query}\n\nExtracted facts:\n{facts}\n\nAnswer: [/INST]"
)

def gen_stuffing(query, chunks):
    ctx = "\n\n---\n\n".join(chunks)
    return ollama_generate(STUFF_PROMPT.format(context=ctx, query=query), MAX_ANS_TOK), 1

def gen_mapreduce(query, chunks):
    calls, facts = 0, []
    for ch in chunks:
        facts.append(ollama_generate(MAP_PROMPT.format(query=query, chunk=ch), MAX_FACT_TOK))
        calls += 1
    combined = "\n\n".join(f for f in facts if f) or "No relevant facts found."
    ans = ollama_generate(REDUCE_PROMPT.format(query=query, facts=combined), MAX_ANS_TOK)
    return ans, calls + 1

# ── Metrics (same as step 7) ─────────────────────────────────────────────────
def rouge_l(hyp, ref):
    def lcs(a, b):
        m, n = len(a), len(b)
        dp = [[0]*(n+1) for _ in range(2)]
        for i in range(1, m+1):
            for j in range(1, n+1):
                dp[i % 2][j] = dp[(i-1) % 2][j-1]+1 if a[i-1] == b[j-1] \
                    else max(dp[(i-1) % 2][j], dp[i % 2][j-1])
        return dp[m % 2][n]
    h, r = hyp.lower().split(), ref.lower().split()
    if not h or not r:
        return 0.0
    l = lcs(h, r)
    p, rec = l/len(h), l/len(r)
    return 0.0 if p+rec == 0 else 2*p*rec/(p+rec)

def hallucination_rate(answer, chunks):
    import re
    def ngrams(t, n):
        toks = t.lower().split()
        return {tuple(toks[i:i+n]) for i in range(len(toks)-n+1)}
    corpus = set()
    for c in chunks:
        corpus |= ngrams(c, 4)
    sents = [s.strip() for s in re.split(r'[.!?]', answer) if len(s.strip().split()) >= 5]
    if not sents:
        return 0.0
    return sum(1 for s in sents if not ngrams(s, 4) & corpus) / len(sents)

# ── Run ablation ─────────────────────────────────────────────────────────────
print(f"\n[Step 8] Ablation (NO grading) over {len(TEST_QUERIES)} queries ...\n")
res_a, res_b = [], []
for i, item in enumerate(TEST_QUERIES, 1):
    q, ref = item["query"], item.get("reference", "")
    print(f"  [{i:02d}/{len(TEST_QUERIES)}] {q[:64]}")
    chunks = retrieve_raw_chunks(q)

    ans_a, _ = gen_stuffing(q, chunks)
    res_a.append({"rouge_l": rouge_l(ans_a, ref) if ref else None,
                  "hallucination_rate": hallucination_rate(ans_a, chunks)})

    ans_b, _ = gen_mapreduce(q, chunks)
    res_b.append({"rouge_l": rouge_l(ans_b, ref) if ref else None,
                  "hallucination_rate": hallucination_rate(ans_b, chunks)})

def agg(rows, k):
    vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
    return float(np.mean(vals)) if vals else float("nan")

ablation = {
    "method_a_stuffing":  {"rouge_l": agg(res_a, "rouge_l"),
                           "hallucination_rate": agg(res_a, "hallucination_rate")},
    "method_b_mapreduce": {"rouge_l": agg(res_b, "rouge_l"),
                           "hallucination_rate": agg(res_b, "hallucination_rate")},
}

# ── Compare vs graded run (step7_results.json) ───────────────────────────────
graded = json.load(open("step7_results.json"))["metrics"]
g_a, g_b = graded["method_a_stuffing"], graded["method_b_mapreduce"]

print("\n" + "=" * 78)
print("  STEP 8 — D4 ABLATION: GRADING (Step 6) vs NO GRADING")
print("=" * 78)
print(f"  {'Method / Metric':<34}{'With grading':>14}{'No grading':>14}{'Δ (no−with)':>16}")
print("  " + "-" * 74)
def row(label, g, n):
    print(f"  {label:<34}{g:>14.4f}{n:>14.4f}{n-g:>+16.4f}")
row("A Stuffing  ROUGE-L",        g_a["rouge_l"],            ablation["method_a_stuffing"]["rouge_l"])
row("A Stuffing  Hallucination",  g_a["hallucination_rate"], ablation["method_a_stuffing"]["hallucination_rate"])
row("B MapReduce ROUGE-L",        g_b["rouge_l"],            ablation["method_b_mapreduce"]["rouge_l"])
row("B MapReduce Hallucination",  g_b["hallucination_rate"], ablation["method_b_mapreduce"]["hallucination_rate"])
print("=" * 78)
print("  Interpretation: positive Δ on hallucination = removing grading made it WORSE;")
print("                  negative Δ on ROUGE-L      = removing grading reduced quality.")
print("=" * 78 + "\n")

out = {"ablation_no_grading": ablation,
       "graded_baseline": {"method_a_stuffing": g_a, "method_b_mapreduce": g_b}}
json.dump(out, open("step8_results.json", "w"), indent=2)
print("[Step 8] Results saved -> step8_results.json")
print("[DONE] Step 8 (D4 ablation) complete.")
