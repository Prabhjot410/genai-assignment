# Question 1 — Written Analysis (D5)

**Dataset (D1).** We used **Backup 1 — arXiv cs.AI/cs.LG** (Kaggle snapshot): **500 documents**
(title + abstract), average **141.6 tokens**, vocabulary **7,252** after cleaning
(HTML/LaTeX/citations/references stripped). All seven steps run on this same corpus.

**Step 2 — Chunking.** Fixed-size (A) produced 500 uniform chunks (avg 141.9 tokens,
std 53.5); semantic boundary (B) produced 3,322 small chunks (avg 21.4 tokens, std 11.6).
Intra-chunk coherence was **0.43 (A) vs 0.99 (B)** — semantic chunking is dramatically more
coherent because it cuts exactly where topic shifts, whereas fixed windows split mid-thought.
The caveat: B's chunks are very short, so each carries less standalone context. **Winner: B**
on the assignment metric, with the note that tiny chunks shift more burden onto retrieval.

**Step 3 — Embedding & index.** MiniLM-L6/FlatIP (A) is lighter and faster to build:
0.82 s/100 chunks, 5.6 MB index. BGE-base/HNSW (B) costs 5.4 s/100 chunks and 12.2 MB but
gives slightly faster queries (0.32 ms vs 0.43 ms) and richer 768-d semantics. A wins on
build cost; **B is the better quality investment**, which Step 4 confirms.

**Step 4 — Retrieval.** Hybrid BM25+dense with RRF (B) beat dense-only (A) on every quality
metric: **Recall@5 0.725 vs 0.675 (+7.4%)**, Recall@3 0.60 vs 0.55, Precision@5 0.29 vs 0.27.
MRR was essentially tied (0.864 vs 0.867). The cost is latency: **33.4 ms vs 7.0 ms** (~5×),
since B runs BM25 plus dense and fuses. **Winner: B** — the recall gain is exactly the
keyword-recovery benefit RRF is meant to provide, and 33 ms is still cheap.

**Step 5 — Query rewriting.** HyDE (A) and multi-query (B) tied on Recall@5 (0.60) with one
LLM call each, but **multi-query was far faster (4.8 s vs 11.7 s)** because HyDE decodes a full
hypothetical passage while decomposition emits short sub-questions. **Winner: B** on latency
at equal quality.

**Step 6 — Grading.** The cosine-threshold filter (A) gave **higher faithfulness (0.77 vs
0.44)** and lower false-positive rate (0.23 vs 0.56) at near-zero cost (~0.0002 ms/chunk),
while the LLM grader (B) was ~1000× slower (~1019 ms/chunk). This *contradicts* the
assignment's expected "LLM grader is more precise" outcome: with a small 7B model, short
truncated passages, and a coarse 1–5 scale, the grader was noisy and over-admitted chunks.
A also triggered far more retries (95% vs 10%), i.e. it is appropriately strict.
**Winner: A** here — near-instant and more faithful in practice.

**Step 7 — Generation.** Context stuffing (A) scored **ROUGE-L 0.235 vs 0.208** with 1 call
in 11.7 s; map-reduce (B) needed 2.1 calls and 27.1 s for slightly lower ROUGE. Both showed
high n-gram "hallucination" (0.77 / 0.73), but that metric penalises any paraphrase whose
4-grams are absent from the chunks, so it overstates true hallucination. The assignment's
decision rule (A hallucination > 20% → recommend B) fires, yet B is barely lower while costing
2× the calls and losing ROUGE. **Winner: A** on quality+cost, with the heuristic caveat noted.

**Ablation (D4).** Removing the Step-6 grading filter and re-running Step 7 over raw top-5
chunks gave a surprising result. For context stuffing (A), dropping grading *improved* both
metrics: **ROUGE-L 0.235 → 0.244 and hallucination 0.77 → 0.13**. For map-reduce (B), it cut
ROUGE-L (0.208 → 0.151) and lowered hallucination (0.73 → 0.59). The hallucination drop is
largely an artifact: the cosine grader is so strict (95% retry rate) that it often falls back
to a single chunk, shrinking the 4-gram grounding corpus the metric checks against — so
grading *inflates* measured hallucination by starving the generator of context. On this corpus
the grading agent did **not** improve faithfulness for the stuffing generator, strengthening
the case for the leaner pipeline below.

**Best end-to-end combination.** Favour quality where it is cheap and skip expensive agents
that did not pay off on this corpus: **semantic chunking (B) → BGE+HNSW (B) → hybrid RRF
retrieval (B) → multi-query rewrite (B) → cosine-threshold grading (A) → context-stuffing
generation (A).** The "B" retrieval stack maximises Recall@5 and coherence for a few extra ms;
the "A" agentic stages win because, with a small local LLM, the LLM grader and map-reduce
generator added latency and call cost without improving faithfulness or ROUGE. The single
biggest lever is retrieval quality (Steps 3–4).
