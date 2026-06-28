# Agentic RAG Pipeline — arXiv (Yotta Assignment)

A 7-step Retrieval-Augmented Generation pipeline over the arXiv dataset
(`cs.AI` / `cs.LG` papers). Each step compares **Method A vs Method B** and
writes metrics to a `step*_results.json` file plus a `results_q*.csv` summary.

| Step | Script | Method A | Method B | Reads → Writes |
|------|--------|----------|----------|----------------|
| 1 | `step1_load.py`         | abstract             | PDF fulltext            | arXiv snapshot → `docs.json` |
| 2 | `step2_chunk.py`        | fixed-size + overlap | semantic boundary       | `docs.json` → `chunks_a.json`, `chunks_b.json` |
| 3 | `step3_embed.py`        | MiniLM + FlatIP      | BGE-base + HNSW         | chunks → `index_a/b.faiss`, `meta_a/b.json` |
| 4 | `step4_retrieve.py`     | dense-only           | hybrid BM25 + dense RRF | indexes → `step4_results.json` |
| 5 | `step5_query_rewrite.py`| HyDE                 | multi-query decomposition | `index_b` → `step5_results.json` |
| 6 | `step6_grade.py`        | cosine threshold     | LLM relevance grader    | `index_b` → `step6_results.json` |
| 7 | `step7_generate.py`     | context stuffing     | map-reduce synthesis    | `index_b` → `step7_results.json` |

## Requirements

- [uv](https://docs.astral.sh/uv/) (package + environment manager) — already initialised here
- Python 3.12 (pinned in `.python-version`; uv installs it automatically)

## Setup

Install all dependencies into the project virtual environment:

```bash
uv sync
```

This reads `pyproject.toml` and installs: `numpy`, `sentence-transformers`,
`faiss-cpu`, `rank-bm25`, `requests`, `tqdm`, `pymupdf`.

> First run also downloads two embedding models the first time they are used
> (`all-MiniLM-L6-v2` ~90 MB, `BAAI/bge-base-en-v1.5` ~440 MB). Needs internet once.

## Running the pipeline

Run every script with `uv run` so it uses the project environment.

> **Order matters.** Steps 4–7 read `index_b.faiss` / `meta_b.json`, which are
> produced **only by step 3**. You cannot skip step 3.

```bash
# Step 1 — load & clean (needs the raw arXiv snapshot; docs.json is already provided)
uv run python step1_load.py --input dataset/arxiv-metadata-oai-snapshot.json --limit 500

# Step 2 — chunking (chunks_a.json / chunks_b.json already provided)
uv run python step2_chunk.py --input docs.json --threshold 0.75 --chunk-size 512 --overlap 50

# Step 3 — embeddings + FAISS indexes  ← REQUIRED before steps 4–7
uv run python step3_embed.py --chunks-a chunks_a.json --chunks-b chunks_b.json

# Step 4 — retrieval comparison
uv run python step4_retrieve.py

# Step 5 — query rewriting   (needs HF_TOKEN, see below)
uv run python step5_query_rewrite.py

# Step 6 — retrieval grading (needs HF_TOKEN)
uv run python step6_grade.py

# Step 7 — answer generation (needs HF_TOKEN)
uv run python step7_generate.py
```

### Quick start from the current state

`docs.json`, `chunks_a.json`, and `chunks_b.json` already exist, so the next
required command is **step 3**:

```bash
uv sync
uv run python step3_embed.py --chunks-a chunks_a.json --chunks-b chunks_b.json
uv run python step4_retrieve.py
uv run python step5_query_rewrite.py
uv run python step6_grade.py
uv run python step7_generate.py
```

## LLM access (steps 5–7)

Steps 5, 6 and 7 call the HuggingFace Inference API
(`mistralai/Mistral-7B-Instruct-v0.2`). Set a token before running them:

```bash
export HF_TOKEN=hf_your_token_here
```

Without a token the calls are heavily rate-limited and may fail.
Steps 1–4 need no LLM and run fully offline (after the embedding models download once).

## Notes

- **Test queries:** steps 4–7 ship with only 5 of the intended 20 `TEST_QUERIES`
  filled in (for doc `0704.0047`). Add the remaining 15 in each script to get
  metrics over the full set.
- **Outputs:** each step writes `step<N>_results.json` and appends a
  `results_q<N>.csv` summary table.

## Useful uv commands

```bash
uv sync                       # install/update deps from pyproject.toml
uv add <package>              # add a new dependency
uv run python <script>.py     # run a script in the project env
uv run python -V              # check the Python version uv is using
```
