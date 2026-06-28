# How to run / reproduce this project

Short version of the setup, for anyone (including the examiner) who wants to run the chatbot or
reproduce my numbers. Full detail is in the top-level `README.md`.

## Prerequisites

- `uv` (Python 3.12 is pinned in the project).
- Ollama running locally with the model pulled:
  ```bash
  ollama pull mistral:7b
  ```
- I ran everything on CPU, so training / embedding / LLM calls are slow but work fine.

## Why the data isn't in the repo

The datasets, the MS MARCO corpus, the cached embeddings and the trained model are large and
fully regenerable, so I keep them out of the repo (see `.gitignore`). You rebuild them with the
steps below. The small things that *are* committed: all the code, the test sets in `tests/`, the
saved predictions in `data/*_preds.jsonl`, and `results_q2.csv`.

## Steps

```bash
# 1. install dependencies
uv sync

# 2. dialogue data (Step 1)
git clone https://github.com/smartyfh/MultiWOZ2.4.git data/MultiWOZ2.4
cd data/MultiWOZ2.4 && python3 create_data.py && cd ../..
uv run python -m dialogue.load

# 3. retrieval corpus (Step 4 data)
uv run python -m retrieval.build_corpus

# 4. run the chatbot
uv add streamlit
uv run streamlit run app.py
```

The first chatbot launch trains/loads the intent model and embeds the ~40k passages once (slow on
CPU, cached afterwards). It opens at http://localhost:8501. Ollama must be running.

## Reproduce the comparison tables

These rebuild `results_q2.csv`:

```bash
uv run python -m intent.build_testset
uv run python -m intent.distilbert        # ~15 min on CPU
uv run python -m intent.evaluate

uv run python -m memory.evaluate

uv run python -m retrieval.build_testset
uv run python -m retrieval.evaluate       # first run embeds the corpus (~10 min on CPU)

uv run python -m generation.build_testset
uv run python -m generation.evaluate
```

## Notes / gotchas I hit

- **CPU only** (my GPU driver was too old). To keep things practical I cap DistilBERT training to
  1500 samples/class and cap LLM reply length. Numbers would shift a little on a GPU / full data.
- **HuggingFace `datasets` 5.x** removed `trust_remote_code`, so I use the namespaced ids
  (`microsoft/ms_marco` etc.) and don't pass that argument.
- **Embeddings are cached** to `data/msmarco_emb.npy` after the first retrieval run, so re-runs
  are fast.
- Exact numbers can vary slightly run to run because the LLM isn't fully deterministic.
