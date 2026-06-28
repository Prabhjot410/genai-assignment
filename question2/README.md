# GenAI Q2 — Domain-Specific Chatbot

A multi-turn chatbot built from scratch (no LangChain / LlamaIndex / Rasa / Dialogflow):
intent detection → conversation memory → fallback retrieval → response generation. Every step
has two interchangeable methods (A and B) that I compare side by side in `results_q2.csv`.

All LLM calls run locally on **Ollama + `mistral:7b`**.

```
user message
   -> intent detection (Step 2)      zero-shot LLM  | fine-tuned DistilBERT
   -> conversation memory (Step 3)   sliding window | progressive summary
   -> fallback retrieval (Step 4)    BM25           | hybrid BM25+dense (RRF)   [only if out_of_scope]
   -> response generation (Step 5)   static template| chain-of-thought
```

Datasets: **MultiWOZ 2.4** (dialogue) and **MS MARCO v1.1** (retrieval knowledge base).

---

## What you need before you start

- **uv** (Python package manager) — the project pins Python 3.12.
- **Ollama** running locally, with the model pulled:
  ```bash
  ollama pull mistral:7b
  ```
- A bit of patience if you're on CPU — training, embedding and LLM calls are slow without a GPU
  (everything still works, it just takes longer).

> Heads up: the big/regenerable files (datasets, the MS MARCO corpus, embeddings, the trained
> model) are **not** in this repo — they're git-ignored. You regenerate them with the steps below.

---

## Quickstart — do these in order

**1. Install dependencies**
```bash
uv sync
```

**2. Get the dialogue data (Step 1)**
```bash
git clone https://github.com/smartyfh/MultiWOZ2.4.git data/MultiWOZ2.4
cd data/MultiWOZ2.4 && python3 create_data.py && cd ../..
uv run python -m dialogue.load          # -> data/multiwoz_{train,dev,test}.jsonl
```

**3. Build the retrieval corpus (Step 4 data)**
```bash
uv run python -m retrieval.build_corpus # downloads MS MARCO, -> data/msmarco_corpus.jsonl
```

**4. Run the chatbot**
```bash
uv add streamlit
uv run streamlit run app.py
```
First launch trains/loads the intent model and embeds the 40k passages (slow once on CPU, then
cached). Opens at http://localhost:8501. Make sure Ollama is running.

That's the whole thing working. The evaluations below are optional — they reproduce the numbers
in `results_q2.csv`.

---

## Reproduce the evaluations (optional)

Each command runs Method A and Method B for that step, prints the metrics, and appends rows to
`results_q2.csv`.

```bash
# Step 2 — intent detection
uv run python -m intent.build_testset
uv run python -m intent.distilbert        # trains DistilBERT (Method B); ~15 min on CPU
uv run python -m intent.evaluate          # needs Ollama running

# Step 3 — conversation memory
uv run python -m memory.evaluate          # needs Ollama running

# Step 4 — fallback retrieval
uv run python -m retrieval.build_testset
uv run python -m retrieval.evaluate       # first run embeds the corpus (~10 min on CPU, cached)

# Step 5 — response generation
uv run python -m generation.build_testset
uv run python -m generation.evaluate      # needs Ollama running
```

---

## Project structure

```
common/        shared LLM wrapper, metrics, IO helpers
dialogue/      Step 1 data loader
intent/        Step 2 (zero_shot, distilbert, build_testset, evaluate)
memory/        Step 3 (sliding, summary, evaluate)
retrieval/     Step 4 data + retrievers (bm25, hybrid) + evaluate
generation/    Step 5 (template, cot, evaluate)
app.py         Streamlit chatbot (ties the pipeline together)
tests/         test sets used by the evaluations
results_q2.csv per-step Method A vs B metrics
data/          generated artifacts + saved predictions
analysis/      report write-ups (D4 failure analysis, D5 diagram, D6 analysis)
```

---

## Results (`results_q2.csv`)

| Step | Metric | Method A | Method B | Winner |
|------|--------|---------:|---------:|--------|
| 2 Intent | accuracy | 0.54 | 0.62 | DistilBERT |
| 2 Intent | macro F1 | 0.466 | 0.515 | DistilBERT |
| 2 Intent | latency/utt (ms) | 781 | 27 | DistilBERT |
| 2 Intent | novel-intent acc | 1.00 | 0.60 | Zero-shot |
| 3 Memory | tokens/turn | 288 | 173 | Summary |
| 3 Memory | coreference acc | 1.00 | 1.00 | tie |
| 3 Memory | retention acc | 0.00 | 0.67 | Summary |
| 4 Retrieval | recall@3 | 0.506 | 0.539 | Hybrid |
| 4 Retrieval | precision@3 | 0.200 | 0.211 | Hybrid |
| 4 Retrieval | OOS detection | 0.083 | 0.750 | Hybrid |
| 4 Retrieval | latency/query (ms) | 56 | 79 | BM25 |
| 5 Generation | BLEU-4 | 0.102 | 0.110 | CoT |
| 5 Generation | ROUGE-L | 0.307 | 0.277 | Template |
| 5 Generation | hallucination rate | 0.133 | 0.167 | Template |
| 5 Generation | latency/turn (ms) | 5079 | 6112 | Template |
