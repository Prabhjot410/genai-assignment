# GenAI Assignment

This repository contains my solutions to the two-part GenAI assignment. Each part
lives in its own folder with a self-contained setup, its own `pyproject.toml` /
`uv.lock`, and a detailed README.

| Part | Folder | Topic |
|------|--------|-------|
| Question 1 | [`question1/`](question1/) | Agentic RAG pipeline over the arXiv dataset (7 steps, Method A vs B) |
| Question 2 | [`question2/`](question2/) | Domain-specific multi-turn chatbot built from scratch (intent → memory → retrieval → generation) |

## Quick overview

### Question 1 — Agentic RAG
A 7-step Retrieval-Augmented Generation pipeline over arXiv `cs.AI` / `cs.LG`
papers. Each step compares two methods and writes metrics to a `step*_results.json`
file plus a `results_q*.csv` summary (load → chunk → embed → retrieve → query
rewrite → grade → generate). Built with `uv`, FAISS, sentence-transformers, and
the HuggingFace Inference API.

→ Full instructions: [`question1/README.md`](question1/README.md)

### Question 2 — Domain-specific chatbot
A multi-turn chatbot built without LangChain / LlamaIndex / Rasa / Dialogflow:
intent detection → conversation memory → fallback retrieval → response generation.
Every step has two interchangeable methods (A and B) compared in `results_q2.csv`.
LLM calls run locally on Ollama + `mistral:7b`; datasets are MultiWOZ 2.4 and
MS MARCO v1.1.

→ Full instructions: [`question2/README.md`](question2/README.md)

## Repository layout

```
genai_assignment/
├── README.md          # this file
├── .gitignore         # root-level ignores (each folder also has its own)
├── question1/         # Agentic RAG pipeline
└── question2/         # Domain-specific chatbot
```

## Notes

- Each folder is an independent project — `cd` into it and follow its README to set
  up and run.
- Large / regenerable artifacts (datasets, model checkpoints, FAISS indexes) are
  git-ignored and rebuilt with the commands documented in each README.
# genai-assignment
