"""
Shared helpers for Question 1 steps 4-7.
  - load_test_queries(): the 20 hand-crafted queries from test_queries.json (D3)
  - ollama_generate():   local LLM call to Ollama (mistral:7b) — replaces the
                         retired HuggingFace Inference API used by the originals.

Ollama must be running locally:  ollama serve   (default http://localhost:11434)
Pull the model once:             ollama pull mistral:7b
"""
import os
import json
import requests

OLLAMA_URL   = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral:7b")

# Module-level call counter (steps reset/read it as a cost proxy).
llm_call_count = 0


def load_test_queries(path: str = "test_queries.json") -> list:
    """Load the shared 20 test queries. Each: {query, relevant[], reference}."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ollama_generate(prompt: str, max_new_tokens: int = 256,
                    temperature: float = 0.2) -> str:
    """
    Call the local Ollama generate endpoint and return the response text.
    Mirrors the old llm_generate/llm_call signature so step code stays the same.
    """
    global llm_call_count
    llm_call_count += 1

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": max_new_tokens,
            "temperature": temperature,
        },
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=300)
    resp.raise_for_status()
    data = resp.json()
    return (data.get("response") or "").strip()
