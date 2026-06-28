# D5 — Architecture Diagram

```
                          ┌──────────────────────┐
        user message ───► │  Intent detection     │   Step 2
                          │  (DistilBERT, +OOS     │
                          │   threshold)           │
                          └──────────┬─────────────┘
                                     │ intent label
                          ┌──────────▼─────────────┐
                          │  Conversation memory   │   Step 3
                          │  (progressive summary) │   summary + last 2 turns
                          └──────────┬─────────────┘
                                     │ history context
                  in-scope           │            out_of_scope
              ┌──────────────────────┴───────────────────────┐
              │                                               │
              │                                   ┌───────────▼───────────┐
              │                                   │  Fallback retrieval    │  Step 4
              │                                   │  (hybrid BM25 + dense, │
              │                                   │   RRF) over MS MARCO   │
              │                                   └───────────┬───────────┘
              │                                               │ top-3 passages
              └──────────────────────┬────────────────────────┘
                          ┌──────────▼─────────────┐
                          │  Response generation   │   Step 5
                          │  (template prompt,      │
                          │   Ollama mistral:7b)    │
                          └──────────┬─────────────┘
                                     │
                                     ▼
                              assistant reply
```

> Note: redraw this in your own diagramming tool (draw.io / Excalidraw / hand-drawn) if you want
> it to look like the rest of your report. The structure above is the factual flow of `app.py`.
