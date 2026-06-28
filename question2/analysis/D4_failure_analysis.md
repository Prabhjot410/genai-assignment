# D4 — Failure Analysis

Ten turns where the chatbot produced a wrong, irrelevant, or hallucinated response. The input /
expected / got columns are taken from my own run artifacts (`data/*_preds.jsonl`,
`data/memory_transcripts.json`). **The "Proposed fix" column is for me to fill in.**

| # | Input | Expected | What the bot did | Step at fault | Proposed fix |
|---|-------|----------|------------------|---------------|--------------|
| 1 | "hii" (greeting) | a simple greeting reply | classified `out_of_scope` (conf 0.06), ran retrieval, rambled about Jones surnames / Kopi Roti | Step 2 + Step 4 | _(write your fix)_ |
| 2 | "sounds great . thank you for the info !" | intent = attraction | predicted `out_of_scope` | Step 2 | _(write your fix)_ |
| 3 | "great , thank you very much ! that s all i needed" | intent = attraction | predicted `out_of_scope` | Step 2 | _(write your fix)_ |
| 4 | "i would also like the street address please ." | intent = attraction | predicted `police` | Step 2 | _(write your fix)_ |
| 5 | conv1 turn 12: "recommend a restaurant for dinner" (user said vegetarian at turn 1) | a vegetarian restaurant | sliding memory recommended a non-veg gastropub (The Pint Shop) | Step 3 (sliding) | _(write your fix)_ |
| 6 | "where does veal come from" | gold passage 26728 | BM25 returned 26726/26723/26724 (adjacent, not gold) | Step 4 (BM25) | _(write your fix)_ |
| 7 | "Explain what an embedded computer system is" | gold passage 35695 | BM25 returned 35690/35693/35697 (adjacent, not gold) | Step 4 (BM25) | _(write your fix)_ |
| 8 | "remembering the name of the author who wrote ..." | answer grounded in context | template answer "Dr. Seuss (Theodor Geisel)" flagged as unsupported by context | Step 5 | _(write your fix)_ |
| 9 | "average cost of heating per square foot" | answer grounded in context | answer added cost figures not in the passage | Step 5 | _(write your fix)_ |
| 10 | "how long does it take to bake a pound cake" | answer grounded in context | answer invented baking details beyond the passage | Step 5 | _(write your fix)_ |

## Notes to write up (your words)

- Pattern 1 (rows 2–4): per-turn `domain` labels are noisy on generic continuation turns that
  carry no domain signal. _(explain + your fix — e.g. label only domain-introducing turns, or
  add a chitchat class)_
- Pattern 2 (row 1): greetings/chitchat fall outside the 8 trained domains, so they trigger the
  retrieval fallback. _(your fix — e.g. a min retrieval-score gate, or a greeting handler)_
- Pattern 3 (rows 6–7): BM25 keyword overlap pulls topically adjacent passages but misses the
  exact gold. _(your fix — e.g. rely on the hybrid retriever, rerank)_
- Pattern 4 (rows 8–10): generation adds facts beyond the provided context. _(your fix — e.g.
  stricter "use only the context" prompt, lower temperature, answer-verification step)_
