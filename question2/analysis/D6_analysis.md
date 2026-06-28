# D6 — Written Analysis (500–700 words)

> This is a skeleton: the result tables are from my own runs (`results_q2.csv`). Each
> **_(write...)_** block is where I write the analysis in my own words. Delete these quote lines
> before exporting.

## Step 2 — Intent detection

| Metric | Zero-shot LLM | DistilBERT |
|---|---:|---:|
| Accuracy | 0.54 | 0.62 |
| Macro-F1 | 0.466 | 0.515 |
| Latency/utterance | 781 ms | 27 ms |
| Novel-intent acc | 1.00 | 0.60 |

_(Write: which method I'd pick and why. Cover — DistilBERT wins on seen intents and is ~29×
faster; zero-shot generalises to novel intents. Note why absolute accuracy is modest: per-turn
domain labels on generic continuation turns.)_

## Step 3 — Conversation memory

| Metric | Sliding | Summary |
|---|---:|---:|
| Context tokens/turn | 288 | 173 |
| Coreference acc | 1.00 | 1.00 |
| Long-range retention | 0.00 | 0.67 |

_(Write: summary memory is both more compact and remembers the early preference; sliding forgets
it past the window. Use the vegetarian turn-12 example.)_

## Step 4 — Fallback retrieval

| Metric | BM25 | Hybrid |
|---|---:|---:|
| Recall@3 | 0.506 | 0.539 |
| Precision@3 | 0.200 | 0.211 |
| OOS detection | 0.083 | 0.750 |
| Latency/query | 56 ms | 79 ms |

_(Write: hybrid wins recall and is far better at flagging out-of-scope queries; BM25 is faster.
Explain the OOS gap — BM25 over-scores nonsense that shares common words.)_

## Step 5 — Response generation

| Metric | Template | CoT |
|---|---:|---:|
| BLEU-4 | 0.102 | 0.110 |
| ROUGE-L | 0.307 | 0.277 |
| Hallucination rate | 0.133 | 0.167 |
| Latency/turn | 5079 ms | 6112 ms |

_(Write: template is faster and hallucinated less; CoT did NOT reduce hallucination here, against
the expected finding — explain why for a 7B model, and note the small sample.)_

## Best combination & speed–quality tradeoff

_(Write 1 paragraph: the combination I'd ship — e.g. DistilBERT intent + summary memory + hybrid
retrieval + template generation — and the overall tradeoff. The "B" methods buy quality
(retention, recall, OOS detection) at some latency cost; for intent and generation the faster
method was also the better one, so speed and quality aligned there.)_
