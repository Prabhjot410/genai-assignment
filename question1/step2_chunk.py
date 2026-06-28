import json
import argparse
import time
import re
import itertools
import statistics
import random

import numpy as np

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

try:
    from sentence_transformers import SentenceTransformer
    HAS_ST = True
except ImportError:
    HAS_ST = False

CHUNK_SIZE = 512
OVERLAP    = 50
THRESHOLD  = 0.75
MODEL_NAME = "all-MiniLM-L6-v2"


def get_text(doc: dict) -> str:
    """
    Priority: fulltext (from PDF) > clean_abstract > abstract.
    Logs which field is used so you can verify.
    """
    ft = doc.get("fulltext", "").strip()
    if ft and len(ft.split()) > 100:   # fulltext must be substantial
        return ft

    ca = doc.get("clean_abstract", "").strip()
    if ca:
        return ca

    return doc.get("abstract", "").strip()


def text_source(doc: dict) -> str:
    """Return which field is being used (for diagnostics)."""
    ft = doc.get("fulltext", "").strip()
    if ft and len(ft.split()) > 100:
        return "fulltext"
    if doc.get("clean_abstract", "").strip():
        return "clean_abstract"
    return "abstract"



def whitespace_tokenize(text: str) -> list:
    return text.split()


def sentence_split(text: str) -> list:
    """Split text into sentences using regex."""
    text = re.sub(r"\b(e\.g|i\.e|et al|Dr|Mr|Mrs|Prof|vs|Fig|Eq|Sec|App)\.", r"\1<DOT>", text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.replace("<DOT>", ".").strip() for s in sentences if s.strip()]
    return sentences


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def tokens_in(text: str) -> int:
    return len(whitespace_tokenize(text))


def chunk_fixed(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list:
    tokens = whitespace_tokenize(text)
    if not tokens:
        return []

    chunks = []
    step   = chunk_size - overlap
    start  = 0

    while start < len(tokens):
        end   = min(start + chunk_size, len(tokens))
        chunk = " ".join(tokens[start:end])
        chunks.append(chunk)
        if end == len(tokens):
            break
        start += step

    return chunks


def chunk_all_method_a(docs: list, chunk_size: int, overlap: int) -> list:
    all_chunks   = []
    using_full   = 0
    using_abstr  = 0

    for doc in docs:
        src  = text_source(doc)
        text = get_text(doc)

        if src == "fulltext":
            using_full += 1
        else:
            using_abstr += 1

        chunks = chunk_fixed(text, chunk_size=chunk_size, overlap=overlap)
        for i, ch in enumerate(chunks):
            all_chunks.append({
                "doc_id"      : doc["id"],
                "chunk_index" : i,
                "total_chunks": len(chunks),
                "text"        : ch,
                "method"      : "A_fixed",
                "text_source" : src,
            })

    print(f"  [Method A] Used fulltext for {using_full} docs, "
          f"clean_abstract for {using_abstr} docs")
    return all_chunks

def chunk_semantic(text: str, model, threshold: float = THRESHOLD) -> list:
    sentences = sentence_split(text)
    if not sentences:
        return []
    if len(sentences) == 1:
        return [sentences[0]]

    embeddings    = model.encode(sentences, convert_to_numpy=True, show_progress_bar=False)
    chunks        = []
    current_sents = [sentences[0]]

    for i in range(1, len(sentences)):
        sim = cosine_similarity(embeddings[i - 1], embeddings[i])
        if sim < threshold:
            chunks.append(" ".join(current_sents))
            current_sents = [sentences[i]]
        else:
            current_sents.append(sentences[i])

    if current_sents:
        chunks.append(" ".join(current_sents))

    return chunks


def chunk_all_method_b(docs: list, model, threshold: float) -> list:
    all_chunks  = []
    using_full  = 0
    using_abstr = 0
    iterator    = tqdm(docs, desc="Method B chunking", unit=" docs") if HAS_TQDM else docs

    for doc in iterator:
        src  = text_source(doc)
        text = get_text(doc)

        if src == "fulltext":
            using_full += 1
        else:
            using_abstr += 1

        chunks = chunk_semantic(text, model, threshold=threshold)
        for i, ch in enumerate(chunks):
            all_chunks.append({
                "doc_id"      : doc["id"],
                "chunk_index" : i,
                "total_chunks": len(chunks),
                "text"        : ch,
                "method"      : "B_semantic",
                "text_source" : src,
            })

    print(f"  [Method B] Used fulltext for {using_full} docs, "
          f"clean_abstract for {using_abstr} docs")
    return all_chunks


def chunk_lengths(chunks: list) -> list:
    return [tokens_in(c["text"]) for c in chunks]


def intra_chunk_coherence(chunks: list, model, sample_size: int = 200) -> float:
    sampled = chunks[:sample_size]
    scores  = []

    for chunk in sampled:
        sents = sentence_split(chunk["text"])
        if len(sents) < 2:
            scores.append(1.0)
            continue

        embs  = model.encode(sents, convert_to_numpy=True, show_progress_bar=False)
        pairs = list(itertools.combinations(range(len(embs)), 2))
        if len(pairs) > 50:
            pairs = random.sample(pairs, 50)

        sims = [cosine_similarity(embs[i], embs[j]) for i, j in pairs]
        scores.append(float(np.mean(sims)))

    return float(np.mean(scores)) if scores else 0.0


def compute_metrics(chunks: list, model, label: str, sample_size: int = 200) -> dict:
    lengths = chunk_lengths(chunks)
    total   = len(chunks)
    avg_len = statistics.mean(lengths) if lengths else 0
    std_len = statistics.stdev(lengths) if len(lengths) > 1 else 0

    print(f"\n  [{label}] Computing intra-chunk coherence (sample={min(sample_size, total)}) ...")
    t0        = time.time()
    coherence = intra_chunk_coherence(chunks, model, sample_size=sample_size)
    print(f"  [{label}] Coherence done in {time.time()-t0:.1f}s")

    return {
        "method"               : label,
        "total_chunks"         : total,
        "avg_chunk_length"     : round(avg_len, 2),
        "std_chunk_length"     : round(std_len, 2),
        "min_chunk_length"     : min(lengths) if lengths else 0,
        "max_chunk_length"     : max(lengths) if lengths else 0,
        "intra_chunk_coherence": round(coherence, 4),
    }


def print_text_source_summary(docs: list) -> None:
    full_count  = sum(1 for d in docs if len(d.get("fulltext","").split()) > 100)
    abstr_count = len(docs) - full_count
    print(f"\n[Step 2] Text source summary:")
    print(f"  Docs with fulltext (PDF)   : {full_count:>5}")
    print(f"  Docs using clean_abstract  : {abstr_count:>5}")
    if docs:
        sample = docs[0]
        src    = text_source(sample)
        text   = get_text(sample)
        print(f"\n  Sample doc  id     : {sample['id']}")
        print(f"  Text source used   : {src}")
        print(f"  Text length (tok)  : {len(text.split()):,}")
        print(f"  Text preview       : {text[:120]} ...")


def print_comparison(m_a: dict, m_b: dict) -> None:
    print(f"\n{'='*70}")
    print(f"  STEP 2 — CHUNKING COMPARISON")
    print(f"{'='*70}")
    print(f"  {'Metric':<28} {'Method A (Fixed)':>18} {'Method B (Semantic)':>20}")
    print(f"  {'-'*28} {'-'*18} {'-'*20}")

    rows = [
        ("Total chunks",            "total_chunks",          "d"),
        ("Avg chunk length (tok)",  "avg_chunk_length",      ".1f"),
        ("Std chunk length (tok)",  "std_chunk_length",      ".1f"),
        ("Min chunk length (tok)",  "min_chunk_length",      "d"),
        ("Max chunk length (tok)",  "max_chunk_length",      "d"),
        ("Intra-chunk coherence",   "intra_chunk_coherence", ".4f"),
    ]

    for label, key, fmt in rows:
        va = m_a[key]
        vb = m_b[key]
        fa = f"{va:{fmt}}"
        fb = f"{vb:{fmt}}"
        print(f"  {label:<28} {fa:>18} {fb:>20}")

    print(f"{'='*70}")

    coh_a  = m_a["intra_chunk_coherence"]
    coh_b  = m_b["intra_chunk_coherence"]
    delta  = abs(coh_a - coh_b)
    winner = "Method B (Semantic)" if coh_b > coh_a else "Method A (Fixed)"
    print(f"\n  Coherence winner : {winner}")
    print(f"  Difference       : {delta:.4f}  ({delta/max(coh_a,coh_b)*100:.1f}% improvement)")
    print(f"\n  Finding:")
    print(f"    Method A: uniform sizes (std={m_a['std_chunk_length']:.1f}) may split mid-sentence.")
    print(f"    Method B: variable sizes (std={m_b['std_chunk_length']:.1f}) but semantically coherent.")
    print(f"{'='*70}\n")


def save_results(m_a, m_b, path="step2_results.json"):
    import csv, os
    with open(path, "w") as f:
        json.dump({"step": 2, "method_A": m_a, "method_B": m_b,
                   "winner_coherence": "B" if m_b["intra_chunk_coherence"] > m_a["intra_chunk_coherence"] else "A"
                   }, f, indent=2)
    print(f"[Step 2] Results saved -> {path}")

    csv_path   = "results_q1.csv"
    fieldnames = ["step", "metric", "method_A", "method_B", "winner"]
    write_hdr  = not os.path.exists(csv_path)
    rows = [
        ("total_chunks",          m_a["total_chunks"],          m_b["total_chunks"]),
        ("avg_chunk_length",      m_a["avg_chunk_length"],      m_b["avg_chunk_length"]),
        ("std_chunk_length",      m_a["std_chunk_length"],      m_b["std_chunk_length"]),
        ("intra_chunk_coherence", m_a["intra_chunk_coherence"], m_b["intra_chunk_coherence"]),
    ]
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_hdr:
            writer.writeheader()
        for metric, va, vb in rows:
            if metric == "intra_chunk_coherence":
                winner = "B" if vb > va else "A"
            elif metric == "std_chunk_length":
                winner = "A" if va < vb else "B"
            else:
                winner = "-"
            writer.writerow({"step": 2, "metric": metric,
                             "method_A": va, "method_B": vb, "winner": winner})
    print(f"[Step 2] Appended to   -> {csv_path}")



def main():
    parser = argparse.ArgumentParser(description="Step 2 - Document Chunking")
    parser.add_argument("--input",      "-i", default="docs.json")
    parser.add_argument("--output-a",         default="chunks_a.json")
    parser.add_argument("--output-b",         default="chunks_b.json")
    parser.add_argument("--chunk-size",  type=int,   default=CHUNK_SIZE)
    parser.add_argument("--overlap",     type=int,   default=OVERLAP)
    parser.add_argument("--threshold",   type=float, default=THRESHOLD)
    parser.add_argument("--model",       default=MODEL_NAME)
    parser.add_argument("--sample",      type=int,   default=200)
    parser.add_argument("--limit",       type=int,   default=None,
                        help="Process only first N docs (quick test)")
    args = parser.parse_args()

    if not HAS_ST:
        print("[ERROR] Run: pip install sentence-transformers numpy")
        raise SystemExit(1)

    # Load docs
    print(f"\n[Step 2] Loading docs from: {args.input}")
    with open(args.input, "r", encoding="utf-8") as f:
        docs = json.load(f)
    if args.limit:
        docs = docs[:args.limit]
    print(f"[Step 2] Loaded {len(docs):,} docs")

    # Show which text field will be used
    print_text_source_summary(docs)

    # Load model
    print(f"\n[Step 2] Loading model: {args.model} ...")
    model = SentenceTransformer(args.model)

    # Method A
    print(f"\n[Step 2] Method A — fixed {args.chunk_size} tokens, overlap {args.overlap} ...")
    t0       = time.time()
    chunks_a = chunk_all_method_a(docs, chunk_size=args.chunk_size, overlap=args.overlap)
    print(f"[Step 2] Method A done in {time.time()-t0:.1f}s  |  {len(chunks_a):,} chunks")

    # Quick sanity check
    sample_doc   = docs[0]
    sample_text  = get_text(sample_doc)
    sample_chunks = [c for c in chunks_a if c["doc_id"] == sample_doc["id"]]
    print(f"\n  Sanity check — doc {sample_doc['id']}:")
    print(f"    Text tokens  : {len(sample_text.split()):,}")
    print(f"    Chunks made  : {len(sample_chunks)}")
    print(f"    Chunk 0 preview: {sample_chunks[0]['text'][:100]} ...")

    # Method B
    print(f"\n[Step 2] Method B — semantic threshold={args.threshold} ...")
    t0       = time.time()
    chunks_b = chunk_all_method_b(docs, model=model, threshold=args.threshold)
    print(f"[Step 2] Method B done in {time.time()-t0:.1f}s  |  {len(chunks_b):,} chunks")

    # Metrics
    print(f"\n[Step 2] Computing metrics ...")
    metrics_a = compute_metrics(chunks_a, model, label="Method A", sample_size=args.sample)
    metrics_b = compute_metrics(chunks_b, model, label="Method B", sample_size=args.sample)

    print_comparison(metrics_a, metrics_b)

    # Save
    with open(args.output_a, "w", encoding="utf-8") as f:
        json.dump(chunks_a, f, indent=2, ensure_ascii=False)
    print(f"[Step 2] Saved {len(chunks_a):,} chunks -> {args.output_a}")

    with open(args.output_b, "w", encoding="utf-8") as f:
        json.dump(chunks_b, f, indent=2, ensure_ascii=False)
    print(f"[Step 2] Saved {len(chunks_b):,} chunks -> {args.output_b}")

    save_results(metrics_a, metrics_b)

    print("\n[DONE] Step 2 complete.")

if __name__ == "__main__":
    main()