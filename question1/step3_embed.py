import json
import os
import time
import argparse
import csv
import statistics

import numpy as np

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False

try:
    from sentence_transformers import SentenceTransformer
    HAS_ST = True
except ImportError:
    HAS_ST = False

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


MODEL_A      = "all-MiniLM-L6-v2"
MODEL_B      = "BAAI/bge-base-en-v1.5"
DIM_A        = 384
DIM_B        = 768
HNSW_M       = 32          # HNSW: number of bi-directional links per node
HNSW_EF      = 64          # HNSW: ef_construction (higher = more accurate build)
BATCH_SIZE   = 64          # encoding batch size

# output file names
INDEX_A_PATH = "index_a.faiss"
INDEX_B_PATH = "index_b.faiss"
META_A_PATH  = "meta_a.json"
META_B_PATH  = "meta_b.json"

# 5 generic queries to benchmark retrieval latency
SAMPLE_QUERIES = [
    "deep learning for natural language processing",
    "reinforcement learning reward function",
    "graph neural networks node classification",
    "transformer attention mechanism",
    "generative adversarial network image synthesis",
]


def l2_normalise(vecs: np.ndarray) -> np.ndarray:
    """L2-normalise rows so inner product equals cosine similarity."""
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-10, norms)
    return vecs / norms


def file_size_mb(path: str) -> float:
    """Return file size in MB."""
    return os.path.getsize(path) / (1024 * 1024)


def load_chunks(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def encode_chunks(chunks: list, model: SentenceTransformer,
                  batch_size: int = BATCH_SIZE, label: str = "") -> tuple:
    """
    Encode chunk texts in batches.
    Returns (embeddings np.ndarray float32,  embed_time_seconds float).
    """
    texts = [c["text"] for c in chunks]
    n     = len(texts)
    print(f"  [{label}] Encoding {n:,} chunks (batch={batch_size}) ...")

    t0   = time.time()
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=HAS_TQDM,
        normalize_embeddings=False,   # we normalise manually below
    )
    embed_time = time.time() - t0

    vecs = l2_normalise(vecs.astype(np.float32))
    print(f"  [{label}] Encoded in {embed_time:.2f}s  "
          f"({embed_time / n * 100:.3f}s per 100 chunks)")
    return vecs, embed_time


def build_index_a(vecs: np.ndarray) -> tuple:
    """
    Method A: FAISS IndexFlatIP (exact inner-product / cosine search).
    Returns (index, build_time_seconds).
    """
    dim = vecs.shape[1]
    print(f"  [Method A] Building IndexFlatIP  dim={dim} ...")
    t0    = time.time()
    index = faiss.IndexFlatIP(dim)
    index.add(vecs)
    build_time = time.time() - t0
    print(f"  [Method A] Index built in {build_time:.3f}s  |  {index.ntotal:,} vectors")
    return index, build_time


def build_index_b(vecs: np.ndarray, M: int = HNSW_M, ef: int = HNSW_EF) -> tuple:
    """
    Method B: FAISS IndexHNSWFlat (approximate nearest-neighbour).
    Returns (index, build_time_seconds).
    """
    dim = vecs.shape[1]
    print(f"  [Method B] Building IndexHNSWFlat  dim={dim}  M={M}  ef={ef} ...")
    t0    = time.time()
    index = faiss.IndexHNSWFlat(dim, M)
    index.hnsw.efConstruction = ef
    index.hnsw.efSearch        = ef       # set at search time too
    index.add(vecs)
    build_time = time.time() - t0
    print(f"  [Method B] Index built in {build_time:.3f}s  |  {index.ntotal:,} vectors")
    return index, build_time


def save_index(index, index_path: str, chunks: list, meta_path: str) -> None:
    """Save FAISS index and chunk metadata separately."""
    faiss.write_index(index, index_path)
    # Metadata: lightweight version of chunks (no need to duplicate text in both places)
    meta = [
        {
            "faiss_id"   : i,
            "doc_id"     : c["doc_id"],
            "chunk_index": c["chunk_index"],
            "method"     : c["method"],
            "text"       : c["text"],
        }
        for i, c in enumerate(chunks)
    ]
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    print(f"  Saved index    -> {index_path}  ({file_size_mb(index_path):.2f} MB)")
    print(f"  Saved metadata -> {meta_path}")


def benchmark_retrieval(index, model: SentenceTransformer,
                         queries: list, top_k: int = 5,
                         label: str = "") -> float:
    """
    Measure average retrieval time per query in milliseconds.
    Returns avg_ms.
    """
    times = []
    for q in queries:
        vec = model.encode([q], convert_to_numpy=True, normalize_embeddings=False)
        vec = l2_normalise(vec.astype(np.float32))

        t0 = time.time()
        _D, _I = index.search(vec, top_k)
        times.append((time.time() - t0) * 1000)   # ms

    avg_ms = statistics.mean(times)
    print(f"  [{label}] Avg retrieval latency: {avg_ms:.3f} ms  "
          f"(over {len(queries)} queries, top-{top_k})")
    return avg_ms


def print_comparison(m_a: dict, m_b: dict) -> None:
    print(f"\n{'='*68}")
    print(f"  STEP 3 — EMBEDDING & INDEX COMPARISON")
    print(f"{'='*68}")
    print(f"  {'Metric':<35} {'Method A':>14} {'Method B':>14}")
    print(f"  {'-'*35} {'-'*14} {'-'*14}")

    rows = [
        ("Model",                    "model",                 "s"),
        ("Embedding dim",            "dim",                   "d"),
        ("Total vectors indexed",    "total_vectors",         "d"),
        ("Embed time / 100 chunks (s)","embed_per_100",       ".4f"),
        ("Index build time (s)",     "build_time",            ".3f"),
        ("Index size on disk (MB)",  "index_size_mb",         ".2f"),
        ("Avg retrieval time (ms)",  "retrieval_ms",          ".3f"),
    ]

    for label, key, fmt in rows:
        va = m_a.get(key, "-")
        vb = m_b.get(key, "-")
        if fmt == "s":
            fa, fb = str(va), str(vb)
        else:
            fa = f"{va:{fmt}}" if isinstance(va, (int, float)) else str(va)
            fb = f"{vb:{fmt}}" if isinstance(vb, (int, float)) else str(vb)
        print(f"  {label:<35} {fa:>14} {fb:>14}")

    print(f"{'='*68}")

    # Winners
    winners = {}
    for metric, key in [
        ("Embed speed",   "embed_per_100"),
        ("Build speed",   "build_time"),
        ("Disk size",     "index_size_mb"),
        ("Retrieval speed","retrieval_ms"),
    ]:
        if m_a[key] <= m_b[key]:
            winners[metric] = "A"
        else:
            winners[metric] = "B"

    print(f"\n  Winners (lower = better for all 4 metrics):")
    for metric, winner in winners.items():
        model_name = "Method A (MiniLM)" if winner == "A" else "Method B (BGE)"
        print(f"    {metric:<20} -> {model_name}")

    print(f"\n  Finding:")
    print(f"    Method A (MiniLM-L6, 384-dim, FlatIP) is faster and lighter.")
    print(f"    Method B (BGE-base,  768-dim, HNSW  ) captures richer semantics.")
    print(f"    Retrieval quality difference will be visible in Step 4 metrics.")
    print(f"{'='*68}\n")


def save_step3_results(m_a: dict, m_b: dict,
                        json_path: str = "step3_results.json",
                        csv_path : str = "results_q1.csv") -> None:
    # JSON
    with open(json_path, "w") as f:
        json.dump({"step": 3, "method_A": m_a, "method_B": m_b}, f, indent=2)
    print(f"[Step 3] Results saved -> {json_path}")

    # CSV (append to master)
    fieldnames = ["step", "metric", "method_A", "method_B", "winner"]
    write_header = not os.path.exists(csv_path)

    metric_rows = [
        ("embed_time_per_100_chunks_s", "embed_per_100", "lower"),
        ("index_build_time_s",          "build_time",    "lower"),
        ("index_size_mb",               "index_size_mb", "lower"),
        ("retrieval_time_ms",           "retrieval_ms",  "lower"),
    ]

    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for label, key, better in metric_rows:
            va = m_a[key]
            vb = m_b[key]
            winner = "A" if (va <= vb) else "B"   # lower is better for all
            writer.writerow({
                "step"    : 3,
                "metric"  : label,
                "method_A": round(va, 4),
                "method_B": round(vb, 4),
                "winner"  : winner,
            })
    print(f"[Step 3] Appended to   -> {csv_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Step 3 - Embedding & Vector Store"
    )
    parser.add_argument("--chunks-a",   default="chunks_a.json",
                        help="Method A chunks (default: chunks_a.json)")
    parser.add_argument("--chunks-b",   default="chunks_b.json",
                        help="Method B chunks (default: chunks_b.json)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help=f"Encoding batch size (default: {BATCH_SIZE})")
    parser.add_argument("--hnsw-m",     type=int, default=HNSW_M,
                        help=f"HNSW M parameter (default: {HNSW_M})")
    parser.add_argument("--hnsw-ef",    type=int, default=HNSW_EF,
                        help=f"HNSW efConstruction (default: {HNSW_EF})")
    parser.add_argument("--top-k",      type=int, default=5,
                        help="Top-K for retrieval latency benchmark (default: 5)")
    args = parser.parse_args()

    
    if not HAS_FAISS:
        print("[ERROR] faiss-cpu not installed.  Run: pip install faiss-cpu")
        raise SystemExit(1)
    if not HAS_ST:
        print("[ERROR] sentence-transformers not installed.  Run: pip install sentence-transformers")
        raise SystemExit(1)

   
    # We embed ALL chunks regardless of which step-2 method produced them.
    # Each index stores everything; Step 4 can filter by doc_id / method.
    print(f"\n[Step 3] Loading chunks ...")
    chunks_a = load_chunks(args.chunks_a)
    chunks_b = load_chunks(args.chunks_b)
    all_chunks = chunks_a + chunks_b          # combined for a fair comparison

    print(f"  chunks_a: {len(chunks_a):,}  |  chunks_b: {len(chunks_b):,}  "
          f"|  total: {len(all_chunks):,}")

   
    print(f"\n{'─'*60}")
    print(f"  METHOD A  |  {MODEL_A}  |  FlatIP")
    print(f"{'─'*60}")

    print(f"  Loading model: {MODEL_A} ...")
    model_a = SentenceTransformer(MODEL_A)

    vecs_a, embed_time_a = encode_chunks(
        all_chunks, model_a, batch_size=args.batch_size, label="Method A"
    )
    index_a, build_time_a = build_index_a(vecs_a)

    save_index(index_a, INDEX_A_PATH, all_chunks, META_A_PATH)

    print(f"  Benchmarking retrieval ...")
    retrieval_ms_a = benchmark_retrieval(
        index_a, model_a, SAMPLE_QUERIES, top_k=args.top_k, label="Method A"
    )

    metrics_a = {
        "model"         : MODEL_A,
        "index_type"    : "IndexFlatIP",
        "dim"           : DIM_A,
        "total_vectors" : index_a.ntotal,
        "embed_time_s"  : round(embed_time_a, 3),
        "embed_per_100" : round(embed_time_a / len(all_chunks) * 100, 4),
        "build_time"    : round(build_time_a, 3),
        "index_size_mb" : round(file_size_mb(INDEX_A_PATH), 3),
        "retrieval_ms"  : round(retrieval_ms_a, 3),
    }

    
    print(f"\n{'─'*60}")
    print(f"  METHOD B  |  {MODEL_B}  |  HNSWFlat")
    print(f"{'─'*60}")

    print(f"  Loading model: {MODEL_B} ...")
    model_b = SentenceTransformer(MODEL_B)

    vecs_b, embed_time_b = encode_chunks(
        all_chunks, model_b, batch_size=args.batch_size, label="Method B"
    )
    index_b, build_time_b = build_index_b(
        vecs_b, M=args.hnsw_m, ef=args.hnsw_ef
    )

    save_index(index_b, INDEX_B_PATH, all_chunks, META_B_PATH)

    print(f"  Benchmarking retrieval ...")
    retrieval_ms_b = benchmark_retrieval(
        index_b, model_b, SAMPLE_QUERIES, top_k=args.top_k, label="Method B"
    )

    metrics_b = {
        "model"         : MODEL_B,
        "index_type"    : "IndexHNSWFlat",
        "dim"           : DIM_B,
        "total_vectors" : index_b.ntotal,
        "embed_time_s"  : round(embed_time_b, 3),
        "embed_per_100" : round(embed_time_b / len(all_chunks) * 100, 4),
        "build_time"    : round(build_time_b, 3),
        "index_size_mb" : round(file_size_mb(INDEX_B_PATH), 3),
        "retrieval_ms"  : round(retrieval_ms_b, 3),
    }

   
    print_comparison(metrics_a, metrics_b)
    save_step3_results(metrics_a, metrics_b)

    print("[DONE] Step 3 complete.")
    print("       Files produced:")
    print(f"         {INDEX_A_PATH}  ({metrics_a['index_size_mb']} MB)")
    print(f"         {INDEX_B_PATH}  ({metrics_b['index_size_mb']} MB)")
    print(f"         {META_A_PATH}")
    print(f"         {META_B_PATH}")
    print("       Next -> python step4_retrieve.py")


if __name__ == "__main__":
    main()