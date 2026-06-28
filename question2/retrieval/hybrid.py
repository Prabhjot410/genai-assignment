import logging
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from common.io import read_jsonl
from retrieval.bm25 import CORPUS, tokenize

log = logging.getLogger("hybrid")

EMBED_MODEL = "all-MiniLM-L6-v2"
EMB_PATH = Path("data/msmarco_emb.npy")
RRF_K = 60
POOL = 20


class HybridRetriever:
    def __init__(self, corpus_path=CORPUS):
        docs = read_jsonl(corpus_path)
        self.ids = [d["id"] for d in docs]
        texts = [d["text"] for d in docs]
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        self.model = SentenceTransformer(EMBED_MODEL)

        if EMB_PATH.exists():
            emb = np.load(EMB_PATH)
            log.info("loaded cached embeddings %s", emb.shape)
        else:
            log.info("embedding %d passages (one-time)", len(texts))
            emb = self.model.encode(texts, batch_size=64, convert_to_numpy=True,
                                    normalize_embeddings=True, show_progress_bar=True).astype("float32")
            EMB_PATH.parent.mkdir(parents=True, exist_ok=True)
            np.save(EMB_PATH, emb)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)

    def retrieve(self, query, k=3):
        bm_scores = self.bm25.get_scores(tokenize(query))
        bm_rank = bm_scores.argsort()[::-1][:POOL]
        q = self.model.encode([query], normalize_embeddings=True).astype("float32")
        _, dense_rank = self.index.search(q, POOL)

        fused = {}
        for rank, i in enumerate(bm_rank):
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, i in enumerate(dense_rank[0]):
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)

        order = sorted(fused, key=fused.get, reverse=True)[:k]
        return [(self.ids[i], fused[i]) for i in order]
