import re

from rank_bm25 import BM25Okapi

from common.io import read_jsonl

CORPUS = "data/msmarco_corpus.jsonl"


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    def __init__(self, corpus_path=CORPUS):
        docs = read_jsonl(corpus_path)
        self.ids = [d["id"] for d in docs]
        self.bm25 = BM25Okapi([tokenize(d["text"]) for d in docs])

    def retrieve(self, query, k=3):
        scores = self.bm25.get_scores(tokenize(query))
        order = scores.argsort()[::-1][:k]
        return [(self.ids[i], float(scores[i])) for i in order]
