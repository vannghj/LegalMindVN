"""BM25 lexical retriever over the article corpus."""
import numpy as np
from rank_bm25 import BM25Okapi

from .text import tokenize


class BM25Retriever:
    def __init__(self, corpus):
        self.corpus = corpus
        self._tokenized = [tokenize(corpus.text_for_index(i)) for i in range(len(corpus))]
        self.bm25 = BM25Okapi(self._tokenized)

    def search(self, query, top_k=20):
        """Return [(idx, score)] sorted by descending BM25 score."""
        scores = self.bm25.get_scores(tokenize(query))
        if top_k >= len(scores):
            order = np.argsort(-scores)
        else:
            part = np.argpartition(-scores, top_k)[:top_k]
            order = part[np.argsort(-scores[part])]
        return [(int(i), float(scores[i])) for i in order]
