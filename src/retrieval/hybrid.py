from .bm25 import BM25Retriever


def rrf_fuse(rankings, k=60, top_k=50):
    """rankings: list of [(idx, score)] lists (already rank-sorted).
    Returns fused [(idx, rrf_score)] sorted descending."""
    fused = {}
    for ranking in rankings:
        for rank, (idx, _score) in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda x: -x[1])[:top_k]


class HybridRetriever:
    def __init__(self, corpus, use_dense=True, use_rerank=True):
        self.corpus = corpus
        self.bm25 = BM25Retriever(corpus)
        self.dense = None
        self.reranker = None

        if use_dense:
            try:
                from .dense import DenseRetriever
                self.dense = DenseRetriever(corpus).build()
            except Exception as e:  # missing torch / model / etc.
                print(f"[hybrid] dense disabled: {e}")
        if use_rerank:
            try:
                from .rerank import Reranker
                self.reranker = Reranker(corpus)
            except Exception as e:
                print(f"[hybrid] rerank disabled: {e}")

    def release(self):
        """Free GPU memory held by dense/rerank models (e.g. before loading an LLM)."""
        if self.dense is not None:
            self.dense.release()
        if self.reranker is not None:
            self.reranker.release()

    def search(self, query, top_k=10, candidate_k=20, rrf_k=60):
        """Two-stage: fuse (BM25 [+ dense]) -> rerank -> top_k."""
        rankings = [self.bm25.search(query, top_k=candidate_k)]
        if self.dense is not None:
            rankings.append(self.dense.search(query, top_k=candidate_k))

        fused = rrf_fuse(rankings, k=rrf_k, top_k=candidate_k)

        if self.reranker is not None:
            return self.reranker.rerank(query, fused, top_k=top_k)
        return fused[:top_k]
