import sys
import os
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.retrieval.corpus import Corpus
from src.retrieval.hybrid import HybridRetriever


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="+", help="legal question in Vietnamese")
    ap.add_argument("-k", "--top-k", type=int, default=10)
    ap.add_argument("--no-dense", action="store_true", help="BM25 only (no bge-m3)")
    ap.add_argument("--no-rerank", action="store_true", help="skip cross-encoder rerank")
    args = ap.parse_args()
    query = " ".join(args.query)

    corpus = Corpus.load()
    print(f"Corpus: {len(corpus)} articles. Query: {query!r}\n")
    retriever = HybridRetriever(
        corpus, use_dense=not args.no_dense, use_rerank=not args.no_rerank
    )
    results = retriever.search(query, top_k=args.top_k)

    for rank, (idx, score) in enumerate(results, 1):
        a = corpus[idx]
        snippet = " ".join(a["content"].split())[:160]
        print(f"{rank:2d}. [{score:.4f}] {a['article_id']}  {a['article']} — {a.get('title','')}")
        print(f"      {a['doc_name']}")
        print(f"      {snippet}…\n")


if __name__ == "__main__":
    main()
