
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.retrieval.corpus import Corpus
from src.retrieval.dense import DenseRetriever


def main():
    force = "--force" in sys.argv
    corpus = Corpus.load()
    print(f"Corpus: {len(corpus)} articles")
    dense = DenseRetriever(corpus).build(force=force)
    print("Dense embeddings ready:", dense.doc_emb.shape, "->", dense._cache_path())


if __name__ == "__main__":
    main()
