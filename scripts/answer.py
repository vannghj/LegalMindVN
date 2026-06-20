import sys
import os
import json
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.retrieval.corpus import Corpus
from src.retrieval.hybrid import HybridRetriever
from src.qa.pipeline import QAPipeline
from src.qa.submission import write_submission


def load_questions(path):
    with open(path, "r", encoding="utf-8") as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":                      # JSON array
            return json.load(f)
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", help="test questions (jsonl / json array)")
    ap.add_argument("--out", default="submission.jsonl")
    ap.add_argument("--q", help="single ad-hoc question (prints the record)")
    ap.add_argument("--no-llm", action="store_true", help="retrieval only, empty answer")
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--n-retrieve", type=int, default=10)
    ap.add_argument("--n-submit", type=int, default=3)
    ap.add_argument("--model", default=None, help="override LLM model name")
    args = ap.parse_args()

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    corpus_path = os.path.join(BASE_DIR, "data", "processed", "articles.jsonl")
    corpus = Corpus.load(corpus_path)

    retriever = HybridRetriever(
        corpus, use_dense=not args.no_dense, use_rerank=not args.no_rerank)

    llm = None
    if not args.no_llm:
        from src.qa.llm import QwenLLM
        llm = QwenLLM(**({"model_name": args.model} if args.model else {}))

    pipe = QAPipeline(retriever, corpus, llm=llm,
                      n_retrieve=args.n_retrieve, n_submit=args.n_submit)

    def progress(stage, item, arts):
        if stage == "retrieve":
            print(f"[retrieve {item['id']}] {len(arts)} articles | {item['question'][:55]}")
        elif stage == "answer":
            print(f"[answer   {item['id']}] done")

    # Single question
    if args.q:
        records = pipe.run_batch([{"id": 1, "question": args.q}], on_progress=progress)
        print(json.dumps(records[0], ensure_ascii=False, indent=2))
        return

    # Batch — ghi từng record ngay sau khi xong
    questions = load_questions(args.inp)
    with open(args.out, "w", encoding="utf-8") as out_f:
        for q in questions:
            records = pipe.run_batch([q], on_progress=progress)
            line = json.dumps(records[0], ensure_ascii=False)
            out_f.write(line + "\n")
            out_f.flush()

    print(f"\nWrote {len(questions)} records -> {args.out}")


if __name__ == "__main__":
    main()