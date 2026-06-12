import sys
import os
import re
import json
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.retrieval.corpus import Corpus
from src.qa.prompt import build_messages

_DIEU = re.compile(r"Điều\s+(\d+)")


def article_idx_from_field(field, corpus):
    """'doc_id|doc_name|Điều 4' -> corpus index, or None."""
    parts = field.split("|")
    if len(parts) < 3:
        return None
    doc_id, art = parts[0], parts[2]
    m = _DIEU.search(art)
    if not m:
        return None
    return corpus.id_to_idx.get(f"{doc_id}_D{m.group(1)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", default="data/submission_retrieval.jsonl")
    ap.add_argument("--out", default="data/submission.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--limit", type=int, default=0, help="only first N (debug)")
    args = ap.parse_args()

    corpus = Corpus.load()
    records = [json.loads(l) for l in open(args.retrieval, encoding="utf-8") if l.strip()]
    if args.limit:
        records = records[:args.limit]

    # Resume: skip ids already present (with a non-empty answer) in the output file.
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("answer"):
                    done.add(r["id"])
    pending = [r for r in records if r["id"] not in done]
    print(f"{len(records)} total, {len(done)} already done, {len(pending)} to do")

    from src.qa.llm import QwenLLM
    llm = QwenLLM(model_name=args.model, max_new_tokens=args.max_new_tokens)

    # Generate in chunks and append each chunk to the output file immediately,
    # so a crash/stop only loses the current chunk and we can resume.
    bs = args.batch_size
    with open(args.out, "a", encoding="utf-8") as out:
        for start in range(0, len(pending), bs):
            chunk = pending[start:start + bs]
            messages = []
            for r in chunk:
                idxs = [article_idx_from_field(f, corpus) for f in r["relevant_articles"]]
                arts = [corpus[i] for i in idxs if i is not None]
                messages.append(build_messages(r["question"], arts))
            answers = llm.generate_batch(messages, batch_size=bs)
            for r, ans in zip(chunk, answers):
                r["answer"] = ans
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
    print(f"\nDone. Wrote answers -> {args.out}")


if __name__ == "__main__":
    main()
