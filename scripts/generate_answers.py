import sys
import os
import re
import json
import argparse
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.retrieval.corpus import Corpus
from src.qa.prompt import build_messages

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

_DIEU = re.compile(r"Điều\s+(\d+)")

# Questions whose articles all failed to map → written with empty answer so
# they still appear in the output file and can be retried or flagged.
EMPTY_ANSWER_PLACEHOLDER = ""


def _normalize_answer(text: str) -> str:
    """The grader extracts cited articles from `answer`. The LLM sometimes drops
    the Đ diacritic when generating "NĐ-CP" (decree suffix), which breaks the
    string match against the gold "NĐ-CP" spelling. Force it back."""
    if not text:
        return text
    return text.replace("ND-CP", "NĐ-CP")


def article_idx_from_field(field: str, corpus: Corpus) -> int | None:
    """Map 'doc_id|doc_name|Điều 4' to a corpus index, or None on failure.

    Note: the retrieval file (and the grader's expected format) spells decrees
    "NĐ-CP" (with Đ), but the corpus was built with "ND-CP" (no Đ) as the key.
    Normalize back to the corpus spelling before lookup, otherwise every decree
    article silently fails to resolve and the answer ends up empty.
    """
    parts = field.split("|")
    if len(parts) < 3:
        log.debug("Malformed field (expected 3 pipe-separated parts): %r", field)
        return None
    doc_id, art = parts[0], parts[2]
    doc_id = doc_id.replace("NĐ-CP", "ND-CP")  # match corpus key spelling
    m = _DIEU.search(art)
    if not m:
        log.debug("No 'Điều N' found in field: %r", field)
        return None
    key = f"{doc_id}_D{m.group(1)}"
    idx = corpus.id_to_idx.get(key)
    if idx is None:
        log.debug("Key not found in corpus: %r", key)
    return idx


def resolve_articles(record: dict, corpus: Corpus) -> list:
    """Return corpus articles for a record, logging any misses."""
    fields = record.get("relevant_articles", [])
    articles = []
    for field in fields:
        idx = article_idx_from_field(field, corpus)
        if idx is None:
            log.warning(
                "id=%s — article not found in corpus: %r", record["id"], field
            )
        else:
            articles.append(corpus[idx])

    if not articles and fields:
        log.error(
            "id=%s — ALL %d articles failed to resolve; answer will be empty.",
            record["id"],
            len(fields),
        )
    return articles


def load_done_ids(path: str) -> set:
    """Return ids already present in the output file with a non-empty answer."""
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                if r.get("answer"):
                    done.add(r["id"])
            except json.JSONDecodeError:
                log.warning("Skipping malformed line in output file: %r", line[:80])
    return done


def main():
    ap = argparse.ArgumentParser(
        description="Generate answers for legal QA records using a local LLM."
    )
    ap.add_argument("--retrieval", default="data/submission_retrieval.jsonl",
                    help="Path to JSONL file with retrieval results.")
    ap.add_argument("--out", default="data/submission.jsonl",
                    help="Path to output JSONL file (append mode, resumable).")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=512,
                    help="Max tokens per answer (increased from 384 for complete answers).")
    ap.add_argument("--max-chars-per-article", type=int, default=2000,
                    help="Max characters per retrieved article in the prompt context.")
    ap.add_argument("--limit", type=int, default=0,
                    help="Only process first N records (0 = all). Useful for debugging.")
    args = ap.parse_args()

    # Validate inputs early
    if not os.path.exists(args.retrieval):
        sys.exit(f"[ERROR] Retrieval file not found: {args.retrieval}")

    corpus = Corpus.load()

    records = []
    with open(args.retrieval, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    log.warning("Skipping malformed retrieval line: %s", e)

    if args.limit:
        records = records[: args.limit]

    done = load_done_ids(args.out)
    pending = [r for r in records if r["id"] not in done]
    log.info(
        "%d total | %d already done | %d to process",
        len(records), len(done), len(pending),
    )

    if not pending:
        log.info("Nothing to do.")
        return

    from src.qa.llm import QwenLLM
    llm = QwenLLM(model_name=args.model, max_new_tokens=args.max_new_tokens)

    bs = args.batch_size
    total_written = 0
    skipped_empty = 0

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as out:
        for start in range(0, len(pending), bs):
            chunk = pending[start : start + bs]

            batch_messages = []
            batch_records = []

            for r in chunk:
                arts = resolve_articles(r, corpus)

                if not arts:
                    # Write a placeholder immediately so the id is in the output
                    # and won't be retried on resume. Mark with a flag for later review.
                    r["answer"] = EMPTY_ANSWER_PLACEHOLDER
                    r["_no_context"] = True
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
                    skipped_empty += 1
                    continue

                batch_messages.append(
                    build_messages(
                        r["question"],
                        arts,
                        max_chars_per_article=args.max_chars_per_article,
                    )
                )
                batch_records.append(r)

            if batch_messages:
                answers = llm.generate_batch(batch_messages, batch_size=len(batch_messages))
                for r, ans in zip(batch_records, answers):
                    r["answer"] = _normalize_answer(ans)
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
                    total_written += 1

            out.flush()
            log.info(
                "Progress: %d/%d chunks done",
                min(start + bs, len(pending)),
                len(pending),
            )

    log.info(
        "Done. %d answers written, %d skipped (no context) → %s",
        total_written, skipped_empty, args.out,
    )
    if skipped_empty:
        log.warning(
            "%d records had no resolvable articles — check corpus coverage "
            "or retrieval quality. They are saved with _no_context=True.",
            skipped_empty,
        )


if __name__ == "__main__":
    main()