import json


def _fix(s):
    # Corpus stores "ND-CP" (no Đ); the grader's gold uses "NĐ-CP".
    # Normalize everywhere it can appear: doc_id, doc_name.
    # Use a targeted replace so we don't touch unrelated text.
    return s.replace("ND-CP", "NĐ-CP")


def doc_field(article):
    return f"{_fix(article['doc_id'])}|{_fix(article['doc_name'])}"


def article_field(article):
    return f"{_fix(article['doc_id'])}|{_fix(article['doc_name'])}|{article['article']}"


def build_record(qid, question, retrieved, answer=""):
    """retrieved: list of corpus article dicts (already ranked, already cut to the
    set we want to submit). relevant_docs is the de-duplicated set of their docs,
    preserving rank order."""
    seen_docs = []
    docs = []
    for a in retrieved:
        d = doc_field(a)
        if d not in seen_docs:
            seen_docs.append(d)
            docs.append(d)
    return {
        "id": qid,
        "question": question,
        "answer": answer,
        "relevant_docs": docs,
        "relevant_articles": [article_field(a) for a in retrieved],
    }


def write_submission(records, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")