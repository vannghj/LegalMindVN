"""Scan the full corpus for suspicious doc_name values so broken entries like
the 44/2016/NĐ-CP one (doc_name="Luật 44/2016/NĐ-CP", missing the trích yếu)
don't silently stay broken elsewhere in the corpus.

Flags a doc_id as suspicious if:
  - its doc_name is unusually short (likely missing the trích yếu / summary)
  - its doc_name's leading "loại văn bản" word doesn't match what the doc_id
    suffix implies (e.g. doc_id ends in ND-CP/NĐ-CP but name starts with "Luật")
  - doc_name is literally just "<Loại> <mã>" with nothing else after it

Usage:
    python scripts/audit_doc_names.py [--path data/processed/articles.jsonl]
"""
import sys
import os
import re
import json
import argparse
from collections import defaultdict

# doc_id suffix -> expected leading word(s) in doc_name (any one of these is OK)
SUFFIX_EXPECTED = {
    "ND-CP": ["Nghị định"],
    "NĐ-CP": ["Nghị định"],
    "TT-BTC": ["Thông tư"],
    "TT-BKHDT": ["Thông tư"],
    "QH14": ["Luật", "Bộ luật"],
    "QH15": ["Luật", "Bộ luật"],
    "QH13": ["Luật", "Bộ luật"],
    "QH12": ["Luật", "Bộ luật"],
    "QH11": ["Luật", "Bộ luật"],
}

# Minimum length a healthy doc_name should have (loại + mã + trích yếu).
# Anything shorter almost certainly means the trích yếu is missing.
MIN_HEALTHY_LEN = 40


def expected_words_for(doc_id: str):
    for suffix, words in SUFFIX_EXPECTED.items():
        if doc_id.endswith(suffix):
            return words
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=os.path.join("data", "processed", "articles.jsonl"))
    ap.add_argument("--min-len", type=int, default=MIN_HEALTHY_LEN)
    args = ap.parse_args()

    if not os.path.exists(args.path):
        sys.exit(f"[ERROR] File not found: {args.path}")

    seen = {}  # doc_id -> doc_name (first occurrence; should be identical for all articles of that doc)
    inconsistent = defaultdict(set)  # doc_id -> set of differing doc_names found
    total = 0

    with open(args.path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            a = json.loads(line)
            doc_id = a.get("doc_id", "")
            doc_name = a.get("doc_name", "")
            if doc_id not in seen:
                seen[doc_id] = doc_name
            elif seen[doc_id] != doc_name:
                inconsistent[doc_id].add(seen[doc_id])
                inconsistent[doc_id].add(doc_name)

    print(f"Scanned {total} articles across {len(seen)} distinct documents.\n")

    problems = []
    for doc_id, doc_name in sorted(seen.items()):
        issues = []

        if len(doc_name) < args.min_len:
            issues.append(f"too short ({len(doc_name)} chars) — likely missing trích yếu")

        expected = expected_words_for(doc_id)
        if expected and not any(doc_name.startswith(w) for w in expected):
            issues.append(f"loại văn bản mismatch — doc_id suggests {expected}, "
                          f"but name starts with {doc_name.split()[0] if doc_name else '(empty)'!r}")

        # Catches the exact pattern we found: name == "<Loại> <mã>" with nothing else
        if re.fullmatch(r"(Luật|Bộ luật|Nghị định|Thông tư)\s+\S+", doc_name.strip()):
            issues.append("name is just '<Loại văn bản> <mã>' — trích yếu missing entirely")

        if issues:
            problems.append((doc_id, doc_name, issues))

    if not problems:
        print("No suspicious doc_name entries found. Corpus looks clean.")
    else:
        print(f"Found {len(problems)} document(s) with suspicious doc_name:\n")
        for doc_id, doc_name, issues in problems:
            print(f"  doc_id: {doc_id}")
            print(f"  doc_name: {doc_name!r}")
            for issue in issues:
                print(f"    - {issue}")
            print()

    if inconsistent:
        print(f"\nWARNING: {len(inconsistent)} doc_id(s) have INCONSISTENT doc_name "
              f"across their own articles (should be identical for every article "
              f"of the same document):\n")
        for doc_id, names in inconsistent.items():
            print(f"  doc_id: {doc_id}")
            for n in names:
                print(f"    - {n!r}")
            print()


if __name__ == "__main__":
    main()