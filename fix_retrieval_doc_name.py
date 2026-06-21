"""Patch an already-generated retrieval JSONL in place, fixing the broken
doc_name string for Nghị định 44/2016/NĐ-CP, without re-running retrieval.

Works on both relevant_docs ("mã|tên") and relevant_articles ("mã|tên|điều")
fields, replacing the old broken name with the correct one wherever it
appears as a substring.

Usage:
    python scripts/fix_retrieval_doc_name.py --in data/submission_retrieval.jsonl
(overwrites the file in place; pass --out to write elsewhere instead)
"""
import sys
import os
import json
import argparse

OLD_NAMES = [
    "Luật 44/2016/NĐ-CP",
    "Luật 44/2016/ND-CP",
]

NEW_NAME = (
    "Nghị định 44/2016/NĐ-CP Nghị định quy định chi tiết một số điều của "
    "Luật an toàn, vệ sinh lao động về hoạt động kiểm định kỹ thuật an toàn "
    "lao động, huấn luyện an toàn, vệ sinh lao động và quan trắc môi trường "
    "lao động"
)


def fix_field_list(values):
    fixed = []
    for v in values:
        new_v = v
        for old in OLD_NAMES:
            new_v = new_v.replace(old, NEW_NAME)
        fixed.append(new_v)
    return fixed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", default=None, help="default: overwrite --in")
    args = ap.parse_args()

    out_path = args.out or args.inp

    if not os.path.exists(args.inp):
        sys.exit(f"[ERROR] File not found: {args.inp}")

    total = 0
    touched = 0
    out_lines = []

    with open(args.inp, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            r = json.loads(line)
            before = json.dumps(r, ensure_ascii=False)

            if "relevant_docs" in r:
                r["relevant_docs"] = fix_field_list(r["relevant_docs"])
            if "relevant_articles" in r:
                r["relevant_articles"] = fix_field_list(r["relevant_articles"])
            # Also patch citations that may already be baked into a generated answer.
            if r.get("answer"):
                new_answer = r["answer"]
                for old in OLD_NAMES:
                    new_answer = new_answer.replace(old, NEW_NAME)
                r["answer"] = new_answer

            after = json.dumps(r, ensure_ascii=False)
            if after != before:
                touched += 1
            out_lines.append(after)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")

    print(f"Checked {total} records, patched {touched} of them -> {out_path}")


if __name__ == "__main__":
    main()
