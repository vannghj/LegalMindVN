"""One-off fix: repair the broken doc_name for Nghị định 44/2016/NĐ-CP.

The corpus was built with doc_name="Luật 44/2016/ND-CP" (or "...NĐ-CP") for
this decree, missing the document type and the trích yếu (summary) entirely.
This script finds every article whose doc_id matches 44/2016 (regardless of
NĐ-CP/ND-CP spelling) and overwrites its doc_name with the correct one.

Usage:
    python scripts/fix_doc_name.py --path data/processed/articles.jsonl
"""
import sys
import os
import json
import argparse

CORRECT_NAME = (
    "Nghị định 44/2016/NĐ-CP Nghị định quy định chi tiết một số điều của "
    "Luật an toàn, vệ sinh lao động về hoạt động kiểm định kỹ thuật an toàn "
    "lao động, huấn luyện an toàn, vệ sinh lao động và quan trắc môi trường "
    "lao động"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=os.path.join("data", "processed", "articles.jsonl"))
    args = ap.parse_args()

    if not os.path.exists(args.path):
        sys.exit(f"[ERROR] File not found: {args.path}")

    fixed = 0
    total = 0
    out_lines = []

    with open(args.path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            a = json.loads(line)
            # Match both "44/2016/ND-CP" and "44/2016/NĐ-CP" doc_id spellings.
            doc_id = a.get("doc_id", "")
            if doc_id.replace("NĐ-CP", "ND-CP").startswith("44/2016/ND-CP"):
                if a.get("doc_name") != CORRECT_NAME:
                    a["doc_name"] = CORRECT_NAME
                    fixed += 1
            out_lines.append(json.dumps(a, ensure_ascii=False))

    with open(args.path, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")

    print(f"Checked {total} articles, fixed doc_name on {fixed} of them.")
    if fixed == 0:
        print("WARNING: nothing matched. Check doc_id spelling with:")
        print("  python -c \"import json; "
              "[print(json.loads(l)['doc_id']) for l in open(r'%s', encoding='utf-8') "
              "if '44/2016' in l]\"" % args.path)


if __name__ == "__main__":
    main()
