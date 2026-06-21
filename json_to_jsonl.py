"""Convert a JSON array file to JSONL (one object per line), or vice-versa-safe.

Usage:
    python scripts/json_to_jsonl.py --in data/questions.json --out data/questions.jsonl

Handles:
- a top-level JSON array  -> one line per element
- already-JSONL input     -> passes through (re-emits one object per line)
"""
import sys
import os
import json
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def load_any(path):
    """Load either a JSON array or a JSONL file into a list of objects."""
    with open(path, "r", encoding="utf-8") as f:
        # Peek at the first non-whitespace char to decide the format.
        while True:
            ch = f.read(1)
            if ch == "":
                return []          # empty file
            if not ch.isspace():
                break
        f.seek(0)
        if ch == "[":              # JSON array
            data = json.load(f)
            if not isinstance(data, list):
                raise ValueError("Top-level JSON is not an array.")
            return data
        # otherwise treat as JSONL
        records = []
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Malformed JSONL at line {i}: {e}") from e
        return records


def write_jsonl(records, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Convert JSON array <-> JSONL.")
    ap.add_argument("--in", dest="inp", required=True, help="input .json or .jsonl")
    ap.add_argument("--out", required=True, help="output .jsonl path")
    args = ap.parse_args()

    if not os.path.exists(args.inp):
        sys.exit(f"[ERROR] Input not found: {args.inp}")

    records = load_any(args.inp)
    write_jsonl(records, args.out)
    print(f"Wrote {len(records)} records -> {args.out}")


if __name__ == "__main__":
    main()
