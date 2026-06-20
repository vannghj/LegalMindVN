import json
import re
import sys

sys.path.insert(0, ".")
from src.retrieval.corpus import Corpus

corpus = Corpus.load()

records = []
with open("data/submission_retrieval.jsonl", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            records.append(json.loads(line))

_DIEU = re.compile(r"Điều\s+(\d+)")

hit, miss = 0, 0
miss_examples = []

for r in records:
    for field in r["relevant_articles"]:
        parts = field.split("|")
        if len(parts) < 3:
            miss += 1
            continue
        m = _DIEU.search(parts[2])
        if not m:
            miss += 1
            continue
        key = f"{parts[0]}_D{m.group(1)}"
        if key in corpus.id_to_idx:
            hit += 1
        else:
            miss += 1
            if len(miss_examples) < 10:
                miss_examples.append(key)

total = hit + miss
print(f"Coverage: {hit}/{total} ({100*hit/total:.1f}%)")
print(f"Miss count: {miss}")
if miss_examples:
    print("Miss examples:")
    for ex in miss_examples:
        print(f"  {ex}")
