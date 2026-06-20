import json

records = []
with open("data/submission_retrieval.jsonl", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            records.append(json.loads(line))

print(f"Total records: {len(records)}")
print()
for r in records[:3]:
    print(f"--- Record id={r['id']} ---")
    print(f"  question: {r['question'][:80]}")
    print(f"  relevant_articles ({len(r['relevant_articles'])}):")
    for a in r['relevant_articles']:
        print(f"    {a}")
    print()
