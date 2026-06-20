import json

input_path = "data/submission.jsonl"
output_path = "data/submission.json"

records = []
with open(input_path, encoding="utf-8") as f:
    for line in f:
        if line.strip():
            records.append(json.loads(line))

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)

print(f"Done: {len(records)} records -> {output_path}")
