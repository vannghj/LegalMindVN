import json

path = "data/R2AIStage1DATA.json"

with open(path, encoding="utf-8") as f:
    raw = f.read(500)

print("=== First 500 chars ===")
print(raw)
print()

# Try parsing as normal JSON
try:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        print(f"Format: JSON array with {len(data)} items")
        print("First item keys:", list(data[0].keys()) if data else "empty")
    elif isinstance(data, dict):
        print(f"Format: JSON object with keys: {list(data.keys())[:10]}")
except Exception as e:
    print(f"Not valid JSON: {e}")
