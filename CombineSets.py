import os
import json

ROOT_FOLDER = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/NewData"
OUTPUT_FILE = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/NewData/CombinedSets1_14.json"

all_articles = []

print("Scanning folders recursively...")

# Collect all JSON/JSONL files
json_files = []
for root, dirs, files in os.walk(ROOT_FOLDER):
    for filename in files:
        if filename.lower().endswith(".json") or filename.lower().endswith(".jsonl"):
            json_files.append(os.path.join(root, filename))

print(f"Found {len(json_files)} JSON/JSONL files.\n")

# =====================
# LOAD AND COMBINE
# =====================
for file in json_files:
    print(f"Processing: {file}")
    try:
        # Try standard JSON first
        with open(file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            all_articles.extend(data)
        else:
            all_articles.append(data)

    except json.JSONDecodeError:
        # Fallback to JSONL (line-delimited JSON)
        print("  -> Reading as JSONL")
        with open(file, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    all_articles.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"    Skipping invalid line {line_num}")

# =====================
# SAVE COMBINED FILE
# =====================
print(f"\nTotal articles combined: {len(all_articles)}")
print(f"Saving final combined file to: {OUTPUT_FILE}")

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(all_articles, f, indent=2, ensure_ascii=False)

print("Done!")
