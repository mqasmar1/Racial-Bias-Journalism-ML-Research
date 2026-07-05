import os
import json
from glob import glob
from collections import Counter

# =====================
# CONFIGURATION
# =====================
# Folder containing all your article JSON files (local path)
FOLDER_PATH = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection"

# Define normalization mapping
SOURCE_NORMALIZATION = {
    "fox32chicago.com": "foxnews.com",
    "fox35orlando.com": "foxnews.com",
    "fox26houston.com": "foxnews.com",
    "fox4news.com": "foxnews.com",
    "Fox News": "foxnews.com",
    "news.yahoo.com": "yahoo.com",
    "nypost.com": "New York Post",
    "nydailynews.com": "New York Daily News",
    # Add more mappings as needed
}

# =====================
# LOAD ARTICLES
# =====================
all_articles = []
json_files = glob(os.path.join(FOLDER_PATH, "*.json"))

for file in json_files:
    try:
        # Attempt to load as normal JSON
        with open(file, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                all_articles.extend(data)
            else:
                all_articles.append(data)
    except json.JSONDecodeError:
        # Handle JSONL (line-delimited JSON)
        with open(file, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if line:
                    try:
                        all_articles.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        print(f"Skipping line {line_num} in {file} due to error: {e}")

print(f"Total articles loaded: {len(all_articles)}")

# =====================
# ANALYSIS
# =====================
# Normalize sources
sources = [
    SOURCE_NORMALIZATION.get(article.get("source", "Unknown").strip(),
                             article.get("source", "Unknown").strip())
    for article in all_articles
]

# Count articles by normalized source
source_counts = Counter(sources)

print(f"Number of unique sources after normalization: {len(source_counts)}")
print("Top 10 sources by article count:")
for source, count in source_counts.most_common(10):
    print(source)
for source, count in source_counts.most_common(10):
    print(count)