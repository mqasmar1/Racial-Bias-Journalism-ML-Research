import os
import json
from glob import glob
from collections import Counter, defaultdict

# =====================
# CONFIGURATION
# =====================
# Folder containing all your article JSON files (local path)
INPUT_FOLDER = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection"

# Sources we want to analyze
SOURCE_MAP = {
    "fox": ["foxnews.com", "www.foxnews.com", "fox.com", "fox"],
    "yahoo": ["yahoo.com", "news.yahoo.com", "finance.yahoo.com", "sports.yahoo.com", "yahoo."],
    "nypost": ["nypost.com", "www.nypost.com"],
    "cbs": ["cbsnews.com", "www.cbsnews.com", "cbs.com"],
}

# =====================
# HELPER FUNCTIONS
# =====================
def load_json(path):
    """Load JSON file containing either an object or a list."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
        return data if isinstance(data, list) else [data]

def detect_source(article):
    """Return normalized source key (fox, yahoo, nypost, cbs) or None."""
    domain = (
        article.get("source_domain")
        or article.get("domain")
        or article.get("url")
        or ""
    ).lower()

    for key, patterns in SOURCE_MAP.items():
        if any(p in domain for p in patterns):
            return key
    return None

# =====================
# MAIN FUNCTION
# =====================
def main():
    all_files = glob(os.path.join(INPUT_FOLDER, "*.json"))
    print(f"Found {len(all_files)} JSON files. Processing...")

    overall_crime_counter = Counter()
    crime_by_source = defaultdict(Counter)
    article_count_by_source = Counter()

    for path in all_files:
        try:
            articles = load_json(path)
            for art in articles:
                crime = (art.get("crime_type") or "").strip()
                if not crime:
                    continue

                overall_crime_counter[crime] += 1

                source = detect_source(art)
                if source:
                    crime_by_source[source][crime] += 1
                    article_count_by_source[source] += 1

        except Exception as e:
            print(f"Error reading {path}: {e}")

    # ============================
    # OUTPUT RESULTS
    # ============================

    total_crime_articles = sum(overall_crime_counter.values())

    print("\n============================")
    print("TOP 5 CRIME TYPES OVERALL")
    print(f"(Total crime-labeled articles: {total_crime_articles})")
    print("============================")
    for crime, count in overall_crime_counter.most_common(5):
        pct = (count / total_crime_articles) * 100 if total_crime_articles > 0 else 0
        print(f"{crime:30} {count}  ({pct:.2f}%)")

    print("\n============================")
    print("TOP 5 CRIME TYPES PER SOURCE")
    print("============================")
    for source in ["fox", "yahoo", "nypost", "cbs"]:
        total_articles = article_count_by_source[source]
        print(f"\n--- {source.upper()} (Total crime-labeled: {total_articles}) ---")

        if total_articles == 0:
            print("No articles found.")
            continue

        top5 = crime_by_source[source].most_common(5)
        for crime, count in top5:
            pct = (count / total_articles) * 100
            print(f"{crime:30} {count}  ({pct:.2f}%)")

    print("\nDone.")

# =====================
# ENTRY POINT
# =====================
if __name__ == "__main__":
    main()
