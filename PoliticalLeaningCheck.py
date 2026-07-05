import json
import pandas as pd
from collections import Counter

# --- Input files --- #
ARTICLES_FILE = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/CombinedSets1_14NODUPLICATES.json"
MBFC_CSV = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/media-bias-scrubbed-results.csv"

# --- Load MBFC CSV --- #
mbfc = pd.read_csv(MBFC_CSV, dtype=str, usecols=["site_name", "bias_rating"])
mbfc["site_name"] = mbfc["site_name"].str.lower().str.replace(r"^www\.", "", regex=True)
# create keyword map: domain without TLD -> bias_rating
mbfc["keyword"] = mbfc["site_name"].str.replace(r"\..*$", "", regex=True)
keyword_map = dict(zip(mbfc["keyword"], mbfc["bias_rating"]))

# --- Map bias_rating to Left / Center / Right --- #
def map_bias_rating(rating):
    try:
        rating = float(rating)
    except (ValueError, TypeError):
        return "Unknown"
    if rating < -10:
        return "Left"
    elif rating > 10:
        return "Right"
    else:
        return "Center"

# --- Classify article --- #
def get_article_bias(article):
    url = article.get("url", "").lower()
    for kw, rating in keyword_map.items():
        if kw in url:
            return map_bias_rating(rating)
    return "Unknown"

# --- Load articles --- #
with open(ARTICLES_FILE, "r", encoding="utf-8") as f:
    articles = json.load(f)

# --- Classify and count --- #
counter = Counter()
for art in articles:
    bias = get_article_bias(art)
    art["bias"] = bias  # optionally add bias field
    counter[bias] += 1

# --- Output results --- #
total_articles = len(articles)
print(f"Total articles: {total_articles}\n")
print(f"{'Bias':<10} {'Count':<10} {'Percentage'}")
print("-"*35)
for bias, count in counter.most_common():
    pct = (count / total_articles) * 100 if total_articles > 0 else 0
    print(f"{bias:<10} {count:<10} {pct:.2f}%")
