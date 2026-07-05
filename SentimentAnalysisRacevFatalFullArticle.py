import json
import numpy as np
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from scipy.stats import mannwhitneyu
from itertools import combinations

INPUT_JSON = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/FullData_with_raceNew.json"

analyzer = SentimentIntensityAnalyzer()

# ==============================
# Fast Cliff's Delta
# ==============================
def cliffs_delta_fast(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    if len(x) == 0 or len(y) == 0:
        return None
    return (np.sum(x[:, None] > y) - np.sum(x[:, None] < y)) / (len(x) * len(y))

def interpret_cliffs_delta(delta):
    if delta is None:
        return "N/A"
    d = abs(delta)
    if d < 0.147:
        return "negligible"
    elif d < 0.33:
        return "small"
    elif d < 0.474:
        return "medium"
    else:
        return "large"

# ==============================
# Build sentiment data for serious crimes
# ==============================
def build_serious_sentiment(data):
    serious_sentiment = {}
    total_articles = 0

    for article in data:
        race = article.get("Race")
        text = article.get("content", "")
        crime_severity = article.get("crime_severity", "").lower()

        if not race or race == "UNKNOWN" or not text.strip():
            continue

        if crime_severity != "serious":
            continue  # only serious crimes

        compound = analyzer.polarity_scores(text)["compound"]
        total_articles += 1

        serious_sentiment.setdefault(race, []).append(compound)

    return serious_sentiment, total_articles

# ==============================
# Plot and stats for serious crimes
# ==============================
def analyze_serious_sentiment(serious_sentiment, total_articles):
    print(f"\nTOTAL serious ARTICLES ANALYZED: {total_articles}\n")

    # ---- Mean / Median per race ----
    print("Mean / Median Sentiment by Race:")
    for race, scores in serious_sentiment.items():
        if len(scores) == 0:
            continue
        mean_val = np.mean(scores)
        median_val = np.median(scores)
        print(f"  {race:<10} n={len(scores):>4} | mean={mean_val:.4f} | median={median_val:.4f}")

    races = list(serious_sentiment.keys())
    values = [serious_sentiment[r] for r in races]

    # ---- Violin plot ----
    plt.figure(figsize=(10, 6))
    plt.violinplot(values, showmeans=True, showmedians=True)
    plt.xticks(range(1, len(races) + 1), races, rotation=30)
    plt.ylabel("VADER Compound Sentiment")
    plt.title("Sentiment by Race for serious Crimes")
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.tight_layout()
    plt.show()

    # ---- Pairwise statistics ----
    print("\n" + "=" * 80)
    print("STATISTICAL COMPARISONS FOR serious CRIMES")

    MIN_N = 30
    for a, b in combinations(races, 2):
        x = serious_sentiment[a]
        y = serious_sentiment[b]

        if len(x) < MIN_N or len(y) < MIN_N:
            continue

        u, p = mannwhitneyu(x, y, alternative="two-sided")
        delta = cliffs_delta_fast(x, y)

        print(f"\n{a} (n={len(x)}) vs {b} (n={len(y)})")
        print(f"  p-value: {p:.6f}")
        print(f"  Cliff's Delta: {delta:.3f}")
        print(f"  Effect size: {interpret_cliffs_delta(delta)}")

# ==============================
# Main
# ==============================
def main():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    serious_sentiment, total_serious = build_serious_sentiment(data)
    analyze_serious_sentiment(serious_sentiment, total_serious)

    print("\nDONE.")

if __name__ == "__main__":
    main()
