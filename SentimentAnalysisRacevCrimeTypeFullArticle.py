import json
import numpy as np
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from scipy.stats import mannwhitneyu
from itertools import combinations

INPUT_JSON = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/FullData_with_raceNew.json"

analyzer = SentimentIntensityAnalyzer()

# ------------------------------
# Cliff's Delta
# ------------------------------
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
# Main
# ==============================
def main():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    sentiment_data = {}
    total_articles = 0

    # ---- Compute sentiment ONCE ----
    for article in data:
        race = article.get("Race")
        crime_type = article.get("crime_type", "UNKNOWN")
        text = article.get("content", "")

        if not race or race == "UNKNOWN" or not text.strip():
            continue

        compound = analyzer.polarity_scores(text)["compound"]
        total_articles += 1

        sentiment_data.setdefault(crime_type, {}).setdefault(race, []).append(compound)

    print(f"\nTOTAL ARTICLES ANALYZED: {total_articles}\n")

    MIN_N = 30

    # ---- Plot + stats ----
    for crime_type, race_dict in sentiment_data.items():
        if len(race_dict) < 2:
            continue

        print("=" * 80)
        print(f"CRIME TYPE: {crime_type}")

        # ---- Mean / Median summary ----
        print("\nMean / Median Sentiment by Race:")
        for race, scores in race_dict.items():
            if len(scores) < MIN_N:
                continue
            mean_val = np.mean(scores)
            median_val = np.median(scores)
            print(f"  {race:10s} n={len(scores):4d} | mean={mean_val:+.4f} | median={median_val:+.4f}")

        # ---- Violin plot ----
        races = [r for r in race_dict if len(race_dict[r]) >= MIN_N]
        values = [race_dict[r] for r in races]

        if len(races) >= 2:
            plt.figure(figsize=(10, 6))
            plt.violinplot(values, showmeans=True, showmedians=True)
            plt.xticks(range(1, len(races) + 1), races, rotation=30)
            plt.ylabel("VADER Compound Sentiment")
            plt.title(f"Crime Type: {crime_type}")
            plt.axhline(0, linestyle="--", linewidth=1)
            plt.tight_layout()
            plt.show(block=False)
            plt.pause(0.1)
            plt.close()

        # ---- Pairwise tests ----
        for a, b in combinations(races, 2):
            x = race_dict[a]
            y = race_dict[b]

            if len(x) < MIN_N or len(y) < MIN_N:
                continue

            u, p = mannwhitneyu(x, y, alternative="two-sided")
            delta = cliffs_delta_fast(x, y)

            print(f"\n{a} (n={len(x)}) vs {b} (n={len(y)})")
            print(f"  p-value: {p:.6f}")
            print(f"  Cliff's Delta: {delta:.3f}")
            print(f"  Effect size: {interpret_cliffs_delta(delta)}")

    print("\nDONE.")

if __name__ == "__main__":
    main()
