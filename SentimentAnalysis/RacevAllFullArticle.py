import json
import numpy as np
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from scipy.stats import mannwhitneyu

INPUT_JSON = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/FullData_with_raceNew.json"

analyzer = SentimentIntensityAnalyzer()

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

    # ---- One-vs-Rest Analysis ----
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
            print(
                f"  {race:10s} n={len(scores):4d} | "
                f"mean={np.mean(scores):+.4f} | median={np.median(scores):+.4f}"
            )

        # ---- Violin plot (all races with enough data) ----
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

        # ---- One-vs-Rest Tests ----
        for race in races:
            race_vals = race_dict[race]

            other_vals = []
            for r2, vals2 in race_dict.items():
                if r2 != race:
                    other_vals.extend(vals2)

            if len(race_vals) < MIN_N or len(other_vals) < MIN_N:
                continue

            u, p = mannwhitneyu(race_vals, other_vals, alternative="two-sided")
            delta = cliffs_delta_fast(race_vals, other_vals)

            print(f"\n{race.upper()} vs ALL OTHER RACES")
            print(
                f"  {race:10s} n={len(race_vals):4d} | "
                f"mean={np.mean(race_vals):+.4f} | median={np.median(race_vals):+.4f}"
            )
            print(
                f"  others     n={len(other_vals):4d} | "
                f"mean={np.mean(other_vals):+.4f} | median={np.median(other_vals):+.4f}"
            )
            print(f"  p-value: {p:.6f}")
            print(f"  Cliff's Delta: {delta:.3f}")
            print(f"  Effect size: {interpret_cliffs_delta(delta)}")

    print("\nDONE.")

if __name__ == "__main__":
    main()
