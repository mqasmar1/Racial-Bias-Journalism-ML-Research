import json
import re
import os
import numpy as np
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from scipy.stats import mannwhitneyu

INPUT_JSON = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/mention_level_data.json"
PLOT_FOLDER = "PairwiseWhiteVsOthersGraphs"
MIN_N = 30
WHITE_RACE = "white"

# make sure folder exists
os.makedirs(PLOT_FOLDER, exist_ok=True)

analyzer = SentimentIntensityAnalyzer()

# ==============================
# Cliff's Delta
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
# Clean mention text
# ==============================
def clean_mention(text):
    text = re.sub(r"<mentioned_person>", "", text)
    text = re.sub(r"\|\s*image\s*:.*", "", text)
    return text.strip()

# ==============================
# Main
# ==============================
def main():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    sentiment_data = {}

    # ---- Compute sentiment per crime type and race ----
    for item in data:
        label = item.get("Label", {})
        mention = item.get("Mention", "")
        race = label.get("Race")
        crime_type = label.get("Crime Type", "UNKNOWN")

        if not race or race == "UNKNOWN" or not mention.strip():
            continue

        text = clean_mention(mention)
        compound = analyzer.polarity_scores(text)["compound"]

        sentiment_data.setdefault(crime_type, {}).setdefault(race, []).append(compound)

    print(f"TOTAL CRIME TYPES ANALYZED: {len(sentiment_data)}\n")

    # ---- Pairwise White vs Others ----
    for crime_type, race_dict in sentiment_data.items():
        if WHITE_RACE not in race_dict or len(race_dict[WHITE_RACE]) < MIN_N:
            continue

        white_vals = race_dict[WHITE_RACE]

        for other_race, other_vals in race_dict.items():
            if other_race == WHITE_RACE or len(other_vals) < MIN_N:
                continue

            # ---- Mann-Whitney U test & Cliff's delta ----
            u, p = mannwhitneyu(white_vals, other_vals, alternative="two-sided")
            delta = cliffs_delta_fast(white_vals, other_vals)
            effect = interpret_cliffs_delta(delta)

            print("="*80)
            print(f"CRIME TYPE: {crime_type}")
            print(f"{WHITE_RACE.upper()} vs {other_race.upper()}")
            print(f"  {WHITE_RACE:10s} n={len(white_vals)} | mean={np.mean(white_vals):+.4f} | median={np.median(white_vals):+.4f}")
            print(f"  {other_race:10s} n={len(other_vals)} | mean={np.mean(other_vals):+.4f} | median={np.median(other_vals):+.4f}")
            print(f"  p-value: {p:.2e}")
            print(f"  Cliff's Delta: {delta:.3f}")
            print(f"  Effect size: {effect}")

            # ---- Save violin plot if significant & non-negligible ----
            if p < 0.05 and effect != "negligible":
                plt.figure(figsize=(8,5))
                plt.violinplot([white_vals, other_vals], showmeans=True, showmedians=True)
                plt.xticks([1,2], [WHITE_RACE.upper(), other_race.upper()])
                plt.ylabel("VADER Compound Sentiment")
                plt.title(f"{WHITE_RACE.upper()} vs {other_race.upper()} | {crime_type}")
                plt.axhline(0, linestyle="--", color="gray", linewidth=1)
                plt.tight_layout()

                # sanitize filename
                safe_crime_type = re.sub(r'[\\/*?:"<>|]', "_", crime_type)
                filename = f"{safe_crime_type}_{WHITE_RACE}_vs_{other_race}.png"
                plt.savefig(os.path.join(PLOT_FOLDER, filename))
                plt.close()

    print("\nDONE. Plots saved in:", PLOT_FOLDER)

if __name__ == "__main__":
    main()
