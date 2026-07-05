import json
import re
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from scipy.stats import mannwhitneyu

INPUT_JSON = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/mention_level_data.json"

MIN_N = 30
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

# ==============================
# Clean mention text
# ==============================
def clean_mention(text):
    text = re.sub(r"<mentioned_person>", "", text)
    text = re.sub(r"\|\s*image\s*:.*", "", text)
    return text.strip()

def normalize_source(source):
    s = source.lower()
    if "yahoo" in s:
        return "Yahoo News"
    if "fox" in s:
        return "Fox News"
    if "dailymail" in s or "daily mail" in s:
        return "Daily Mail"
    if "nypost" in s or "new york post" in s:
        return "New York Post"
    return None

# ==============================
# Main
# ==============================
def main():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    # source -> race -> sentiment list
    sentiment = {}

    total_mentions = 0

    for item in data:
        label = item.get("Label", {})
        mention = item.get("Mention", "")
        race = label.get("Race")
        source_raw = label.get("Source", "")

        if not race or race == "UNKNOWN" or not mention.strip():
            continue

        source = normalize_source(source_raw)
        if source is None:
            continue

        text = clean_mention(mention)
        compound = analyzer.polarity_scores(text)["compound"]

        sentiment.setdefault(source, {}).setdefault(race, []).append(compound)
        total_mentions += 1

    print(f"\nTOTAL MENTIONS ANALYZED (SELECTED SOURCES): {total_mentions}")

    # ==============================
    # One-vs-Rest per source
    # ==============================
    for source, race_dict in sentiment.items():
        print("\n" + "=" * 80)
        print(f"SOURCE: {source}")

        races = [r for r in race_dict if len(race_dict[r]) >= MIN_N]
        if len(races) < 2:
            print("Not enough races with sufficient sample size.")
            continue

        print("\nMean / Median Sentiment by Race:")
        for race in races:
            vals = race_dict[race]
            print(
                f"  {race:10s} n={len(vals):4d} | "
                f"mean={np.mean(vals):+.4f} | median={np.median(vals):+.4f}"
            )

        for race in races:
            race_vals = race_dict[race]
            other_vals = []

            for r2, vals2 in race_dict.items():
                if r2 != race:
                    other_vals.extend(vals2)

            if len(other_vals) < MIN_N:
                continue

            race_vals = np.asarray(race_vals)
            other_vals = np.asarray(other_vals)

            u, p = mannwhitneyu(
                race_vals,
                other_vals,
                alternative="two-sided",
                method="asymptotic"
            )

            delta = cliffs_delta_fast(race_vals, other_vals)
            effect = interpret_cliffs_delta(delta)
            p_str = "< 1e-300" if p == 0 else f"{p:.2e}"

            print(f"\n{race.upper()} vs ALL OTHER RACES")
            print(
                f"  {race:10s} n={len(race_vals):4d} | "
                f"mean={np.mean(race_vals):+.4f} | median={np.median(race_vals):+.4f}"
            )
            print(
                f"  others     n={len(other_vals):4d} | "
                f"mean={np.mean(other_vals):+.4f} | median={np.median(other_vals):+.4f}"
            )
            print(f"  p-value: {p_str}")
            print(f"  Cliff's Delta: {delta:.3f}")
            print(f"  Effect size: {effect}")

    print("\nDONE.")

if __name__ == "__main__":
    main()
