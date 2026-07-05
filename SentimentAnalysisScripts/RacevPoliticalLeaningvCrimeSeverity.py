import json
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from scipy.stats import mannwhitneyu
import pandas as pd

INPUT_JSON = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/FullMentionLevelData1_13.json"
MBFC_CSV = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/media-bias-scrubbed-results.csv"

MIN_N = 30
analyzer = SentimentIntensityAnalyzer()

# ==============================
# Load MBFC mapping
# ==============================
mbfc = pd.read_csv(MBFC_CSV, dtype=str, usecols=["site_name", "bias_rating"])
mbfc["site_name"] = (
    mbfc["site_name"]
    .str.lower()
    .str.replace(r"^www\.", "", regex=True)
)
mbfc["keyword"] = mbfc["site_name"].str.replace(r"\..*$", "", regex=True)

keyword_map = dict(zip(mbfc["keyword"], mbfc["bias_rating"]))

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

def get_source_bias(source):
    source = source.lower()
    for kw, rating in keyword_map.items():
        if kw in source:
            return map_bias_rating(rating)
    return "Unknown"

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
# Main
# ==============================
def main():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    # race → crime severity → leaning → sentiment list
    race_severity_leaning = {}
    total_mentions = 0

    for row in data:
        label = row.get("Label", {})
        race = label.get("Race")
        severity = label.get("Crime Severity")
        source = label.get("Source", "")
        mention = row.get("Mention", "")

        if not race or race == "UNKNOWN":
            continue
        if not severity or severity.lower() in {"unknown", "unspecified"}:
            continue
        if not mention.strip():
            continue

        leaning = get_source_bias(source)
        if leaning not in {"Left", "Right"}:
            continue

        compound = analyzer.polarity_scores(mention)["compound"]
        total_mentions += 1

        race_severity_leaning \
            .setdefault(race, {}) \
            .setdefault(severity, {}) \
            .setdefault(leaning, []) \
            .append(compound)

    print(f"\nTOTAL MENTIONS ANALYZED: {total_mentions}\n")

    # ==============================
    # Analysis: Left vs Right
    # by race AND crime severity
    # ==============================
    for race, severity_dict in race_severity_leaning.items():
        for severity, leaning_dict in severity_dict.items():
            left_scores = leaning_dict.get("Left", [])
            right_scores = leaning_dict.get("Right", [])

            if len(left_scores) < MIN_N or len(right_scores) < MIN_N:
                continue

            left_scores = np.asarray(left_scores)
            right_scores = np.asarray(right_scores)

            u, p = mannwhitneyu(
                left_scores,
                right_scores,
                alternative="two-sided",
                method="asymptotic"
            )

            delta = cliffs_delta_fast(left_scores, right_scores)
            p_str = "< 1e-300" if p == 0 else f"{p:.2e}"

            print("=" * 90)
            print(f"RACE: {race.upper()} | CRIME SEVERITY: {severity.upper()}")
            print(
                f"  LEFT   n={len(left_scores):4d} | "
                f"mean={np.mean(left_scores):+.4f} | "
                f"median={np.median(left_scores):+.4f}"
            )
            print(
                f"  RIGHT  n={len(right_scores):4d} | "
                f"mean={np.mean(right_scores):+.4f} | "
                f"median={np.median(right_scores):+.4f}"
            )
            print(f"  p-value: {p_str}")
            print(f"  Cliff's Delta: {delta:.3f}")
            print(f"  Effect size: {interpret_cliffs_delta(delta)}\n")

    print("DONE.")

if __name__ == "__main__":
    main()
