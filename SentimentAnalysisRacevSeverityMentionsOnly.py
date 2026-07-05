import json
import os
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from scipy.stats import mannwhitneyu
import matplotlib.pyplot as plt
import seaborn as sns

INPUT_JSON = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/FullMentionLevelData1_14.json"

analyzer = SentimentIntensityAnalyzer()
MIN_N = 30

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
# Build sentiment by severity
# ==============================
def build_sentiment(data, severity):
    sentiment = {}
    total_mentions = 0

    for row in data:
        label = row.get("Label", {})
        race = label.get("Race")
        crime_severity = label.get("Crime Severity", "").lower()
        mention = row.get("Mention", "")

        if not race or race == "UNKNOWN":
            continue
        if crime_severity != severity:
            continue
        if not mention.strip():
            continue

        compound = analyzer.polarity_scores(mention)["compound"]
        total_mentions += 1
        sentiment.setdefault(race, []).append(compound)

    return sentiment, total_mentions

# ==============================
# One-vs-Rest analysis with plotting
# ==============================
PLOT_FOLDER = "RacevSeverityGraphs"
os.makedirs(PLOT_FOLDER, exist_ok=True)

def analyze_one_vs_rest(sentiment, total, severity):
    print("\n" + "=" * 80)
    print(f"CRIME SEVERITY: {severity.upper()}")
    print(f"TOTAL MENTIONS ANALYZED: {total}")

    races = [r for r in sentiment if len(sentiment[r]) >= MIN_N]

    for race in races:
        race_vals = sentiment[race]

        other_vals = []
        for r2, vals2 in sentiment.items():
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
        effect_size = interpret_cliffs_delta(delta)
        p_str = "< 1e-300" if p == 0 else f"{p:.2e}"

        print(f"\n{race.upper()} vs ALL OTHER RACES")
        print(
            f"  {race:<10} n={len(race_vals):4d} | "
            f"mean={np.mean(race_vals):+.4f} | "
            f"median={np.median(race_vals):+.4f}"
        )
        print(
            f"  others     n={len(other_vals):4d} | "
            f"mean={np.mean(other_vals):+.4f} | "
            f"median={np.median(other_vals):+.4f}"
        )
        print(f"  p-value: {p_str}")
        print(f"  Cliff's Delta: {delta:.3f}")
        print(f"  Effect size: {effect_size}")

        # ==============================
        # Violin plot for significant results
        # ==============================
        '''if p < 0.05 and effect_size != "negligible":
            plt.figure(figsize=(6, 5))
            sns.violinplot(
                data=[race_vals, other_vals],
                palette=["skyblue", "salmon"]
            )
            plt.xticks([0, 1], [race, "Others"])
            plt.ylabel("VADER Compound Sentiment")
            plt.title(f"{race} vs Others - {severity.capitalize()} Severity")
            plt.tight_layout()
            plt.savefig(os.path.join(PLOT_FOLDER, f"{severity}_{race}_violin.png"))
            plt.close() '''

# ==============================
# Main
# ==============================
def main():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    for severity in ["fatal", "serious", "minor"]:
        sentiment, total = build_sentiment(data, severity)
        if total >= MIN_N:
            analyze_one_vs_rest(sentiment, total, severity)

    print("\nDONE.")

if __name__ == "__main__":
    main()
