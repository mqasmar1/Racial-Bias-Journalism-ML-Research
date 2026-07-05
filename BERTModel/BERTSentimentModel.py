import json
import re
import os
import numpy as np
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
from scipy.stats import mannwhitneyu
import torch

INPUT_JSON = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/FullMentionLevelData1_14.json"

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

MIN_N = 30

# ==============================
# Cliff's Delta (vectorized)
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
# Clean mention
# ==============================
def clean_mention(text):
    text = re.sub(r"<mentioned_person>", "", text)
    text = re.sub(r"\|\s*image\s*:.*", "", text)
    return text.strip()

# ==============================
# RoBERTa sentiment
# ==============================
def get_roberta_sentiment(text):
    encoded = tokenizer(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        output = model(**encoded)
    scores = output.logits[0].numpy()
    probs = softmax(scores)
    neg, neu, pos = probs
    return pos - neg

# ==============================
# Main
# ==============================
def main():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    sentiment_data = {}
    total_mentions = 0

    print(f"TOTAL MENTIONS IN INPUT FILE: {len(data)}")

    # ---- Compute sentiment once (WITH PROGRESS) ----
    for i, item in enumerate(data, 1):
        label = item.get("Label", {})
        mention = item.get("Mention", "")

        race = label.get("Race")
        crime_type = label.get("Crime Type", "UNKNOWN")

        if not race or race == "UNKNOWN" or not mention.strip():
            continue

        text = clean_mention(mention)
        score = get_roberta_sentiment(text)
        total_mentions += 1

        sentiment_data.setdefault(crime_type, {}).setdefault(race, []).append(score)

        # Progress update every 1000
        if i % 1000 == 0:
            print(f"Processed {i} / {len(data)} mentions")

    print(f"\nTOTAL MENTIONS ANALYZED: {total_mentions}\n")

    # ---- One-vs-Rest Analysis ----
    for crime_type, race_dict in sentiment_data.items():
        if len(race_dict) < 2:
            continue

        print("=" * 80)
        print(f"CRIME TYPE: {crime_type}")

        # ---- Mean / Median summary ----
        print("\nMean / Median Sentiment by Race (Mentions):")
        for race, scores in race_dict.items():
            if len(scores) < MIN_N:
                continue
            print(
                f"  {race:10s} n={len(scores):4d} | "
                f"mean={np.mean(scores):+.4f} | median={np.median(scores):+.4f}"
            )

        # ---- One-vs-Rest Tests ----
        races = [r for r in race_dict if len(race_dict[r]) >= MIN_N]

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
            effect_size = interpret_cliffs_delta(delta)

            print(f"\n{race.upper()} vs ALL OTHER RACES")
            print(
                f"  {race:10s} n={len(race_vals):4d} | "
                f"mean={np.mean(race_vals):+.4f} | median={np.median(race_vals):+.4f}"
            )
            print(
                f"  others     n={len(other_vals):4d} | "
                f"mean={np.mean(other_vals):+.4f} | median={np.median(other_vals):+.4f}"
            )
            print(f"  p-value: {p:.2e}")
            print(f"  Cliff's Delta: {delta:.3f}")
            print(f"  Effect size: {effect_size}")

    print("\nDONE.")

if __name__ == "__main__":
    main()