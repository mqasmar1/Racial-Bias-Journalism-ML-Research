import json
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

INPUT_JSON = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/FullMentionLevelData1_13.json"
MIN_N = 30

analyzer = SentimentIntensityAnalyzer()

def main():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    # race -> city -> crime -> sentiment list
    race_city_crime = {}
    total_mentions = 0

    for row in data:
        label = row.get("Label", {})
        race = label.get("Race")
        city = label.get("City")
        crime = label.get("Crime Type")
        mention = row.get("Mention", "")

        if not race or race == "UNKNOWN":
            continue
        if not city or not crime:
            continue
        if not mention.strip():
            continue

        compound = analyzer.polarity_scores(mention)["compound"]
        total_mentions += 1

        race_city_crime \
            .setdefault(race, {}) \
            .setdefault(city, {}) \
            .setdefault(crime, []) \
            .append(compound)

    print(f"\nTOTAL MENTIONS ANALYZED: {total_mentions}\n")

    # ==============================
    # Print summary statistics
    for race, city_dict in race_city_crime.items():
        for city, crime_dict in city_dict.items():
            for crime, scores in crime_dict.items():
                if len(scores) < MIN_N:
                    continue
                scores = np.asarray(scores)
                mean_sent = np.mean(scores)
                median_sent = np.median(scores)
                count = len(scores)

                print("=" * 90)
                print(f"RACE: {race.upper()} | CITY: {city.upper()} | CRIME TYPE: {crime}")
                print(f"  n={count:4d} | mean={mean_sent:+.4f} | median={median_sent:+.4f}\n")

    print("DONE.")

if __name__ == "__main__":
    main()
