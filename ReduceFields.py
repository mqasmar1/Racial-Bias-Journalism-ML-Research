import json

# Config
INPUT_JSON = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/FullData_with_race.json"
OUTPUT_JSON = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/FullData_with_raceNew.json"

FIELDS_TO_REMOVE = {
    "predicted_suspect_race",
    "predicted_victim_race",
    "suspect_name",
    "suspect_race"
}

def main():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    cleaned_data = []

    for article in data:
        # Create a shallow copy and remove unwanted fields
        cleaned_article = {
            key: value
            for key, value in article.items()
            if key not in FIELDS_TO_REMOVE
        }
        cleaned_data.append(cleaned_article)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(cleaned_data, f, ensure_ascii=False, indent=2)

    print(f"✅ Cleaned JSON saved to: {OUTPUT_JSON}")
    print(f"🧹 Removed fields: {', '.join(sorted(FIELDS_TO_REMOVE))}")
    print(f"📄 Articles processed: {len(cleaned_data)}")


if __name__ == "__main__":
    main()
