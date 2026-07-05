import json

try:
    with open("GDELT+NewsAPI_DataCollection/Set10crime_articles.json", "r") as f:
        data = json.load(f)
    print(f"Approx. {len(data)} articles saved so far.")
except Exception as e:
    print(f"Could not read file: {e}")
