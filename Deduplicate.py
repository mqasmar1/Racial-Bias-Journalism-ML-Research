import json
from urllib.parse import urlparse, urlunparse

# ======== INPUT / OUTPUT FILES ========
INPUT_FILE = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/NewData/CombinedSets1_14.json"
OUTPUT_FILE = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/CombinedSets1_14NODUPLICATES.json"

# ======== FUNCTION TO NORMALIZE URL ========
def normalize_url(url):
    try:
        parsed = urlparse(str(url))
        netloc = parsed.netloc.replace("www.", "")
        path = parsed.path.rstrip("/")
        return urlunparse((parsed.scheme, netloc, path, "", "", ""))
    except:
        return None

# ======== FUNCTION TO REMOVE STATE-LIST CONTENT ENTRIES ========
def remove_state_list_entries(data):
    state_prefix = "State "
    cleaned = []
    for article in data:
        content = str(article.get("content", "")).strip()
        if not content.startswith(state_prefix):
            cleaned.append(article)
    return cleaned

# ======== FUNCTION TO REMOVE ARTICLES WITH UNSPECIFIED PERPETRATOR ========
def remove_unspecified_perpetrator(data):
    cleaned = []
    for article in data:
        perp_name = str(article.get("perpetrator_name", "")).lower()
        suspect_race = str(article.get("predicted_suspect_race", "")).upper()
        if not (perp_name == "unspecified" and suspect_race == "UNKNOWN"):
            cleaned.append(article)
    return cleaned

# ======== LOAD DATA ========
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Original number of articles: {len(data)}")

# ======== CLEANING STEPS ========
data = remove_state_list_entries(data)
print(f"After removing state-list content: {len(data)}")

data = remove_unspecified_perpetrator(data)
print(f"After removing unspecified perpetrators: {len(data)}")

# ======== DEDUPLICATE BY URL ========
seen_urls = set()
deduped = []
for article in data:
    norm_url = normalize_url(article.get("url"))
    if not norm_url:
        continue
    if norm_url not in seen_urls:
        article["url"] = norm_url  # overwrite with canonical version
        deduped.append(article)
        seen_urls.add(norm_url)

print(f"After deduplication: {len(deduped)}")
print(f"Removed duplicates: {len(data) - len(deduped)}")

# ======== SAVE CLEANED DATA ========
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(deduped, f, ensure_ascii=False, indent=2)

print(f"Cleaned and deduplicated data saved to: {OUTPUT_FILE}")
