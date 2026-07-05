import json
import pandas as pd
import spacy
from sklearn.utils import resample

file = "/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/FullMentionLevelData1_13.json"

with open(file, "r") as f:
    data = json.load(f)

def createDF():
    mention_list = []
    for i in range(len(data)):
        label = data[i]['Label']
        mention_list.append([
            label["Name"],
            label["Race"],
            label["Source"],
            label["Author"],
            label["Crime Type"],
            label["Crime Severity"],
            data[i]["Mention"]
        ])
    return pd.DataFrame(
        mention_list,
        columns=["Name", "Race", "Source", "Author", "Crime Type", "Crime Severity", "Mention"]
    )

df = createDF()

# ------------------------------
# ADJ + ADV filtering
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

def keep_adjectives_adverbs(text):
    if not isinstance(text, str) or text.strip() == "":
        return ""
    doc = nlp(text)
    clean = []
    for token in doc:
        if token.pos_ in {"ADJ", "ADV"} and not token.is_stop and not token.like_num and len(token.text) > 2:
            clean.append(token.lemma_.lower())
    return " ".join(clean)

df["Mention_filtered"] = df["Mention"].apply(keep_adjectives_adverbs)

# ------------------------------
# Class balancing (downsampling)
# ------------------------------
min_class_size = df["Race"].value_counts().min()

balanced_df = (
    df.groupby("Race", group_keys=False)
      .apply(lambda x: x.sample(min_class_size, random_state=42))
      .reset_index(drop=True)
)

print("Balanced class distribution:")
print(balanced_df["Race"].value_counts())

# ------------------------------
# Print sample mentions after filtering
# ------------------------------
print("\n============================")
print("SAMPLE FILTERED MENTIONS")
print("============================\n")

for race in balanced_df["Race"].unique():
    print(f"--- RACE: {race.upper()} ---\n")
    samples = balanced_df[balanced_df["Race"] == race].sample(3, random_state=42)
    for i, row in samples.iterrows():
        print("ORIGINAL MENTION:")
        print(row["Mention"][:500])  # limit length for readability
        print("FILTERED (ADJ+ADV):")
        print(row["Mention_filtered"])
        print("-" * 60)
    print("\n")
