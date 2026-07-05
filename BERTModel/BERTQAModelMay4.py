import json
import pandas as pd
import re
import spacy
from collections import Counter, defaultdict
import numpy as np

# ===============================
# LOAD DATA
# ===============================
file = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/FullMentionLevelData1_14.json"

with open(file, "r") as f:
    data = json.load(f)

# ===============================
# CREATE DATAFRAME
# ===============================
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
        columns=["Name","Race","Source","Author","Crime Type","Crime Severity","Mention"]
    )

df = createDF()

# ===============================
# BUILD BLACKLIST
# ===============================
def extract_name_tokens(name):
    if not isinstance(name, str):
        return []
    return [t.lower() for t in re.findall(r"[A-Za-z]+", name) if len(t) > 2]

name_blacklist = set()
df["Name"].dropna().apply(lambda x: name_blacklist.update(extract_name_tokens(x)))

additional_blacklist = [
    "police","officer","department","county","court","judge","prosecutor",
    "sheriff","fbi","cia","ice","immigration","border","prison","jail",
    "federal","state","agency","administration","government",
    "city","district","texas","california","florida","new","york",
    "indian","venezuelan","english", "indian", "venezuelan", "english",
]

name_blacklist.update([w.lower() for w in additional_blacklist])

print("Blacklist size:", len(name_blacklist))

# ===============================
# SPACY
# ===============================
nlp = spacy.load("en_core_web_sm", disable=["parser","ner"])

# ===============================
# FILTER ADJECTIVES + ADVERBS
# ===============================
def keep_adjectives_adverbs(text):

    if not isinstance(text, str) or text.strip()=="":
        return []

    doc = nlp(text)

    clean = []

    for token in doc:

        if token.pos_ in {"ADJ","ADV"}:

            lemma = token.lemma_.lower()

            if token.is_stop:
                continue

            if token.like_num:
                continue

            if len(lemma) < 3:
                continue

            if not re.match(r"^[a-z]{3,}$", lemma):
                continue

            if lemma in name_blacklist:
                continue

            clean.append(lemma)

    return clean

print("Extracting descriptors...")
df["descriptors"] = df["Mention"].apply(keep_adjectives_adverbs)

# ===============================
# FACET BY CRIME TYPE
# ===============================
crime_types = df["Crime Type"].dropna().unique()

for crime in crime_types:

    print("\n\n############################################")
    print("CRIME TYPE:", crime)
    print("############################################")

    df_crime = df[df["Crime Type"] == crime]

    race_word_counts = defaultdict(Counter)
    race_totals = defaultdict(int)

    for _, row in df_crime.iterrows():

        race = row["Race"]
        words = row["descriptors"]

        if not race or race == "UNKNOWN":
            continue

        race_word_counts[race].update(words)
        race_totals[race] += len(words)

    # ===============================
    # PRINT MOST COMMON WORDS
    # ===============================
    print("\nMOST COMMON DESCRIPTORS")

    for race in race_word_counts:

        print("\n",race.upper())

        for word,count in race_word_counts[race].most_common(15):

            freq = count / race_totals[race]

            print(f"{word:<10} {count:>5}   ({freq:.4f})")

    # ===============================
    # OVERREPRESENTATION
    # ===============================
    vocab = set()

    for race in race_word_counts:
        vocab.update(race_word_counts[race].keys())

    results = defaultdict(list)

    for word in vocab:

        freqs = {}

        for race in race_word_counts:

            count = race_word_counts[race][word]
            total = race_totals[race]

            freqs[race] = count/total if total>0 else 0

        avg_other = np.mean(list(freqs.values()))

        for race in freqs:

            score = freqs[race] - avg_other

            if score > 0.001:
                results[race].append((word,score))

    # ===============================
    # PRINT DISTINCTIVE WORDS
    # ===============================
    print("\nDISTINCTIVE DESCRIPTORS")

    for race in results:

        print("\n",race.upper())

        words = sorted(results[race], key=lambda x: x[1], reverse=True)[:15]

        for word,score in words:
            print(f"{word:<10} {score:.5f}")