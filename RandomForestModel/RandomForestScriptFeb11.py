import json
import pandas as pd
import re
import spacy
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score

# Config

DATA_FILE = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/FullMentionLevelData1_13.json"
MAX_FEATURES = 10000
RANDOM_STATE = 42

with open(DATA_FILE, "r") as f:
    data = json.load(f)

def create_df(data):
    rows = []
    for item in data:
        label = item["Label"]
        rows.append([
            label["Name"],
            label["Race"],
            label["Source"],
            label["Author"],
            label["Crime Type"],
            label["Crime Severity"],
            item["Mention"]
        ])
    return pd.DataFrame(
        rows,
        columns=["Name", "Race", "Source", "Author", "Crime Type", "Crime Severity", "Mention"]
    )

df = create_df(data)
df = df[df["Crime Type"] == "Murder/Homicide"]

# ============================================================
# Blacklist Construction
# ============================================================

def extract_name_tokens(name):
    if not isinstance(name, str):
        return []
    return [t.lower() for t in re.findall(r"[A-Za-z]+", name) if len(t) > 2]

name_blacklist = set()
df["Name"].dropna().apply(lambda x: name_blacklist.update(extract_name_tokens(x)))

additional_blacklist = [w.lower() for w in [
"police","officer","department","county","court","judge","prosecutor","sheriff",
    "fbi","cia","ice","immigration","border","prison","jail","detention",
    "federal","state","agency","administration","government",
    "republican","democrat","election","president","congress",
    "city","district",
    "texas","california","florida","new","york","ohio","kentucky","missouri",
    "chinese","mexican","venezuelan","english","indian","islamic",
    "gabby","ortiz","seeger","burmese","inc42","65th","45","47th",
    "ocp","mohawk","like","semanchik","dabrowski","bonta","trump",
    "delphi","gmc","multnomah","jeep","hobby","cedric","upmc",
    "commercial", "congressional", "classified", "regulatory", "australian",
    "czech", "guriqbal", "sahara", "boston", "albuquerque", "aragua", "myrta", "russian",
    "kckpd", "rego", "appellate", "orthodontic", "african", "vehicular",
    "doctoral", "departmental", "covid", "southeast", "reload",
    "arshdeep", "promissory", "bushtser", "racially", "automatic",
    "dilrajpal", "gate", "okay", "oral", "lawful",
    "maritza", "tyvek", "significantly", "vannuci", "hidden",
    "publicly", "unsecured", "pickup", "homeless", "visibly", "honorably",

"active", "unrelated", "estranged", "hot", "hard", "unlawful", "unconscious", "briefly", "graphic", "common",
"mentally", "political", "fake", "final", "fraudulent", "unarmed", "blank", "apart", "maximum", "subsequent",
"intentional", "racial", "seriously", "general", "happy", "sensitive", "pandemic", "associate", "innocent", "alive",
"illegal", "digital", "inappropriately", "unable", "intoxicated", "officially", "undocumented", "fast", "fatal", "eastbound",

"babys", "vilaythong", "cuban", "colonialist", "hallway",
"glock", "tyl", "everybodys", "immigrant", "sanctuary",
"democratic", "metropolitan", "handwritten", "professional",
"overnight", "possibly", "round", "literally", "suitland", "TYL",


    "kalamazoo",   # location name (geographic leakage)
    "maryvale",    # location name (geographic leakage)
    "tyl",          # tokenization artifact / noise
"old", "later", "able", "high", "multiple", "previous", "away",
    "local", "social", "initially", "right", "late", "public", "previously"
]]

name_blacklist.update(additional_blacklist)

print(f"[INFO] Blacklist size: {len(name_blacklist)}")

# ============================================================
# NLP Filtering (ADJ + ADV only)
# ============================================================

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

def keep_adjectives_adverbs(text):
    if not isinstance(text, str) or not text.strip():
        return ""
    doc = nlp(text)
    clean = []
    for token in doc:
        if token.pos_ in {"ADJ", "ADV"}:
            lemma = token.lemma_.lower()
            if token.is_stop or token.like_num or len(lemma) < 3:
                continue
            if not re.fullmatch(r"[a-z]{3,}", lemma):
                continue
            if lemma in name_blacklist:
                continue
            clean.append(lemma)
    return " ".join(clean)

df["Mention_filtered"] = df["Mention"].apply(keep_adjectives_adverbs)

# ============================================================
# Class Balancing
# ============================================================

min_class_size = df["Race"].value_counts().min()

balanced_df = (
    df.groupby("Race", group_keys=False)
      .apply(lambda x: x.sample(min_class_size, random_state=RANDOM_STATE))
      .reset_index(drop=True)
)

print("\n[INFO] Balanced class distribution:")
print(balanced_df["Race"].value_counts())

# ============================================================
# Train/Test Split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    balanced_df["Mention_filtered"],
    balanced_df["Race"],
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=balanced_df["Race"]
)

# ============================================================
# TF-IDF
# ============================================================

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=MAX_FEATURES,
    ngram_range=(1, 1)
)

X_train_tf = vectorizer.fit_transform(X_train)
X_test_tf = vectorizer.transform(X_test)

# ============================================================
# RF Hyperparameter Scan
# ============================================================

n_estimators_list = [50, 100, 200, 400, 800]
results = []

for n in n_estimators_list:
    rf = RandomForestClassifier(
        n_estimators=n,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf.fit(X_train_tf, y_train)
    preds = rf.predict(X_test_tf)

    macro_f1 = f1_score(y_test, preds, average="macro")
    train_acc = rf.score(X_train_tf, y_train)
    test_acc = rf.score(X_test_tf, y_test)

    results.append((n, macro_f1, train_acc, test_acc))
    print(f"[RF] n={n} | Macro-F1={macro_f1:.4f} | Train={train_acc:.4f} | Test={test_acc:.4f}")

best_n, best_f1, _, _ = max(results, key=lambda x: x[1])

print("\n============================")
print("BEST n_estimators:", best_n)
print("BEST Macro-F1:", best_f1)
print("============================")

# ============================================================
# Train Final RF
# ============================================================

rf_model = RandomForestClassifier(
    n_estimators=best_n,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

rf_model.fit(X_train_tf, y_train)

preds = rf_model.predict(X_test_tf)

print("\n[MODEL PERFORMANCE]")
print("TRAIN:", rf_model.score(X_train_tf, y_train))
print("TEST:", rf_model.score(X_test_tf, y_test))
print(classification_report(y_test, preds))

# ============================================================
# RF Top-10 Feature Importance
# ============================================================

feature_names = vectorizer.get_feature_names_out()
importances = rf_model.feature_importances_

top_k = 30
top_idx = np.argsort(importances)[::-1][:top_k]
top_words = [feature_names[i] for i in top_idx]

print("\n[Top 10 RF Features]")
for i in top_idx:
    print(f"{feature_names[i]:<25} {importances[i]:.6f}")

# ============================================================
# Class-Conditional Word Distributions
# ============================================================

print("\n============================")
print("CLASS-CONDITIONAL TF-IDF MEANS")
print("============================")

# Re-vectorize full balanced dataset
X_all = vectorizer.transform(balanced_df["Mention_filtered"])
y_all = balanced_df["Race"].values

for word in top_words:
    word_index = vectorizer.vocabulary_[word]

    print(f"\nWORD: '{word}'")

    race_means = {}

    for race in np.unique(y_all):
        mask = (y_all == race)
        mean_val = X_all[mask][:, word_index].mean()
        race_means[race] = mean_val
        print(f"  {race:<10} mean TF-IDF: {mean_val:.6f}")

    max_race = max(race_means, key=race_means.get)
    print(f"  → Highest usage: {max_race}")
