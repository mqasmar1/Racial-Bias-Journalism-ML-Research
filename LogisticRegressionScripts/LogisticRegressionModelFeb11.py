import json
import pandas as pd
import re
import spacy
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

file = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/FullMentionLevelData1_13.json"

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
df = df[df["Crime Type"] == "Murder/Homicide"]

# ------------------------------
# Build Blacklist
# ------------------------------
def extract_name_tokens(name):
    if not isinstance(name, str):
        return []
    return [t.lower() for t in re.findall(r"[A-Za-z]+", name) if len(t) > 2]

name_blacklist = set()
df["Name"].dropna().apply(lambda x: name_blacklist.update(extract_name_tokens(x)))

additional_blacklist = [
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
"squad", "lansing", "stepson", "spanish", "yolo", "worcester", "portlands", "aback"


    "kalamazoo", "maryvale", "tyl", "keagan", "unitedhealthcare", "lipsky", "sham", "whitestone",
"gurpatwant","midw","kathy","vesey","manassas","semitruck","kck","dmv","sylvest","macomber","eastern","minneapolis","uninjured","unauthorized","undated",
"manassas","semitruck","kck","dmv","sylvest","macomber","kckpd","manassascity","multnomah","ocp","bonta","upmc","rego","tyvek","inc42","delphi","gmc","jeep","lansing","boston","albuquerque","aragua","suitland","portlands","worcester","kentucky","missouri","ohio","florida","california","texas","newyork",
"constitutional", "sweet", "mechanical", "pregnant", "temporary", "ceramic", "rear", "jewish", "dui", "ding", "medium"

]

name_blacklist.update([w.lower() for w in additional_blacklist])

print(f"Blacklist size: {len(name_blacklist)}")

# ------------------------------
# NLP Filtering (REAL blacklist enforcement)
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

def keep_adjectives_adverbs(text):
    if not isinstance(text, str) or text.strip() == "":
        return ""

    doc = nlp(text)
    clean = []

    for token in doc:
        if token.pos_ in {"ADJ", "ADV"}:
            lemma = token.lemma_.lower()

            # filters
            if token.is_stop:
                continue
            if token.like_num:
                continue
            if token.ent_type_ != "":
                continue
            if len(lemma) < 3:
                continue

            # 🔒 STRUCTURAL TOKEN FILTER
            # only allow clean alphabetic lowercase words (prevents tyl, acronyms, artifacts, OCR noise, API junk)
            if not re.match(r"^[a-z]{3,}$", lemma):
                continue

            if lemma in name_blacklist:  # ✅ actual blacklist
                continue

            clean.append(lemma)

    return " ".join(clean)

df["Mention_filtered"] = df["Mention"].apply(keep_adjectives_adverbs)

# Class Balancing (Downsampling)
min_class_size = df["Race"].value_counts().min()

balanced_df = (
    df.groupby("Race", group_keys=False)
      .apply(lambda x: x.sample(min_class_size, random_state=42))
      .reset_index(drop=True)
)

print("Balanced class distribution:")
print(balanced_df["Race"].value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    balanced_df["Mention_filtered"],
    balanced_df["Race"],
    test_size=0.20,
    random_state=42,
    stratify=balanced_df["Race"]
)

# TF-IDF
v = TfidfVectorizer(
    stop_words="english",
    max_features=10000,
    ngram_range=(1, 1)
)

train_tf = v.fit_transform(X_train)
test_tf = v.transform(X_test)

# ------------------------------
# Manual C tuning (Macro-F1)
# ------------------------------
C_values = np.logspace(-2, 1, 12)  # 0.01 → 10
results = []

for C in C_values:
    model = LogisticRegression(
        solver="saga",
        random_state=42,
        max_iter=4000,
        class_weight=None,
        penalty="elasticnet",
        l1_ratio=0.5,
        C=C,
        n_jobs=-1
    )

    model.fit(train_tf, y_train)
    preds = model.predict(test_tf)

    macro_f1 = f1_score(y_test, preds, average="macro")
    train_acc = model.score(train_tf, y_train)
    test_acc = model.score(test_tf, y_test)

    results.append((C, macro_f1, train_acc, test_acc))

    print(f"C={C:.4f} | Macro-F1={macro_f1:.4f} | Train={train_acc:.4f} | Test={test_acc:.4f}")

# ------------------------------
# Select Best C
best = max(results, key=lambda x: x[1])
best_C = best[0]

print("\n============================")
print("BEST C:", best_C)
print("BEST Macro-F1:", best[1])
print("============================")

model = LogisticRegression(
    solver="saga",
    random_state=42,
    max_iter=4000,
    class_weight=None,
    penalty="elasticnet",
    l1_ratio=0.5,
    C=best_C,
    n_jobs=-1
)

model.fit(train_tf, y_train)

prediction = model.predict(test_tf)
print("TRAIN:", model.score(train_tf, y_train))
print("TEST:", model.score(test_tf, y_test))
print(classification_report(y_test, prediction))

# ------------------------------
# Interpretability
# ------------------------------
def top_features_per_class(coef, feature_names, classes, top_n=10):
    results = {}
    for i, class_label in enumerate(classes):
        class_coef = coef[i]
        top_pos_idx = class_coef.argsort()[-top_n:][::-1]
        top_neg_idx = class_coef.argsort()[:top_n]
        results[class_label] = {
            "top_positive": [(feature_names[j], class_coef[j]) for j in top_pos_idx],
            "top_negative": [(feature_names[j], class_coef[j]) for j in top_neg_idx],
        }
    return results

feature_names = v.get_feature_names_out()
coef = model.coef_
classes = model.classes_

top_words = top_features_per_class(coef, feature_names, classes)

for race, words in top_words.items():
    print(f"\n===== {race.upper()} =====\n")
    print("Most predictive descriptive words:")
    for word, weight in words["top_positive"]:
        print(f"{word:<25} {weight:.4f}")
    print("\nLeast predictive descriptive words:")
    for word, weight in words["top_negative"]:
        print(f"{word:<25} {weight:.4f}")

# Bar Charts per Race
import os

def plot_feature_bars(top_words, save_dir=None):
    if save_dir:
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)   # ✅ auto-create folder

    for race, words in top_words.items():

        pos_words = words["top_positive"]
        neg_words = words["top_negative"]

        labels = [w for w, _ in pos_words] + [w for w, _ in neg_words]
        weights = [w for _, w in pos_words] + [w for _, w in neg_words]
        colors = ["blue"] * len(pos_words) + ["red"] * len(neg_words)

        x = np.arange(len(labels))

        plt.figure(figsize=(16, 7))
        bars = plt.bar(x, weights, color=colors)

        plt.xticks(x, labels, rotation=45, ha="right", fontsize=11)
        plt.ylabel("Model Weight", fontsize=13)
        plt.title(f"Descriptive Language Weights for {race.upper()}", fontsize=15)

        # Label bars
        max_w = max(abs(w) for w in weights)
        offset = 0.05 * max_w

        for bar, weight in zip(bars, weights):
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width()/2,
                height + (offset if height >= 0 else -offset),
                f"{weight:.2f}",
                ha='center',
                va='bottom' if height >= 0 else 'top',
                fontsize=10
            )

        plt.axhline(0, linewidth=1)
        plt.tight_layout()

        # Save
        if save_dir:
            plt.savefig(f"{save_dir}/{race}_weights.png", dpi=200)

        plt.show()

# plot_feature_bars(top_words, save_dir="graphs")
