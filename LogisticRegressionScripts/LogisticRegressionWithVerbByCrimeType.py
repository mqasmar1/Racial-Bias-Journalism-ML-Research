import json
import pandas as pd
import re
import spacy
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report

# ------------------------------
# Load Data
# ------------------------------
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

# ------------------------------
# Build Blacklist
# ------------------------------
def extract_name_tokens(name):
    if not isinstance(name, str):
        return []
    return [t.lower() for t in re.findall(r"[A-Za-z]+", name) if len(t) > 2]

name_blacklist = set()
df["Name"].dropna().apply(lambda x: name_blacklist.update(extract_name_tokens(x)))

# Add your additional blacklist words here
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


    "kalamazoo",   # location name (geographic leakage)
    "maryvale",    # location name (geographic leakage)
    "tyl",          # tokenization artifact / noise
    "keagan", "unitedhealthcare", "lipsky"
]

name_blacklist.update([w.lower() for w in additional_blacklist])
print(f"Blacklist size: {len(name_blacklist)}")

# ------------------------------
# NLP Filtering
# ------------------------------
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

def keep_adjectives_adverbs(text):
    if not isinstance(text, str) or text.strip() == "":
        return ""
    doc = nlp(text)
    clean = []
    for token in doc:
        if token.pos_ in {"ADJ", "ADV"}:
            lemma = token.lemma_.lower()
            if token.is_stop or token.like_num or token.ent_type_ != "" or len(lemma) < 3:
                continue
            if not re.match(r"^[a-z]{3,}$", lemma):
                continue
            if lemma in name_blacklist:
                continue
            clean.append(lemma)
    return " ".join(clean)

df["Mention_filtered"] = df["Mention"].apply(keep_adjectives_adverbs)

# ------------------------------
# Class Balancing
# ------------------------------
RANDOM_STATE = 42
min_class_size = df["Race"].value_counts().min()
balanced_df = (
    df.groupby("Race", group_keys=False)
      .apply(lambda x: x.sample(min_class_size, random_state=RANDOM_STATE))
      .reset_index(drop=True)
)
print("Balanced class distribution:")
print(balanced_df["Race"].value_counts())

# ------------------------------
# Logistic Regression Setup
# ------------------------------
v = TfidfVectorizer(stop_words="english", max_features=10000, ngram_range=(1, 1))
C_values = np.logspace(-2, 1, 12)  # 0.01 → 10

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

# ------------------------------
# Loop over Crime Types
# ------------------------------
crime_types = balanced_df["Crime Type"].dropna().unique()
all_top_words = {}

for crime in crime_types:
    print(f"\n====================\nProcessing Crime Type: {crime}\n====================")
    crime_df = balanced_df[balanced_df["Crime Type"] == crime]

    X_train, X_test, y_train, y_test = train_test_split(
        crime_df["Mention_filtered"], crime_df["Race"],
        test_size=0.20, random_state=42, stratify=crime_df["Race"]
    )

    train_tf = v.fit_transform(X_train)
    test_tf = v.transform(X_test)

    results = []
    for C in C_values:
        model = LogisticRegression(
            solver="saga", random_state=42, max_iter=4000,
            penalty="elasticnet", l1_ratio=0.5, C=C
        )
        model.fit(train_tf, y_train)
        preds = model.predict(test_tf)
        macro_f1 = f1_score(y_test, preds, average="macro")
        results.append((C, macro_f1))

    best_C = max(results, key=lambda x: x[1])[0]

    model = LogisticRegression(
        solver="saga", random_state=42, max_iter=4000,
        penalty="elasticnet", l1_ratio=0.5, C=best_C
    )
    model.fit(train_tf, y_train)
    preds = model.predict(test_tf)
    print(f"BEST C: {best_C} | TEST Macro-F1: {f1_score(y_test, preds, average='macro'):.4f}")

    coef = model.coef_
    feature_names = v.get_feature_names_out()
    classes = model.classes_
    top_words = top_features_per_class(coef, feature_names, classes)
    all_top_words[crime] = top_words

    for race, words in top_words.items():
        print(f"\n--- {race.upper()} ---")
        print("Most predictive words:")
        for word, weight in words["top_positive"]:
            print(f"{word:<20} {weight:.4f}")
        print("Least predictive words:")
        for word, weight in words["top_negative"]:
            print(f"{word:<20} {weight:.4f}")

# ------------------------------
# all_top_words contains all words per race per crime type
# ------------------------------
