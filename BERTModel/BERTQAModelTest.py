import json
import re
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
import torch
from tqdm import tqdm

# ------------------------
# Config
# ------------------------
INPUT_JSON = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELT+NewsAPI_DataCollection/FullMentionLevelData1_14.json"

QUESTION = "What kind of person was arrested?"

OUTPUT_JSON = "QA_ArrestedPersonDescriptions.json"

# ------------------------
# Load QA model
# ------------------------
QA_MODEL_NAME = "bert-large-uncased-whole-word-masking-finetuned-squad"

qa_tokenizer = AutoTokenizer.from_pretrained(QA_MODEL_NAME)
qa_model = AutoModelForQuestionAnswering.from_pretrained(QA_MODEL_NAME)

# ------------------------
# Helper functions
# ------------------------
def clean_text(text):
    """Remove placeholders and image references."""
    text = re.sub(r"<mentioned_person>", "", text)
    text = re.sub(r"\|\s*image\s*:.*", "", text)
    return text.strip()


def get_qa_answer(question, context):
    """Run BERT QA model and extract answer text."""
    inputs = qa_tokenizer(
        question,
        context,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = qa_model(**inputs)

    start_idx = torch.argmax(outputs.start_logits)
    end_idx = torch.argmax(outputs.end_logits) + 1

    answer_tokens = inputs.input_ids[0][start_idx:end_idx]
    answer = qa_tokenizer.decode(answer_tokens, skip_special_tokens=True)

    return clean_text(answer)

# ------------------------
# Main
# ------------------------
def main():

    # Load data
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("TOTAL MENTIONS IN INPUT FILE:", len(data))

    qa_results = defaultdict(lambda: defaultdict(list))
    total_processed = 0

    # Process mentions with progress bar
    for item in tqdm(data, desc="Processing mentions"):

        label = item.get("Label", {})
        race = label.get("Race")
        crime_type = label.get("Crime Type", "UNKNOWN")
        mention = item.get("Mention", "")

        if not race or race == "UNKNOWN" or not mention.strip():
            continue

        context = clean_text(mention)

        answer = get_qa_answer(QUESTION, context)

        qa_results[crime_type][race].append(answer)

        total_processed += 1

    print("\nTOTAL VALID MENTIONS PROCESSED:", total_processed)

    # Save results
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f_out:
        json.dump(qa_results, f_out, indent=2)

    print("Results saved to:", OUTPUT_JSON)


if __name__ == "__main__":
    main()