
from pathlib import Path
from collections import Counter
from conllu import parse_incr
import pandas as pd
import json

# ==========================================
# 1. Define paths
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)

FILES = {
    "train": RAW_DIR / "en_ewt-ud-train.conllu",
    "validation": RAW_DIR / "en_ewt-ud-dev.conllu",
    "test": RAW_DIR / "en_ewt-ud-test.conllu"
}


# ==========================================
# 2. Load CoNLL-U dataset
# ==========================================

def load_dataset(file_path):

    sentences = []

    with open(file_path, "r", encoding="utf-8") as f:

        for sentence in parse_incr(f):

            tokens = [
                token["form"]
                for token in sentence
                if isinstance(token["id"], int)
            ]

            sentences.append({
                "sent_id": sentence.metadata.get("sent_id", ""),
                "text": sentence.metadata.get("text", ""),
                "tokens": tokens
            })

    return sentences


# ==========================================
# 3. Identify text genre
# ==========================================

def get_genre(sent_id):

    sent_id = sent_id.lower()

    if sent_id.startswith("weblog"):
        return "Weblogs"

    elif sent_id.startswith("email"):
        return "Emails"

    elif sent_id.startswith("reviews"):
        return "Reviews"

    elif sent_id.startswith("newsgroup"):
        return "Newsgroups"

    elif sent_id.startswith("answers"):
        return "Yahoo Answers"

    else:
        return "Unknown"


# ==========================================
# 4. Calculate dataset statistics
# ==========================================

def inspect_dataset(sentences):

    token_sequences = [
        tuple(s["tokens"]) for s in sentences
    ]

    nonempty = [
        s for s in token_sequences if len(s) > 0
    ]

    all_tokens = [
        token
        for sentence in nonempty
        for token in sentence
    ]

    lengths = [len(s) for s in nonempty]

    genre_counts = Counter(
        get_genre(s["sent_id"]) for s in sentences
    )

    statistics = {
        "Sentences": len(sentences),
        "Total tokens": len(all_tokens),
        "Unique tokens": len(set(all_tokens)),
        "Empty sentences": len(sentences) - len(nonempty),
        "Duplicate sentences": len(nonempty) - len(set(nonempty)),
        "Average sentence length": round(
            sum(lengths) / len(lengths), 2
        ) if lengths else 0,
        "Minimum sentence length": min(lengths, default=0),
        "Maximum sentence length": max(lengths, default=0)
    }

    return statistics, dict(genre_counts)


# ==========================================
# 5. Inspect all three splits
# ==========================================

datasets = {}
all_statistics = {}
all_genres = {}

for split, file_path in FILES.items():

    print(f"\nLoading {split} dataset...")

    sentences = load_dataset(file_path)

    datasets[split] = sentences

    statistics, genres = inspect_dataset(sentences)

    all_statistics[split] = statistics
    all_genres[split] = genres


# ==========================================
# 6. Display and save statistics
# ==========================================

stats_df = pd.DataFrame(all_statistics)

print("\n========== DATASET STATISTICS ==========")
print(stats_df.to_string())

stats_df.to_csv(
    RESULTS_DIR / "01_raw_dataset_statistics.csv"
)

genre_df = pd.DataFrame(all_genres).fillna(0).astype(int)

print("\n========== GENRE DISTRIBUTION ==========")
print(genre_df.to_string())

genre_df.to_csv(
    RESULTS_DIR / "01_genre_distribution.csv"
)


# ==========================================
# 7. Check duplicates across splits
# ==========================================

sentence_sets = {
    split: {
        tuple(s["tokens"])
        for s in sentences
        if s["tokens"]
    }
    for split, sentences in datasets.items()
}

overlaps = {
    "Train-Validation": len(
        sentence_sets["train"] &
        sentence_sets["validation"]
    ),
    "Train-Test": len(
        sentence_sets["train"] &
        sentence_sets["test"]
    ),
    "Validation-Test": len(
        sentence_sets["validation"] &
        sentence_sets["test"]
    )
}

print("\n========== CROSS-SPLIT DUPLICATES ==========")

for name, count in overlaps.items():
    print(f"{name}: {count}")

with open(
    RESULTS_DIR / "01_cross_split_duplicates.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(overlaps, f, indent=4)


# ==========================================
# 8. Display original sentence examples
# ==========================================

print("\n========== TRAINING SENTENCE EXAMPLES ==========")

for i, sentence in enumerate(datasets["train"][:5], 1):

    print(f"\nExample {i}")
    print("Sentence ID:", sentence["sent_id"])
    print("Original text:", sentence["text"])
    print("Tokens:", sentence["tokens"])


print("\nDataset inspection completed.")
print("Results saved to:", RESULTS_DIR)
