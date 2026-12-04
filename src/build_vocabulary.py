
from pathlib import Path
from collections import Counter
import json
import pandas as pd

# ==========================================
# 1. Paths and configuration
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = ROOT / "data" / "preprocessed"
RESULTS_DIR = ROOT / "results"

MIN_FREQ = 2

SPECIAL_TOKENS = [
    "<PAD>",
    "<UNK>",
    "<BOS>",
    "<EOS>",
    "<NUM>",
    "<URL>"
]

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. Load preprocessed datasets
# ==========================================

def load_dataset(split):

    path = PROCESSED_DIR / f"{split}.json"

    with open(path, encoding="utf-8") as f:
        return json.load(f)


train_data = load_dataset("train")
validation_data = load_dataset("validation")


# ==========================================
# 3. Count training token frequencies
# ==========================================

train_frequencies = Counter(
    token
    for sentence in train_data
    for token in sentence["tokens"]
)

print("\n========== TRAINING FREQUENCIES ==========")

print("Training sentences:", len(train_data))
print("Training tokens:", sum(train_frequencies.values()))
print("Original unique tokens:", len(train_frequencies))


# ==========================================
# 4. Select vocabulary tokens
# ==========================================

retained_tokens = [
    token
    for token, count in train_frequencies.items()
    if count >= MIN_FREQ
    and token not in SPECIAL_TOKENS
]

# Sort by descending frequency.
# Use alphabetical order to resolve ties.

retained_tokens.sort(
    key=lambda token: (
        -train_frequencies[token],
        token
    )
)

vocabulary = SPECIAL_TOKENS + retained_tokens


# ==========================================
# 5. Assign token IDs
# ==========================================

token_to_id = {
    token: idx
    for idx, token in enumerate(vocabulary)
}

id_to_token = {
    idx: token
    for token, idx in token_to_id.items()
}

PAD_ID = token_to_id["<PAD>"]
UNK_ID = token_to_id["<UNK>"]
BOS_ID = token_to_id["<BOS>"]
EOS_ID = token_to_id["<EOS>"]

prediction_ids = [
    idx
    for idx in range(len(vocabulary))
    if idx not in {PAD_ID, BOS_ID}
]

print("\n========== FINAL VOCABULARY ==========")

print("Minimum frequency:", MIN_FREQ)
print("Vocabulary size:", len(vocabulary))
print("Prediction vocabulary size:", len(prediction_ids))

print("\nFirst 20 vocabulary entries:")

for token in vocabulary[:20]:

    print(
        f"ID={token_to_id[token]:5d} | "
        f"Token={token:15s} | "
        f"Raw frequency={train_frequencies[token]}"
    )


# ==========================================
# 6. Save vocabulary
# ==========================================

vocab_output = {
    "minimum_frequency": MIN_FREQ,
    "vocabulary_size": len(vocabulary),
    "prediction_vocabulary_size":
        len(prediction_ids),
    "special_tokens": {
        token: token_to_id[token]
        for token in SPECIAL_TOKENS
    },
    "token_to_id": token_to_id,
    "id_to_token": id_to_token,
    "prediction_ids": prediction_ids
}

vocab_path = PROCESSED_DIR / "vocab.json"

with open(
    vocab_path, "w", encoding="utf-8"
) as f:

    json.dump(
        vocab_output,
        f,
        ensure_ascii=False,
        indent=2
    )

print("\nVocabulary saved:", vocab_path)


# ==========================================
# 7. Convert tokens to numerical IDs
# ==========================================

def encode_sentence(tokens):

    token_ids = [
        token_to_id.get(token, UNK_ID)
        for token in tokens
    ]

    # Add sentence boundaries
    return [BOS_ID] + token_ids + [EOS_ID]


def decode_sentence(token_ids):

    return [
        id_to_token[idx]
        for idx in token_ids
    ]


# ==========================================
# 8. Encode all datasets
# ==========================================

encoding_statistics = {}
encoded_datasets = {}

for split in ["train", "validation", "test"]:

    records = load_dataset(split)

    encoded_records = []

    total_tokens = 0
    unknown_tokens = 0
    total_prediction_targets = 0

    for record in records:

        tokens = record["tokens"]

        token_ids = encode_sentence(tokens)

        total_tokens += len(tokens)

        unknown_tokens += sum(
            idx == UNK_ID
            for idx in token_ids[1:-1]
        )

        # All original tokens plus EOS.
        # BOS is not a prediction target.
        total_prediction_targets += len(token_ids) - 1

        encoded_records.append({
            "sent_id": record["sent_id"],
            "doc_id": record["doc_id"],
            "genre": record["genre"],
            "token_ids": token_ids
        })

    encoded_datasets[split] = encoded_records

    output_path = (
        PROCESSED_DIR / f"{split}_encoded.json"
    )

    with open(
        output_path, "w", encoding="utf-8"
    ) as f:

        json.dump(
            encoded_records,
            f,
            ensure_ascii=False,
            indent=2
        )

    # Report training and validation coverage only.
    # Test statistics are deferred until final evaluation.
    if split != "test":

        encoding_statistics[split] = {
            "Sentences": len(records),
            "Original tokens": total_tokens,
            "Unknown tokens": unknown_tokens,
            "UNK ratio (%)": round(
                unknown_tokens / total_tokens * 100,
                4
            ) if total_tokens else 0,
            "Known token coverage (%)": round(
                (1 - unknown_tokens / total_tokens) * 100,
                4
            ) if total_tokens else 0,
            "Prediction targets":
                total_prediction_targets
        }

    print("Saved:", output_path)


# ==========================================
# 9. Display encoding statistics
# ==========================================

stats_df = pd.DataFrame(encoding_statistics)

print("\n========== ENCODING STATISTICS ==========")

print(stats_df.to_string())

stats_df.to_csv(
    RESULTS_DIR / "05_encoding_statistics.csv"
)


# ==========================================
# 10. Verify vocabulary and encoding
# ==========================================

assert len(token_to_id) == len(id_to_token)

assert len(set(token_to_id.values())) == len(vocabulary)

assert set(token_to_id.values()) == set(
    range(len(vocabulary))
)

assert PAD_ID not in prediction_ids
assert BOS_ID not in prediction_ids

for split, records in encoded_datasets.items():

    for record in records:

        ids = record["token_ids"]

        assert ids[0] == BOS_ID
        assert ids[-1] == EOS_ID

        assert all(
            0 <= idx < len(vocabulary)
            for idx in ids
        )

        assert PAD_ID not in ids

        assert all(
            idx in prediction_ids
            for idx in ids[1:]
        )

print("\nVocabulary and encoding verification passed.")


# ==========================================
# 11. Display three actual sentence examples
# ==========================================

examples = []

print("\n========== TOKEN ENCODING EXAMPLES ==========")

for i, record in enumerate(train_data[:3], 1):

    original_tokens = record["tokens"]

    token_ids = encode_sentence(original_tokens)

    mapped_tokens = decode_sentence(token_ids)

    print(f"\nExample {i}")

    print("Preprocessed sentence:")
    print(" ".join(original_tokens))

    print("Tokens:")
    print(original_tokens)

    print("Tokens after UNK mapping and boundaries:")
    print(mapped_tokens)

    print("Token IDs:")
    print(token_ids)

    examples.append({
        "example": i,
        "preprocessed_sentence":
            " ".join(original_tokens),
        "original_tokens": original_tokens,
        "mapped_tokens": mapped_tokens,
        "token_ids": token_ids
    })

with open(
    RESULTS_DIR / "05_encoding_examples.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        examples,
        f,
        ensure_ascii=False,
        indent=2
    )


# ==========================================
# 12. Demonstrate unseen-token handling
# ==========================================

unseen_token = "xyzunseenword"

while unseen_token in token_to_id:
    unseen_token += "x"

example_tokens = [
    "i", "love", unseen_token
]

example_ids = encode_sentence(example_tokens)

print("\n========== UNKNOWN TOKEN DEMONSTRATION ==========")

print("Input tokens:", example_tokens)
print("Mapped tokens:", decode_sentence(example_ids))
print("Token IDs:", example_ids)


# ==========================================
# 13. Save vocabulary frequency table
# ==========================================

frequency_rows = []

for token, idx in token_to_id.items():

    frequency_rows.append({
        "token": token,
        "token_id": idx,
        "original_training_frequency":
            train_frequencies[token]
    })

pd.DataFrame(frequency_rows).to_csv(
    RESULTS_DIR / "05_vocabulary_frequencies.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nVocabulary construction completed successfully.")
