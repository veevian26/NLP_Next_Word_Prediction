
from pathlib import Path
from collections import Counter
import json
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. Define paths
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = ROOT / "data" / "preprocessed"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MIN_FREQUENCIES = [1, 2, 3, 5, 10]

SPECIAL_TOKENS = [
    "<PAD>",
    "<UNK>",
    "<BOS>",
    "<EOS>",
    "<NUM>",
    "<URL>"
]


# ==========================================
# 2. Load preprocessed datasets
# ==========================================

def load_tokens(split):

    path = PROCESSED_DIR / f"{split}.json"

    with open(path, encoding="utf-8") as f:
        records = json.load(f)

    tokens = [
        token
        for sentence in records
        for token in sentence["tokens"]
    ]

    return tokens


train_tokens = load_tokens("train")
validation_tokens = load_tokens("validation")

# Training frequencies only
train_frequencies = Counter(train_tokens)

original_vocab_size = len(train_frequencies)

print("\n========== TRAINING VOCABULARY ==========")

print("Training tokens:", len(train_tokens))
print("Validation tokens:", len(validation_tokens))
print("Unique training tokens:", original_vocab_size)


# ==========================================
# 3. Frequency distribution
# ==========================================

frequency_distribution = Counter(
    train_frequencies.values()
)

print("\n========== FREQUENCY DISTRIBUTION ==========")

for frequency in range(1, 11):

    print(
        f"Frequency {frequency}: "
        f"{frequency_distribution[frequency]} token types"
    )


# ==========================================
# 4. Calculate unknown-token ratio
# ==========================================

def calculate_unknown_ratio(tokens, vocabulary):

    unknown_count = sum(
        token not in vocabulary
        for token in tokens
    )

    unknown_ratio = (
        unknown_count / len(tokens)
    ) * 100 if tokens else 0

    return unknown_count, unknown_ratio


# ==========================================
# 5. Compare minimum frequency thresholds
# ==========================================

results = []

for min_freq in MIN_FREQUENCIES:

    # Construct vocabulary from training only
    retained_tokens = {
        token
        for token, count in train_frequencies.items()
        if count >= min_freq
    }

    # Always retain reserved tokens
    vocabulary = (
        retained_tokens | set(SPECIAL_TOKENS)
    )

    train_unk_count, train_unk_ratio = (
        calculate_unknown_ratio(
            train_tokens, vocabulary
        )
    )

    val_unk_count, val_unk_ratio = (
        calculate_unknown_ratio(
            validation_tokens, vocabulary
        )
    )

    retained_original_types = len(
        vocabulary & set(train_frequencies)
    )

    reduction = (
        1 - retained_original_types /
        original_vocab_size
    ) * 100

    vocab_size = len(vocabulary)

    # BOS and PAD are context-only tokens.
    # They are not valid next-token targets.
    prediction_vocab_size = len(
        vocabulary - {"<PAD>", "<BOS>"}
    )

    results.append({
        "Min frequency": min_freq,
        "Vocabulary size": vocab_size,
        "Prediction vocabulary size":
            prediction_vocab_size,
        "Vocabulary reduction (%)":
            round(reduction, 4),
        "Train UNK count": train_unk_count,
        "Train UNK ratio (%)":
            round(train_unk_ratio, 4),
        "Validation UNK count": val_unk_count,
        "Validation UNK ratio (%)":
            round(val_unk_ratio, 4),
        "Theoretical bigrams":
            prediction_vocab_size ** 2,
        "Theoretical trigrams":
            prediction_vocab_size ** 3
    })


# ==========================================
# 6. Display and save results
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== VOCABULARY COMPARISON ==========")

print(results_df.to_string(index=False))

results_df.to_csv(
    RESULTS_DIR / "04_vocabulary_comparison.csv",
    index=False
)


# ==========================================
# 7. Plot vocabulary size
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    results_df["Min frequency"],
    results_df["Vocabulary size"],
    marker="o"
)

plt.xlabel("Minimum token frequency")
plt.ylabel("Vocabulary size")
plt.title("Effect of Minimum Frequency on Vocabulary Size")

plt.xticks(MIN_FREQUENCIES)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "04_vocabulary_size.png",
    dpi=300
)

plt.close()


# ==========================================
# 8. Plot unknown-token ratios
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    results_df["Min frequency"],
    results_df["Train UNK ratio (%)"],
    marker="o",
    label="Train"
)

plt.plot(
    results_df["Min frequency"],
    results_df["Validation UNK ratio (%)"],
    marker="s",
    label="Validation"
)

plt.xlabel("Minimum token frequency")
plt.ylabel("Unknown-token ratio (%)")
plt.title("Vocabulary Size and Unknown-Token Trade-off")

plt.xticks(MIN_FREQUENCIES)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "04_unknown_token_ratio.png",
    dpi=300
)

plt.close()

print("\nVocabulary analysis completed successfully.")
print("Results saved to:", RESULTS_DIR)
