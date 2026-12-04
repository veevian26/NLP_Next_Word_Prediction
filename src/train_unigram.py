
from pathlib import Path
from collections import Counter
import json
import numpy as np
import pandas as pd

# ==========================================
# 1. Paths and configuration
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "preprocessed"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALPHAS = [0.0, 1.0]
TOP_K = 5


# ==========================================
# 2. Load vocabulary
# ==========================================

with open(
    DATA_DIR / "vocab.json",
    encoding="utf-8"
) as f:

    vocab = json.load(f)

token_to_id = vocab["token_to_id"]

id_to_token = {
    int(idx): token
    for idx, token in vocab["id_to_token"].items()
}

prediction_ids = np.array(
    vocab["prediction_ids"],
    dtype=np.int64
)

PAD_ID = token_to_id["<PAD>"]
BOS_ID = token_to_id["<BOS>"]
EOS_ID = token_to_id["<EOS>"]
UNK_ID = token_to_id["<UNK>"]

V = len(prediction_ids)

# Map vocabulary IDs to prediction positions
id_to_position = {
    int(token_id): position
    for position, token_id
    in enumerate(prediction_ids)
}


# ==========================================
# 3. Load encoded datasets
# ==========================================

def load_dataset(split):

    path = DATA_DIR / f"{split}_encoded.json"

    with open(path, encoding="utf-8") as f:
        return json.load(f)


train_data = load_dataset("train")
validation_data = load_dataset("validation")


# ==========================================
# 4. Extract prediction targets
# ==========================================

def extract_targets(records):

    targets = []

    for record in records:

        ids = record["token_ids"]

        assert ids[0] == BOS_ID
        assert ids[-1] == EOS_ID

        # Exclude BOS, include EOS
        for token_id in ids[1:]:

            if token_id == PAD_ID:
                continue

            assert token_id in id_to_position

            targets.append(token_id)

    return np.array(targets, dtype=np.int64)


train_targets = extract_targets(train_data)

validation_targets = extract_targets(
    validation_data
)

N = len(train_targets)

print("\n========== DATA VERIFICATION ==========")

print("Vocabulary size:", vocab["vocabulary_size"])
print("Prediction vocabulary size:", V)
print("Training sentences:", len(train_data))
print("Validation sentences:", len(validation_data))
print("Training targets:", N)
print("Validation targets:", len(validation_targets))

assert N == 213211
assert len(validation_targets) == 27109


# ==========================================
# 5. Train Unigram model
# ==========================================

# Training data only

unigram_counts = Counter(
    train_targets.tolist()
)

count_array = np.array(
    [
        unigram_counts[int(token_id)]
        for token_id in prediction_ids
    ],
    dtype=np.float64
)

assert count_array.sum() == N

print("\n========== TRAINING COUNTS ==========")

for token_id, count in unigram_counts.most_common(15):

    print(
        f"{id_to_token[token_id]:15s}"
        f" Count={count}"
    )


# ==========================================
# 6. Calculate probability distribution
# ==========================================

def calculate_probabilities(alpha):

    probabilities = (
        count_array + alpha
    ) / (
        N + alpha * V
    )

    # Probability distribution must sum to 1
    assert np.isclose(
        probabilities.sum(), 1.0
    )

    return probabilities


# ==========================================
# 7. Rank candidate tokens
# ==========================================

def rank_candidates(probabilities):

    # Primary sorting: descending probability
    # Tie-breaking: ascending token ID

    ranked_positions = np.lexsort(
        (prediction_ids, -probabilities)
    )

    ranks = np.empty(
        V, dtype=np.int64
    )

    ranks[ranked_positions] = np.arange(
        1, V + 1
    )

    return ranked_positions, ranks


# ==========================================
# 8. Evaluation metrics
# ==========================================

def evaluate(targets, probabilities):

    target_positions = np.array(
        [
            id_to_position[int(token_id)]
            for token_id in targets
        ],
        dtype=np.int64
    )

    true_probabilities = probabilities[
        target_positions
    ]

    zero_probability_count = int(
        np.sum(true_probabilities == 0)
    )

    # Perplexity and cross-entropy
    if zero_probability_count > 0:

        cross_entropy = float("inf")
        perplexity = float("inf")

    else:

        cross_entropy = float(
            -np.mean(
                np.log(true_probabilities)
            )
        )

        perplexity = float(
            np.exp(cross_entropy)
        )

    ranked_positions, ranks = rank_candidates(
        probabilities
    )

    true_ranks = ranks[target_positions]

    top1_accuracy = float(
        np.mean(true_ranks == 1)
    )

    top5_accuracy = float(
        np.mean(true_ranks <= TOP_K)
    )

    mrr = float(
        np.mean(1.0 / true_ranks)
    )

    return {
        "Prediction targets": len(targets),
        "Cross entropy": cross_entropy,
        "Perplexity": perplexity,
        "Top-1 accuracy": top1_accuracy,
        "Top-5 accuracy": top5_accuracy,
        "MRR": mrr,
        "Zero probability targets":
            zero_probability_count
    }


# ==========================================
# 9. Next-token prediction
# ==========================================

def predict_next(
    probabilities,
    context=None,
    top_k=5
):

    # Unigram does not use context.

    ranked_positions, _ = rank_candidates(
        probabilities
    )

    predictions = []

    for position in ranked_positions[:top_k]:

        token_id = int(
            prediction_ids[position]
        )

        predictions.append({
            "token": id_to_token[token_id],
            "token_id": token_id,
            "probability": float(
                probabilities[position]
            )
        })

    return predictions


# ==========================================
# 10. Train and evaluate both variants
# ==========================================

results = []
trained_models = {}

for alpha in ALPHAS:

    model_name = (
        "Unigram_MLE"
        if alpha == 0
        else "Unigram_Laplace"
    )

    probabilities = calculate_probabilities(
        alpha
    )

    trained_models[model_name] = probabilities

    print(f"\n========== {model_name} ==========")

    print("Alpha:", alpha)

    print(
        "Probability sum:",
        probabilities.sum()
    )

    print(
        "Zero-probability vocabulary entries:",
        int(np.sum(probabilities == 0))
    )

    for split, targets in [
        ("train", train_targets),
        ("validation", validation_targets)
    ]:

        metrics = evaluate(
            targets, probabilities
        )

        results.append({
            "Model": model_name,
            "Alpha": alpha,
            "Split": split,
            **metrics
        })

        print(f"\n{split.upper()}")

        for metric, value in metrics.items():

            if isinstance(value, float):
                print(f"{metric}: {value:.6f}")

            else:
                print(f"{metric}: {value}")

    # ======================================
    # 11. Save trained model
    # ======================================

    model_path = (
        MODEL_DIR /
        f"{model_name.lower()}.json"
    )

    model_output = {
        "model": model_name,
        "order": 1,
        "alpha": alpha,
        "vocabulary_size": V,
        "training_targets": N,
        "counts": {
            str(token_id): int(count)
            for token_id, count
            in unigram_counts.items()
        },
        "prediction_ids":
            prediction_ids.tolist(),
        "probabilities":
            probabilities.tolist()
    }

    with open(
        model_path, "w", encoding="utf-8"
    ) as f:

        json.dump(
            model_output,
            f,
            indent=2
        )

    print("\nModel saved:", model_path)


# ==========================================
# 12. Save evaluation results
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== UNIGRAM COMPARISON ==========")

print(
    results_df.to_string(
        index=False
    )
)

results_df.to_csv(
    RESULTS_DIR / "06_unigram_results.csv",
    index=False
)


# ==========================================
# 13. Demonstrate context independence
# ==========================================

laplace_probabilities = trained_models[
    "Unigram_Laplace"
]

example_contexts = [
    "i love",
    "she went to",
    "the weather is"
]

demonstration_results = []

print("\n========== NEXT-TOKEN PREDICTIONS ==========")

for context in example_contexts:

    predictions = predict_next(
        laplace_probabilities,
        context=context,
        top_k=TOP_K
    )

    print("\nContext:", context)

    for rank, prediction in enumerate(
        predictions, 1
    ):

        print(
            f"{rank}. "
            f"{prediction['token']:12s} "
            f"{prediction['probability']:.6f}"
        )

    demonstration_results.append({
        "context": context,
        "predictions": predictions
    })

with open(
    RESULTS_DIR / "06_unigram_predictions.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        demonstration_results,
        f,
        indent=2
    )


# ==========================================
# 14. Reload model and verify
# ==========================================

with open(
    MODEL_DIR / "unigram_laplace.json",
    encoding="utf-8"
) as f:

    loaded_model = json.load(f)

loaded_probabilities = np.array(
    loaded_model["probabilities"]
)

assert np.array_equal(
    loaded_probabilities,
    laplace_probabilities
)

assert loaded_model["prediction_ids"] == (
    prediction_ids.tolist()
)

original_predictions = predict_next(
    laplace_probabilities
)

loaded_predictions = predict_next(
    loaded_probabilities
)

assert original_predictions == loaded_predictions

print("\nModel loading verification passed.")
print("Unigram training completed successfully.")
