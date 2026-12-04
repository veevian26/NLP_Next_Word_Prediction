
from pathlib import Path
from collections import Counter, defaultdict
import json
import math
import pickle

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

ALPHA_UNIGRAM = 0.0
ALPHA_BIGRAM = 0.01
ALPHA_TRIGRAM = 0.001

GRID_DIVISIONS = 10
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

prediction_ids = sorted(vocab["prediction_ids"])

prediction_set = set(prediction_ids)

id_to_position = {
    token_id: position
    for position, token_id in enumerate(
        prediction_ids
    )
}

BOS_ID = token_to_id["<BOS>"]
EOS_ID = token_to_id["<EOS>"]
UNK_ID = token_to_id["<UNK>"]
PAD_ID = token_to_id["<PAD>"]

V = len(prediction_ids)


# ==========================================
# 3. Load encoded datasets
# ==========================================

def load_dataset(split):

    with open(
        DATA_DIR / f"{split}_encoded.json",
        encoding="utf-8"
    ) as f:
        return json.load(f)


train_data = load_dataset("train")

validation_data = load_dataset(
    "validation"
)


# ==========================================
# 4. Extract prediction events
# ==========================================

def extract_events(records):

    events = []

    for record in records:

        ids = record["token_ids"]

        assert ids[0] == BOS_ID
        assert ids[-1] == EOS_ID

        ids = [BOS_ID] + ids

        for i in range(2, len(ids)):

            first = ids[i - 2]
            second = ids[i - 1]
            target = ids[i]

            assert target in prediction_set

            events.append(
                (first, second, target)
            )

    return events


train_events = extract_events(train_data)

validation_events = extract_events(
    validation_data
)

print("\n========== DATA VERIFICATION ==========")

print("Prediction vocabulary size:", V)
print("Training events:", len(train_events))
print("Validation events:", len(validation_events))

assert len(train_events) == 213211
assert len(validation_events) == 27109


# ==========================================
# 5. Construct training counts
# ==========================================

unigram_counts = Counter()

bigram_counts = defaultdict(Counter)
bigram_totals = Counter()

trigram_counts = defaultdict(Counter)
trigram_totals = Counter()

for first, second, target in train_events:

    unigram_counts[target] += 1

    bigram_counts[second][target] += 1
    bigram_totals[second] += 1

    context = (first, second)

    trigram_counts[context][target] += 1
    trigram_totals[context] += 1

N = sum(unigram_counts.values())

assert N == len(train_events)

assert sum(
    bigram_totals.values()
) == N

assert sum(
    trigram_totals.values()
) == N

print("\n========== TRAINING COUNTS ==========")

print(
    "Unique unigrams:",
    len(unigram_counts)
)

print(
    "Unique bigrams:",
    sum(len(x) for x in bigram_counts.values())
)

print(
    "Unique trigrams:",
    sum(len(x) for x in trigram_counts.values())
)


# ==========================================
# 6. Component probabilities
# ==========================================

def unigram_probability(target):

    return (
        unigram_counts.get(target, 0)
        + ALPHA_UNIGRAM
    ) / (
        N + ALPHA_UNIGRAM * V
    )


def bigram_probability(second, target):

    count = bigram_counts.get(
        second, {}
    ).get(target, 0)

    total = bigram_totals.get(second, 0)

    return (
        count + ALPHA_BIGRAM
    ) / (
        total + ALPHA_BIGRAM * V
    )


def trigram_probability(first, second, target):

    context = (first, second)

    count = trigram_counts.get(
        context, {}
    ).get(target, 0)

    total = trigram_totals.get(context, 0)

    return (
        count + ALPHA_TRIGRAM
    ) / (
        total + ALPHA_TRIGRAM * V
    )


# ==========================================
# 7. Precompute target probabilities
# ==========================================

def component_probabilities(events):

    probabilities = np.empty(
        (len(events), 3),
        dtype=np.float64
    )

    for i, (first, second, target) in enumerate(
        events
    ):

        probabilities[i, 0] = (
            unigram_probability(target)
        )

        probabilities[i, 1] = (
            bigram_probability(second, target)
        )

        probabilities[i, 2] = (
            trigram_probability(
                first, second, target
            )
        )

    assert np.all(probabilities > 0)

    return probabilities


train_probs = component_probabilities(
    train_events
)

validation_probs = component_probabilities(
    validation_events
)


# ==========================================
# 8. Perplexity calculation
# ==========================================

def calculate_perplexity(probabilities):

    if np.any(probabilities <= 0):

        return float("inf"), float("inf")

    cross_entropy = float(
        -np.mean(np.log(probabilities))
    )

    perplexity = math.exp(cross_entropy)

    return cross_entropy, perplexity


# Verify component models
print("\n========== COMPONENT VERIFICATION ==========")

for i, name in enumerate([
    "Unigram",
    "Bigram",
    "Trigram"
]):

    _, ppl = calculate_perplexity(
        validation_probs[:, i]
    )

    print(
        f"{name} validation PPL: {ppl:.6f}"
    )


# ==========================================
# 9. Generate interpolation weights
# ==========================================

weight_combinations = []

for i in range(GRID_DIVISIONS + 1):

    for j in range(GRID_DIVISIONS - i + 1):

        k = GRID_DIVISIONS - i - j

        weights = np.array(
            [i, j, k],
            dtype=np.float64
        ) / GRID_DIVISIONS

        assert np.isclose(
            weights.sum(), 1.0
        )

        weight_combinations.append(weights)

print("\n========== GRID SEARCH ==========")

print(
    "Total weight combinations:",
    len(weight_combinations)
)


# ==========================================
# 10. Optimize weights using validation
# ==========================================

grid_results = []

for weights in weight_combinations:

    combined_probs = validation_probs @ weights

    cross_entropy, perplexity = (
        calculate_perplexity(combined_probs)
    )

    grid_results.append({
        "Lambda unigram": float(weights[0]),
        "Lambda bigram": float(weights[1]),
        "Lambda trigram": float(weights[2]),
        "Validation cross entropy": cross_entropy,
        "Validation perplexity": perplexity
    })


grid_df = pd.DataFrame(grid_results)

grid_df = grid_df.sort_values(
    "Validation perplexity"
).reset_index(drop=True)

grid_df.to_csv(
    RESULTS_DIR / "09_interpolation_grid_search.csv",
    index=False
)

best_row = grid_df.iloc[0]

best_weights = np.array([
    best_row["Lambda unigram"],
    best_row["Lambda bigram"],
    best_row["Lambda trigram"]
])

print("\n========== TOP 10 CONFIGURATIONS ==========")

print(
    grid_df.head(10).to_string(index=False)
)

print("\n========== BEST INTERPOLATION ==========")

print("Unigram weight:", best_weights[0])
print("Bigram weight:", best_weights[1])
print("Trigram weight:", best_weights[2])

print(
    "Validation perplexity:",
    best_row["Validation perplexity"]
)


# ==========================================
# 11. Full probability distributions
# ==========================================

unigram_vector = np.array([
    unigram_probability(target)
    for target in prediction_ids
])

assert np.isclose(
    unigram_vector.sum(), 1.0
)


def conditional_distribution(
    counts,
    total,
    alpha
):

    denominator = total + alpha * V

    probabilities = np.full(
        V,
        alpha / denominator,
        dtype=np.float64
    )

    for target, count in counts.items():

        position = id_to_position[target]

        probabilities[position] += (
            count / denominator
        )

    return probabilities


def get_distribution(
    first,
    second,
    weights
):

    bigram_vector = conditional_distribution(
        bigram_counts.get(second, {}),
        bigram_totals.get(second, 0),
        ALPHA_BIGRAM
    )

    context = (first, second)

    trigram_vector = conditional_distribution(
        trigram_counts.get(context, {}),
        trigram_totals.get(context, 0),
        ALPHA_TRIGRAM
    )

    combined = (
        weights[0] * unigram_vector
        + weights[1] * bigram_vector
        + weights[2] * trigram_vector
    )

    return combined


# ==========================================
# 12. Ranking evaluation
# ==========================================

def evaluate(events, probabilities, weights):

    combined_probs = probabilities @ weights

    cross_entropy, perplexity = (
        calculate_perplexity(combined_probs)
    )

    grouped_targets = defaultdict(Counter)

    for first, second, target in events:

        grouped_targets[
            (first, second)
        ][target] += 1

    top1_correct = 0
    top5_correct = 0
    reciprocal_rank_sum = 0.0

    total = len(events)

    for (first, second), targets in (
        grouped_targets.items()
    ):

        distribution = get_distribution(
            first,
            second,
            weights
        )

        assert np.isclose(
            distribution.sum(), 1.0
        )

        # Stable sorting preserves ascending
        # token-ID order for equal probabilities.
        ordered = np.argsort(
            -distribution,
            kind="stable"
        )

        ranks = np.empty(
            V,
            dtype=np.int32
        )

        ranks[ordered] = np.arange(
            1, V + 1
        )

        for target, count in targets.items():

            position = id_to_position[target]

            rank = int(ranks[position])

            top1_correct += (
                count * int(rank == 1)
            )

            top5_correct += (
                count * int(rank <= TOP_K)
            )

            reciprocal_rank_sum += (
                count / rank
            )

    return {
        "Prediction targets": total,
        "Cross entropy": cross_entropy,
        "Perplexity": perplexity,
        "Top-1 accuracy": top1_correct / total,
        "Top-5 accuracy": top5_correct / total,
        "MRR": reciprocal_rank_sum / total,
        "Zero probability targets": int(
            np.sum(combined_probs <= 0)
        )
    }


# ==========================================
# 13. Evaluate selected model
# ==========================================

results = []

for split, events, probabilities in [
    ("train", train_events, train_probs),
    (
        "validation",
        validation_events,
        validation_probs
    )
]:

    print(f"\nEvaluating {split}...")

    metrics = evaluate(
        events,
        probabilities,
        best_weights
    )

    results.append({
        "Model": "Interpolated_Ngram",
        "Split": split,
        **metrics
    })

    print(f"\n========== {split.upper()} ==========")

    for metric, value in metrics.items():

        if isinstance(value, float):

            print(f"{metric}: {value:.6f}")

        else:

            print(f"{metric}: {value}")


results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS_DIR / "09_interpolated_results.csv",
    index=False
)


# ==========================================
# 14. Seen/unseen context analysis
# ==========================================

categories = {
    "Seen trigram": [],
    "Seen context, unseen trigram": [],
    "Unseen context": []
}

for i, (first, second, target) in enumerate(
    validation_events
):

    context = (first, second)

    if context not in trigram_totals:

        category = "Unseen context"

    elif target not in trigram_counts[context]:

        category = "Seen context, unseen trigram"

    else:

        category = "Seen trigram"

    categories[category].append(i)


category_results = []

print("\n========== GENERALIZATION ANALYSIS ==========")

for category, indices in categories.items():

    if not indices:
        continue

    subset = validation_probs[indices]

    combined = subset @ best_weights

    _, unigram_ppl = calculate_perplexity(
        subset[:, 0]
    )

    _, bigram_ppl = calculate_perplexity(
        subset[:, 1]
    )

    _, trigram_ppl = calculate_perplexity(
        subset[:, 2]
    )

    _, interpolated_ppl = calculate_perplexity(
        combined
    )

    category_results.append({
        "Category": category,
        "Events": len(indices),
        "Ratio (%)": (
            len(indices)
            / len(validation_events)
            * 100
        ),
        "Unigram PPL": unigram_ppl,
        "Bigram PPL": bigram_ppl,
        "Trigram PPL": trigram_ppl,
        "Interpolated PPL": interpolated_ppl
    })


category_df = pd.DataFrame(category_results)

print(
    category_df.to_string(index=False)
)

category_df.to_csv(
    RESULTS_DIR / "09_generalization_analysis.csv",
    index=False
)


# ==========================================
# 15. Save selected configuration
# ==========================================

config = {
    "model": "Interpolated_Ngram",

    "alpha_unigram": ALPHA_UNIGRAM,
    "alpha_bigram": ALPHA_BIGRAM,
    "alpha_trigram": ALPHA_TRIGRAM,

    "lambda_unigram": float(best_weights[0]),
    "lambda_bigram": float(best_weights[1]),
    "lambda_trigram": float(best_weights[2]),

    "prediction_vocabulary_size": V,

    "grid_step": 1 / GRID_DIVISIONS,

    "validation_perplexity": float(
        best_row["Validation perplexity"]
    )
}

with open(
    RESULTS_DIR / "09_interpolation_config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(config, f, indent=2)


# ==========================================
# 16. Save trained model
# ==========================================

model = {
    "config": config,
    "prediction_ids": prediction_ids,
    "unigram_counts": unigram_counts,
    "bigram_counts": dict(bigram_counts),
    "bigram_totals": bigram_totals,
    "trigram_counts": dict(trigram_counts),
    "trigram_totals": trigram_totals,
    "training_targets": N
}

model_path = (
    MODEL_DIR / "interpolated_ngram.pkl"
)

with open(model_path, "wb") as f:

    pickle.dump(
        model,
        f,
        protocol=pickle.HIGHEST_PROTOCOL
    )

print("\nModel saved:", model_path)


# ==========================================
# 17. Next-token prediction
# ==========================================

def encode_context(text):

    tokens = text.lower().split()

    ids = [
        token_to_id.get(token, UNK_ID)
        for token in tokens
    ]

    ids = [BOS_ID, BOS_ID] + ids

    return tuple(ids[-2:])


def predict_next(text, weights, top_k=5):

    first, second = encode_context(text)

    distribution = get_distribution(
        first,
        second,
        weights
    )

    assert np.isclose(
        distribution.sum(), 1.0
    )

    ordered = np.argsort(
        -distribution,
        kind="stable"
    )[:top_k]

    predictions = []

    for position in ordered:

        target = prediction_ids[position]

        predictions.append({
            "token": id_to_token[target],
            "probability": float(
                distribution[position]
            )
        })

    return predictions


examples = [
    "i love",
    "she went to",
    "the weather is",
    "my name is",
    "the problem is",
    "the food is"
]

prediction_results = []

print("\n========== NEXT-TOKEN PREDICTIONS ==========")

for text in examples:

    context = encode_context(text)

    predictions = predict_next(
        text,
        best_weights
    )

    print("\nInput:", text)

    print(
        "Context:",
        [id_to_token[idx] for idx in context]
    )

    for rank, prediction in enumerate(
        predictions, 1
    ):

        print(
            f"{rank}. "
            f"{prediction['token']:12s} "
            f"P={prediction['probability']:.6f}"
        )

    prediction_results.append({
        "input": text,
        "predictions": predictions
    })


with open(
    RESULTS_DIR / "09_interpolated_predictions.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        prediction_results,
        f,
        indent=2
    )


# ==========================================
# 18. Reload model and verify
# ==========================================

original_predictions = {
    text: predict_next(text, best_weights)
    for text in examples
}

# Only load trusted pickle files.
with open(model_path, "rb") as f:

    loaded = pickle.load(f)

assert loaded["prediction_ids"] == prediction_ids

unigram_counts = loaded["unigram_counts"]
bigram_counts = loaded["bigram_counts"]
bigram_totals = loaded["bigram_totals"]
trigram_counts = loaded["trigram_counts"]
trigram_totals = loaded["trigram_totals"]

N = loaded["training_targets"]

ALPHA_UNIGRAM = loaded["config"]["alpha_unigram"]
ALPHA_BIGRAM = loaded["config"]["alpha_bigram"]
ALPHA_TRIGRAM = loaded["config"]["alpha_trigram"]

loaded_weights = np.array([
    loaded["config"]["lambda_unigram"],
    loaded["config"]["lambda_bigram"],
    loaded["config"]["lambda_trigram"]
])

unigram_vector = np.array([
    unigram_probability(target)
    for target in prediction_ids
])

for text in examples:

    restored = predict_next(
        text,
        loaded_weights
    )

    assert restored == original_predictions[text]

print("\nModel loading verification passed.")

print(
    "Interpolated N-gram training "
    "completed successfully."
)
