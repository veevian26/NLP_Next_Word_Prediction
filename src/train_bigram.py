
from pathlib import Path
from collections import Counter, defaultdict
import json
import math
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

ALPHAS = [0.0, 0.001, 0.01, 0.1, 1.0]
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

prediction_ids = sorted(
    vocab["prediction_ids"]
)

prediction_set = set(prediction_ids)

PAD_ID = token_to_id["<PAD>"]
BOS_ID = token_to_id["<BOS>"]
EOS_ID = token_to_id["<EOS>"]
UNK_ID = token_to_id["<UNK>"]

V = len(prediction_ids)

context_ids = set(
    token_to_id.values()
) - {PAD_ID, EOS_ID}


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
validation_data = load_dataset("validation")


# ==========================================
# 4. Extract Bigram prediction events
# ==========================================

def extract_bigrams(records):

    events = []

    for record in records:

        ids = record["token_ids"]

        assert ids[0] == BOS_ID
        assert ids[-1] == EOS_ID

        for i in range(1, len(ids)):

            context = ids[i - 1]
            target = ids[i]

            assert context in context_ids
            assert target in prediction_set

            events.append(
                (context, target)
            )

    return events


train_events = extract_bigrams(
    train_data
)

validation_events = extract_bigrams(
    validation_data
)

print("\n========== DATA VERIFICATION ==========")

print("Prediction vocabulary size:", V)
print("Context vocabulary size:", len(context_ids))
print("Training events:", len(train_events))
print("Validation events:", len(validation_events))

assert len(train_events) == 213211
assert len(validation_events) == 27109


# ==========================================
# 5. Train Bigram counts
# ==========================================

bigram_counts = defaultdict(Counter)
context_counts = Counter()

for context, target in train_events:

    bigram_counts[context][target] += 1
    context_counts[context] += 1

assert sum(
    context_counts.values()
) == len(train_events)

for context, counts in bigram_counts.items():

    assert sum(counts.values()) == (
        context_counts[context]
    )

print("\n========== MOST FREQUENT BIGRAMS ==========")

all_bigram_counts = Counter(train_events)

for (context, target), count in (
    all_bigram_counts.most_common(15)
):

    print(
        f"{id_to_token[context]} "
        f"-> {id_to_token[target]} "
        f"| Count={count}"
    )


# ==========================================
# 6. Bigram probability
# ==========================================

def get_probability(
    context,
    target,
    alpha,
    counts,
    totals
):

    context_count = totals.get(
        context, 0
    )

    joint_count = counts.get(
        context, {}
    ).get(target, 0)

    denominator = (
        context_count + alpha * V
    )

    # MLE is undefined for an unseen context.
    # Return zero as a failure indicator.
    if denominator == 0:
        return 0.0

    return (
        joint_count + alpha
    ) / denominator


# ==========================================
# 7. Efficient candidate ranking
# ==========================================

# All observed candidates rank above unseen
# candidates for both MLE and Laplace.
# Ties are resolved by ascending token ID.

global_positions = {
    token_id: position
    for position, token_id
    in enumerate(prediction_ids, 1)
}


def build_rank_cache(counts):

    cache = {}

    for context, targets in counts.items():

        ordered = sorted(
            targets,
            key=lambda token_id: (
                -targets[token_id],
                token_id
            )
        )

        observed_ranks = {
            token_id: rank
            for rank, token_id
            in enumerate(ordered, 1)
        }

        observed_ids = np.array(
            sorted(targets),
            dtype=np.int64
        )

        cache[context] = {
            "ordered": ordered,
            "observed_ranks": observed_ranks,
            "observed_ids": observed_ids
        }

    return cache


rank_cache = build_rank_cache(
    bigram_counts
)


def get_rank(context, target):

    info = rank_cache.get(context)

    # Unseen context: all scores are tied.
    if info is None:
        return global_positions[target]

    if target in info["observed_ranks"]:

        return info["observed_ranks"][target]

    # Unseen candidates follow all observed
    # candidates, ordered by token ID.

    observed_before = int(
        np.searchsorted(
            info["observed_ids"],
            target,
            side="left"
        )
    )

    return (
        len(info["ordered"])
        + global_positions[target]
        - observed_before
    )


# ==========================================
# 8. Evaluation
# ==========================================

def evaluate(events, alpha):

    total = len(events)

    negative_log_likelihood = 0.0
    zero_probability_count = 0

    unseen_bigram_count = 0
    unseen_context_count = 0

    top1_correct = 0
    top5_correct = 0
    reciprocal_rank_sum = 0.0

    for context, target in events:

        context_count = context_counts.get(
            context, 0
        )

        joint_count = bigram_counts.get(
            context, {}
        ).get(target, 0)

        if context_count == 0:
            unseen_context_count += 1

        if joint_count == 0:
            unseen_bigram_count += 1

        probability = get_probability(
            context,
            target,
            alpha,
            bigram_counts,
            context_counts
        )

        if probability == 0:

            zero_probability_count += 1

        else:

            negative_log_likelihood -= (
                math.log(probability)
            )

        # Undefined MLE contexts count as
        # prediction failures, not valid rankings.
        if alpha == 0 and context_count == 0:
            continue

        rank = get_rank(
            context, target
        )

        top1_correct += int(rank == 1)
        top5_correct += int(rank <= TOP_K)

        reciprocal_rank_sum += 1.0 / rank

    if zero_probability_count > 0:

        cross_entropy = float("inf")
        perplexity = float("inf")

    else:

        cross_entropy = (
            negative_log_likelihood / total
        )

        perplexity = math.exp(
            cross_entropy
        )

    return {
        "Prediction targets": total,
        "Cross entropy": cross_entropy,
        "Perplexity": perplexity,
        "Top-1 accuracy":
            top1_correct / total,
        "Top-5 accuracy":
            top5_correct / total,
        "MRR":
            reciprocal_rank_sum / total,
        "Zero probability targets":
            zero_probability_count,
        "Unseen bigram count":
            unseen_bigram_count,
        "Unseen bigram ratio (%)":
            unseen_bigram_count / total * 100,
        "Unseen context count":
            unseen_context_count,
        "Unseen context ratio (%)":
            unseen_context_count / total * 100
    }


# ==========================================
# 9. Probability normalization verification
# ==========================================

print("\n========== PROBABILITY VERIFICATION ==========")

for alpha in ALPHAS:

    for context in context_ids:

        total_count = context_counts.get(
            context, 0
        )

        denominator = (
            total_count + alpha * V
        )

        if denominator == 0:
            continue

        observed_total = sum(
            bigram_counts.get(
                context, {}
            ).values()
        )

        probability_sum = (
            observed_total + alpha * V
        ) / denominator

        assert math.isclose(
            probability_sum, 1.0
        )

    print(
        f"Alpha={alpha}: "
        "Normalization verified"
    )


# ==========================================
# 10. Evaluate and save models
# ==========================================

results = []

for alpha in ALPHAS:

    if alpha == 0:
        model_name = "Bigram_MLE"
    elif alpha == 1:
        model_name = "Bigram_Laplace"

    else:
        model_name = f"Bigram_AddK_{alpha}"

    print(f"\n========== {model_name} ==========")

    for split, events in [
        ("train", train_events),
        ("validation", validation_events)
    ]:

        metrics = evaluate(
            events, alpha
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

    model_output = {
        "model": model_name,
        "order": 2,
        "alpha": alpha,
        "prediction_vocabulary_size": V,
        "training_targets": len(train_events),
        "prediction_ids": prediction_ids,
        "context_counts": {
            str(context): count
            for context, count
            in context_counts.items()
        },
        "bigram_counts": {
            str(context): {
                str(target): count
                for target, count
                in targets.items()
            }
            for context, targets
            in bigram_counts.items()
        }
    }

    model_path = (
        MODEL_DIR /
        f"{model_name.lower()}.json"
    )

    with open(
        model_path, "w", encoding="utf-8"
    ) as f:

        json.dump(
            model_output, f
        )

    print("\nModel saved:", model_path)


# ==========================================
# 11. Save evaluation results
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== BIGRAM COMPARISON ==========")

print(results_df.to_string(index=False))

results_df.to_csv(
    RESULTS_DIR / "07_bigram_results.csv",
    index=False
)

# Select the best smoothing configuration
# using validation perplexity only.

validation_results = results_df[
    (results_df["Split"] == "validation")
    & (results_df["Alpha"] > 0)
]

best_row = validation_results.loc[
    validation_results["Perplexity"].idxmin()
]

best_alpha = float(best_row["Alpha"])

print("\n========== BEST BIGRAM SMOOTHING ==========")

print("Best alpha:", best_alpha)

print(
    "Validation perplexity:",
    best_row["Perplexity"]
)

best_config = {
    "model": best_row["Model"],
    "alpha": best_alpha,
    "validation_perplexity": float(
        best_row["Perplexity"]
    )
}

with open(
    RESULTS_DIR / "07_bigram_best_config.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(best_config, f, indent=2)


# ==========================================
# 12. Bigram sparsity analysis
# ==========================================

theoretical_bigrams = (
    len(context_ids) * V
)

observed_bigrams = sum(
    len(targets)
    for targets in bigram_counts.values()
)

unobserved_bigrams = (
    theoretical_bigrams - observed_bigrams
)

density = (
    observed_bigrams /
    theoretical_bigrams
)

sparsity = 1.0 - density

singleton_bigrams = sum(
    count == 1
    for count in all_bigram_counts.values()
)

sparsity_results = {
    "Context vocabulary size":
        len(context_ids),
    "Prediction vocabulary size": V,
    "Theoretical bigrams":
        theoretical_bigrams,
    "Observed unique bigrams":
        observed_bigrams,
    "Unobserved theoretical bigrams":
        unobserved_bigrams,
    "Bigram density (%)":
        density * 100,
    "Bigram sparsity (%)":
        sparsity * 100,
    "Singleton bigrams":
        singleton_bigrams,
    "Singleton bigram ratio (%)":
        singleton_bigrams /
        observed_bigrams * 100
}

print("\n========== BIGRAM SPARSITY ANALYSIS ==========")

for metric, value in sparsity_results.items():

    if isinstance(value, float):
        print(f"{metric}: {value:.6f}")
    else:
        print(f"{metric}: {value:,}")

with open(
    RESULTS_DIR / "07_bigram_sparsity.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        sparsity_results, f, indent=2
    )


# ==========================================
# 13. Next-token prediction
# ==========================================

def predict_next(
    context,
    alpha,
    counts,
    totals,
    top_k=5
):

    if alpha == 0 and totals.get(context, 0) == 0:
        return []

    observed = counts.get(
        context, {}
    )

    ordered = sorted(
        observed,
        key=lambda target: (
            -observed[target],
            target
        )
    )

    candidates = ordered[:top_k]

    if len(candidates) < top_k:

        for token_id in prediction_ids:

            if token_id not in observed:

                candidates.append(token_id)

            if len(candidates) == top_k:
                break

    return [
        {
            "token": id_to_token[target],
            "token_id": target,
            "probability": get_probability(
                context,
                target,
                alpha,
                counts,
                totals
            )
        }
        for target in candidates
    ]


# ==========================================
# 14. Demonstrate contextual predictions
# ==========================================

example_contexts = [
    "i love",
    "she went to",
    "the weather is"
]

demonstration_results = []

print("\n========== NEXT-TOKEN PREDICTIONS ==========")

for text in example_contexts:

    tokens = text.lower().split()

    context_word = (
        tokens[-1] if tokens else "<BOS>"
    )

    context_id = token_to_id.get(
        context_word, UNK_ID
    )

    predictions = predict_next(
        context_id,
        1.0,
        bigram_counts,
        context_counts,
        TOP_K
    )

    print("\nInput:", text)
    print("Used context:", id_to_token[context_id])

    print(
        "Context count:",
        context_counts.get(context_id, 0)
    )

    for rank, prediction in enumerate(
        predictions, 1
    ):

        target_id = prediction["token_id"]

        count = bigram_counts.get(
            context_id, {}
        ).get(target_id, 0)

        print(
            f"{rank}. "
            f"{prediction['token']:12s} "
            f"P={prediction['probability']:.6f} "
            f"Count={count}"
        )

    demonstration_results.append({
        "input": text,
        "used_context":
            id_to_token[context_id],
        "predictions": predictions
    })

with open(
    RESULTS_DIR / "07_bigram_predictions.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        demonstration_results,
        f,
        indent=2
    )


# ==========================================
# 15. Reload model and verify
# ==========================================

with open(
    MODEL_DIR / "bigram_laplace.json",
    encoding="utf-8"
) as f:

    loaded = json.load(f)

loaded_counts = {
    int(context): {
        int(target): count
        for target, count in targets.items()
    }
    for context, targets
    in loaded["bigram_counts"].items()
}

loaded_totals = {
    int(context): count
    for context, count
    in loaded["context_counts"].items()
}

assert loaded["prediction_ids"] == prediction_ids

for text in example_contexts:

    context = token_to_id.get(
        text.lower().split()[-1],
        UNK_ID
    )

    original = predict_next(
        context,
        1.0,
        bigram_counts,
        context_counts
    )

    restored = predict_next(
        context,
        loaded["alpha"],
        loaded_counts,
        loaded_totals
    )

    assert original == restored

print("\nModel loading verification passed.")
print("Bigram training completed successfully.")
