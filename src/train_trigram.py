
from pathlib import Path
from collections import Counter, defaultdict
from bisect import bisect_left
import json
import math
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

prediction_ids = sorted(vocab["prediction_ids"])
prediction_set = set(prediction_ids)

PAD_ID = token_to_id["<PAD>"]
BOS_ID = token_to_id["<BOS>"]
EOS_ID = token_to_id["<EOS>"]
UNK_ID = token_to_id["<UNK>"]

V = len(prediction_ids)

# Tokens that can occur inside a sentence
lexical_ids = prediction_set - {EOS_ID}

context_ids = lexical_ids | {BOS_ID}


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
# 4. Extract Trigram prediction events
# ==========================================

def extract_trigrams(records):

    events = []

    for record in records:

        ids = record["token_ids"]

        assert ids[0] == BOS_ID
        assert ids[-1] == EOS_ID

        # Add one additional BOS
        ids = [BOS_ID] + ids

        for i in range(2, len(ids)):

            context = (
                ids[i - 2],
                ids[i - 1]
            )

            target = ids[i]

            assert context[0] in context_ids
            assert context[1] in context_ids
            assert target in prediction_set

            # BOS cannot occur after a lexical token
            assert not (
                context[1] == BOS_ID
                and context[0] != BOS_ID
            )

            events.append((context, target))

    return events


train_events = extract_trigrams(train_data)

validation_events = extract_trigrams(
    validation_data
)

print("\n========== DATA VERIFICATION ==========")

print("Prediction vocabulary size:", V)
print("Training events:", len(train_events))
print("Validation events:", len(validation_events))

assert len(train_events) == 213211
assert len(validation_events) == 27109


# ==========================================
# 5. Train Trigram counts
# ==========================================

trigram_counts = defaultdict(Counter)
context_counts = Counter()

for context, target in train_events:

    trigram_counts[context][target] += 1
    context_counts[context] += 1

assert sum(context_counts.values()) == len(
    train_events
)

for context, counts in trigram_counts.items():

    assert sum(counts.values()) == (
        context_counts[context]
    )

all_trigram_counts = Counter(train_events)

print("\n========== MOST FREQUENT TRIGRAMS ==========")

for (context, target), count in (
    all_trigram_counts.most_common(15)
):

    first, second = context

    print(
        f"{id_to_token[first]} "
        f"{id_to_token[second]} "
        f"-> {id_to_token[target]} "
        f"| Count={count}"
    )


# ==========================================
# 6. Trigram probability
# ==========================================

def get_probability(
    context,
    target,
    alpha,
    counts,
    totals
):

    context_count = totals.get(context, 0)

    joint_count = counts.get(
        context, {}
    ).get(target, 0)

    denominator = context_count + alpha * V

    # Undefined MLE for unseen context
    if denominator == 0:
        return 0.0

    return (
        joint_count + alpha
    ) / denominator


# ==========================================
# 7. Efficient candidate ranking
# ==========================================

global_positions = {
    token_id: position
    for position, token_id in enumerate(
        prediction_ids, 1
    )
}

rank_cache = {}

for context, targets in trigram_counts.items():

    ordered = sorted(
        targets,
        key=lambda token_id: (
            -targets[token_id],
            token_id
        )
    )

    rank_cache[context] = {
        "ordered": ordered,

        "observed_ranks": {
            token_id: rank
            for rank, token_id in enumerate(
                ordered, 1
            )
        },

        "observed_ids": sorted(targets)
    }


def get_rank(context, target):

    info = rank_cache.get(context)

    # Uniform distribution for smoothed
    # unseen contexts
    if info is None:
        return global_positions[target]

    if target in info["observed_ranks"]:

        return info["observed_ranks"][target]

    observed_before = bisect_left(
        info["observed_ids"],
        target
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
    unseen_trigram_count = 0
    unseen_context_count = 0

    top1_correct = 0
    top5_correct = 0
    reciprocal_rank_sum = 0.0

    for context, target in events:

        context_count = context_counts.get(
            context, 0
        )

        joint_count = trigram_counts.get(
            context, {}
        ).get(target, 0)

        if context_count == 0:
            unseen_context_count += 1

        if joint_count == 0:
            unseen_trigram_count += 1

        probability = get_probability(
            context,
            target,
            alpha,
            trigram_counts,
            context_counts
        )

        if probability == 0:

            zero_probability_count += 1

        else:

            negative_log_likelihood -= (
                math.log(probability)
            )

        # Undefined MLE contexts are failures
        if alpha == 0 and context_count == 0:
            continue

        rank = get_rank(context, target)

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

        perplexity = math.exp(cross_entropy)

    return {
        "Prediction targets": total,
        "Cross entropy": cross_entropy,
        "Perplexity": perplexity,
        "Top-1 accuracy": top1_correct / total,
        "Top-5 accuracy": top5_correct / total,
        "MRR": reciprocal_rank_sum / total,

        "Zero probability targets":
            zero_probability_count,

        "Unseen trigram count":
            unseen_trigram_count,

        "Unseen trigram ratio (%)":
            unseen_trigram_count / total * 100,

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

    for context, total_count in (
        context_counts.items()
    ):

        observed_total = sum(
            trigram_counts[context].values()
        )

        probability_sum = (
            observed_total + alpha * V
        ) / (
            total_count + alpha * V
        )

        assert math.isclose(
            probability_sum, 1.0
        )

    if alpha > 0:

        # Unseen contexts become uniform
        assert math.isclose(
            V * (alpha / (alpha * V)),
            1.0
        )

    print(f"Alpha={alpha}: Normalization verified")


# ==========================================
# 10. Evaluate all smoothing configurations
# ==========================================

results = []

for alpha in ALPHAS:

    if alpha == 0:

        model_name = "Trigram_MLE"

    elif alpha == 1:

        model_name = "Trigram_Laplace"

    else:

        model_name = f"Trigram_AddK_{alpha}"

    print(f"\n========== {model_name} ==========")

    for split, events in [
        ("train", train_events),
        ("validation", validation_events)
    ]:

        metrics = evaluate(events, alpha)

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


# ==========================================
# 11. Select smoothing using validation only
# ==========================================

results_df = pd.DataFrame(results)

validation_results = results_df[
    (results_df["Split"] == "validation")
    & (results_df["Alpha"] > 0)
]

best_row = validation_results.loc[
    validation_results["Perplexity"].idxmin()
]

best_alpha = float(best_row["Alpha"])

print("\n========== BEST SMOOTHING ==========")

print("Best alpha:", best_alpha)
print(
    "Validation perplexity:",
    best_row["Perplexity"]
)

print("\n========== TRIGRAM COMPARISON ==========")

print(results_df.to_string(index=False))

results_df.to_csv(
    RESULTS_DIR / "08_trigram_results.csv",
    index=False
)


# ==========================================
# 12. Save trained models
# ==========================================

def save_model(filename, alpha):

    model_output = {
        "order": 3,
        "alpha": alpha,
        "prediction_vocabulary_size": V,
        "prediction_ids": prediction_ids,
        "training_targets": len(train_events),

        "context_counts": {
            f"{a},{b}": count
            for (a, b), count
            in context_counts.items()
        },

        "trigram_counts": {
            f"{a},{b}": {
                str(target): count
                for target, count
                in targets.items()
            }
            for (a, b), targets
            in trigram_counts.items()
        }
    }

    path = MODEL_DIR / filename

    with open(
        path, "w", encoding="utf-8"
    ) as f:
        json.dump(model_output, f)

    print("Model saved:", path)


save_model("trigram_mle.json", 0.0)
save_model("trigram_laplace.json", 1.0)
save_model("trigram_best_addk.json", best_alpha)


# ==========================================
# 13. Trigram sparsity analysis
# ==========================================

L = len(lexical_ids)

# Allowed two-token contexts:
# (BOS, BOS)
# (BOS, lexical token)
# (lexical token, lexical token)

theoretical_contexts = (
    1 + L + L ** 2
)

# Conventional V^3 space
conventional_trigrams = V ** 3

# Boundary-aware space:
# Empty sentences are excluded, so
# (BOS, BOS, EOS) is not allowed.

theoretical_trigrams = (
    theoretical_contexts * V - 1
)

observed_trigrams = sum(
    len(targets)
    for targets in trigram_counts.values()
)

observed_contexts = len(context_counts)

density = (
    observed_trigrams / theoretical_trigrams
)

sparsity = 1.0 - density

singleton_trigrams = sum(
    count == 1
    for count in all_trigram_counts.values()
)

sparsity_results = {
    "Prediction vocabulary size": V,

    "Conventional theoretical trigrams":
        conventional_trigrams,

    "Boundary-aware theoretical contexts":
        theoretical_contexts,

    "Observed unique contexts":
        observed_contexts,

    "Boundary-aware theoretical trigrams":
        theoretical_trigrams,

    "Observed unique trigrams":
        observed_trigrams,

    "Unobserved theoretical trigrams":
        theoretical_trigrams - observed_trigrams,

    "Trigram density (%)":
        density * 100,

    "Trigram sparsity (%)":
        sparsity * 100,

    "Singleton trigrams":
        singleton_trigrams,

    "Singleton trigram ratio (%)":
        singleton_trigrams /
        observed_trigrams * 100
}

print("\n========== TRIGRAM SPARSITY ANALYSIS ==========")

for metric, value in sparsity_results.items():

    if isinstance(value, float):
        print(f"{metric}: {value:.8f}")
    else:
        print(f"{metric}: {value:,}")

with open(
    RESULTS_DIR / "08_trigram_sparsity.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(sparsity_results, f, indent=2)


# ==========================================
# 14. Next-token prediction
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

    observed = counts.get(context, {})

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


def encode_context(text):

    tokens = text.lower().split()

    ids = [
        token_to_id.get(token, UNK_ID)
        for token in tokens
    ]

    # Ensure at least two context positions
    ids = [BOS_ID, BOS_ID] + ids

    return tuple(ids[-2:])


# ==========================================
# 15. Demonstrate contextual predictions
# ==========================================

example_contexts = [
    "i love",
    "she went to",
    "the weather is",
    "my name is",
    "the problem is",
    "the food is"
]

demonstration_results = []

print("\n========== NEXT-TOKEN PREDICTIONS ==========")

for text in example_contexts:

    context = encode_context(text)

    print("\nInput:", text)

    print(
        "Used context:",
        [id_to_token[idx] for idx in context]
    )

    print(
        "Context count:",
        context_counts.get(context, 0)
    )

    for alpha in sorted({1.0, best_alpha}):

        predictions = predict_next(
            context,
            alpha,
            trigram_counts,
            context_counts,
            TOP_K
        )

        print(f"\nAlpha: {alpha}")

        for rank, prediction in enumerate(
            predictions, 1
        ):

            target_id = prediction["token_id"]

            count = trigram_counts.get(
                context, {}
            ).get(target_id, 0)

            print(
                f"{rank}. "
                f"{prediction['token']:12s} "
                f"P={prediction['probability']:.6f} "
                f"Count={count}"
            )

        demonstration_results.append({
            "input": text,

            "used_context": [
                id_to_token[idx]
                for idx in context
            ],

            "context_count":
                context_counts.get(context, 0),

            "alpha": alpha,
            "predictions": predictions
        })

with open(
    RESULTS_DIR / "08_trigram_predictions.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        demonstration_results,
        f,
        indent=2
    )


# ==========================================
# 16. Reload and verify model
# ==========================================

with open(
    MODEL_DIR / "trigram_best_addk.json",
    encoding="utf-8"
) as f:

    loaded = json.load(f)

loaded_counts = {
    tuple(map(int, context.split(","))): {
        int(target): count
        for target, count in targets.items()
    }
    for context, targets
    in loaded["trigram_counts"].items()
}

loaded_totals = {
    tuple(map(int, context.split(","))): count
    for context, count
    in loaded["context_counts"].items()
}

assert loaded["prediction_ids"] == prediction_ids

for text in example_contexts:

    context = encode_context(text)

    original = predict_next(
        context,
        best_alpha,
        trigram_counts,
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
print("Trigram training completed successfully.")
