
from pathlib import Path
from collections import Counter
import json
import pickle
import math
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import TensorDataset, DataLoader


# ==========================================
# 1. Paths and configuration
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "preprocessed"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

BATCH_SIZE = 256

START_TIME = time.perf_counter()

print("Device:", DEVICE)
print("Evaluation split: TEST")
print("No training or hyperparameter optimization.")


def load_json(path):

    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ==========================================
# 2. Load frozen vocabulary
# ==========================================

vocab = load_json(
    DATA_DIR / "vocab.json"
)

data_config = load_json(
    DATA_DIR / "neural_data_config.json"
)

reranking_config = load_json(
    RESULTS_DIR / "15_reranking_config.json"
)

prediction_ids = data_config["prediction_ids"]

prediction_ids_array = np.array(
    prediction_ids,
    dtype=np.int64
)

token_id_to_class = {
    token_id: class_id
    for class_id, token_id in enumerate(
        prediction_ids
    )
}

id_to_token = {
    int(k): v
    for k, v in vocab["id_to_token"].items()
}

VOCAB_SIZE = data_config["vocabulary_size"]
OUTPUT_SIZE = data_config["output_size"]

PAD_ID = data_config["pad_id"]
BOS_ID = data_config["bos_id"]
EOS_ID = data_config["eos_id"]
UNK_ID = data_config["unk_id"]

CONTEXT_SIZE = data_config["context_size"]

CANDIDATE_K = reranking_config["candidate_k"]

NEURAL_WEIGHT = reranking_config[
    "best_neural_weight"
]

NGRAM_WEIGHT = reranking_config[
    "best_ngram_weight"
]

assert VOCAB_SIZE == 8556
assert OUTPUT_SIZE == 8554
assert CONTEXT_SIZE == 2

assert prediction_ids == sorted(
    vocab["prediction_ids"]
)

assert PAD_ID not in prediction_ids
assert BOS_ID not in prediction_ids

assert CANDIDATE_K == 10

assert math.isclose(NEURAL_WEIGHT, 0.2)
assert math.isclose(NGRAM_WEIGHT, 0.8)

assert math.isclose(
    NEURAL_WEIGHT + NGRAM_WEIGHT,
    1.0
)

print("\n========== FROZEN CONFIGURATION ==========")

print("Vocabulary size:", VOCAB_SIZE)
print("Prediction vocabulary:", OUTPUT_SIZE)
print("Context size:", CONTEXT_SIZE)
print("Candidate size:", CANDIDATE_K)
print("Neural weight:", NEURAL_WEIGHT)
print("N-gram weight:", NGRAM_WEIGHT)


# ==========================================
# 3. Load saved statistical models
# ==========================================

unigram_model = load_json(
    MODEL_DIR / "unigram_mle.json"
)

bigram_model = load_json(
    MODEL_DIR / "bigram_addk_0.01.json"
)

trigram_model = load_json(
    MODEL_DIR / "trigram_best_addk.json"
)

# Only load our own locally generated pickle.

with open(
    MODEL_DIR / "interpolated_ngram.pkl",
    "rb"
) as f:

    interpolated_model = pickle.load(f)

ngram_config = interpolated_model["config"]

ALPHA_U = float(
    unigram_model["alpha"]
)

ALPHA_B = float(
    bigram_model["alpha"]
)

ALPHA_T = float(
    trigram_model["alpha"]
)

LAMBDA_U = ngram_config["lambda_unigram"]
LAMBDA_B = ngram_config["lambda_bigram"]
LAMBDA_T = ngram_config["lambda_trigram"]

assert math.isclose(ALPHA_U, 0.0)
assert math.isclose(ALPHA_B, 0.01)
assert math.isclose(ALPHA_T, 0.001)

assert math.isclose(LAMBDA_U, 0.3)
assert math.isclose(LAMBDA_B, 0.6)
assert math.isclose(LAMBDA_T, 0.1)

assert math.isclose(
    LAMBDA_U + LAMBDA_B + LAMBDA_T,
    1.0
)

assert list(
    interpolated_model["prediction_ids"]
) == prediction_ids

for saved_model in [
    unigram_model,
    bigram_model,
    trigram_model
]:

    assert list(
        saved_model["prediction_ids"]
    ) == prediction_ids


# Convert JSON string keys into integer IDs.

unigram_counts = {
    int(k): int(v)
    for k, v in unigram_model["counts"].items()
}

bigram_counts = {
    int(context): {
        int(target): int(count)
        for target, count in row.items()
    }
    for context, row in
    bigram_model["bigram_counts"].items()
}

bigram_totals = {
    int(k): int(v)
    for k, v in
    bigram_model["context_counts"].items()
}

trigram_counts = {
    tuple(map(int, context.split(","))): {
        int(target): int(count)
        for target, count in row.items()
    }
    for context, row in
    trigram_model["trigram_counts"].items()
}

trigram_totals = {
    tuple(map(int, context.split(","))): int(count)
    for context, count in
    trigram_model["context_counts"].items()
}

TRAINING_TARGETS = int(
    unigram_model["training_targets"]
)

assert TRAINING_TARGETS == 213211

assert sum(unigram_counts.values()) == TRAINING_TARGETS

assert sum(bigram_totals.values()) == TRAINING_TARGETS

assert sum(trigram_totals.values()) == TRAINING_TARGETS

assert len(trigram_counts) == 85892

assert sum(
    len(row)
    for row in trigram_counts.values()
) == 157533

# Verify that interpolation uses the same
# statistical counts as the standalone models.

assert unigram_counts == (
    interpolated_model["unigram_counts"]
)

assert bigram_counts == (
    interpolated_model["bigram_counts"]
)

assert bigram_totals == (
    interpolated_model["bigram_totals"]
)

assert trigram_counts == (
    interpolated_model["trigram_counts"]
)

assert trigram_totals == (
    interpolated_model["trigram_totals"]
)

assert TRAINING_TARGETS == (
    interpolated_model["training_targets"]
)

assert math.isclose(
    ALPHA_U,
    ngram_config["alpha_unigram"]
)

assert math.isclose(
    ALPHA_B,
    ngram_config["alpha_bigram"]
)

assert math.isclose(
    ALPHA_T,
    ngram_config["alpha_trigram"]
)

print("\n========== STATISTICAL MODELS ==========")

print("Unigram alpha:", ALPHA_U)
print("Bigram alpha:", ALPHA_B)
print("Trigram alpha:", ALPHA_T)

print(
    "Interpolation weights:",
    LAMBDA_U,
    LAMBDA_B,
    LAMBDA_T
)

print("Saved statistical counts verified.")


# ==========================================
# 4. Define neural architecture
# ==========================================

class FeedforwardLM(nn.Module):

    def __init__(
        self,
        vocab_size,
        output_size,
        context_size,
        embedding_dim,
        hidden_dim
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=PAD_ID
        )

        self.hidden = nn.Linear(
            context_size * embedding_dim,
            hidden_dim
        )

        self.activation = nn.Tanh()

        self.output = nn.Linear(
            hidden_dim,
            output_size
        )

    def forward(self, x):

        embedded = self.embedding(x)

        flattened = embedded.flatten(
            start_dim=1
        )

        hidden = self.activation(
            self.hidden(flattened)
        )

        return self.output(hidden)


def load_neural_model(filename):

    checkpoint = torch.load(
        MODEL_DIR / filename,
        map_location=DEVICE,
        weights_only=True
    )

    config = checkpoint["config"]

    assert config["vocab_size"] == VOCAB_SIZE

    assert config["output_size"] == OUTPUT_SIZE

    assert config["context_size"] == CONTEXT_SIZE

    assert config["prediction_ids"] == prediction_ids

    assert config["embedding_dim"] == 64

    assert config["hidden_dim"] == 128

    assert config["activation"] == "Tanh"

    assert checkpoint["best_epoch"] == 4

    model = FeedforwardLM(
        vocab_size=config["vocab_size"],
        output_size=config["output_size"],
        context_size=config["context_size"],
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("\nLoaded:", filename)

    print(
        "Best epoch:",
        checkpoint["best_epoch"]
    )

    print(
        "Validation perplexity:",
        math.exp(checkpoint["validation_loss"])
    )

    return model, checkpoint


model_b, checkpoint_b = load_neural_model(
    "model_b_random.pt"
)

model_c, checkpoint_c = load_neural_model(
    "model_c_word2vec.pt"
)


# ==========================================
# 5. Save frozen evaluation configuration
# ==========================================

frozen_config = {
    "evaluation_split": "test",
    "vocabulary_size": VOCAB_SIZE,
    "prediction_vocabulary_size": OUTPUT_SIZE,
    "minimum_frequency": 2,
    "context_size": CONTEXT_SIZE,
    "unigram_alpha": ALPHA_U,
    "bigram_alpha": ALPHA_B,
    "trigram_alpha": ALPHA_T,
    "interpolation_weights": {
        "unigram": LAMBDA_U,
        "bigram": LAMBDA_B,
        "trigram": LAMBDA_T
    },
    "model_b_checkpoint": "model_b_random.pt",
    "model_c_checkpoint": "model_c_word2vec.pt",
    "model_b_best_epoch": checkpoint_b["best_epoch"],
    "model_c_best_epoch": checkpoint_c["best_epoch"],
    "embedding_dim": 64,
    "hidden_dim": 128,
    "activation": "Tanh",
    "reranking_candidate_k": CANDIDATE_K,
    "reranking_neural_weight": NEURAL_WEIGHT,
    "reranking_ngram_weight": NGRAM_WEIGHT,
    "hyperparameter_selection_split": "validation",
    "retraining": False,
    "test_optimization": False,
    "rank_tie_breaking": "ascending class ID",
    "device": str(DEVICE)
}

with open(
    RESULTS_DIR / "16_frozen_test_config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        frozen_config,
        f,
        indent=2
    )


# ==========================================
# 6. Load and encode test prediction events
# ==========================================

test_records = load_json(
    DATA_DIR / "test_encoded.json"
)

assert len(test_records) == 2065

test_contexts = []
test_targets = []
event_metadata = []

category_names = {
    0: "Seen trigram",
    1: "Seen context, unseen trigram",
    2: "Unseen context"
}

test_token_count = 0
unknown_token_count = 0

for record in test_records:

    original_ids = record["token_ids"]

    assert original_ids[0] == BOS_ID
    assert original_ids[-1] == EOS_ID

    lexical_ids = original_ids[1:-1]

    test_token_count += len(lexical_ids)

    unknown_token_count += sum(
        token_id == UNK_ID
        for token_id in lexical_ids
    )

    # Add a second BOS for the two-word context.

    ids = [BOS_ID] + original_ids

    for i in range(2, len(ids)):

        first = ids[i - 2]
        second = ids[i - 1]
        target = ids[i]

        context = (first, second)

        assert target in token_id_to_class

        if target in trigram_counts.get(
            context, {}
        ):

            category = 0

        elif context in trigram_counts:

            category = 1

        else:

            category = 2

        event_index = len(test_targets)

        test_contexts.append(
            [first, second]
        )

        test_targets.append(
            token_id_to_class[target]
        )

        event_metadata.append({
            "Event index": event_index,
            "Sentence ID": record["sent_id"],
            "Genre": record.get("genre", "Unknown"),
            "Target position": i - 2,
            "Context word 1": id_to_token[first],
            "Context word 2": id_to_token[second],
            "True token": id_to_token[target],
            "True token ID": target,
            "Category": category_names[category]
        })

test_X = torch.tensor(
    test_contexts,
    dtype=torch.long
)

test_y = torch.tensor(
    test_targets,
    dtype=torch.long
)

N = len(test_y)

assert test_token_count == 24892
assert N == 26957

assert N == (
    test_token_count + len(test_records)
)

assert test_X.shape == (N, 2)
assert test_y.shape == (N,)

test_loader = DataLoader(
    TensorDataset(test_X, test_y),
    batch_size=BATCH_SIZE,
    shuffle=False,
    drop_last=False
)

target_classes = test_y.numpy()

category_array = np.array([
    row["Category"]
    for row in event_metadata
])

genre_array = np.array([
    row["Genre"]
    for row in event_metadata
])

test_statistics = {
    "sentences": len(test_records),
    "lexical_tokens": test_token_count,
    "unknown_tokens": unknown_token_count,
    "unknown_token_ratio_percent": (
        unknown_token_count
        / test_token_count
        * 100
    ),
    "prediction_targets": N,
    "categories": dict(
        Counter(category_array.tolist())
    ),
    "genres": dict(
        Counter(genre_array.tolist())
    )
}

print("\n========== TEST DATA ==========")

print("Sentences:", len(test_records))
print("Tokens:", test_token_count)
print("Prediction targets:", N)
print("Unknown tokens:", unknown_token_count)

print(
    "UNK ratio:",
    f"{test_statistics['unknown_token_ratio_percent']:.4f}%"
)

print("\nTest generalization categories:")

for category, count in (
    test_statistics["categories"].items()
):

    print(
        f"{category}: {count:,} "
        f"({count / N * 100:.4f}%)"
    )

with open(
    RESULTS_DIR / "16_test_data_statistics.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        test_statistics,
        f,
        indent=2
    )


# ==========================================
# 7. Evaluation helper functions
# ==========================================

MODEL_NAMES = [
    "A_Unigram",
    "A1_Bigram",
    "A2_Trigram",
    "A3_Interpolation",
    "B_Random",
    "C_Word2Vec",
    "C_With_Reranking"
]

class_indices_np = np.arange(
    OUTPUT_SIZE,
    dtype=np.int64
)


def create_storage(probabilistic=True):

    return {
        "ranks": [],
        "true_probabilities": [],
        "losses": [],
        "top5_classes": [],
        "top5_scores": [],
        "probabilistic": probabilistic
    }


storage = {
    name: create_storage(
        probabilistic=(
            name != "C_With_Reranking"
        )
    )
    for name in MODEL_NAMES
}


def store_distribution(
    model_name,
    probabilities,
    targets
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    targets = np.asarray(
        targets,
        dtype=np.int64
    )

    assert np.isfinite(probabilities).all()

    assert np.all(probabilities >= 0)

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6
    )

    rows = np.arange(len(targets))

    true_probs = probabilities[
        rows,
        targets
    ]

    true_scores = true_probs[:, None]

    ranks = (
        1
        + (probabilities > true_scores).sum(axis=1)
        + (
            (probabilities == true_scores)
            &
            (
                class_indices_np[None, :]
                < targets[:, None]
            )
        ).sum(axis=1)
    )

    top5_classes = np.argsort(
        -probabilities,
        axis=1,
        kind="stable"
    )[:, :5]

    top5_scores = np.take_along_axis(
        probabilities,
        top5_classes,
        axis=1
    )

    with np.errstate(divide="ignore"):

        losses = -np.log(true_probs)

    result = storage[model_name]

    result["ranks"].append(ranks)

    result["true_probabilities"].append(
        true_probs
    )

    result["losses"].append(losses)

    result["top5_classes"].append(
        top5_classes
    )

    result["top5_scores"].append(
        top5_scores
    )


# ==========================================
# 8. Statistical probability distributions
# ==========================================

unigram_vector = np.array([
    (
        unigram_counts.get(token_id, 0)
        + ALPHA_U
    ) / (
        TRAINING_TARGETS
        + ALPHA_U * OUTPUT_SIZE
    )
    for token_id in prediction_ids
], dtype=np.float64)

assert np.isclose(
    unigram_vector.sum(),
    1.0
)


def conditional_distribution(
    row_counts,
    total,
    alpha
):

    denominator = (
        total + alpha * OUTPUT_SIZE
    )

    probabilities = np.full(
        OUTPUT_SIZE,
        alpha / denominator,
        dtype=np.float64
    )

    for token_id, count in row_counts.items():

        class_id = token_id_to_class[
            token_id
        ]

        probabilities[class_id] = (
            count + alpha
        ) / denominator

    return probabilities


def get_statistical_distributions(contexts):

    bigram_matrix = np.empty(
        (len(contexts), OUTPUT_SIZE),
        dtype=np.float64
    )

    trigram_matrix = np.empty(
        (len(contexts), OUTPUT_SIZE),
        dtype=np.float64
    )

    for i, context in enumerate(contexts):

        first, second = map(int, context)

        bigram_matrix[i] = (
            conditional_distribution(
                bigram_counts.get(second, {}),
                bigram_totals.get(second, 0),
                ALPHA_B
            )
        )

        trigram_matrix[i] = (
            conditional_distribution(
                trigram_counts.get(
                    (first, second), {}
                ),
                trigram_totals.get(
                    (first, second), 0
                ),
                ALPHA_T
            )
        )

    unigram_matrix = np.broadcast_to(
        unigram_vector,
        (len(contexts), OUTPUT_SIZE)
    )

    interpolated_matrix = (
        LAMBDA_U * unigram_matrix
        + LAMBDA_B * bigram_matrix
        + LAMBDA_T * trigram_matrix
    )

    return (
        unigram_matrix,
        bigram_matrix,
        trigram_matrix,
        interpolated_matrix
    )


# ==========================================
# 9. Neural inference and ranking
# ==========================================

class_indices_torch = torch.arange(
    OUTPUT_SIZE,
    device=DEVICE
).unsqueeze(0)


@torch.no_grad()
def evaluate_neural_batch(
    model,
    model_name,
    X,
    y
):

    X = X.to(DEVICE)
    y = y.to(DEVICE)

    logits = model(X)

    probabilities = F.softmax(
        logits,
        dim=1
    )

    losses = F.cross_entropy(
        logits,
        y,
        reduction="none"
    )

    true_logits = logits.gather(
        1,
        y.unsqueeze(1)
    )

    ranks = (
        1
        + (logits > true_logits).sum(dim=1)
        + (
            (logits == true_logits)
            &
            (
                class_indices_torch
                < y.unsqueeze(1)
            )
        ).sum(dim=1)
    )

    candidates = torch.argsort(
        logits,
        dim=1,
        descending=True,
        stable=True
    )[:, :CANDIDATE_K]

    candidate_scores = probabilities.gather(
        1,
        candidates
    )

    result = storage[model_name]

    result["ranks"].append(
        ranks.cpu().numpy()
    )

    result["losses"].append(
        losses.cpu().numpy().astype(np.float64)
    )

    result["true_probabilities"].append(
        torch.exp(-losses).cpu().numpy()
    )

    result["top5_classes"].append(
        candidates[:, :5].cpu().numpy()
    )

    result["top5_scores"].append(
        candidate_scores[:, :5].cpu().numpy()
    )

    return (
        candidates.cpu().numpy(),
        candidate_scores.cpu().numpy().astype(
            np.float64
        ),
        ranks.cpu().numpy()
    )


# ==========================================
# 10. Frozen reranking procedure
# ==========================================

def evaluate_reranking_batch(
    candidate_classes,
    neural_scores,
    original_ranks,
    interpolated_probabilities,
    targets
):

    statistical_scores = np.take_along_axis(
        interpolated_probabilities,
        candidate_classes,
        axis=1
    )

    combined_scores = (
        NEURAL_WEIGHT * neural_scores
        + NGRAM_WEIGHT * statistical_scores
    )

    reranked_indices = np.lexsort(
        (
            candidate_classes,
            -combined_scores
        ),
        axis=1
    )

    reranked_candidates = np.take_along_axis(
        candidate_classes,
        reranked_indices,
        axis=1
    )

    reranked_scores = np.take_along_axis(
        combined_scores,
        reranked_indices,
        axis=1
    )

    matches = (
        reranked_candidates
        == targets[:, None]
    )

    found = matches.any(axis=1)

    new_ranks = original_ranks.copy()

    new_ranks[found] = (
        matches[found].argmax(axis=1)
        + 1
    )

    assert np.array_equal(
        new_ranks <= CANDIDATE_K,
        original_ranks <= CANDIDATE_K
    )

    result = storage["C_With_Reranking"]

    result["ranks"].append(new_ranks)

    result["top5_classes"].append(
        reranked_candidates[:, :5]
    )

    result["top5_scores"].append(
        reranked_scores[:, :5]
    )


# ==========================================
# 11. Evaluate all configurations
# ==========================================

print("\n========== FINAL TEST EVALUATION ==========")

for batch_index, (X, y) in enumerate(
    test_loader
):

    targets = y.numpy()

    (
        unigram_probs,
        bigram_probs,
        trigram_probs,
        interpolated_probs
    ) = get_statistical_distributions(
        X.tolist()
    )

    store_distribution(
        "A_Unigram",
        unigram_probs,
        targets
    )

    store_distribution(
        "A1_Bigram",
        bigram_probs,
        targets
    )

    store_distribution(
        "A2_Trigram",
        trigram_probs,
        targets
    )

    store_distribution(
        "A3_Interpolation",
        interpolated_probs,
        targets
    )

    evaluate_neural_batch(
        model_b,
        "B_Random",
        X,
        y
    )

    (
        candidate_classes,
        neural_scores,
        original_ranks
    ) = evaluate_neural_batch(
        model_c,
        "C_Word2Vec",
        X,
        y
    )

    evaluate_reranking_batch(
        candidate_classes,
        neural_scores,
        original_ranks,
        interpolated_probs,
        targets
    )

    if (
        (batch_index + 1) % 10 == 0
        or batch_index + 1 == len(test_loader)
    ):

        print(
            f"Batch {batch_index + 1}/"
            f"{len(test_loader)} completed.",
            flush=True
        )


# ==========================================
# 12. Combine stored evaluation results
# ==========================================

for model_name, result in storage.items():

    for key in [
        "ranks",
        "top5_classes",
        "top5_scores"
    ]:

        result[key] = np.concatenate(
            result[key],
            axis=0
        )

    assert len(result["ranks"]) == N

    assert result["top5_classes"].shape == (
        N, 5
    )

    assert np.all(result["ranks"] >= 1)

    assert np.all(
        result["ranks"] <= OUTPUT_SIZE
    )

    if result["probabilistic"]:

        result["losses"] = np.concatenate(
            result["losses"]
        )

        result["true_probabilities"] = (
            np.concatenate(
                result["true_probabilities"]
            )
        )

        assert len(result["losses"]) == N

    # Check that Top-1 and Top-5 predictions
    # agree with the calculated ranks.

    top1_correct = (
        result["top5_classes"][:, 0]
        == target_classes
    )

    top5_correct = (
        result["top5_classes"]
        == target_classes[:, None]
    ).any(axis=1)

    assert np.array_equal(
        top1_correct,
        result["ranks"] == 1
    )

    assert np.array_equal(
        top5_correct,
        result["ranks"] <= 5
    )

assert np.array_equal(
    storage["C_Word2Vec"]["ranks"] <= CANDIDATE_K,
    storage["C_With_Reranking"]["ranks"] <= CANDIDATE_K
)


# ==========================================
# 13. Calculate evaluation metrics
# ==========================================

def calculate_metrics(result, mask=None):

    if mask is None:

        mask = np.ones(
            N,
            dtype=bool
        )

    ranks = result["ranks"][mask]

    if len(ranks) == 0:
        return None

    metrics = {
        "Prediction targets": len(ranks),
        "Cross entropy": np.nan,
        "Perplexity": np.nan,
        "Top-1 accuracy": float(
            np.mean(ranks == 1)
        ),
        "Top-5 accuracy": float(
            np.mean(ranks <= 5)
        ),
        "Recall@10": float(
            np.mean(ranks <= 10)
        ),
        "MRR": float(
            np.mean(1.0 / ranks)
        ),
        "Zero probability targets": np.nan
    }

    if result["probabilistic"]:

        losses = result["losses"][mask]

        cross_entropy = float(
            np.mean(losses)
        )

        perplexity = (
            math.exp(cross_entropy)
            if math.isfinite(cross_entropy)
            else math.inf
        )

        metrics["Cross entropy"] = cross_entropy

        metrics["Perplexity"] = perplexity

        metrics["Zero probability targets"] = int(
            np.isinf(losses).sum()
        )

    return metrics


overall_results = []

for model_name, result in storage.items():

    overall_results.append({
        "Model": model_name,
        "Split": "test",
        **calculate_metrics(result)
    })

overall_df = pd.DataFrame(
    overall_results
)

overall_df.to_csv(
    RESULTS_DIR / "16_final_test_results.csv",
    index=False,
    na_rep="N/A"
)

print("\n========== FINAL TEST RESULTS ==========")

print(
    overall_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
        na_rep="N/A"
    )
)


# ==========================================
# 14. Test generalization analysis
# ==========================================

generalization_results = []

for category in category_names.values():

    mask = category_array == category

    for model_name, result in storage.items():

        metrics = calculate_metrics(
            result,
            mask
        )

        if metrics is not None:

            generalization_results.append({
                "Model": model_name,
                "Category": category,
                **metrics
            })

generalization_df = pd.DataFrame(
    generalization_results
)

generalization_df.to_csv(
    RESULTS_DIR / "16_test_generalization.csv",
    index=False,
    na_rep="N/A"
)

generalization_ppl = generalization_df.pivot(
    index="Category",
    columns="Model",
    values="Perplexity"
)

generalization_ppl = generalization_ppl.reindex(
    list(category_names.values())
)

print("\n========== TEST GENERALIZATION PPL ==========")

print(
    generalization_ppl.to_string(
        float_format=lambda x: f"{x:.4f}",
        na_rep="N/A"
    )
)


# ==========================================
# 15. Genre-specific evaluation
# ==========================================

genre_results = []

for genre in sorted(set(genre_array)):

    mask = genre_array == genre

    for model_name, result in storage.items():

        metrics = calculate_metrics(
            result,
            mask
        )

        if metrics is not None:

            genre_results.append({
                "Model": model_name,
                "Genre": genre,
                **metrics
            })

genre_df = pd.DataFrame(
    genre_results
)

genre_df.to_csv(
    RESULTS_DIR / "16_test_genre_results.csv",
    index=False,
    na_rep="N/A"
)


# ==========================================
# 16. Final reranking ablation
# ==========================================

ablation_df = overall_df[
    overall_df["Model"].isin([
        "B_Random",
        "C_Word2Vec",
        "C_With_Reranking"
    ])
].copy()

ablation_df.insert(
    1,
    "Word2Vec",
    [False, True, True]
)

ablation_df.insert(
    2,
    "Reranking",
    [False, False, True]
)

ablation_df.to_csv(
    RESULTS_DIR / "16_test_ablation.csv",
    index=False,
    na_rep="N/A"
)

print("\n========== FINAL TEST ABLATION ==========")

print(
    ablation_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
        na_rep="N/A"
    )
)

original_ranks = storage[
    "C_Word2Vec"
]["ranks"]

reranked_ranks = storage[
    "C_With_Reranking"
]["ranks"]

corrected = int(
    (
        (original_ranks != 1)
        &
        (reranked_ranks == 1)
    ).sum()
)

degraded = int(
    (
        (original_ranks == 1)
        &
        (reranked_ranks != 1)
    ).sum()
)

reranking_changes = {
    "corrected_top1": corrected,
    "degraded_top1": degraded,
    "net_correct_predictions": corrected - degraded,
    "improved_rank": int(
        (reranked_ranks < original_ranks).sum()
    ),
    "worsened_rank": int(
        (reranked_ranks > original_ranks).sum()
    ),
    "unchanged_rank": int(
        (reranked_ranks == original_ranks).sum()
    )
}

print("\n========== TEST RERANKING CHANGES ==========")

for key, value in reranking_changes.items():

    print(f"{key}: {value}")

with open(
    RESULTS_DIR / "16_test_reranking_changes.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        reranking_changes,
        f,
        indent=2
    )


# ==========================================
# 17. Save event-level predictions
# ==========================================

# These records will be reused for error analysis.
# Keep the detailed corpus-derived records local.

event_df = pd.DataFrame(
    event_metadata
)

for model_name, result in storage.items():

    top5_classes = result["top5_classes"]

    top5_token_ids = prediction_ids_array[
        top5_classes
    ]

    event_df[f"{model_name}_prediction"] = [
        id_to_token[int(token_id)]
        for token_id in top5_token_ids[:, 0]
    ]

    event_df[f"{model_name}_rank"] = (
        result["ranks"]
    )

    event_df[f"{model_name}_top1_correct"] = (
        result["ranks"] == 1
    ).astype(int)

    event_df[f"{model_name}_top5_correct"] = (
        result["ranks"] <= 5
    ).astype(int)

    event_df[f"{model_name}_top5_tokens"] = [
        json.dumps(
            [
                id_to_token[int(token_id)]
                for token_id in row
            ],
            ensure_ascii=False
        )
        for row in top5_token_ids
    ]

    event_df[f"{model_name}_top5_scores"] = [
        json.dumps([
            float(score)
            for score in row
        ])
        for row in result["top5_scores"]
    ]

    if result["probabilistic"]:

        event_df[
            f"{model_name}_true_probability"
        ] = result["true_probabilities"]

        event_df[
            f"{model_name}_cross_entropy"
        ] = result["losses"]

event_df.to_csv(
    RESULTS_DIR / "16_test_event_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 18. Validation versus test comparison
# ==========================================

# Previously obtained validation metrics.
# Values are rounded to six decimal places.

validation_metrics = {
    "A_Unigram": {
        "Perplexity": 396.160346,
        "Top-1 accuracy": 0.073702,
        "Top-5 accuracy": 0.262717,
        "MRR": 0.156026
    },
    "A1_Bigram": {
        "Perplexity": 307.371849,
        "Top-1 accuracy": 0.186174,
        "Top-5 accuracy": 0.383378,
        "MRR": 0.279699
    },
    "A2_Trigram": {
        "Perplexity": 1349.345742,
        "Top-1 accuracy": 0.175956,
        "Top-5 accuracy": 0.322992,
        "MRR": 0.258358
    },
    "A3_Interpolation": {
        "Perplexity": 195.912515,
        "Top-1 accuracy": 0.195212,
        "Top-5 accuracy": 0.392268,
        "MRR": 0.288094
    },
    "B_Random": {
        "Perplexity": 166.504990,
        "Top-1 accuracy": 0.185289,
        "Top-5 accuracy": 0.373861,
        "MRR": 0.277372
    },
    "C_Word2Vec": {
        "Perplexity": 142.982165,
        "Top-1 accuracy": 0.200671,
        "Top-5 accuracy": 0.393227,
        "MRR": 0.293913
    },
    "C_With_Reranking": {
        "Perplexity": np.nan,
        "Top-1 accuracy": 0.203770,
        "Top-5 accuracy": 0.410823,
        "MRR": 0.300952
    }
}

comparison_records = []

for model_name in MODEL_NAMES:

    test_row = overall_df[
        overall_df["Model"] == model_name
    ].iloc[0]

    row = {
        "Model": model_name
    }

    for metric in [
        "Perplexity",
        "Top-1 accuracy",
        "Top-5 accuracy",
        "MRR"
    ]:

        val_value = validation_metrics[
            model_name
        ][metric]

        test_value = float(
            test_row[metric]
        )

        row[f"Validation {metric}"] = val_value

        row[f"Test {metric}"] = test_value

        row[f"Test minus validation {metric}"] = (
            test_value - val_value
        )

    comparison_records.append(row)

comparison_df = pd.DataFrame(
    comparison_records
)

comparison_df.to_csv(
    RESULTS_DIR / "16_validation_test_comparison.csv",
    index=False,
    na_rep="N/A"
)


# ==========================================
# 19. Plot final test perplexity
# ==========================================

display_names = {
    "A_Unigram": "Unigram",
    "A1_Bigram": "Bigram",
    "A2_Trigram": "Trigram",
    "A3_Interpolation": "Interpolation",
    "B_Random": "Model B",
    "C_Word2Vec": "Model C",
    "C_With_Reranking": "C + Reranking"
}

plot_df = overall_df.copy()

plot_df["Model"] = plot_df["Model"].map(
    display_names
)

ppl_df = plot_df.dropna(
    subset=["Perplexity"]
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

bars = ax.bar(
    ppl_df["Model"],
    ppl_df["Perplexity"]
)

ax.bar_label(
    bars,
    fmt="%.2f",
    padding=3
)

ax.set_ylabel("Perplexity")
ax.set_title("Final Test Perplexity")
ax.grid(axis="y", alpha=0.3)
ax.margins(y=0.15)

plt.xticks(
    rotation=20,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "16_test_perplexity.png",
    dpi=300
)

plt.close()


# ==========================================
# 20. Plot final ranking accuracy
# ==========================================

accuracy_df = plot_df.set_index(
    "Model"
)[[
    "Top-1 accuracy",
    "Top-5 accuracy"
]] * 100

ax = accuracy_df.plot(
    kind="bar",
    figsize=(12, 6),
    width=0.75
)

ax.set_ylabel("Accuracy (%)")
ax.set_xlabel("Model")
ax.set_title("Final Test Ranking Accuracy")
ax.grid(axis="y", alpha=0.3)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.2f",
        padding=3,
        fontsize=8
    )

ax.margins(y=0.15)

plt.xticks(
    rotation=20,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "16_test_accuracy.png",
    dpi=300
)

plt.close()


# ==========================================
# 21. Plot final MRR
# ==========================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

bars = ax.bar(
    plot_df["Model"],
    plot_df["MRR"]
)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=3
)

ax.set_ylabel("Mean Reciprocal Rank")
ax.set_title("Final Test MRR")
ax.grid(axis="y", alpha=0.3)
ax.margins(y=0.15)

plt.xticks(
    rotation=20,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "16_test_mrr.png",
    dpi=300
)

plt.close()


# ==========================================
# 22. Plot validation vs test perplexity
# ==========================================

comparison_plot = comparison_df.copy()

comparison_plot["Model"] = (
    comparison_plot["Model"].map(
        display_names
    )
)

comparison_plot = comparison_plot.dropna(
    subset=[
        "Validation Perplexity",
        "Test Perplexity"
    ]
)

ax = comparison_plot.set_index(
    "Model"
)[[
    "Validation Perplexity",
    "Test Perplexity"
]].plot(
    kind="bar",
    figsize=(11, 6),
    width=0.75
)

ax.set_ylabel("Perplexity")
ax.set_xlabel("Model")
ax.set_title("Validation vs Test Perplexity")
ax.grid(axis="y", alpha=0.3)

plt.xticks(
    rotation=20,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "16_validation_test_perplexity.png",
    dpi=300
)

plt.close()


# ==========================================
# 23. Plot test generalization
# ==========================================

generalization_plot = generalization_ppl.drop(
    columns=["C_With_Reranking"],
    errors="ignore"
).rename(
    columns=display_names
)

ax = generalization_plot.plot(
    kind="bar",
    figsize=(12, 6),
    width=0.8,
    logy=True
)

ax.set_ylabel("Perplexity (log scale)")
ax.set_xlabel("Generalization category")
ax.set_title("Final Test Generalization Performance")
ax.grid(axis="y", alpha=0.3)

plt.xticks(
    rotation=15,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "16_test_generalization.png",
    dpi=300
)

plt.close()


# ==========================================
# 24. Save evaluation summary
# ==========================================

elapsed_seconds = (
    time.perf_counter() - START_TIME
)

evaluation_summary = {
    "evaluation_split": "test",
    "test_sentences": len(test_records),
    "test_tokens": test_token_count,
    "prediction_targets": N,
    "evaluated_configurations": MODEL_NAMES,
    "reranking_changes": reranking_changes,
    "evaluation_time_seconds": elapsed_seconds,
    "models_retrained": False,
    "hyperparameters_changed": False,
    "reranking_weight_optimized_on_test": False,
    "reranked_perplexity_available": False
}

with open(
    RESULTS_DIR / "16_test_evaluation_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        evaluation_summary,
        f,
        indent=2
    )

print("\n========== EVALUATION SUMMARY ==========")

print("Test prediction targets:", N)

print(
    "Configurations evaluated:",
    len(MODEL_NAMES)
)

print(
    "Evaluation time:",
    f"{elapsed_seconds / 60:.2f} minutes"
)

print("Models retrained: No")
print("Hyperparameters changed: No")
print("Test-based optimization: No")

print("\n========== SAVED FILES ==========")

for path in sorted(
    RESULTS_DIR.glob("16_*")
):

    print(path)

print(
    "\nFinal test evaluation "
    "completed successfully."
)
