
from pathlib import Path
import json
import pickle
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import TensorDataset, DataLoader


# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "preprocessed"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 256
CANDIDATE_K = 10

LAMBDAS = [
    round(i / 10, 1)
    for i in range(11)
]

print("Device:", DEVICE)
print("Candidate size:", CANDIDATE_K)
print("Lambda values:", LAMBDAS)


# ==========================================
# 2. Load vocabulary
# ==========================================

with open(
    DATA_DIR / "vocab.json",
    encoding="utf-8"
) as f:
    vocab = json.load(f)

with open(
    DATA_DIR / "neural_data_config.json",
    encoding="utf-8"
) as f:
    data_config = json.load(f)

prediction_ids = data_config["prediction_ids"]

prediction_ids_array = np.array(
    prediction_ids,
    dtype=np.int64
)

VOCAB_SIZE = data_config["vocabulary_size"]
OUTPUT_SIZE = data_config["output_size"]
PAD_ID = data_config["pad_id"]

assert prediction_ids == sorted(
    vocab["prediction_ids"]
)

assert OUTPUT_SIZE == 8554


# ==========================================
# 3. Load validation dataset
# ==========================================

validation_data = torch.load(
    DATA_DIR / "validation_neural.pt",
    map_location="cpu",
    weights_only=True
)

val_X = validation_data["X"]
val_y = validation_data["y"]

assert len(val_X) == 27109

validation_loader = DataLoader(
    TensorDataset(val_X, val_y),
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Validation events:", len(val_X))


# ==========================================
# 4. Define original Model C architecture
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


# ==========================================
# 5. Load trained Model C
# ==========================================

checkpoint = torch.load(
    MODEL_DIR / "model_c_word2vec.pt",
    map_location=DEVICE,
    weights_only=True
)

config = checkpoint["config"]

assert config["prediction_ids"] == prediction_ids
assert config["vocab_size"] == VOCAB_SIZE
assert config["output_size"] == OUTPUT_SIZE
assert config["activation"] == "Tanh"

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

print("\n========== MODEL C ==========")

print("Best epoch:", checkpoint["best_epoch"])

print(
    "Saved validation perplexity:",
    math.exp(checkpoint["validation_loss"])
)


# ==========================================
# 6. Load interpolated N-gram model
# ==========================================

# Load only our own locally generated pickle.
with open(
    MODEL_DIR / "interpolated_ngram.pkl",
    "rb"
) as f:
    ngram_model = pickle.load(f)

ngram_config = ngram_model["config"]

assert list(
    ngram_model["prediction_ids"]
) == prediction_ids

unigram_counts = ngram_model["unigram_counts"]
bigram_counts = ngram_model["bigram_counts"]
bigram_totals = ngram_model["bigram_totals"]
trigram_counts = ngram_model["trigram_counts"]
trigram_totals = ngram_model["trigram_totals"]

training_targets = ngram_model["training_targets"]

alpha_u = ngram_config["alpha_unigram"]
alpha_b = ngram_config["alpha_bigram"]
alpha_t = ngram_config["alpha_trigram"]

lambda_u = ngram_config["lambda_unigram"]
lambda_b = ngram_config["lambda_bigram"]
lambda_t = ngram_config["lambda_trigram"]

assert math.isclose(
    lambda_u + lambda_b + lambda_t,
    1.0
)

print("\n========== N-GRAM MODEL ==========")

print("Unigram weight:", lambda_u)
print("Bigram weight:", lambda_b)
print("Trigram weight:", lambda_t)


# ==========================================
# 7. Calculate statistical probabilities
# ==========================================

def ngram_probabilities(context, candidate_ids):

    first, second = map(int, context)

    bigram_row = bigram_counts.get(
        second, {}
    )

    trigram_row = trigram_counts.get(
        (first, second), {}
    )

    bigram_total = bigram_totals.get(
        second, 0
    )

    trigram_total = trigram_totals.get(
        (first, second), 0
    )

    probabilities = []

    for target in candidate_ids:

        target = int(target)

        p_unigram = (
            unigram_counts.get(target, 0)
            + alpha_u
        ) / (
            training_targets
            + alpha_u * OUTPUT_SIZE
        )

        p_bigram = (
            bigram_row.get(target, 0)
            + alpha_b
        ) / (
            bigram_total
            + alpha_b * OUTPUT_SIZE
        )

        p_trigram = (
            trigram_row.get(target, 0)
            + alpha_t
        ) / (
            trigram_total
            + alpha_t * OUTPUT_SIZE
        )

        probability = (
            lambda_u * p_unigram
            + lambda_b * p_bigram
            + lambda_t * p_trigram
        )

        probabilities.append(probability)

    return np.array(
        probabilities,
        dtype=np.float64
    )


# Verify that the statistical model produces
# a normalized full-vocabulary distribution.

sample_context = val_X[0].tolist()

sample_probabilities = ngram_probabilities(
    sample_context,
    prediction_ids
)

assert np.all(sample_probabilities >= 0)

assert np.isclose(
    sample_probabilities.sum(),
    1.0,
    atol=1e-6
)

print(
    "Statistical probability sum:",
    sample_probabilities.sum()
)


# ==========================================
# 8. Generate neural candidates
# ==========================================

all_candidate_classes = []
all_neural_scores = []
all_ngram_scores = []
all_targets = []
all_original_ranks = []

total_loss = 0.0

class_indices = torch.arange(
    OUTPUT_SIZE,
    device=DEVICE
).unsqueeze(0)

print("\nGenerating validation candidates...")

with torch.no_grad():

    for batch_index, (X, y) in enumerate(
        validation_loader
    ):

        X_device = X.to(DEVICE)
        y_device = y.to(DEVICE)

        logits = model(X_device)

        probabilities = F.softmax(
            logits,
            dim=1
        )

        total_loss += F.cross_entropy(
            logits,
            y_device,
            reduction="sum"
        ).item()

        # Stable sorting preserves ascending
        # class ID for equal neural scores.

        candidate_classes = torch.argsort(
            logits,
            dim=1,
            descending=True,
            stable=True
        )[:, :CANDIDATE_K]

        neural_scores = probabilities.gather(
            1,
            candidate_classes
        )

        true_logits = logits.gather(
            1,
            y_device.unsqueeze(1)
        )

        original_ranks = (
            1
            + (logits > true_logits).sum(dim=1)
            + (
                (logits == true_logits)
                &
                (
                    class_indices
                    < y_device.unsqueeze(1)
                )
            ).sum(dim=1)
        )

        candidate_classes_np = (
            candidate_classes.cpu().numpy()
        )

        candidate_token_ids = (
            prediction_ids_array[
                candidate_classes_np
            ]
        )

        statistical_scores = np.stack([
            ngram_probabilities(
                context,
                candidates
            )
            for context, candidates in zip(
                X.tolist(),
                candidate_token_ids
            )
        ])

        all_candidate_classes.append(
            candidate_classes_np
        )

        all_neural_scores.append(
            neural_scores.cpu().numpy()
        )

        all_ngram_scores.append(
            statistical_scores
        )

        all_targets.append(
            y.numpy()
        )

        all_original_ranks.append(
            original_ranks.cpu().numpy()
        )

        if (batch_index + 1) % 20 == 0:

            print(
                f"Batch {batch_index + 1}/"
                f"{len(validation_loader)}"
            )


candidate_classes = np.concatenate(
    all_candidate_classes,
    axis=0
)

neural_scores = np.concatenate(
    all_neural_scores,
    axis=0
).astype(np.float64)

ngram_scores = np.concatenate(
    all_ngram_scores,
    axis=0
)

targets = np.concatenate(
    all_targets
)

original_ranks = np.concatenate(
    all_original_ranks
)

N = len(targets)

assert candidate_classes.shape == (
    N, CANDIDATE_K
)

assert neural_scores.shape == (
    N, CANDIDATE_K
)

assert ngram_scores.shape == (
    N, CANDIDATE_K
)

assert np.isfinite(neural_scores).all()
assert np.isfinite(ngram_scores).all()

validation_loss = total_loss / N

assert math.isclose(
    validation_loss,
    checkpoint["validation_loss"],
    rel_tol=1e-5,
    abs_tol=1e-6
)

print("\nCandidate generation completed.")

print("Candidate matrix:", candidate_classes.shape)

print("Neural score matrix:", neural_scores.shape)

print("N-gram score matrix:", ngram_scores.shape)


# ==========================================
# 9. Baseline ranking metrics
# ==========================================

def calculate_metrics(ranks):

    return {
        "Top-1 accuracy": float(
            np.mean(ranks == 1)
        ),

        "Top-5 accuracy": float(
            np.mean(ranks <= 5)
        ),

        "Recall@10": float(
            np.mean(ranks <= CANDIDATE_K)
        ),

        "MRR": float(
            np.mean(1.0 / ranks)
        )
    }


baseline = calculate_metrics(
    original_ranks
)

candidate_hits = (
    candidate_classes
    == targets[:, None]
).any(axis=1)

assert np.array_equal(
    candidate_hits,
    original_ranks <= CANDIDATE_K
)

assert np.isclose(
    baseline["Top-1 accuracy"],
    0.200671,
    atol=1e-6
)

assert np.isclose(
    baseline["Top-5 accuracy"],
    0.393227,
    atol=1e-6
)

assert np.isclose(
    baseline["MRR"],
    0.293913,
    atol=1e-6
)

print("\n========== ORIGINAL MODEL C ==========")

for metric, value in baseline.items():

    print(f"{metric}: {value:.6f}")

print(
    "Maximum achievable Top-1 "
    "with these candidates:",
    f"{baseline['Recall@10']:.6f}"
)


# ==========================================
# 10. Reranking function
# ==========================================

def rerank(neural_weight):

    combined_scores = (
        neural_weight * neural_scores
        + (1.0 - neural_weight) * ngram_scores
    )

    # Break equal combined scores by
    # ascending class ID.

    reranked_indices = np.lexsort(
        (
            candidate_classes,
            -combined_scores
        ),
        axis=1
    )

    # At lambda=1, preserve the original
    # neural ranking exactly, including any
    # softmax rounding ties.

    if neural_weight == 1.0:

        reranked_indices = np.broadcast_to(
            np.arange(CANDIDATE_K),
            candidate_classes.shape
        )

    reranked_candidates = np.take_along_axis(
        candidate_classes,
        reranked_indices,
        axis=1
    )

    matches = (
        reranked_candidates
        == targets[:, None]
    )

    found = matches.any(axis=1)

    new_ranks = original_ranks.copy()

    # Only change ranks for targets
    # within the original top 10.

    new_ranks[found] = (
        matches[found].argmax(axis=1)
        + 1
    )

    # All ranks outside the candidate set
    # remain unchanged.

    assert np.array_equal(
        new_ranks[~found],
        original_ranks[~found]
    )

    assert np.array_equal(
        new_ranks <= CANDIDATE_K,
        original_ranks <= CANDIDATE_K
    )

    return new_ranks, reranked_candidates


# ==========================================
# 11. Validation weight optimization
# ==========================================

grid_results = []

print("\n========== LAMBDA GRID SEARCH ==========")

for neural_weight in LAMBDAS:

    ranks, _ = rerank(neural_weight)

    metrics = calculate_metrics(ranks)

    grid_results.append({
        "Neural weight": neural_weight,
        "N-gram weight": round(
            1.0 - neural_weight, 1
        ),
        **metrics
    })

    print(
        f"Lambda={neural_weight:.1f} | "
        f"Top-1={metrics['Top-1 accuracy']:.6f} | "
        f"Top-5={metrics['Top-5 accuracy']:.6f} | "
        f"MRR={metrics['MRR']:.6f}"
    )

grid_df = pd.DataFrame(grid_results)

grid_df.to_csv(
    RESULTS_DIR / "15_reranking_grid_search.csv",
    index=False
)

# Verify that lambda=1 reproduces Model C.

baseline_row = grid_df[
    grid_df["Neural weight"] == 1.0
].iloc[0]

for metric in baseline:

    assert np.isclose(
        baseline_row[metric],
        baseline[metric]
    )

# Select by MRR.
# If tied, prefer the higher neural weight.

best_row = grid_df.sort_values(
    by=["MRR", "Neural weight"],
    ascending=[False, False]
).iloc[0]

best_lambda = float(
    best_row["Neural weight"]
)

best_ranks, best_candidates = rerank(
    best_lambda
)

best_metrics = calculate_metrics(
    best_ranks
)

print("\n========== BEST CONFIGURATION ==========")

print("Best neural weight:", best_lambda)

print(
    "Best N-gram weight:",
    round(1 - best_lambda, 1)
)


# ==========================================
# 12. Ablation comparison
# ==========================================

ablation_df = pd.DataFrame([
    {
        "Configuration": "Model C",
        "Reranking": False,
        "Perplexity": math.exp(validation_loss),
        **baseline
    },
    {
        "Configuration": "Model C + Reranking",
        "Reranking": True,
        "Perplexity": np.nan,
        **best_metrics
    }
])

ablation_df.to_csv(
    RESULTS_DIR / "15_reranking_ablation.csv",
    index=False,
    na_rep="N/A"
)

print("\n========== ABLATION RESULTS ==========")

print(
    ablation_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
        na_rep="N/A"
    )
)

print("\n========== IMPROVEMENTS ==========")

for metric in baseline:

    difference = (
        best_metrics[metric]
        - baseline[metric]
    )

    relative_change = (
        difference / baseline[metric] * 100
        if baseline[metric] != 0
        else 0
    )

    print(
        f"{metric}: "
        f"absolute change={difference:+.6f}, "
        f"relative change={relative_change:+.4f}%"
    )


# ==========================================
# 13. Analyze changed predictions
# ==========================================

original_correct = original_ranks == 1
reranked_correct = best_ranks == 1

corrected = (
    ~original_correct
    & reranked_correct
).sum()

degraded = (
    original_correct
    & ~reranked_correct
).sum()

improved_rank = (
    best_ranks < original_ranks
).sum()

worsened_rank = (
    best_ranks > original_ranks
).sum()

unchanged_rank = (
    best_ranks == original_ranks
).sum()

change_statistics = {
    "corrected_top1": int(corrected),
    "degraded_top1": int(degraded),
    "improved_rank": int(improved_rank),
    "worsened_rank": int(worsened_rank),
    "unchanged_rank": int(unchanged_rank)
}

print("\n========== PREDICTION CHANGES ==========")

for key, value in change_statistics.items():

    print(f"{key}: {value}")

with open(
    RESULTS_DIR / "15_reranking_changes.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        change_statistics,
        f,
        indent=2
    )


# ==========================================
# 14. Save event-level ranking results
# ==========================================

id_to_token = {
    int(k): v
    for k, v in vocab["id_to_token"].items()
}

event_records = []

for i in range(N):

    true_id = prediction_ids[
        int(targets[i])
    ]

    original_id = prediction_ids[
        int(candidate_classes[i, 0])
    ]

    reranked_id = prediction_ids[
        int(best_candidates[i, 0])
    ]

    event_records.append({
        "Event index": i,

        "Context word 1":
            id_to_token[int(val_X[i, 0])],

        "Context word 2":
            id_to_token[int(val_X[i, 1])],

        "True token":
            id_to_token[true_id],

        "Original prediction":
            id_to_token[original_id],

        "Reranked prediction":
            id_to_token[reranked_id],

        "Original rank":
            int(original_ranks[i]),

        "Reranked rank":
            int(best_ranks[i])
    })

pd.DataFrame(event_records).to_csv(
    RESULTS_DIR / "15_reranking_event_results.csv",
    index=False
)


# ==========================================
# 15. Plot weight optimization
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    grid_df["Neural weight"],
    grid_df["MRR"],
    marker="o",
    label="Validation MRR"
)

plt.axvline(
    best_lambda,
    linestyle="--",
    label=f"Best lambda = {best_lambda:.1f}"
)

plt.xlabel("Neural weight (lambda)")
plt.ylabel("MRR")
plt.title("Reranking Weight Optimization")

plt.xticks(LAMBDAS)

plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "15_reranking_mrr.png",
    dpi=300
)

plt.close()


# ==========================================
# 16. Plot ranking accuracy
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    grid_df["Neural weight"],
    grid_df["Top-1 accuracy"] * 100,
    marker="o",
    label="Top-1 accuracy"
)

plt.plot(
    grid_df["Neural weight"],
    grid_df["Top-5 accuracy"] * 100,
    marker="s",
    label="Top-5 accuracy"
)

plt.axvline(
    best_lambda,
    linestyle="--",
    label=f"Best lambda = {best_lambda:.1f}"
)

plt.xlabel("Neural weight (lambda)")
plt.ylabel("Accuracy (%)")
plt.title("Reranking Accuracy by Weight")

plt.xticks(LAMBDAS)

plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "15_reranking_accuracy.png",
    dpi=300
)

plt.close()


# ==========================================
# 17. Save selected configuration
# ==========================================

reranking_config = {
    "experiment": "Model C reranking ablation",
    "evaluation_split": "validation",
    "neural_model": "model_c_word2vec.pt",
    "statistical_model": "interpolated_ngram.pkl",
    "candidate_k": CANDIDATE_K,
    "lambda_grid": LAMBDAS,
    "best_neural_weight": best_lambda,
    "best_ngram_weight": round(
        1 - best_lambda, 1
    ),
    "selection_metric": "MRR",
    "selection_tie_break":
        "higher neural weight",
    "fusion_method":
        "linear probability combination",
    "reranking_tie_break":
        "ascending class ID; preserve neural order at lambda=1",
    "ranking_outside_top10":
        "unchanged",
    "validation_events": N,
    "baseline_metrics": baseline,
    "reranked_metrics": best_metrics,
    "model_retrained": False,
    "test_set_accessed": False,
    "reranked_perplexity": None
}

with open(
    RESULTS_DIR / "15_reranking_config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        reranking_config,
        f,
        indent=2
    )

print("\n========== SAVED FILES ==========")

for path in sorted(
    RESULTS_DIR.glob("15_*")
):

    print(path)

print("\nReranking ablation completed successfully.")
