
from pathlib import Path
from collections import Counter
import json
import math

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

CATEGORY_NAMES = {
    0: "Seen trigram",
    1: "Seen context, unseen trigram",
    2: "Unseen context"
}

print("Device:", DEVICE)


# ==========================================
# 2. Load vocabulary and configuration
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

VOCAB_SIZE = data_config["vocabulary_size"]
OUTPUT_SIZE = data_config["output_size"]
CONTEXT_SIZE = data_config["context_size"]

PAD_ID = data_config["pad_id"]

prediction_ids = data_config["prediction_ids"]

id_to_token = {
    int(k): v
    for k, v in vocab["id_to_token"].items()
}

assert prediction_ids == sorted(
    vocab["prediction_ids"]
)

assert CONTEXT_SIZE == 2


# ==========================================
# 3. Load training and validation events
# ==========================================

train_data = torch.load(
    DATA_DIR / "train_neural.pt",
    map_location="cpu",
    weights_only=True
)

validation_data = torch.load(
    DATA_DIR / "validation_neural.pt",
    map_location="cpu",
    weights_only=True
)

train_X = train_data["X"]
train_y = train_data["y"]

val_X = validation_data["X"]
val_y = validation_data["y"]

assert len(train_X) == 213211
assert len(val_X) == 27109

print("\n========== DATA VERIFICATION ==========")

print("Training events:", len(train_X))
print("Validation events:", len(val_X))


# ==========================================
# 4. Identify observed training combinations
# ==========================================

training_contexts = set()

training_trigrams = set()

for context, target_class in zip(
    train_X.tolist(),
    train_y.tolist()
):

    first, second = context

    target_id = prediction_ids[target_class]

    training_contexts.add(
        (first, second)
    )

    training_trigrams.add(
        (first, second, target_id)
    )

print("\n========== TRAINING COMBINATIONS ==========")

print(
    "Unique training contexts:",
    len(training_contexts)
)

print(
    "Unique training trigrams:",
    len(training_trigrams)
)

assert len(training_contexts) == 85892
assert len(training_trigrams) == 157533


# ==========================================
# 5. Categorize validation events
# ==========================================

categories = []

for context, target_class in zip(
    val_X.tolist(),
    val_y.tolist()
):

    first, second = context

    target_id = prediction_ids[target_class]

    context_key = (
        first,
        second
    )

    trigram_key = (
        first,
        second,
        target_id
    )

    if trigram_key in training_trigrams:

        category = 0

    elif context_key in training_contexts:

        category = 1

    else:

        category = 2

    categories.append(category)

category_counts = Counter(categories)

assert category_counts[0] == 10070
assert category_counts[1] == 9799
assert category_counts[2] == 7240

assert sum(category_counts.values()) == len(val_X)

print("\n========== VALIDATION CATEGORIES ==========")

category_statistics = []

for category_id, category_name in CATEGORY_NAMES.items():

    count = category_counts[category_id]

    ratio = count / len(val_X) * 100

    print(
        f"{category_name}: "
        f"{count:,} ({ratio:.4f}%)"
    )

    category_statistics.append({
        "Category": category_name,
        "Events": count,
        "Ratio (%)": ratio
    })

pd.DataFrame(category_statistics).to_csv(
    RESULTS_DIR / "14_category_statistics.csv",
    index=False
)

category_tensor = torch.tensor(
    categories,
    dtype=torch.long
)

validation_dataset = TensorDataset(
    val_X,
    val_y,
    category_tensor
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    drop_last=False
)


# ==========================================
# 6. Define the original neural architecture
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
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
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

        logits = self.output(hidden)

        return logits


# ==========================================
# 7. Load saved model checkpoints
# ==========================================

def load_model(filename):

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

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    assert parameter_count == 1667562

    print("\nLoaded:", filename)

    print(
        "Best epoch:",
        checkpoint["best_epoch"]
    )

    print(
        "Saved validation loss:",
        checkpoint["validation_loss"]
    )

    return model, checkpoint


# ==========================================
# 8. Initialize metric accumulators
# ==========================================

def create_accumulator():

    return {
        "events": 0,
        "loss_sum": 0.0,
        "top1_correct": 0,
        "top5_correct": 0,
        "reciprocal_rank_sum": 0.0
    }


def calculate_metrics(accumulator):

    n = accumulator["events"]

    cross_entropy = (
        accumulator["loss_sum"] / n
    )

    return {
        "Events": n,

        "Cross entropy":
            cross_entropy,

        "Perplexity":
            math.exp(cross_entropy),

        "Top-1 accuracy":
            accumulator["top1_correct"] / n,

        "Top-5 accuracy":
            accumulator["top5_correct"] / n,

        "MRR":
            accumulator["reciprocal_rank_sum"] / n
    }


# ==========================================
# 9. Evaluate by generalization category
# ==========================================

@torch.no_grad()
def evaluate_generalization(
    model,
    model_name,
    loader
):

    model.eval()

    accumulators = {
        0: create_accumulator(),
        1: create_accumulator(),
        2: create_accumulator()
    }

    class_indices = torch.arange(
        OUTPUT_SIZE,
        device=DEVICE
    ).unsqueeze(0)

    event_records = []

    event_index = 0

    for X, y, category_ids in loader:

        X = X.to(DEVICE)
        y = y.to(DEVICE)

        category_ids = category_ids.to(DEVICE)

        logits = model(X)

        # Individual cross-entropy losses.
        losses = F.cross_entropy(
            logits,
            y,
            reduction="none"
        )

        # Probability of the correct target.
        true_probabilities = torch.exp(
            -losses
        )

        true_logits = logits.gather(
            1,
            y.unsqueeze(1)
        )

        # Rank the correct target.
        higher_scores = (
            logits > true_logits
        ).sum(dim=1)

        earlier_ties = (
            (logits == true_logits)
            &
            (class_indices < y.unsqueeze(1))
        ).sum(dim=1)

        ranks = (
            higher_scores
            + earlier_ties
            + 1
        )

        top1_classes = logits.argmax(dim=1)

        # Accumulate category-specific metrics.
        for category_id in CATEGORY_NAMES:

            mask = (
                category_ids == category_id
            )

            count = mask.sum().item()

            if count == 0:
                continue

            category_losses = losses[mask]

            category_ranks = ranks[mask]

            accumulator = accumulators[
                category_id
            ]

            accumulator["events"] += count

            accumulator["loss_sum"] += (
                category_losses.double()
                .sum().item()
            )

            accumulator["top1_correct"] += (
                category_ranks == 1
            ).sum().item()

            accumulator["top5_correct"] += (
                category_ranks <= 5
            ).sum().item()

            accumulator["reciprocal_rank_sum"] += (
                1.0 / category_ranks.double()
            ).sum().item()

        # Save individual prediction results
        # for subsequent error analysis.
        contexts = X.cpu().tolist()

        targets = y.cpu().tolist()

        predictions = top1_classes.cpu().tolist()

        probabilities = (
            true_probabilities.cpu().tolist()
        )

        individual_losses = losses.cpu().tolist()

        individual_ranks = ranks.cpu().tolist()

        individual_categories = (
            category_ids.cpu().tolist()
        )

        for i in range(len(contexts)):

            first, second = contexts[i]

            true_token_id = prediction_ids[
                targets[i]
            ]

            predicted_token_id = prediction_ids[
                predictions[i]
            ]

            event_records.append({
                "Model": model_name,

                "Event index": event_index,

                "Category": CATEGORY_NAMES[
                    individual_categories[i]
                ],

                "Context word 1":
                    id_to_token[first],

                "Context word 2":
                    id_to_token[second],

                "True token":
                    id_to_token[true_token_id],

                "Predicted token":
                    id_to_token[predicted_token_id],

                "True token probability":
                    probabilities[i],

                "Cross entropy":
                    individual_losses[i],

                "True token rank":
                    individual_ranks[i],

                "Top-1 correct":
                    int(individual_ranks[i] == 1),

                "Top-5 correct":
                    int(individual_ranks[i] <= 5)
            })

            event_index += 1

    results = []

    overall = create_accumulator()

    for category_id, accumulator in accumulators.items():

        assert accumulator["events"] == (
            category_counts[category_id]
        )

        metrics = calculate_metrics(
            accumulator
        )

        results.append({
            "Model": model_name,
            "Category": CATEGORY_NAMES[category_id],
            **metrics
        })

        for key in overall:

            overall[key] += accumulator[key]

    overall_metrics = calculate_metrics(
        overall
    )

    results.append({
        "Model": model_name,
        "Category": "Overall",
        **overall_metrics
    })

    assert overall["events"] == len(val_X)

    return results, event_records


# ==========================================
# 10. Evaluate Models B and C
# ==========================================

model_files = {
    "Model B": "model_b_random.pt",
    "Model C": "model_c_word2vec.pt"
}

all_results = []

all_event_records = []

for model_name, filename in model_files.items():

    model, checkpoint = load_model(filename)

    results, event_records = (
        evaluate_generalization(
            model,
            model_name,
            validation_loader
        )
    )

    overall_result = next(
        row
        for row in results
        if row["Category"] == "Overall"
    )

    # Verify consistency with previous training.
    assert math.isclose(
        overall_result["Cross entropy"],
        checkpoint["validation_loss"],
        rel_tol=1e-5,
        abs_tol=1e-6
    )

    print(
        f"\n{model_name}: "
        "overall validation loss verified."
    )

    all_results.extend(results)

    all_event_records.extend(event_records)

    del model

results_df = pd.DataFrame(all_results)

events_df = pd.DataFrame(all_event_records)

results_df.to_csv(
    RESULTS_DIR / "14_neural_generalization.csv",
    index=False
)

events_df.to_csv(
    RESULTS_DIR / "14_validation_event_predictions.csv",
    index=False
)

print("\n========== NEURAL GENERALIZATION ==========")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ==========================================
# 11. Load statistical generalization results
# ==========================================

statistical_df = pd.read_csv(
    RESULTS_DIR / "09_generalization_analysis.csv"
)

required_columns = [
    "Category",
    "Events",
    "Unigram PPL",
    "Bigram PPL",
    "Trigram PPL",
    "Interpolated PPL"
]

for column in required_columns:

    assert column in statistical_df.columns, (
        f"Missing column: {column}"
    )

statistical_df = statistical_df[
    required_columns
].copy()

for category_id, category_name in CATEGORY_NAMES.items():

    matching_rows = statistical_df[
        statistical_df["Category"] == category_name
    ]

    assert len(matching_rows) == 1

    assert int(
        matching_rows.iloc[0]["Events"]
    ) == category_counts[category_id]


# ==========================================
# 12. Compare statistical and neural models
# ==========================================

comparison_df = statistical_df.copy()

for model_name in model_files:

    model_results = results_df[
        (results_df["Model"] == model_name)
        &
        (results_df["Category"] != "Overall")
    ]

    category_ppl = dict(
        zip(
            model_results["Category"],
            model_results["Perplexity"]
        )
    )

    comparison_df[f"{model_name} PPL"] = (
        comparison_df["Category"]
        .map(category_ppl)
    )

assert not comparison_df.isna().any().any()

comparison_df.to_csv(
    RESULTS_DIR / "14_all_model_generalization.csv",
    index=False
)

print("\n========== ALL MODEL COMPARISON ==========")

print(
    comparison_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ==========================================
# 13. Calculate perplexity improvements
# ==========================================

improvement_df = comparison_df[
    ["Category", "Events"]
].copy()

improvement_df["B vs Interpolation (%)"] = (
    (
        comparison_df["Interpolated PPL"]
        - comparison_df["Model B PPL"]
    )
    / comparison_df["Interpolated PPL"]
    * 100
)

improvement_df["C vs Interpolation (%)"] = (
    (
        comparison_df["Interpolated PPL"]
        - comparison_df["Model C PPL"]
    )
    / comparison_df["Interpolated PPL"]
    * 100
)

improvement_df["C vs B (%)"] = (
    (
        comparison_df["Model B PPL"]
        - comparison_df["Model C PPL"]
    )
    / comparison_df["Model B PPL"]
    * 100
)

improvement_df.to_csv(
    RESULTS_DIR / "14_generalization_improvements.csv",
    index=False
)

print("\n========== PERPLEXITY IMPROVEMENTS ==========")

print(
    improvement_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print(
    "\nPositive percentage = lower perplexity."
)

print(
    "Negative percentage = higher perplexity."
)


# ==========================================
# 14. Plot all-model perplexity comparison
# ==========================================

plot_df = comparison_df.set_index(
    "Category"
).drop(columns=["Events"])

plot_df = plot_df.reindex(
    list(CATEGORY_NAMES.values())
)

ax = plot_df.plot(
    kind="bar",
    figsize=(12, 6),
    width=0.8,
    logy=True
)

ax.set_xlabel("Generalization category")

ax.set_ylabel("Perplexity (log scale)")

ax.set_title(
    "Generalization Performance Across Language Models"
)

ax.legend(
    title="Model",
    fontsize=9
)

ax.grid(
    axis="y",
    alpha=0.3
)

plt.xticks(
    rotation=15,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "14_generalization_all_models.png",
    dpi=300
)

plt.close()


# ==========================================
# 15. Compare strongest three configurations
# ==========================================

strong_models = [
    "Interpolated PPL",
    "Model B PPL",
    "Model C PPL"
]

ax = plot_df[strong_models].plot(
    kind="bar",
    figsize=(10, 6),
    width=0.75
)

ax.set_xlabel("Generalization category")

ax.set_ylabel("Perplexity")

ax.set_title(
    "Interpolation vs Neural Language Models"
)

ax.grid(
    axis="y",
    alpha=0.3
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.1f",
        fontsize=8,
        padding=3
    )

ax.margins(y=0.15)

plt.xticks(
    rotation=15,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "14_generalization_best_models.png",
    dpi=300
)

plt.close()


# ==========================================
# 16. Plot neural ranking metrics
# ==========================================

category_results = results_df[
    results_df["Category"] != "Overall"
]

for metric, filename in [
    ("Top-1 accuracy", "top1"),
    ("Top-5 accuracy", "top5"),
    ("MRR", "mrr")
]:

    metric_df = category_results.pivot(
        index="Category",
        columns="Model",
        values=metric
    )

    metric_df = metric_df.reindex(
        list(CATEGORY_NAMES.values())
    )

    if metric != "MRR":

        metric_df = metric_df * 100

        ylabel = metric + " (%)"

    else:

        ylabel = metric

    ax = metric_df.plot(
        kind="bar",
        figsize=(10, 5),
        width=0.7
    )

    ax.set_xlabel("Generalization category")

    ax.set_ylabel(ylabel)

    ax.set_title(
        f"Neural Generalization: {metric}"
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.3f",
            padding=3,
            fontsize=9
        )

    ax.margins(y=0.15)

    plt.xticks(
        rotation=15,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR /
        f"14_generalization_{filename}.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 17. Save analysis configuration
# ==========================================

analysis_config = {
    "evaluation_split": "validation",
    "training_events": len(train_X),
    "validation_events": len(val_X),
    "unique_training_contexts":
        len(training_contexts),
    "unique_training_trigrams":
        len(training_trigrams),
    "categories": {
        CATEGORY_NAMES[k]: v
        for k, v in category_counts.items()
    },
    "model_checkpoints": model_files,
    "statistical_results":
        "09_generalization_analysis.csv",
    "test_set_accessed": False,
    "models_retrained": False,
    "rank_tie_breaking":
        "ascending class ID",
    "device": str(DEVICE)
}

with open(
    RESULTS_DIR / "14_generalization_config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        analysis_config,
        f,
        indent=2
    )

print("\n========== SAVED FILES ==========")

for path in sorted(
    RESULTS_DIR.glob("14_*")
):

    print(path)

print(
    "\nComparative generalization "
    "analysis completed successfully."
)
