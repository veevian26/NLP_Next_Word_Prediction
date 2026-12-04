
from pathlib import Path
import argparse
import json
import math
import random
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

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--initialization",
    choices=["random", "word2vec"],
    default="random"
)

args = parser.parse_args()

INITIALIZATION = args.initialization

if INITIALIZATION == "random":
    MODEL_NAME = "Model_B_Random"
    RESULT_PREFIX = "11_model_b"
else:
    MODEL_NAME = "Model_C_Word2Vec"
    RESULT_PREFIX = "13_model_c"

SEED = 42
CONTEXT_SIZE = 2
EMBEDDING_DIM = 64
HIDDEN_DIM = 128

BATCH_SIZE = 256
LEARNING_RATE = 0.001

MAX_EPOCHS = 30
PATIENCE = 5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Model:", MODEL_NAME)
print("Initialization:", INITIALIZATION)
print("Device:", DEVICE)
print("PyTorch version:", torch.__version__)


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

token_to_id = vocab["token_to_id"]

id_to_token = {
    int(k): v
    for k, v in vocab["id_to_token"].items()
}

prediction_ids = data_config["prediction_ids"]

VOCAB_SIZE = data_config["vocabulary_size"]
OUTPUT_SIZE = data_config["output_size"]

PAD_ID = data_config["pad_id"]
BOS_ID = data_config["bos_id"]
EOS_ID = data_config["eos_id"]
UNK_ID = data_config["unk_id"]

assert CONTEXT_SIZE == data_config["context_size"]

assert prediction_ids == sorted(
    vocab["prediction_ids"]
)

assert PAD_ID not in prediction_ids
assert BOS_ID not in prediction_ids

print("\n========== VOCABULARY ==========")

print("Input vocabulary size:", VOCAB_SIZE)
print("Output vocabulary size:", OUTPUT_SIZE)
print("Context size:", CONTEXT_SIZE)


# ==========================================
# 3. Load prepared neural data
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

train_dataset = TensorDataset(
    train_data["X"],
    train_data["y"]
)

validation_dataset = TensorDataset(
    validation_data["X"],
    validation_data["y"]
)

assert len(train_dataset) == 213211
assert len(validation_dataset) == 27109

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=False,
    generator=generator
)

train_eval_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    drop_last=False
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    drop_last=False
)

print("\n========== DATA VERIFICATION ==========")

print("Training events:", len(train_dataset))
print("Validation events:", len(validation_dataset))
print("Training batches:", len(train_loader))
print("Validation batches:", len(validation_loader))


# ==========================================
# 4. Define neural language model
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


model = FeedforwardLM(
    vocab_size=VOCAB_SIZE,
    output_size=OUTPUT_SIZE,
    context_size=CONTEXT_SIZE,
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM
).to(DEVICE)


# ==========================================
# 5. Embedding initialization
# ==========================================

initialization_info = {
    "method": INITIALIZATION
}

if INITIALIZATION == "word2vec":

    pretrained = torch.load(
        MODEL_DIR / "word2vec_embedding_64.pt",
        map_location="cpu",
        weights_only=True
    )

    assert (
        pretrained["token_to_id"]
        == token_to_id
    )

    assert (
        pretrained["embedding_dim"]
        == EMBEDDING_DIM
    )

    assert (
        pretrained["vocabulary_size"]
        == VOCAB_SIZE
    )

    pretrained_matrix = (
        pretrained["embedding_matrix"]
        .clone()
        .to(DEVICE)
    )

    assert pretrained_matrix.shape == (
        VOCAB_SIZE,
        EMBEDDING_DIM
    )

    assert torch.isfinite(
        pretrained_matrix
    ).all()

    # Word2Vec did not learn these tokens.
    excluded_ids = {
        PAD_ID,
        BOS_ID,
        EOS_ID
    }

    covered_ids = torch.tensor(
        [
            idx
            for idx in range(VOCAB_SIZE)
            if idx not in excluded_ids
        ],
        dtype=torch.long,
        device=DEVICE
    )

    assert len(covered_ids) == 8553

    with torch.no_grad():

        random_matrix = (
            model.embedding.weight
            .detach()
            .clone()
        )

        random_norm = (
            torch.linalg.vector_norm(
                random_matrix[covered_ids],
                dim=1
            ).mean().item()
        )

        word2vec_norm = (
            torch.linalg.vector_norm(
                pretrained_matrix[covered_ids],
                dim=1
            ).mean().item()
        )

        assert word2vec_norm > 0

        # Match the average vector magnitude.
        scale_factor = (
            random_norm / word2vec_norm
        )

        model.embedding.weight[covered_ids] = (
            pretrained_matrix[covered_ids]
            * scale_factor
        )

        # Preserve random BOS and EOS.
        # Keep PAD equal to zero.
        model.embedding.weight[PAD_ID].zero_()

        scaled_norm = (
            torch.linalg.vector_norm(
                model.embedding.weight[
                    covered_ids
                ],
                dim=1
            ).mean().item()
        )

        assert torch.equal(
            model.embedding.weight[BOS_ID],
            random_matrix[BOS_ID]
        )

        assert torch.equal(
            model.embedding.weight[EOS_ID],
            random_matrix[EOS_ID]
        )

        assert torch.all(
            model.embedding.weight[PAD_ID] == 0
        )

    assert model.embedding.weight.requires_grad

    assert math.isclose(
        scaled_norm,
        random_norm,
        rel_tol=1e-5
    )

    initialization_info.update({
        "source": "training_corpus_word2vec",
        "covered_tokens": len(covered_ids),
        "scale_matching": True,
        "scale_factor": scale_factor,
        "random_mean_norm": random_norm,
        "original_word2vec_mean_norm":
            word2vec_norm,
        "scaled_word2vec_mean_norm":
            scaled_norm
    })

    print(
        "\n========== WORD2VEC INITIALIZATION =========="
    )

    print("Covered tokens:", len(covered_ids))

    print(
        "Random mean norm:",
        random_norm
    )

    print(
        "Original Word2Vec mean norm:",
        word2vec_norm
    )

    print(
        "Scale factor:",
        scale_factor
    )

    print(
        "Scaled Word2Vec mean norm:",
        scaled_norm
    )

    print(
        "Embeddings trainable:",
        model.embedding.weight.requires_grad
    )

    print("Word2Vec initialization verified.")

else:

    print(
        "\n========== RANDOM INITIALIZATION =========="
    )

    print("Using PyTorch random embeddings.")

    print(
        "Embeddings trainable:",
        model.embedding.weight.requires_grad
    )


# ==========================================
# 6. Model architecture verification
# ==========================================

print("\n========== MODEL ARCHITECTURE ==========")

print(model)

total_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(
    "Trainable parameter count:",
    f"{total_parameters:,}"
)

assert total_parameters == 1667562

for name, parameter in model.named_parameters():

    print(
        name,
        tuple(parameter.shape),
        parameter.numel()
    )


# ==========================================
# 7. Forward propagation verification
# ==========================================

sample_X = train_data["X"][:BATCH_SIZE].to(DEVICE)
sample_y = train_data["y"][:BATCH_SIZE].to(DEVICE)

with torch.no_grad():

    embedded = model.embedding(sample_X)

    flattened = embedded.flatten(
        start_dim=1
    )

    hidden = model.activation(
        model.hidden(flattened)
    )

    logits = model.output(hidden)

    probabilities = torch.softmax(
        logits,
        dim=1
    )

    initial_loss = F.cross_entropy(
        logits,
        sample_y
    ).item()

print("\n========== FORWARD VERIFICATION ==========")

print("Input:", tuple(sample_X.shape))
print("Embedding:", tuple(embedded.shape))
print("Concatenation:", tuple(flattened.shape))
print("Hidden:", tuple(hidden.shape))
print("Logits:", tuple(logits.shape))
print("Probabilities:", tuple(probabilities.shape))

assert logits.shape == (
    BATCH_SIZE,
    OUTPUT_SIZE
)

assert torch.allclose(
    probabilities.sum(dim=1),
    torch.ones(BATCH_SIZE, device=DEVICE),
    atol=1e-5
)

print("Initial batch loss:", initial_loss)

print(
    "Uniform distribution loss:",
    math.log(OUTPUT_SIZE)
)

print("Forward propagation verified.")


# ==========================================
# 8. Loss function and optimizer
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# 9. Train one epoch
# ==========================================

def train_one_epoch(model, loader):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for X, y in loader:

        X = X.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(X)

        loss = criterion(logits, y)

        loss.backward()

        optimizer.step()

        batch_size = y.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

    average_loss = (
        total_loss / total_samples
    )

    return average_loss


# ==========================================
# 10. Evaluate loss during training
# ==========================================

@torch.no_grad()
def evaluate_loss(model, loader):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    for X, y in loader:

        X = X.to(DEVICE)
        y = y.to(DEVICE)

        logits = model(X)

        loss = criterion(logits, y)

        batch_size = y.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

    return total_loss / total_samples


# ==========================================
# 11. Experiment configuration
# ==========================================

config = {
    "model": MODEL_NAME,
    "architecture": "FeedforwardLM",
    "embedding_initialization": INITIALIZATION,
    "initialization_details": initialization_info,
    "embedding_dim": EMBEDDING_DIM,
    "hidden_dim": HIDDEN_DIM,
    "context_size": CONTEXT_SIZE,
    "activation": "Tanh",
    "vocab_size": VOCAB_SIZE,
    "output_size": OUTPUT_SIZE,
    "optimizer": "Adam",
    "learning_rate": LEARNING_RATE,
    "batch_size": BATCH_SIZE,
    "max_epochs": MAX_EPOCHS,
    "patience": PATIENCE,
    "seed": SEED,
    "trainable_parameters": total_parameters,
    "prediction_ids": prediction_ids,
    "device": str(DEVICE),
    "torch_version": str(torch.__version__)
}

model_path = (
    MODEL_DIR / f"{MODEL_NAME.lower()}.pt"
)

history_path = (
    RESULTS_DIR / f"{RESULT_PREFIX}_history.csv"
)


# ==========================================
# 12. Training loop with early stopping
# ==========================================

history = []

best_validation_loss = float("inf")
best_epoch = 0
epochs_without_improvement = 0

training_start = time.perf_counter()

print(f"\n========== {MODEL_NAME} TRAINING ==========")

for epoch in range(1, MAX_EPOCHS + 1):

    epoch_start = time.perf_counter()

    train_loss = train_one_epoch(
        model,
        train_loader
    )

    validation_loss = evaluate_loss(
        model,
        validation_loader
    )

    if not (
        math.isfinite(train_loss)
        and math.isfinite(validation_loss)
    ):
        raise RuntimeError(
            "Non-finite training or validation loss."
        )

    train_ppl = math.exp(train_loss)

    validation_ppl = math.exp(
        validation_loss
    )

    epoch_time = (
        time.perf_counter() - epoch_start
    )

    history.append({
        "Epoch": epoch,
        "Training loss": train_loss,
        "Validation loss": validation_loss,
        "Training perplexity": train_ppl,
        "Validation perplexity": validation_ppl,
        "Epoch time (seconds)": epoch_time
    })

    pd.DataFrame(history).to_csv(
        history_path,
        index=False
    )

    print(
        f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
        f"Train loss={train_loss:.4f} | "
        f"Val loss={validation_loss:.4f} | "
        f"Train PPL={train_ppl:.2f} | "
        f"Val PPL={validation_ppl:.2f} | "
        f"Time={epoch_time:.1f}s",
        flush=True
    )

    if validation_loss < best_validation_loss:

        best_validation_loss = validation_loss

        best_epoch = epoch

        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict":
                    model.state_dict(),

                "config": config,

                "best_epoch": best_epoch,

                "validation_loss":
                    best_validation_loss
            },
            model_path
        )

        print(
            "  Best checkpoint saved.",
            flush=True
        )

    else:

        epochs_without_improvement += 1

        print(
            f"  No improvement: "
            f"{epochs_without_improvement}"
            f"/{PATIENCE}",
            flush=True
        )

    if epochs_without_improvement >= PATIENCE:

        print("Early stopping triggered.")

        break

training_time = (
    time.perf_counter() - training_start
)

print("\n========== TRAINING SUMMARY ==========")

print("Best epoch:", best_epoch)

print(
    "Best validation loss:",
    best_validation_loss
)

print(
    "Best validation perplexity:",
    math.exp(best_validation_loss)
)

print(
    "Training time (minutes):",
    training_time / 60
)


# ==========================================
# 13. Restore best model
# ==========================================

checkpoint = torch.load(
    model_path,
    map_location=DEVICE,
    weights_only=True
)

assert (
    checkpoint["config"]["prediction_ids"]
    == prediction_ids
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

restored_loss = evaluate_loss(
    model,
    validation_loader
)

assert math.isclose(
    restored_loss,
    best_validation_loss,
    rel_tol=1e-5,
    abs_tol=1e-6
)

print("Best checkpoint restoration verified.")


# ==========================================
# 14. Full evaluation metrics
# ==========================================

@torch.no_grad()
def evaluate_model(model, loader):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    top1_correct = 0
    top5_correct = 0

    reciprocal_rank_sum = 0.0

    class_indices = torch.arange(
        OUTPUT_SIZE,
        device=DEVICE
    ).unsqueeze(0)

    for X, y in loader:

        X = X.to(DEVICE)
        y = y.to(DEVICE)

        logits = model(X)

        batch_loss = F.cross_entropy(
            logits,
            y,
            reduction="sum"
        )

        total_loss += batch_loss.item()

        total_samples += y.size(0)

        true_logits = logits.gather(
            1,
            y.unsqueeze(1)
        )

        # Count candidates ranked above
        # the correct target.
        higher_scores = (
            logits > true_logits
        ).sum(dim=1)

        # Resolve ties using ascending class ID.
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

        top1_correct += (
            ranks == 1
        ).sum().item()

        top5_correct += (
            ranks <= 5
        ).sum().item()

        reciprocal_rank_sum += (
            1.0 / ranks.double()
        ).sum().item()

    cross_entropy = (
        total_loss / total_samples
    )

    return {
        "Prediction targets": total_samples,
        "Cross entropy": cross_entropy,
        "Perplexity": math.exp(cross_entropy),
        "Top-1 accuracy":
            top1_correct / total_samples,
        "Top-5 accuracy":
            top5_correct / total_samples,
        "MRR":
            reciprocal_rank_sum / total_samples
    }


results = []

for split, loader in [
    ("train", train_eval_loader),
    ("validation", validation_loader)
]:

    metrics = evaluate_model(
        model,
        loader
    )

    results.append({
        "Model": MODEL_NAME,
        "Split": split,
        "Best epoch": best_epoch,
        **metrics
    })

    print(f"\n========== {split.upper()} ==========")

    for name, value in metrics.items():

        if isinstance(value, float):

            print(f"{name}: {value:.6f}")

        else:

            print(f"{name}: {value}")


results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS_DIR / f"{RESULT_PREFIX}_results.csv",
    index=False
)


# ==========================================
# 15. Plot learning curves
# ==========================================

history_df = pd.DataFrame(history)

plt.figure(figsize=(9, 5))

plt.plot(
    history_df["Epoch"],
    history_df["Training loss"],
    marker="o",
    label="Training"
)

plt.plot(
    history_df["Epoch"],
    history_df["Validation loss"],
    marker="o",
    label="Validation"
)

plt.axvline(
    best_epoch,
    linestyle="--",
    label=f"Best epoch: {best_epoch}"
)

plt.xlabel("Epoch")
plt.ylabel("Cross-entropy loss")
plt.title(f"{MODEL_NAME} - Learning Curves")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / f"{RESULT_PREFIX}_loss.png",
    dpi=300
)

plt.close()


plt.figure(figsize=(9, 5))

plt.plot(
    history_df["Epoch"],
    history_df["Training perplexity"],
    marker="o",
    label="Training"
)

plt.plot(
    history_df["Epoch"],
    history_df["Validation perplexity"],
    marker="o",
    label="Validation"
)

plt.axvline(
    best_epoch,
    linestyle="--",
    label=f"Best epoch: {best_epoch}"
)

plt.xlabel("Epoch")
plt.ylabel("Perplexity")
plt.title(f"{MODEL_NAME} - Perplexity")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / f"{RESULT_PREFIX}_perplexity.png",
    dpi=300
)

plt.close()


# ==========================================
# 16. Next-token prediction
# ==========================================

@torch.no_grad()
def predict_next(text, top_k=5):

    model.eval()

    tokens = text.lower().split()

    token_ids = [
        token_to_id.get(token, UNK_ID)
        for token in tokens
    ]

    token_ids = (
        [BOS_ID] * CONTEXT_SIZE
        + token_ids
    )[-CONTEXT_SIZE:]

    X = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=DEVICE
    )

    logits = model(X)

    probabilities = torch.softmax(
        logits,
        dim=1
    )[0]

    ordered = torch.argsort(
        logits[0],
        descending=True,
        stable=True
    )[:top_k]

    predictions = []

    for class_id in ordered.tolist():

        token_id = prediction_ids[class_id]

        predictions.append({
            "token": id_to_token[token_id],
            "probability":
                probabilities[class_id].item()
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

    predictions = predict_next(text)

    print("\nInput:", text)

    for rank, prediction in enumerate(
        predictions,
        1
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
    RESULTS_DIR / f"{RESULT_PREFIX}_predictions.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        prediction_results,
        f,
        indent=2
    )


# ==========================================
# 17. Save experiment summary
# ==========================================

config["best_epoch"] = best_epoch

config["epochs_completed"] = len(history)

config["best_validation_loss"] = (
    best_validation_loss
)

config["best_validation_perplexity"] = (
    math.exp(best_validation_loss)
)

config["training_time_seconds"] = training_time

with open(
    RESULTS_DIR / f"{RESULT_PREFIX}_config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(config, f, indent=2)

print("\n========== SAVED FILES ==========")

print(model_path)

for suffix in [
    "history.csv",
    "results.csv",
    "config.json",
    "predictions.json",
    "loss.png",
    "perplexity.png"
]:

    print(
        RESULTS_DIR / f"{RESULT_PREFIX}_{suffix}"
    )

print(
    f"\n{MODEL_NAME} training completed successfully."
)
