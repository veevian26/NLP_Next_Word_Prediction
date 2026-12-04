
from pathlib import Path
from collections import Counter
import json

import torch
from torch.utils.data import TensorDataset, DataLoader


# ==========================================
# 1. Paths and configuration
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "preprocessed"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CONTEXT_SIZE = 2
BATCH_SIZE = 256
SEED = 42

torch.manual_seed(SEED)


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

VOCAB_SIZE = len(token_to_id)
OUTPUT_SIZE = len(prediction_ids)

PAD_ID = token_to_id["<PAD>"]
BOS_ID = token_to_id["<BOS>"]
EOS_ID = token_to_id["<EOS>"]
UNK_ID = token_to_id["<UNK>"]


# ==========================================
# 3. Construct output class mapping
# ==========================================

token_id_to_class = {
    token_id: class_id
    for class_id, token_id in enumerate(
        prediction_ids
    )
}

class_to_token_id = {
    class_id: token_id
    for token_id, class_id
    in token_id_to_class.items()
}

assert PAD_ID not in token_id_to_class
assert BOS_ID not in token_id_to_class

assert set(token_id_to_class.values()) == set(
    range(OUTPUT_SIZE)
)

print("\n========== VOCABULARY ==========")

print("Input vocabulary size:", VOCAB_SIZE)
print("Output vocabulary size:", OUTPUT_SIZE)
print("Context size:", CONTEXT_SIZE)

print("\n========== OUTPUT CLASS MAPPING ==========")

for class_id in range(15):

    token_id = class_to_token_id[class_id]

    print(
        f"Class={class_id:4d} | "
        f"Token ID={token_id:4d} | "
        f"Token={id_to_token[token_id]}"
    )


# ==========================================
# 4. Load encoded datasets
# ==========================================

def load_dataset(split):

    with open(
        DATA_DIR / f"{split}_encoded.json",
        encoding="utf-8"
    ) as f:

        return json.load(f)


# ==========================================
# 5. Construct input-target pairs
# ==========================================

def build_tensors(records):

    contexts = []
    targets = []

    for record in records:

        ids = record["token_ids"]

        assert ids[0] == BOS_ID
        assert ids[-1] == EOS_ID

        # One BOS already exists.
        # Add another for context size 2.
        ids = (
            [BOS_ID] * (CONTEXT_SIZE - 1)
            + ids
        )

        for i in range(
            CONTEXT_SIZE,
            len(ids)
        ):

            context = ids[
                i - CONTEXT_SIZE:i
            ]

            target_id = ids[i]

            target_class = (
                token_id_to_class[target_id]
            )

            contexts.append(context)
            targets.append(target_class)

    X = torch.tensor(
        contexts,
        dtype=torch.long
    )

    y = torch.tensor(
        targets,
        dtype=torch.long
    )

    return X, y


# ==========================================
# 6. Prepare training and validation
# ==========================================

train_data = load_dataset("train")

validation_data = load_dataset(
    "validation"
)

X_train, y_train = build_tensors(
    train_data
)

X_validation, y_validation = build_tensors(
    validation_data
)


# ==========================================
# 7. Tensor verification
# ==========================================

def verify_tensors(X, y, split):

    assert X.ndim == 2
    assert y.ndim == 1

    assert X.shape[1] == CONTEXT_SIZE
    assert len(X) == len(y)

    assert X.dtype == torch.long
    assert y.dtype == torch.long

    assert X.min().item() >= 0
    assert X.max().item() < VOCAB_SIZE

    assert y.min().item() >= 0
    assert y.max().item() < OUTPUT_SIZE

    assert not torch.any(X == PAD_ID)
    assert not torch.any(X == EOS_ID)

    print(f"\n{split.upper()}")

    print("Input shape:", tuple(X.shape))
    print("Target shape:", tuple(y.shape))
    print("Input dtype:", X.dtype)
    print("Target dtype:", y.dtype)

    print(
        "Minimum input ID:",
        X.min().item()
    )

    print(
        "Maximum input ID:",
        X.max().item()
    )

    print(
        "Minimum target class:",
        y.min().item()
    )

    print(
        "Maximum target class:",
        y.max().item()
    )


print("\n========== TENSOR VERIFICATION ==========")

verify_tensors(
    X_train,
    y_train,
    "train"
)

verify_tensors(
    X_validation,
    y_validation,
    "validation"
)

assert len(y_train) == 213211
assert len(y_validation) == 27109


# ==========================================
# 8. Verify consistency with N-gram models
# ==========================================

def verify_ngram_consistency(records, X, y):

    expected = Counter()

    for record in records:

        ids = [BOS_ID] + record["token_ids"]

        for i in range(2, len(ids)):

            expected[
                (
                    ids[i - 2],
                    ids[i - 1],
                    ids[i]
                )
            ] += 1

    actual = Counter()

    for context, target_class in zip(
        X.tolist(),
        y.tolist()
    ):

        target_id = class_to_token_id[
            target_class
        ]

        actual[
            (
                context[0],
                context[1],
                target_id
            )
        ] += 1

    assert actual == expected

    return len(actual)


train_unique = verify_ngram_consistency(
    train_data,
    X_train,
    y_train
)

validation_unique = verify_ngram_consistency(
    validation_data,
    X_validation,
    y_validation
)

assert train_unique == 157533

print("\n========== N-GRAM CONSISTENCY ==========")

print(
    "Unique training trigrams:",
    train_unique
)

print(
    "Unique validation trigrams:",
    validation_unique
)

print(
    "Neural and statistical prediction "
    "events are identical."
)


# ==========================================
# 9. Display input-target examples
# ==========================================

print("\n========== TRAINING EXAMPLES ==========")

for i in range(10):

    context_ids = X_train[i].tolist()

    context_tokens = [
        id_to_token[token_id]
        for token_id in context_ids
    ]

    target_class = y_train[i].item()

    target_id = class_to_token_id[
        target_class
    ]

    target_token = id_to_token[target_id]

    print(
        f"Context={context_tokens} | "
        f"IDs={context_ids} | "
        f"Target={target_token} | "
        f"Target ID={target_id} | "
        f"Class={target_class}"
    )


# ==========================================
# 10. Construct PyTorch datasets
# ==========================================

train_dataset = TensorDataset(
    X_train,
    y_train
)

validation_dataset = TensorDataset(
    X_validation,
    y_validation
)

generator = torch.Generator()

generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=False,
    generator=generator
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    drop_last=False
)


# ==========================================
# 11. Verify mini-batch dimensions
# ==========================================

batch_X, batch_y = next(
    iter(train_loader)
)

print("\n========== BATCH VERIFICATION ==========")

print("Batch size:", BATCH_SIZE)

print(
    "Training batches:",
    len(train_loader)
)

print(
    "Validation batches:",
    len(validation_loader)
)

print(
    "Batch input shape:",
    tuple(batch_X.shape)
)

print(
    "Batch target shape:",
    tuple(batch_y.shape)
)

assert batch_X.shape == (
    BATCH_SIZE,
    CONTEXT_SIZE
)

assert batch_y.shape == (BATCH_SIZE,)


# ==========================================
# 12. Save prepared tensors
# ==========================================

torch.save(
    {
        "X": X_train,
        "y": y_train
    },
    DATA_DIR / "train_neural.pt"
)

torch.save(
    {
        "X": X_validation,
        "y": y_validation
    },
    DATA_DIR / "validation_neural.pt"
)


# ==========================================
# 13. Save neural configuration
# ==========================================

config = {
    "context_size": CONTEXT_SIZE,
    "vocabulary_size": VOCAB_SIZE,
    "output_size": OUTPUT_SIZE,

    "batch_size": BATCH_SIZE,
    "seed": SEED,

    "pad_id": PAD_ID,
    "bos_id": BOS_ID,
    "eos_id": EOS_ID,
    "unk_id": UNK_ID,

    "prediction_ids": prediction_ids,

    "token_id_to_class":
        token_id_to_class,

    "class_to_token_id":
        class_to_token_id,

    "training_events": len(y_train),

    "validation_events":
        len(y_validation),

    "unique_training_trigrams":
        train_unique
}

with open(
    DATA_DIR / "neural_data_config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(config, f, indent=2)


# ==========================================
# 14. Save preparation statistics
# ==========================================

statistics = {
    "train": {
        "input_shape": list(X_train.shape),
        "target_shape": list(y_train.shape),
        "prediction_events": len(y_train),
        "batches": len(train_loader)
    },

    "validation": {
        "input_shape": list(
            X_validation.shape
        ),
        "target_shape": list(
            y_validation.shape
        ),
        "prediction_events":
            len(y_validation),
        "batches": len(validation_loader)
    }
}

with open(
    RESULTS_DIR / "10_neural_data_statistics.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(statistics, f, indent=2)


# ==========================================
# 15. Verify saved tensors
# ==========================================

restored = torch.load(
    DATA_DIR / "train_neural.pt",
    map_location="cpu",
    weights_only=True
)

assert torch.equal(
    restored["X"],
    X_train
)

assert torch.equal(
    restored["y"],
    y_train
)

print("\n========== SAVED FILES ==========")

print("train_neural.pt")
print("validation_neural.pt")
print("neural_data_config.json")
print("10_neural_data_statistics.json")

print("\nTensor loading verification passed.")

print(
    "Neural data preparation "
    "completed successfully."
)
