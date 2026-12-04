
from pathlib import Path
from collections import Counter
import json
import random
import time

import numpy as np
import pandas as pd
import torch

from gensim.models import Word2Vec
from gensim.models.callbacks import CallbackAny2Vec


# ==========================================
# 1. Paths and configuration
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "preprocessed"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
EMBEDDING_DIM = 64
WINDOW_SIZE = 5
MIN_COUNT = 1
NEGATIVE_SAMPLES = 5
EPOCHS = 20
WORKERS = 1

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ==========================================
# 2. Load existing vocabulary
# ==========================================

with open(
    DATA_DIR / "vocab.json",
    encoding="utf-8"
) as f:

    vocab = json.load(f)

token_to_id = vocab["token_to_id"]

id_to_token = {
    int(k): v
    for k, v in vocab["id_to_token"].items()
}

VOCAB_SIZE = len(token_to_id)

PAD_ID = token_to_id["<PAD>"]
BOS_ID = token_to_id["<BOS>"]
EOS_ID = token_to_id["<EOS>"]
UNK_ID = token_to_id["<UNK>"]


# ==========================================
# 3. Load training corpus only
# ==========================================

with open(
    DATA_DIR / "train_encoded.json",
    encoding="utf-8"
) as f:

    train_data = json.load(f)

sentences = []

for record in train_data:

    ids = record["token_ids"]

    assert ids[0] == BOS_ID
    assert ids[-1] == EOS_ID

    # Remove sentence boundary tokens.
    # Keep the mapped lexical vocabulary.
    tokens = [
        id_to_token[token_id]
        for token_id in ids[1:-1]
    ]

    if tokens:

        sentences.append(tokens)

frequencies = Counter(
    token
    for sentence in sentences
    for token in sentence
)

total_tokens = sum(
    frequencies.values()
)

print("\n========== CORPUS VERIFICATION ==========")

print("Training sentences:", len(sentences))
print("Training tokens:", total_tokens)
print("Unique corpus tokens:", len(frequencies))

print(
    "UNK occurrences:",
    frequencies["<UNK>"]
)

assert len(sentences) == 12359
assert total_tokens == 200852
assert frequencies["<UNK>"] == 7426

assert "<PAD>" not in frequencies
assert "<BOS>" not in frequencies
assert "<EOS>" not in frequencies

print("Training corpus verified.")

print("\n========== CORPUS EXAMPLES ==========")

for sentence in sentences[:3]:

    print(sentence)


# ==========================================
# 4. Training progress callback
# ==========================================

class EpochLogger(CallbackAny2Vec):

    def __init__(self):

        self.epoch = 0
        self.previous_loss = 0.0
        self.history = []

    def on_epoch_end(self, model):

        self.epoch += 1

        cumulative_loss = (
            model.get_latest_training_loss()
        )

        epoch_loss = (
            cumulative_loss
            - self.previous_loss
        )

        self.previous_loss = cumulative_loss

        self.history.append({
            "Epoch": self.epoch,
            "Reported epoch loss": epoch_loss
        })

        print(
            f"Epoch {self.epoch:02d}/{EPOCHS} | "
            f"Reported loss={epoch_loss:.4f}",
            flush=True
        )


logger = EpochLogger()


# ==========================================
# 5. Initialize Skip-gram Word2Vec
# ==========================================

model = Word2Vec(
    vector_size=EMBEDDING_DIM,
    window=WINDOW_SIZE,
    min_count=MIN_COUNT,

    sg=1,
    hs=0,

    negative=NEGATIVE_SAMPLES,

    workers=WORKERS,
    seed=SEED,

    epochs=EPOCHS
)

model.build_vocab(sentences)

print("\n========== WORD2VEC CONFIGURATION ==========")

print("Algorithm: Skip-gram")
print("Vector dimension:", model.vector_size)
print("Window size:", model.window)
print("Negative samples:", model.negative)
print("Vocabulary size:", len(model.wv))
print("Corpus count:", model.corpus_count)

print("\n========== WORD2VEC TRAINING ==========")

start = time.perf_counter()

model.train(
    sentences,
    total_examples=model.corpus_count,
    epochs=EPOCHS,
    compute_loss=True,
    callbacks=[logger]
)

training_time = (
    time.perf_counter() - start
)

print(
    "\nTraining time (seconds):",
    training_time
)


# ==========================================
# 6. Save Word2Vec model
# ==========================================

word2vec_path = (
    MODEL_DIR / "word2vec_skipgram_64.model"
)

model.save(str(word2vec_path))

pd.DataFrame(
    logger.history
).to_csv(
    RESULTS_DIR / "12_word2vec_history.csv",
    index=False
)


# ==========================================
# 7. Construct embedding matrix
# ==========================================

# Use the same initialization method as
# the randomly initialized FFNN embedding.
torch.manual_seed(SEED)

initial_embedding = torch.nn.Embedding(
    VOCAB_SIZE,
    EMBEDDING_DIM,
    padding_idx=PAD_ID
)

embedding_matrix = (
    initial_embedding.weight
    .detach()
    .clone()
)

covered_tokens = []
missing_tokens = []

for token, token_id in token_to_id.items():

    if token in model.wv:

        embedding_matrix[token_id] = (
            torch.from_numpy(
                model.wv[token].copy()
            )
        )

        covered_tokens.append(token)

    else:

        missing_tokens.append(token)

# Padding must remain zero.
embedding_matrix[PAD_ID].zero_()

coverage = (
    len(covered_tokens)
    / VOCAB_SIZE
    * 100
)

print("\n========== EMBEDDING COVERAGE ==========")

print(
    "Embedding matrix shape:",
    tuple(embedding_matrix.shape)
)

print(
    "Covered vocabulary tokens:",
    len(covered_tokens)
)

print(
    "Missing vocabulary tokens:",
    len(missing_tokens)
)

print(
    "Coverage (%):",
    coverage
)

print("Missing tokens:", missing_tokens)

assert embedding_matrix.shape == (
    VOCAB_SIZE,
    EMBEDDING_DIM
)

assert torch.isfinite(
    embedding_matrix
).all()

assert torch.all(
    embedding_matrix[PAD_ID] == 0
)


# ==========================================
# 8. Verify embedding scale
# ==========================================

covered_ids = [
    token_to_id[token]
    for token in covered_tokens
]

covered_vectors = embedding_matrix[
    covered_ids
]

random_vectors = (
    initial_embedding.weight
    .detach()[covered_ids]
)

word2vec_norms = torch.linalg.vector_norm(
    covered_vectors,
    dim=1
)

random_norms = torch.linalg.vector_norm(
    random_vectors,
    dim=1
)

print("\n========== EMBEDDING SCALE ==========")

print(
    "Word2Vec mean vector norm:",
    word2vec_norms.mean().item()
)

print(
    "Random mean vector norm:",
    random_norms.mean().item()
)

print(
    "Word2Vec standard deviation:",
    covered_vectors.std().item()
)

print(
    "Random standard deviation:",
    random_vectors.std().item()
)


# ==========================================
# 9. Save embedding matrix
# ==========================================

embedding_path = (
    MODEL_DIR / "word2vec_embedding_64.pt"
)

torch.save(
    {
        "embedding_matrix": embedding_matrix,
        "embedding_dim": EMBEDDING_DIM,
        "vocabulary_size": VOCAB_SIZE,
        "token_to_id": token_to_id
    },
    embedding_path
)


# ==========================================
# 10. Inspect learned word similarities
# ==========================================

query_words = [
    "love",
    "food",
    "good",
    "bad",
    "car",
    "school",
    "weather",
    "doctor",
    "music",
    "happy"
]

similarity_results = []

print("\n========== WORD SIMILARITIES ==========")

for word in query_words:

    if word not in model.wv:

        print(f"\n{word}: Not in vocabulary")
        continue

    print(
        f"\nMost similar words to '{word}' "
        f"(frequency={frequencies[word]}):"
    )

    similar_words = model.wv.most_similar(
        word,
        topn=5
    )

    for rank, (neighbor, similarity) in enumerate(
        similar_words,
        1
    ):

        print(
            f"{rank}. {neighbor:15s} "
            f"Similarity={similarity:.6f}"
        )

        similarity_results.append({
            "Query word": word,
            "Query frequency": frequencies[word],
            "Rank": rank,
            "Neighbor": neighbor,
            "Neighbor frequency":
                frequencies[neighbor],
            "Cosine similarity":
                float(similarity)
        })

pd.DataFrame(
    similarity_results
).to_csv(
    RESULTS_DIR / "12_word2vec_similarities.csv",
    index=False
)


# ==========================================
# 11. Save configuration
# ==========================================

config = {
    "algorithm": "Skip-gram",
    "training_split": "train",
    "embedding_dim": EMBEDDING_DIM,
    "window_size": WINDOW_SIZE,
    "min_count": MIN_COUNT,
    "negative_samples": NEGATIVE_SAMPLES,
    "epochs": EPOCHS,
    "workers": WORKERS,
    "seed": SEED,
    "training_sentences": len(sentences),
    "training_tokens": total_tokens,
    "word2vec_vocabulary_size": len(model.wv),
    "language_model_vocabulary_size": VOCAB_SIZE,
    "covered_tokens": len(covered_tokens),
    "missing_tokens": missing_tokens,
    "coverage_percent": coverage,
    "word2vec_mean_norm":
        word2vec_norms.mean().item(),
    "random_mean_norm":
        random_norms.mean().item(),
    "training_time_seconds": training_time
}

with open(
    RESULTS_DIR / "12_word2vec_config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(config, f, indent=2)


# ==========================================
# 12. Verify saved embedding matrix
# ==========================================

restored = torch.load(
    embedding_path,
    map_location="cpu",
    weights_only=True
)

assert torch.equal(
    restored["embedding_matrix"],
    embedding_matrix
)

assert (
    restored["token_to_id"]
    == token_to_id
)

print("\n========== SAVED FILES ==========")

print(word2vec_path)
print(embedding_path)

print("\nEmbedding loading verification passed.")

print("Word2Vec training completed successfully.")
