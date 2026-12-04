
from pathlib import Path
from datetime import datetime
import json
import pickle
import re
import unicodedata

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F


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

TOP_K = 5

print("Device:", DEVICE)


def load_json(path):

    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ==========================================
# 2. Load vocabulary and frozen configuration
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

token_to_id = vocab["token_to_id"]

id_to_token = {
    int(k): v
    for k, v in vocab["id_to_token"].items()
}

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

assert CANDIDATE_K == 10

assert np.isclose(NEURAL_WEIGHT, 0.2)
assert np.isclose(NGRAM_WEIGHT, 0.8)

assert prediction_ids == sorted(
    vocab["prediction_ids"]
)

print("Vocabulary size:", VOCAB_SIZE)
print("Prediction vocabulary:", OUTPUT_SIZE)
print("Context size:", CONTEXT_SIZE)


# ==========================================
# 3. Load statistical models
# ==========================================

# Load our locally generated interpolation
# model, which contains all N-gram counts.

with open(
    MODEL_DIR / "interpolated_ngram.pkl",
    "rb"
) as f:

    statistical_model = pickle.load(f)

ngram_config = statistical_model["config"]

unigram_counts = statistical_model[
    "unigram_counts"
]

bigram_counts = statistical_model[
    "bigram_counts"
]

bigram_totals = statistical_model[
    "bigram_totals"
]

trigram_counts = statistical_model[
    "trigram_counts"
]

trigram_totals = statistical_model[
    "trigram_totals"
]

TRAINING_TARGETS = statistical_model[
    "training_targets"
]

ALPHA_U = ngram_config["alpha_unigram"]
ALPHA_B = ngram_config["alpha_bigram"]
ALPHA_T = ngram_config["alpha_trigram"]

LAMBDA_U = ngram_config["lambda_unigram"]
LAMBDA_B = ngram_config["lambda_bigram"]
LAMBDA_T = ngram_config["lambda_trigram"]

assert list(
    statistical_model["prediction_ids"]
) == prediction_ids

assert TRAINING_TARGETS == 213211

assert np.isclose(ALPHA_U, 0.0)
assert np.isclose(ALPHA_B, 0.01)
assert np.isclose(ALPHA_T, 0.001)

assert np.isclose(LAMBDA_U, 0.3)
assert np.isclose(LAMBDA_B, 0.6)
assert np.isclose(LAMBDA_T, 0.1)

print("Statistical models loaded.")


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


# ==========================================
# 5. Load trained neural models
# ==========================================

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

    print("Loaded:", filename)

    return model


model_b = load_neural_model(
    "model_b_random.pt"
)

model_c = load_neural_model(
    "model_c_word2vec.pt"
)


# ==========================================
# 6. Input tokenization and normalization
# ==========================================

# The training corpus was already tokenized
# using Universal Dependencies conventions.
#
# For interactive raw text, we use a lightweight
# tokenizer that approximates those conventions.

TOKEN_PATTERN = re.compile(
    r"https?://[^\s]+"
    r"|www\.[^\s]+"
    r"|[+-]?\d+(?:[.,]\d+)*"
    r"|[^\W\d_]+(?:'[^\W\d_]+)*"
    r"|[^\w\s]"
    r"|[\w]+",
    flags=re.UNICODE | re.IGNORECASE
)


def normalize_token(token):

    token = unicodedata.normalize(
        "NFC",
        token
    ).strip()

    if re.match(
        r"^(https?://|www\.)",
        token,
        flags=re.IGNORECASE
    ):

        return "<URL>"

    if re.fullmatch(
        r"[+-]?\d+(?:[.,]\d+)*",
        token
    ):

        return "<NUM>"

    return token.lower()


def tokenize_input(text):

    text = unicodedata.normalize(
        "NFC",
        text
    )

    text = text.replace("’", "'")
    text = text.replace("‘", "'")

    raw_tokens = TOKEN_PATTERN.findall(
        text
    )

    tokens = []

    for token in raw_tokens:

        lower_token = token.lower()

        # Examples:
        # don't -> do + n't
        # can't -> ca + n't
        # won't -> wo + n't

        if (
            lower_token.endswith("n't")
            and len(token) > 3
        ):

            tokens.append(token[:-3])
            tokens.append("n't")

        else:

            contraction_found = False

            for suffix in [
                "'re",
                "'ve",
                "'ll",
                "'d",
                "'m",
                "'s"
            ]:

                if (
                    lower_token.endswith(suffix)
                    and len(token) > len(suffix)
                ):

                    tokens.append(
                        token[:-len(suffix)]
                    )

                    tokens.append(suffix)

                    contraction_found = True

                    break

            if not contraction_found:

                tokens.append(token)

    normalized_tokens = [
        normalize_token(token)
        for token in tokens
    ]

    return normalized_tokens


# ==========================================
# 7. Encode input and extract context
# ==========================================

def prepare_input(text):

    tokens = tokenize_input(text)

    token_ids = [
        token_to_id.get(token, UNK_ID)
        for token in tokens
    ]

    encoded_tokens = [
        id_to_token[token_id]
        for token_id in token_ids
    ]

    unknown_words = [
        token
        for token, token_id in zip(
            tokens,
            token_ids
        )
        if token_id == UNK_ID
    ]

    # Two BOS tokens allow prediction
    # even when the input has fewer
    # than two words.

    padded_ids = [
        BOS_ID,
        BOS_ID
    ] + token_ids

    context_ids = padded_ids[-CONTEXT_SIZE:]

    context_tokens = [
        id_to_token[token_id]
        for token_id in context_ids
    ]

    return {
        "input": text,
        "normalized_tokens": tokens,
        "token_ids": token_ids,
        "encoded_tokens": encoded_tokens,
        "unknown_words": unknown_words,
        "context_ids": context_ids,
        "context_tokens": context_tokens
    }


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


def conditional_distribution(
    counts,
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

    for token_id, count in counts.items():

        class_id = token_id_to_class[
            token_id
        ]

        probabilities[class_id] = (
            count + alpha
        ) / denominator

    return probabilities


def statistical_distributions(context_ids):

    first, second = context_ids

    bigram_probs = conditional_distribution(
        bigram_counts.get(second, {}),
        bigram_totals.get(second, 0),
        ALPHA_B
    )

    trigram_probs = conditional_distribution(
        trigram_counts.get(
            (first, second), {}
        ),
        trigram_totals.get(
            (first, second), 0
        ),
        ALPHA_T
    )

    interpolated_probs = (
        LAMBDA_U * unigram_vector
        + LAMBDA_B * bigram_probs
        + LAMBDA_T * trigram_probs
    )

    distributions = {
        "A_Unigram": unigram_vector,
        "A1_Bigram": bigram_probs,
        "A2_Trigram": trigram_probs,
        "A3_Interpolation": interpolated_probs
    }

    for probabilities in distributions.values():

        assert np.isclose(
            probabilities.sum(),
            1.0,
            atol=1e-6
        )

    return distributions


# ==========================================
# 9. Neural prediction
# ==========================================

@torch.no_grad()
def neural_distribution(model, context_ids):

    X = torch.tensor(
        [context_ids],
        dtype=torch.long,
        device=DEVICE
    )

    logits = model(X)[0]

    probabilities = F.softmax(
        logits,
        dim=0
    )

    ranking = torch.argsort(
        logits,
        descending=True,
        stable=True
    )

    probabilities = (
        probabilities.cpu().numpy()
        .astype(np.float64)
    )

    ranking = ranking.cpu().numpy()

    assert np.isclose(
        probabilities.sum(),
        1.0,
        atol=1e-6
    )

    return probabilities, ranking


# ==========================================
# 10. Ranking helper functions
# ==========================================

def get_ranking(probabilities):

    return np.argsort(
        -probabilities,
        kind="stable"
    )


def format_predictions(
    ranking,
    scores,
    top_k=TOP_K,
    score_type="probability"
):

    predictions = []

    for rank, class_id in enumerate(
        ranking[:top_k],
        start=1
    ):

        class_id = int(class_id)

        token_id = prediction_ids[
            class_id
        ]

        predictions.append({
            "rank": rank,
            "token": id_to_token[token_id],
            "token_id": token_id,
            "score": float(scores[class_id]),
            "score_type": score_type
        })

    return predictions


# ==========================================
# 11. Statistical reranking
# ==========================================

def rerank_predictions(
    neural_probs,
    neural_ranking,
    statistical_probs
):

    candidate_classes = neural_ranking[
        :CANDIDATE_K
    ]

    candidate_neural_scores = neural_probs[
        candidate_classes
    ]

    candidate_statistical_scores = (
        statistical_probs[candidate_classes]
    )

    combined_scores = (
        NEURAL_WEIGHT
        * candidate_neural_scores
        +
        NGRAM_WEIGHT
        * candidate_statistical_scores
    )

    order = np.lexsort(
        (
            candidate_classes,
            -combined_scores
        )
    )

    reranked_candidates = (
        candidate_classes[order]
    )

    # Keep the remaining vocabulary ranking
    # unchanged, exactly as in evaluation.

    full_ranking = np.concatenate([
        reranked_candidates,
        neural_ranking[CANDIDATE_K:]
    ])

    score_vector = np.zeros(
        OUTPUT_SIZE,
        dtype=np.float64
    )

    score_vector[candidate_classes] = (
        combined_scores
    )

    assert set(
        full_ranking[:CANDIDATE_K]
    ) == set(candidate_classes)

    return full_ranking, score_vector


# ==========================================
# 12. Optional expected target evaluation
# ==========================================

def prepare_expected_target(expected_text):

    expected_text = expected_text.strip()

    if not expected_text:

        return None

    if expected_text.upper() == "<EOS>":

        return {
            "original_target": expected_text,
            "normalized_target": "<EOS>",
            "encoded_target": "<EOS>",
            "target_id": EOS_ID,
            "target_class": token_id_to_class[EOS_ID],
            "is_unknown": False
        }

    tokens = tokenize_input(expected_text)

    if len(tokens) != 1:

        raise ValueError(
            "Enter exactly one target token. "
            "A contraction may contain two tokens."
        )

    token = tokens[0]

    target_id = token_to_id.get(
        token,
        UNK_ID
    )

    return {
        "original_target": expected_text,
        "normalized_target": token,
        "encoded_target": id_to_token[target_id],
        "target_id": target_id,
        "target_class": token_id_to_class[target_id],
        "is_unknown": target_id == UNK_ID
    }


def evaluate_expected_target(
    ranking,
    scores,
    target_info,
    probabilistic=True
):

    if target_info is None:

        return None

    target_class = target_info[
        "target_class"
    ]

    rank = int(
        np.where(
            ranking == target_class
        )[0][0]
    ) + 1

    result = {
        "target_rank": rank,
        "top1_correct": rank == 1,
        "top5_correct": rank <= 5,
        "top10_correct": rank <= 10,
        "reciprocal_rank": 1.0 / rank
    }

    if probabilistic:

        result["target_probability"] = float(
            scores[target_class]
        )

    else:

        # The reranking score is not
        # a normalized language-model probability.

        result["target_reranking_score"] = (
            float(scores[target_class])
            if rank <= CANDIDATE_K
            else None
        )

    return result


# ==========================================
# 13. Predict using all models
# ==========================================

def predict_all_models(
    text,
    expected_target=None
):

    input_info = prepare_input(text)

    context_ids = input_info[
        "context_ids"
    ]

    distributions = statistical_distributions(
        context_ids
    )

    all_results = {}

    # Statistical models

    for model_name, probabilities in (
        distributions.items()
    ):

        ranking = get_ranking(
            probabilities
        )

        all_results[model_name] = {
            "predictions": format_predictions(
                ranking,
                probabilities
            ),
            "expected_target_result":
                evaluate_expected_target(
                    ranking,
                    probabilities,
                    expected_target
                )
        }

    # Model B

    b_probs, b_ranking = neural_distribution(
        model_b,
        context_ids
    )

    all_results["B_Random"] = {
        "predictions": format_predictions(
            b_ranking,
            b_probs
        ),
        "expected_target_result":
            evaluate_expected_target(
                b_ranking,
                b_probs,
                expected_target
            )
    }

    # Model C

    c_probs, c_ranking = neural_distribution(
        model_c,
        context_ids
    )

    all_results["C_Word2Vec"] = {
        "predictions": format_predictions(
            c_ranking,
            c_probs
        ),
        "expected_target_result":
            evaluate_expected_target(
                c_ranking,
                c_probs,
                expected_target
            )
    }

    # Model C + reranking

    reranked_ranking, reranked_scores = (
        rerank_predictions(
            c_probs,
            c_ranking,
            distributions["A3_Interpolation"]
        )
    )

    all_results["C_With_Reranking"] = {
        "predictions": format_predictions(
            reranked_ranking,
            reranked_scores,
            score_type="reranking_score"
        ),
        "expected_target_result":
            evaluate_expected_target(
                reranked_ranking,
                reranked_scores,
                expected_target,
                probabilistic=False
            )
    }

    # Determine whether the context
    # appeared in training.

    context_tuple = tuple(context_ids)

    context_seen = (
        context_tuple in trigram_counts
    )

    context_count = trigram_totals.get(
        context_tuple,
        0
    )

    generalization_category = None

    if expected_target is not None:

        target_id = expected_target[
            "target_id"
        ]

        if target_id in trigram_counts.get(
            context_tuple,
            {}
        ):

            generalization_category = (
                "Seen trigram"
            )

        elif context_seen:

            generalization_category = (
                "Seen context, unseen trigram"
            )

        else:

            generalization_category = (
                "Unseen context"
            )

    return {
        "timestamp": datetime.now().isoformat(
            timespec="seconds"
        ),
        **input_info,
        "context_seen_in_training": context_seen,
        "context_training_count": int(
            context_count
        ),
        "generalization_category":
            generalization_category,
        "expected_target": expected_target,
        "models": all_results
    }


# ==========================================
# 14. Display prediction results
# ==========================================

DISPLAY_NAMES = {
    "A_Unigram": "A - Unigram",
    "A1_Bigram": "A1 - Bigram",
    "A2_Trigram": "A2 - Trigram",
    "A3_Interpolation": "A3 - Interpolation",
    "B_Random": "B - Random embeddings",
    "C_Word2Vec": "C - Word2Vec",
    "C_With_Reranking": "C + Reranking"
}


def display_results(result):

    print("\n" + "=" * 70)

    print("INPUT PROCESSING")

    print("=" * 70)

    print("Original input:",
          result["input"])

    print("Normalized tokens:",
          result["normalized_tokens"])

    print("Token IDs:",
          result["token_ids"])

    print("Encoded tokens:",
          result["encoded_tokens"])

    print("Unknown words:",
          result["unknown_words"])

    print("Actual model context:",
          result["context_tokens"])

    print("Context IDs:",
          result["context_ids"])

    print(
        "Context seen during training:",
        result["context_seen_in_training"]
    )

    print(
        "Context training count:",
        result["context_training_count"]
    )

    if result["expected_target"] is not None:

        target = result["expected_target"]

        print(
            "Expected target:",
            target["original_target"]
        )

        print(
            "Encoded target:",
            target["encoded_target"]
        )

        print(
            "Generalization category:",
            result["generalization_category"]
        )

        if target["is_unknown"]:

            print(
                "WARNING: Expected word is outside "
                "the vocabulary. Its rank refers "
                "to <UNK>, not the actual word."
            )

    print("\n" + "=" * 70)

    print("TOP-5 NEXT-WORD PREDICTIONS")

    print("=" * 70)

    for model_name, model_result in (
        result["models"].items()
    ):

        print(
            "\n" + DISPLAY_NAMES[model_name]
        )

        print("-" * 50)

        for prediction in (
            model_result["predictions"]
        ):

            rank = prediction["rank"]

            token = prediction["token"]

            score = prediction["score"]

            if (
                prediction["score_type"]
                == "probability"
            ):

                print(
                    f"{rank}. {token:<20}"
                    f"{score * 100:>10.4f}%"
                )

            else:

                print(
                    f"{rank}. {token:<20}"
                    f"Score: {score:.8f}"
                )

        target_result = model_result[
            "expected_target_result"
        ]

        if target_result is not None:

            print(
                "Expected target rank:",
                target_result["target_rank"]
            )

            print(
                "Top-5 hit:",
                target_result["top5_correct"]
            )

            if "target_probability" in target_result:

                print(
                    "Expected target probability:",
                    f"{target_result['target_probability'] * 100:.6f}%"
                )

    # Compact comparison table

    comparison_rows = []

    for model_name, model_result in (
        result["models"].items()
    ):

        predictions = model_result[
            "predictions"
        ]

        row = {
            "Model": DISPLAY_NAMES[model_name],
            "Top-1": predictions[0]["token"],
            "Top-5": ", ".join([
                item["token"]
                for item in predictions
            ])
        }

        target_result = model_result[
            "expected_target_result"
        ]

        if target_result is not None:

            row["Target rank"] = target_result[
                "target_rank"
            ]

        comparison_rows.append(row)

    comparison_df = pd.DataFrame(
        comparison_rows
    )

    print("\n========== MODEL COMPARISON ==========")

    print(
        comparison_df.to_string(
            index=False
        )
    )


# ==========================================
# 15. Save demonstration results
# ==========================================

JSON_PATH = (
    RESULTS_DIR / "18_custom_predictions.json"
)

CSV_PATH = (
    RESULTS_DIR / "18_custom_predictions.csv"
)

SUMMARY_PATH = (
    RESULTS_DIR / "18_custom_prediction_summary.csv"
)


def load_existing_demonstrations():

    if JSON_PATH.exists():

        demonstrations = load_json(
            JSON_PATH
        )

        assert isinstance(
            demonstrations,
            list
        )

        return demonstrations

    return []


demonstrations = load_existing_demonstrations()


def save_demonstrations():

    with open(
        JSON_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            demonstrations,
            f,
            indent=2,
            ensure_ascii=False
        )

    detailed_rows = []
    summary_rows = []

    for example in demonstrations:

        example_number = example[
            "example_number"
        ]

        expected_target = example[
            "expected_target"
        ]

        expected_word = (
            expected_target["original_target"]
            if expected_target is not None
            else ""
        )

        encoded_target = (
            expected_target["encoded_target"]
            if expected_target is not None
            else ""
        )

        for model_name, model_result in (
            example["models"].items()
        ):

            predictions = model_result[
                "predictions"
            ]

            target_result = model_result[
                "expected_target_result"
            ]

            base_row = {
                "Example": example_number,
                "Input": example["input"],
                "Model context": " ".join(
                    example["context_tokens"]
                ),
                "Unknown words": ", ".join(
                    example["unknown_words"]
                ),
                "Context seen":
                    example["context_seen_in_training"],
                "Generalization category":
                    example["generalization_category"],
                "Expected target": expected_word,
                "Encoded target": encoded_target,
                "Model": model_name
            }

            if target_result is not None:

                base_row["Expected target rank"] = (
                    target_result["target_rank"]
                )

                base_row["Expected target probability"] = (
                    target_result.get(
                        "target_probability"
                    )
                )

                base_row["Expected target reranking score"] = (
                    target_result.get(
                        "target_reranking_score"
                    )
                )

                base_row["Top-1 hit"] = (
                    target_result["top1_correct"]
                )

                base_row["Top-5 hit"] = (
                    target_result["top5_correct"]
                )

            summary_rows.append({
                **base_row,
                "Top-1 prediction":
                    predictions[0]["token"],
                "Top-5 predictions": ", ".join([
                    item["token"]
                    for item in predictions
                ])
            })

            for prediction in predictions:

                detailed_rows.append({
                    **base_row,
                    "Rank": prediction["rank"],
                    "Predicted token":
                        prediction["token"],
                    "Score": prediction["score"],
                    "Score type":
                        prediction["score_type"]
                })

    pd.DataFrame(
        detailed_rows
    ).to_csv(
        CSV_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(
        summary_rows
    ).to_csv(
        SUMMARY_PATH,
        index=False,
        encoding="utf-8-sig"
    )


# ==========================================
# 16. Interactive prediction interface
# ==========================================

def main():

    print("\n" + "=" * 70)

    print("NEXT WORD PREDICTION SYSTEM")

    print("=" * 70)

    print("Enter your own incomplete sentence.")

    print(
        "Optionally provide your intended "
        "next word."
    )

    print("Type /exit to stop.")
    print("Type /count to check saved examples.")
    print("Type /bos to predict a sentence-opening word.")

    print(
        "\nPreviously saved demonstrations:",
        len(demonstrations)
    )

    print(
        "Required demonstrations: at least 5"
    )

    while True:

        try:

            print("\n" + "-" * 70)

            user_input = input(
                "Enter your sentence: "
            ).strip()

            if user_input.lower() == "/exit":

                break

            if user_input.lower() == "/count":

                print(
                    "Saved demonstrations:",
                    len(demonstrations)
                )

                continue

            if user_input.lower() == "/bos":

                user_input = ""

            elif not user_input:

                print(
                    "Please enter a sentence."
                )

                continue

            while True:

                expected_text = input(
                    "Expected next word "
                    "(press Enter to skip): "
                ).strip()

                try:

                    expected_target = (
                        prepare_expected_target(
                            expected_text
                        )
                    )

                    break

                except ValueError as error:

                    print(error)

            result = predict_all_models(
                user_input,
                expected_target
            )

            display_results(result)

            save_choice = input(
                "\nSave this demonstration? "
                "[Y/n]: "
            ).strip().lower()

            if save_choice in ["", "y", "yes"]:

                result["example_number"] = (
                    len(demonstrations) + 1
                )

                demonstrations.append(result)

                save_demonstrations()

                print(
                    "\nDemonstration saved:",
                    result["example_number"]
                )

                print(
                    "Total saved:",
                    len(demonstrations)
                )

                if len(demonstrations) >= 5:

                    print(
                        "Minimum demonstration "
                        "requirement satisfied."
                    )

            else:

                print(
                    "Demonstration not saved."
                )

        except (KeyboardInterrupt, EOFError):

            print("\nExiting prediction system.")

            break

    print("\n========== SESSION SUMMARY ==========")

    print(
        "Total saved demonstrations:",
        len(demonstrations)
    )

    print("Models retrained: No")
    print("Hyperparameters changed: No")
    print("Test dataset accessed: No")

    if len(demonstrations) < 5:

        print(
            "Additional demonstrations needed:",
            5 - len(demonstrations)
        )

    else:

        print(
            "Five-example requirement satisfied."
        )

    print("\nSaved files:")

    for path in [
        JSON_PATH,
        CSV_PATH,
        SUMMARY_PATH
    ]:

        if path.exists():

            print(path)

    print("\nPrediction session completed.")


if __name__ == "__main__":

    main()
