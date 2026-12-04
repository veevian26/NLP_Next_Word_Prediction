
from pathlib import Path
from collections import Counter
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. Paths and configuration
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "preprocessed"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "C_Word2Vec"
RERANKED = "C_With_Reranking"
SEED = 42

RARE_WORD_MAX_FREQUENCY = 5

SPECIAL_TOKENS = {
    "<PAD>",
    "<UNK>",
    "<BOS>",
    "<EOS>",
    "<NUM>",
    "<URL>"
}

np.random.seed(SEED)

print("Error analysis: Model C")
print("Evaluation split: test")
print("No additional inference or training.")


def load_json(path):

    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ==========================================
# 2. Load existing evaluation results
# ==========================================

events = pd.read_csv(
    RESULTS_DIR / "16_test_event_predictions.csv",
    encoding="utf-8-sig",
    keep_default_na=False
)

train_records = load_json(
    DATA_DIR / "train.json"
)

test_records = load_json(
    DATA_DIR / "test.json"
)

vocab = load_json(
    DATA_DIR / "vocab.json"
)

test_encoded = load_json(
    DATA_DIR / "test_encoded.json"
)

assert len(events) == 26957

assert events["Event index"].is_unique

assert len(test_records) == 2065

assert len(test_encoded) == 2065

print("\nTest prediction events:", len(events))


# ==========================================
# 3. Define column names
# ==========================================

PRED_COL = f"{MODEL}_prediction"
RANK_COL = f"{MODEL}_rank"
PROB_COL = f"{MODEL}_true_probability"
LOSS_COL = f"{MODEL}_cross_entropy"

TOP5_COL = f"{MODEL}_top5_tokens"
TOP5_SCORE_COL = f"{MODEL}_top5_scores"

RERANK_PRED_COL = f"{RERANKED}_prediction"
RERANK_RANK_COL = f"{RERANKED}_rank"

required_columns = [
    "Event index",
    "Sentence ID",
    "Target position",
    "Context word 1",
    "Context word 2",
    "True token",
    "Category",
    PRED_COL,
    RANK_COL,
    PROB_COL,
    LOSS_COL,
    TOP5_COL,
    TOP5_SCORE_COL,
    RERANK_PRED_COL,
    RERANK_RANK_COL
]

for column in required_columns:

    assert column in events.columns, (
        f"Missing column: {column}"
    )


# ==========================================
# 4. Training token frequencies
# ==========================================

training_counts = Counter()

for record in train_records:

    training_counts.update(
        record["tokens"]
    )

assert sum(training_counts.values()) == 200852

events["Target training frequency"] = (
    events["True token"]
    .map(training_counts)
    .fillna(0)
    .astype(int)
)

events["Prediction training frequency"] = (
    events[PRED_COL]
    .map(training_counts)
    .fillna(0)
    .astype(int)
)

print("Training tokens:", sum(
    training_counts.values()
))


# ==========================================
# 5. Reconstruct original sentence context
# ==========================================

sentence_lookup = {
    record["sent_id"]: record["tokens"]
    for record in test_records
}

encoded_lookup = {
    record["sent_id"]: record["token_ids"]
    for record in test_encoded
}

id_to_token = {
    int(k): v
    for k, v in vocab["id_to_token"].items()
}

original_sentences = []
full_prefixes = []
original_targets = []
encoded_targets = []

for _, row in events.iterrows():

    sentence_id = row["Sentence ID"]

    position = int(
        row["Target position"]
    )

    tokens = sentence_lookup[
        sentence_id
    ]

    encoded_ids = encoded_lookup[
        sentence_id
    ]

    assert len(encoded_ids) == len(tokens) + 2

    assert 0 <= position <= len(tokens)

    original_target = (
        tokens[position]
        if position < len(tokens)
        else "<EOS>"
    )

    encoded_target = id_to_token[
        encoded_ids[position + 1]
    ]

    assert encoded_target == row["True token"]

    full_prefix = " ".join(
        tokens[:position]
    )

    original_sentences.append(
        " ".join(tokens)
    )

    full_prefixes.append(
        full_prefix if full_prefix else "<BOS>"
    )

    original_targets.append(
        original_target
    )

    encoded_targets.append(
        encoded_target
    )

events["Original sentence"] = (
    original_sentences
)

events["Full preceding context"] = (
    full_prefixes
)

events["Original target"] = (
    original_targets
)

events["Encoded target"] = (
    encoded_targets
)

events["Model input"] = (
    events["Context word 1"]
    + " "
    + events["Context word 2"]
)

print("Sentence reconstruction verified.")


# ==========================================
# 6. Identify prediction errors
# ==========================================

events["Model C correct"] = (
    events[RANK_COL] == 1
)

events["Reranking correct"] = (
    events[RERANK_RANK_COL] == 1
)

events["Corrected by reranking"] = (
    ~events["Model C correct"]
    & events["Reranking correct"]
)

events["Degraded by reranking"] = (
    events["Model C correct"]
    & ~events["Reranking correct"]
)

events["Rank improved"] = (
    events[RERANK_RANK_COL]
    < events[RANK_COL]
)

events["Rank worsened"] = (
    events[RERANK_RANK_COL]
    > events[RANK_COL]
)

errors = events[
    ~events["Model C correct"]
].copy()

total_events = len(events)
total_errors = len(errors)

assert events[
    "Corrected by reranking"
].sum() == 696

assert events[
    "Degraded by reranking"
].sum() == 587

print("\n========== OVERALL ERRORS ==========")

print("Total events:", total_events)

print("Correct predictions:",
      total_events - total_errors)

print("Incorrect predictions:", total_errors)

print(
    "Top-1 error rate:",
    f"{total_errors / total_events * 100:.4f}%"
)


# ==========================================
# 7. Error rates by generalization category
# ==========================================

category_results = []

for category, group in events.groupby(
    "Category",
    sort=False
):

    n = len(group)

    error_count = int(
        (~group["Model C correct"]).sum()
    )

    category_results.append({
        "Category": category,
        "Events": n,
        "Model C errors": error_count,
        "Model C error rate (%)":
            error_count / n * 100,
        "Model C Top-1 (%)":
            group["Model C correct"].mean() * 100,
        "Reranked Top-1 (%)":
            group["Reranking correct"].mean() * 100,
        "Mean true probability":
            group[PROB_COL].mean(),
        "Median true rank":
            group[RANK_COL].median()
    })

category_df = pd.DataFrame(
    category_results
)

category_df.to_csv(
    RESULTS_DIR / "17_errors_by_generalization.csv",
    index=False
)

print("\n========== ERRORS BY GENERALIZATION ==========")

print(
    category_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ==========================================
# 8. Error rates by training frequency
# ==========================================

def frequency_group(row):

    token = row["True token"]

    frequency = row[
        "Target training frequency"
    ]

    if token == "<UNK>":
        return "UNK"

    if token in SPECIAL_TOKENS:
        return "Other special tokens"

    if frequency <= 5:
        return "Rare (2-5)"

    if frequency <= 20:
        return "Low (6-20)"

    if frequency <= 100:
        return "Medium (21-100)"

    return "Frequent (101+)"


events["Frequency group"] = events.apply(
    frequency_group,
    axis=1
)

frequency_order = [
    "Rare (2-5)",
    "Low (6-20)",
    "Medium (21-100)",
    "Frequent (101+)",
    "UNK",
    "Other special tokens"
]

frequency_results = []

for group_name in frequency_order:

    group = events[
        events["Frequency group"] == group_name
    ]

    if len(group) == 0:
        continue

    error_count = int(
        (~group["Model C correct"]).sum()
    )

    frequency_results.append({
        "Frequency group": group_name,
        "Events": len(group),
        "Errors": error_count,
        "Error rate (%)":
            error_count / len(group) * 100,
        "Top-1 accuracy (%)":
            group["Model C correct"].mean() * 100,
        "Top-5 accuracy (%)":
            (group[RANK_COL] <= 5).mean() * 100,
        "Mean true probability":
            group[PROB_COL].mean(),
        "Median true rank":
            group[RANK_COL].median()
    })

frequency_df = pd.DataFrame(
    frequency_results
)

frequency_df.to_csv(
    RESULTS_DIR / "17_errors_by_frequency.csv",
    index=False
)

print("\n========== ERRORS BY FREQUENCY ==========")

print(
    frequency_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ==========================================
# 9. Analyze target rank distribution
# ==========================================

rank_groups = [
    ("Rank 1", 1, 1),
    ("Ranks 2-5", 2, 5),
    ("Ranks 6-10", 6, 10),
    ("Ranks 11-50", 11, 50),
    ("Ranks 51-100", 51, 100),
    ("Ranks 101+", 101, 8554)
]

rank_results = []

for label, lower, upper in rank_groups:

    count = int(
        events[RANK_COL].between(
            lower,
            upper
        ).sum()
    )

    rank_results.append({
        "Rank group": label,
        "Events": count,
        "Ratio (%)":
            count / total_events * 100
    })

rank_df = pd.DataFrame(rank_results)

assert rank_df["Events"].sum() == total_events

rank_df.to_csv(
    RESULTS_DIR / "17_rank_distribution.csv",
    index=False
)

print("\n========== TARGET RANK DISTRIBUTION ==========")

print(
    rank_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ==========================================
# 10. Prepare representative error candidates
# ==========================================

# Avoid special tokens and punctuation
# in qualitative examples so that the
# selected cases are easier to interpret.

def is_lexical_word(token):

    return (
        token not in SPECIAL_TOKENS
        and any(
            character.isalpha()
            for character in token
        )
    )


lexical_events = events[
    events["True token"].apply(
        is_lexical_word
    )
    &
    events[PRED_COL].apply(
        is_lexical_word
    )
].copy()

lexical_errors = lexical_events[
    ~lexical_events["Model C correct"]
].copy()

selected_examples = []
selected_indices = set()
selected_sentences = set()


# ==========================================
# 11. Representative example selection
# ==========================================

def select_examples(
    candidates,
    category,
    number,
    possible_reason,
    sort_columns,
    ascending
):

    candidates = candidates.sort_values(
        by=sort_columns + ["Event index"],
        ascending=ascending + [True]
    )

    selected_count = 0

    for _, row in candidates.iterrows():

        event_index = int(
            row["Event index"]
        )

        sentence_id = row["Sentence ID"]

        if event_index in selected_indices:
            continue

        if sentence_id in selected_sentences:
            continue

        selected_indices.add(event_index)
        selected_sentences.add(sentence_id)

        example = row.to_dict()

        example["Error analysis category"] = (
            category
        )

        example["Possible reason"] = (
            possible_reason
        )

        example["Manual interpretation"] = ""

        selected_examples.append(example)

        selected_count += 1

        if selected_count == number:
            break

    print(
        f"{category}: "
        f"{selected_count}/{number} selected"
    )


print("\n========== SELECTING EXAMPLES ==========")


# ------------------------------------------
# Category 1: Rare target words
# ------------------------------------------

rare_errors = lexical_errors[
    lexical_errors[
        "Target training frequency"
    ].between(
        2,
        RARE_WORD_MAX_FREQUENCY
    )
]

select_examples(
    candidates=rare_errors,
    category="Rare target word",
    number=2,
    possible_reason=(
        "The target occurs infrequently in training. "
        "Limited observations may lead to a weak "
        "representation or low predicted probability."
    ),
    sort_columns=[
        "Target training frequency",
        PROB_COL
    ],
    ascending=[True, True]
)


# ------------------------------------------
# Category 2: Entirely unseen contexts
# ------------------------------------------

unseen_context_errors = lexical_errors[
    (
        lexical_errors["Category"]
        == "Unseen context"
    )
    &
    (
        lexical_errors[
            "Target training frequency"
        ] > RARE_WORD_MAX_FREQUENCY
    )
]

select_examples(
    candidates=unseen_context_errors,
    category="Unseen context",
    number=2,
    possible_reason=(
        "The two-token input context was not observed "
        "during training. The model must generalize "
        "from learned representations rather than "
        "previously observed context combinations."
    ),
    sort_columns=[PROB_COL],
    ascending=[True]
)


# ------------------------------------------
# Category 3: Seen context, unseen trigram
# ------------------------------------------

unseen_trigram_errors = lexical_errors[
    (
        lexical_errors["Category"]
        == "Seen context, unseen trigram"
    )
    &
    (
        lexical_errors[
            "Target training frequency"
        ] > RARE_WORD_MAX_FREQUENCY
    )
]

select_examples(
    candidates=unseen_trigram_errors,
    category="Seen context, unseen trigram",
    number=2,
    possible_reason=(
        "The input context was observed during training, "
        "but its combination with the correct target "
        "was not. Previously learned continuations "
        "may receive higher probabilities."
    ),
    sort_columns=[PROB_COL],
    ascending=[True]
)


# ------------------------------------------
# Category 4: Potential ambiguity
# ------------------------------------------

# A true target ranked 2-5 indicates a
# near-miss. It does not automatically
# establish semantic or grammatical ambiguity.
# Manual inspection is required.

ambiguous_candidates = lexical_errors[
    lexical_errors[RANK_COL].between(2, 5)
    &
    (
        lexical_errors[
            "Target training frequency"
        ] > RARE_WORD_MAX_FREQUENCY
    )
    &
    (
        lexical_errors[
            "Target position"
        ] >= 3
    )
]

select_examples(
    candidates=ambiguous_candidates,
    category="Potential ambiguity / near-miss",
    number=2,
    possible_reason=(
        "The correct target is among the Top-5 "
        "predictions. The two-token context may "
        "permit multiple continuations. Inspect "
        "the complete sentence to determine whether "
        "the predicted alternative is plausible."
    ),
    sort_columns=[RANK_COL, PROB_COL],
    ascending=[True, False]
)


# ------------------------------------------
# Category 5: Corrected by reranking
# ------------------------------------------

corrected_candidates = lexical_events[
    lexical_events["Corrected by reranking"]
]

select_examples(
    candidates=corrected_candidates,
    category="Corrected by reranking",
    number=1,
    possible_reason=(
        "The correct target was already present "
        "among the neural candidates. Combining "
        "neural and statistical probabilities "
        "moved it to the first position."
    ),
    sort_columns=[RANK_COL],
    ascending=[False]
)


# ------------------------------------------
# Category 6: Degraded by reranking
# ------------------------------------------

degraded_candidates = lexical_events[
    lexical_events["Degraded by reranking"]
]

select_examples(
    candidates=degraded_candidates,
    category="Degraded by reranking",
    number=1,
    possible_reason=(
        "Model C initially ranked the correct "
        "target first. Statistical probability "
        "fusion promoted a different candidate, "
        "causing an incorrect Top-1 prediction."
    ),
    sort_columns=[RERANK_RANK_COL],
    ascending=[False]
)


# ==========================================
# 12. Format selected examples
# ==========================================

examples_df = pd.DataFrame(
    selected_examples
)

assert examples_df["Event index"].is_unique

examples_df.insert(
    0,
    "Example",
    range(1, len(examples_df) + 1)
)

output_columns = [
    "Example",
    "Error analysis category",
    "Event index",
    "Sentence ID",
    "Genre",
    "Original sentence",
    "Full preceding context",
    "Model input",
    "Original target",
    "True token",
    "Target training frequency",
    PRED_COL,
    "Prediction training frequency",
    PROB_COL,
    LOSS_COL,
    RANK_COL,
    TOP5_COL,
    TOP5_SCORE_COL,
    RERANK_PRED_COL,
    RERANK_RANK_COL,
    "Category",
    "Possible reason",
    "Manual interpretation"
]

examples_df = examples_df[
    output_columns
]

examples_df.to_csv(
    RESULTS_DIR / "17_error_examples.csv",
    index=False,
    encoding="utf-8-sig"
)

if len(examples_df) != 10:

    print(
        "WARNING: Only",
        len(examples_df),
        "examples could be selected."
    )


# ==========================================
# 13. Print detailed examples
# ==========================================

print("\n========== REPRESENTATIVE ERROR EXAMPLES ==========")

for _, row in examples_df.iterrows():

    top5_tokens = json.loads(
        row[TOP5_COL]
    )

    top5_scores = json.loads(
        row[TOP5_SCORE_COL]
    )

    print("\n" + "=" * 65)

    print(
        f"Example {row['Example']}: "
        f"{row['Error analysis category']}"
    )

    print("Genre:", row["Genre"])

    print(
        "Original sentence:",
        row["Original sentence"]
    )

    print(
        "Full preceding context:",
        row["Full preceding context"]
    )

    print(
        "Model input:",
        row["Model input"]
    )

    print(
        "Correct target:",
        row["True token"]
    )

    print(
        "Target training frequency:",
        row["Target training frequency"]
    )

    print(
        "Model C prediction:",
        row[PRED_COL]
    )

    print(
        "Prediction training frequency:",
        row["Prediction training frequency"]
    )

    print(
        "Correct target probability:",
        f"{row[PROB_COL]:.8f}"
    )

    print(
        "Correct target rank:",
        row[RANK_COL]
    )

    print(
        "Generalization category:",
        row["Category"]
    )

    print("\nTop-5 predictions:")

    for rank, (token, probability) in enumerate(
        zip(top5_tokens, top5_scores),
        start=1
    ):

        print(
            f"  {rank}. {token}: "
            f"{probability:.8f}"
        )

    print(
        "\nReranked prediction:",
        row[RERANK_PRED_COL]
    )

    print(
        "Reranked target rank:",
        row[RERANK_RANK_COL]
    )

    print(
        "Possible reason:",
        row["Possible reason"]
    )


# ==========================================
# 14. Save readable error analysis report
# ==========================================

report_path = (
    RESULTS_DIR / "17_error_analysis_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:

    f.write("NEXT WORD PREDICTION\n")
    f.write("REPRESENTATIVE ERROR ANALYSIS\n")
    f.write("=" * 65 + "\n\n")

    f.write(
        f"Total test events: {total_events}\n"
    )

    f.write(
        f"Total Model C errors: {total_errors}\n"
    )

    f.write(
        f"Selected examples: {len(examples_df)}\n\n"
    )

    for _, row in examples_df.iterrows():

        f.write("=" * 65 + "\n")

        f.write(
            f"Example {row['Example']}: "
            f"{row['Error analysis category']}\n"
        )

        for column in output_columns:

            if column == "Example":
                continue

            f.write(
                f"{column}: {row[column]}\n"
            )

        f.write("\n")

    f.write(
        "Note: Possible reasons are hypotheses "
        "requiring manual inspection. The examples "
        "are purposefully selected case studies, "
        "not a random sample of all errors.\n"
    )


# ==========================================
# 15. Plot error rates by generalization
# ==========================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

bars = ax.bar(
    category_df["Category"],
    category_df["Model C error rate (%)"]
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=3
)

ax.set_ylabel("Top-1 error rate (%)")
ax.set_title(
    "Model C Error Rate by Generalization Category"
)

ax.set_ylim(0, 110)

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
    RESULTS_DIR / "17_error_generalization.png",
    dpi=300
)

plt.close()


# ==========================================
# 16. Plot error rates by word frequency
# ==========================================

fig, ax = plt.subplots(
    figsize=(11, 6)
)

bars = ax.bar(
    frequency_df["Frequency group"],
    frequency_df["Error rate (%)"]
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=3
)

ax.set_ylabel("Top-1 error rate (%)")
ax.set_title(
    "Model C Error Rate by Target Training Frequency"
)

ax.set_ylim(0, 110)

ax.grid(
    axis="y",
    alpha=0.3
)

plt.xticks(
    rotation=20,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "17_error_frequency.png",
    dpi=300
)

plt.close()


# ==========================================
# 17. Plot target rank distribution
# ==========================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

bars = ax.bar(
    rank_df["Rank group"],
    rank_df["Ratio (%)"]
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=3
)

ax.set_ylabel("Test events (%)")
ax.set_title(
    "Distribution of Correct Target Ranks"
)

ax.grid(
    axis="y",
    alpha=0.3
)

ax.margins(y=0.15)

plt.xticks(
    rotation=15,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "17_error_rank_distribution.png",
    dpi=300
)

plt.close()


# ==========================================
# 18. Save error analysis configuration
# ==========================================

summary = {
    "evaluation_split": "test",
    "analyzed_model": MODEL,
    "total_events": total_events,
    "correct_predictions":
        total_events - total_errors,
    "incorrect_predictions": total_errors,
    "error_rate_percent":
        total_errors / total_events * 100,
    "rare_word_max_frequency":
        RARE_WORD_MAX_FREQUENCY,
    "selected_examples": len(examples_df),
    "selected_category_counts": {
        str(key): int(value)
        for key, value in
        examples_df[
            "Error analysis category"
        ].value_counts().items()
    },
    "selection_method":
        "Deterministic category-based case selection",
    "distinct_sentences_required": True,
    "special_tokens_excluded_from_examples": True,
    "manual_interpretation_required": True,
    "additional_training": False,
    "additional_test_inference": False,
    "hyperparameters_changed": False
}

with open(
    RESULTS_DIR / "17_error_analysis_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=2
    )


# ==========================================
# 19. Final summary
# ==========================================

print("\n========== ERROR ANALYSIS SUMMARY ==========")

print("Total test events:", total_events)

print("Incorrect predictions:", total_errors)

print("Selected examples:", len(examples_df))

print("Additional training: No")
print("Additional inference: No")
print("Hyperparameters changed: No")
print("Manual interpretation required: Yes")

print("\n========== SAVED FILES ==========")

for path in sorted(
    RESULTS_DIR.glob("17_*")
):

    print(path)

print("\nError analysis completed successfully.")
