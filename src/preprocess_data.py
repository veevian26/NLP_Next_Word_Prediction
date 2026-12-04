
from pathlib import Path
from collections import Counter
from conllu import parse_incr
from itertools import combinations
import unicodedata
import pandas as pd
import re
import json

# ==========================================
# 1. Paths and preprocessing configuration
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "preprocessed"
RESULTS_DIR = ROOT / "results"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "train": RAW_DIR / "en_ewt-ud-train.conllu",
    "validation": RAW_DIR / "en_ewt-ud-dev.conllu",
    "test": RAW_DIR / "en_ewt-ud-test.conllu"
}

MIN_DUPLICATE_LENGTH = 10

# Manually reviewed cross-split quotation
MANUAL_EXCLUSIONS = {
    "test": {
        tuple(
            '" ... there is no companion quite so '
            'devoted , so communicative , so loving '
            'and so mesmerizing as a rat . "'.split()
        )
    }
}

removal_log = []


# ==========================================
# 2. Identify genre
# ==========================================

def get_genre(sent_id):

    prefixes = {
        "weblog": "Weblogs",
        "email": "Emails",
        "reviews": "Reviews",
        "newsgroup": "Newsgroups",
        "answers": "Yahoo Answers"
    }

    for prefix, genre in prefixes.items():

        if sent_id.lower().startswith(prefix):
            return genre

    return "Unknown"


# ==========================================
# 3. Duplicate matching normalization
# ==========================================

def duplicate_key(tokens):

    return tuple(
        unicodedata.normalize(
            "NFC", token
        ).strip().lower()

        for token in tokens
        if token.strip()
    )


# ==========================================
# 4. Token normalization for language modeling
# ==========================================

def normalize_token(token, counts):

    token = unicodedata.normalize(
        "NFC", token
    ).strip()

    if not token:
        return None

    # Normalize URLs
    if re.match(
        r"^(https?://|www\.)",
        token,
        re.I
    ):
        counts["normalized_urls"] += 1
        return "<URL>"

    # Normalize purely numerical tokens
    if re.fullmatch(
        r"[+-]?\d+(?:[.,]\d+)*",
        token
    ):
        counts["normalized_numbers"] += 1
        return "<NUM>"

    return token.lower()


# ==========================================
# 5. Record removed sentences
# ==========================================

def log_removal(
    split, sent_id, doc_id,
    tokens, reason
):

    removal_log.append({
        "split": split,
        "sent_id": sent_id,
        "doc_id": doc_id,
        "length": len(tokens),
        "sentence": " ".join(tokens),
        "reason": reason
    })


# ==========================================
# 6. Selective preprocessing
# ==========================================

def preprocess_split(file_path, split):

    processed = []
    counts = Counter()

    seen_ids = {}
    seen_document_sequences = set()

    with open(
        file_path, encoding="utf-8"
    ) as f:

        for sentence in parse_incr(f):

            counts["original_sentences"] += 1

            sent_id = sentence.metadata.get(
                "sent_id", ""
            )

            doc_id = re.sub(
                r"-\d+$", "", sent_id
            )

            raw_tokens = [
                token["form"]
                for token in sentence
                if isinstance(token["id"], int)
            ]

            counts["original_tokens"] += len(
                raw_tokens
            )

            # ----------------------------------
            # A. Empty sentence removal
            # ----------------------------------

            sequence = duplicate_key(raw_tokens)

            if not sequence:

                counts["removed_empty"] += 1

                log_removal(
                    split, sent_id, doc_id,
                    raw_tokens, "Empty sentence"
                )

                continue

            # ----------------------------------
            # B. Duplicate sentence IDs
            # ----------------------------------

            if sent_id and sent_id in seen_ids:

                if seen_ids[sent_id] != tuple(raw_tokens):

                    raise ValueError(
                        f"Conflicting sentence ID: {sent_id}"
                    )

                counts["removed_duplicate_ids"] += 1

                log_removal(
                    split, sent_id, doc_id,
                    raw_tokens,
                    "Repeated sentence ID"
                )

                continue

            if sent_id:
                seen_ids[sent_id] = tuple(raw_tokens)

            # ----------------------------------
            # C. Long within-document repetitions
            # ----------------------------------

            document_sequence = (
                doc_id, sequence
            )

            if (
                doc_id
                and len(sequence) >= MIN_DUPLICATE_LENGTH
                and document_sequence
                in seen_document_sequences
            ):

                counts["removed_long_within_doc"] += 1

                log_removal(
                    split, sent_id, doc_id,
                    raw_tokens,
                    "Long within-document repetition"
                )

                continue

            if doc_id:
                seen_document_sequences.add(
                    document_sequence
                )

            # ----------------------------------
            # D. Manually reviewed cross-split
            #    duplicates
            # ----------------------------------

            if sequence in MANUAL_EXCLUSIONS.get(
                split, set()
            ):

                counts["removed_cross_split"] += 1

                log_removal(
                    split, sent_id, doc_id,
                    raw_tokens,
                    "Manually reviewed cross-split quotation"
                )

                continue

            # ----------------------------------
            # E. Normalize retained tokens
            # ----------------------------------

            tokens = []

            for token in raw_tokens:

                normalized = normalize_token(
                    token, counts
                )

                if normalized is not None:
                    tokens.append(normalized)

            if not tokens:

                counts["removed_empty"] += 1

                log_removal(
                    split, sent_id, doc_id,
                    raw_tokens,
                    "Empty after normalization"
                )

                continue

            # ----------------------------------
            # F. Save processed sentence
            # ----------------------------------

            processed.append({
                "sent_id": sent_id,
                "doc_id": doc_id,
                "genre": get_genre(sent_id),
                "tokens": tokens
            })

    # ======================================
    # 7. Calculate final statistics
    # ======================================

    all_tokens = [
        token
        for sentence in processed
        for token in sentence["tokens"]
    ]

    statistics = {
        "Original sentences":
            counts["original_sentences"],

        "Original tokens":
            counts["original_tokens"],

        "Removed empty sentences":
            counts["removed_empty"],

        "Removed duplicate IDs":
            counts["removed_duplicate_ids"],

        "Removed long within-document duplicates":
            counts["removed_long_within_doc"],

        "Removed cross-split duplicates":
            counts["removed_cross_split"],

        "Total removed sentences":
            counts["original_sentences"] - len(processed),

        "Normalized number occurrences":
            counts["normalized_numbers"],

        "Normalized URL occurrences":
            counts["normalized_urls"],

        "Final sentences":
            len(processed),

        "Final tokens":
            len(all_tokens),

        "Final unique tokens":
            len(set(all_tokens)),

        "Average sentence length":
            round(
                len(all_tokens) / len(processed), 2
            ) if processed else 0
    }

    return processed, statistics


# ==========================================
# 8. Process all dataset splits
# ==========================================

all_datasets = {}
all_statistics = {}

for split, file_path in FILES.items():

    print(f"\nPreprocessing {split}...")

    processed, statistics = preprocess_split(
        file_path, split
    )

    all_datasets[split] = processed
    all_statistics[split] = statistics


# ==========================================
# 9. Verify document and sentence ID overlap
# ==========================================

document_sets = {
    split: {
        s["doc_id"] for s in records
        if s["doc_id"]
    }
    for split, records in all_datasets.items()
}

id_sets = {
    split: {
        s["sent_id"] for s in records
        if s["sent_id"]
    }
    for split, records in all_datasets.items()
}

print("\n========== DOCUMENT OVERLAP VERIFICATION ==========")

for a, b in combinations(FILES.keys(), 2):

    overlap = document_sets[a] & document_sets[b]
    id_overlap = id_sets[a] & id_sets[b]

    print(f"{a} - {b}: {len(overlap)}")

    assert not overlap, (
        f"Document overlap detected: {a}-{b}"
    )

    assert not id_overlap, (
        f"Sentence ID overlap detected: {a}-{b}"
    )

assert sum(
    r["reason"] ==
    "Manually reviewed cross-split quotation"
    for r in removal_log
) > 0, "Flagged quotation was not found."


# ==========================================
# 10. Save processed datasets
# ==========================================

for split, processed in all_datasets.items():

    output_path = PROCESSED_DIR / f"{split}.json"

    with open(
        output_path, "w", encoding="utf-8"
    ) as f:

        json.dump(
            processed,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("Saved:", output_path)


# ==========================================
# 11. Save preprocessing statistics
# ==========================================

stats_df = pd.DataFrame(all_statistics)

print("\n========== PREPROCESSING RESULTS ==========")

print(stats_df.to_string())

stats_df.to_csv(
    RESULTS_DIR / "03_preprocessing_statistics.csv"
)

pd.DataFrame(
    removal_log,
    columns=[
        "split", "sent_id", "doc_id",
        "length", "sentence", "reason"
    ]
).to_csv(
    RESULTS_DIR / "03_removed_sentences.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 12. Inspect remaining sequence overlap
# ==========================================

sentence_sets = {
    split: {
        tuple(s["tokens"])
        for s in records
    }
    for split, records in all_datasets.items()
}

print("\n========== RETAINED REPETITIONS ==========")

for split, records in all_datasets.items():

    repetitions = (
        len(records) - len(sentence_sets[split])
    )

    print(
        f"{split} within-split repetitions:",
        repetitions
    )

print("\nCross-split shared normalized sequences:")

for a, b in combinations(FILES.keys(), 2):

    overlap = len(
        sentence_sets[a] & sentence_sets[b]
    )

    print(f"{a} - {b}: {overlap}")


# ==========================================
# 13. Final training token frequencies
# ==========================================

train_frequencies = Counter(
    token
    for sentence in all_datasets["train"]
    for token in sentence["tokens"]
)

singletons = sum(
    count == 1
    for count in train_frequencies.values()
)

print("\n========== FINAL TRAINING VOCABULARY ==========")

print("Unique tokens:", len(train_frequencies))
print("Singleton types:", singletons)

print(
    "Most frequent tokens:",
    train_frequencies.most_common(15)
)


# ==========================================
# 14. Save preprocessing configuration
# ==========================================

config = {
    "dataset": "UD English EWT",
    "split_policy": "Official train/dev/test",
    "lowercase": True,
    "unicode_normalization": "NFC",
    "normalize_numbers": True,
    "normalize_urls": True,
    "retain_punctuation": True,
    "remove_stopwords": False,
    "stemming": False,
    "lemmatization": False,
    "deduplication": "Document-aware selective",
    "minimum_within_document_duplicate_length":
        MIN_DUPLICATE_LENGTH,
    "deduplication_before_number_url_normalization":
        True,
    "manual_exclusions": {
        split: [
            list(sequence)
            for sequence in sorted(sequences)
        ]
        for split, sequences
        in MANUAL_EXCLUSIONS.items()
    }
}

with open(
    RESULTS_DIR / "03_preprocessing_config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(config, f, indent=4)


# ==========================================
# 15. Display processed examples
# ==========================================

print("\n========== PREPROCESSED EXAMPLES ==========")

for i, sentence in enumerate(
    all_datasets["train"][:5], 1
):

    print(f"\nExample {i}")
    print("Genre:", sentence["genre"])
    print("Tokens:", sentence["tokens"])

print("\nPreprocessing completed successfully.")
