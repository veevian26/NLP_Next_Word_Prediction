
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
from conllu import parse_incr
import unicodedata
import pandas as pd
import matplotlib.pyplot as plt
import re

# ==========================================
# 1. Define paths
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "train": RAW_DIR / "en_ewt-ud-train.conllu",
    "validation": RAW_DIR / "en_ewt-ud-dev.conllu",
    "test": RAW_DIR / "en_ewt-ud-test.conllu"
}

SPLITS = list(FILES.keys())

LENGTH_CATEGORIES = [
    "1-2",
    "3-4",
    "5-9",
    "10-19",
    "20+"
]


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
# 3. Load original datasets
# ==========================================

def load_dataset(path, split):

    records = []

    with open(path, encoding="utf-8") as f:

        for sentence in parse_incr(f):

            tokens = [
                token["form"]
                for token in sentence
                if isinstance(token["id"], int)
            ]

            if not tokens:
                continue

            sent_id = sentence.metadata.get(
                "sent_id", ""
            )

            doc_id = re.sub(
                r"-\d+$", "", sent_id
            )

            records.append({
                "split": split,
                "sent_id": sent_id,
                "doc_id": doc_id,
                "genre": get_genre(sent_id),
                "text": sentence.metadata.get(
                    "text", ""
                ),
                "tokens": tokens
            })

    return records


datasets = {
    split: load_dataset(path, split)
    for split, path in FILES.items()
}

all_records = [
    record
    for records in datasets.values()
    for record in records
]


# ==========================================
# 4. Check repeated sentence IDs
# ==========================================

id_groups = defaultdict(list)

for record in all_records:

    if record["sent_id"]:
        id_groups[record["sent_id"]].append(record)

duplicate_ids = {
    sent_id: records
    for sent_id, records in id_groups.items()
    if len(records) > 1
}


print("Repeated sentence IDs:", len(duplicate_ids))

print(
    "Missing sentence IDs:",
    sum(not r["sent_id"] for r in all_records)
)

for sent_id, records in list(
    duplicate_ids.items()
)[:10]:

    print(sent_id)

    for record in records:
        print(record["split"], record["text"])


# ==========================================
# 5. Sentence length categories
# ==========================================

def length_category(length):

    if length <= 2:
        return "1-2"

    elif length <= 4:
        return "3-4"

    elif length <= 9:
        return "5-9"

    elif length <= 19:
        return "10-19"

    else:
        return "20+"


# ==========================================
# 6. Group identical token sequences
# ==========================================

def group_sentences(records, normalized=False):

    groups = defaultdict(list)

    for record in records:

        tokens = record["tokens"]

        if normalized:

            tokens = [
                unicodedata.normalize(
                    "NFC", token
                ).lower()
                for token in tokens
            ]

        key = tuple(tokens)

        groups[key].append(record)

    return groups


# ==========================================
# 7. Analyze duplicates within each split
# ==========================================

within_results = []
detail_results = []

for mode in ["exact", "lowercase"]:

    normalized = mode == "lowercase"

    for split, records in datasets.items():

        groups = group_sentences(
            records, normalized
        )

        for sequence, occurrences in groups.items():

            if len(occurrences) < 2:
                continue

            doc_counts = Counter(
                r["doc_id"]
                for r in occurrences
            )

            same_doc_repetition = any(
                count > 1
                for count in doc_counts.values()
            )

            different_docs = len(doc_counts) > 1

            if same_doc_repetition and different_docs:
                origin = "Mixed"

            elif same_doc_repetition:
                origin = "Same document only"

            else:
                origin = "Different documents only"

            within_results.append({
                "matching": mode,
                "split": split,
                "length": len(sequence),
                "length_category":
                    length_category(len(sequence)),
                "occurrences": len(occurrences),
                "extra_occurrences":
                    len(occurrences) - 1,
                "unique_documents": len(doc_counts),
                "origin": origin,
                "sentence": " ".join(sequence)
            })

            for record in occurrences:

                detail_results.append({
                    "matching": mode,
                    "comparison": split,
                    "matched_sequence":
                        " ".join(sequence),
                    "length": len(sequence),
                    "split": record["split"],
                    "sent_id": record["sent_id"],
                    "doc_id": record["doc_id"],
                    "genre": record["genre"],
                    "original_text": record["text"]
                })


# ==========================================
# 8. Analyze duplicates across splits
# ==========================================

cross_results = []

for mode in ["exact", "lowercase"]:

    normalized = mode == "lowercase"

    grouped_splits = {
        split: group_sentences(
            records, normalized
        )
        for split, records in datasets.items()
    }

    for a, b in combinations(SPLITS, 2):

        groups_a = grouped_splits[a]
        groups_b = grouped_splits[b]

        shared_sequences = (
            groups_a.keys() & groups_b.keys()
        )

        for sequence in shared_sequences:

            records_a = groups_a[sequence]
            records_b = groups_b[sequence]

            docs_a = {
                r["doc_id"] for r in records_a
            }

            docs_b = {
                r["doc_id"] for r in records_b
            }

            shared_docs = docs_a & docs_b

            genres_a = {
                r["genre"] for r in records_a
            }

            genres_b = {
                r["genre"] for r in records_b
            }

            cross_results.append({
                "matching": mode,
                "comparison": f"{a}-{b}",
                "length": len(sequence),
                "length_category":
                    length_category(len(sequence)),
                "sentence": " ".join(sequence),
                "occurrences_a": len(records_a),
                "occurrences_b": len(records_b),
                "documents_a": len(docs_a),
                "documents_b": len(docs_b),
                "shared_documents": len(shared_docs),
                "genres_a": ", ".join(sorted(genres_a)),
                "genres_b": ", ".join(sorted(genres_b)),
                "same_genre": bool(genres_a & genres_b)
            })

            for record in records_a + records_b:

                detail_results.append({
                    "matching": mode,
                    "comparison": f"{a}-{b}",
                    "matched_sequence":
                        " ".join(sequence),
                    "length": len(sequence),
                    "split": record["split"],
                    "sent_id": record["sent_id"],
                    "doc_id": record["doc_id"],
                    "genre": record["genre"],
                    "original_text": record["text"]
                })


# ==========================================
# 9. Create DataFrames
# ==========================================

within_df = pd.DataFrame(within_results)
cross_df = pd.DataFrame(cross_results)
detail_df = pd.DataFrame(detail_results)

within_df = within_df.sort_values(
    ["matching", "split", "length", "sentence"],
    ascending=[True, True, False, True]
)

cross_df = cross_df.sort_values(
    ["matching", "comparison", "length", "sentence"],
    ascending=[True, True, False, True]
)


# ==========================================
# 10. Within-split length distribution
# ==========================================

within_summary = pd.crosstab(
    [
        within_df["matching"],
        within_df["split"]
    ],
    within_df["length_category"]
).reindex(
    columns=LENGTH_CATEGORIES,
    fill_value=0
)


print(within_summary.to_string())


# ==========================================
# 11. Within-split document origin
# ==========================================

origin_summary = pd.crosstab(
    [
        within_df["matching"],
        within_df["split"]
    ],
    within_df["origin"]
)

print("\n========== WITHIN-SPLIT DOCUMENT ORIGIN ==========")

print(origin_summary.to_string())


# ==========================================
# 12. Extra duplicate occurrences
# ==========================================

extra_summary = within_df.groupby(
    ["matching", "split"]
)["extra_occurrences"].sum()


print(extra_summary.to_string())


# ==========================================
# 13. Cross-split length distribution
# ==========================================

cross_summary = pd.crosstab(
    [
        cross_df["matching"],
        cross_df["comparison"]
    ],
    cross_df["length_category"]
).reindex(
    columns=LENGTH_CATEGORIES,
    fill_value=0
)


print(cross_summary.to_string())


# ==========================================
# 14. Cross-split document origin
# ==========================================

cross_df["origin"] = cross_df[
    "shared_documents"
].apply(
    lambda n: "Shared document ID"
    if n > 0 else "Different document IDs"
)

cross_origin = pd.crosstab(
    [
        cross_df["matching"],
        cross_df["comparison"]
    ],
    cross_df["origin"]
)


print(cross_origin.to_string())


# ==========================================
# 15. Inspect longer duplicate sentences
# ==========================================

long_duplicates = cross_df[
    (cross_df["matching"] == "lowercase") &
    (cross_df["length"] >= 5)
]

print("Total flagged groups:", len(long_duplicates))

for _, row in long_duplicates.iterrows():

    print("\nComparison:", row["comparison"])
    print("Length:", row["length"])
    print("Sentence:", row["sentence"])
    print("Genres A:", row["genres_a"])
    print("Genres B:", row["genres_b"])
    print("Shared documents:", row["shared_documents"])


# ==========================================
# 16. Inspect longest within-split duplicates
# ==========================================


for split in SPLITS:

    selected = within_df[
        (within_df["matching"] == "lowercase") &
        (within_df["split"] == split)
    ].nlargest(5, "length")

    print(f"\n{split.upper()}")

    for _, row in selected.iterrows():

        print("\nLength:", row["length"])
        print("Occurrences:", row["occurrences"])
        print("Origin:", row["origin"])
        print("Sentence:", row["sentence"])


# ==========================================
# 17. Save analysis results
# ==========================================

within_df.to_csv(
    RESULTS_DIR / "02_within_split_duplicates.csv",
    index=False,
    encoding="utf-8-sig"
)

cross_df.to_csv(
    RESULTS_DIR / "02_cross_split_duplicate_details.csv",
    index=False,
    encoding="utf-8-sig"
)

detail_df.to_csv(
    RESULTS_DIR / "02_duplicate_document_origins.csv",
    index=False,
    encoding="utf-8-sig"
)

within_summary.to_csv(
    RESULTS_DIR / "02_within_duplicate_length_summary.csv"
)

cross_summary.to_csv(
    RESULTS_DIR / "02_cross_duplicate_length_summary.csv"
)

origin_summary.to_csv(
    RESULTS_DIR / "02_within_duplicate_origin_summary.csv"
)

cross_origin.to_csv(
    RESULTS_DIR / "02_cross_duplicate_origin_summary.csv"
)

long_duplicates.to_csv(
    RESULTS_DIR / "02_duplicates_for_manual_review.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 18. Visualize length distributions
# ==========================================

for mode in ["exact", "lowercase"]:

    within_plot = within_summary.loc[mode]

    ax = within_plot.T.plot(
        kind="bar",
        figsize=(10, 6)
    )

    ax.set_title(
        f"Within-Split Duplicate Lengths ({mode})"
    )

    ax.set_xlabel("Sentence length (tokens)")
    ax.set_ylabel("Unique duplicate groups")

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR /
        f"02_within_duplicate_lengths_{mode}.png",
        dpi=300
    )

    plt.close()

    cross_plot = cross_summary.loc[mode]

    ax = cross_plot.T.plot(
        kind="bar",
        figsize=(10, 6)
    )

    ax.set_title(
        f"Cross-Split Duplicate Lengths ({mode})"
    )

    ax.set_xlabel("Sentence length (tokens)")
    ax.set_ylabel("Unique shared sequences")

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR /
        f"02_cross_duplicate_lengths_{mode}.png",
        dpi=300
    )

    plt.close()



print("Results saved to:", RESULTS_DIR)
