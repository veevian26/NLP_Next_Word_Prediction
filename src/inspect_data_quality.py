
from pathlib import Path
from collections import Counter
from conllu import parse_incr
import re
import json
import unicodedata

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"

FILES = {
    "train": RAW_DIR / "en_ewt-ud-train.conllu",
    "validation": RAW_DIR / "en_ewt-ud-dev.conllu",
    "test": RAW_DIR / "en_ewt-ud-test.conllu"
}


def load_dataset(path):

    records = []

    with open(path, encoding="utf-8") as f:

        for sentence in parse_incr(f):

            tokens = [
                token["form"]
                for token in sentence
                if isinstance(token["id"], int)
            ]

            sent_id = sentence.metadata.get("sent_id", "")

            # Infer original document ID
            doc_id = re.sub(r"-\d+$", "", sent_id)

            records.append({
                "sent_id": sent_id,
                "doc_id": doc_id,
                "tokens": tokens
            })

    return records


datasets = {
    split: load_dataset(path)
    for split, path in FILES.items()
}


# ==========================================
# 1. Inspect training token characteristics
# ==========================================

tokens = [
    token
    for sentence in datasets["train"]
    for token in sentence["tokens"]
]

frequencies = Counter(tokens)

lowercase_frequencies = Counter(
    token.lower() for token in tokens
)

punctuation = [
    token for token in tokens
    if token and all(
        unicodedata.category(c).startswith("P")
        for c in token
    )
]

numbers = [
    token for token in tokens
    if any(c.isdigit() for c in token)
]

urls = [
    token for token in tokens
    if re.search(r"https?://|www\.", token, re.I)
]

singletons = [
    token for token, count in frequencies.items()
    if count == 1
]

print("\n========== TOKEN CHARACTERISTICS ==========")

print("Total tokens:", len(tokens))
print("Original vocabulary:", len(frequencies))
print("Lowercase vocabulary:", len(lowercase_frequencies))
print("Tokens containing digits:", len(numbers))
print("Punctuation tokens:", len(punctuation))
print("URL-like tokens:", len(urls))
print("Words occurring only once:", len(singletons))

print("\nMost frequent tokens:")
print(frequencies.most_common(20))

print("\nNumber examples:")
print(list(dict.fromkeys(numbers))[:20])

print("\nURL examples:")
print(list(dict.fromkeys(urls))[:10])

print("\nRare word examples:")
print(singletons[:20])


# ==========================================
# 2. Inspect document-level overlap
# ==========================================

document_sets = {
    split: {
        sentence["doc_id"]
        for sentence in records
        if sentence["doc_id"]
    }
    for split, records in datasets.items()
}

print("\n========== DOCUMENT STATISTICS ==========")

for split, docs in document_sets.items():
    print(split, ":", len(docs))

pairs = [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test")
]

report = {}

for a, b in pairs:

    shared_docs = document_sets[a] & document_sets[b]

    print(f"\n{a} - {b} document overlap:",
          len(shared_docs))

    print("Examples:", sorted(shared_docs)[:5])

    report[f"{a}-{b}"] = sorted(shared_docs)


# ==========================================
# 3. Inspect exact duplicate sentences
# ==========================================

sentence_sets = {
    split: {
        tuple(sentence["tokens"])
        for sentence in records
        if sentence["tokens"]
    }
    for split, records in datasets.items()
}

print("\n========== DUPLICATE EXAMPLES ==========")

for a, b in pairs:

    shared = sentence_sets[a] & sentence_sets[b]

    print(f"\n{a} - {b}: {len(shared)}")

    for sentence in sorted(
        shared,
        key=lambda s: (len(s), s)
    )[:15]:

        print(" ".join(sentence))


# ==========================================
# 4. Check duplicates after lowercasing
# ==========================================

normalized_sets = {
    split: {
        tuple(t.lower() for t in s["tokens"])
        for s in records
        if s["tokens"]
    }
    for split, records in datasets.items()
}

print("\n========== LOWERCASE OVERLAP ==========")

for a, b in pairs:

    shared = normalized_sets[a] & normalized_sets[b]

    print(f"{a} - {b}: {len(shared)}")


# ==========================================
# 5. Save quality inspection results
# ==========================================

quality_results = {
    "total_training_tokens": len(tokens),
    "original_vocabulary": len(frequencies),
    "lowercase_vocabulary": len(lowercase_frequencies),
    "punctuation_tokens": len(punctuation),
    "tokens_containing_digits": len(numbers),
    "url_like_tokens": len(urls),
    "singleton_types": len(singletons),
    "document_counts": {
        split: len(docs)
        for split, docs in document_sets.items()
    },
    "document_overlap": report,
    "lowercase_overlap": {
        f"{a}-{b}": len(
            normalized_sets[a] & normalized_sets[b]
        )
        for a, b in pairs
    }
}

with open(
    RESULTS_DIR / "02_data_quality.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(quality_results, f, indent=4)

print("\nData quality inspection completed.")
