import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "data/preprocessed/vocab.json"
OUTPUT = ROOT / "data/preprocessed/vocab_public.json"

pattern = re.compile(
    r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}"
)

with open(SOURCE, "r", encoding="utf-8") as f:
    vocab = json.load(f)

original_mapping = vocab["token_to_id"]
public_mapping = {}
redacted_count = 0

for token, token_id in original_mapping.items():

    if pattern.search(token):
        replacement = f"<REDACTED_EMAIL_{token_id}>"

        while replacement in original_mapping:
            replacement += "_"

        public_mapping[replacement] = token_id
        redacted_count += 1

    else:
        public_mapping[token] = token_id

vocab["token_to_id"] = public_mapping

vocab["id_to_token"] = {
    str(token_id): token
    for token, token_id in public_mapping.items()
}

vocab["privacy_review"] = {
    "redacted_email_like_tokens": redacted_count,
    "token_ids_preserved": True,
    "original_vocabulary_modified": False,
    "purpose": "Documentation and submission only"
}

assert len(public_mapping) == len(original_mapping)

assert set(public_mapping.values()) == set(
    original_mapping.values()
)

assert not any(
    pattern.search(token) for token in public_mapping
)

with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False, indent=2)

print("Public vocabulary successfully created.")
print("Vocabulary size:", len(public_mapping))
print("Redacted tokens:", redacted_count)
print("Token IDs preserved: Yes")
print("Original vocabulary modified: No")
print("Saved to:", OUTPUT)
