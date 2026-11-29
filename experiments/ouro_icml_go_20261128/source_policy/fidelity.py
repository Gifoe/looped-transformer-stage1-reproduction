"""Shared validation for the signed, exact-token WikiText-103 fidelity bank."""

from .observables import require, schema
from .sealing import canonical_digest


OURO_MODEL_SHA = "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af"
OURO_TOKENIZER_SHA = "fcb808fe5e7642f5299be28aea07fc7f6d4f4364c3ac5e408e15a772cbc8fa8d"
OURO_VOCAB_SIZE = 49_152
OURO_PAD_ID = 0
ARTICLE_COUNT = 512
WINDOW_TOKENS = 129
ARTICLE_TARGETS = WINDOW_TOKENS - 1
BANK_TARGETS = ARTICLE_COUNT * ARTICLE_TARGETS


def stored_token_ids(row):
    schema(row, "id text_sha256 token_ids", "stored fidelity row")
    tokens = row["token_ids"]
    require(isinstance(tokens, list) and len(tokens) == WINDOW_TOKENS,
            f"{row['id']}: stored fidelity requires exactly {WINDOW_TOKENS} token IDs")
    require(all(type(token) is int and OURO_PAD_ID < token < OURO_VOCAB_SIZE for token in tokens),
            f"{row['id']}: stored fidelity contains padding or an invalid Ouro token ID")
    return tokens


def fidelity_token_sha(row):
    return canonical_digest(stored_token_ids(row))
