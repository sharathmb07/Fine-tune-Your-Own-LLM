"""Core package for Kannada Citizen Services & Guarantee Schemes Q&A."""

from kannada_qa.schema import (
    CATEGORIES,
    MODES,
    REFUSAL_PREFIX,
    REFUSAL_TYPES,
    SCHEMES,
    SPLITS,
    QAExample,
    load_jsonl,
    save_jsonl,
)

__all__ = [
    "CATEGORIES",
    "MODES",
    "REFUSAL_PREFIX",
    "REFUSAL_TYPES",
    "SCHEMES",
    "SPLITS",
    "QAExample",
    "load_jsonl",
    "save_jsonl",
]
