"""Kannada text normalization, script purity, numeral handling, and n-gram checks."""

from __future__ import annotations

import re
import unicodedata
from typing import FrozenSet, List, Set, Tuple

KANNADA_BLOCK_START = 0x0C80
KANNADA_BLOCK_END = 0x0CFF

KANNADA_TO_ASCII_DIGITS = str.maketrans("೦೧೨೩೪೫೬೭೮೯", "0123456789")

WHITELISTED_ASCII_TOKENS: FrozenSet[str] = frozenset(
    {
        "BPL",
        "APL",
        "AAY",
        "GST",
        "OTP",
        "DBT",
        "KSRTC",
        "BMTC",
        "NWKRTC",
        "KKRTC",
        "RR",
        "ID",
        "AC",
        "IT",
    }
)

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
COMMA_IN_NUMBER_RE = re.compile(r"(?<=\d),(?=\d)")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
REPLACEMENT_CHAR = "\ufffd"


def normalize_nfc(text: str) -> str:
    """Apply Unicode NFC normalization and collapse redundant horizontal whitespace."""
    nfc = unicodedata.normalize("NFC", text)
    lines = [WHITESPACE_RE.sub(" ", line).strip() for line in nfc.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def normalize_kannada_digits(text: str) -> str:
    """Convert Kannada digits (೦-೯) to ASCII digits and strip numeric commas."""
    converted = normalize_nfc(text).translate(KANNADA_TO_ASCII_DIGITS)
    return COMMA_IN_NUMBER_RE.sub("", converted)


def extract_numbers(text: str) -> List[str]:
    """Extract normalized numeric tokens (integers/decimals) from Kannada or mixed text."""
    return NUMBER_RE.findall(normalize_kannada_digits(text))


def is_kannada_char(ch: str) -> bool:
    """Return True if a character falls inside the Kannada Unicode block."""
    code = ord(ch)
    return KANNADA_BLOCK_START <= code <= KANNADA_BLOCK_END


def compute_script_purity(
    text: str,
    whitelist: FrozenSet[str] = WHITELISTED_ASCII_TOKENS,
) -> Tuple[float, int, int]:
    """Compute fraction of alphabetic characters in the Kannada Unicode block.

    Urls and whitelisted official acronyms (e.g., BPL, GST, KSRTC) are excluded
    from the alphabetic denominator so legitimate administrative terminology is
    not penalized.
    """
    cleaned = URL_RE.sub(" ", normalize_nfc(text))
    tokens = []
    for raw_tok in cleaned.split():
        stripped = raw_tok.strip(".,:;!?()[]{}\"'₹-")
        if stripped.upper() in whitelist:
            continue
        tokens.append(raw_tok)
    filtered = " ".join(tokens)

    kn_alpha = 0
    total_alpha = 0
    for ch in filtered:
        if ch.isalpha():
            total_alpha += 1
            if is_kannada_char(ch):
                kn_alpha += 1

    if total_alpha == 0:
        return 0.0, 0, 0
    return kn_alpha / total_alpha, kn_alpha, total_alpha


def char_ngrams(text: str, n: int = 5) -> Set[str]:
    """Return character n-grams over normalized text (used for anti-leakage checks)."""
    norm = WHITESPACE_RE.sub(" ", normalize_nfc(text)).strip()
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def jaccard_similarity(text_a: str, text_b: str, n: int = 5) -> float:
    """Compute character n-gram Jaccard similarity in [0.0, 1.0]."""
    grams_a = char_ngrams(text_a, n=n)
    grams_b = char_ngrams(text_b, n=n)
    if not grams_a or not grams_b:
        return 0.0
    union = len(grams_a | grams_b)
    return len(grams_a & grams_b) / union if union else 0.0


def distinct_ngram_ratio(text: str, n: int = 2) -> float:
    """Compute unique word n-gram ratio in [0.0, 1.0] to flag repetition loops."""
    words = normalize_nfc(text).split()
    if len(words) < n:
        return 1.0 if words else 0.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return len(set(ngrams)) / len(ngrams)


def has_repetition_loop(text: str, min_words: int = 12, min_distinct_2gram: float = 0.5) -> bool:
    """Return True if output shows degenerate repetitive looping."""
    words = normalize_nfc(text).split()
    if len(words) < min_words:
        return False
    return distinct_ngram_ratio(text, n=2) < min_distinct_2gram
