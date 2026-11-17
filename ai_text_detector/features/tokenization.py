"""Tokenization and text preprocessing utilities for AI text detection.

Provides regex-based tokenization, sentence segmentation, and normalization
routines with zero required external dependencies.
"""

from __future__ import annotations

import re
from typing import List, Sequence

# Standard sentence boundary regex that handles common abbreviations
_SENTENCE_REGEX: re.Pattern[str] = re.compile(
    r"(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!)\s+"
)

# Word tokenization regex extracting alphanumeric sequences and contractions
_WORD_REGEX: re.Pattern[str] = re.compile(r"\b[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?\b")

# Whitespace normalization pattern
_WHITESPACE_REGEX: re.Pattern[str] = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize whitespace and strip leading/trailing characters.

    Args:
        text: Raw input string.

    Returns:
        Cleaned text string with unified single spaces.

    Example:
        >>> clean_text("  This   is   a \\n test. ")
        'This is a test.'
    """
    if not text:
        return ""
    return _WHITESPACE_REGEX.sub(" ", text).strip()


def split_sentences(text: str) -> List[str]:
    """Split input text into individual sentences.

    Uses lookbehind regex assertions to split at terminal punctuation (. ! ?)
    while preserving standard abbreviations and decimal values.

    Args:
        text: Raw input text string.

    Returns:
        List of non-empty stripped sentence strings.

    Example:
        >>> split_sentences("Hello world! How are you today? All good.")
        ['Hello world!', 'How are you today?', 'All good.']
    """
    cleaned: str = text.strip()
    if not cleaned:
        return []
    sentences: List[str] = _SENTENCE_REGEX.split(cleaned)
    return [s.strip() for s in sentences if s.strip()]


def tokenize_words(text: str, lower: bool = True) -> List[str]:
    """Extract word tokens from text.

    Args:
        text: Raw input text string.
        lower: If True, converts all tokens to lowercase. Defaults to True.

    Returns:
        List of extracted word tokens.

    Example:
        >>> tokenize_words("AI models generate fluent prose.", lower=True)
        ['ai', 'models', 'generate', 'fluent', 'prose']
    """
    if not text:
        return []
    tokens: List[str] = _WORD_REGEX.findall(text)
    if lower:
        return [t.lower() for t in tokens]
    return tokens


def extract_ngrams(tokens: Sequence[str], n: int = 2) -> List[str]:
    """Generate n-grams from a sequence of tokens.

    Args:
        tokens: Sequence of token strings.
        n: Size of each n-gram window. Must be positive integer >= 1.

    Returns:
        List of space-separated n-gram strings.

    Raises:
        ValueError: If n is less than 1.

    Example:
        >>> extract_ngrams(["the", "quick", "brown", "fox"], n=2)
        ['the quick', 'quick brown', 'brown fox']
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if len(tokens) < n:
        return []
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
