"""Stylometric and statistical feature extraction for text analysis.

Extracts sentence length variance (burstiness), vocabulary richness (type-token
ratio and Shannon entropy), n-gram repetition, and syntactic uniformity markers.
Leverages vectorized NumPy calculations when available for maximum performance.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Set

try:
    import numpy as np

    _HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

from ai_text_detector.features.tokenization import (
    extract_ngrams,
    split_sentences,
    tokenize_words,
)

# Standard punctuation characters set for density calculation
_PUNCTUATION_CHARS: Set[str] = set(".,!?:;-\"\'()[]{}…—")


@dataclass(frozen=True)
class StylometricFeatures:
    """Dataclass capturing linguistic and statistical characteristics of text.

    Attributes:
        character_count: Total characters in the input text.
        word_count: Total word tokens extracted.
        sentence_count: Number of segmented sentences.
        avg_sentence_length: Mean words per sentence.
        sentence_length_std: Standard deviation of words per sentence.
        burstiness: Ratio of sentence length standard deviation to mean (CV).
            Higher burstiness typically indicates human writing style.
        type_token_ratio: Ratio of unique words to total words (lexical diversity).
        shannon_entropy: Shannon entropy (base 2) of the unigram token distribution.
        bigram_repetition_rate: Proportion of repeated bigrams out of total bigrams.
        punctuation_density: Punctuation characters per 100 characters.
    """

    character_count: int
    word_count: int
    sentence_count: int
    avg_sentence_length: float
    sentence_length_std: float
    burstiness: float
    type_token_ratio: float
    shannon_entropy: float
    bigram_repetition_rate: float
    punctuation_density: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert features to a standard Python dictionary.

        Returns:
            Dictionary containing all feature key-value pairs.
        """
        return asdict(self)


def calculate_entropy(tokens: List[str]) -> float:
    """Compute Shannon entropy of a token sequence in bits.

    Uses vectorized NumPy log computations if NumPy is present; falls back
    to pure Python math otherwise.

    Args:
        tokens: List of string tokens.

    Returns:
        Shannon entropy in bits (base 2). Returns 0.0 for empty sequences.

    Example:
        >>> calculate_entropy(["the", "cat", "sat", "on", "the", "mat"])
        2.2516...
    """
    if not tokens:
        return 0.0

    total: int = len(tokens)
    if total <= 1:
        return 0.0

    if _HAS_NUMPY:
        _, counts = np.unique(tokens, return_counts=True)
        probs = counts.astype(np.float64) / float(total)
        entropy = -np.sum(probs * np.log2(probs))
        return float(entropy)

    counts_dict = Counter(tokens)
    entropy_val = 0.0
    for count in counts_dict.values():
        p = count / total
        if p > 0:
            entropy_val -= p * math.log2(p)

    return float(entropy_val)


def extract_stylometrics(text: str) -> StylometricFeatures:
    """Extract full stylometric feature profile from input text.

    Args:
        text: Raw text string to analyze.

    Returns:
        Populated StylometricFeatures instance.

    Example:
        >>> features = extract_stylometrics("Sample sentence one. Sample sentence two.")
        >>> features.sentence_count
        2
    """
    cleaned: str = text.strip()
    if not cleaned:
        return StylometricFeatures(
            character_count=0,
            word_count=0,
            sentence_count=0,
            avg_sentence_length=0.0,
            sentence_length_std=0.0,
            burstiness=0.0,
            type_token_ratio=0.0,
            shannon_entropy=0.0,
            bigram_repetition_rate=0.0,
            punctuation_density=0.0,
        )

    sentences: List[str] = split_sentences(cleaned)
    words: List[str] = tokenize_words(cleaned, lower=True)
    char_count: int = len(cleaned)
    word_count: int = len(words)

    # Sentence length statistics
    sentence_lengths: List[int] = [
        len(tokenize_words(s, lower=True)) for s in sentences
    ]
    sentence_lengths = [l for l in sentence_lengths if l > 0] or [word_count]
    num_sentences: int = len(sentence_lengths)

    if _HAS_NUMPY and num_sentences > 0:
        arr_lengths = np.array(sentence_lengths, dtype=np.float64)
        avg_len = float(np.mean(arr_lengths))
        std_len = float(np.std(arr_lengths, ddof=1)) if num_sentences > 1 else 0.0
    else:
        avg_len = sum(sentence_lengths) / num_sentences
        if num_sentences > 1:
            variance = sum((l - avg_len) ** 2 for l in sentence_lengths) / (
                num_sentences - 1
            )
            std_len = math.sqrt(variance)
        else:
            std_len = 0.0

    # Coefficient of variation (burstiness CV)
    burstiness: float = (std_len / avg_len) if avg_len > 0.0 else 0.0

    # Lexical diversity: Type-Token Ratio (TTR)
    unique_words: int = len(set(words))
    ttr: float = (unique_words / word_count) if word_count > 0 else 0.0

    # Unigram Shannon entropy
    entropy: float = calculate_entropy(words)

    # Bigram repetition rate
    bigrams: List[str] = extract_ngrams(words, n=2)
    if bigrams:
        unique_bigrams = len(set(bigrams))
        bigram_repetition_rate: float = 1.0 - (unique_bigrams / len(bigrams))
    else:
        bigram_repetition_rate = 0.0

    # Punctuation density (per 100 characters)
    punct_count: int = sum(1 for c in cleaned if c in _PUNCTUATION_CHARS)
    punct_density: float = (punct_count / char_count * 100.0) if char_count > 0 else 0.0

    return StylometricFeatures(
        character_count=char_count,
        word_count=word_count,
        sentence_count=num_sentences,
        avg_sentence_length=round(avg_len, 2),
        sentence_length_std=round(std_len, 2),
        burstiness=round(burstiness, 4),
        type_token_ratio=round(ttr, 4),
        shannon_entropy=round(entropy, 4),
        bigram_repetition_rate=round(bigram_repetition_rate, 4),
        punctuation_density=round(punct_density, 2),
    )
