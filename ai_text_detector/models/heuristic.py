"""Statistical and stylometric heuristic classifier for AI text detection.

Provides a fast, zero-dependency baseline detector relying on empirical
signatures of synthetic text: sentence uniformity, lower burstiness, and
predictable n-gram distributions.
"""

from __future__ import annotations

import math
from typing import List, Optional

try:
    import numpy as np

    _HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

from ai_text_detector.features.stylometrics import (
    StylometricFeatures,
    extract_stylometrics,
)
from ai_text_detector.models.base import BaseDetectorModel


def _sigmoid(x: float) -> float:
    """Standard numerically stable logistic sigmoid function.

    Args:
        x: Input scalar logit.

    Returns:
        Sigmoid probability in [0.0, 1.0].
    """
    if x >= 0.0:
        z = math.exp(-min(x, 700.0))
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(max(x, -700.0))
        return z / (1.0 + z)


class HeuristicDetector(BaseDetectorModel):
    """Heuristic detector computing AI probabilities via stylometric markers."""

    def __init__(
        self,
        burstiness_weight: float = 0.40,
        entropy_weight: float = 0.30,
        repetition_weight: float = 0.30,
        burstiness_target: float = 0.45,
    ) -> None:
        """Initialize the heuristic model with scoring weights.

        Args:
            burstiness_weight: Weight allocated to sentence length uniformity.
            entropy_weight: Weight allocated to lexical entropy.
            repetition_weight: Weight allocated to n-gram repetition patterns.
            burstiness_target: Typical boundary where burstiness transitions
                from synthetic (lower) to natural human variation (higher).
        """
        self.burstiness_weight: float = burstiness_weight
        self.entropy_weight: float = entropy_weight
        self.repetition_weight: float = repetition_weight
        self.burstiness_target: float = burstiness_target

    def evaluate_features(self, features: StylometricFeatures) -> float:
        """Derive AI probability directly from precomputed stylometric features.

        Args:
            features: Extracted StylometricFeatures dataclass.

        Returns:
            Probability between 0.0 and 1.0.
        """
        if features.word_count < 5:
            # Insufficient text for reliable statistical decision; return neutral
            return 0.50

        # 1. Burstiness penalty: Synthetic text exhibits low burstiness (uniformity)
        burst_delta = (self.burstiness_target - features.burstiness) * 4.0

        # 2. Lexical diversity: LLMs maintain consistent vocabulary distribution
        expected_ttr = 0.65
        ttr_delta = (features.type_token_ratio - expected_ttr) * 2.0

        # 3. Bigram repetition: Template phrasing increases synthetic score
        repetition_score = (features.bigram_repetition_rate - 0.05) * 5.0

        # Combine into logit score
        logit = (
            self.burstiness_weight * burst_delta
            + self.entropy_weight * (-ttr_delta)
            + self.repetition_weight * repetition_score
        )

        prob = _sigmoid(logit)
        # Clamp within [0.01, 0.99] to prevent extreme overconfidence
        return max(0.01, min(0.99, float(prob)))

    def predict_probability(self, text: str) -> float:
        """Compute synthetic text probability from raw text.

        Args:
            text: Input text string.

        Returns:
            AI generation probability in [0.0, 1.0].
        """
        features = extract_stylometrics(text)
        return self.evaluate_features(features)

    def predict_batch(self, texts: List[str]) -> List[float]:
        """Predict AI-generation probabilities for a batch of texts.

        Args:
            texts: List of text strings.

        Returns:
            List of float probabilities in [0.0, 1.0].
        """
        features_list = [extract_stylometrics(t) for t in texts]
        if _HAS_NUMPY and len(features_list) > 0:
            # Vectorized scoring across the batch
            results: List[float] = []
            for f in features_list:
                results.append(self.evaluate_features(f))
            return results
        return [self.evaluate_features(f) for f in features_list]
