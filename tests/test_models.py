"""Unit tests for detector models."""

from __future__ import annotations

import unittest

from ai_text_detector.features.stylometrics import extract_stylometrics
from ai_text_detector.models.bert_classifier import BERTClassifier
from ai_text_detector.models.heuristic import HeuristicDetector


class TestModels(unittest.TestCase):
    """Tests for heuristic and neural classification backends."""

    def setUp(self) -> None:
        self.heuristic = HeuristicDetector()

    def test_heuristic_short_text(self) -> None:
        # Very short text should return neutral score 0.50
        prob = self.heuristic.predict_probability("Hi there.")
        self.assertEqual(prob, 0.50)

    def test_heuristic_batch(self) -> None:
        texts = [
            "This is a sample sentence with several words.",
            "Short sentence.",
            "Machine learning models analyze patterns in structured and unstructured datasets.",
        ]
        probs = self.heuristic.predict_batch(texts)
        self.assertEqual(len(probs), 3)
        for p in probs:
            self.assertTrue(0.0 <= p <= 1.0)

    def test_bert_classifier_graceful_fallback(self) -> None:
        # Non-existent local checkpoint or uninitialized environment should fall back gracefully
        classifier = BERTClassifier(model_name_or_path="non-existent-mock-path")
        self.assertFalse(classifier.is_ready)
        prob = classifier.predict_probability("Sample sentence.")
        self.assertEqual(prob, 0.50)

        batch_probs = classifier.predict_batch(["Sample 1", "Sample 2"])
        self.assertEqual(batch_probs, [0.50, 0.50])


if __name__ == "__main__":
    unittest.main()
