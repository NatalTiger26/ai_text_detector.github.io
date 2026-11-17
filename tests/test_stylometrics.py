"""Unit tests for stylometric and statistical feature calculations."""

from __future__ import annotations

import unittest

from ai_text_detector.features.stylometrics import (
    StylometricFeatures,
    calculate_entropy,
    extract_stylometrics,
)


class TestStylometrics(unittest.TestCase):
    """Test cases for entropy, burstiness, and feature extraction."""

    def test_calculate_entropy_uniform(self) -> None:
        # Uniform distribution of 4 distinct tokens -> log2(4) = 2.0 bits
        tokens = ["apple", "banana", "cherry", "date"]
        entropy = calculate_entropy(tokens)
        self.assertAlmostEqual(entropy, 2.0, places=2)

    def test_calculate_entropy_identical(self) -> None:
        # Identical tokens -> 0 bits entropy
        tokens = ["word", "word", "word", "word"]
        entropy = calculate_entropy(tokens)
        self.assertEqual(entropy, 0.0)

    def test_calculate_entropy_empty(self) -> None:
        self.assertEqual(calculate_entropy([]), 0.0)
        self.assertEqual(calculate_entropy(["single"]), 0.0)

    def test_extract_stylometrics_empty(self) -> None:
        features = extract_stylometrics("")
        self.assertEqual(features.word_count, 0)
        self.assertEqual(features.sentence_count, 0)
        self.assertEqual(features.burstiness, 0.0)
        self.assertEqual(features.type_token_ratio, 0.0)

    def test_extract_stylometrics_valid_prose(self) -> None:
        text = (
            "Natural language processing has seen rapid advances. "
            "Transformers have revolutionized modern AI. "
            "However, detecting synthetic content remains crucial for academic integrity."
        )
        features = extract_stylometrics(text)
        self.assertEqual(features.sentence_count, 3)
        self.assertGreater(features.word_count, 15)
        self.assertGreater(features.avg_sentence_length, 0.0)
        self.assertTrue(0.0 <= features.type_token_ratio <= 1.0)
        self.assertGreater(features.shannon_entropy, 0.0)
        self.assertTrue(0.0 <= features.burstiness <= 10.0)

        # Dictionary conversion
        d = features.to_dict()
        self.assertIsInstance(d, dict)
        self.assertIn("burstiness", d)
        self.assertIn("shannon_entropy", d)


if __name__ == "__main__":
    unittest.main()
