"""Unit tests for the integrated AITextDetector pipeline."""

from __future__ import annotations

import unittest

from ai_text_detector.detector import AITextDetector, analyze_text


class TestDetector(unittest.TestCase):
    """Tests for the high-level detector pipeline."""

    def setUp(self) -> None:
        self.detector = AITextDetector(use_transformer=False)

    def test_analyze_empty_string(self) -> None:
        result = self.detector.analyze("")
        self.assertFalse(result.is_ai_generated)
        self.assertEqual(result.ai_probability, 0.0)
        self.assertEqual(result.human_probability, 1.0)
        self.assertEqual(result.verdict, "Insufficient Content")
        self.assertEqual(len(result.sentence_analyses), 0)

    def test_analyze_valid_prose(self) -> None:
        text = (
            "In recent decades, artificial intelligence has advanced rapidly across domains. "
            "Researchers have developed transformers capable of generating remarkably coherent paragraphs. "
            "Understanding whether a given piece of writing was composed by a person or a neural network "
            "requires careful examination of syntax, cadence, and token distribution."
        )
        result = self.detector.analyze(text)
        self.assertIn(
            result.verdict,
            [
                "Highly Confident AI-Generated",
                "Likely AI-Generated",
                "Uncertain / Mixed Signals",
                "Likely Human-Written",
                "Highly Confident Human-Written",
            ],
        )
        self.assertTrue(0.0 <= result.ai_probability <= 1.0)
        self.assertTrue(0.0 <= result.human_probability <= 1.0)
        self.assertAlmostEqual(
            result.ai_probability + result.human_probability, 1.0, places=2
        )
        self.assertGreater(len(result.sentence_analyses), 0)

        # Check serialization
        as_dict = result.to_dict()
        self.assertIsInstance(as_dict, dict)
        self.assertIn("ai_probability", as_dict)
        self.assertIn("stylometrics", as_dict)
        self.assertIn("sentence_analyses", as_dict)

        summary = result.summary()
        self.assertIn("Verdict:", summary)
        self.assertIn("AI Probability:", summary)

    def test_analyze_batch(self) -> None:
        texts = [
            "This is the first evaluation document with plenty of words to test.",
            "Short document number two.",
        ]
        results = self.detector.analyze_batch(texts)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].text, texts[0])
        self.assertEqual(results[1].text, texts[1])

    def test_analyze_text_helper(self) -> None:
        result = analyze_text(
            "This is an evaluation string tested against the helper.", threshold=0.6
        )
        self.assertIsNotNone(result)
        self.assertEqual(result.metadata.get("decision_threshold"), 0.6)


if __name__ == "__main__":
    unittest.main()
