"""Unit tests for tokenization and preprocessing utilities."""

from __future__ import annotations

import unittest

from ai_text_detector.features.tokenization import (
    clean_text,
    extract_ngrams,
    split_sentences,
    tokenize_words,
)


class TestTokenization(unittest.TestCase):
    """Test cases for regex-based tokenizer and sentence boundary splitter."""

    def test_clean_text(self) -> None:
        self.assertEqual(clean_text(""), "")
        self.assertEqual(clean_text("  hello   world  "), "hello world")
        self.assertEqual(clean_text("line1\n\nline2\tline3"), "line1 line2 line3")

    def test_split_sentences_basic(self) -> None:
        text = "Hello world. How are you doing? I am well! That is great."
        sentences = split_sentences(text)
        self.assertEqual(len(sentences), 4)
        self.assertEqual(sentences[0], "Hello world.")
        self.assertEqual(sentences[1], "How are you doing?")
        self.assertEqual(sentences[2], "I am well!")
        self.assertEqual(sentences[3], "That is great.")

    def test_split_sentences_empty(self) -> None:
        self.assertEqual(split_sentences(""), [])
        self.assertEqual(split_sentences("   "), [])

    def test_tokenize_words(self) -> None:
        text = "AI-generated text shouldn't be hard to detect, right?"
        tokens = tokenize_words(text, lower=True)
        self.assertIn("ai", tokens)
        self.assertIn("shouldn't", tokens)
        self.assertIn("detect", tokens)

        case_tokens = tokenize_words("Large Language Models", lower=False)
        self.assertEqual(case_tokens, ["Large", "Language", "Models"])

    def test_extract_ngrams(self) -> None:
        tokens = ["deep", "learning", "for", "text"]
        bigrams = extract_ngrams(tokens, n=2)
        self.assertEqual(bigrams, ["deep learning", "learning for", "for text"])

        trigrams = extract_ngrams(tokens, n=3)
        self.assertEqual(trigrams, ["deep learning for", "learning for text"])

        # Edge cases
        self.assertEqual(extract_ngrams(tokens, n=5), [])
        with self.assertRaises(ValueError):
            extract_ngrams(tokens, n=0)


if __name__ == "__main__":
    unittest.main()
