"""Unit tests for the CLI interface."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from unittest.mock import patch

from ai_text_detector.cli import build_parser, main


class TestCLI(unittest.TestCase):
    """Tests for argument parsing and CLI execution."""

    def test_parser_defaults(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["Hello world"])
        self.assertEqual(args.text, "Hello world")
        self.assertEqual(args.threshold, 0.50)
        self.assertFalse(args.json)
        self.assertFalse(args.no_transformer)

    def test_main_with_direct_text(self) -> None:
        text = "This is a comprehensive evaluation text to ensure the detector executes without errors."
        with patch("sys.stdout", new_callable=io.StringIO) as mock_stdout:
            exit_code = main([text, "--no-transformer"])
            self.assertEqual(exit_code, 0)
            output = mock_stdout.getvalue()
            self.assertIn("AI TEXT DETECTION REPORT", output)
            self.assertIn("AI Probability:", output)

    def test_main_with_json_flag(self) -> None:
        text = "Sample evaluation sentence designed for json output verification."
        with patch("sys.stdout", new_callable=io.StringIO) as mock_stdout:
            exit_code = main([text, "--json", "--no-transformer"])
            self.assertEqual(exit_code, 0)
            output = mock_stdout.getvalue()
            parsed = json.loads(output)
            self.assertIn("ai_probability", parsed)
            self.assertIn("stylometrics", parsed)

    def test_main_with_file_input(self) -> None:
        with tempfile.NamedTemporaryFile("w+", encoding="utf-8", delete=True) as tf:
            tf.write(
                "File based evaluation text that contains multiple sentences. Here is the second sentence."
            )
            tf.flush()
            with patch("sys.stdout", new_callable=io.StringIO) as mock_stdout:
                exit_code = main(["--file", tf.name, "--no-transformer"])
                self.assertEqual(exit_code, 0)
                output = mock_stdout.getvalue()
                self.assertIn("AI TEXT DETECTION REPORT", output)

    def test_main_no_input(self) -> None:
        with patch("sys.stderr", new_callable=io.StringIO):
            exit_code = main([])
            self.assertEqual(exit_code, 1)

    def test_main_file_not_found(self) -> None:
        with patch("sys.stderr", new_callable=io.StringIO):
            exit_code = main(["--file", "non_existent_file_path_12345.txt"])
            self.assertEqual(exit_code, 1)


if __name__ == "__main__":
    unittest.main()
