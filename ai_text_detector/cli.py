"""Command-Line Interface for AI Text Detection.

Provides formatted terminal reporting, batch evaluation, and machine-readable
JSON exports for command-line workflows.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from ai_text_detector.detector import AITextDetector, DetectionResult


def build_parser() -> argparse.ArgumentParser:
    """Construct command-line argument parser.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        prog="ai-text-detector",
        description="High-precision detection of AI-generated text using transformer representations and stylometrics.",
    )
    parser.add_argument(
        "text",
        nargs="?",
        default=None,
        help="Input text string to analyze.",
    )
    parser.add_argument(
        "-f",
        "--file",
        type=str,
        default=None,
        help="Path to text file to analyze.",
    )
    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=0.50,
        help="Decision boundary probability threshold [0.0 - 1.0]. Default: 0.50",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="bert-base-uncased",
        help="Transformer model identifier or checkpoint path. Default: bert-base-uncased",
    )
    parser.add_argument(
        "--no-transformer",
        action="store_true",
        help="Run in pure heuristic mode without loading transformer weights.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results in JSON format.",
    )
    parser.add_argument(
        "-s",
        "--sentences",
        action="store_true",
        help="Print detailed sentence-level risk attribution.",
    )
    return parser


def format_cli_output(result: DetectionResult, show_sentences: bool = False) -> str:
    """Format detection result as a clean terminal report.

    Args:
        result: The DetectionResult to format.
        show_sentences: Whether to include sentence attribution breakdown.

    Returns:
        Formatted multi-line report string.
    """
    lines: List[str] = [
        "=" * 60,
        "          AI TEXT DETECTION REPORT          ",
        "=" * 60,
        f"Verdict:              {result.verdict}",
        f"AI Probability:       {result.ai_probability * 100:.2f}%",
        f"Human Probability:    {result.human_probability * 100:.2f}%",
        f"Confidence Level:     {result.confidence * 100:.1f}%",
        f"Decision Threshold:   {result.metadata.get('decision_threshold', 0.50):.2f}",
        f"Inference Mode:       {result.metadata.get('mode', 'N/A')}",
        "-" * 60,
        "Stylometric Profile:",
        f"  Total Characters:    {result.stylometrics.character_count}",
        f"  Total Words:         {result.stylometrics.word_count}",
        f"  Total Sentences:     {result.stylometrics.sentence_count}",
        f"  Avg Sentence Length: {result.stylometrics.avg_sentence_length:.1f} words",
        f"  Burstiness (CV):     {result.stylometrics.burstiness:.4f}",
        f"  Lexical Diversity:   {result.stylometrics.type_token_ratio:.4f} (TTR)",
        f"  Shannon Entropy:     {result.stylometrics.shannon_entropy:.4f} bits",
        f"  Repetition Rate:     {result.stylometrics.bigram_repetition_rate * 100:.1f}%",
    ]

    if show_sentences and result.sentence_analyses:
        lines.append("-" * 60)
        lines.append("Sentence Breakdown:")
        for s in result.sentence_analyses:
            tag = "[AI]" if s.ai_probability >= 0.50 else "[HUMAN]"
            lines.append(f"  {tag} ({s.ai_probability * 100:5.1f}%) {s.sentence}")

    lines.append("=" * 60)
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point.

    Args:
        argv: Optional command line arguments list. Defaults to sys.argv[1:].

    Returns:
        Integer exit code (0 for success, 1 for error).
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    raw_text: Optional[str] = args.text

    if args.file:
        if not os.path.exists(args.file):
            sys.stderr.write(f"Error: Specified file does not exist: {args.file}\n")
            return 1
        try:
            with open(args.file, "r", encoding="utf-8") as f:
                raw_text = f.read()
        except OSError as exc:
            sys.stderr.write(f"Error reading file '{args.file}': {exc}\n")
            return 1

    if raw_text is None or not raw_text.strip():
        sys.stderr.write("Error: No input text provided. Provide text or specify --file.\n")
        parser.print_usage(sys.stderr)
        return 1

    detector = AITextDetector(
        model_name_or_path=args.model,
        decision_threshold=args.threshold,
        use_transformer=not args.no_transformer,
    )

    result = detector.analyze(raw_text)

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(format_cli_output(result, show_sentences=args.sentences))

    return 0


if __name__ == "__main__":
    sys.exit(main())
