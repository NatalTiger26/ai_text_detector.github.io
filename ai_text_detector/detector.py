"""Primary pipeline orchestrating AI text detection and sentence-level analysis.

Combines transformer sequence classification and stylometric profiling to produce
calibrated predictions, confidence scores, and granular sentence breakdowns.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from ai_text_detector.features.stylometrics import (
    StylometricFeatures,
    extract_stylometrics,
)
from ai_text_detector.features.tokenization import split_sentences, tokenize_words
from ai_text_detector.models.bert_classifier import BERTClassifier
from ai_text_detector.models.heuristic import HeuristicDetector


@dataclass
class SentenceAnalysis:
    """Detailed score breakdown for an individual sentence.

    Attributes:
        sentence: The text of the sentence.
        index: Zero-based sentence index in the document.
        ai_probability: Probability in [0.0, 1.0] that this sentence is synthetic.
        word_count: Number of words in the sentence.
    """

    sentence: str
    index: int
    ai_probability: float
    word_count: int

    def to_dict(self) -> Dict[str, Any]:
        """Convert sentence analysis to a dictionary.

        Returns:
            Dictionary representing sentence scores.
        """
        return asdict(self)


@dataclass
class DetectionResult:
    """Comprehensive result of an AI text detection evaluation.

    Attributes:
        text: The evaluated text.
        is_ai_generated: Boolean decision based on the decision threshold.
        ai_probability: Ensemble probability that the text is AI-generated [0.0, 1.0].
        human_probability: Complementary probability of human authorship [0.0, 1.0].
        confidence: Normalized confidence metric in [0.0, 1.0].
        verdict: Human-readable classification label.
        stylometrics: Extracted stylometric and lexical features.
        sentence_analyses: Sentence-level granularity breakdown.
        metadata: Execution and model metadata.
    """

    text: str
    is_ai_generated: bool
    ai_probability: float
    human_probability: float
    confidence: float
    verdict: str
    stylometrics: StylometricFeatures
    sentence_analyses: List[SentenceAnalysis] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert detection result to a serializable dictionary.

        Returns:
            Nested dictionary containing complete analysis metrics.
        """
        data = asdict(self)
        data["stylometrics"] = self.stylometrics.to_dict()
        data["sentence_analyses"] = [s.to_dict() for s in self.sentence_analyses]
        return data

    def summary(self) -> str:
        """Generate a concise human-readable text summary of the verdict.

        Returns:
            Formatted multiline summary string.
        """
        lines = [
            f"Verdict:           {self.verdict}",
            f"AI Probability:    {self.ai_probability * 100:.2f}%",
            f"Human Probability: {self.human_probability * 100:.2f}%",
            f"Confidence:        {self.confidence * 100:.1f}%",
            f"Word Count:        {self.stylometrics.word_count}",
            f"Sentence Count:    {self.stylometrics.sentence_count}",
            f"Burstiness Score:  {self.stylometrics.burstiness:.4f}",
            f"Lexical Diversity: {self.stylometrics.type_token_ratio:.4f}",
        ]
        return "\n".join(lines)


def _determine_verdict(ai_prob: float, threshold: float = 0.50) -> str:
    """Map probability score to a calibrated categorical verdict.

    Args:
        ai_prob: AI generation probability in [0.0, 1.0].
        threshold: Decision threshold.

    Returns:
        Categorical verdict string.
    """
    if ai_prob >= 0.85:
        return "Highly Confident AI-Generated"
    elif ai_prob >= threshold:
        return "Likely AI-Generated"
    elif ai_prob >= 0.35:
        return "Uncertain / Mixed Signals"
    elif ai_prob >= 0.15:
        return "Likely Human-Written"
    else:
        return "Highly Confident Human-Written"


class AITextDetector:
    """Unified detector integrating transformer models and stylometric analysis.

    Supports dual-mode execution:
    - Pure heuristic mode (lightweight, zero external dependencies).
    - Ensemble mode (fusing fine-tuned BERT logits with stylometric signals).
    """

    def __init__(
        self,
        model_name_or_path: str = "bert-base-uncased",
        decision_threshold: float = 0.50,
        transformer_weight: float = 0.70,
        stylometric_weight: float = 0.30,
        use_transformer: bool = True,
    ) -> None:
        """Initialize detector pipeline.

        Args:
            model_name_or_path: Pretrained or local transformer weights.
            decision_threshold: Threshold above which text is flagged as AI-generated.
            transformer_weight: Weight given to transformer prediction in ensemble mode.
            stylometric_weight: Weight given to stylometric heuristic prediction.
            use_transformer: If False, skips neural model and uses pure heuristics.
        """
        self.decision_threshold: float = decision_threshold
        self.transformer_weight: float = transformer_weight
        self.stylometric_weight: float = stylometric_weight
        self.use_transformer: bool = use_transformer

        self.heuristic_model = HeuristicDetector()
        self.transformer_model: Optional[BERTClassifier] = None

        if self.use_transformer:
            self.transformer_model = BERTClassifier(
                model_name_or_path=model_name_or_path
            )

    def analyze(self, text: str) -> DetectionResult:
        """Evaluate an input text document for AI generation signatures.

        Args:
            text: Raw input string to analyze.

        Returns:
            DetectionResult populated with probabilities, features, and sentence breakdowns.

        Example:
            >>> detector = AITextDetector(use_transformer=False)
            >>> result = detector.analyze("The cat sat on the mat.")
            >>> result.is_ai_generated
            False
        """
        cleaned: str = text.strip()
        if not cleaned:
            return DetectionResult(
                text=text,
                is_ai_generated=False,
                ai_probability=0.0,
                human_probability=1.0,
                confidence=1.0,
                verdict="Insufficient Content",
                stylometrics=extract_stylometrics(""),
                sentence_analyses=[],
                metadata={"reason": "Empty text provided"},
            )

        # 1. Stylometric Extraction
        features: StylometricFeatures = extract_stylometrics(cleaned)
        heuristic_prob: float = self.heuristic_model.evaluate_features(features)

        # 2. Neural Transformer Scoring
        transformer_prob: Optional[float] = None
        if self.use_transformer and self.transformer_model is not None:
            if self.transformer_model.is_ready or self.transformer_model.load_model():
                transformer_prob = self.transformer_model.predict_probability(cleaned)

        # 3. Ensemble Fusion
        if transformer_prob is not None:
            total_weight = self.transformer_weight + self.stylometric_weight
            norm_trans_wt = self.transformer_weight / total_weight
            norm_stylo_wt = self.stylometric_weight / total_weight
            ai_prob = (norm_trans_wt * transformer_prob) + (norm_stylo_wt * heuristic_prob)
            mode = "ensemble (transformer + stylometrics)"
        else:
            ai_prob = heuristic_prob
            mode = "heuristic (stylometrics only)"

        ai_prob = max(0.0, min(1.0, float(ai_prob)))
        human_prob = 1.0 - ai_prob
        confidence = abs(ai_prob - 0.50) * 2.0
        is_ai = ai_prob >= self.decision_threshold
        verdict = _determine_verdict(ai_prob, threshold=self.decision_threshold)

        # 4. Sentence-Level Granular Breakdown
        sentences = split_sentences(cleaned)
        sentence_analyses: List[SentenceAnalysis] = []
        for idx, s in enumerate(sentences):
            s_words = tokenize_words(s)
            s_word_count = len(s_words)
            if s_word_count < 3:
                s_prob = ai_prob  # inherit global probability for short sentence fragments
            else:
                s_features = extract_stylometrics(s)
                s_prob = self.heuristic_model.evaluate_features(s_features)

            sentence_analyses.append(
                SentenceAnalysis(
                    sentence=s,
                    index=idx,
                    ai_probability=round(s_prob, 4),
                    word_count=s_word_count,
                )
            )

        metadata: Dict[str, Any] = {
            "mode": mode,
            "decision_threshold": self.decision_threshold,
            "heuristic_prob": round(heuristic_prob, 4),
            "transformer_prob": round(transformer_prob, 4) if transformer_prob is not None else None,
        }

        return DetectionResult(
            text=cleaned,
            is_ai_generated=is_ai,
            ai_probability=round(ai_prob, 4),
            human_probability=round(human_prob, 4),
            confidence=round(confidence, 4),
            verdict=verdict,
            stylometrics=features,
            sentence_analyses=sentence_analyses,
            metadata=metadata,
        )

    def analyze_batch(self, texts: List[str]) -> List[DetectionResult]:
        """Perform vectorized batch analysis across multiple texts.

        Args:
            texts: List of text strings.

        Returns:
            List of DetectionResult instances.
        """
        return [self.analyze(t) for t in texts]


def analyze_text(
    text: str,
    threshold: float = 0.50,
    use_transformer: bool = False,
) -> DetectionResult:
    """Convenience helper for one-line AI text detection.

    Args:
        text: Input text string.
        threshold: Decision boundary probability threshold.
        use_transformer: Whether to invoke neural transformer models.

    Returns:
        Populated DetectionResult instance.

    Example:
        >>> result = analyze_text("Quick test sentence.")
        >>> isinstance(result.ai_probability, float)
        True
    """
    detector = AITextDetector(
        decision_threshold=threshold,
        use_transformer=use_transformer,
    )
    return detector.analyze(text)
