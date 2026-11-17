"""Transformer sequence classification backend for AI text detection.

Provides a PyTorch and Hugging Face Transformers interface for deep neural
detection, with automatic device dispatch (CUDA / Apple Silicon MPS / CPU)
and resilient fallback when weights or deep-learning dependencies are missing.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ai_text_detector.models.base import BaseDetectorModel

logger = logging.getLogger(__name__)


class BERTClassifier(BaseDetectorModel):
    """Sequence classifier based on fine-tuned transformer architectures."""

    def __init__(
        self,
        model_name_or_path: str = "bert-base-uncased",
        max_length: int = 128,
        device: Optional[str] = None,
    ) -> None:
        """Initialize the transformer classifier.

        Args:
            model_name_or_path: Hugging Face model identifier or path to local checkpoint.
            max_length: Maximum token sequence length for truncation and padding.
            device: Specific hardware device ('cuda', 'mps', 'cpu', or None for auto).
        """
        self.model_name_or_path: str = model_name_or_path
        self.max_length: int = max_length
        self.requested_device: Optional[str] = device

        self._tokenizer: Any = None
        self._model: Any = None
        self._is_ready: bool = False

    def load_model(self) -> bool:
        """Attempt to load tokenizer and model weights from disk or HF Hub.

        Returns:
            True if model was successfully initialized; False on failure or
            missing dependencies.
        """
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            # Determine best available execution device
            if self.requested_device:
                target_device = torch.device(self.requested_device)
            elif torch.cuda.is_available():
                target_device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                target_device = torch.device("mps")
            else:
                target_device = torch.device("cpu")

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name_or_path
            )
            self._model.to(target_device)
            self._model.eval()
            self._is_ready = True
            logger.info(
                "Successfully initialized transformer classifier on %s", target_device
            )
            return True
        except Exception as exc:
            logger.warning(
                "Unable to load neural model '%s' (%s). Falling back to heuristic mode.",
                self.model_name_or_path,
                exc,
            )
            self._is_ready = False
            return False

    @property
    def is_ready(self) -> bool:
        """Check if PyTorch model is initialized and ready for inference."""
        return self._is_ready

    def predict_probability(self, text: str) -> float:
        """Compute AI probability using the fine-tuned BERT transformer.

        Args:
            text: Input text string to classify.

        Returns:
            Float probability in [0.0, 1.0] for the AI-generated class.
        """
        if not self._is_ready:
            # If not initialized, attempt lazy loading once
            if not self.load_model():
                # Neutral fallback when neural backend is unavailable
                return 0.50

        import torch

        assert self._tokenizer is not None
        assert self._model is not None

        inputs = self._tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        target_device = next(self._model.parameters()).device
        inputs = {k: v.to(target_device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            ai_prob = float(probs[0][1].item())

        return ai_prob

    def predict_batch(self, texts: List[str]) -> List[float]:
        """Compute AI probabilities for a batch of input texts.

        Args:
            texts: List of text strings.

        Returns:
            List of probabilities in [0.0, 1.0].
        """
        if not texts:
            return []

        if not self._is_ready:
            if not self.load_model():
                return [0.50 for _ in texts]

        import torch

        assert self._tokenizer is not None
        assert self._model is not None

        inputs = self._tokenizer(
            texts,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        target_device = next(self._model.parameters()).device
        inputs = {k: v.to(target_device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            ai_probs = [float(p[1].item()) for p in probs]

        return ai_probs
