"""RoBERTa / XLM-RoBERTa sentiment synthesis (Ponente Sec. IV–V)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# Ponente Sec. V: cardiffnlp/twitter-roberta-base-sentiment-latest
DEFAULT_SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"

# Ponente Sec. IV ABSA backbone reference
DEFAULT_MULTILINGUAL_MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

LABEL_ORDER = ("negative", "neutral", "positive")

# Pax Silica policy aspects for lightweight ABSA (Ponente Sec. IV aspect level)
DEFAULT_ASPECTS: Dict[str, Sequence[str]] = {
    "sovereignty_security": (
        "sovereignty",
        "national security",
        "military",
        "defense",
        "geopolitics",
        "china",
        "united states",
        "us alliance",
        "war",
    ),
    "data_centers_ai": (
        "data center",
        "data centre",
        "ai",
        "artificial intelligence",
        "hyperscale",
        "semiconductor",
        "chips",
        "silica",
    ),
    "environment_water": (
        "water",
        "environment",
        "climate",
        "pollution",
        "cooling",
        "energy",
        "power",
        "electricity",
    ),
    "economy_jobs": (
        "jobs",
        "economy",
        "investment",
        "employment",
        "growth",
        "business",
        "tarlac",
        "infrastructure",
    ),
    "governance_transparency": (
        "government",
        "policy",
        "moa",
        "transparency",
        "corruption",
        "consultation",
        "public",
        "community",
    ),
}


@dataclass
class SentimentResult:
    label: str
    negative: float
    neutral: float
    positive: float
    confidence: float


class RobertaSentimentAnalyzer:
    """
    Document-level sentiment using a RoBERTa-family classifier.

    Default model matches Ponente Sec. V session-design synthesis:
    cardiffnlp/twitter-roberta-base-sentiment-latest
    """

    def __init__(
        self,
        model_name: str = DEFAULT_SENTIMENT_MODEL,
        device: Optional[str] = None,
        max_length: int = 256,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        self.id2label = {
            int(k): v.lower() for k, v in self.model.config.id2label.items()
        }

    def _scores_to_result(self, probs: np.ndarray) -> SentimentResult:
        score_map = {LABEL_ORDER[i]: 0.0 for i in range(3)}
        for idx, p in enumerate(probs):
            name = self.id2label.get(idx, str(idx)).lower()
            if "neg" in name:
                score_map["negative"] = float(p)
            elif "neu" in name:
                score_map["neutral"] = float(p)
            elif "pos" in name:
                score_map["positive"] = float(p)
        label = max(score_map, key=score_map.get)
        return SentimentResult(
            label=label,
            negative=score_map["negative"],
            neutral=score_map["neutral"],
            positive=score_map["positive"],
            confidence=float(score_map[label]),
        )

    @torch.no_grad()
    def predict_one(self, text: str) -> SentimentResult:
        if not text or not str(text).strip():
            return SentimentResult("neutral", 0.0, 1.0, 0.0, 1.0)
        encoded = self.tokenizer(
            str(text),
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=True,
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        logits = self.model(**encoded).logits[0]
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return self._scores_to_result(probs)

    @torch.no_grad()
    def predict_batch(
        self,
        texts: Iterable[str],
        batch_size: int = 16,
        show_progress: bool = True,
    ) -> List[SentimentResult]:
        texts = list(texts)
        results: List[SentimentResult] = []
        iterator = range(0, len(texts), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc=f"Sentiment ({self.model_name.split('/')[-1]})")

        for start in iterator:
            batch = [str(t) if t is not None else "" for t in texts[start : start + batch_size]]
            # empty strings -> neutral without model call noise
            nonempty_idx = [i for i, t in enumerate(batch) if t.strip()]
            batch_results: List[Optional[SentimentResult]] = [None] * len(batch)
            for i, t in enumerate(batch):
                if not t.strip():
                    batch_results[i] = SentimentResult("neutral", 0.0, 1.0, 0.0, 1.0)

            if nonempty_idx:
                nonempty = [batch[i] for i in nonempty_idx]
                encoded = self.tokenizer(
                    nonempty,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.max_length,
                    padding=True,
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                logits = self.model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                for local_i, row in zip(nonempty_idx, probs):
                    batch_results[local_i] = self._scores_to_result(row)

            results.extend(batch_results)  # type: ignore[arg-type]
        return results

    def analyze_dataframe(
        self,
        df: pd.DataFrame,
        text_col: str = "cleaned_text",
        id_col: str = "response_id",
        batch_size: int = 16,
    ) -> pd.DataFrame:
        """
        Ponente Sec. V output schema:
        response_id, cleaned_text, sentiment_label, negative/neutral/positive scores.
        """
        texts = df[text_col].fillna("").astype(str).tolist()
        preds = self.predict_batch(texts, batch_size=batch_size)
        out = df.copy()
        out["sentiment_label"] = [p.label for p in preds]
        out["sentiment_negative"] = [p.negative for p in preds]
        out["sentiment_neutral"] = [p.neutral for p in preds]
        out["sentiment_positive"] = [p.positive for p in preds]
        out["sentiment_confidence"] = [p.confidence for p in preds]
        preferred = [
            id_col,
            text_col,
            "sentiment_label",
            "sentiment_negative",
            "sentiment_neutral",
            "sentiment_positive",
            "sentiment_confidence",
        ]
        cols = [c for c in preferred if c in out.columns] + [
            c for c in out.columns if c not in preferred
        ]
        return out[cols]


def extract_aspects(text: str, aspects: Dict[str, Sequence[str]] = None) -> List[str]:
    """Return aspect keys whose cue terms appear in text (case-insensitive)."""
    aspects = aspects or DEFAULT_ASPECTS
    lowered = (text or "").lower()
    found = []
    for name, cues in aspects.items():
        if any(cue in lowered for cue in cues):
            found.append(name)
    return found


def aspect_based_sentiment(
    analyzer: RobertaSentimentAnalyzer,
    df: pd.DataFrame,
    text_col: str = "cleaned_text",
    id_col: str = "response_id",
    aspects: Dict[str, Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Lightweight ABSA: for each detected aspect, score the full text
    (Ponente Sec. IV aspect-level framing; uses the loaded RoBERTa/XLM model).
    """
    aspects = aspects or DEFAULT_ASPECTS
    rows = []
    texts = df[text_col].fillna("").astype(str).tolist()
    ids = df[id_col].tolist() if id_col in df.columns else list(range(len(df)))
    preds = analyzer.predict_batch(texts, show_progress=True)

    for resp_id, text, pred in zip(ids, texts, preds):
        found = extract_aspects(text, aspects)
        if not found:
            rows.append(
                {
                    "response_id": resp_id,
                    "aspect": "overall",
                    "sentiment_label": pred.label,
                    "sentiment_negative": pred.negative,
                    "sentiment_neutral": pred.neutral,
                    "sentiment_positive": pred.positive,
                    "sentiment_confidence": pred.confidence,
                    "cleaned_text": text,
                }
            )
            continue
        for aspect in found:
            rows.append(
                {
                    "response_id": resp_id,
                    "aspect": aspect,
                    "sentiment_label": pred.label,
                    "sentiment_negative": pred.negative,
                    "sentiment_neutral": pred.neutral,
                    "sentiment_positive": pred.positive,
                    "sentiment_confidence": pred.confidence,
                    "cleaned_text": text,
                }
            )
    return pd.DataFrame(rows)
