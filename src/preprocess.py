"""LIT/TNT-style language identification and text normalization (Ponente Sec. IV)."""

from __future__ import annotations

import re
import unicodedata
from typing import Optional, Tuple

try:
    from langdetect import DetectorFactory, LangDetectException, detect

    DetectorFactory.seed = 0
except ImportError:  # pragma: no cover
    detect = None
    LangDetectException = Exception


_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@[A-Za-z0-9_\.]+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_WHITESPACE_RE = re.compile(r"\s+")
_COOKIE_NOISE = re.compile(
    r"we use cookies.*?find out more\.?\s*",
    re.IGNORECASE | re.DOTALL,
)
_AGREE_NOISE = re.compile(r"\bi agree\b", re.IGNORECASE)


def identify_language(text: str) -> str:
    """Estimate language code (en/tl/unknown). Ponente LIT stage."""
    if not text or not str(text).strip():
        return "unknown"
    if detect is None:
        return "unknown"
    try:
        return detect(str(text))
    except LangDetectException:
        return "unknown"


def normalize_text(text: str, keep_hashtag_words: bool = True) -> str:
    """Lightweight TNT: unicode normalize, strip URLs/mentions/noise, collapse space."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = _COOKIE_NOISE.sub(" ", text)
    text = _AGREE_NOISE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    if keep_hashtag_words:
        text = _HASHTAG_RE.sub(r"\1", text)
    else:
        text = _HASHTAG_RE.sub(" ", text)
    text = text.replace("\u200b", " ").replace("\ufeff", " ")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def prepare_response(
    text: str,
    min_chars: int = 15,
) -> Tuple[str, str, bool]:
    """
    Return (cleaned_text, language, is_valid).

    Invalid = empty/very short after normalization (Ponente Sec. V filter rule).
    """
    cleaned = normalize_text(text)
    lang = identify_language(cleaned) if cleaned else "unknown"
    valid = len(cleaned) >= min_chars
    return cleaned, lang, valid


def build_analysis_text(
    headline: Optional[str] = None,
    body: Optional[str] = None,
    extra: Optional[str] = None,
    max_chars: int = 2000,
) -> str:
    """Combine caption/title + body/comments into one analysis unit."""
    parts = []
    for part in (headline, body, extra):
        if part is None:
            continue
        s = str(part).strip()
        if s and s.lower() != "nan":
            parts.append(s)
    combined = " ".join(parts)
    cleaned = normalize_text(combined)
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0]
    return cleaned
