"""Tastle–Wierman ordinal consensus measure (Ponente Sec. IV)."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd


LABEL_TO_ORDINAL = {"negative": 1, "neutral": 2, "positive": 3}


def tastle_wierman_consensus(ordinal_scores: Sequence[int], categories: int = 3) -> float:
    """
    Consensus C = 1 + sum_i p_i * log2(1 - |X_i - mu_X| / dX)

    Returns value in [0, 1]; closer to 1 = stronger consensus.
    """
    scores = np.asarray(list(ordinal_scores), dtype=float)
    scores = scores[~np.isnan(scores)]
    if scores.size == 0:
        return float("nan")
    if scores.size == 1:
        return 1.0

    # probability mass per observed ordinal category present in data
    unique, counts = np.unique(scores, return_counts=True)
    probs = counts / counts.sum()
    mu = float(np.average(unique, weights=probs))
    d_x = float(categories - 1)  # max distance on 1..categories scale
    if d_x <= 0:
        return 1.0

    total = 0.0
    for x_i, p_i in zip(unique, probs):
        deviation = abs(x_i - mu) / d_x
        # numerical guard: log2(1 - 1) undefined; clamp
        term = max(1.0 - deviation, 1e-12)
        total += p_i * np.log2(term)
    return float(1.0 + total)


def labels_to_ordinal(labels: Iterable[str]) -> np.ndarray:
    return np.array([LABEL_TO_ORDINAL.get(str(x).lower(), np.nan) for x in labels])


def consensus_by_group(
    df: pd.DataFrame,
    label_col: str = "sentiment_label",
    group_col: str = "cluster_id",
) -> pd.DataFrame:
    """Compute consensus / polarization flags per cluster or aspect."""
    rows = []
    if group_col not in df.columns:
        scores = labels_to_ordinal(df[label_col])
        c = tastle_wierman_consensus(scores)
        rows.append(
            {
                group_col: "all",
                "n": int(np.sum(~np.isnan(scores))),
                "consensus": c,
                "polarization_flag": bool(c < 0.5) if c == c else False,
                "negative_share": float((df[label_col] == "negative").mean()),
                "neutral_share": float((df[label_col] == "neutral").mean()),
                "positive_share": float((df[label_col] == "positive").mean()),
            }
        )
        return pd.DataFrame(rows)

    for key, group in df.groupby(group_col):
        scores = labels_to_ordinal(group[label_col])
        c = tastle_wierman_consensus(scores)
        rows.append(
            {
                group_col: key,
                "n": int(len(group)),
                "consensus": c,
                "polarization_flag": bool(c < 0.5) if c == c else False,
                "negative_share": float((group[label_col] == "negative").mean()),
                "neutral_share": float((group[label_col] == "neutral").mean()),
                "positive_share": float((group[label_col] == "positive").mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("n", ascending=False)
