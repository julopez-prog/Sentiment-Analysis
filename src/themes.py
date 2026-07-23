"""Theme discovery via TF-IDF + HDBSCAN (Ponente Sec. IV/V clustering layer)."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def _try_import_hdbscan():
    try:
        import hdbscan

        return hdbscan
    except ImportError:
        return None


def _try_import_umap():
    try:
        import umap

        return umap
    except ImportError:
        return None


def cluster_texts(
    texts: List[str],
    min_cluster_size: int = 5,
    n_neighbors: int = 15,
    n_components: int = 5,
    random_state: int = 42,
) -> Tuple[np.ndarray, Optional[object]]:
    """
    Embed with TF-IDF (lightweight stand-in when LaBSE is unavailable),
    reduce with UMAP if installed, cluster with HDBSCAN.
    Unclustered points get label -1 (minority/outlier retention).
    """
    if len(texts) == 0:
        return np.array([], dtype=int), None

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=1,
        stop_words="english",
    )
    X = vectorizer.fit_transform(texts)

    umap_mod = _try_import_umap()
    hdbscan_mod = _try_import_hdbscan()

    if umap_mod is not None and X.shape[0] >= 5:
        reducer = umap_mod.UMAP(
            n_neighbors=min(n_neighbors, max(2, X.shape[0] - 1)),
            n_components=min(n_components, X.shape[0] - 1),
            metric="cosine",
            random_state=random_state,
        )
        embedding = reducer.fit_transform(X)
    else:
        # fallback: truncated SVD-like dense via toarray for small corpora
        embedding = X.toarray()

    if hdbscan_mod is not None and X.shape[0] >= min_cluster_size:
        clusterer = hdbscan_mod.HDBSCAN(
            min_cluster_size=min(min_cluster_size, max(2, X.shape[0] // 10)),
            metric="euclidean",
            cluster_selection_method="eom",
        )
        labels = clusterer.fit_predict(embedding)
        return labels, vectorizer

    # fallback k-means-ish via simple hash buckets if HDBSCAN missing
    from sklearn.cluster import MiniBatchKMeans

    k = max(2, min(8, X.shape[0] // 10 or 2))
    km = MiniBatchKMeans(n_clusters=k, random_state=random_state, n_init=3)
    labels = km.fit_predict(X)
    return labels, vectorizer


def label_clusters_keybert(
    df: pd.DataFrame,
    text_col: str = "cleaned_text",
    cluster_col: str = "cluster_id",
    top_n: int = 3,
) -> pd.DataFrame:
    """KeyBERT-style cluster labels; falls back to TF-IDF top terms."""
    try:
        from keybert import KeyBERT

        kw_model = KeyBERT()
        use_keybert = True
    except Exception:
        kw_model = None
        use_keybert = False

    rows = []
    for cluster_id, group in df.groupby(cluster_col):
        docs = " ".join(group[text_col].fillna("").astype(str).tolist())
        if not docs.strip():
            label = "empty"
        elif use_keybert:
            keywords = kw_model.extract_keywords(
                docs, keyphrase_ngram_range=(1, 2), stop_words="english", top_n=top_n
            )
            label = ", ".join(k for k, _ in keywords) if keywords else f"cluster_{cluster_id}"
        else:
            vec = TfidfVectorizer(max_features=20, ngram_range=(1, 2), stop_words="english")
            try:
                m = vec.fit_transform([docs])
                terms = np.array(vec.get_feature_names_out())
                scores = np.asarray(m.sum(axis=0)).ravel()
                top = terms[scores.argsort()[::-1][:top_n]]
                label = ", ".join(top.tolist()) if len(top) else f"cluster_{cluster_id}"
            except ValueError:
                label = f"cluster_{cluster_id}"

        rows.append(
            {
                "cluster_id": cluster_id,
                "theme_label": label,
                "n_docs": len(group),
                "is_outlier_cluster": int(cluster_id) == -1,
            }
        )
    return pd.DataFrame(rows).sort_values("n_docs", ascending=False)


def attach_clusters(df: pd.DataFrame, text_col: str = "cleaned_text") -> pd.DataFrame:
    texts = df[text_col].fillna("").astype(str).tolist()
    labels, _ = cluster_texts(texts)
    out = df.copy()
    out["cluster_id"] = labels
    return out
