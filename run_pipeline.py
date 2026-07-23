"""
Ponente-aligned sentiment analysis pipeline for Pax Silica scraped text.

Implements the session-design / pre-session analytic stack from
Ponente (July 13, 2026 ver. 8), adapted to webscraped TikTok + news:

  Preprocessed CSV → LIT/TNT → (optional) clustering → RoBERTa sentiment
  → ABSA aspect tags → Tastle–Wierman consensus → CSV / summary outputs

Reference models (paper Sec. V):
  cardiffnlp/twitter-roberta-base-sentiment-latest
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.consensus import consensus_by_group
from src.preprocess import build_analysis_text, identify_language, normalize_text
from src.sentiment import (
    DEFAULT_MULTILINGUAL_MODEL,
    DEFAULT_SENTIMENT_MODEL,
    RobertaSentimentAnalyzer,
    aspect_based_sentiment,
)
from src.themes import attach_clusters, label_clusters_keybert

ROOT = Path(__file__).resolve().parent
DATA_PROC = ROOT / "data" / "processed"
DATA_RAW = ROOT / "data" / "raw"
OUT_DIR = ROOT / "outputs"

# Original TikTok scrape schema — kept on all TikTok output tables
TIKTOK_SOURCE_COLS = [
    "source",
    "source_type",
    "post_type",
    "date",
    "url",
    "extracted_text",
    "caption/title",
    "hashtags",
    "uploader",
    "uploader_handle",
    "uploader_classification",
    "like_count",
    "comment_count",
    "share_count",
    "view_count",
    "image_count",
    "image_urls",
]


def load_tiktok(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    out = df.copy()

    # Ensure every expected scrape column exists
    for col in TIKTOK_SOURCE_COLS:
        if col not in out.columns:
            out[col] = pd.NA

    out.insert(0, "response_id", [f"tiktok_{i}" for i in range(len(out))])
    out["cleaned_text"] = [
        build_analysis_text(
            headline=row.get("caption/title"),
            body=row.get("extracted_text"),
            extra=row.get("hashtags"),
        )
        for _, row in out.iterrows()
    ]
    out["language"] = out["cleaned_text"].map(identify_language)
    out["is_valid"] = out["cleaned_text"].str.len() >= 15
    return out


def build_tiktok_labeled(scored: pd.DataFrame) -> pd.DataFrame:
    """sentiment_labeled with full TikTok scrape columns + sentiment fields."""
    labeled = scored[TIKTOK_SOURCE_COLS].copy()
    labeled.insert(0, "id", scored["response_id"].values)
    labeled["cleaned_text"] = scored["cleaned_text"].values
    labeled["sentiment"] = scored["sentiment_label"].values
    labeled["confidence"] = scored["sentiment_confidence"].values
    labeled["sentiment_negative"] = scored["sentiment_negative"].values
    labeled["sentiment_neutral"] = scored["sentiment_neutral"].values
    labeled["sentiment_positive"] = scored["sentiment_positive"].values
    if "cluster_id" in scored.columns:
        labeled["cluster_id"] = scored["cluster_id"].values
    if "theme_label" in scored.columns:
        labeled["theme_label"] = scored["theme_label"].values
    if "language" in scored.columns:
        labeled["language"] = scored["language"].values
    return labeled


def order_tiktok_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Put scrape columns first, then analysis columns."""
    front = [c for c in ["response_id", "id"] + TIKTOK_SOURCE_COLS if c in df.columns]
    rest = [c for c in df.columns if c not in front]
    return df[front + rest]


def load_news(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    rows = []
    for i, row in df.iterrows():
        text = build_analysis_text(
            headline=row.get("title"),
            body=row.get("summary"),
            extra=row.get("content"),
            max_chars=2500,
        )
        rows.append(
            {
                "response_id": f"news_{i}",
                "source": row.get("source", "News"),
                "source_type": "news",
                "date": row.get("published"),
                "url": row.get("url"),
                "headline": row.get("title"),
                "raw_text": row.get("content"),
                "cleaned_text": text,
                "uploader": row.get("author"),
                "like_count": None,
                "comment_count": None,
                "view_count": None,
            }
        )
    out = pd.DataFrame(rows)
    out["language"] = out["cleaned_text"].map(identify_language)
    out["is_valid"] = out["cleaned_text"].str.len() >= 15
    return out


def plot_sentiment_distribution(df: pd.DataFrame, out_path: Path, title: str) -> None:
    order = [o for o in ["negative", "neutral", "positive"] if o in set(df["sentiment_label"])]
    plt.figure(figsize=(7, 4))
    sns.countplot(
        data=df,
        x="sentiment_label",
        hue="sentiment_label",
        order=order,
        hue_order=order,
        palette={"negative": "#c0392b", "neutral": "#7f8c8d", "positive": "#27ae60"},
        legend=False,
    )
    plt.title(title)
    plt.xlabel("Sentiment")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def run_source(
    name: str,
    df: pd.DataFrame,
    analyzer: RobertaSentimentAnalyzer,
    do_clusters: bool,
    do_absa: bool,
    batch_size: int,
) -> dict:
    src_out = OUT_DIR / name
    src_out.mkdir(parents=True, exist_ok=True)

    valid = df[df["is_valid"]].copy()
    dropped = int((~df["is_valid"]).sum())
    print(f"\n=== {name}: {len(valid)} valid / {len(df)} total (dropped {dropped}) ===")

    pre_path = DATA_PROC / f"{name}_preprocessed.csv"
    valid.to_csv(pre_path, index=False, encoding="utf-8")

    if do_clusters and len(valid) >= 8:
        print("Clustering themes (UMAP/HDBSCAN or fallback)...")
        valid = attach_clusters(valid)
        theme_table = label_clusters_keybert(valid)
        theme_table.to_csv(src_out / "theme_labels.csv", index=False, encoding="utf-8")
        valid = valid.merge(theme_table[["cluster_id", "theme_label"]], on="cluster_id", how="left")
    else:
        valid["cluster_id"] = 0
        valid["theme_label"] = "all"

    print("Running RoBERTa sentiment synthesis...")
    scored = analyzer.analyze_dataframe(valid, batch_size=batch_size)
    if name == "tiktok":
        scored = order_tiktok_columns(scored)
    scored.to_csv(src_out / "sentiment_roberta.csv", index=False, encoding="utf-8")

    if name == "tiktok":
        labeled = build_tiktok_labeled(scored)
        labeled_name = "sentiment_labeled.csv"
        labeled_alias = "sentiment_labeled_tiktok.csv"
    else:
        # Ponente-style labeled export for news
        labeled = pd.DataFrame(
            {
                "id": scored["response_id"],
                "source": scored["source"],
                "source_type": scored["source_type"],
                "date": scored["date"],
                "headline": scored["headline"],
                "url": scored["url"],
                "full_text": scored["cleaned_text"],
                "platform": name,
                "sentiment": scored["sentiment_label"],
                "confidence": scored["sentiment_confidence"],
                "notes": scored.apply(
                    lambda r: (
                        f"neg={r.sentiment_negative:.3f};"
                        f"neu={r.sentiment_neutral:.3f};"
                        f"pos={r.sentiment_positive:.3f}"
                    ),
                    axis=1,
                ),
            }
        )
        labeled_name = "sentiment_labeled.csv"
        labeled_alias = None

    labeled.to_csv(src_out / labeled_name, index=False, encoding="utf-8")
    if labeled_alias:
        labeled.to_csv(src_out / labeled_alias, index=False, encoding="utf-8")

    cons = consensus_by_group(scored, group_col="cluster_id")
    if "theme_label" in scored.columns:
        theme_map = scored.groupby("cluster_id")["theme_label"].first()
        cons["theme_label"] = cons["cluster_id"].map(theme_map)
    cons.to_csv(src_out / "consensus_by_cluster.csv", index=False, encoding="utf-8")

    overall = consensus_by_group(scored.assign(cluster_id="all"), group_col="cluster_id")
    overall.to_csv(src_out / "consensus_overall.csv", index=False, encoding="utf-8")

    plot_sentiment_distribution(
        scored,
        src_out / "sentiment_distribution.png",
        f"{name.title()} sentiment — RoBERTa (Ponente Sec. V)",
    )

    absa_path = None
    if do_absa:
        print("Running aspect-tagged sentiment (ABSA lite)...")
        absa = aspect_based_sentiment(analyzer, scored)
        if name == "tiktok":
            meta = scored[["response_id"] + TIKTOK_SOURCE_COLS].drop_duplicates("response_id")
            absa = absa.merge(meta, on="response_id", how="left")
            absa = order_tiktok_columns(absa)
        absa_path = src_out / "absa_aspect_sentiment.csv"
        absa.to_csv(absa_path, index=False, encoding="utf-8")
        aspect_cons = consensus_by_group(absa, group_col="aspect")
        aspect_cons.to_csv(src_out / "consensus_by_aspect.csv", index=False, encoding="utf-8")

    summary = {
        "source": name,
        "n_total": int(len(df)),
        "n_valid": int(len(valid)),
        "n_dropped": dropped,
        "sentiment_counts": scored["sentiment_label"].value_counts().to_dict(),
        "mean_confidence": float(scored["sentiment_confidence"].mean()),
        "overall_consensus": float(overall["consensus"].iloc[0]),
        "language_counts": scored["language"].value_counts().to_dict(),
        "model": analyzer.model_name,
    }
    with open(src_out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ponente sentiment pipeline for Pax Silica")
    p.add_argument(
        "--sources",
        nargs="+",
        default=["tiktok", "news"],
        choices=["tiktok", "news"],
        help="Which corpora to analyze",
    )
    p.add_argument(
        "--model",
        default=DEFAULT_SENTIMENT_MODEL,
        help="Hugging Face sentiment model id",
    )
    p.add_argument(
        "--multilingual",
        action="store_true",
        help=f"Use {DEFAULT_MULTILINGUAL_MODEL} instead of English RoBERTa",
    )
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--no-clusters", action="store_true")
    p.add_argument("--no-absa", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="Optional row cap for quick tests")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PROC.mkdir(parents=True, exist_ok=True)

    model_name = DEFAULT_MULTILINGUAL_MODEL if args.multilingual else args.model
    print(f"Loading model: {model_name}")
    analyzer = RobertaSentimentAnalyzer(model_name=model_name)

    summaries = []

    if "tiktok" in args.sources:
        tiktok_path = DATA_PROC / "tiktok_corpus.csv"
        if not tiktok_path.exists():
            alt = DATA_RAW / "TikTok_Pax_Silica_CSV" / "tiktok_pax_silica.csv"
            if alt.exists():
                tiktok_path = alt
            else:
                raise FileNotFoundError("Run convert_xlsx_to_csv.py first (missing tiktok corpus)")
        tiktok = load_tiktok(tiktok_path)
        if args.limit:
            tiktok = tiktok.head(args.limit)
        summaries.append(
            run_source(
                "tiktok",
                tiktok,
                analyzer,
                do_clusters=not args.no_clusters,
                do_absa=not args.no_absa,
                batch_size=args.batch_size,
            )
        )

    if "news" in args.sources:
        news_path = DATA_PROC / "news_corpus.csv"
        if not news_path.exists():
            alt = DATA_RAW / "PAX_SILICA_WEBSCRAPING_NEWS.csv"
            if alt.exists():
                news_path = alt
            else:
                raise FileNotFoundError("Missing news corpus. Expected PAX_SILICA_WEBSCRAPING_NEWS.csv")
        news = load_news(news_path)
        if args.limit:
            news = news.head(args.limit)
        summaries.append(
            run_source(
                "news",
                news,
                analyzer,
                do_clusters=not args.no_clusters,
                do_absa=not args.no_absa,
                batch_size=args.batch_size,
            )
        )

    with open(OUT_DIR / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nAll outputs written under: {OUT_DIR}")


if __name__ == "__main__":
    main()
