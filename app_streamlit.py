"""Streamlit sentiment dashboard (Ponente Sec. V visualization layer)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

OUT = Path(__file__).resolve().parent / "outputs"

st.set_page_config(page_title="Ponente · Pax Silica Sentiment", layout="wide")
st.title("Ponente session-design dashboard")
st.caption("RoBERTa sentiment synthesis for Pax Silica webscraped corpora")

sources = [p.name for p in OUT.iterdir() if p.is_dir()] if OUT.exists() else []
if not sources:
    st.warning("No outputs yet. Run: python convert_xlsx_to_csv.py && python run_pipeline.py")
    st.stop()

source = st.sidebar.selectbox("Corpus", sources)
base = OUT / source

sent_path = base / "sentiment_roberta.csv"
if not sent_path.exists():
    st.error(f"Missing {sent_path}")
    st.stop()

df = pd.read_csv(sent_path)
st.subheader(f"{source} · {len(df)} responses")

c1, c2, c3, c4 = st.columns(4)
counts = df["sentiment_label"].value_counts()
c1.metric("Negative", int(counts.get("negative", 0)))
c2.metric("Neutral", int(counts.get("neutral", 0)))
c3.metric("Positive", int(counts.get("positive", 0)))
c4.metric("Mean confidence", f"{df['sentiment_confidence'].mean():.3f}")

st.bar_chart(counts.reindex(["negative", "neutral", "positive"]).fillna(0))

img = base / "sentiment_distribution.png"
if img.exists():
    st.image(str(img))

cons = base / "consensus_by_cluster.csv"
if cons.exists():
    st.subheader("Consensus by cluster (Tastle–Wierman)")
    st.dataframe(pd.read_csv(cons), use_container_width=True)

absa = base / "absa_aspect_sentiment.csv"
if absa.exists():
    st.subheader("Aspect-tagged sentiment")
    absa_df = pd.read_csv(absa)
    st.dataframe(
        absa_df.groupby(["aspect", "sentiment_label"]).size().unstack(fill_value=0),
        use_container_width=True,
    )

st.subheader("Sample rows")
preview_cols = [
    c
    for c in [
        "response_id",
        "caption/title",
        "headline",
        "uploader_handle",
        "like_count",
        "view_count",
        "sentiment_label",
        "sentiment",
        "sentiment_confidence",
        "confidence",
        "theme_label",
        "cleaned_text",
    ]
    if c in df.columns
]
st.dataframe(df[preview_cols].head(50), use_container_width=True)
