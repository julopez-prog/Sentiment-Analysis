<<<<<<< HEAD
# Pax Silica · Ponente Sentiment Analysis

Workspace for converting Pax Silica webscraped Excel/CSV corpora and running the **Ponente** pre-session / session-design sentiment stack described in:

`Ponente-July-13-2026-ver-8.pdf`

## Paper workflow mapped here

| Ponente stage | Implementation |
|---|---|
| LIT / TNT (Sec. IV) | `src/preprocess.py` — language ID + text normalization |
| Clustering / themes (Sec. IV–V) | `src/themes.py` — TF-IDF → UMAP → HDBSCAN (+ KeyBERT labels when available) |
| RoBERTa sentiment synthesis (Sec. V) | `src/sentiment.py` — `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| ABSA aspect tags (Sec. IV) | aspect cue matching + RoBERTa scores |
| Consensus check (Sec. IV) | `src/consensus.py` — Tastle–Wierman ordinal consensus |
| Streamlit viz (Sec. V) | `app_streamlit.py` |

## Setup

```bash
cd SENTIMENT_ANALYSIS
python -m pip install -r requirements.txt
```

## Convert Excel → CSV

```bash
python convert_xlsx_to_csv.py
```

Writes sheet-level CSVs under `data/raw/` and analysis aliases under `data/processed/`.

**Important:** `News_Pax_Silica_CSV.xlsx` currently contains the same TikTok table as `TikTok_Pax_Silica_CSV.xlsx`. The pipeline therefore uses `PAX_SILICA_WEBSCRAPING_NEWS.csv` as the real news corpus.

## Run sentiment model

```bash
# Full TikTok + news run
python run_pipeline.py

# Quick smoke test
python run_pipeline.py --limit 20 --no-clusters

# Multilingual XLM-RoBERTa variant
python run_pipeline.py --multilingual
```

Outputs land in `outputs/tiktok/` and `outputs/news/`:

- `sentiment_roberta.csv` — full probability scores
- `sentiment_labeled.csv` — Ponente-style labeled export
- `absa_aspect_sentiment.csv` — aspect-tagged rows
- `consensus_*.csv` — consensus / polarization flags
- `sentiment_distribution.png`
- `summary.json`

## Dashboard

```bash
streamlit run app_streamlit.py
```
=======
# Sentiment-Analysis
Ponente-based model used in Pax Slica samples
>>>>>>> 58b8a52195618c2a82dcf279ab4519753d921729
