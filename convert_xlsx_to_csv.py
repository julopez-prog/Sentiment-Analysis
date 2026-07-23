"""
Convert Pax Silica Excel workbooks into analysis-ready CSV files.

Sources (parent WEBSCRAPING folder):
  - TikTok_Pax_Silica_CSV.xlsx
  - News_Pax_Silica_CSV.xlsx

Note: As of conversion time, News_Pax_Silica_CSV.xlsx contains the same
TikTok corpus as TikTok_Pax_Silica_CSV.xlsx. Real news articles are also
copied from PAX_SILICA_WEBSCRAPING_NEWS.csv when present.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

XLSX_FILES = [
    PARENT / "TikTok_Pax_Silica_CSV.xlsx",
    PARENT / "News_Pax_Silica_CSV.xlsx",
]
NEWS_CSV = PARENT / "PAX_SILICA_WEBSCRAPING_NEWS.csv"
REDDIT_CSV = PARENT / "PAX_SILICA_WEBSCRAPING_REDDIT.csv"


def convert_workbook(xlsx_path: Path, out_dir: Path) -> list[Path]:
    stem = xlsx_path.stem
    book_dir = out_dir / stem
    book_dir.mkdir(parents=True, exist_ok=True)
    written = []
    xl = pd.ExcelFile(xlsx_path)
    for sheet in xl.sheet_names:
        df = pd.read_excel(xlsx_path, sheet_name=sheet)
        out = book_dir / f"{sheet}.csv"
        df.to_csv(out, index=False, encoding="utf-8")
        written.append(out)
        print(f"  wrote {out.name}  rows={len(df)} cols={len(df.columns)}")
    return written


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Converting Excel workbooks -> CSV")
    for xlsx in XLSX_FILES:
        if not xlsx.exists():
            print(f"MISSING: {xlsx}")
            continue
        print(f"\n{xlsx.name}")
        dest = RAW_DIR / xlsx.name
        shutil.copy2(xlsx, dest)
        convert_workbook(xlsx, RAW_DIR)

    # Also stage existing news/reddit CSVs for the sentiment pipeline
    for src in (NEWS_CSV, REDDIT_CSV):
        if src.exists():
            dst = RAW_DIR / src.name
            shutil.copy2(src, dst)
            print(f"\nCopied {src.name} -> data/raw/")

    # Friendly aliases for the main analysis sheets
    tiktok_main = RAW_DIR / "TikTok_Pax_Silica_CSV" / "tiktok_pax_silica.csv"
    if tiktok_main.exists():
        alias = PROCESSED_DIR / "tiktok_corpus.csv"
        pd.read_csv(tiktok_main).to_csv(alias, index=False, encoding="utf-8")
        print(f"\nAlias: {alias}")

    news_src = RAW_DIR / "PAX_SILICA_WEBSCRAPING_NEWS.csv"
    if news_src.exists():
        alias = PROCESSED_DIR / "news_corpus.csv"
        pd.read_csv(news_src).to_csv(alias, index=False, encoding="utf-8")
        print(f"Alias: {alias}")

    print("\nDone.")


if __name__ == "__main__":
    main()
