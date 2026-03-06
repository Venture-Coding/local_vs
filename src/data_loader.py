"""
data_loader.py — Load and preprocess the ANZSIC master CSV.
"""
import re
import pandas as pd
from pathlib import Path


def load_anzsic(csv_path: str | Path) -> pd.DataFrame:
    """
    Load anzsic_master.csv and build the derived 'search_text' and
    'display_label' columns used by both embedding and BM25 indexing.

    Hierarchy (broadest → finest):
        division → subdivision → group → class → anzsic_code

    search_text concatenates all levels so embeddings capture full context:
        "{anzsic_desc} | {class_desc} | {group_desc} | {subdivision_desc}
         | {division_desc} | excludes: {class_exclusions}"
    """
    df = pd.read_csv(csv_path)

    # ── Clean each text column ─────────────────────────────────────────────────
    text_cols = ["anzsic_desc", "class_desc", "group_desc",
                 "subdivision_desc", "division_desc", "class_exclusions"]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()

    # ── Build rich search_text ─────────────────────────────────────────────────
    def build_search_text(row: pd.Series) -> str:
        parts = [
            row.get("anzsic_desc", ""),
            row.get("class_desc", ""),
            row.get("group_desc", ""),
            row.get("subdivision_desc", ""),
            row.get("division_desc", ""),
        ]
        excl = row.get("class_exclusions", "").strip()
        body = " | ".join(p for p in parts if p)
        if excl:
            body += f" | excludes: {excl}"
        return _clean(body)

    df["search_text"] = df.apply(build_search_text, axis=1)

    # ── Human-readable display label ──────────────────────────────────────────
    df["display_label"] = (
        df["anzsic_code"].astype(str) + " — " + df["anzsic_desc"].astype(str)
    )

    # ── Ensure metadata codes are strings ────────────────────────────────────
    for col in ["class_code", "group_code", "subdivision_code", "division_code"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    return df.reset_index(drop=True)


def _clean(text: str) -> str:
    """Lowercase, collapse whitespace, strip noise for BM25 tokenisation."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s\|\-\/\.]", " ", text)
    return re.sub(r"\s+", " ", text)
