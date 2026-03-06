"""
rrf.py — Reciprocal Rank Fusion.

RRF(d) = Σ  1 / (k + rank_r(d))   for each ranking r
"""
from collections import defaultdict
import pandas as pd


def reciprocal_rank_fusion(
    ranked_lists: list[pd.DataFrame],
    id_col: str = "anzsic_code",
    rank_cols: list[str] | None = None,
    k: int = 60,
    top_n: int = 10,
) -> pd.DataFrame:
    """
    Merge ranked DataFrames using Reciprocal Rank Fusion.

    Args:
        ranked_lists : list of DataFrames each containing id_col
        id_col       : document identifier column
        rank_cols    : rank column name per DataFrame (1-based); if None uses row order
        k            : RRF smoothing constant (default 60)
        top_n        : number of fused results to return

    Returns:
        DataFrame sorted by rrf_score descending, index = 1-based final rank.
    """
    rrf_scores: dict[str, float] = defaultdict(float)
    doc_meta: dict[str, dict] = {}

    for i, df_r in enumerate(ranked_lists):
        rank_col = rank_cols[i] if (rank_cols and i < len(rank_cols)) else None
        for pos, (_, row) in enumerate(df_r.iterrows(), start=1):
            doc_id = str(row[id_col])
            rank   = int(row[rank_col]) if rank_col and rank_col in row else pos
            rrf_scores[doc_id] += 1.0 / (k + rank)
            if doc_id not in doc_meta:
                doc_meta[doc_id] = {
                    "anzsic_desc":   row.get("anzsic_desc", ""),
                    "class_code":    row.get("class_code", ""),
                    "group_code":    row.get("group_code", ""),
                    "division_code": row.get("division_code", ""),
                    "search_text":   row.get("search_text", ""),
                }

    fused = pd.DataFrame([
        {"anzsic_code": code, "rrf_score": score, **doc_meta[code]}
        for code, score in rrf_scores.items()
    ])
    fused = (fused
             .sort_values("rrf_score", ascending=False)
             .head(top_n)
             .reset_index(drop=True))
    fused.index = fused.index + 1
    fused.index.name = "rank_rrf"
    return fused
