"""
build_training_data.py
======================
Builds Phase 1 (gold evaluation) and Phase 2 (training pairs) datasets
from data/anzsic_mappings_DRAFT_1.csv.

Outputs to training_data/:
  gold_eval.json          - Expert-confirmed query → code(s) ground-truth for evaluation
  positive_pairs.jsonl    - (query, anzsic_text) pairs confirmed correct by expert
  hard_negatives.jsonl    - (anchor, positive, negative) triplets from expert corrections
  training_pairs.jsonl    - Binary-labelled sentence pairs for contrastive training
  dataset_stats.json      - Summary statistics across all outputs

Column reality (CSV header names are misleading due to insertion of processed_text col):
  processed_text  →  actual comma-separated 6-digit ANZSIC codes
  code_6_digit    →  actual ANZSIC description text (names)
  name_6_digit    →  actual expert/reviewer Comments
  Comments        →  Finity duplicate of name_6_digit (mostly identical)
  Finity Comments →  mostly empty
"""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT          = Path(__file__).resolve().parent.parent
MAPPINGS_CSV  = ROOT / "data" / "anzsic_mappings_DRAFT_1.csv"
MASTER_CSV    = ROOT / "data" / "anzsic_master.csv"
OUT_DIR       = ROOT / "training_data"
OUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_master_lookup(master_path: Path) -> dict[str, str]:
    """
    Build a {numeric_6digit_code: anzsic_desc} lookup from anzsic_master.csv.

    anzsic_code format: "A0111_01"
      → strip letter prefix and underscore → "011101"  (6-digit numeric)
    """
    master = pd.read_csv(master_path)
    lookup: dict[str, str] = {}
    for _, row in master.iterrows():
        raw = str(row["anzsic_code"]).strip()   # e.g. "A0111_01"
        if len(raw) >= 8 and raw[0].isalpha() and "_" in raw:
            # "A0111_01" → "011101"
            parts = raw.split("_")
            numeric = parts[0][1:] + parts[1]   # drop letter, concat suffix
            lookup[numeric] = str(row["anzsic_desc"]).strip()
    return lookup


def parse_codes(raw: str) -> list[str]:
    """Split a comma-separated code string like '412904, 671234' into ['412904','671234']."""
    if not raw or pd.isna(raw):
        return []
    return [c.strip() for c in str(raw).split(",") if c.strip().isdigit()]


def resolve_names(codes: list[str], master_lookup: dict[str, str],
                  fallback_names_str: str) -> list[str]:
    """
    Return the ANZSIC description for each code.
    Falls back to raw fallback_names_str (split by ';' heuristic) if master is missing.
    """
    resolved = []
    for code in codes:
        if code in master_lookup:
            resolved.append(master_lookup[code])
        else:
            resolved.append(f"[UNKNOWN: {code}]")

    # If ALL lookups failed, attempt a naive split of the fallback string
    if all(n.startswith("[UNKNOWN") for n in resolved) and fallback_names_str:
        # names in the CSV are comma-separated but names themselves contain commas;
        # best effort: return the full string as one name
        return [str(fallback_names_str).strip()]
    return resolved


def extract_codes_from_comment(text: str) -> list[str]:
    """
    Extract 6-digit or 4-digit ANZSIC codes suggested in a comment.
    Patterns handled:
      - bare 6-digit:  349411
      - bare 4-digit:  4272  (class code prefix)
      - ANZSIC format: L6712_25  → "671225"
    """
    if not text or pd.isna(text):
        return []
    text = str(text)
    codes: list[str] = []

    # 6-digit explicit codes  e.g. "349411"
    for m in re.finditer(r"\b(\d{6})\b", text):
        codes.append(m.group(1))

    # ANZSIC label format  e.g. "L6712_25" → "671225"
    for m in re.finditer(r"[A-Z](\d{4})_(\d{2})", text):
        codes.append(m.group(1) + m.group(2))

    # 4-digit class codes only if no 6-digit codes found
    if not codes:
        for m in re.finditer(r"\b(\d{4})\b", text):
            codes.append(m.group(1))

    return list(dict.fromkeys(codes))  # deduplicate, preserve order


def classify_comment(comment: str) -> str:
    """
    Return one of: 'gold' | 'correction' | 'ambiguous' | 'unlabelled'
    """
    if not comment or pd.isna(comment) or str(comment).strip() == "":
        return "unlabelled"
    c = str(comment).strip().upper()
    if re.fullmatch(r"O\.?K\.?A?\.?Y?\.?|OK", c):
        return "gold"
    if re.match(r"(?i)^okay[.,!]?$|^ok[.,!]?$", c.strip()):
        return "gold"
    correction_signals = [
        "should be", "would", "not necessarily", "incorrect", "wrong",
        "rather than", "suggest", "pick one", "default", "why the difference",
        "concerns me", "difficult to classify",
    ]
    if any(sig in c.lower() for sig in correction_signals):
        return "correction"
    return "ambiguous"


def build_query(row: pd.Series) -> str:
    """Use business_description as the primary query text."""
    return str(row["business_description"]).strip()


# ---------------------------------------------------------------------------
# Phase 1 — Gold Evaluation Dataset
# ---------------------------------------------------------------------------

def build_gold_eval(df: pd.DataFrame, master_lookup: dict) -> list[dict]:
    """
    Returns a list of evaluation entries where the expert confirmed the mapping
    was correct (comment ≈ 'OKAY').
    Deduplicates on (query, frozenset of codes).
    """
    gold: list[dict] = []
    seen: set = set()

    for _, row in df.iterrows():
        comment = row["name_6_digit"]          # actual expert comment column
        label = classify_comment(comment)
        if label != "gold":
            continue

        codes = parse_codes(row["processed_text"])   # actual codes column
        if not codes:
            continue

        query = build_query(row)
        dedup_key = (query.upper(), frozenset(codes))
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        names = resolve_names(codes, master_lookup, row["code_6_digit"])

        gold.append({
            "id": int(row["id"]) if not pd.isna(row["id"]) else None,
            "query": query,
            "expected_codes": codes,
            "expected_names": names,
            "has_multiple_codes": len(codes) > 1,
            "confidence": "gold",
        })

    return gold


# ---------------------------------------------------------------------------
# Phase 2a — Positive Pairs
# ---------------------------------------------------------------------------

def build_positive_pairs(df: pd.DataFrame, master_lookup: dict) -> list[dict]:
    """
    One (query, positive_anzsic_text) entry per confirmed-correct (row, code) pair.
    Only uses rows the expert marked OKAY.
    """
    pairs: list[dict] = []
    seen: set = set()

    for _, row in df.iterrows():
        comment = row["name_6_digit"]
        if classify_comment(comment) != "gold":
            continue

        codes = parse_codes(row["processed_text"])
        if not codes:
            continue

        query = build_query(row)
        names = resolve_names(codes, master_lookup, row["code_6_digit"])

        for code, name in zip(codes, names):
            if name.startswith("[UNKNOWN"):
                continue
            key = (query.upper(), code)
            if key in seen:
                continue
            seen.add(key)
            pairs.append({
                "query": query,
                "positive": name,
                "anzsic_code": code,
            })

    return pairs


# ---------------------------------------------------------------------------
# Phase 2b — Hard Negatives (triplets from expert corrections)
# ---------------------------------------------------------------------------

def build_hard_negatives(df: pd.DataFrame, master_lookup: dict) -> list[dict]:
    """
    Two flavours of hard negatives extracted from expert corrections:

    Case A — Expert says 'pick just one X' from a set of assigned codes:
      anchor   = business_description
      positive = name of the one suggested code X
      negative = name of each of the other assigned codes (not X)

    Case B — Expert says 'should be Y' (a completely different code):
      anchor   = business_description
      positive = name of the suggested code Y (from master)
      negative = name(s) of the originally assigned wrong code(s)
    """
    triplets: list[dict] = []

    for _, row in df.iterrows():
        comment = str(row["name_6_digit"]) if not pd.isna(row["name_6_digit"]) else ""
        if classify_comment(comment) != "correction":
            continue

        anchor      = build_query(row)
        assigned    = parse_codes(row["processed_text"])
        assigned_names = resolve_names(assigned, master_lookup, row["code_6_digit"])

        # -- Extract codes suggested by the expert in their comment --
        suggested = extract_codes_from_comment(comment)
        # Only keep suggestions that are in master (6-digit), ignore 4-digit class codes
        # unless they can be expanded
        suggested_in_master = [c for c in suggested if c in master_lookup]

        # ----- Case A: assigned has multiple codes, expert suggests picking one -----
        pick_signals = ["pick one", "just pick", "default to", "would default",
                        "would pick", "just one anzsic"]
        is_case_a = (
            len(assigned) > 1
            and any(sig in comment.lower() for sig in pick_signals)
            and suggested_in_master
        )

        if is_case_a:
            for pos_code in suggested_in_master:
                pos_name = master_lookup[pos_code]
                for neg_code, neg_name in zip(assigned, assigned_names):
                    if neg_code == pos_code or neg_name.startswith("[UNKNOWN"):
                        continue
                    triplets.append({
                        "anchor":   anchor,
                        "positive": pos_name,
                        "positive_code": pos_code,
                        "negative": neg_name,
                        "negative_code": neg_code,
                        "source":   "case_a_pick_one",
                        "comment":  textwrap.shorten(comment, 120),
                    })
            continue   # don't double-count as Case B

        # ----- Case B: expert suggests a completely different code -----
        should_signals = ["should be", "anzsic should be", "use anzsic", "use the"]
        is_case_b = (
            any(sig in comment.lower() for sig in should_signals)
            and suggested_in_master
        )

        if is_case_b:
            for pos_code in suggested_in_master:
                if pos_code in assigned:
                    continue   # already assigned; skip (not a correction)
                pos_name = master_lookup[pos_code]
                for neg_code, neg_name in zip(assigned, assigned_names):
                    if neg_name.startswith("[UNKNOWN"):
                        continue
                    triplets.append({
                        "anchor":   anchor,
                        "positive": pos_name,
                        "positive_code": pos_code,
                        "negative": neg_name,
                        "negative_code": neg_code,
                        "source":   "case_b_should_be",
                        "comment":  textwrap.shorten(comment, 120),
                    })

    return triplets


# ---------------------------------------------------------------------------
# Phase 2c — Binary-labelled Training Pairs (for CosineSimilarity / Contrastive loss)
# ---------------------------------------------------------------------------

def build_training_pairs(
    positive_pairs: list[dict],
    hard_negatives: list[dict],
) -> list[dict]:
    """
    Combine positive pairs (label=1.0) and hard negatives (label=0.0)
    into a unified binary-labelled format compatible with sentence-transformers
    CosineSimilarityLoss / ContrastiveLoss.
    """
    pairs: list[dict] = []
    seen: set = set()

    # Positives
    for p in positive_pairs:
        key = (p["query"].upper(), p["positive"].upper(), 1)
        if key in seen:
            continue
        seen.add(key)
        pairs.append({
            "sentence1": p["query"],
            "sentence2": p["positive"],
            "label": 1.0,
        })

    # Hard negatives (anchor ↔ negative, label=0)
    for hn in hard_negatives:
        key = (hn["anchor"].upper(), hn["negative"].upper(), 0)
        if key in seen:
            continue
        seen.add(key)
        pairs.append({
            "sentence1": hn["anchor"],
            "sentence2": hn["negative"],
            "label": 0.0,
        })

    return pairs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading data…")
    df = pd.read_csv(MAPPINGS_CSV)
    df = df.dropna(subset=["business_description"])

    print(f"  Rows loaded          : {len(df)}")
    print(f"  Loading master CSV…")
    master_lookup = load_master_lookup(MASTER_CSV)
    print(f"  Master codes indexed : {len(master_lookup)}")

    # ── Phase 1 ──────────────────────────────────────────────────────────────
    print("\nPhase 1 — Gold evaluation set…")
    gold_eval = build_gold_eval(df, master_lookup)
    gold_path = OUT_DIR / "gold_eval.json"
    gold_path.write_text(json.dumps(gold_eval, indent=2, ensure_ascii=False))
    print(f"  gold_eval.json       : {len(gold_eval)} entries")
    single = sum(1 for g in gold_eval if not g["has_multiple_codes"])
    multi  = len(gold_eval) - single
    print(f"    single-code entries: {single}")
    print(f"    multi-code entries : {multi}")

    # ── Phase 2a ─────────────────────────────────────────────────────────────
    print("\nPhase 2a — Positive pairs…")
    pos_pairs = build_positive_pairs(df, master_lookup)
    pos_path = OUT_DIR / "positive_pairs.jsonl"
    pos_path.write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in pos_pairs) + "\n"
    )
    print(f"  positive_pairs.jsonl : {len(pos_pairs)} pairs")

    # ── Phase 2b ─────────────────────────────────────────────────────────────
    print("\nPhase 2b — Hard negatives (expert corrections)…")
    hard_negs = build_hard_negatives(df, master_lookup)
    hn_path = OUT_DIR / "hard_negatives.jsonl"
    hn_path.write_text(
        "\n".join(json.dumps(h, ensure_ascii=False) for h in hard_negs) + "\n"
    )
    case_a = sum(1 for h in hard_negs if h["source"] == "case_a_pick_one")
    case_b = sum(1 for h in hard_negs if h["source"] == "case_b_should_be")
    print(f"  hard_negatives.jsonl : {len(hard_negs)} triplets")
    print(f"    case_a (pick one)  : {case_a}")
    print(f"    case_b (should be) : {case_b}")

    # ── Phase 2c ─────────────────────────────────────────────────────────────
    print("\nPhase 2c — Binary training pairs…")
    train_pairs = build_training_pairs(pos_pairs, hard_negs)
    tp_path = OUT_DIR / "training_pairs.jsonl"
    tp_path.write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in train_pairs) + "\n"
    )
    pos_count = sum(1 for p in train_pairs if p["label"] == 1.0)
    neg_count = sum(1 for p in train_pairs if p["label"] == 0.0)
    print(f"  training_pairs.jsonl : {len(train_pairs)} pairs")
    print(f"    label=1 (positive) : {pos_count}")
    print(f"    label=0 (negative) : {neg_count}")

    # ── Stats ─────────────────────────────────────────────────────────────────
    comment_labels = df["name_6_digit"].apply(classify_comment)
    stats = {
        "source_rows_total":      len(df),
        "source_rows_gold":       int((comment_labels == "gold").sum()),
        "source_rows_correction": int((comment_labels == "correction").sum()),
        "source_rows_ambiguous":  int((comment_labels == "ambiguous").sum()),
        "source_rows_unlabelled": int((comment_labels == "unlabelled").sum()),
        "master_codes_indexed":   len(master_lookup),
        "phase1": {
            "gold_eval_entries":       len(gold_eval),
            "single_code_entries":     single,
            "multi_code_entries":      multi,
        },
        "phase2": {
            "positive_pairs":          len(pos_pairs),
            "hard_negative_triplets":  len(hard_negs),
            "hard_neg_case_a":         case_a,
            "hard_neg_case_b":         case_b,
            "training_pairs_total":    len(train_pairs),
            "training_pairs_positive": pos_count,
            "training_pairs_negative": neg_count,
        },
        "phase3_note": (
            "Assess augmentation need after reviewing these counts. "
            "If positive_pairs < 200, consider: (1) LLM paraphrase augmentation "
            "of business_description, (2) mining hard negatives from anzsic_master "
            "by BM25 top-k false candidates, (3) using ambiguous rows as silver data."
        ),
    }
    stats_path = OUT_DIR / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2))
    print(f"\n  dataset_stats.json written.")

    # ── Phase 3 hint ──────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("Phase 3 — Augmentation outlook:")
    print(f"  Positive pairs available : {len(pos_pairs)}")
    if len(pos_pairs) < 100:
        print("  ⚠  < 100 positives — augmentation strongly recommended.")
        print("     Suggested options:")
        print("     A) LLM paraphrase: generate 5–10 variants per business_description")
        print("     B) BM25 hard negatives: mine top-k near-misses from anzsic_master")
        print("     C) Promote 'ambiguous' rows as silver data with lower weight")
    elif len(pos_pairs) < 300:
        print("  ⚠  100–300 positives — moderate augmentation recommended.")
        print("     Suggested option: BM25/embedding hard-negative mining from master")
    else:
        print("  ✓  > 300 positives — sufficient for fine-tuning baseline.")
        print("     Optional: hard-negative mining to improve recall @ harder ranks")
    print("─" * 60)
    print("\nDone. Outputs written to:", OUT_DIR)


if __name__ == "__main__":
    main()
