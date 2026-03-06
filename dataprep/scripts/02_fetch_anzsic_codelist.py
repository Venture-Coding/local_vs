"""
02_fetch_anzsic_codelist.py
===========================
Extracts ANZSIC data from the already-downloaded raw_codelist.json
(captured during 01_discover_structures.py) and writes a clean merged
JSON  anzsic_full.json  for script 03 to consume.

Targets extracted
─────────────────
  CL_ANZSIC_2006      826 codes, Division → Class with parent links
                      506 codes have CONTEXT annotations (exclusions, examples)
  CL_ANZSIC06_IND      18 codes  (aggregated Division-level view)
  CL_ANZSIC_LA        107 codes  (Labour Accounts variant)
  CL_AUSTRALIAN_INDUSTRY 108 codes

Each code record emitted:
  {code_id, name, parent_code, level_label, codelist_id, context_text, order}

Run after 01_discover_structures.py (which populated raw_codelist.json):
    /Users/s748779/CEP_AI/anzsic_mapping/.venv/bin/python \
        dataprep/scripts/02_fetch_anzsic_codelist.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT    = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT / "dataprep" / "raw"

# Codelists to extract (in priority order for name resolution)
TARGET_CODELISTS = [
    "CL_ANZSIC_2006",
    "CL_ANZSIC06_IND",
    "CL_ANZSIC_LA",
    "CL_AUSTRALIAN_INDUSTRY",
    "CL_CAP_ANZSIC06_NM",
]


# ── Level inference from code shape ──────────────────────────────────────────

def infer_level(code_id: str) -> str:
    """
    ANZSIC code_id shapes:
      Single letter       → division     (A, B, … S)
      2 digits            → subdivision  (01, 04, …)
      3 digits            → group        (011, 041, …)
      4 digits            → class        (0111, 0411, …)
      TOT / other         → aggregate
    """
    if re.fullmatch(r'[A-Z]', code_id):
        return "division"
    if re.fullmatch(r'\d{2}', code_id):
        return "subdivision"
    if re.fullmatch(r'\d{3}', code_id):
        return "group"
    if re.fullmatch(r'\d{4}', code_id):
        return "class"
    return "aggregate"


# ── Parser for the ABS SDMX-JSON format ──────────────────────────────────────

def extract_codelist(cl: dict) -> list[dict]:
    """
    Given a single codelist dict (from data.codelists[i]), return
    a flat list of code records.
    """
    cl_id = cl.get("id", "")
    records: list[dict] = []

    for code in cl.get("codes", []):
        code_id = code.get("id", "")
        if not code_id:
            continue

        # Name — the API stores it either as `name` (str) or `names` (dict of lang→str)
        name_raw = code.get("name") or ""
        if not name_raw and isinstance(code.get("names"), dict):
            name_raw = code["names"].get("en", "")
        name = str(name_raw).strip()

        parent = str(code.get("parent", "") or "").strip()

        # Annotations — type ORDER (sort order) and CONTEXT (descriptions/exclusions)
        order_val:   str = ""
        context_val: str = ""
        for ann in code.get("annotations", []):
            ann_type = ann.get("type", "")
            # text is either a plain string or a dict {lang: str}
            raw_text = ann.get("text") or ann.get("texts", {})
            if isinstance(raw_text, dict):
                text = raw_text.get("en", "")
            else:
                text = str(raw_text)
            if ann_type == "ORDER":
                order_val = text.strip()
            elif ann_type == "CONTEXT":
                context_val = text.strip()

        records.append({
            "code_id":      code_id,
            "codelist_id":  cl_id,
            "name":         name,
            "parent_code":  parent,
            "level":        infer_level(code_id),
            "context_text": context_val,
            "order":        order_val,
        })

    return records


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    raw_path = RAW_DIR / "raw_codelist.json"
    if not raw_path.exists():
        print(f"ERROR: {raw_path} not found — run 01_discover_structures.py first")
        sys.exit(1)

    print(f"Loading {raw_path}…")
    data = json.loads(raw_path.read_text())
    all_cls: list[dict] = data.get("data", {}).get("codelists", [])
    cl_index = {c["id"]: c for c in all_cls}
    print(f"  {len(all_cls)} codelists found in raw file")

    all_codes:   list[dict] = []
    meta_summary: list[dict] = []

    for cl_id in TARGET_CODELISTS:
        if cl_id not in cl_index:
            print(f"  ⚠  {cl_id} not in raw file — skipping")
            continue
        cl = cl_index[cl_id]
        records = extract_codelist(cl)
        ctx_count = sum(1 for r in records if r["context_text"])
        print(f"  ✓  {cl_id:<35} {len(records):>4} codes  "
              f"({ctx_count} with CONTEXT descriptions)")
        all_codes.extend(records)
        meta_summary.append({"id": cl_id, "count": len(records), "with_context": ctx_count})

    # ── Write merged output ───────────────────────────────────────────────────
    merged = {
        "codes":    all_codes,
        "hierarchy": [],          # flat parent-link hierarchy encoded in codes
        "meta":     {"extracted_codelists": meta_summary},
    }
    out_path = RAW_DIR / "anzsic_full.json"
    out_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False))

    print(f"\n{'═'*60}")
    print(f"Total codes extracted  : {len(all_codes)}")
    print(f"Output written         : {out_path}")
    level_counts: dict[str, int] = {}
    for r in all_codes:
        level_counts[r["level"]] = level_counts.get(r["level"], 0) + 1
    print("\nBreakdown by level:")
    for lvl, n in sorted(level_counts.items()):
        print(f"  {lvl:<15} {n:>4}")


if __name__ == "__main__":
    main()
