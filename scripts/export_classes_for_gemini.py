"""
export_classes_for_gemini.py
============================
Export all 506 ANZSIC class-level records from anzsic.db into a clean CSV
that is used as the reference context when calling Gemini in batches.

Output: data/anzsic_classes_for_training.csv

Columns
-------
class_code          4-digit ANZSIC class code         e.g. "1312"
class_name          Official class label               e.g. "Natural Textile Manufacturing"
group_code          Parent group code                  e.g. "131"
group_name          Parent group label                 e.g. "Textile Manufacturing"
subdivision_code    Parent subdivision code            e.g. "13"
subdivision_name    Parent subdivision label           e.g. "Textile, Leather, Clothing..."
division_code       Top-level division letter          e.g. "C"
division_name       Division label                     e.g. "Manufacturing"
primary_activities  Line-separated activity list       (rich context for query generation)
exclusions          Exclusion paragraph(s)             (used to build hard negatives)

Usage
-----
    cd /Users/s748779/local_vs
    source /Users/s748779/CEP_AI/anzsic_mapping/.venv/bin/activate
    python3 scripts/export_classes_for_gemini.py
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT    = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "dataprep" / "tables" / "anzsic.db"
OUT_CSV = ROOT / "data" / "anzsic_classes_for_training.csv"

# ---------------------------------------------------------------------------
# SQL — join codes + descriptions + hierarchy_path to get full lineage
# ---------------------------------------------------------------------------
QUERY = """
SELECT
    cls.code                    AS class_code,
    cls.name                    AS class_name,
    grp.code                    AS group_code,
    grp.name                    AS group_name,
    sub.code                    AS subdivision_code,
    sub.name                    AS subdivision_name,
    div.code                    AS division_code,
    div.name                    AS division_name,
    COALESCE(d.primary_activities, '') AS primary_activities,
    COALESCE(d.exclusions,         '') AS exclusions
FROM codes cls
LEFT JOIN descriptions d
       ON d.code = cls.code
-- depth=1 → immediate parent (group)
LEFT JOIN hierarchy_path hp1 ON hp1.descendant = cls.code AND hp1.depth = 1
LEFT JOIN codes grp ON grp.code = hp1.ancestor
-- depth=2 → grandparent (subdivision)
LEFT JOIN hierarchy_path hp2 ON hp2.descendant = cls.code AND hp2.depth = 2
LEFT JOIN codes sub ON sub.code = hp2.ancestor
-- depth=3 → great-grandparent (division)
LEFT JOIN hierarchy_path hp3 ON hp3.descendant = cls.code AND hp3.depth = 3
LEFT JOIN codes div ON div.code = hp3.ancestor
WHERE cls.level = 'class'
ORDER BY cls.code
"""


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    con = sqlite3.connect(DB_PATH)
    df  = pd.read_sql_query(QUERY, con)
    con.close()

    print(f"Rows fetched    : {len(df)}")
    print(f"Columns         : {list(df.columns)}")
    print(f"With primary    : {(df.primary_activities != '').sum()}")
    print(f"With exclusions : {(df.exclusions != '').sum()}")

    # Sanity-check: no duplicate class codes
    dupes = df[df.duplicated("class_code", keep=False)]
    if not dupes.empty:
        print(f"⚠  Duplicate class_code rows: {len(dupes)} — check hierarchy_path depth")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n✅ Saved → {OUT_CSV}  ({OUT_CSV.stat().st_size // 1024} KB)")

    # Preview
    print("\nSample row:")
    sample = df.iloc[4]
    for col in df.columns:
        val = str(sample[col])
        print(f"  {col:20s}: {val[:120]}")


if __name__ == "__main__":
    main()
