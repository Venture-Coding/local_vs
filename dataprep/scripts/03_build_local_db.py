"""
03_build_local_db.py
====================
Builds a fully-indexed local SQLite database from ABS API data only.
(The master CSV is kept as a reference but not used here.)

Source
------
  dataprep/raw/anzsic_full.json   (produced by 02_fetch_anzsic_codelist.py)
  CL_ANZSIC_2006  →  826 codes, Division → Class hierarchy
  Context annotations  →  506 official ABS exclusion / inclusion descriptions

Output
------
  dataprep/tables/anzsic.db

Tables
──────
  codes           Every code node: id, name, level, parent_code
  hierarchy_path  Materialised ancestor paths for O(1) ancestry queries
  descriptions    Official ABS context text (one row per code that has it)
  embeddings      Placeholder for vector embeddings (filled later)

FTS5 virtual tables (BM25 keyword search)
──────────────────────────────────────────
  fts_codes        Searches code name + level + all ancestor names
  fts_descriptions Searches description text, linked back to code

Usage in hybrid search
──────────────────────
  BM25 keyword component  → query fts_codes / fts_descriptions
  Dense vector component  → look up rows in embeddings by code
  Combine scores          → reciprocal rank fusion or weighted sum

Run:
    /Users/s748779/CEP_AI/anzsic_mapping/.venv/bin/python \
        dataprep/scripts/03_build_local_db.py
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Iterator

ROOT       = Path(__file__).resolve().parent.parent.parent
RAW_DIR    = ROOT / "dataprep" / "raw"
TABLES_DIR = ROOT / "dataprep" / "tables"
DB_PATH    = TABLES_DIR / "anzsic.db"
FULL_JSON  = RAW_DIR / "anzsic_full.json"


# ── Level ordering ────────────────────────────────────────────────────────────
LEVEL_INT = {
    "aggregate":   0,
    "division":    1,
    "subdivision": 2,
    "group":       3,
    "class":       4,
}

# ── Schema ────────────────────────────────────────────────────────────────────
SCHEMA = """
PRAGMA foreign_keys = ON;

-- ── Core code table ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS codes (
    code          TEXT PRIMARY KEY,   -- e.g. "0111", "A", "01", "011"
    name          TEXT NOT NULL,
    level         TEXT NOT NULL,      -- aggregate | division | subdivision | group | class
    level_int     INTEGER NOT NULL,   -- 0=aggregate 1=div 2=sub 3=group 4=class
    parent_code   TEXT DEFAULT '',
    codelist_id   TEXT DEFAULT '',
    sort_order    INTEGER DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_codes_parent ON codes(parent_code);
CREATE INDEX IF NOT EXISTS idx_codes_level  ON codes(level_int);

-- ── Materialised closure table for hierarchy queries ─────────────────────────
-- One row per (ancestor, descendant) pair, including self (depth=0).
-- Query: "give me all descendants of division A"
--   → SELECT descendant FROM hierarchy_path WHERE ancestor='A' AND depth>0
-- Query: "give me the full path to class 0111"
--   → SELECT ancestor FROM hierarchy_path WHERE descendant='0111' ORDER BY depth DESC
CREATE TABLE IF NOT EXISTS hierarchy_path (
    ancestor   TEXT NOT NULL,
    descendant TEXT NOT NULL,
    depth      INTEGER NOT NULL,
    PRIMARY KEY (ancestor, descendant)
);

CREATE INDEX IF NOT EXISTS idx_hp_descendant ON hierarchy_path(descendant);
CREATE INDEX IF NOT EXISTS idx_hp_ancestor   ON hierarchy_path(ancestor);

-- ── Official ABS descriptions ─────────────────────────────────────────────────
-- CONTEXT annotations from CL_ANZSIC_2006, split into two semantic fields:
--   exclusions        prose describing what is NOT included and where those go instead
--   primary_activities newline-separated bullet list of canonical activities
-- 506 class-level codes have this data; 421 have exclusions, all 506 have primary_activities.
CREATE TABLE IF NOT EXISTS descriptions (
    code               TEXT PRIMARY KEY,
    exclusions         TEXT NOT NULL DEFAULT '',
    primary_activities TEXT NOT NULL DEFAULT ''
);

-- ── Embeddings placeholder ────────────────────────────────────────────────────
-- Populated by a separate embedding script using the codes table.
-- vector = raw float32 bytes (np.array(..., dtype=np.float32).tobytes())
CREATE TABLE IF NOT EXISTS embeddings (
    code    TEXT PRIMARY KEY,
    model   TEXT NOT NULL DEFAULT '',
    dims    INTEGER NOT NULL DEFAULT 0,
    vector  BLOB
);

-- ── FTS5: keyword search over code names + ancestor breadcrumb ────────────────
CREATE VIRTUAL TABLE IF NOT EXISTS fts_codes USING fts5(
    code        UNINDEXED,
    level       UNINDEXED,
    name,
    breadcrumb,
    tokenize='unicode61 remove_diacritics 2'
);

-- ── FTS5: keyword search over ABS context descriptions ───────────────────────
-- Both fields are searchable; use column filters: fts_descriptions MATCH 'primary_activities:plumber'
CREATE VIRTUAL TABLE IF NOT EXISTS fts_descriptions USING fts5(
    code               UNINDEXED,
    name               UNINDEXED,
    exclusions,
    primary_activities,
    tokenize='unicode61 remove_diacritics 2'
);
"""


# ── Description parser ───────────────────────────────────────────────────────

def parse_description(raw: str) -> tuple[str, str]:
    """
    Split a raw ABS CONTEXT annotation into:
      (exclusions, primary_activities)

    Raw format (tabs as padding):
      Exclusions/References\n\t...prose...\n\nPrimary Activities\n\t...bullet list...
    Some codes have only the Primary Activities section.
    """
    # Collapse tabs + multi-spaces, but keep newlines for structure
    text = re.sub(r'\t+', ' ', raw).strip()
    text = re.sub(r'  +', ' ', text)

    excl_raw, prim_raw = '', ''

    if 'Primary Activities' in text:
        before, after = text.split('Primary Activities', 1)
        prim_raw = after
        # Strip the section header from the exclusions block
        excl_raw = re.sub(r'^Exclusions/References\s*', '', before, flags=re.IGNORECASE)
    else:
        excl_raw = re.sub(r'^Exclusions/References\s*', '', text, flags=re.IGNORECASE)

    def clean_lines(block: str) -> str:
        lines = [l.strip() for l in block.split('\n') if l.strip()]
        return '\n'.join(lines)

    return clean_lines(excl_raw), clean_lines(prim_raw)


# ── Data loading ──────────────────────────────────────────────────────────────

def load_api_data() -> list[dict]:
    if not FULL_JSON.exists():
        print(f"ERROR: {FULL_JSON} not found — run 02_fetch_anzsic_codelist.py first")
        sys.exit(1)
    data = json.loads(FULL_JSON.read_text())
    # Use only the canonical ANZSIC 2006 codelist
    codes = [r for r in data["codes"] if r.get("codelist_id") == "CL_ANZSIC_2006"]
    print(f"Loaded {len(codes)} codes from CL_ANZSIC_2006")
    return codes


# ── Hierarchy closure builder ─────────────────────────────────────────────────

def build_hierarchy_paths(conn: sqlite3.Connection) -> int:
    """
    Walk the parent_code links and materialise every (ancestor, descendant, depth)
    triple into hierarchy_path.  Includes self-links (depth=0).
    """
    rows = conn.execute("SELECT code, parent_code FROM codes").fetchall()
    parent: dict[str, str] = {r[0]: r[1] for r in rows}

    def ancestors(code: str) -> Iterator[tuple[str, int]]:
        yield (code, 0)
        depth, cur = 1, parent.get(code, "")
        while cur:
            yield (cur, depth)
            cur = parent.get(cur, "")
            depth += 1

    path_rows: list[tuple[str, str, int]] = []
    for code in parent:
        for anc, depth in ancestors(code):
            path_rows.append((anc, code, depth))

    conn.executemany(
        "INSERT OR IGNORE INTO hierarchy_path (ancestor, descendant, depth) VALUES (?,?,?)",
        path_rows,
    )
    return len(path_rows)


# ── Breadcrumb builder ────────────────────────────────────────────────────────

def build_breadcrumbs(conn: sqlite3.Connection) -> dict[str, str]:
    """
    Returns code → "Div Name > Subdiv Name > Group Name > Class Name" strings.
    Used to enrich the FTS index so that e.g. "agriculture" matches all child codes.
    """
    names: dict[str, str] = dict(
        conn.execute("SELECT code, name FROM codes").fetchall()
    )
    # For each code, get its ordered list of ancestors (deepest first = division first)
    anc_rows = conn.execute(
        "SELECT descendant, ancestor, depth FROM hierarchy_path "
        "WHERE depth > 0 ORDER BY descendant, depth DESC"
    ).fetchall()

    anc_by_desc: dict[str, list[tuple[int, str]]] = {}
    for desc, anc, depth in anc_rows:
        anc_by_desc.setdefault(desc, []).append((depth, anc))

    breadcrumbs: dict[str, str] = {}
    for code in names:
        chain = sorted(anc_by_desc.get(code, []), reverse=True)  # highest depth first = division
        parts = [names.get(a, a) for _, a in chain] + [names.get(code, code)]
        breadcrumbs[code] = " > ".join(parts)
    return breadcrumbs


# ── Rolled-up descriptions for parent levels ──────────────────────────────────

def build_rollup_descriptions(conn: sqlite3.Connection) -> list[tuple[str, str, str]]:
    """
    For each group, subdivision, and division: concatenate the primary_activities
    of all descendant class-level codes.

    Format per parent code:
        [3011] House Construction
        Garage construction
        House construction, alteration or renovation

        [3019] Other Residential Building Construction
        Apartment construction
        ...

    Why this matters
    ----------------
    Upper-level codes (division / subdivision / group) have no text of their own.
    Rolling up class activities gives them a rich vocabulary so that:
      - A stage-1 division classifier can distinguish "Construction" from "Finance"
      - A stage-2 subdivision classifier can narrow within a division
      - Dense embeddings can be computed per level (or mean-pooled from child embeddings)
      - BM25 at each level works by filtering fts_descriptions JOIN codes ON level = ?

    Exclusions are intentionally NOT rolled up — cross-references like
    "units engaged in X go to Y" are class-specific and would create noise
    when aggregated to a parent.

    Returns list of (code, exclusions='', primary_activities) ready for INSERT.
    """
    # Fetch all class-level descriptions in one pass
    class_info: dict[str, tuple[str, str]] = {}
    for row in conn.execute("""
        SELECT c.code, c.name, d.primary_activities
        FROM   codes c
        JOIN   descriptions d ON d.code = c.code
        WHERE  c.level = 'class'
          AND  d.primary_activities != ''
        ORDER  BY c.sort_order
    """).fetchall():
        class_info[row[0]] = (row[1], row[2])   # code → (name, primary_activities)

    rollup_rows: list[tuple[str, str, str]] = []

    for level in ("group", "subdivision", "division"):
        parents = conn.execute(
            "SELECT code FROM codes WHERE level = ? ORDER BY sort_order", (level,)
        ).fetchall()

        for (parent_code,) in parents:
            # All descendant class codes in sort order
            descendants = conn.execute("""
                SELECT c.code
                FROM   hierarchy_path hp
                JOIN   codes c ON c.code = hp.descendant
                WHERE  hp.ancestor = ?
                  AND  c.level = 'class'
                ORDER  BY c.sort_order
            """, (parent_code,)).fetchall()

            parts = []
            for (cls_code,) in descendants:
                if cls_code in class_info:
                    cls_name, acts = class_info[cls_code]
                    parts.append(f"[{cls_code}] {cls_name}\n{acts}")

            if parts:
                rollup_rows.append((parent_code, "", "\n\n".join(parts)))

    return rollup_rows


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        print(f"Removing existing DB: {DB_PATH}")
        DB_PATH.unlink()

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row

    print("Creating schema…")
    conn.executescript(SCHEMA)

    # ── Insert codes + descriptions ───────────────────────────────────────────
    api_codes = load_api_data()

    code_rows: list[tuple] = []
    desc_rows: list[tuple] = []

    for rec in api_codes:
        code_id   = rec["code_id"]
        name      = rec["name"]
        level     = rec["level"]
        level_int = LEVEL_INT.get(level, 0)
        parent    = rec.get("parent_code", "") or ""
        cl_id     = rec.get("codelist_id", "")
        order_val = int(rec["order"]) if str(rec.get("order", "")).isdigit() else 0
        ctx       = rec.get("context_text", "").strip()

        code_rows.append((code_id, name, level, level_int, parent, cl_id, order_val))
        if ctx:
            excl, prim = parse_description(ctx)
            desc_rows.append((code_id, excl, prim))

    conn.executemany(
        "INSERT OR REPLACE INTO codes "
        "(code, name, level, level_int, parent_code, codelist_id, sort_order) "
        "VALUES (?,?,?,?,?,?,?)",
        code_rows,
    )
    conn.executemany(
        "INSERT OR REPLACE INTO descriptions (code, exclusions, primary_activities) VALUES (?,?,?)",
        desc_rows,
    )
    conn.commit()
    print(f"  codes             : {len(code_rows)}")
    print(f"  descriptions      : {len(desc_rows)}")

    # ── Materialise hierarchy ─────────────────────────────────────────────────
    print("\nMaterialising hierarchy paths…")
    n_paths = build_hierarchy_paths(conn)
    conn.commit()
    print(f"  hierarchy_path    : {n_paths} rows")

    # ── Roll up class descriptions into parent levels ─────────────────────────
    # Every group / subdivision / division gets a concatenation of its
    # descendant class primary_activities so that hierarchical search and
    # hierarchical embedding work at each level independently.
    print("\nBuilding rolled-up descriptions for parent levels…")
    rollup_rows = build_rollup_descriptions(conn)
    conn.executemany(
        "INSERT OR REPLACE INTO descriptions (code, exclusions, primary_activities) VALUES (?,?,?)",
        rollup_rows,
    )
    conn.commit()
    by_level: dict[str, int] = {}
    for (code, _, _) in rollup_rows:
        lvl = conn.execute("SELECT level FROM codes WHERE code=?", (code,)).fetchone()[0]
        by_level[lvl] = by_level.get(lvl, 0) + 1
    for lvl, cnt in sorted(by_level.items()):
        print(f"  rollup {lvl:<14}: {cnt} rows")
    print(f"  total descriptions: {len(desc_rows) + len(rollup_rows)} rows")

    # ── Build FTS indexes ─────────────────────────────────────────────────────
    print("\nBuilding FTS indexes…")
    breadcrumbs = build_breadcrumbs(conn)

    fts_code_rows = [
        (rec["code_id"], rec["level"], rec["name"], breadcrumbs.get(rec["code_id"], rec["name"]))
        for rec in api_codes
    ]
    conn.executemany(
        "INSERT INTO fts_codes (code, level, name, breadcrumb) VALUES (?,?,?,?)",
        fts_code_rows,
    )

    # FTS descriptions: include both class-level rows AND rolled-up parent rows
    name_lookup = {rec["code_id"]: rec["name"] for rec in api_codes}
    all_desc_rows = desc_rows + rollup_rows
    fts_desc_rows = [
        (code, name_lookup.get(code, ""), excl, prim)
        for code, excl, prim in all_desc_rows
    ]
    conn.executemany(
        "INSERT INTO fts_descriptions (code, name, exclusions, primary_activities) VALUES (?,?,?,?)",
        fts_desc_rows,
    )
    conn.commit()
    print(f"  fts_codes         : {len(fts_code_rows)} rows")
    print(f"  fts_descriptions  : {len(fts_desc_rows)} rows  (class + rolled-up)")

    # ── Summary stats ─────────────────────────────────────────────────────────
    print("\n── Level breakdown ──────────────────────────────────────────")
    for row in conn.execute(
        "SELECT level_int, level, COUNT(*) n FROM codes "
        "GROUP BY level_int ORDER BY level_int"
    ):
        print(f"  {row['level_int']}  {row['level']:<14}  {row['n']:>4} codes")

    print("\n── Sample: first 3 classes with full breadcrumb ─────────────")
    for row in conn.execute(
        "SELECT code, name FROM codes WHERE level='class' ORDER BY sort_order LIMIT 3"
    ):
        bc = breadcrumbs.get(row["code"], "")
        print(f"  [{row['code']}] {row['name']}")
        print(f"    {bc}")

    print("\n── BM25 smoke-test ──────────────────────────────────────────")
    for q in ["construction", "agriculture", "food retail", "repair"]:
        hits = conn.execute(
            "SELECT code, name, rank FROM fts_codes WHERE fts_codes MATCH ? "
            "ORDER BY rank LIMIT 3",
            (q,),
        ).fetchall()
        print(f"  '{q}':")
        for h in hits:
            print(f"    [{h['code']}] {h['name']}  (rank {h['rank']:.3f})")

    # Ensure WAL is fully checkpointed so all data lands in the .db file
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    # Remove stale WAL/SHM files if they exist
    for ext in (".db-wal", ".db-shm"):
        leftover = DB_PATH.with_suffix(ext)
        if leftover.exists():
            leftover.unlink()
    size_kb = DB_PATH.stat().st_size / 1024
    print(f"\n✓  Database: {DB_PATH}")
    print(f"   Size    : {size_kb:.1f} KB")


if __name__ == "__main__":
    main()

