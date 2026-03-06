"""
01_discover_structures.py
=========================
Hit the ABS Data API and discover every codelist, dataflow and
hierarchical codelist that contains "ANZSIC" or "IND" (industry) in its
name or ID.

Saves full raw responses to dataprep/raw/ and prints a structured summary
so we know exactly which structure IDs to target in script 02.

Run:
    /Users/s748779/CEP_AI/anzsic_mapping/.venv/bin/python \
        dataprep/scripts/01_discover_structures.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# ── SSL corporate proxy fix (must come first) ────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.ssl_corp_fix import apply_corp_ssl_fix
apply_corp_ssl_fix()

import requests  # noqa: E402  (after SSL fix)

# ── Config ───────────────────────────────────────────────────────────────────
BASE_URL = "https://data.api.abs.gov.au"
RAW_DIR  = ROOT / "dataprep" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

HEADERS_JSON = {
    "Accept": "application/vnd.sdmx.structure+json;version=1.0",
    "User-Agent": "anzsic-dataprep/1.0",
}
HEADERS_XML = {
    "Accept": "application/xml",
    "User-Agent": "anzsic-dataprep/1.0",
}

STRUCTURE_TYPES = [
    "codelist",
    "dataflow",
    "hierarchicalcodelist",
    "conceptscheme",
    "categoryscheme",
]

ANZSIC_KEYWORDS = ["anzsic", "ind", "industry", "classification"]


# ── Helpers ──────────────────────────────────────────────────────────────────

def fetch_json(url: str, retries: int = 3, pause: float = 2.0) -> dict | None:
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS_JSON, timeout=30)
            r.raise_for_status()
            return r.json()
        except requests.HTTPError as e:
            print(f"  HTTP {e.response.status_code} for {url}")
            return None
        except Exception as e:
            print(f"  Attempt {attempt+1} failed: {e}")
            time.sleep(pause)
    return None


def is_anzsic_related(id_str: str, name_str: str) -> bool:
    combined = (id_str + " " + name_str).lower()
    return any(kw in combined for kw in ANZSIC_KEYWORDS)


def extract_items(data: dict) -> list[dict]:
    """
    SDMX JSON structure wrapper:
      data.structures.[codelists | dataflows | hierarchicalCodelists | ...]
    Returns a flat list of {id, agencyID, name, version, type} dicts.
    """
    items: list[dict] = []
    if not data or "data" not in data:
        return items
    structures = data["data"].get("structures", {})
    # SDMX JSON nests under plural keys
    for key, entries in structures.items():
        if not isinstance(entries, list):
            continue
        for entry in entries:
            items.append({
                "type":     key,
                "id":       entry.get("id", ""),
                "agencyID": entry.get("agencyID", ""),
                "version":  entry.get("version", ""),
                "name":     (entry.get("names") or [{}])[0].get("value", "")
                            or entry.get("name", ""),
            })
    return items


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    all_structures: list[dict] = []
    anzsic_structures: list[dict] = []

    for stype in STRUCTURE_TYPES:
        url = f"{BASE_URL}/rest/{stype}/ABS"
        print(f"\n{'─'*60}")
        print(f"Fetching: {stype} → {url}")

        data = fetch_json(url)
        if data is None:
            print("  ✗ No response")
            continue

        # Save raw
        raw_path = RAW_DIR / f"raw_{stype}.json"
        raw_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        print(f"  Saved → {raw_path.name}")

        items = extract_items(data)
        print(f"  Found {len(items)} structures")

        for item in items:
            item["_source_type"] = stype
            all_structures.append(item)
            if is_anzsic_related(item["id"], item["name"]):
                anzsic_structures.append(item)
                print(f"  ★ ANZSIC-related: {item['id']} — {item['name']}")

        time.sleep(0.5)  # polite pacing

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'═'*60}")
    print(f"Total structures fetched : {len(all_structures)}")
    print(f"ANZSIC-related           : {len(anzsic_structures)}")

    if anzsic_structures:
        print("\nANZSIC-related structures:")
        for s in anzsic_structures:
            print(f"  [{s['type']}]  {s['agencyID']},{s['id']},{s['version']}  →  {s['name']}")

    # Save the filtered summary for script 02 to read
    summary_path = RAW_DIR / "anzsic_structure_ids.json"
    summary_path.write_text(json.dumps(anzsic_structures, indent=2, ensure_ascii=False))
    print(f"\nSummary saved → {summary_path}")

    # Also save the all-structures index for manual inspection
    all_path = RAW_DIR / "all_structures_index.json"
    all_path.write_text(json.dumps(all_structures, indent=2, ensure_ascii=False))
    print(f"Full index saved → {all_path}")


if __name__ == "__main__":
    main()
