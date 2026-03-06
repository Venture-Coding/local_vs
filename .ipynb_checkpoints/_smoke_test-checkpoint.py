"""
_smoke_test.py — end-to-end pipeline test (100% offline, zero HF Hub calls)
============================================================================
Uses the pre-cached paraphrase-MiniLM-L6-v2 snapshot already on disk.
No internet connection required.

To upgrade to a better model (after running download script):
  python3 scripts/download_model.py bge-base-en-v1.5
  Then swap: Embedder("bge-base-en-v1.5", backend="onnx")
"""
import os

# ── OFFLINE FLAGS — MUST be set before *any* HF/transformers imports ──────────
os.environ["HF_HUB_OFFLINE"]      = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"]  = "1"
# ──────────────────────────────────────────────────────────────────────────────

import sys, re, json, warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

# ── Model — fully local cached snapshot, no network ──────────────────────────
CACHED_MODEL = str(
    Path.home()
    / ".cache/huggingface/hub"
    / "models--sentence-transformers--paraphrase-MiniLM-L6-v2"
    / "snapshots/c9a2bfebc254878aee8c3aca9e6844d5bbb102d1"
)

print(f"Loading model from local cache …")
model = SentenceTransformer(CACHED_MODEL)
DIM   = model.get_sentence_embedding_dimension()
print(f"✅ Model loaded  dim={DIM}")

# ── Load ANZSIC data ──────────────────────────────────────────────────────────
CSV = "/Users/s748779/CEP_AI/anzsic_mapping/anzsic_master.csv"
df  = pd.read_csv(CSV)
TEXT_COLS = ["anzsic_desc", "class_desc", "group_desc",
             "subdivision_desc", "division_desc", "class_exclusions"]
for col in TEXT_COLS:
    df[col] = df[col].fillna("").astype(str).str.strip()


def _clean(t: str) -> str:
    t = t.lower().strip()
    t = re.sub(r"[^\w\s|\-/\.]", " ", t)
    return re.sub(r"\s+", " ", t)


def build_text(row) -> str:
    parts = [row[c] for c in TEXT_COLS[:-1]]
    body  = " | ".join(p for p in parts if p)
    excl  = row["class_exclusions"].strip()
    if excl:
        body += f" | excludes: {excl}"
    return _clean(body)


df["search_text"] = df.apply(build_text, axis=1)
print(f"Loaded {len(df):,} rows  avg text len={df['search_text'].str.len().mean():.0f}")

# ── Encode corpus → FAISS ─────────────────────────────────────────────────────
print("Encoding corpus …")
embs = model.encode(
    df["search_text"].tolist(),
    batch_size=256,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=True,
).astype("float32")

fidx = faiss.IndexFlatIP(DIM)
fidx.add(embs)
print(f"✅ FAISS index: {fidx.ntotal:,} vectors  dim={DIM}")

# ── BM25 index ────────────────────────────────────────────────────────────────
bm25 = BM25Okapi([t.split() for t in df["search_text"].tolist()])

# ── RRF ───────────────────────────────────────────────────────────────────────
def rrf(lists: list, k: int = 60):
    scores: dict = defaultdict(float)
    for lst in lists:
        for rank, (code, _) in enumerate(lst, 1):
            scores[code] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


# ── Recommend ─────────────────────────────────────────────────────────────────
def recommend(query: str, top_k: int = 10, final_n: int = 7) -> dict:
    q_emb = model.encode(
        [query], normalize_embeddings=True, convert_to_numpy=True
    ).astype("float32")
    _, ii = fidx.search(q_emb, top_k)
    vec_list = [(df.iloc[i]["anzsic_code"], df.iloc[i]["anzsic_desc"]) for i in ii[0]]

    bm_sc  = bm25.get_scores(_clean(query).split())
    top_bm = np.argsort(bm_sc)[::-1][:top_k]
    bm_list = [(df.iloc[i]["anzsic_code"], df.iloc[i]["anzsic_desc"]) for i in top_bm]

    fused = rrf([vec_list, bm_list])
    max_score = fused[0][1] if fused else 1.0

    recs = []
    for pos, (code, rrf_score) in enumerate(fused[:final_n], 1):
        row = df[df["anzsic_code"] == code].iloc[0]
        recs.append({
            "rank":          pos,
            "anzsic_code":   code,
            "anzsic_desc":   row["anzsic_desc"],
            "class_code":    row["class_code"],
            "group_code":    row["group_code"],
            "division_code": row["division_code"],
            "confidence":    round(rrf_score / max_score, 4),
        })

    return {"query": query, "model": "paraphrase-MiniLM-L6-v2 (cached)",
            "recommended_anzsic_codes": recs}


# ── Run test queries ──────────────────────────────────────────────────────────
TEST_QUERIES = [
    "guy who fixes cars",
    "software developer",
    "runs a coffee shop",
    "builds houses",
    "truck driver",
]

print()
for q in TEST_QUERIES:
    result = recommend(q)
    top3   = result["recommended_anzsic_codes"][:3]
    codes  = ", ".join(f"[{r['anzsic_code']}] {r['anzsic_desc'][:35]}" for r in top3)
    print(f"  Q: {q!r:35}  → {codes}")

# ── Full JSON output for first query ──────────────────────────────────────────
print("\n" + "=" * 70)
print("Full JSON — 'guy who fixes cars'")
print("=" * 70)
print(json.dumps(recommend("guy who fixes cars"), indent=2))
print("\n✅ Smoke test passed")
