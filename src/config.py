"""
config.py — Central configuration for the ANZSIC vector search project.
All paths, model names, and constants live here.
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT   = Path(__file__).resolve().parent.parent
DATA_DIR       = PROJECT_ROOT / "data"
MODELS_DIR     = PROJECT_ROOT / "models"
EVALS_DIR      = PROJECT_ROOT / "evals"

# Primary data source (absolute path for reliability)
ANZSIC_CSV     = Path("/Users/s748779/CEP_AI/anzsic_mapping/anzsic_master.csv")

# ── ANZSIC column names ────────────────────────────────────────────────────────
ID_COL         = "anzsic_code"
DESC_COL       = "anzsic_desc"
TEXT_COLS      = ["anzsic_desc", "class_desc", "group_desc", "subdivision_desc",
                  "division_desc", "class_exclusions"]
META_COLS      = ["class_code", "group_code", "subdivision_code", "division_code"]

# ── Embedding backend ─────────────────────────────────────────────────────────
# IMPORTANT: HuggingFace Hub is BLOCKED in this environment.
# We use fastembed (https://github.com/qdrant/fastembed) which downloads
# ONNX model files from Google Cloud Storage (storage.googleapis.com),
# NOT from huggingface.co.
#
# Only models with a GCS URL in fastembed.TextEmbedding.list_supported_models()
# will work.  HF-only models (url=None) are BLOCKED.
#
# To inspect available models:
#   python3 -c "
#   from fastembed import TextEmbedding
#   for m in TextEmbedding.list_supported_models():
#       u = m.get('sources',{}).get('url')
#       print(m['model'], '|', m.get('size_in_GB'), 'GB |', 'GCS' if u else 'HF-ONLY')
#   "

EMBED_BACKEND = "fastembed"   # "fastembed" (GCS) | "local" (local path only)

# ── GCS-backed fastembed models (no HF Hub needed) ────────────────────────────
#                                              params   dim   ONNX size
MODEL_MINILM      = "sentence-transformers/all-MiniLM-L6-v2"  # 22M   384   90MB
MODEL_BGE_SM      = "BAAI/bge-small-en"                       # ~33M  384  130MB
MODEL_BGE_BASE    = "BAAI/bge-base-en"                        # 109M  768  420MB
MODEL_BGE_BASE_15 = "BAAI/bge-base-en-v1.5"                   # 109M  768  210MB ← recommended

# ── HF-only models — BLOCKED ──────────────────────────────────────────────────
# MODEL_BGE_SM_15  = "BAAI/bge-small-en-v1.5"       # url=None → HF only
# MODEL_BGE_LG_15  = "BAAI/bge-large-en-v1.5"       # url=None → HF only
# MODEL_NOMIC      = "nomic-ai/nomic-embed-text-v1"  # url=None → HF only
# MODEL_ARCTIC_M   = "snowflake/snowflake-arctic-embed-m"
# MODEL_MXBAI_LG   = "mixedbread-ai/mxbai-embed-large-v1"

# ── Active model ──────────────────────────────────────────────────────────────
# Phase 0: MiniLM (fastest, 90MB, good baseline)
# Phase 1: swap to MODEL_BGE_BASE_15 (best quality within GCS range)
ACTIVE_MODEL = MODEL_MINILM

# ── Search parameters ─────────────────────────────────────────────────────────
TOP_K_EACH   = 10   # candidates per retrieval arm
FINAL_N      = 7    # final recommendations in output JSON
RRF_K        = 60   # RRF smoothing constant (Cormack et al. 2009)
