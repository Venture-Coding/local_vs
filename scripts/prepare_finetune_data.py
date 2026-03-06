"""
prepare_finetune_data.py
========================
Curates and splits training data for fine-tuning any embedding model.

Reads raw training files, performs a deterministic train/holdout split,
and writes clean artefacts to training_data/prepared/ so that
finetune_embedder.py only has to load files — zero data logic there.

Inputs (raw)
------------
  training_data/synthetic_positive_pairs.jsonl   — {"query": ..., "positive": ...}
  training_data/hard_negatives_auto.jsonl        — {"anchor": ..., "positive": ..., "negative": ...}

Outputs (prepared)
------------------
  training_data/prepared/train_positives.jsonl   — {"query": ..., "positive": ...}
  training_data/prepared/train_triplets.jsonl    — {"anchor": ..., "positive": ..., "negative": ...}
  training_data/prepared/holdout.jsonl           — {"query": ..., "positive": ...}
  training_data/prepared/eval_queries.json       — {qid: query_text}
  training_data/prepared/eval_corpus.json        — {cid: positive_text}
  training_data/prepared/eval_relevant.json      — {qid: [cid, ...]}
  training_data/prepared/stats.json              — split counts + checksum

Usage
-----
    python3 scripts/prepare_finetune_data.py
    python3 scripts/prepare_finetune_data.py --holdout 0.15 --seed 99
    python3 scripts/prepare_finetune_data.py --positives path/to/my_pairs.jsonl
"""
from __future__ import annotations

import sys
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.ssl_corp_fix import apply_corp_ssl_fix
apply_corp_ssl_fix()

import argparse
import json
import random
import hashlib
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_POSITIVES  = Path(ROOT) / "training_data" / "synthetic_positive_pairs.jsonl"
DEFAULT_NEGATIVES  = Path(ROOT) / "training_data" / "hard_negatives_auto.jsonl"
DEFAULT_OUTPUT_DIR = Path(ROOT) / "training_data" / "prepared"
DEFAULT_HOLDOUT    = 0.10
DEFAULT_SEED       = 42

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def split_holdout(
    records: list[dict], holdout_frac: float, seed: int
) -> tuple[list[dict], list[dict]]:
    """Deterministic shuffle → train / holdout."""
    rng = random.Random(seed)
    shuffled = records.copy()
    rng.shuffle(shuffled)
    n_hold = max(1, int(len(shuffled) * holdout_frac))
    return shuffled[n_hold:], shuffled[:n_hold]


def build_eval_dicts(
    holdout: list[dict],
) -> tuple[dict[str, str], dict[str, str], dict[str, list[str]]]:
    """
    IR evaluator format:
      queries   {qid  → query_text}
      corpus    {cid  → positive_text}   (deduplicated)
      relevant  {qid  → [cid, ...]}
    """
    queries:  dict[str, str]        = {}
    corpus:   dict[str, str]        = {}
    relevant: dict[str, list[str]]  = {}
    pos_to_cid: dict[str, str]      = {}

    for i, rec in enumerate(holdout):
        qid = f"q{i}"
        pos = rec["positive"]

        if pos not in pos_to_cid:
            cid = f"c{len(pos_to_cid)}"
            pos_to_cid[pos] = cid
            corpus[cid] = pos

        queries[qid]  = rec["query"]
        relevant[qid] = [pos_to_cid[pos]]

    return queries, corpus, relevant


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(
    positives_file: Path,
    negatives_file: Path,
    output_dir: Path,
    holdout_frac: float,
    seed: int,
) -> None:

    print("=" * 60)
    print("ANZSIC Fine-tune Data Preparation")
    print("=" * 60)

    # ── Validate inputs ───────────────────────────────────────────────────────
    if not positives_file.exists():
        print(f"❌  Positives file not found: {positives_file}")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load positive pairs ───────────────────────────────────────────────────
    print(f"\nLoading positive pairs …  ({positives_file.name})")
    all_pos = load_jsonl(positives_file)
    print(f"  Total positive pairs : {len(all_pos):,}")

    # Validate schema
    sample = all_pos[0]
    if "query" not in sample or "positive" not in sample:
        print(f"❌  Expected keys 'query' and 'positive', got: {list(sample.keys())}")
        sys.exit(1)

    # ── Load hard negatives (optional) ────────────────────────────────────────
    triplets: list[dict] = []
    if negatives_file.exists():
        print(f"\nLoading hard negatives … ({negatives_file.name})")
        triplets = load_jsonl(negatives_file)
        print(f"  Total triplets : {len(triplets):,}")
        t_sample = triplets[0]
        if not {"anchor", "positive", "negative"}.issubset(t_sample.keys()):
            print(f"❌  Expected keys 'anchor','positive','negative', got: {list(t_sample.keys())}")
            sys.exit(1)
    else:
        print(f"\n⚠️  Hard negatives not found ({negatives_file}) — skipping")

    # ── Train / holdout split on positives ────────────────────────────────────
    print(f"\nSplitting positives: holdout={holdout_frac:.0%}  seed={seed}")
    train_pos, holdout = split_holdout(all_pos, holdout_frac, seed)
    print(f"  Train positives : {len(train_pos):,}")
    print(f"  Holdout         : {len(holdout):,}")

    # ── Build IR eval dicts ───────────────────────────────────────────────────
    queries, corpus, relevant = build_eval_dicts(holdout)
    print(f"  Eval queries    : {len(queries):,}")
    print(f"  Eval corpus     : {len(corpus):,}")

    # ── Write artefacts ───────────────────────────────────────────────────────
    print(f"\nWriting to {output_dir} …")

    out_train_pos = output_dir / "train_positives.jsonl"
    out_triplets  = output_dir / "train_triplets.jsonl"
    out_holdout   = output_dir / "holdout.jsonl"
    out_queries   = output_dir / "eval_queries.json"
    out_corpus    = output_dir / "eval_corpus.json"
    out_relevant  = output_dir / "eval_relevant.json"
    out_stats     = output_dir / "stats.json"

    save_jsonl(train_pos, out_train_pos)
    save_jsonl(holdout,   out_holdout)
    save_jsonl(triplets,  out_triplets)  # empty list → empty file is fine

    out_queries.write_text(json.dumps(queries,  indent=2, ensure_ascii=False))
    out_corpus.write_text( json.dumps(corpus,   indent=2, ensure_ascii=False))
    out_relevant.write_text(json.dumps(relevant, indent=2, ensure_ascii=False))

    # ── Stats manifest ────────────────────────────────────────────────────────
    stats = {
        "prepared_at":         datetime.now().isoformat(timespec="seconds"),
        "seed":                seed,
        "holdout_frac":        holdout_frac,
        "n_train_positives":   len(train_pos),
        "n_holdout":           len(holdout),
        "n_triplets":          len(triplets),
        "n_eval_queries":      len(queries),
        "n_eval_corpus":       len(corpus),
        "source_positives_md5": file_md5(positives_file),
        "source_negatives_md5": file_md5(negatives_file) if negatives_file.exists() else None,
    }
    out_stats.write_text(json.dumps(stats, indent=2))

    print("\n  File                     Records")
    print("  ─────────────────────────────────────────")
    print(f"  train_positives.jsonl    {len(train_pos):>6,}")
    print(f"  train_triplets.jsonl     {len(triplets):>6,}")
    print(f"  holdout.jsonl            {len(holdout):>6,}")
    print(f"  eval_queries.json        {len(queries):>6,}")
    print(f"  eval_corpus.json         {len(corpus):>6,}")
    print(f"  eval_relevant.json       {len(relevant):>6,}")
    print(f"  stats.json               —")

    print(f"\n✅  Data ready → {output_dir}")
    print(   "   Next: python3 scripts/finetune_embedder.py --model-path <path>")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Curate and split ANZSIC fine-tuning data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Compatible model formats for finetune_embedder.py
──────────────────────────────────────────────────
  Fine-tuning requires a full PyTorch model directory, NOT the ONNX files
  downloaded by scripts/download_model.py (those are inference-only).

  Compatible layouts (any SentenceTransformer-loadable directory):

    models/my-model/
    ├── config.json                ← HuggingFace model config
    ├── model.safetensors          ← PyTorch weights  (preferred)
    │   OR pytorch_model.bin       ← older format
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── special_tokens_map.json
    └── 1_Pooling/
        └── config.json            ← pooling strategy

  How to get compatible models
  ─────────────────────────────
  Option A — HF cache (already on disk):
    ls ~/.cache/huggingface/hub/
    # e.g. models--sentence-transformers--paraphrase-MiniLM-L6-v2
    # Pass the full snapshot path as --model-path

  Option B — Copy from unrestricted network:
    # On a machine with HF access:
    python -c "
      from sentence_transformers import SentenceTransformer
      m = SentenceTransformer('BAAI/bge-base-en-v1.5')
      m.save('./bge-base-en-v1.5')
    "
    # scp/rsync the folder to models/bge-base-en-v1.5/

  Recommended models by size
  ─────────────────────────────────────────────────────────────
  Model                              Dim   Params  Size (PT)
  sentence-transformers/all-MiniLM-L6-v2  384   22M     90 MB   ← fast
  sentence-transformers/paraphrase-MiniLM-L6-v2  384  22M  90MB ← trained
  BAAI/bge-small-en-v1.5             384   33M     130 MB
  BAAI/bge-base-en-v1.5              768  109M     210 MB  ← best quality
  BAAI/bge-large-en-v1.5            1024  335M     670 MB
  intfloat/e5-base-v2                768  109M     210 MB
  intfloat/e5-large-v2              1024  335M     670 MB
""",
    )
    parser.add_argument("--positives", type=Path, default=DEFAULT_POSITIVES,
                        help=f"Positive pairs JSONL (default: {DEFAULT_POSITIVES})")
    parser.add_argument("--negatives", type=Path, default=DEFAULT_NEGATIVES,
                        help=f"Hard negatives JSONL (default: {DEFAULT_NEGATIVES})")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--holdout", type=float, default=DEFAULT_HOLDOUT,
                        help=f"Holdout fraction 0–1 (default: {DEFAULT_HOLDOUT})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Random seed (default: {DEFAULT_SEED})")
    args = parser.parse_args()

    main(
        positives_file = args.positives,
        negatives_file = args.negatives,
        output_dir     = args.output_dir,
        holdout_frac   = args.holdout,
        seed           = args.seed,
    )
