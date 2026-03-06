"""
finetune_embedder.py
====================
Fine-tunes ANY local SentenceTransformer-compatible model on prepared ANZSIC
training data using MultipleNegativesRankingLoss + optional TripletLoss.

Prerequisites
-------------
  1. Prepare data first:
       python3 scripts/prepare_finetune_data.py
     This creates training_data/prepared/ with all required files.

  2. Place a PyTorch model into models/<name>/ (see compatible formats below).

Compatible model formats
------------------------
  Fine-tuning requires PyTorch weights, NOT the ONNX files from download_model.py.
  The model directory must be loadable by SentenceTransformer(), e.g.:

    models/my-model/
    ├── config.json
    ├── model.safetensors   (or pytorch_model.bin)
    ├── tokenizer.json
    ├── tokenizer_config.json
    └── 1_Pooling/config.json

  How to obtain PyTorch models
  ────────────────────────────
  A) Already cached on disk (HF snapshot):
       ls ~/.cache/huggingface/hub/
       # pass the full snapshot path as --model-path

  B) Copy from an unrestricted machine:
       python -c "
         from sentence_transformers import SentenceTransformer
         SentenceTransformer('BAAI/bge-base-en-v1.5').save('./models/bge-base-en-v1.5')
       "

  Recommended models
  ──────────────────
  Model                                      Dim   Params  PT size
  paraphrase-MiniLM-L6-v2                    384   22M      90 MB  ← default
  all-MiniLM-L6-v2                           384   22M      90 MB
  BAAI/bge-small-en-v1.5                     384   33M     130 MB
  BAAI/bge-base-en-v1.5                      768  109M     210 MB  ← best quality
  BAAI/bge-large-en-v1.5                    1024  335M     670 MB
  intfloat/e5-base-v2                        768  109M     210 MB

Inputs (read from --data-dir, produced by prepare_finetune_data.py)
--------------------------------------------------------------------
  train_positives.jsonl   — {"query": ..., "positive": ...}
  train_triplets.jsonl    — {"anchor": ..., "positive": ..., "negative": ...}
  eval_queries.json       — {qid: query_text}
  eval_corpus.json        — {cid: corpus_text}
  eval_relevant.json      — {qid: [cid, ...]}

Output
------
  models/<model-slug>-anzsic-finetuned/   — ready to load with SentenceTransformer()

Usage
-----
    # Step 1: prepare data (once)
    python3 scripts/prepare_finetune_data.py

    # Step 2: fine-tune (choose any local model)
    python3 scripts/finetune_embedder.py
    python3 scripts/finetune_embedder.py --model-path models/bge-base-en-v1.5
    python3 scripts/finetune_embedder.py --model-path ~/.cache/huggingface/hub/models--BAAI--bge-base-en-v1.5/snapshots/<hash>
    python3 scripts/finetune_embedder.py --model-path models/bge-base-en-v1.5 --epochs 5 --batch-size 32 --output-dir models/my-run
"""

from __future__ import annotations

# ── SSL fix MUST be first ─────────────────────────────────────────────────────
import sys
import os

LOCAL_VS = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if LOCAL_VS not in sys.path:
    sys.path.insert(0, LOCAL_VS)

from src.ssl_corp_fix import apply_corp_ssl_fix
apply_corp_ssl_fix()

# ── HF Hub offline — prevent any accidental network calls ────────────────────
os.environ["HF_HUB_OFFLINE"]      = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# ── Standard imports ──────────────────────────────────────────────────────────
import argparse
import json
import math
from pathlib import Path

# ── sentence-transformers ─────────────────────────────────────────────────────
from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from torch.utils.data import DataLoader

from src.embedder import CACHED_PARAPHRASE_MINILM

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
ROOT             = Path(LOCAL_VS)
DEFAULT_MODEL    = CACHED_PARAPHRASE_MINILM          # paraphrase-MiniLM-L6-v2
DEFAULT_DATA_DIR = ROOT / "training_data" / "prepared"
EVALS_DIR        = ROOT / "evals" / "finetune_results"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def detect_device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def model_slug(model_path: str) -> str:
    """Derive a short slug from a model path for the output directory name."""
    name = Path(model_path).name
    # HF snapshot dirs look like a hash — walk up to find the model name
    if len(name) == 40 and all(c in "0123456789abcdef" for c in name):
        # parent is 'snapshots', grandparent is 'models--org--name'
        model_name = Path(model_path).parent.parent.name
        name = model_name.replace("models--", "").replace("--", "-")
    return name


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(
    model_path:  str,
    data_dir:    Path,
    output_dir:  Path | None,
    epochs:      int,
    batch_size:  int,
    warmup_frac: float,
    save_checkpoints: bool,
) -> None:

    # ── Validate data directory ───────────────────────────────────────────
    required_files = [
        data_dir / "train_positives.jsonl",
        data_dir / "eval_queries.json",
        data_dir / "eval_corpus.json",
        data_dir / "eval_relevant.json",
    ]
    missing = [f for f in required_files if not f.exists()]
    if missing:
        print("❌  Missing prepared data files:")
        for f in missing:
            print(f"     {f}")
        print("\n   Run first:  python3 scripts/prepare_finetune_data.py")
        sys.exit(1)

    # ── Resolve output directory ──────────────────────────────────────────
    slug = model_slug(model_path)
    if output_dir is None:
        output_dir = ROOT / "models" / f"{slug}-anzsic-finetuned"

    output_dir.mkdir(parents=True, exist_ok=True)
    EVALS_DIR.mkdir(parents=True, exist_ok=True)

    device = detect_device()
    print(f"Device               : {device}")
    print(f"Model path           : {model_path}")
    print(f"Data directory       : {data_dir}")
    print(f"Output directory     : {output_dir}")
    print(f"Epochs / batch size  : {epochs} / {batch_size}")

    # ── Load model ────────────────────────────────────────────────────────
    print("\nLoading model …")
    model = SentenceTransformer(model_path, device=device)
    dim   = model.get_sentence_embedding_dimension()
    print(f"  Dimension : {dim}")

    # ── Load training data ────────────────────────────────────────────────
    train_pos = load_jsonl(data_dir / "train_positives.jsonl")
    triplets  = load_jsonl(data_dir / "train_triplets.jsonl")
    print(f"\nTrain positives loaded : {len(train_pos):,}")
    print(f"Train triplets loaded  : {len(triplets):,}")

    if not train_pos:
        print("❌  train_positives.jsonl is empty — nothing to train on.")
        sys.exit(1)

    # ── Build training examples ───────────────────────────────────────────
    mnrl_examples = [
        InputExample(texts=[r["query"], r["positive"]])
        for r in train_pos
    ]
    triplet_examples = [
        InputExample(texts=[r["anchor"], r["positive"], r["negative"]])
        for r in triplets
    ]

    mnrl_loader    = DataLoader(mnrl_examples,    shuffle=True, batch_size=batch_size)
    triplet_loader = DataLoader(triplet_examples, shuffle=True, batch_size=batch_size) \
                     if triplet_examples else None

    mnrl_loss    = losses.MultipleNegativesRankingLoss(model)
    triplet_loss = losses.TripletLoss(model) if triplet_examples else None

    if triplet_loader and triplet_loss:
        train_objectives = [(mnrl_loader, mnrl_loss), (triplet_loader, triplet_loss)]
        print("Training objectives  : MNRL + TripletLoss (interleaved)")
    else:
        train_objectives = [(mnrl_loader, mnrl_loss)]
        print("Training objectives  : MNRL only")

    # ── Load eval dicts ───────────────────────────────────────────────────
    eval_queries  = load_json(data_dir / "eval_queries.json")
    eval_corpus   = load_json(data_dir / "eval_corpus.json")
    eval_relevant = {k: set(v) for k, v in load_json(data_dir / "eval_relevant.json").items()}
    print(f"\nEval queries  : {len(eval_queries):,}")
    print(f"Eval corpus   : {len(eval_corpus):,}")

    evaluator = InformationRetrievalEvaluator(
        queries=eval_queries,
        corpus=eval_corpus,
        relevant_docs=eval_relevant,
        name="anzsic_holdout",
        batch_size=min(64, batch_size),
        show_progress_bar=False,
        main_score_function="cosine",
        write_csv=True,
    )

    # ── Training schedule ─────────────────────────────────────────────────
    steps_per_epoch = math.ceil(len(mnrl_examples) / batch_size)
    total_steps     = steps_per_epoch * epochs
    warmup_steps    = max(1, int(total_steps * warmup_frac))

    print(f"\nSteps per epoch      : {steps_per_epoch}")
    print(f"Total steps          : {total_steps}")
    print(f"Warmup steps         : {warmup_steps}")
    print()

    # ── Train ─────────────────────────────────────────────────────────────
    print("=" * 60)
    print("TRAINING")
    print("=" * 60)

    fit_kwargs: dict = dict(
        train_objectives  = train_objectives,
        evaluator         = evaluator,
        epochs            = epochs,
        warmup_steps      = warmup_steps,
        output_path       = str(output_dir),
        save_best_model   = True,
        show_progress_bar = True,
        evaluation_steps  = max(1, steps_per_epoch // 2),
    )
    if save_checkpoints:
        fit_kwargs["checkpoint_save_steps"] = steps_per_epoch
        fit_kwargs["checkpoint_path"]       = str(output_dir / "checkpoints")

    model.fit(**fit_kwargs)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Best model saved → {output_dir}")
    print(f"Eval results     → {EVALS_DIR}")
    print()
    print("To use the fine-tuned model:")
    print("  from sentence_transformers import SentenceTransformer")
    print(f"  m = SentenceTransformer('{output_dir}')")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune any local SentenceTransformer model on ANZSIC data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-path", default=DEFAULT_MODEL,
        help=(
            "Local path to a PyTorch SentenceTransformer model directory. "
            f"Default: paraphrase-MiniLM-L6-v2 HF snapshot. "
            "Examples: models/bge-base-en-v1.5  OR  ~/.cache/huggingface/hub/models--BAAI--bge-base-en-v1.5/snapshots/<hash>"
        ),
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR,
        help=f"Directory containing prepared training files (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output directory for fine-tuned model. Default: models/<model-slug>-anzsic-finetuned",
    )
    parser.add_argument("--epochs",     type=int,   default=3,    help="Training epochs (default 3)")
    parser.add_argument("--batch-size", type=int,   default=64,   help="Batch size (default 64)")
    parser.add_argument("--warmup",     type=float, default=0.10, help="Warmup fraction (default 0.10)")
    parser.add_argument(
        "--save-checkpoints", action="store_true", default=False,
        help="Save per-epoch checkpoints (adds ~500MB per epoch; off by default)",
    )
    args = parser.parse_args()

    main(
        model_path       = args.model_path,
        data_dir         = args.data_dir,
        output_dir       = args.output_dir,
        epochs           = args.epochs,
        batch_size       = args.batch_size,
        warmup_frac      = args.warmup,
        save_checkpoints = args.save_checkpoints,
    )
