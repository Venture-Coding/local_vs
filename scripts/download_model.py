"""
download_model.py — Download embedding model ONNX files from GCS.

HuggingFace Hub is BLOCKED in this environment.
GCS (storage.googleapis.com) IS accessible via the corporate cert bundle.

This script downloads the fastembed ONNX tar.gz from GCS and extracts it
to ./models/<model-slug>/, which the Embedder class loads directly via onnxruntime.

Usage:
    python3 scripts/download_model.py                       # downloads default model
    python3 scripts/download_model.py bge-base-en-v1.5      # specific model
    python3 scripts/download_model.py --list                 # show available models
"""
from __future__ import annotations

import argparse
import sys
import tarfile
import shutil
from pathlib import Path

import requests

# ── Corporate cert bundle (exported from macOS keychain) ──────────────────────
CORP_CERT  = "/tmp/corp_certs.pem"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# ── GCS-backed models (verified accessible without HF Hub) ────────────────────
# URL source: fastembed.TextEmbedding.list_supported_models() → sources.url
GCS_MODELS: dict[str, dict] = {
    "all-MiniLM-L6-v2": {
        "hf_name": "sentence-transformers/all-MiniLM-L6-v2",
        "url":     "https://storage.googleapis.com/qdrant-fastembed/sentence-transformers-all-MiniLM-L6-v2.tar.gz",
        "dim":     384,
        "size_mb": 90,
        "note":    "22M params — fast baseline",
    },
    "bge-small-en": {
        "hf_name": "BAAI/bge-small-en",
        "url":     "https://storage.googleapis.com/qdrant-fastembed/BAAI-bge-small-en.tar.gz",
        "dim":     384,
        "size_mb": 130,
        "note":    "~33M params",
    },
    "bge-base-en": {
        "hf_name": "BAAI/bge-base-en",
        "url":     "https://storage.googleapis.com/qdrant-fastembed/fast-bge-base-en.tar.gz",
        "dim":     768,
        "size_mb": 420,
        "note":    "109M params — full precision",
    },
    "bge-base-en-v1.5": {
        "hf_name": "BAAI/bge-base-en-v1.5",
        "url":     "https://storage.googleapis.com/qdrant-fastembed/fast-bge-base-en-v1.5.tar.gz",
        "dim":     768,
        "size_mb": 210,
        "note":    "109M params — quantized ONNX ← RECOMMENDED",
    },
}


def list_models() -> None:
    print(f"\n{'Slug':<22}  {'MB':>5}  {'Dim':>5}  Note")
    print("─" * 60)
    for slug, info in GCS_MODELS.items():
        dest = MODELS_DIR / slug
        status = "✅ downloaded" if (dest / "model.onnx").exists() else "  not cached"
        print(f"  {slug:<20}  {info['size_mb']:>5}  {info['dim']:>5}  {info['note']}  {status}")
    print()


def download_model(slug: str, force: bool = False) -> Path:
    if slug not in GCS_MODELS:
        print(f"❌ Unknown model '{slug}'. Run with --list to see options.")
        sys.exit(1)

    info     = GCS_MODELS[slug]
    dest_dir = MODELS_DIR / slug
    onnx_f   = dest_dir / "model.onnx"

    if onnx_f.exists() and not force:
        print(f"✅ Already downloaded: {dest_dir}")
        return dest_dir

    dest_dir.mkdir(parents=True, exist_ok=True)
    tar_path = dest_dir / "_download.tar.gz"

    print(f"Downloading {slug}  ({info['size_mb']} MB)  from GCS...")
    print(f"  URL: {info['url']}")

    # ── Stream download with progress ─────────────────────────────────────────
    cert = CORP_CERT if Path(CORP_CERT).exists() else True
    with requests.get(info["url"], stream=True, verify=cert, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        with open(tar_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):   # 1 MB chunks
                f.write(chunk)
                downloaded += len(chunk)
                pct = downloaded / total * 100 if total else 0
                print(f"  {pct:5.1f}%  {downloaded >> 20} / {total >> 20} MB", end="\r")
    print(f"\n  Download complete ({downloaded >> 20} MB)")

    # ── Extract ───────────────────────────────────────────────────────────────
    print(f"  Extracting to {dest_dir} ...")
    with tarfile.open(tar_path, "r:gz") as tf:
        # Flatten: strip the top-level directory in the archive if present
        members = tf.getmembers()
        top_dirs = {m.name.split("/")[0] for m in members}

        for member in members:
            # Strip common prefix (the archive top-level folder)
            parts = member.name.split("/", 1)
            if len(parts) == 2:
                member.name = parts[1]
            if not member.name:
                continue
            tf.extract(member, dest_dir)

    tar_path.unlink()   # remove the tar.gz after extraction

    # ── Verify ────────────────────────────────────────────────────────────────
    onnx_candidates = list(dest_dir.rglob("*.onnx"))
    if not onnx_candidates:
        print(f"⚠️  No .onnx file found in {dest_dir} — check archive contents:")
        for f in dest_dir.rglob("*"):
            print(f"   {f.relative_to(dest_dir)}")
    else:
        print(f"✅ Model ready: {dest_dir}")
        print(f"   ONNX: {[str(f.relative_to(dest_dir)) for f in onnx_candidates]}")
        # Write a dim record for the embedder to read
        (dest_dir / "dim.txt").write_text(str(info["dim"]))
        (dest_dir / "hf_name.txt").write_text(info["hf_name"])

    return dest_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", default="bge-base-en-v1.5",
                        help="Model slug to download (default: bge-base-en-v1.5)")
    parser.add_argument("--list",  action="store_true", help="List available models")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    parser.add_argument("--all",   action="store_true", help="Download all GCS models")
    args = parser.parse_args()

    if args.list:
        list_models()
    elif args.all:
        for slug in GCS_MODELS:
            download_model(slug, force=args.force)
    else:
        download_model(args.model, force=args.force)
