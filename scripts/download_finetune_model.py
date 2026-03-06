"""
download_finetune_model.py
==========================
Downloads full PyTorch SentenceTransformer models from HuggingFace Hub and
saves them to ./models/<slug>/ for use with finetune_embedder.py.

Unlike download_model.py (ONNX/inference only), models saved here contain
model.safetensors weights and are fully fine-tunable.

Usage
-----
    # Check connectivity and list what's available / already cached
    python3 scripts/download_finetune_model.py --list

    # Download a specific model (requires HF Hub access)
    python3 scripts/download_finetune_model.py bge-base-en-v1.5
    python3 scripts/download_finetune_model.py paraphrase-MiniLM-L6-v2

    # Download multiple
    python3 scripts/download_finetune_model.py bge-small-en-v1.5 bge-base-en-v1.5

    # Copy from local HF cache (works even when HF is BLOCKED — no network needed)
    python3 scripts/download_finetune_model.py --from-cache bge-base-en-v1.5

    # Show what's currently in ~/.cache/huggingface/hub/
    python3 scripts/download_finetune_model.py --list-cache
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
import shutil
import time
from pathlib import Path

MODELS_DIR = Path(ROOT) / "models"
HF_CACHE   = Path.home() / ".cache" / "huggingface" / "hub"

# ---------------------------------------------------------------------------
# Catalogue of recommended fine-tuneable models
# ---------------------------------------------------------------------------
# These all load via SentenceTransformer(hf_name) when HF Hub is accessible.
# Dim and size are approximate.

CATALOGUE: dict[str, dict] = {
    "paraphrase-MiniLM-L6-v2": {
        "hf_name":  "sentence-transformers/paraphrase-MiniLM-L6-v2",
        "dim":      384,
        "size_mb":  90,
        "params":   "22M",
        "note":     "Default base model — already cached if you ran finetune_embedder.py",
    },
    "all-MiniLM-L6-v2": {
        "hf_name":  "sentence-transformers/all-MiniLM-L6-v2",
        "dim":      384,
        "size_mb":  90,
        "params":   "22M",
        "note":     "Trained on more diverse data than paraphrase variant",
    },
    "bge-small-en-v1.5": {
        "hf_name":  "BAAI/bge-small-en-v1.5",
        "dim":      384,
        "size_mb":  130,
        "params":   "33M",
        "note":     "Faster inference than base; good quality/speed balance",
    },
    "bge-base-en-v1.5": {
        "hf_name":  "BAAI/bge-base-en-v1.5",
        "dim":      768,
        "size_mb":  210,
        "params":   "109M",
        "note":     "★ Best quality in accessible range — RECOMMENDED",
    },
    "bge-large-en-v1.5": {
        "hf_name":  "BAAI/bge-large-en-v1.5",
        "dim":      1024,
        "size_mb":  670,
        "params":   "335M",
        "note":     "Highest quality; slow on CPU/MPS",
    },
    "e5-base-v2": {
        "hf_name":  "intfloat/e5-base-v2",
        "dim":      768,
        "size_mb":  210,
        "params":   "109M",
        "note":     "Strong alternative to BGE base",
    },
    "e5-large-v2": {
        "hf_name":  "intfloat/e5-large-v2",
        "dim":      1024,
        "size_mb":  670,
        "params":   "335M",
        "note":     "Large E5 — needs good GPU for fine-tuning",
    },
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dest_dir(slug: str) -> Path:
    return MODELS_DIR / slug


def _is_downloaded(slug: str) -> bool:
    d = _dest_dir(slug)
    return (d / "model.safetensors").exists() or (d / "pytorch_model.bin").exists()


def _hf_cache_snapshot(slug: str) -> Path | None:
    """Find the latest snapshot in the HF cache for a given catalogue entry."""
    if slug not in CATALOGUE:
        return None
    hf_name    = CATALOGUE[slug]["hf_name"]
    cache_name = "models--" + hf_name.replace("/", "--")
    snapshots  = HF_CACHE / cache_name / "snapshots"
    if not snapshots.exists():
        return None
    snaps = sorted(snapshots.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    # Prefer snapshot that has model.safetensors
    for snap in snaps:
        if (snap / "model.safetensors").exists() or (snap / "pytorch_model.bin").exists():
            return snap
    return snaps[0] if snaps else None


def check_hf_connectivity() -> bool:
    """Try a lightweight HEAD request to huggingface.co."""
    try:
        import requests
        r = requests.head("https://huggingface.co", timeout=8,
                          verify=os.environ.get("SSL_CERT_FILE", True))
        return r.status_code < 500
    except Exception:
        return False


def list_models(check_network: bool = True) -> None:
    if check_network:
        print("Checking HuggingFace Hub connectivity …", end=" ", flush=True)
        reachable = check_hf_connectivity()
        print("✅ reachable" if reachable else "❌ BLOCKED (corporate proxy / offline)")
    else:
        reachable = None

    print(f"\n{'Slug':<26}  {'Dim':>5}  {'MB':>5}  {'Params':>6}  Status")
    print("─" * 80)
    for slug, info in CATALOGUE.items():
        if _is_downloaded(slug):
            status = "✅ in models/"
        elif _hf_cache_snapshot(slug):
            status = "📦 in HF cache (use --from-cache)"
        elif reachable:
            status = "⬇  available to download"
        else:
            status = "⛔  HF blocked — copy manually"
        print(f"  {slug:<24}  {info['dim']:>5}  {info['size_mb']:>5}  {info['params']:>6}  "
              f"{status}   {info['note']}")
    print()


def list_hf_cache() -> None:
    """Show all sentence-transformer / embedding models in the local HF cache."""
    if not HF_CACHE.exists():
        print(f"HF cache not found: {HF_CACHE}")
        return

    print(f"\nHF cache: {HF_CACHE}\n")
    found = False
    for model_dir in sorted(HF_CACHE.iterdir()):
        if not model_dir.is_dir() or not model_dir.name.startswith("models--"):
            continue
        snapshots = model_dir / "snapshots"
        if not snapshots.exists():
            continue
        snaps = list(snapshots.iterdir())
        has_weights = any(
            (s / "model.safetensors").exists() or (s / "pytorch_model.bin").exists()
            for s in snaps
        )
        weight_tag = "✅ has weights" if has_weights else "⚠️  no weights found"
        size_mb = sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file()) >> 20
        slug = model_dir.name.replace("models--", "").replace("--", "/")
        print(f"  {slug:<50}  {size_mb:>5} MB  {weight_tag}")
        found = True

    if not found:
        print("  (cache is empty)")
    print()


def copy_from_cache(slug: str, force: bool = False) -> Path:
    """Copy a model from the HF snapshot cache into models/<slug>/."""
    snap = _hf_cache_snapshot(slug)
    if snap is None:
        print(f"❌  '{slug}' not found in HF cache ({HF_CACHE})")
        print(   "   Run --list-cache to see what is cached.")
        sys.exit(1)

    dest = _dest_dir(slug)
    if _is_downloaded(slug) and not force:
        print(f"✅  Already in models/: {dest}")
        print(   "   Use --force to overwrite.")
        return dest

    print(f"Copying from HF cache …")
    print(f"  Source : {snap}")
    print(f"  Dest   : {dest}")

    if dest.exists() and force:
        shutil.rmtree(dest)

    shutil.copytree(snap, dest)

    # Verify
    weights = dest / "model.safetensors"
    if not weights.exists():
        weights = dest / "pytorch_model.bin"

    if weights.exists():
        size_mb = weights.stat().st_size >> 20
        print(f"\n✅  Copied  →  {dest}")
        print(f"   Weights : {weights.name}  ({size_mb} MB)")
    else:
        print(f"⚠️  Copied but no weight file found — check {dest}")

    return dest


def download_from_hf(slug: str, force: bool = False) -> Path:
    """Download a model from HuggingFace Hub and save it to models/<slug>/."""
    if slug not in CATALOGUE:
        print(f"❌  Unknown slug '{slug}'.")
        print("   Known slugs:", ", ".join(CATALOGUE))
        print("   Or pass a raw HF model ID with --hf-name, e.g.:")
        print("   python3 scripts/download_finetune_model.py --hf-name BAAI/bge-base-en-v1.5")
        sys.exit(1)

    dest = _dest_dir(slug)
    if _is_downloaded(slug) and not force:
        print(f"✅  Already in models/: {dest}  (use --force to re-download)")
        return dest

    hf_name = CATALOGUE[slug]["hf_name"]
    dim     = CATALOGUE[slug]["dim"]
    size_mb = CATALOGUE[slug]["size_mb"]

    print(f"\nDownloading  {slug}")
    print(f"  HF repo   : {hf_name}")
    print(f"  Size      : ~{size_mb} MB  |  dim={dim}")
    print(f"  Saving to : {dest}")
    print()

    # Temporarily allow network for the download
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.pop(key, None)

    try:
        from sentence_transformers import SentenceTransformer
        t0    = time.perf_counter()
        model = SentenceTransformer(hf_name)
        dest.mkdir(parents=True, exist_ok=True)
        model.save(str(dest))
        elapsed = time.perf_counter() - t0

        # Verify
        weights = dest / "model.safetensors"
        if not weights.exists():
            weights = dest / "pytorch_model.bin"

        actual_mb = (weights.stat().st_size >> 20) if weights.exists() else 0
        print(f"\n✅  Saved  →  {dest}")
        print(f"   Weights : {weights.name}  ({actual_mb} MB)")
        print(f"   Time    : {elapsed:.1f}s")

    except Exception as exc:
        print(f"\n❌  Download failed: {exc}")
        print()
        print("HuggingFace Hub is likely blocked in this environment.")
        print("Options:")
        print("  1. If already in HF cache:  python3 scripts/download_finetune_model.py --from-cache", slug)
        print("  2. Download on an unrestricted machine and rsync here:")
        print(f"     python -c \"from sentence_transformers import SentenceTransformer; SentenceTransformer('{hf_name}').save('./models/{slug}')\"")
        print(f"     rsync -av ./models/{slug}/ {dest}/")
        sys.exit(1)
    finally:
        # Restore offline mode
        os.environ["HF_HUB_OFFLINE"]      = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    return dest


def download_arbitrary(hf_name: str, slug: str | None, force: bool = False) -> Path:
    """Download any HF model by its full repo name (not restricted to catalogue)."""
    if slug is None:
        slug = hf_name.replace("/", "--")

    dest = MODELS_DIR / slug
    if ((dest / "model.safetensors").exists() or (dest / "pytorch_model.bin").exists()) and not force:
        print(f"✅  Already in models/: {dest}  (use --force to re-download)")
        return dest

    print(f"\nDownloading  {hf_name}  →  models/{slug}/")

    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.pop(key, None)

    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(hf_name)
        dest.mkdir(parents=True, exist_ok=True)
        model.save(str(dest))
        print(f"\n✅  Saved  →  {dest}")
    except Exception as exc:
        print(f"\n❌  Download failed: {exc}")
        sys.exit(1)
    finally:
        os.environ["HF_HUB_OFFLINE"]      = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    return dest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download fine-tuneable PyTorch embedding models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  # Check HF access and see all model statuses
  python3 scripts/download_finetune_model.py --list

  # Download from HF (requires network access to huggingface.co)
  python3 scripts/download_finetune_model.py bge-base-en-v1.5

  # Download multiple
  python3 scripts/download_finetune_model.py bge-small-en-v1.5 bge-base-en-v1.5

  # Copy from local HF cache (works OFFLINE — no network needed)
  python3 scripts/download_finetune_model.py --from-cache bge-base-en-v1.5

  # Download any HF model not in the catalogue (by full repo name)
  python3 scripts/download_finetune_model.py --hf-name sentence-transformers/multi-qa-mpnet-base-dot-v1

  # Show all models currently in ~/.cache/huggingface/hub/
  python3 scripts/download_finetune_model.py --list-cache
""",
    )

    parser.add_argument(
        "slugs", nargs="*",
        help="One or more model slugs from the catalogue (see --list)",
    )
    parser.add_argument(
        "--from-cache", action="store_true",
        help="Copy from local HF snapshot cache instead of downloading (works offline)",
    )
    parser.add_argument(
        "--hf-name", default=None,
        help="Download any HF model by full repo name (e.g. BAAI/bge-base-en-v1.5)",
    )
    parser.add_argument(
        "--output-slug", default=None,
        help="Custom folder name under models/ when using --hf-name",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List catalogued models with download status and HF connectivity check",
    )
    parser.add_argument(
        "--list-cache", action="store_true",
        help="Show embedding models in the local HF cache (~/.cache/huggingface/hub/)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite existing models/ directory",
    )

    args = parser.parse_args()

    # ── Dispatch ──────────────────────────────────────────────────────────────
    if args.list_cache:
        list_hf_cache()

    elif args.list:
        list_models()

    elif args.hf_name:
        download_arbitrary(args.hf_name, args.output_slug, force=args.force)

    elif args.slugs:
        for slug in args.slugs:
            if args.from_cache:
                copy_from_cache(slug, force=args.force)
            else:
                # Try HF first; if blocked, fall back to cache automatically
                print(f"\nChecking HF connectivity …", end=" ", flush=True)
                reachable = check_hf_connectivity()
                if reachable:
                    print("✅ reachable")
                    download_from_hf(slug, force=args.force)
                else:
                    print("❌ BLOCKED")
                    snap = _hf_cache_snapshot(slug)
                    if snap:
                        print(f"   Found in local HF cache — copying instead …")
                        copy_from_cache(slug, force=args.force)
                    else:
                        print(f"\n❌  HF is blocked and '{slug}' is not in the local cache.")
                        print("   Download on an unrestricted machine:")
                        hf_name = CATALOGUE.get(slug, {}).get("hf_name", slug)
                        print(f"     python -c \"from sentence_transformers import SentenceTransformer; "
                              f"SentenceTransformer('{hf_name}').save('./models/{slug}')\"")
                        print(f"     rsync -av ./models/{slug}/ <this-machine>:{MODELS_DIR}/{slug}/")
                        sys.exit(1)

    else:
        # No args — show list as default
        list_models()
