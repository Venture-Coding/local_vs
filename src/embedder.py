"""
embedder.py — Model-agnostic embedding abstraction.

HuggingFace Hub is COMPLETELY BLOCKED in this environment.
GCS (storage.googleapis.com) IS accessible via the corporate cert bundle.

Backend selection (in priority order):
  1. "onnx"       — onnxruntime + tokenizers, loads a local ./models/<slug>/ directory
                    that was downloaded from GCS via scripts/download_model.py
                    → ZERO network calls, zero HF dependency
  2. "st_cached"  — sentence-transformers loading from a FULL local snapshot path
                    (e.g. ~/.cache/huggingface/hub/...snapshots/<hash>/)
                    → ZERO network calls (must set HF_HUB_OFFLINE=1 first)
  3. "st_online"  — sentence-transformers with HF model name  ← WILL FAIL, do not use

Recommended workflow:
  Phase 0 (now):  backend="st_cached", model_name=CACHED_PARAPHRASE_MINILM
  Phase 1:        run `python3 scripts/download_model.py bge-base-en-v1.5`
                  then: backend="onnx", model_name="bge-base-en-v1.5"

GCS-backed models (fastembed 0.7.x):
  sentence-transformers/all-MiniLM-L6-v2  22M   384-dim  ~90MB
  BAAI/bge-small-en                       ~33M  384-dim  ~130MB
  BAAI/bge-base-en                        109M  768-dim  ~420MB
  BAAI/bge-base-en-v1.5                   109M  768-dim  ~210MB  ← best quality
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

# ── Known cached HF snapshot (already on disk, zero downloads needed) ─────────
CACHED_PARAPHRASE_MINILM = str(Path.home() / (
    ".cache/huggingface/hub/"
    "models--sentence-transformers--paraphrase-MiniLM-L6-v2/"
    "snapshots/c9a2bfebc254878aee8c3aca9e6844d5bbb102d1"
))

# ── Local ONNX models dir (populated by scripts/download_model.py) ────────────
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


class Embedder:
    """
    Load-once, encode-many embedding wrapper.

    Examples
    --------
    # Phase 0 — use cached HF snapshot, no network:
    e = Embedder(CACHED_PARAPHRASE_MINILM, backend="st_cached")

    # Phase 1 — after running: python3 scripts/download_model.py bge-base-en-v1.5
    e = Embedder("bge-base-en-v1.5", backend="onnx")
    """

    def __init__(
        self,
        model_name: str,
        backend: str = "st_cached",   # "st_cached" | "onnx"
        models_dir: str | Path | None = None,
    ):
        self.model_name  = model_name
        self.backend     = backend
        self.models_dir  = Path(models_dir) if models_dir else MODELS_DIR
        self._model      = None   # loaded lazily
        self._tokenizer  = None
        self._dim: int   = 0

    # ── Lazy load ──────────────────────────────────────────────────────────────
    def _load(self) -> None:
        if self.backend == "st_cached":
            self._load_st_cached()
        elif self.backend == "onnx":
            self._load_onnx()
        else:
            raise ValueError(
                f"Unknown backend '{self.backend}'. "
                f"Use 'st_cached' (local cached snapshot) or 'onnx' (downloaded ONNX)."
            )

    def _load_st_cached(self) -> None:
        """
        Load from a fully local sentence-transformers snapshot.
        Sets HF_HUB_OFFLINE + TRANSFORMERS_OFFLINE to guarantee zero network calls.
        """
        import os
        os.environ["HF_HUB_OFFLINE"]      = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"]  = "1"

        model_path = Path(self.model_name)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Local model path not found: {self.model_name}\n"
                f"Use the pre-cached snapshot at:\n  {CACHED_PARAPHRASE_MINILM}"
            )

        from sentence_transformers import SentenceTransformer
        self._model  = SentenceTransformer(str(model_path))
        self._dim    = self._model.get_sentence_embedding_dimension()
        print(f"✅ st_cached: {model_path.name}  dim={self._dim}")

    def _load_onnx(self) -> None:
        """
        Load a model downloaded from GCS by scripts/download_model.py.
        Uses onnxruntime + tokenizers — zero HF dependency.
        """
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = self.models_dir / self.model_name
        if not model_dir.exists():
            raise FileNotFoundError(
                f"Model not found at: {model_dir}\n"
                f"Download it first:\n"
                f"  python3 scripts/download_model.py {self.model_name}"
            )

        # Find the ONNX file (may be named model.onnx or model_quantized.onnx etc.)
        onnx_files = sorted(model_dir.rglob("*.onnx"))
        if not onnx_files:
            raise FileNotFoundError(f"No .onnx file found in {model_dir}")
        # Prefer non-quantized if available, else take first
        onnx_path = next(
            (f for f in onnx_files if "quantized" not in f.name.lower()),
            onnx_files[0]
        )

        # Tokenizer
        tok_path = model_dir / "tokenizer.json"
        if not tok_path.exists():
            # Search recursively
            candidates = list(model_dir.rglob("tokenizer.json"))
            if not candidates:
                raise FileNotFoundError(f"tokenizer.json not found in {model_dir}")
            tok_path = candidates[0]

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Silence onnxruntime warnings
        opts.log_severity_level = 3

        self._session    = ort.InferenceSession(str(onnx_path), opts)
        self._tokenizer  = Tokenizer.from_file(str(tok_path))
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self._tokenizer.enable_truncation(max_length=512)

        # Read dim from dim.txt written by download_model.py, or probe
        dim_file = model_dir / "dim.txt"
        if dim_file.exists():
            self._dim = int(dim_file.read_text().strip())
        else:
            probe = self._run_onnx(["probe sentence"])
            self._dim = probe.shape[1]

        print(f"✅ onnx: {self.model_name}  dim={self._dim}  onnx={onnx_path.name}")

    def _run_onnx(self, texts: list[str]) -> np.ndarray:
        """Run tokenisation → ONNX inference → mean-pool → L2-normalise."""
        import numpy as np
        encoded  = self._tokenizer.encode_batch(texts)
        input_ids      = np.array([e.ids              for e in encoded], dtype=np.int64)
        attention_mask = np.array([e.attention_mask   for e in encoded], dtype=np.int64)
        token_type_ids = np.zeros_like(input_ids)

        inputs = {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        }
        # Only pass inputs the model actually expects
        expected = {i.name for i in self._session.get_inputs()}
        inputs   = {k: v for k, v in inputs.items() if k in expected}

        outputs = self._session.run(None, inputs)
        # outputs[0] is typically (batch, seq_len, hidden) or (batch, hidden)
        hidden = outputs[0]
        if hidden.ndim == 3:
            # Mean pooling with attention mask
            mask = attention_mask[:, :, np.newaxis].astype(np.float32)
            embs = (hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1e-9)
        else:
            embs = hidden   # already pooled (CLS or similar)

        # L2 normalise
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (embs / norms).astype(np.float32)

    # ── Public API ─────────────────────────────────────────────────────────────
    @property
    def dim(self) -> int:
        if self._model is None and not hasattr(self, "_session"):
            self._load()
        return self._dim

    def encode(
        self,
        texts: list[str],
        batch_size: int = 64,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Returns L2-normalised float32 array of shape (n, dim).
        Cosine similarity = dot product on L2-normed vectors.
        """
        if self._model is None and not hasattr(self, "_session"):
            self._load()

        if self.backend == "onnx":
            # Process in batches
            all_vecs = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                all_vecs.append(self._run_onnx(batch))
                if show_progress:
                    print(f"  Encoded {min(i+batch_size, len(texts))}/{len(texts)}", end="\r")
            if show_progress:
                print()
            return np.vstack(all_vecs)

        else:  # st_cached
            raw = self._model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float32)
            return raw


def list_gcs_models() -> None:
    """Print all GCS-downloadable models (no HF Hub needed)."""
    from scripts.download_model import GCS_MODELS, MODELS_DIR
    print(f"  {'Slug':<22}  {'MB':>5}  {'Dim':>5}  Status     Note")
    print("  " + "─" * 70)
    for slug, info in GCS_MODELS.items():
        dest   = MODELS_DIR / slug
        status = "✅ cached" if (dest / "model.onnx").exists() else "  download"
        print(f"  {slug:<22}  {info['size_mb']:>5}  {info['dim']:>5}"
              f"  {status:<10} {info['note']}")
