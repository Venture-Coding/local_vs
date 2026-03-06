# Fine-tuning Embedding Models

Fine-tunes any local SentenceTransformer-compatible model on ANZSIC training data.  
Run `prepare_finetune_data.py` first — see [finetuning-data-prep.md](finetuning-data-prep.md).

---

## Prerequisites

**1. Activate the virtualenv**
```bash
source /Users/s748779/CEP_AI/anzsic_mapping/.venv/bin/activate
```

**2. Prepare training data** (once, or when source pairs change)
```bash
python3 scripts/prepare_finetune_data.py
```

**3. Place a compatible model in `models/`** — see [Compatible Models](#compatible-models) below.

---

## Quickstart

```bash
# Fine-tune using the default paraphrase-MiniLM-L6-v2 (already cached)
python3 scripts/finetune_embedder.py

# Fine-tune a different local model
python3 scripts/finetune_embedder.py --model-path models/bge-base-en-v1.5

# Fine-tune with custom settings
python3 scripts/finetune_embedder.py \
  --model-path models/bge-base-en-v1.5 \
  --epochs 5 \
  --batch-size 32 \
  --output-dir models/bge-anzsic-v2
```

---

## CLI options

| Flag | Default | Description |
|---|---|---|
| `--model-path` | Cached MiniLM snapshot | Local path to a PyTorch model directory |
| `--data-dir` | `training_data/prepared/` | Directory of prepared training files |
| `--output-dir` | `models/<slug>-anzsic-finetuned/` | Where to save the fine-tuned model |
| `--epochs` | `3` | Number of training epochs |
| `--batch-size` | `64` | Batch size (larger = more in-batch negatives for MNRL) |
| `--warmup` | `0.10` | Fraction of total steps used for LR warm-up |
| `--save-checkpoints` | off | Save per-epoch checkpoints (~500 MB each — off by default) |

---

## Compatible Models

Fine-tuning requires **PyTorch weights** (`model.safetensors` or `pytorch_model.bin`).  
The ONNX files downloaded by `scripts/download_model.py` are **inference-only** and cannot be fine-tuned.

A compatible model directory looks like:

```
models/my-model/
├── config.json
├── model.safetensors      ← PyTorch weights (required)
├── tokenizer.json
├── tokenizer_config.json
├── special_tokens_map.json
└── 1_Pooling/
    └── config.json
```

### How to get PyTorch models

**Option A — Already in the HuggingFace cache**

If a model was previously used via `sentence-transformers`, it's already on disk:

```bash
ls ~/.cache/huggingface/hub/
# e.g. models--sentence-transformers--paraphrase-MiniLM-L6-v2

# Pass the full snapshot path:
python3 scripts/finetune_embedder.py \
  --model-path ~/.cache/huggingface/hub/models--sentence-transformers--paraphrase-MiniLM-L6-v2/snapshots/<hash>
```

**Option B — Copy from a machine with HuggingFace access**

On an unrestricted machine (no corporate proxy):

```python
from sentence_transformers import SentenceTransformer
SentenceTransformer("BAAI/bge-base-en-v1.5").save("./bge-base-en-v1.5")
```

Then copy the folder into `models/` on this machine:

```bash
rsync -av bge-base-en-v1.5/ /Users/s748779/local_vs/models/bge-base-en-v1.5/
```

### Recommended models by size

| Model | Dim | Params | PyTorch size | Notes |
|---|---|---|---|---|
| `paraphrase-MiniLM-L6-v2` | 384 | 22M | ~90 MB | Default — already cached |
| `all-MiniLM-L6-v2` | 384 | 22M | ~90 MB | Slightly different training objective |
| `BAAI/bge-small-en-v1.5` | 384 | 33M | ~130 MB | Faster inference than base |
| `BAAI/bge-base-en-v1.5` | 768 | 109M | ~210 MB | **Best quality in accessible range** |
| `BAAI/bge-large-en-v1.5` | 1024 | 335M | ~670 MB | High quality, slower |
| `intfloat/e5-base-v2` | 768 | 109M | ~210 MB | Alternative to BGE base |

---

## Training design

| Component | Detail |
|---|---|
| **Primary loss** | `MultipleNegativesRankingLoss` — treats all other items in the batch as negatives; data-efficient |
| **Secondary loss** | `TripletLoss` — uses explicit hard negatives from `train_triplets.jsonl`; interleaved 50/50 with MNRL |
| **Evaluator** | `InformationRetrievalEvaluator` on held-out 10% — reports MRR@10, NDCG@10, Recall@k during training |
| **Best model** | Saved automatically at the epoch with the highest eval score |
| **Device** | Auto-detected: MPS (Apple Silicon) → CUDA → CPU |

### Recommended batch sizes by device

| Device | Recommended batch size |
|---|---|
| Apple MPS (M1/M2/M3) | 32–64 |
| NVIDIA GPU (≥8 GB VRAM) | 64–128 |
| CPU only | 16–32 |

Larger batch sizes improve `MultipleNegativesRankingLoss` quality (more in-batch negatives).

---

## Output

```
models/<slug>-anzsic-finetuned/
├── model.safetensors       ← fine-tuned weights (~90–670 MB depending on base model)
├── config.json
├── tokenizer.json
├── tokenizer_config.json
├── sentence_bert_config.json
├── modules.json
├── README.md
├── 1_Pooling/
│   └── config.json
└── eval/                   ← InformationRetrievalEvaluator CSV scores per epoch
```

> **Note:** Checkpoints are **not** saved by default to avoid wasting ~500 MB per epoch.  
> Add `--save-checkpoints` to the command if you need them.

---

## Using the fine-tuned model

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("models/paraphrase-MiniLM-L6-v2-anzsic-finetuned")
embeddings = model.encode(["light vehicle repair", "fish farm"], normalize_embeddings=True)
```

Or via the project's `Embedder` wrapper:

```python
from src.embedder import Embedder

e = Embedder("models/paraphrase-MiniLM-L6-v2-anzsic-finetuned", backend="st_cached")
vecs = e.encode(["light vehicle repair", "fish farm"])
```

---

## Evaluating the fine-tuned model

Use `02_model_evaluation.ipynb` to compare any two models side-by-side:

1. Open `02_model_evaluation.ipynb`
2. In cell 2, update `FINETUNED_PATH` to the new model directory
3. Run All — produces MRR@10, Recall@5/10, NDCG@10, latency, and bar charts

---

## Estimated training times

| Model | Pairs | Epochs | Batch | Device | Approx. time |
|---|---|---|---|---|---|
| MiniLM-L6 (384-dim) | ~2,500 | 3 | 64 | Apple MPS | 10–15 min |
| bge-base (768-dim) | ~2,500 | 3 | 32 | Apple MPS | 30–45 min |
| bge-large (1024-dim) | ~2,500 | 3 | 16 | Apple MPS | 60–90 min |
