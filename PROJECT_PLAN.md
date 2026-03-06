# ANZSIC Vector Search — Master Project Plan & Roadmap

> **Last updated:** 2026-02-25  
> **Status:** Phase 0 active  
> **Location:** `/Users/s748779/local_vs/`  
> **venv:** `/Users/s748779/CEP_AI/anzsic_mapping/.venv/`  
> **Data:** `/Users/s748779/CEP_AI/anzsic_mapping/anzsic_master.csv`

---

## 🗂️ Data Overview

| Field | Description | Unique Values |
|---|---|---|
| `anzsic_code` | Leaf-level code (e.g. `A0111_01`) | 5,236 |
| `anzsic_desc` | Most specific business activity description | 5,236 |
| `class_code` | 4-digit class (e.g. `0111`) | 501 |
| `class_desc` | Class-level description | 501 |
| `group_code` | 3-digit group (e.g. `11`) | 216 |
| `group_desc` | Group-level description | 216 |
| `subdivision_code` | 2-digit subdivision | ~100 |
| `subdivision_desc` | Subdivision description | ~100 |
| `division_code` | Single letter (A–S) | 20 |
| `division_desc` | Top-level industry division | 20 |
| `class_exclusions` | What is explicitly NOT in this class | 5,236 |

**Hierarchy:** Division → Subdivision → Group → Class → ANZSIC Code  

**Search text construction (rich concatenation for embeddings):**
```
{anzsic_desc} | {class_desc} | {group_desc} | {subdivision_desc} | {division_desc} | excludes: {class_exclusions}
```

---

## 📐 Architecture Decision: Hybrid Search

```
User Query (natural language / business description)
        │
        ├──► Dense Vector Search (Semantic)
        │      Embedding model → FAISS / pgvector / Qdrant
        │      → Top 10 candidates (Ref 1)
        │
        ├──► Sparse BM25 Full-Text Search (Keyword)
        │      rank_bm25 / tsvector (PostgreSQL) / Qdrant sparse
        │      → Top 10 candidates (Ref 2)
        │
        └──► Reciprocal Rank Fusion (RRF)
               Merge 20 candidates → Reranked Top 10 (Ref 3)
                         │
               Metadata Filtering
               (filter by group_code, class_code, division_code)
                         │
               Final 5-7 ANZSIC Code Recommendations (JSON)
```

---

## 🚦 Phase Roadmap

### Phase 0 — FAISS + MiniLM Baseline ✅ CURRENT
**Notebook:** `job_code_recommender.ipynb`  
**Goal:** Working end-to-end pipeline with the simplest possible setup.

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (22M params, 384-dim)
- Vector index: FAISS `IndexFlatIP` (exact cosine, in-memory)
- Keyword search: `rank_bm25` (BM25Okapi)
- Fusion: Reciprocal Rank Fusion (k=60)
- Output: JSON with final 5-7 ANZSIC codes + confidence + reasoning
- **Success metric:** MRR@10 on title-as-query baseline

**Key limitations to address in Phase 1:**
- `all-MiniLM-L6-v2` not trained on industry/classification text → weak domain understanding
- No metadata filtering (group_code, division_code) in FAISS
- Exact FAISS search does not scale past ~1M vectors

---

### Phase 1 — Embedding Model Evaluation (within GCS-accessible range)
**Notebook:** `02_model_evaluation.ipynb` *(to be created)*  
**Goal:** Find the best embedding model for ANZSIC classification queries.

> ⚠️ **HuggingFace Hub is BLOCKED in this environment.**  
> We use **fastembed** (Qdrant) which downloads ONNX model files from  
> **Google Cloud Storage** (`storage.googleapis.com/qdrant-fastembed/`), not HF.  
> Only models with a GCS-backed URL in fastembed work. HF-only models are commented out.

#### Models accessible via fastembed GCS (no HF needed)

| Model | Params | Dim | ONNX size | Notes |
|---|---|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | 22M | 384 | ~90MB | Phase 0 baseline |
| `BAAI/bge-small-en` | ~33M | 384 | ~130MB | Faster BGE |
| `BAAI/bge-base-en` | 109M | 768 | ~420MB | Full precision |
| `BAAI/bge-base-en-v1.5` | 109M | 768 | ~210MB | **Quantized ONNX — best quality in range** |

#### Models requiring HF Hub (BLOCKED — for reference only)

| Model | Params | Dim | Why blocked |
|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | 33M | 384 | `url=None` in fastembed |
| `BAAI/bge-large-en-v1.5` | 335M | 1024 | `url=None` in fastembed |
| `nomic-ai/nomic-embed-text-v1` | 137M | 768 | `url=None` in fastembed |
| `snowflake/snowflake-arctic-embed-m` | ~109M | 768 | `url=None` in fastembed |
| `mixedbread-ai/mxbai-embed-large-v1` | 335M | 1024 | `url=None` in fastembed |

> **Path to larger models (300M–1B):** If GCS is accessible but HF is not, the only  
> currently available option in fastembed's GCS is `intfloat/multilingual-e5-large` (2.24GB,  
> too large). For truly larger models, the options are:  
> 1. Pre-download checkpoint once on an unrestricted network → copy to `./models/`  
> 2. Use `Embedder(backend="local", model_name="./models/bge-large-en-v1.5")`

#### Evaluation metrics
- MRR@10 (Mean Reciprocal Rank)
- Recall@5, Recall@10
- NDCG@10
- Latency per query (ms)
- Index build time (s)

#### Test query set to curate
```
Colloquial:   "guy who fixes cars", "coffee shop", "house builder", "fish farm"
Business:     "light vehicle repair", "café and restaurant", "residential construction"
Jargon-heavy: "HVAC installation", "alluvial gold mining", "aquaculture shellfish"
Edge cases:   "Uber driver", "TikTok influencer", "solar panel installer"
```

---

### Phase 2 — pgvector Integration
**Goal:** Move from in-memory FAISS to persistent PostgreSQL + pgvector.

- Connection: existing `psycopg2-binary` + `pgvector` (already in venv)
- Schema design:
  ```sql
  CREATE TABLE anzsic_embeddings (
      id           SERIAL PRIMARY KEY,
      anzsic_code  VARCHAR(20) NOT NULL,
      anzsic_desc  TEXT,
      class_code   VARCHAR(10),
      group_code   VARCHAR(10),
      division_code CHAR(2),
      search_text  TEXT,
      embedding    VECTOR(384),   -- dim depends on model
      ts_vector    TSVECTOR       -- for hybrid keyword search
  );
  CREATE INDEX ON anzsic_embeddings USING hnsw (embedding vector_cosine_ops);
  CREATE INDEX ON anzsic_embeddings USING GIN (ts_vector);
  ```
- Hybrid query: `embedding <=> $1` + `ts_vector @@ plainto_tsquery($2)` → fused via RRF
- **Metadata filter example:**  
  `WHERE group_code = '941'` (Automotive Repair and Maintenance)

---

### Phase 3 — Qdrant Hybrid Search (Docker/Rancher local)
**Goal:** Test Qdrant as alternative vector DB with native hybrid search.

```bash
# Start Qdrant locally
docker run -p 6333:6333 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant
```

- Qdrant supports dense + sparse vectors natively (BM25-style sparse via FastEmbed)
- Named vectors per collection field (e.g. separate dense vector + sparse SPLADE vector)
- Payload filtering: `group_code`, `class_code`, `division_code` as payload fields
- Python client: `pip install qdrant-client`

---

### Phase 4 — Fine-Tuning Embedding Model on ANZSIC Data
**Goal:** Domain-adapted embedding model that understands ANZSIC-specific vocabulary.

#### Training data to curate from 5,236-row CSV

| Source | Type | Est. Pairs |
|---|---|---|
| Title + aliases as queries | Positive pairs | ~15,000–25,000 |
| LLM paraphrase of `anzsic_desc` | Query variants | ~26,000 (5×/row) |
| Cross-level hierarchy pairs | Soft positives | ~10,000 |
| Same-group different-class codes | Hard negatives | ~15,000 |
| `class_exclusions` text as negative signals | Hard negatives | ~5,000 |
| Real user search logs (if available) | Gold labels | — |

**Training format (MultipleNegativesRankingLoss):**
```python
InputExample(texts=["guy who fixes cars",                  # query
                     "light vehicle repair and maintenance", # positive anzsic_desc
                     "marine vessel repair and maintenance"])# hard negative
```

#### Recommended training pipeline
1. **Base model:** `BAAI/bge-base-en-v1.5` (109M, best quality-per-size)
2. **Loss:** `MultipleNegativesRankingLoss` (data-efficient, in-batch negatives)
3. **Batch size:** 32–64 (Apple Silicon MPS or CPU)
4. **Epochs:** 3–5
5. **Eval:** `InformationRetrievalEvaluator` with held-out query set
6. **Output:** `./models/anzsic-bge-base-finetuned/`

---

## 📁 Project Structure

```
/Users/s748779/local_vs/
├── PROJECT_PLAN.md                  ← This file — master roadmap
├── job_code_recommender.ipynb       ← Phase 0: FAISS baseline
├── 02_model_evaluation.ipynb        ← Phase 1: Model comparison (to be created)
├── 03_pgvector_integration.ipynb    ← Phase 2 (to be created)
├── 04_qdrant_hybrid.ipynb           ← Phase 3 (to be created)
├── 05_finetune_pipeline.ipynb       ← Phase 4 (to be created)
├── src/
│   ├── __init__.py
│   ├── config.py                    ← Paths, model names, constants
│   ├── data_loader.py               ← Load & preprocess ANZSIC CSV
│   ├── embedder.py                  ← Model-agnostic embedding abstraction
│   ├── vector_search.py             ← FAISS index wrapper
│   ├── bm25_search.py               ← BM25 wrapper
│   ├── rrf.py                       ← Reciprocal Rank Fusion
│   └── recommender.py               ← Full pipeline orchestration
├── models/                          ← Downloaded/fine-tuned model checkpoints
│   └── .gitkeep
├── data/
│   └── anzsic_master.csv            ← Source: CEP_AI/anzsic_mapping/
└── evals/
    ├── test_queries.json            ← Curated test query set
    └── results/                     ← Benchmark outputs per phase
```

---

## 🔑 Key Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Search text | All hierarchy levels concatenated | Richer context → better embeddings |
| Normalization | L2-normalize embeddings | Cosine sim via inner product (faster) |
| FAISS index | `IndexFlatIP` → `IndexHNSWFlat` at scale | Exact for dev, approximate for prod |
| Metadata filtering | Post-retrieval filter OR pgvector/Qdrant WHERE | Simpler for Phase 0 |
| RRF k constant | 60 | Standard (Cormack et al. 2009) |
| Final output | 5–7 recommendations | Balance between precision and coverage |

---

## ❓ Open Questions (to resolve per phase)

1. Do you have **real user queries** mapped to ANZSIC codes? (Most valuable training signal)
2. What is the **target deployment environment**? CPU-only Mac, GPU server, cloud?
3. Is **multi-language** support needed? (Australian context → English only likely)
4. What **latency SLA**? <100ms/query → HNSW; <500ms → Flat IP fine at 5K rows
5. Do you want **explanation/reasoning** for each recommendation (LLM layer) or codes only?
6. Should the system handle **partial/ambiguous codes** (e.g. search by group_code prefix)?
