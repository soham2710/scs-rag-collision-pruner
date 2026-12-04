# RESULTS_REGISTRY.md — Single Source of Truth for SCS* Claims & Metrics

Every reported number in `README.md`, `scs_pruner_pkg/README.md`, `hf_spaces_demo/README.md`, and future manuscripts **must** trace directly to an entry here and its corresponding raw JSON artifact.

---

## 1. v2.0 Reproducible Benchmark Suite (`artifacts/v2_verified_benchmark_results.json`)

- **Command:** `.venv/bin/python bench/run_reproducible_eval.py`
- **Embedder:** `BAAI/bge-m3` (`max_length=512`, mean pooling)
- **NLI Verifier (where noted):** `cross-encoder/nli-deberta-v3-small` (`max_length=512`)
- **Generator:** `Qwen/Qwen2.5-1.5B-Instruct` (`bfloat16`, `do_sample=False`, `max_new_tokens=36`)
- **Hardware:** Single `NVIDIA GeForce RTX 5080` (`cuda:0`, 16 GB)
- **Total wall time:** `182.43 s`
- **Unit & regression tests:** `.venv/bin/pytest -v tests/` (`8 passed`)

### 1A. Pairwise Collision Detection (`N = 768` pairs across `192` domain-disjoint test scenarios)
Each scenario contributes 4 pairs: `stale_v2` (label 1), `ancient_v1` (label 1), `benign_unit_equiv` (label 0), `hard_distractor` (label 0). Latency is **scoring-only (`ms/pair`)**, excluding corpus encoding (`encode_corpus_ms` logged separately).

| Method | Code Class | AUROC | AUPRC | Best F1 | Benign Equiv FPR | Latency (`ms/pair`) |
|---|---|---:|---:|---:|---:|---:|
| `lexical_scs` | `LexicalSCSPruner` | 0.7028 | 0.7790 | 0.7127 | 34.90% | 1.42 |
| `embedding_scs` | `EmbeddingSCSPruner` | 0.7125 | 0.6722 | 0.7412 | 80.21% | 0.23 |
| `unpooled_pure_neural` | `UnpooledTokenSCSDetector(mode="pure_neural")` (no NLI) | 0.0397 | 0.3161 | 0.6667 | 100.00% | 0.88 |
| `unpooled_hybrid_canonical` | `UnpooledTokenSCSDetector(mode="hybrid_canonical")` (no NLI) | 0.5459 | 0.5275 | 0.6667 | 100.00% | 1.94 |
| `unpooled_pure_neural_nli` | `UnpooledTokenSCSDetector(mode="pure_neural", nli=deberta-v3-small)` | **0.9668** | **0.9680** | **0.9275** | **0.00%** | 6.44 |
| `unpooled_hybrid_nli` | `UnpooledTokenSCSDetector(mode="hybrid_canonical", nli=deberta-v3-small)` | 0.7721 | 0.8478 | 0.7793 | 0.00% | 7.72 |
| `nli_only` | `cross-encoder/nli-deberta-v3-small` | 0.9655 | 0.9665 | 0.9275 | 0.00% | 5.30 |

**Key empirical takeaway:** Unpooled bi-encoder MaxSim divergence *alone* (`unpooled_pure_neural`) fails to separate 1-token contradictions from benign paraphrases/distractors (`0.0397` AUROC). Frame-gating (`Phi_frame`) paired with a contradiction NLI cross-encoder (`unpooled_pure_neural_nli`) achieves `0.9668` AUROC and `0.00%` benign-equivalence FPR with zero regexes.

### 1B. StaleBench Full-Corpus RAG (`4` seeds × `24` facts = `96` queries; `~53` docs/seed; FAISS + BM25 RRF `k=6 -> 3`)

| Timestamp Regime | Pipeline | Fresh Acc (%) | Stale Rate (%) | Prune Latency (ms) | E2E Latency (ms) |
|---|---|---:|---:|---:|---:|
| `clean_metadata` | Vanilla RRF | 56.2 (±7.5) | 37.5 | 0.00 | 29.7 |
| `clean_metadata` | MMR ($\lambda=0.5$) | 43.8 (±4.7) | 56.2 | 0.06 | 28.3 |
| `clean_metadata` | `LexicalSCSPruner` | **85.4 (±2.1)** | **0.0** | 0.53 | 52.7 |
| `clean_metadata` | `EmbeddingSCSPruner` | **85.4 (±2.1)** | 2.1 | 0.85 | 47.2 |
| `clean_metadata` | `Unpooled + NLI + CGP` | **85.4 (±2.1)** | **0.0** | 47.67 | 98.3 |
| `missing_metadata` | Vanilla / MMR / All SCS | 56.2 / 43.8 / 56.2 | 37.5 / 56.2 / 37.5 | 0.00–50.00 | 29.2–79.3 |

*(Under `missing_metadata`, all SCS pruners safely match Vanilla instead of guessing on pure entity-name updates without text dates.)*

### 1C. HoH (ACL 2025) Full Pooled Corpus (`160` passages, `80` queries, FAISS + BM25 RRF `k=8 -> 4`, clean metadata)

| Pipeline | Fresh Acc (%) | Stale Rate (%) | Prune Latency (ms) | E2E Latency (ms) |
|---|---:|---:|---:|---:|
| Vanilla RRF | 28.7 | 52.5 | 0.00 | 78.4 |
| MMR ($\lambda=0.5$) | 38.8 | 42.5 | 0.10 | 56.1 |
| `LexicalSCSPruner` | 76.2 | 7.5 | 2.79 | 61.2 |
| `EmbeddingSCSPruner` | **82.5** | **0.0** | 1.28 | 57.6 |
| `Unpooled + NLI + CGP` | 68.8 | 11.2 | 54.23 | 115.5 |

### 1D. Enterprise Full-Corpus + Safety Controls (`1,940` background + test + control chunks)

| Slice | Pipeline | Primary Metric | Secondary / Safety Metric | Prune Latency (ms) |
|---|---|---|---|---:|
| **Unique Enterprise Conflict** (`N=4` unique test queries) | Vanilla / MMR | 25.0% Fresh | 25.0% Stale | 0.00 / 0.12 |
| **Unique Enterprise Conflict** (`N=4`) | `LexicalSCSPruner` / `EmbeddingSCSPruner` | **100.0% Fresh** | **0.0% Stale** | 15.95 / 1.40 |
| **Unique Enterprise Conflict** (`N=4`) | `Unpooled + NLI + CGP` | 50.0% Fresh | 25.0% Stale | 230.28 |
| **Complementary Sections** (`N=16`, non-conflict control) | Vanilla | 68.8% DualFactAcc | 75.0% DocRetention | 0.00 |
| **Complementary Sections** (`N=16`) | `LexicalSCSPruner` / `Unpooled + NLI + CGP` | **68.8% DualFactAcc** | **75.0% DocRetention** (0% over-pruning) | — |
| **Complementary Sections** (`N=16`) | `EmbeddingSCSPruner` | **0.0% DualFactAcc** | **0.0% DocRetention** (over-prunes!) | — |
| **Misleading Timestamps** (`N=16`, archived 2023 rule in 2026 FAQ) | Vanilla / MMR | 37.5% / 81.2% Fresh | 18.8% / 12.5% Stale | — |
| **Misleading Timestamps** (`N=16`) | `LexicalSCSPruner` / `Unpooled + NLI + CGP` | **87.5% Fresh** | **0.0% Stale** | — |
| **Misleading Timestamps** (`N=16`) | `EmbeddingSCSPruner` | **0.0% Fresh** | **68.8% Stale** (trusts bad timestamp) | — |

### 1E. Multi-Backbone, 8-Algorithm & Giant-LLM Matrix (`artifacts/v2_multi_model_matrix.json`)

- **Command:** `.venv/bin/python bench/run_multi_model_matrix.py` (`910.88 s`, single RTX 5080 `cuda:0`)

#### Multi-Backbone Pairwise Collision Detection (`N = 768` pairs × `4` embedders)
Shared backbone-independent baselines: `LexicalSCSPruner` = **0.7028** AUROC (`0.7127` F1), `BGE-Reranker-v2-m3` = **0.5973** AUROC (`0.7253` F1), `NLI (nli-deberta-v3-small)` = **0.9655** AUROC (`0.9275` F1).

| Embedding Backbone | `Similarity-Dedup` (Cosine) | `EmbeddingSCSPruner` | `UnpooledPureNeural` (No NLI) | `Unpooled + Frame-Gated NLI` |
|---|---:|---:|---:|---:|
| `BAAI/bge-m3` (1024d) | 0.6794 | 0.7125 | 0.0397 | **0.9668** |
| `BAAI/bge-large-en-v1.5` (1024d) | 0.7829 | 0.8209 | 0.0271 | **0.9681** |
| `BAAI/bge-base-en-v1.5` (768d) | 0.7874 | 0.8147 | 0.0646 | **0.9668** |
| `all-MiniLM-L6-v2` (384d) | 0.7019 | 0.7807 | 0.0307 | **0.9683** |

#### 8-Algorithm Market Comparison (`Qwen2.5-1.5B-Instruct`, `BAAI/bge-m3` + BM25 RRF)

| Algorithm | StaleBench (`N=96`) Fresh / Stale | HoH (`N=80`) Fresh / Stale | Misleading TS (`N=16`) Fresh / Stale | Complementary Controls (`N=16`) DualAcc / Retention |
|---|---:|---:|---:|---:|
| `Vanilla RRF` | 53.1% / 40.6% | 28.8% / 51.3% | 50.0% / 31.3% | 81.3% / 81.3% |
| `MMR` ($\lambda=0.5$) | 41.7% / 58.3% | 36.3% / 40.0% | 87.5% / 12.5% | 93.8% / 100.0% |
| `Time-Decay` (exp) | 81.3% / 9.4% | 77.5% / 2.5% | **6.3% / 87.5%** | **0.0% / 0.0%** |
| `Similarity-Dedup` | 57.3% / 38.5% | 28.8% / 52.5% | 0.0% / 50.0% | 75.0% / **0.0%** |
| `BGE-Reranker-v2-m3` | 41.7% / 58.3% | 35.0% / 45.0% | 87.5% / 6.3% | 100.0% / 100.0% |
| `EmbeddingSCSPruner` | **85.4% / 2.1%** | **80.0% / 0.0%** | **0.0% / 100.0%** | **0.0% / 0.0%** |
| **`LexicalSCSPruner`** | **85.4% / 0.0%** | 68.8% / 8.8% | **93.8% / 0.0%** | **81.3% / 81.3%** |
| **`Unpooled + NLI + CGP`** | **85.4% / 0.0%** | 65.0% / 8.8% | **93.8% / 0.0%** | **81.3% / 81.3%** |

#### Giant-LLM Scaling Across 5 Generator Sizes (`0.5B -> 1.5B -> 4B -> 14B -> 20B`)
StaleBench (`N=48`, 2 seeds for 0.5B/4B/14B/20B; `N=96` for 1.5B), HoH (`N=40` / `N=80`), Misleading TS (`N=16`):

| Generator | Vanilla (SB / HoH / MLead) | MMR (SB / HoH / MLead) | Time-Decay (SB / HoH / MLead) | `LexicalSCSPruner` (SB / HoH / MLead) | `Unpooled+NLI+CGP` (SB / HoH / MLead) |
|---|---|---|---|---|---|
| `Qwen2.5-0.5B` | 50.0 / 35.0 / 37.5 | 37.5 / 30.0 / 18.8 | 79.2 / 72.5 / 0.0 | **81.3** / 67.5 / **93.8** | **81.3** / 60.0 / **93.8** |
| `Qwen2.5-1.5B` | 53.1 / 28.8 / 50.0 | 41.7 / 36.3 / 87.5 | 81.3 / 77.5 / 6.3 | **85.4** / 68.8 / **93.8** | **85.4** / 65.0 / **93.8** |
| `qwen3.5:4b` | 50.0 / 20.0 / 56.3 | 41.7 / 35.0 / 93.8 | 75.0 / 75.0 / 6.3 | **85.4** / 67.5 / **93.8** | **85.4** / 62.5 / **93.8** |
| `qwen2.5:14b` | 31.3 / 35.0 / 56.3 | 10.4 / 35.0 / 93.8 | 75.0 / 70.0 / 6.3 | **85.4** / 70.0 / **93.8** | **85.4** / 57.5 / **93.8** |
| `gpt-oss-20b` | 39.6 / 10.0 / 56.3 | 31.3 / 27.5 / 93.8 | 75.0 / 57.5 / 6.3 | **85.4** / 55.0 / **93.8** | **85.4** / 52.5 / **93.8** |

*(Fresh Acc % shown; `LexicalSCSPruner` & `Unpooled+NLI+CGP` hold `0.0%` stale rate on StaleBench and Misleading TS across all 5 generator scales from 0.5B to 20B.)*

### 1F. 10,000-Passage Naturalistic HoH E2E Benchmark (`artifacts/v2_hoh_10k_e2e_results.json`)

- **Command:** `.venv/bin/python bench/run_hoh_large_e2e.py`
- **Dataset:** `russwest404/HoH-QAs` (`10,000` real Wikipedia passages with authentic `last_modified_time` metadata, FAISS + BM25 RRF `k=8 -> 4`, `BAAI/bge-m3`)
- **Slices:** `single_update` (`N=100` for 1.5B / `N=50` for 14B), `multi_version_chain` ($\ge 2$ stale versions, `N=70` / `N=35`), `non_conflict_control` (fresh-only, `N=70` / `N=35`)

#### `Qwen/Qwen2.5-1.5B-Instruct` (`N=240` queries, 8 pipelines)
| Pipeline | Single Update (`N=100`) Fresh / Stale | Multi-Version Chain (`N=70`) Fresh / Stale | Non-Conflict Control (`N=70`) Fresh / DocRet | Mean Prune (ms) |
|---|---:|---:|---:|---:|
| `Vanilla RRF` | 29.0% / 50.0% | 15.7% / 44.3% | 72.9% / 96.9% | 0.00 |
| `MMR` ($\lambda=0.5$) | 37.0% / 41.0% | 22.9% / 54.3% | 72.9% / 98.4% | 0.11 |
| `Time-Decay` | 39.0% / 32.0% | 37.1% / 38.6% | 70.0% / 93.8% | 0.01 |
| `Similarity-Dedup` | 36.0% / 41.0% | 24.3% / 47.1% | 75.7% / 100.0% | 0.02 |
| `BGE-Reranker-v2-m3` | 34.0% / 47.0% | 27.1% / 48.6% | 71.4% / 98.4% | 19.95 |
| `LexicalSCSPruner` | 54.0% / 18.0% | 47.1% / 14.3% | 71.4% / **96.9%** | 3.98 |
| **`EmbeddingSCSPruner`** | **65.0% / 8.0%** | **55.7% / 8.6%** | 70.0% / 95.3% | 0.97 |
| `Unpooled + NLI + CGP` | 57.0% / 18.0% | 51.4% / 22.9% | 71.4% / **96.9%** | 24.55 |

#### `qwen2.5:14b` Giant Generator (`N=120` queries, 6 pipelines)
| Pipeline | Single Update (`N=50`) Fresh / Stale | Multi-Version Chain (`N=35`) Fresh / Stale | Non-Conflict Control (`N=35`) Fresh / DocRet | Mean Prune (ms) |
|---|---:|---:|---:|---:|
| `Vanilla RRF` | 36.0% / 48.0% | 22.9% / 57.1% | 71.4% / 96.5% | 0.00 |
| `MMR` ($\lambda=0.5$) | 36.0% / 40.0% | 22.9% / 54.3% | 68.6% / 96.5% | 0.11 |
| `Time-Decay` | 26.0% / 54.0% | 22.9% / 60.0% | 60.0% / 96.5% | 0.01 |
| `LexicalSCSPruner` | 58.0% / 18.0% | 48.6% / 17.1% | 71.4% / **100.0%** | 3.90 |
| **`EmbeddingSCSPruner`** | **64.0% / 8.0%** | **57.1% / 11.4%** | 65.7% / 93.1% | 1.08 |
| `Unpooled + NLI + CGP` | 60.0% / 16.0% | 51.4% / 20.0% | 71.4% / **96.5%** | 25.59 |

---

## 2. Frozen v1.0.0 Legacy Reference (`git tag v1.0.0`, `V1_0_INVENTORY.md`)

Retained strictly as an archival reference; do **not** mix v1.0.0 numbers with v2.0 tables:
- `artifacts/experiment_verified_metrics.json` & `ten_fold_empirical_results.json`: `MultiGPUSCSv2Detector` (`0.700` zero-leakage AUROC, `86.46%` fresh / `0.0%` stale at `256.6 ms`, deterministic 10-fold `std=0.0`).
- `artifacts/stress_test_multiseed_results.json`: `PyTorchSCSPruner` (`48` inferences, `75.0%` fresh / `0.0%` stale).
- `artifacts/public_benchmarks_verified_results.json`: `PyTorchSCSPruner` on 2-doc/oracle-timestamp subsets of HoH (`N=98`, `76.5% / 0.0%`) and StaleBench (`N=24`, `100.0% / 0.0%`).
- `artifacts/rerun_and_redesign_scs_results.json`: affected by test/train scenario indexing mismatch (`V1_0_INVENTORY.md` §2.4).
- `Shadowed_in_Vector_Space.tex` (v1.0.0 paper): `0.966–1.000` AUROC, `97.5%` fresh acc on A100 (pre-audit).
