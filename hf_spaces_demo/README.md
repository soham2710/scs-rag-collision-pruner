---
language:
- en
license: mit
tags:
- rag
- retrieval-augmented-generation
- langchain
- llamaindex
- pytorch
- stale-data
- knowledge-conflict
- post-retrieval-pruning
---

# Shadowed in Vector Space: Zero-Label Detection and Resolution of Stale Version Collisions in Retrieval-Augmented Generation

Official repository for **SCS\*** (`scs-pruner` v2.0) — a **training-free, post-retrieval RAG pruner package** (not a standalone LLM weight checkpoint).

[![GitHub](https://img.shields.io/badge/GitHub-soham2710%2Fscs--rag--collision--pruner-black?logo=github)](https://github.com/soham2710/scs-rag-collision-pruner)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24243871.svg)](https://doi.org/10.5281/zenodo.24243871)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

---

## Three Explicitly Separated Systems

1. **`LexicalSCSPruner`** (alias `SCSPruner`): Zero-dependency CPU pruner using token Jaccard, sequence similarity, domain-agnostic numeric/unit/polarity comparison, section-ID protection, and hybrid timestamp/text-cue resolution.
2. **`EmbeddingSCSPruner`** (alias `PyTorchSCSPruner`): Vectorized PyTorch pruner over dense cosine similarity, exact batch token-ID set Jaccard, and sequence-length parity. *Requires clean timestamps; does not guard complementary sections.*
3. **`UnpooledTokenSCSDetector` + `CollisionGraphPruner`**: Research-grade detector combining $\Phi_{\mathrm{frame}}$ cosine gating, top-$m$ unpooled token MaxSim divergence, optional NLI contradiction verification (`cross-encoder/nli-deberta-v3-small`), and Collision Graph Pruning.

---

## Verified v2.0 Benchmarks (`RESULTS_REGISTRY.md`)

Evaluated with full-corpus FAISS + BM25 RRF retrieval (`BAAI/bge-m3`, `Qwen/Qwen2.5-1.5B-Instruct`, single NVIDIA RTX 5080 `cuda:0`, pruning latency measured separately from E2E RAG latency):

| Benchmark | Pipeline | Fresh Acc (%) | Stale Rate (%) | Prune Latency | E2E Latency |
|---|---|---:|---:|---:|---:|
| **StaleBench** (4 seeds × 24 facts = 96 queries, clean metadata) | Vanilla RRF | 56.2 (±7.5) | 37.5 | 0.00 ms | 29.7 ms |
| | MMR ($\lambda=0.5$) | 43.8 (±4.7) | 56.2 | 0.06 ms | 28.3 ms |
| | **`LexicalSCSPruner`** | **85.4 (±2.1)** | **0.0** | 0.53 ms | 52.7 ms |
| | `EmbeddingSCSPruner` | **85.4 (±2.1)** | 2.1 | 0.85 ms | 47.2 ms |
| | `Unpooled + NLI + CGP` | **85.4 (±2.1)** | **0.0** | 47.67 ms | 98.3 ms |
| **HoH (ACL 2025)** (160 pooled Wikipedia diffs, 80 queries) | Vanilla RRF | 28.7 | 52.5 | 0.00 ms | 78.4 ms |
| | MMR ($\lambda=0.5$) | 38.8 | 42.5 | 0.10 ms | 56.1 ms |
| | `LexicalSCSPruner` | 76.2 | 7.5 | 2.79 ms | 61.2 ms |
| | **`EmbeddingSCSPruner`** | **82.5** | **0.0** | 1.28 ms | 57.6 ms |
| | `Unpooled + NLI + CGP` | 68.8 | 11.2 | 54.23 ms | 115.5 ms |

### Key Safety, Multi-Backbone & Giant-LLM Findings
- **Multi-Backbone Pairwise Detection (`N=768` × 4 embedders):** `Unpooled + Frame-Gated NLI` achieves **0.9668–0.9683 AUROC** across `bge-m3`, `bge-large-en-v1.5`, `bge-base-en-v1.5`, and `all-MiniLM-L6-v2` (vs `0.5973` for `bge-reranker-v2-m3` and `0.027–0.065` for unpooled MaxSim alone).
- **8-Algorithm Market Comparison:** `Time-Decay` fails on misleading timestamps (`6.3%` Fresh / `87.5%` Stale) and complementary sections (`0.0%` retention); `Similarity-Dedup` fails on complementary sections (`0.0%` retention) and leaves `38.5–52.5%` stale.
- **Giant-LLM Scaling (`0.5B` → `1.5B` → `4B` → `14B` → `20B`):** Even `qwen2.5:14b` (`31.3%` Vanilla / `10.4%` MMR) and `gpt-oss-20b` (`39.6%` Vanilla / `31.3%` MMR) fail on StaleBench without pruning; `LexicalSCSPruner` and `Unpooled + NLI + CGP` lift all scales to **`85.4%` Fresh / `0.0%` Stale** (and **`93.8%` / `0.0%` stale** on misleading timestamps).

### 10,000-Passage Naturalistic HoH E2E Benchmark (`russwest404/HoH-QAs`, real `last_modified_time`)
- **`Qwen2.5-1.5B` (`N=240`):** Single-update Fresh/Stale: Vanilla `29.0% / 50.0%` → `EmbeddingSCSPruner` **`65.0% / 8.0%`**, `Unpooled+NLI+CGP` `57.0% / 18.0%`, `LexicalSCSPruner` `54.0% / 18.0%`. Multi-version chains (`N=70`): Vanilla `15.7% / 44.3%` → `EmbeddingSCSPruner` **`55.7% / 8.6%`**. Non-conflict control (`N=70`): `LexicalSCSPruner` & `Unpooled+NLI+CGP` hold **`96.9%` doc retention** (matching Vanilla `96.9%`).
- **`qwen2.5:14b` Giant (`N=120`):** Single-update: Vanilla `36.0% / 48.0%` → `EmbeddingSCSPruner` **`64.0% / 8.0%`**, `Unpooled+NLI+CGP` `60.0% / 16.0%`, `LexicalSCSPruner` `58.0% / 18.0%`. Multi-version chains (`N=35`): Vanilla `22.9% / 57.1%` → `EmbeddingSCSPruner` **`57.1% / 11.4%`**. Non-conflict control (`N=35`): `LexicalSCSPruner` **`100.0%`**, `Unpooled+NLI+CGP` **`96.5%`** doc retention.

*(v1.0.0 legacy artifacts and discrepancies are archived in `V1_0_INVENTORY.md` under git tag `v1.0.0`.)*

---

## Python Installation & Usage

```bash
pip install git+https://github.com/soham2710/scs-rag-collision-pruner.git#subdirectory=scs_pruner_pkg
```

```python
from scs_pruner import LexicalSCSPruner

pruner = LexicalSCSPruner(tau_collision=0.45)

retrieved_chunks = [
    {"text": "2024 Travel Limit: $50 per day", "timestamp": 20240101},
    {"text": "2025 Travel Limit: $100 per day", "timestamp": 20250101},
]

clean_chunks = pruner.prune(retrieved_chunks)
print(clean_chunks)
# [{'text': '2025 Travel Limit: $100 per day', 'timestamp': 20250101}]
```
