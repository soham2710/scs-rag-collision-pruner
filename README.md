# Shadowed in Vector Space

**Zero-Label Detection and Resolution of Stale Version Collisions in Retrieval-Augmented Generation**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24243871.svg)](https://doi.org/10.5281/zenodo.24243871)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/soham2710/scs-rag-collision-pruner)](https://github.com/soham2710/scs-rag-collision-pruner/releases)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Interactive%20Plotly%20Dashboard-14b8a6)](https://soham2710.github.io/scs-rag-collision-pruner/)
[![HF Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-Live%20Demo%20%26%20Charts-blue)](https://huggingface.co/spaces/soham27/scs-rag-collision-pruner-demo)
[![Wiki](https://img.shields.io/badge/GitHub%20Wiki-Documentation-3b82f6)](https://github.com/soham2710/scs-rag-collision-pruner/wiki)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-soham27%2Fscs--rag--collision--pruner-yellow)](https://huggingface.co/soham27/scs-rag-collision-pruner)

**Live Interactive Dashboard (Plotly):** https://soham2710.github.io/scs-rag-collision-pruner/ | **HF Space:** https://huggingface.co/spaces/soham27/scs-rag-collision-pruner-demo  
**Paper (v2.0 PDF):** [Shadowed_in_Vector_Space.pdf](https://huggingface.co/soham27/scs-rag-collision-pruner/blob/main/Shadowed_in_Vector_Space.pdf) | **One-Pager:** [ONE_PAGER.md](ONE_PAGER.md) | **Wiki Source:** [docs/wiki/Home.md](docs/wiki/Home.md)

When a corpus contains several versions of the same document, dense retrievers return both the current and obsolete versions, and the generator may answer from the obsolete one.

> **v2.0 Research Cleanup & Alignment:** After releasing `v1.0.0` (preserved intact at git tag `v1.0.0` and archived in `V1_0_INVENTORY.md`), we audited all implementations against the paper's claims, separated the three distinct systems into explicit classes, fixed evaluation bugs, and built a reproducible full-corpus benchmark suite ([`RESULTS_REGISTRY.md`](RESULTS_REGISTRY.md)).

## Three Distinct Systems (Explicitly Separated)

| System | Class | Mechanism | Best Use Case & Known Limits |
|---|---|---|---|
| **Lexical Pruner** | `LexicalSCSPruner` (alias `SCSPruner`) | Zero-dependency CPU token Jaccard + `SequenceMatcher` + domain-agnostic unit/numeric divergence + section-ID guard + hybrid timestamp/text-cue resolution | Fast (`0.5–16 ms`), protects complementary sections (`0%` over-pruning), resists misleading archival timestamps. |
| **Embedding Tensor Pruner** | `EmbeddingSCSPruner` (alias `PyTorchSCSPruner`) | Vectorized PyTorch cosine similarity + exact batch token-ID set Jaccard + length ratio + strict timestamp ordering | Fast (`0.8–1.4 ms`), strong when clean timestamps exist (`82.5%` on pooled HoH), **unsafe** on complementary sections (`0%` retention) or misleading timestamps (`68.8%` stale). |
| **Unpooled Research Detector + CGP** | `UnpooledTokenSCSDetector` + `CollisionGraphPruner` | $\Phi_{\mathrm{frame}}$ sigmoid gating + unpooled top-$m$ token divergence + optional NLI contradiction (`cross-encoder/nli-deberta-v3-small`) + Collision Graph Pruning | `0.9668` AUROC (`0.00%` benign-equiv FPR) with NLI; `~48–54 ms` prune latency. Unpooled bi-encoder MaxSim *alone* (without NLI or canonicalizer) scores `0.0397` AUROC. |

## Verified v2.0 Results (Full-Corpus Retrieval, Zero Oracle Shortcuts)

All numbers below come directly from [`artifacts/v2_verified_benchmark_results.json`](artifacts/v2_verified_benchmark_results.json) and [`RESULTS_REGISTRY.md`](RESULTS_REGISTRY.md) (`BAAI/bge-m3`, `Qwen/Qwen2.5-1.5B-Instruct`, single RTX 5080 `cuda:0`).

### 1. Full-Corpus RAG Benchmarks (FAISS + BM25 RRF Retrieval)

| Benchmark | Pipeline | Fresh Acc (%) | Stale Rate (%) | Prune Latency (ms) | E2E Latency (ms) |
|---|---|---:|---:|---:|---:|
| **StaleBench** (`4` seeds × `24` facts = `96` queries, clean metadata) | Vanilla RRF | 56.2 (±7.5) | 37.5 | 0.00 | 29.7 |
| | MMR ($\lambda=0.5$) | 43.8 (±4.7) | 56.2 | 0.06 | 28.3 |
| | **`LexicalSCSPruner`** | **85.4 (±2.1)** | **0.0** | 0.53 | 52.7 |
| | `EmbeddingSCSPruner` | **85.4 (±2.1)** | 2.1 | 0.85 | 47.2 |
| | `Unpooled + NLI + CGP` | **85.4 (±2.1)** | **0.0** | 47.67 | 98.3 |
| **HoH (ACL 2025)** (`160` pooled passages, `80` queries) | Vanilla RRF | 28.7 | 52.5 | 0.00 | 78.4 |
| | MMR ($\lambda=0.5$) | 38.8 | 42.5 | 0.10 | 56.1 |
| | `LexicalSCSPruner` | 76.2 | 7.5 | 2.79 | 61.2 |
| | **`EmbeddingSCSPruner`** | **82.5** | **0.0** | 1.28 | 57.6 |
| | `Unpooled + NLI + CGP` | 68.8 | 11.2 | 54.23 | 115.5 |

### 2. Safety & Edge-Case Controls (`N=16` queries per slice)

- **Missing Metadata (StaleBench):** All SCS pruners preserve Vanilla behavior (`56.2%` Fresh / `37.5%` Stale) rather than guessing and deleting fresh documents when no temporal cues exist.
- **Complementary Non-Conflict Sections (Section X.1 + Section X.2):** `LexicalSCSPruner` and `Unpooled + NLI + CGP` retain **`75.0%`** of required documents (matching Vanilla `75.0%`, `0%` collateral over-pruning), whereas `EmbeddingSCSPruner` over-prunes (`0.0%` retention).
- **Misleading Timestamps (Archived 2023 rule republished in 2026 FAQ):** `LexicalSCSPruner` and `Unpooled + NLI + CGP` reach **`87.5%` Fresh / `0.0%` Stale**, whereas `EmbeddingSCSPruner` falls to `0.0%` Fresh / `68.8%` Stale.

### 3. Pairwise Collision Detection (`N=768` test pairs × 4 embedders, zero domain regexes)

- `UnpooledTokenSCSDetector(mode="pure_neural")` (no NLI): `0.027–0.065` AUROC across `bge-m3`, `bge-large`, `bge-base`, and `all-MiniLM-L6-v2` — bi-encoder MaxSim alone rises with paraphrase distance rather than contradiction.
- `BGE-Reranker-v2-m3` (relevance reranker): `0.5973` AUROC.
- `LexicalSCSPruner`: `0.7028` AUROC (`1.42 ms/pair`); `EmbeddingSCSPruner`: `0.7125–0.8209` AUROC across the 4 backbones.
- `UnpooledTokenSCSDetector + nli-deberta-v3-small` ($\Phi_{\mathrm{frame}}$-gated): **`0.9668–0.9683` AUROC** across all 4 embedders (`0.9275` F1, `0.00%` benign-equiv FPR).

### 4. Multi-Algorithm & Giant-LLM Scaling (`0.5B -> 1.5B -> 4B -> 14B -> 20B`)

Full matrix in [`artifacts/v2_multi_model_matrix.json`](artifacts/v2_multi_model_matrix.json) & [`RESULTS_REGISTRY.md`](RESULTS_REGISTRY.md):
- **Market baselines (`Qwen2.5-1.5B`):** `Time-Decay` collapses on misleading timestamps (`6.3%` Fresh / `87.5%` Stale) and complementary sections (`0.0%` retention); `Similarity-Dedup` leaves `38.5–52.5%` stale and gets `0.0%` retention; `BGE-Reranker-v2-m3` leaves `45.0–58.3%` stale.
- **Giant generators (`qwen2.5:14b`, `gpt-oss-20b`):** Scaling the LLM does *not* fix retrieval staleness—on StaleBench, `qwen2.5:14b` scores `31.3%` Fresh (`54.2%` stale) with Vanilla and `10.4%` (`75.0%` stale) with MMR; `LexicalSCSPruner` and `Unpooled + NLI + CGP` lift both `14B` and `20B` to **`85.4%` Fresh / `0.0%` Stale** (and **`93.8%` / `0.0%` stale** on misleading timestamps).

### 5. 10,000-Passage Naturalistic HoH E2E Benchmark (`artifacts/v2_hoh_10k_e2e_results.json`)

Evaluated over `10,000` real Wikipedia revision passages from `russwest404/HoH-QAs` with authentic `last_modified_time` metadata (`BAAI/bge-m3` + BM25 RRF, `N=240` queries on `Qwen2.5-1.5B` and `N=120` on `qwen2.5:14b`):
- **`Qwen2.5-1.5B-Instruct`:**
  - Single-update (`N=100`): Vanilla `29.0%` (`50.0%` stale), Time-Decay `39.0%` (`32.0%` stale) → `EmbeddingSCSPruner` **`65.0%` (`8.0%` stale)**, `Unpooled+NLI+CGP` `57.0%` (`18.0%` stale), `LexicalSCSPruner` `54.0%` (`18.0%` stale).
  - Multi-version chains (`N=70`, $\ge 2$ stale versions): Vanilla `15.7%` (`44.3%` stale) → `EmbeddingSCSPruner` **`55.7%` (`8.6%` stale)**, `Unpooled+NLI+CGP` `51.4%` (`22.9%` stale), `LexicalSCSPruner` `47.1%` (`14.3%` stale).
  - Non-conflict control (`N=70`): Vanilla `96.9%` DocRetention → `LexicalSCSPruner` & `Unpooled+NLI+CGP` **`96.9%` DocRetention** (`0%` collateral loss via named-entity guard).
- **`qwen2.5:14b` Giant (`N=120`):**
  - Single-update (`N=50`): Vanilla `36.0%` (`48.0%` stale), Time-Decay `26.0%` (`54.0%` stale) → `EmbeddingSCSPruner` **`64.0%` (`8.0%` stale)**, `Unpooled+NLI+CGP` `60.0%` (`16.0%` stale), `LexicalSCSPruner` `58.0%` (`18.0%` stale).
  - Multi-version chains (`N=35`): Vanilla `22.9%` (`57.1%` stale) → `EmbeddingSCSPruner` **`57.1%` (`11.4%` stale)**, `Unpooled+NLI+CGP` `51.4%` (`20.0%` stale), `LexicalSCSPruner` `48.6%` (`17.1%` stale).
  - Non-conflict control (`N=35`): Vanilla `96.5%` DocRetention → `LexicalSCSPruner` **`100.0%`**, `Unpooled+NLI+CGP` **`96.5%`**.

## Quickstart
```bash
pip install "./scs_pruner_pkg[mcp]"
```
```python
from scs_pruner import LexicalSCSPruner

pruner = LexicalSCSPruner(tau_collision=0.55)
docs = [
    {"text": "2024 Refund Policy: 14 days.", "timestamp": 20240101},
    {"text": "2025 Refund Policy: 30 days.", "timestamp": 20250101},
]
print(pruner.prune(docs))  # keeps the 2025 version
```

### MCP Server (`scs-mcp`)
`scs-pruner` includes a stdio MCP server exposing `scs_prune_passages`, `scs_score_pair`, and `scs_audit_corpus` for Claude Code, Cursor, and Antigravity (and pairs naturally with vector-search MCPs like `botmartz-vortex`):
```json
{
  "mcpServers": {
    "scs-pruner": {
      "command": "scs-mcp"
    }
  }
}
```

See also the [Interactive Plotly Dashboard (GitHub Pages)](https://soham2710.github.io/scs-rag-collision-pruner/), [One-Pager](ONE_PAGER.md), [GitHub Wiki](https://github.com/soham2710/scs-rag-collision-pruner/wiki), and local [Wiki Home](docs/wiki/Home.md).

Run tests, A/B recipe, and reproducible benchmarks:
```bash
pytest -v tests/
python bench/ab_rag_eval.py --dataset stalebench --generator ollama:qwen2.5:14b
python bench/run_reproducible_eval.py
python bench/run_multi_model_matrix.py
```

## Layout
```
scs_pruner_pkg/      pip-installable package (LexicalSCSPruner, EmbeddingSCSPruner, UnpooledTokenSCSDetector, CollisionGraphPruner)
tests/               pytest unit & adversarial edge-case suite
bench/               full-corpus reproducible evaluation suite + HoH / StaleBench
artifacts/           raw JSON results, v1.0.0 PDF/TeX/figures
hf_spaces_demo/      live Gradio demo backed by LexicalSCSPruner
docs/                GitHub Pages interactive Plotly dashboard (index.html) & Wiki pages (docs/wiki/)
RESULTS_REGISTRY.md  single source of truth for all reported metrics
V1_0_INVENTORY.md    frozen v1.0.0 archival manifest & discrepancy audit
AGENTS.md            persistent agent memory & project harness
```

## License
MIT
