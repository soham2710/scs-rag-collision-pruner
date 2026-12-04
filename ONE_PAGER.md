# SCS* Pruner (`scs-pruner` v2.0) — Executive & Developer One-Pager

**Stop your RAG pipeline from answering with yesterday's policies — even with 14B–20B LLMs.**

- **Package:** `pip install git+https://github.com/soham2710/scs-rag-collision-pruner.git#subdirectory=scs_pruner_pkg`
- **Paper (v2.0 PDF):** [Shadowed_in_Vector_Space.pdf](Shadowed_in_Vector_Space.pdf)
- **Hugging Face:** https://huggingface.co/soham27/scs-rag-collision-pruner
- **v1.0.0 Frozen Archive (Zenodo):** https://doi.org/10.5281/zenodo.24243871

---

## The Problem in 20 Seconds
When documents update (`2024 Policy: 14 days` → `2026 Policy: 30 days`), old chunks stay in vector DBs or secondary FAQs. Because dense embeddings dilute 1-token edits by $\mathcal{O}(1/L^2)$ regardless of embedding dimension (`384d`–`1024d`), retrieval hands **both** versions to the LLM:
- On **StaleBench (`96` queries)**, `qwen2.5:14b` still drops to **`31.3%` fresh (`54.2%` stale)** with Vanilla RAG and **`10.4%` (`75.0%` stale)** with MMR.
- On **10,000 real Wikipedia passages (`HoH-QAs`)**, Vanilla RAG leaves **`48–50%`** of answers stale across both `1.5B` and `14B` models.
- Naive market fixes break in practice: **Time-Decay** collapses on misleading archival FAQs (`6.3%` fresh / `87.5%` stale) and deletes complementary clauses (`0%` retention); **Similarity-Dedup** (`EmbeddingsRedundantFilter`-style) also deletes complementary clauses (`0%` retention); **`bge-reranker-v2-m3`** scores only `0.5973` collision AUROC.

---

## Three Separated Tools in One Package (`scs-pruner` v2.0)

| Tool | Best For | Latency | Key Highlights |
|---|---|---|---|
| **`LexicalSCSPruner`** *(default)* | Production RAG drop-in (CPU) | `0.5–4.7 ms` | Unit equivalence (`14 days` == `two weeks`), section guard (`Sec 7.1` ≠ `7.2`), named-entity guard, archival cue check, **`0%` non-conflict loss** |
| **`EmbeddingSCSPruner`** | Clean-timestamp tensor pruning | `0.8–1.4 ms` | Exact GPU token-ID set Jaccard + cosine + length parity (**`64–65%` fresh / `8%` stale** on 10k HoH; *no section/archival guard*) |
| **`UnpooledTokenSCSDetector` + `CGP`** | High-precision contradiction detection | `~17–36 ms` | $\Phi_{\mathrm{frame}}$-gated NLI (`0.9668–0.9683` AUROC, `0.00%` benign-equiv FPR across 4 embedders) + Collision Graph Pruning |

---

## Quickstart (Python & MCP Server)

### Python Drop-In
```python
from scs_pruner import LexicalSCSPruner

pruner = LexicalSCSPruner(tau_collision=0.55)
clean = pruner.prune([
    {"text": "2024 Refund Policy: 14 days.", "timestamp": 20240101},
    {"text": "2026 Refund Policy: 30 days.", "timestamp": 20260101},
])
```

### MCP Server (`scs-mcp`) for Claude Code, Cursor & Antigravity
Install with MCP extra and wire `scs-mcp` into any agent (`scs_prune_passages`, `scs_score_pair`, `scs_audit_corpus`):
```json
{
  "mcpServers": {
    "scs-pruner": {
      "command": "scs-mcp"
    }
  }
}
```
*Pairs directly with vector-search MCPs (such as `botmartz-vortex`) as a post-retrieval stale-version guardrail.*

---

## Verified Snapshot ([`RESULTS_REGISTRY.md`](RESULTS_REGISTRY.md))
- **StaleBench (`0.5B`–`20B` generators):** `LexicalSCSPruner` & `Unpooled+NLI+CGP` hold **`85.4%` fresh / `0.0%` stale** across `1.5B`, `4B`, `14B`, and `20B` (`93.8% / 0.0%` stale on misleading timestamps).
- **10,000-Passage `HoH-QAs` (authentic `last_modified_time`):** Cuts stale answers by `3–6×` on `1.5B` and `14B` while `LexicalSCSPruner` and `Unpooled+NLI+CGP` hold **`96.9%–100.0%` non-conflict document retention**.
- **Suite:** `pytest -v tests/` (`9/9` passing, including MCP server tools).
