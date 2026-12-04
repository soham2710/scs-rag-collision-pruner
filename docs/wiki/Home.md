# SCS* Pruner (`scs-pruner`) Wiki

Welcome to the wiki for **Shadowed in Vector Space** (`scs-pruner` v2.0) — zero-label detection and resolution of stale version collisions in RAG pipelines.

- **Main Repository:** https://github.com/soham2710/scs-rag-collision-pruner
- **Interactive Plotly Dashboard (GitHub Pages):** https://soham2710.github.io/scs-rag-collision-pruner/
- **One-Pager:** [ONE_PAGER.md](https://github.com/soham2710/scs-rag-collision-pruner/blob/main/ONE_PAGER.md)
- **Hugging Face:** https://huggingface.co/soham27/scs-rag-collision-pruner
- **Paper (v2.0 PDF):** [Shadowed_in_Vector_Space.pdf](https://huggingface.co/soham27/scs-rag-collision-pruner/blob/main/Shadowed_in_Vector_Space.pdf)
- **Single Source of Truth:** [`RESULTS_REGISTRY.md`](https://github.com/soham2710/scs-rag-collision-pruner/blob/main/RESULTS_REGISTRY.md)
- **Frozen v1.0.0 Archive:** [`V1_0_INVENTORY.md`](https://github.com/soham2710/scs-rag-collision-pruner/blob/main/V1_0_INVENTORY.md) | DOI: `10.5281/zenodo.24243871`

---

## 1. Why Stale Version Collisions Break RAG
When documents are revised (`v1 -> v2 -> v3`), old chunks often survive in vector stores or secondary FAQs. By the $\mathcal{O}(m_\epsilon^2/L^2)$ **Pooling Dilution Theorem**, dense embeddings make 1-token edits nearly indistinguishable—regardless of embedding dimension (`384d`–`1024d`). As a result:
- Even **`14B`–`20B` generators** (`qwen2.5:14b`, `gpt-oss-20b`) fall for stale context (`31.3%–39.6%` fresh on StaleBench).
- **MMR** often makes it *worse* (`10.4%` fresh / `75.0%` stale on `qwen2.5:14b`).
- **Time-Decay** fails on misleading ingestion timestamps (`6.3%` fresh) and deletes complementary clauses (`0%` retention).

---

## 2. Which Pruner Should You Use?

1. **`LexicalSCSPruner` (Recommended Default — CPU, `0.5–4.7 ms`)**
   - Best all-around safety: unit normalization (`14 days` == `two weeks`), digit-requiring section guard (`Section 7.1` != `7.2`), named-entity disjointness guard, archival cue detection, and safe fallback when timestamps are missing.
2. **`EmbeddingSCSPruner` (Fast Vectorized GPU, `0.8–1.4 ms`)**
   - Best on clean-timestamp corpora with heavy paraphrased rewrites (`64–65%` fresh / `8%` stale on 10,000-passage HoH). Not recommended if complementary sections or misleading timestamps are present.
3. **`UnpooledTokenSCSDetector` + `CollisionGraphPruner` (`~17–36 ms`)**
   - Uses $\Phi_{\mathrm{frame}}$ gating + `nli-deberta-v3-small` (`0.9668–0.9683` AUROC across 4 embedders, `0.00%` benign-equiv FPR) + CGP chain resolution.

---

## 3. Running as an MCP Server (`scs-mcp`)
Install with the `[mcp]` extra:
```bash
pip install "scs-pruner[mcp]"
```
Add to Claude Desktop, Cursor, or Antigravity MCP config:
```json
{
  "mcpServers": {
    "scs-pruner": {
      "command": "scs-mcp"
    }
  }
}
```
Tools exposed:
- `scs_prune_passages` — prunes stale colliding passages from retrieved RAG chunks.
- `scs_score_pair` — returns overlap, factual divergence, section/entity guard flags, and collision verdict.
- `scs_audit_corpus` — audits a corpus for shadowed stale chunks and collision risk.

---

## 4. Reproducing Benchmarks
- `pytest -v tests/` — unit, adversarial edge-case, and MCP tool tests.
- `python bench/ab_rag_eval.py --dataset stalebench --generator ollama:qwen2.5:14b` — standalone A/B RAG pipeline recipe.
- `python bench/run_reproducible_eval.py` — pairwise + StaleBench + HoH + safety control suite.
- `python bench/run_multi_model_matrix.py` — 4 embedders × 8 algorithms × 5 generator scales (`0.5B`–`20B`).
- `python bench/run_hoh_large_e2e.py` — 10,000-passage naturalistic HoH (`1.5B` + `14B`).
