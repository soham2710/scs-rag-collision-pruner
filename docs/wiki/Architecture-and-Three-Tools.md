# Architecture and Three Separated Tools

`scs-pruner` v2.0 cleanly separates three algorithms with distinct latency/safety profiles:

## 1. `LexicalSCSPruner` (Recommended CPU Default)
- **Latency:** `0.5–4.7 ms` per query on CPU (`0` neural dependencies).
- **Signals:** Normalized unit/numeric equivalence (`14 days` == `two weeks`), token Jaccard + `SequenceMatcher`, digit-requiring section guard (`Section 7.1` != `Section 7.2`), named-entity disjointness guard, archival cue detection, and safe fallback when metadata timestamps are missing.
- **Verified Safety:** `75–100%` retention on complementary/non-conflict controls; `87.5–93.8%` Fresh / `0.0%` Stale on misleading-timestamp controls.

## 2. `EmbeddingSCSPruner` (Fast Vectorized GPU Pruner)
- **Latency:** `0.8–1.4 ms` per query on GPU.
- **Signals:** Vectorized PyTorch cosine similarity + exact batch token-ID set Jaccard + length-parity ratio + strict timestamp ordering.
- **When to Use / Avoid:** Highest recall on clean-timestamp paraphrase rewrites (`64–65%` Fresh / `8.0%` Stale on 10k HoH; `82.5%` / `0%` stale on pooled HoH), but unsafe if your corpus mixes complementary sections (`0%` retention) or unreliable timestamps.

## 3. `UnpooledTokenSCSDetector` + `CollisionGraphPruner` (`CGP`)
- **Latency:** `~17–54 ms` on GPU (depending on candidate count).
- **Signals:** $\Phi_{\mathrm{frame}}$ context-frame cosine gate + unpooled top-$m$ divergence + optional `cross-encoder/nli-deberta-v3-small` NLI verification + `CollisionGraphPruner` multi-hop suppression chain resolution.
- **Verified Pairwise Detection (`N=768`):** `0.9668–0.9683` AUROC across all 4 tested embedders (`bge-m3`, `bge-large-en-v1.5`, `bge-base-en-v1.5`, `all-MiniLM-L6-v2`) with `0.00%` benign-equivalence FPR.
