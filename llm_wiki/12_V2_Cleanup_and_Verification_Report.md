# SCS* v2.0 Research Cleanup, Bug Audit, and Reproducible Verification

**Date:** 2026-12-04
**Status:** Complete & verified via `pytest` (`8 passed`) and `bench/run_reproducible_eval.py`.

## 1. Why the v1.0 -> v2.0 Cleanup Was Needed
See [`V1_0_INVENTORY.md`](../V1_0_INVENTORY.md) for the full frozen v1.0.0 audit (`git tag v1.0.0`). In summary:
- `scs_pruner_pkg` shipped `SCSPruner` (word Jaccard + `SequenceMatcher`), not the paper's unpooled-token-state detector.
- `PyTorchSCSPruner` only multiplied dense cosine similarity by sequence length ratios (`len_ratios`) without checking token overlap.
- `bench/run_public_benchmarks.py` evaluated `PyTorchSCSPruner` on 2-doc/oracle-timestamp pairs rather than full-corpus retrieval.
- `src/rerun_and_redesign_scs.py` indexed `test_scenarios` with `s_idx * 5`, scoring train chunks (`0..191`) against test queries (`288..479`).
- `src/scs_rigorous_benchmark.py` computed cross-encoder probabilities (`rr_prob`) and discarded them.

## 2. Three Separated Systems (v2.0)
1. **`LexicalSCSPruner`** (alias `SCSPruner`): CPU lexical + domain-agnostic unit/numeric/polarity normalizer (`LocaleNeutralFactExtractor`) + digit-requiring structural section guard (`_SECTION_ID_RE`) + hybrid metadata/text-cue resolution.
2. **`EmbeddingSCSPruner`** (alias `PyTorchSCSPruner`): Vectorized PyTorch dense cosine + exact batch token-ID set Jaccard (unique-token BoW matmul) + length ratio + strict timestamp ordering.
3. **`UnpooledTokenSCSDetector` + `CollisionGraphPruner`**: $\Phi_{\mathrm{frame}}$ sigmoid gating + top-$m$ unpooled token MaxSim divergence + optional NLI (`cross-encoder/nli-deberta-v3-small`) + CGP.

## 3. Core Scientific Findings from v2.0 Full-Corpus Benchmarks
Source: [`artifacts/v2_verified_benchmark_results.json`](../artifacts/v2_verified_benchmark_results.json) & [`RESULTS_REGISTRY.md`](../RESULTS_REGISTRY.md).

1. **Unpooled bi-encoder MaxSim alone is insufficient:** Without NLI or canonicalization, `UnpooledTokenSCSDetector(mode="pure_neural")` scores `0.0397` AUROC on the 768-pair test split because `tok_div(1-token contradiction) < tok_div(benign paraphrase) < tok_div(distractor)`.
2. **Frame-gated NLI is the real zero-regex driver:** Adding `cross-encoder/nli-deberta-v3-small` behind `Phi_frame` yields **`0.9668` AUROC**, **`0.9275` F1**, and **`0.00%` benign-equiv FPR** (`6.44 ms/pair`).
3. **Full-corpus RAG (`BAAI/bge-m3` + BM25 RRF + `Qwen2.5-1.5B-Instruct`):**
   - **StaleBench (clean metadata, 96 queries):** Vanilla `56.2%` / `37.5%` stale, MMR `43.8%` / `56.2%` stale, `LexicalSCSPruner` **`85.4%` / `0.0%`**, `EmbeddingSCSPruner` `85.4%` / `2.1%`, `Unpooled + NLI + CGP` **`85.4%` / `0.0%`**.
   - **StaleBench (missing metadata):** All SCS pruners safely fall back to Vanilla (`56.2% / 37.5%`) instead of deleting fresh docs blindly.
   - **HoH (ACL 2025, 160 pooled passages, 80 queries):** Vanilla `28.7%` / `52.5%` stale, `EmbeddingSCSPruner` **`82.5%` / `0.0%`**, `LexicalSCSPruner` `76.2%` / `7.5%`, `Unpooled + NLI + CGP` `68.8%` / `11.2%`.
4. **Safety Controls (`N=16` each):**
   - **Complementary Sections:** `LexicalSCSPruner` & `Unpooled + NLI + CGP` preserve `75.0%` doc retention (`0%` collateral over-pruning vs Vanilla), whereas `EmbeddingSCSPruner` drops to `0.0%`.
   - **Misleading Timestamps:** `LexicalSCSPruner` & `Unpooled + NLI + CGP` reach `87.5%` Fresh / `0.0%` Stale, whereas `EmbeddingSCSPruner` drops to `0.0%` Fresh / `68.8%` Stale.
