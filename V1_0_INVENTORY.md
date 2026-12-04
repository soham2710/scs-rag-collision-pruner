# SCS v1.0.0 Frozen Release Inventory & Forensic Audit

**Status:** Frozen reference (`git tag v1.0.0`, commit `f34d832`). Do **not** modify `zenodo_upload_v1.0.0/` or rewrite the `v1.0.0` tag so all v2.0+ results can be compared cleanly against v1.0.0.

---

## 1. Frozen v1.0.0 Release Artifacts

| Artifact | Location | Notes |
|---|---|---|
| Git tag `v1.0.0` | `git show v1.0.0` (`f34d832`) | Frozen snapshot of v1.0.0 code, paper, README, and JSON logs |
| Zenodo archive | `/run/media/soham/D Drive/projects/zenodo_upload_v1.0.0/` | Contains `Shadowed_in_Vector_Space.{pdf,tex}`, `arxiv_submission_v1.0.0.tar.gz`, `scs-rag-collision-pruner-v1.0.0-source.zip` (DOI `10.5281/zenodo.24243871`) |
| PyPI package build | `scs_pruner_pkg/dist/scs_pruner-1.0.0-py3-none-any.whl` & `.tar.gz` | Published `scs-pruner==1.0.0` package |
| HF Space card & demo | `hf_spaces_demo/README.md`, `hf_spaces_demo/app.py` | v1.0.0 demo used simulated responses (`time.sleep(0.08)` + canned text) |

---

## 2. Implementation-to-Claim Discrepancies Found in v1.0.0

1. **`scs_pruner_pkg/scs_pruner/core.py::SCSPruner` vs Paper `SCS*`:**
   - `SCSPruner` computes `0.50 * word_jaccard + 0.50 * difflib.SequenceMatcher.quick_ratio()`. It uses no embeddings, no unpooled token states, no query conditioning, and no unit normalization.
   - `LangChainSCSCompressor` and `LlamaIndexSCSPostprocessor` accept `query` / `query_bundle` in their method signatures, ignore them, and delegate directly to `SCSPruner`.
   - When `timestamp` is absent, `SCSPruner.prune()` retains list order (`sorted_docs = list(docs)`) with no supersession fallback.

2. **`PyTorchSCSPruner` (`scs_pruner_pkg/scs_pruner/core.py` & `src/scs_pytorch_tensor.py`):**
   - Docstrings/comments describe pairwise semantic cosine similarity + n-gram/token overlap, but `forward()` actually computes `sim_matrix * len_ratios` where `len_ratios` only compares non-padding sequence lengths (`(token_ids_batch > 0).float().sum(dim=-1)`). It never compares token IDs or unpooled token hidden states.

3. **Public Benchmarks (`bench/run_public_benchmarks.py` -> `artifacts/public_benchmarks_verified_results.json`):**
   - Ran `PyTorchSCSPruner(tau_collision=0.60)` — **not** the paper's unpooled-token-state detector.
   - Constructed a 2-doc pair `[fresh_doc, stale_doc]` with hardcoded oracle timestamps `[2024.5, 2023.0]` on HoH (`N=98`), and exact-match candidate filtering with oracle timestamps (`change_tick + 1` vs `0.0`) on StaleBench (`N=24`), rather than full-corpus retrieval with distractors or missing/noisy timestamps.

4. **Regex-Free Ablation Bug (`src/rerun_and_redesign_scs.py` -> `artifacts/rerun_and_redesign_scs_results.json`):**
   - `test_scenarios = [s for s in scenarios if s.split == "test"]` was indexed with `base = s_idx * 5` (lines 283–285), indexing `train` chunks (`idx 0..191`) against `test` queries (`idx 288..479`).
   - `README.md` cited `0.801` (from `scs_rigorous_benchmark.py`) alongside `0.617` (from the misaligned `rerun_and_redesign_scs.py`).
   - Additionally, `rerun_and_redesign_scs.py` used `BAAI/bge-reranker-v2-m3` (a relevance reranker, not an NLI/contradiction model) and softmax temperature `3.0` over all tokens, which cannot distinguish benign unit-equivalent paraphrases from factual updates.

5. **`MultiGPUSCSv2Detector` (`src/scs_rigorous_benchmark.py` -> `artifacts/experiment_verified_metrics.json`, `ten_fold_empirical_results.json`):**
   - Computed `rr_prob` with `BAAI/bge-reranker-v2-m3` (lines 234–238) and discarded it (`scs_score` on line 241 never referenced `rr_prob`).
   - Achieved `0.700` zero-leakage AUROC (`0.6996`), `86.46%` fresh acc / `0.0%` stale rate at `256.6 ms` latency (whereas `hf_spaces_demo/README.md` paired `75.00% - 86.46%` with `< 0.8 ms` latency).
   - `ten_fold_empirical_results.json` repeated the exact same deterministic test split across 10 folds (`std = 0.0`).

6. **Paper Claims (`Shadowed_in_Vector_Space.tex`):**
   - Paper equations define $\mathrm{SCS}^* = \Phi_{\mathrm{tie}} \cdot \Phi_{\mathrm{frame}} \cdot \Psi_{\mathrm{span}}$ + CGP with Tier-2 zero-metadata supersession $S_{\mathrm{sup}}$ (`0.966–1.000` AUROC, `97.5%` fresh acc, `~45 ms` on A100), which do not match any of the published Python/PyTorch/rigorous scripts in the repository.
