# ACTION_ITEMS_LEDGER.md — SCS* Cleanup & Validation

Last Updated: 2026-12-04

## Completed (v2.0 Cleanup & Reproducible Validation)
- [x] **Step 1 — Inventory v1.0.0 & Persistent Memory:** Frozen `v1.0.0` (`git tag v1.0.0`, commit `f34d832`, `zenodo_upload_v1.0.0/`) preserved intact; created `V1_0_INVENTORY.md`, `AGENTS.md`, `ACTION_ITEMS_LEDGER.md`, and registered project in `/home/soham/.gemini/antigravity/PROJECTS_REGISTRY.md`.
- [x] **Step 2 — Reproducible Python Environment:** Created `.venv` with CUDA PyTorch (`2.14.0+cu130`), `transformers`, `datasets`, `faiss-cpu`, `rank-bm25`, `scikit-learn`, `scipy`, `pytest`, and editable `scs-pruner==2.0.0a1`.
- [x] **Step 3 — Separate & Fix Implementations:** Separated `LexicalSCSPruner` (alias `SCSPruner`), `EmbeddingSCSPruner` (alias `PyTorchSCSPruner`, fixed to compute exact batch token-ID Jaccard via unique-token BoW matmul), and `UnpooledTokenSCSDetector` + `CollisionGraphPruner`; fixed `_SECTION_ID_RE` digit requirement, `phi_tie` pruning suppression, and ambiguous-timestamp fallback (`keep both`).
- [x] **Step 4 — Unit & Adversarial Test Suite:** Added `tests/test_scs_pruners.py` (`8/8` passing) covering unit-converted duplicates (`14 days` == `two weeks`), complementary policy sections (`Section 7.1` vs `7.2`), unrelated numeric overlaps, missing/tied/misleading timestamps, exact token-ID Jaccard gating, and length-invariant unpooled divergence.
- [x] **Step 5 — Full-Corpus Benchmarks & Error Analysis:** Built and ran `bench/run_reproducible_eval.py` on `cuda:0` (`artifacts/v2_verified_benchmark_results.json`), fixing chunk truncation (`max_length=512`), test-scenario indexing alignment, and duplicate-query corpus contamination.
- [x] **Step 6 — Source-of-Truth & Doc Sync:** Created `RESULTS_REGISTRY.md` and synced `README.md`, `scs_pruner_pkg/README.md`, `hf_spaces_demo/README.md`, `hf_spaces_demo/app.py` (now runs live `LexicalSCSPruner`), `llm_wiki/12_V2_Cleanup_and_Verification_Report.md`, and `llm_wiki/index.md`.
- [x] **Step 7 — Multi-Backbone, 8-Algo, Giant-LLM Matrix & Paper Revision:** Ran `bench/run_multi_model_matrix.py` (`4` embedders × `8` algos + `5` generators `0.5B`→`1.5B`→`4B`→`14B`→`20B`, saved to `artifacts/v2_multi_model_matrix.json`), built standalone `bench/ab_rag_eval.py`, and rewrote `artifacts/Shadowed_in_Vector_Space.tex` to match `RESULTS_REGISTRY.md` while keeping v1.0.0 intact in Appendix A.
- [x] **Step 8 — 10,000-Passage Naturalistic HoH E2E + Entity Guard:** Built and ran `bench/run_hoh_large_e2e.py` on `10,000` real Wikipedia diffs with authentic `last_modified_time` metadata (`artifacts/v2_hoh_10k_e2e_results.json`); added domain-agnostic named-entity disjointness guard (`protect_distinct_entities`) that restored non-conflict `DocRetention` from `75.0%`/`53.1%` to `96.9%` on `1.5B` and `100.0%`/`96.5%` on `14B`.
- [x] **Step 9 — MCP Server (`scs-mcp`), GitHub 1-Pager, Wiki & `v2.0.0` Packaging:** Added `scs_pruner/mcp_server.py` (`scs-mcp`), bumped package to `2.0.0`, built `scs_pruner-2.0.0` wheel/sdist, created `ONE_PAGER.md`, `docs/index.html`, and `docs/wiki/Home.md`, built 5-page `Shadowed_in_Vector_Space.pdf` + `fig_v2_results.png`, verified `9/9` `pytest` cases.
- [x] **Hugging Face & GitHub Sync:** Pushed `v2.0.0` code, MCP server, docs, `ONE_PAGER.md`, `Shadowed_in_Vector_Space.pdf`, and `scs_pruner-2.0.0` release assets to Hugging Face and GitHub (`v2.0.0`, keeping `v1.0.0` intact).

## Open Next Steps
- [ ] **For Mikel / External RAG Evals:** Send updated reply with Hugging Face + PDF + `bench/ab_rag_eval.py` links.
- [ ] **Optional PyPI Publish & GitHub Pages Toggle:** Upload `scs_pruner_pkg/dist/scs_pruner-2.0.0*` via `twine upload` (with PyPI API token) and enable GitHub Pages on `/docs` in repository settings.
