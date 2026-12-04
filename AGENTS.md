# AGENTS.md — SCS* Stale Version Collision Research & Pruner

This file is the persistent project memory for AI agents working in `/run/media/soham/D Drive/projects/scs-multi-gpu-research`. Read this file and `ACTION_ITEMS_LEDGER.md` at the start of every session.

## 1. Mission & Core Research Principle
We are cleaning up, validating, and advancing **SCS*** (Stale Collision Scorer) with strict **claim-implementation-evidence alignment**:
1. Never conflate distinct implementations under one name. Every reported metric must name the exact class, version, dataset, sample size, hardware, timestamp regime, and latency scope (pruner-only vs retrieval+pruning vs end-to-end RAG).
2. Keep `v1.0.0` (`git tag v1.0.0`, commit `f34d832`, and `/run/media/soham/D Drive/projects/zenodo_upload_v1.0.0/`) completely intact as the historical baseline. See `V1_0_INVENTORY.md` for the forensic audit of v1.0.0.
3. No synthetic oracle shortcuts in primary benchmarks: evaluate with full-corpus retrieval, realistic distractors, non-conflict control queries (over-pruning / collateral damage), and timestamp ablations (clean, missing, tied, misleading).

## 2. Architecture: Three Explicitly Separated Systems
Do not blur these three systems in code, benchmarks, or docs:
1. **`LexicalSCSPruner`** (legacy alias `SCSPruner` in `scs_pruner_pkg/scs_pruner/core.py`):
   - Zero-dependency CPU text pruner combining token Jaccard, sequence similarity, and domain-agnostic numeric/polarity/unit-equivalence comparison, with optional metadata timestamp or lexical supersession resolution.
2. **`EmbeddingSCSPruner`** (legacy alias `PyTorchSCSPruner` in `scs_pruner_pkg/scs_pruner/core.py` & `src/scs_pytorch_tensor.py`):
   - Vectorized PyTorch pruner operating on dense embeddings + token ID overlap/Jaccard + length parity + temporal resolution.
3. **`UnpooledTokenSCSDetector` + `CollisionGraphPruner`** (`src/scs_v2_research.py` / `scs_pruner_pkg` research module):
   - Unpooled token-state detector implementing $\Phi_{\mathrm{frame}} \cdot \Phi_{\mathrm{tie}} \cdot \Psi_{\mathrm{span}}$ (query-salience MaxSim divergence, orthogonal residual, optional NLI contradiction verifier / canonical unit normalizer) + Collision Graph Pruning (CGP).

## 3. Local Environment & Hardware
- **Workspace:** `/run/media/soham/D Drive/projects/scs-multi-gpu-research` (also accessible via `/mnt/ai_vault/projects/scs-multi-gpu-research` — check active mount).
- **Python venv:** Project `.venv` (or `/home/soham/venvs/vllm/bin/python3`) with CUDA PyTorch (`torch 2.14.0+cu130`, `transformers 5.20.2`, `datasets`, `scikit-learn`, `scipy`).
- **GPUs:** Dual RTX 5080 (16 GB each). Note: `cuda:1` often hosts ComfyUI (~12 GB used); verify free VRAM with `nvidia-smi` and default heavy evals to `cuda:0` when `cuda:1` is occupied.
- **Cached Local Models & Datasets:**
  - Embedders: `/run/media/soham/D Drive/models/05_Multimodal_Audio_Video_RAG/BAAI-bge-m3`, plus HF cache `/run/media/soham/D Drive/cache/huggingface/hub/` (`BAAI/bge-base-en-v1.5`, `BAAI/bge-large-en-v1.5`, `sentence-transformers/all-MiniLM-L6-v2`).
  - Reranker: `/run/media/soham/D Drive/models/05_Multimodal_Audio_Video_RAG/BAAI-bge-reranker-v2-m3`.
  - Generators: `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-0.5B-Instruct` in HF cache.
  - Datasets: `russwest404/HoH-QAs` in HF cache; `bench/external/StaleBench` and `bench/external/HoH` locally cloned.

## 4. Source of Truth & Verification Commands
- **Single source of truth for numbers:** `RESULTS_REGISTRY.md` + raw JSON outputs in `artifacts/`. Never hand-edit README / HF Space / paper numbers without regenerating or referencing the exact JSON artifact.
- **Tests:** Run `pytest tests/` inside the project `.venv` before claiming any code change works.
- **Session Hygiene:** At the end of every working session, update `ACTION_ITEMS_LEDGER.md` with completed items, verified test/benchmark outputs, and next steps.
