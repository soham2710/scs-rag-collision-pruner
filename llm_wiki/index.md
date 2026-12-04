# Karpathy LLM Wiki: Multi-GPU RAG & Version Collision Research

Welcome to the **Autonomous Research Knowledge Base** documenting the rigorous audit, mathematical formalization, and multi-GPU implementation of **Zero-Label Collision Resolution in Retrieval-Augmented Generation**.

## Core Knowledge Nodes
- [[01_Theorem1_Pooling_Dilution|Theorem 1: The O(1/L) Pooling Dilution Bound]]
- [[02_MMR_Diversity_Paradox|Corollary 1 & Empirical Proof: The MMR Diversity Paradox]]
- [[03_Audit_of_Original_Research_Notebook|Forensic Audit of Original Research.ipynb]]
- [[04_SCS_v2_Zero_Leakage_MultiGPU_Architecture|SCS Zero-Leakage Architecture & Batched GPU CGP]]
- [[05_vLLM_PagedAttention_and_Speculative_Decoding|Dual-GPU vLLM Architecture & Speculative Decoding Benchmarks]]
- [[06_LLM_Council_Continuous_Loop_Transcript|Karpathy 3-Stage LLM Council Multi-Turn Transcript]]
- [[07_Full_Research_Paper_Shadowed_in_Vector_Space_v2|Camera-Ready Research Paper ]]
- [[12_V2_Cleanup_and_Verification_Report|SCS* v2.0 Cleanup, Audit & Reproducible Verification Report]]

## Summary of Verified Empirical Metrics (v2.0 — see `RESULTS_REGISTRY.md`)
- **Pairwise Zero-Regex Detection (`N=768`):** `Unpooled + NLI` **0.9668 AUROC** (`0.00%` benign FPR) vs `Unpooled Pure Neural (no NLI)` 0.0397 AUROC vs `LexicalSCSPruner` 0.7028 AUROC
- **StaleBench Full-Corpus (`96` queries, clean metadata):** Vanilla 56.2% Fresh (37.5% stale) | MMR 43.8% Fresh (56.2% stale) | `LexicalSCSPruner` & `Unpooled + NLI + CGP` **85.4% Fresh (0.0% stale)**
- **HoH Full Pooled Corpus (`80` queries):** Vanilla 28.7% Fresh (52.5% stale) | `EmbeddingSCSPruner` **82.5% Fresh (0.0% stale)** | `LexicalSCSPruner` 76.2% Fresh (7.5% stale)
- **Safety Controls:** `LexicalSCSPruner` & `Unpooled + NLI + CGP` have 0% collateral over-pruning on complementary sections (`75.0%` retention matching Vanilla) and `87.5%` Fresh / `0.0%` Stale on misleading timestamps (`EmbeddingSCSPruner` fails both at `0.0%`).
