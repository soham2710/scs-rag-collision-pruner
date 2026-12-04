#!/usr/bin/env python3
"""
Generate publication-grade 4-panel figure (300 DPI) strictly from verified v2.0 JSONs:
  - artifacts/v2_multi_model_matrix.json
  - artifacts/v2_hoh_10k_e2e_results.json
Outputs:
  - artifacts/fig_v2_results.png
  - paper_build/fig_v2_results.png
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = PROJECT_ROOT / "artifacts"
PAPER_BUILD = PROJECT_ROOT / "paper_build"
PAPER_BUILD.mkdir(exist_ok=True)

matrix = json.loads((ARTIFACTS / "v2_multi_model_matrix.json").read_text())
hoh10k = json.loads((ARTIFACTS / "v2_hoh_10k_e2e_results.json").read_text())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=300)
fig.patch.set_facecolor("white")

# ---------------------------------------------------------------------------
# Panel (a): 4 Embedding Backbones x Pairwise Collision AUROC (N=768)
# ---------------------------------------------------------------------------
ax = axes[0, 0]
part_a = matrix["part_a_multi_backbone_pairwise"]
backbones = ["bge-m3", "bge-large-en-v1.5", "bge-base-en-v1.5", "all-MiniLM-L6-v2"]
b_labels = ["bge-m3\n(1024d)", "bge-large\n(1024d)", "bge-base\n(768d)", "MiniLM-L6\n(384d)"]
x = np.arange(len(backbones))
w = 0.19

s_unpooled = [part_a["per_backbone"][b]["unpooled_pure_neural"]["auroc"] for b in backbones]
s_sim = [part_a["per_backbone"][b]["similarity_dedup_cosine"]["auroc"] for b in backbones]
s_emb = [part_a["per_backbone"][b]["embedding_scs"]["auroc"] for b in backbones]
s_nli = [part_a["per_backbone"][b]["unpooled_frame_gated_nli"]["auroc"] for b in backbones]

ax.bar(x - 1.5 * w, s_unpooled, w, label="Unpooled Alone (No NLI)", color="#cbd5e1", edgecolor="#475569")
ax.bar(x - 0.5 * w, s_sim, w, label="Similarity-Dedup (Cosine)", color="#f59e0b")
ax.bar(x + 0.5 * w, s_emb, w, label="EmbeddingSCSPruner", color="#3b82f6")
ax.bar(x + 1.5 * w, s_nli, w, label="Frame-Gated NLI (Ours)", color="#0f766e")

rr_auc = part_a["shared_baselines"]["bge_reranker_v2_m3_pair"]["auroc"]
lex_auc = part_a["shared_baselines"]["lexical_scs"]["auroc"]
ax.axhline(rr_auc, color="#dc2626", linestyle="--", linewidth=1.1, label=f"BGE-Reranker ({rr_auc:.3f})")
ax.axhline(lex_auc, color="#7c3aed", linestyle=":", linewidth=1.3, label=f"LexicalSCSPruner ({lex_auc:.3f})")

for xi, v in zip(x + 1.5 * w, s_nli):
    ax.text(xi, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0f766e")

ax.set_xticks(x)
ax.set_xticklabels(b_labels)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Pairwise Collision AUROC")
ax.set_title("(a) Dimension Invariance & Pairwise AUROC (N=768 Pairs)")
ax.grid(axis="y", alpha=0.25, linestyle="--")
ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92)

# ---------------------------------------------------------------------------
# Panel (b): 8-Algorithm Market Comparison (Qwen2.5-1.5B, 4 Benchmarks)
# ---------------------------------------------------------------------------
ax = axes[0, 1]
algos_15b = matrix["part_bc_generators_and_algorithms"]["Qwen/Qwen2.5-1.5B-Instruct"]
algo_order = ["vanilla", "mmr", "time_decay", "similarity_dedup", "bge_reranker", "embedding_scs", "lexical_scs", "unpooled_nli_cgp"]
algo_labels = ["Vanilla", "MMR", "Time-Decay", "Sim-Dedup", "BGE-Rerank", "EmbedSCS", "LexicalSCS", "Unpooled+NLI"]
xa = np.arange(len(algo_order))
wa = 0.26

sb_acc = [algos_15b["stalebench"][a]["fresh_acc_pct"] for a in algo_order]
mlead_acc = [algos_15b["misleading"][a]["fresh_acc_pct"] for a in algo_order]
ctrl_ret = [algos_15b["controls"][a]["doc_retention_pct"] for a in algo_order]

ax.bar(xa - wa, sb_acc, wa, label="StaleBench Fresh Acc (%)", color="#2563eb")
ax.bar(xa, mlead_acc, wa, label="Misleading TS Fresh Acc (%)", color="#ea580c")
ax.bar(xa + wa, ctrl_ret, wa, label="Complementary Doc Retention (%)", color="#16a34a")

ax.set_xticks(xa)
ax.set_xticklabels(algo_labels, rotation=24, ha="right")
ax.set_ylim(0, 128)
ax.set_ylabel("Percentage (%)")
ax.set_title("(b) 8-Algorithm Conflict vs. Safety Controls (Qwen2.5-1.5B)")
ax.grid(axis="y", alpha=0.25, linestyle="--")
ax.legend(loc="upper center", ncol=3, fontsize=7.5, frameon=True, framealpha=0.94)

# ---------------------------------------------------------------------------
# Panel (c): Giant-LLM Scaling (0.5B -> 1.5B -> 4B -> 14B -> 20B) on StaleBench
# ---------------------------------------------------------------------------
ax = axes[1, 0]
gens = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "qwen3.5:4b", "qwen2.5:14b", "gpt-oss-20b:latest"]
g_labels = ["Qwen2.5\n0.5B", "Qwen2.5\n1.5B", "Qwen3.5\n4B", "Qwen2.5\n14B", "GPT-OSS\n20B"]
xg = np.arange(len(gens))

for algo, label, color, marker, ls, ms, lw in [
    ("vanilla", "Vanilla RRF", "#64748b", "o", "--", 6, 2.0),
    ("mmr", "MMR (λ=0.5)", "#dc2626", "s", ":", 6, 2.0),
    ("time_decay", "Time-Decay", "#f59e0b", "^", "-.", 6, 2.0),
    ("lexical_scs", "LexicalSCSPruner (Ours)", "#2563eb", "D", "-", 7.5, 2.4),
    ("unpooled_nli_cgp", "Unpooled+NLI+CGP (Ours)", "#0f766e", "o", "--", 5, 1.8),
]:
    ys = [matrix["part_bc_generators_and_algorithms"][g]["stalebench"][algo]["fresh_acc_pct"] for g in gens]
    ax.plot(xg, ys, label=label, color=color, marker=marker, linestyle=ls, linewidth=lw, markersize=ms)

ax.set_xticks(xg)
ax.set_xticklabels(g_labels)
ax.set_ylim(0, 102)
ax.set_ylabel("StaleBench Fresh Accuracy (%)")
ax.set_title("(c) Generator Scaling (0.5B → 20B): Bigger LLMs Still Fail")
ax.grid(True, alpha=0.25, linestyle="--")
ax.legend(loc="lower left", frameon=True, framealpha=0.92)

# ---------------------------------------------------------------------------
# Panel (d): 10,000-Passage Naturalistic HoH E2E (1.5B & 14B)
# ---------------------------------------------------------------------------
ax = axes[1, 1]
h14 = hoh10k["qwen2_5_14b_giant_6_algos"]
h_algos = ["vanilla", "mmr", "time_decay", "lexical_scs", "embedding_scs", "unpooled_nli_cgp"]
h_labels = ["Vanilla", "MMR", "Time-Decay", "LexicalSCS", "EmbedSCS", "Unpooled+NLI"]
xh = np.arange(len(h_algos))
wh = 0.25

s1_fresh = [h14["single_update"][a]["fresh_acc_pct"]["mean"] for a in h_algos]
mc_fresh = [h14["multi_version_chain"][a]["fresh_acc_pct"]["mean"] for a in h_algos]
nc_ret = [h14["non_conflict_control"][a]["fresh_doc_retention_pct"] for a in h_algos]

ax.bar(xh - wh, s1_fresh, wh, label="Single-Update Fresh (%)", color="#0284c7")
ax.bar(xh, mc_fresh, wh, label="Multi-Version Chain Fresh (%)", color="#7c3aed")
ax.bar(xh + wh, nc_ret, wh, label="Non-Conflict Doc Retention (%)", color="#16a34a")

ax.set_xticks(xh)
ax.set_xticklabels(h_labels, rotation=22, ha="right")
ax.set_ylim(0, 128)
ax.set_ylabel("Percentage (%)")
ax.set_title("(d) 10,000-Passage Naturalistic HoH (qwen2.5:14b, Real Timestamps)")
ax.grid(axis="y", alpha=0.25, linestyle="--")
ax.legend(loc="upper center", ncol=3, fontsize=7.5, frameon=True, framealpha=0.94)

fig.suptitle(
    "Shadowed in Vector Space (v2.0): Multi-Backbone, 8-Algorithm, Giant-LLM & 10k Naturalistic HoH Results",
    fontsize=12.5,
    fontweight="bold",
    y=0.99,
)
plt.tight_layout(rect=[0, 0, 1, 0.965])

for out_dir in (ARTIFACTS, PAPER_BUILD):
    out_file = out_dir / "fig_v2_results.png"
    fig.savefig(out_file, dpi=300)
    print("Saved figure:", out_file)
