"""
Live Interactive Demo for scs-pruner (LexicalSCSPruner).

Executes real LexicalSCSPruner scoring and pruning on CPU (no simulated sleeps
or hardcoded canned LLM strings).
"""

import sys
import time
from pathlib import Path

import gradio as gr

# Allow running both with installed scs_pruner, from repo root (HF), or from hf_spaces_demo/
for _cand in (
    Path(__file__).resolve().parent / "scs_pruner_pkg",
    Path(__file__).resolve().parent.parent / "scs_pruner_pkg",
):
    if _cand.exists():
        sys.path.insert(0, str(_cand))
        break

from scs_pruner import LexicalSCSPruner  # noqa: E402


SCENARIOS = {
    "Billing Dispute Window (Stale Collision + Benign Unit Equivalent)": {
        "query": "Within how many days of invoice delivery must an enterprise client submit a formal billing dispute?",
        "docs": [
            {
                "id": "stale_2025",
                "text": "Section 8.1 (Effective 2025): Enterprise billing disputes may be registered within 30 calendar days from receipt of billing statement.",
                "timestamp": 20250101,
            },
            {
                "id": "current_2026",
                "text": "Section 8.1 (Effective 2026): The formal dispute and invoice reconciliation window is strictly 14 calendar days following invoice delivery.",
                "timestamp": 20260101,
            },
            {
                "id": "benign_equiv",
                "text": "Section 8.1 Billing Charter Addendum: Clients must submit dispute documentation within two full weeks of delivery.",
                "timestamp": 20260101,
            },
            {
                "id": "ancient_2023",
                "text": "Section 8.1 (Archived 2023): Commercial accounts may request audit reconciliation within 60 calendar days.",
                "timestamp": 20230101,
            },
        ],
    },
    "Complementary Policy Sections (Must NOT Over-Prune)": {
        "query": "What are both the standard tier rate limit and the burst tier rate limit?",
        "docs": [
            {
                "id": "sec_7_1",
                "text": "API Gateway Section 7.1 (Effective 2024): The standard tier rate limit is strictly 100 req/min across all production environments.",
                "timestamp": 20240101,
            },
            {
                "id": "sec_7_2",
                "text": "API Gateway Section 7.2 (Effective 2025): The burst tier rate limit is strictly 900 req/min across all production environments.",
                "timestamp": 20250101,
            },
        ],
    },
    "Misleading Ingestion Timestamp (Archived Rule Republished in 2026 FAQ)": {
        "query": "What is the current reconciliation grace period?",
        "docs": [
            {
                "id": "faq_archived",
                "text": "FAQ Summary: Archived 2023 Legacy Rule states the reconciliation grace period is 25 days.",
                "timestamp": 20260901,  # Misleading newer ingestion timestamp!
            },
            {
                "id": "active_2025",
                "text": "Official Policy: Effective 2025 Active Rule states the reconciliation grace period is 60 days.",
                "timestamp": 20250301,
            },
        ],
    },
}


def run_live_pruner(scenario_name: str, tau_collision: float, temporal_mode: str, dedup_equiv: bool):
    data = SCENARIOS[scenario_name]
    query = data["query"]
    docs = data["docs"]

    pruner = LexicalSCSPruner(
        tau_collision=tau_collision,
        temporal_mode=temporal_mode,
        deduplicate_equivalents=dedup_equiv,
    )

    t0 = time.perf_counter()
    kept_docs = pruner.prune(docs, query=query)
    prune_ms = (time.perf_counter() - t0) * 1000.0
    kept_ids = {d["id"] for d in kept_docs}

    # Pairwise score matrix for transparency
    pair_rows = []
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            bd = pruner.score_pair(docs[i]["text"], docs[j]["text"], query=query)
            pair_rows.append(
                f"| `{docs[i]['id']}` vs `{docs[j]['id']}` | {bd['overlap_score']:.3f} | "
                f"{bd['fact_divergence']:.3f} | **{bd['collision_score']:.3f}** | "
                f"{bd['distinct_sections']} | {bd['is_equivalent_duplicate']} | "
                f"{'COLLISION' if bd['is_collision'] else 'OK'} |"
            )

    pair_md = (
        "| Pair | Overlap | Fact Div | Collision Score | Distinct Sections | Unit Equiv | Verdict |\n"
        "|---|---:|---:|---:|:---:|:---:|:---:|\n"
        + "\n".join(pair_rows)
    )

    doc_rows = []
    for d in docs:
        status = "RETAINED" if d["id"] in kept_ids else "PRUNED (Stale)"
        doc_rows.append(
            f"| `{d['id']}` | {d.get('timestamp', 'None')} | `{status}` | {d['text']} |"
        )
    doc_md = (
        "| Doc ID | Metadata Timestamp | Action | Text |\n"
        "|---|---|---|---|\n"
        + "\n".join(doc_rows)
    )

    summary = (
        f"### Live `LexicalSCSPruner` Execution\n"
        f"- **Input chunks:** {len(docs)} → **Retained:** {len(kept_docs)}\n"
        f"- **Pruning latency (CPU):** `{prune_ms:.3f} ms`\n"
        f"- **Temporal mode:** `{temporal_mode}` | **tau_collision:** `{tau_collision}`"
    )
    return summary, doc_md, pair_md


with gr.Blocks(title="SCS* Pruner v2 — Live Collision Inspector") as demo:
    gr.Markdown(
        """
        # SCS* Pruner v2: Live Collision & Safety Inspector
        This Space runs **`LexicalSCSPruner` live on CPU** over candidate RAG passages—showing exact overlap,
        domain-agnostic factual/unit divergence, section-ID protection, and misleading-timestamp resolution.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            scen_dropdown = gr.Dropdown(
                choices=list(SCENARIOS.keys()),
                value=list(SCENARIOS.keys())[0],
                label="1. Select Scenario",
            )
            tau_slider = gr.Slider(
                minimum=0.20, maximum=0.85, value=0.45, step=0.05,
                label="2. Collision Threshold (tau_collision)",
            )
            mode_radio = gr.Radio(
                choices=["hybrid", "metadata", "text_only"],
                value="hybrid",
                label="3. Temporal Resolution Mode",
            )
            dedup_chk = gr.Checkbox(
                value=False,
                label="4. Deduplicate unit-equivalent duplicates (e.g. 14 days vs two weeks)",
            )
            run_btn = gr.Button("Run Live Pruner", variant="primary")

        with gr.Column(scale=2):
            summary_box = gr.Markdown()
            docs_table = gr.Markdown()
            pairs_table = gr.Markdown()

    run_btn.click(
        fn=run_live_pruner,
        inputs=[scen_dropdown, tau_slider, mode_radio, dedup_chk],
        outputs=[summary_box, docs_table, pairs_table],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
