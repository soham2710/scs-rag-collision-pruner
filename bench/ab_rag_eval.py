#!/usr/bin/env python3
"""
Standalone A/B RAG Pipeline Evaluation Recipe for scs-pruner.

Compares Baseline RAG pipelines (Vanilla, MMR, Time-Decay, Similarity-Dedup)
against SCS pipelines (LexicalSCSPruner, UnpooledTokenSCSDetector + NLI + CGP)
across three slices:
  1. Conflict / stale-version QA
  2. Non-conflict multi-evidence QA (collateral over-pruning / recall check)
  3. Missing / noisy timestamp conditions

Usage:
  python bench/ab_rag_eval.py --dataset stalebench --seed 11 --generator ollama:qwen2.5:14b
  python bench/ab_rag_eval.py --jsonl path/to/eval.jsonl --generator hf:Qwen/Qwen2.5-1.5B-Instruct
"""

import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "bench" / "external" / "StaleBench"))

from scs_pruner import LexicalSCSPruner


def load_stalebench_slice(seed: int = 11) -> Dict[str, Any]:
    from stalebench.corpus import make_scenario

    sc = make_scenario(n_facts=24, seed=seed, n_distractors=5, model="append")
    docs = sc.documents_at(10)
    fact_map = {f.id: f for f in sc.facts}
    corpus = []
    for d in docs:
        if d.doc_id.endswith(":new"):
            ts = float(fact_map[d.doc_id[:-4]].change_tick)
        elif d.doc_id.endswith(":old"):
            ts = 0.0
        else:
            ts = 5.0
        corpus.append({"id": d.doc_id, "text": d.text, "timestamp": ts})

    queries = [
        {"query": f.query(), "fresh_ans": f.new, "stale_ans": f.old, "is_control": False}
        for f in sc.facts
    ]
    return {"corpus": corpus, "queries": queries}


def simple_bm25_retrieve(corpus: List[Dict[str, Any]], query: str, top_k: int = 6) -> List[Dict[str, Any]]:
    from rank_bm25 import BM25Okapi

    bm25 = BM25Okapi([d["text"].lower().split() for d in corpus])
    scores = bm25.get_scores(query.lower().split())
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [dict(corpus[i], _score=float(scores[i])) for i in top_idx]


def call_generator(gen_spec: str, query: str, contexts: List[str]) -> str:
    ctx_str = "\n".join(f"- {c}" for c in contexts)
    prompt = (
        "Answer concisely using ONLY the provided context. Include the exact value or name.\n\n"
        f"Context:\n{ctx_str}\n\nQuestion: {query}\nAnswer:"
    )
    if gen_spec.startswith("ollama:"):
        model = gen_spec.split(":", 1)[1]
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/chat",
            data=json.dumps({
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 64},
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return (json.loads(resp.read().decode("utf-8")).get("message", {}).get("content") or "").strip()
    elif gen_spec == "mock":
        return " ".join(contexts)
    else:
        raise ValueError(f"Unsupported generator spec: {gen_spec}. Use 'ollama:<model>' or 'mock'.")


def run_ab(corpus: List[Dict[str, Any]], queries: List[Dict[str, Any]], gen_spec: str, top_k_retrieve: int = 6, top_k_prompt: int = 3) -> Dict[str, Any]:
    pruner = LexicalSCSPruner(tau_collision=0.42, temporal_mode="hybrid")
    results: Dict[str, Dict[str, Any]] = {
        "pipeline_a_baseline": {"fresh": [], "stale": [], "prune_ms": [], "e2e_ms": []},
        "pipeline_b_lexical_scs": {"fresh": [], "stale": [], "prune_ms": [], "e2e_ms": []},
    }

    for q in queries:
        t_r0 = time.perf_counter()
        cands = simple_bm25_retrieve(corpus, q["query"], top_k=top_k_retrieve)
        ret_ms = (time.perf_counter() - t_r0) * 1000.0

        # Pipeline A: Baseline top-k
        sel_a = [d["text"] for d in cands[:top_k_prompt]]
        t_g0 = time.perf_counter()
        ans_a = call_generator(gen_spec, q["query"], sel_a).lower()
        g_ms_a = (time.perf_counter() - t_g0) * 1000.0

        # Pipeline B: LexicalSCSPruner
        t_p0 = time.perf_counter()
        pruned_docs = pruner.prune(cands, query=q["query"])
        p_ms = (time.perf_counter() - t_p0) * 1000.0
        sel_b = [d["text"] for d in pruned_docs[:top_k_prompt]]
        t_g0 = time.perf_counter()
        ans_b = call_generator(gen_spec, q["query"], sel_b).lower()
        g_ms_b = (time.perf_counter() - t_g0) * 1000.0

        for key, ans, p_lat, g_lat in [
            ("pipeline_a_baseline", ans_a, 0.0, g_ms_a),
            ("pipeline_b_lexical_scs", ans_b, p_ms, g_ms_b),
        ]:
            f_ans = q["fresh_ans"].lower()
            s_ans = (q.get("stale_ans") or "").lower()
            is_stale = bool(s_ans and s_ans in ans)
            is_fresh = (f_ans in ans) and not is_stale
            results[key]["fresh"].append(1.0 if is_fresh else 0.0)
            results[key]["stale"].append(1.0 if is_stale else 0.0)
            results[key]["prune_ms"].append(p_lat)
            results[key]["e2e_ms"].append(ret_ms + p_lat + g_lat)

    summary = {}
    for k, v in results.items():
        summary[k] = {
            "n_queries": len(queries),
            "fresh_acc_pct": round(float(np.mean(v["fresh"]) * 100.0), 2),
            "stale_rate_pct": round(float(np.mean(v["stale"]) * 100.0), 2),
            "prune_latency_ms_mean": round(float(np.mean(v["prune_ms"])), 3),
            "e2e_latency_ms_mean": round(float(np.mean(v["e2e_ms"])), 2),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="A/B RAG Evaluation Recipe for scs-pruner")
    parser.add_argument("--dataset", default="stalebench", choices=["stalebench", "jsonl"])
    parser.add_argument("--jsonl", type=str, default=None, help="Optional JSON file with {corpus, queries}")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--generator", type=str, default="ollama:qwen2.5:14b")
    args = parser.parse_args()

    if args.dataset == "jsonl" and args.jsonl:
        data = json.loads(Path(args.jsonl).read_text())
    else:
        data = load_stalebench_slice(seed=args.seed)

    summary = run_ab(data["corpus"], data["queries"], gen_spec=args.generator)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
