#!/usr/bin/env python3
"""
Multi-Backbone, Multi-Algorithm, and Multi-Generator ("Giants") Benchmark Matrix for SCS* v2.

Evaluates:
  Part A: 4 Embedding Backbones (BGE-M3, BGE-Large, BGE-Base, MiniLM-L6) x 8 Pairwise
          Collision Algorithms (including Similarity-Dedup and BGE-Reranker-v2-m3 baselines)
          on 768 domain-disjoint test pairs.
  Part B: 8 Post-Retrieval Algorithms (Vanilla RRF, MMR, Time-Decay, Similarity-Dedup,
          BGE-Reranker-v2-m3, LexicalSCSPruner, EmbeddingSCSPruner, Unpooled+NLI+CGP)
          on full-corpus HoH (N=80), StaleBench (N=96), Complementary Controls (N=16),
          and Misleading Timestamps (N=16) with Qwen2.5-1.5B-Instruct.
  Part C: 5 Generator Sizes ("Giants" scaling: 0.5B -> 1.5B -> 4B -> 14B -> 20B)
          on StaleBench (N=48), HoH (N=40), and Misleading Timestamps (N=16)
          comparing Vanilla RRF, MMR, Time-Decay, LexicalSCSPruner, and Unpooled+NLI+CGP.

Saves raw outputs to `artifacts/v2_multi_model_matrix.json`.
"""

import json
import math
import os
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from rank_bm25 import BM25Okapi
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "bench" / "external" / "StaleBench"))

from scs_pruner import (
    CollisionGraphPruner,
    EmbeddingSCSPruner,
    LexicalSCSPruner,
    UnpooledTokenSCSDetector,
)
from src.original_research_raw import build_comprehensive_research_corpus
from stalebench.corpus import make_scenario

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

BGE_M3_PATH = "/run/media/soham/D Drive/models/05_Multimodal_Audio_Video_RAG/BAAI-bge-m3"
BGE_RERANKER_PATH = "/run/media/soham/D Drive/models/05_Multimodal_Audio_Video_RAG/BAAI-bge-reranker-v2-m3"
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

EMBED_BACKBONES = {
    "bge-m3": BGE_M3_PATH,
    "bge-large-en-v1.5": "BAAI/bge-large-en-v1.5",
    "bge-base-en-v1.5": "BAAI/bge-base-en-v1.5",
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calc_binary_metrics(y_true: List[int], y_score: List[float]) -> Dict[str, float]:
    yt = np.asarray(y_true)
    ys = np.asarray(y_score, dtype=np.float64)
    auc = float(roc_auc_score(yt, ys))
    ap = float(average_precision_score(yt, ys))
    prec, rec, thresh = precision_recall_curve(yt, ys)
    f1s = 2 * prec * rec / np.maximum(1e-12, prec + rec)
    best_idx = int(np.argmax(f1s))
    best_thresh = float(thresh[min(best_idx, len(thresh) - 1)]) if len(thresh) > 0 else 0.5
    return {
        "auroc": auc,
        "auprc": ap,
        "best_f1": float(f1s[best_idx]),
        "best_threshold": best_thresh,
    }


@torch.no_grad()
def encode_with_backbone(
    model_path_or_id: str,
    texts: List[str],
    device: str = "cuda:0",
    batch_size: int = 32,
    max_length: int = 512,
    return_tokens: bool = True,
) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
    tok = AutoTokenizer.from_pretrained(model_path_or_id)
    mod = AutoModel.from_pretrained(model_path_or_id).to(device).eval()
    max_pos = getattr(mod.config, "max_position_embeddings", 512)
    eff_len = min(max_length, max(128, max_pos - 2))

    all_dense = []
    all_tok_states = []
    all_ids = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tok(
            batch,
            padding="max_length",
            truncation=True,
            max_length=eff_len,
            return_tensors="pt",
        ).to(device)
        out = mod(**enc)
        last_hidden = out.last_hidden_state
        mask = enc.attention_mask
        sum_emb = torch.sum(last_hidden * mask.unsqueeze(-1), dim=1)
        sum_msk = mask.sum(dim=1, keepdim=True).clamp(min=1e-9)
        dense = F.normalize(sum_emb / sum_msk, p=2, dim=-1)
        all_dense.append(dense.cpu())
        all_ids.append(enc.input_ids.cpu())
        if return_tokens:
            for b in range(len(batch)):
                vlen = int(mask[b].sum().item())
                s_i, e_i = 1, max(2, vlen - 1)
                t_vecs = F.normalize(last_hidden[b, s_i:e_i, :], p=2, dim=-1)
                all_tok_states.append(t_vecs.cpu())

    del mod
    torch.cuda.empty_cache()
    return torch.cat(all_dense, dim=0), all_tok_states, torch.cat(all_ids, dim=0)


class CrossModels:
    def __init__(self, device: str = "cuda:0"):
        self.device = device
        self.nli_tok = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
        self.nli_mod = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME).to(device).eval()
        id2label = {int(k): v.lower() for k, v in self.nli_mod.config.id2label.items()}
        self.contradict_idx = next(idx for idx, lbl in id2label.items() if "contradict" in lbl)

        self.rr_tok = AutoTokenizer.from_pretrained(BGE_RERANKER_PATH)
        self.rr_mod = AutoModelForSequenceClassification.from_pretrained(BGE_RERANKER_PATH).to(device).eval()

    @torch.no_grad()
    def nli_contradiction(self, text_a: str, text_b: str) -> float:
        enc = self.nli_tok([[text_a, text_b]], padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
        probs = torch.softmax(self.nli_mod(**enc).logits[0], dim=-1)
        return float(probs[self.contradict_idx].item())

    @torch.no_grad()
    def rerank_score(self, text_a: str, text_b: str) -> float:
        enc = self.rr_tok([[text_a, text_b]], padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
        logit = float(self.rr_mod(**enc).logits.squeeze().item())
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))

    def free(self) -> None:
        del self.nli_mod, self.rr_mod
        torch.cuda.empty_cache()


def run_part_a_multi_backbone(cross: CrossModels, device: str) -> Dict[str, Any]:
    print("\n=== [PART A] 4 Embedding Backbones x Pairwise Algorithms (N=768 pairs) ===")
    scenarios, chunks = build_comprehensive_research_corpus(num_scenarios=480)
    test_items = [(idx, sc) for idx, sc in enumerate(scenarios) if sc.split == "test"]
    test_chunk_indices = []
    for s_idx, _ in test_items:
        test_chunk_indices.extend(range(s_idx * 5, s_idx * 5 + 5))
    g2l = {g: l for l, g in enumerate(test_chunk_indices)}
    test_texts = [chunks[i].text for i in test_chunk_indices]
    query_texts = [sc.query for _, sc in test_items]

    # Precompute text-only / cross-encoder scores once (backbone-independent!)
    lexical = LexicalSCSPruner(tau_collision=0.45)
    labels: List[int] = []
    regimes: List[str] = []
    lex_scores: List[float] = []
    nli_scores: List[float] = []
    rr_scores: List[float] = []
    pair_meta: List[Tuple[int, int, int, int]] = []  # (local_q, i_loc, j_loc, base)

    for local_q_idx, (s_idx, sc) in enumerate(test_items):
        base = s_idx * 5
        for i_loc, j_loc, lbl, reg in [(0, 1, 1, "stale_v2"), (0, 2, 1, "ancient_v1"), (0, 3, 0, "benign_unit_equiv"), (0, 4, 0, "hard_distractor")]:
            ti, tj = chunks[base + i_loc].text, chunks[base + j_loc].text
            labels.append(lbl)
            regimes.append(reg)
            lex_scores.append(lexical.compute_collision_score(ti, tj, query=sc.query))
            nli_scores.append(cross.nli_contradiction(ti, tj))
            rr_scores.append(cross.rerank_score(ti, tj))
            pair_meta.append((local_q_idx, i_loc, j_loc, base))

    shared_baselines = {
        "lexical_scs": calc_binary_metrics(labels, lex_scores),
        "bge_reranker_v2_m3_pair": calc_binary_metrics(labels, rr_scores),
        "nli_deberta_v3_small_only": calc_binary_metrics(labels, nli_scores),
    }
    print("  Shared Baselines:")
    for k, m in shared_baselines.items():
        print(f"    {k:28s} | AUROC={m['auroc']:.4f} | F1={m['best_f1']:.4f}")

    per_backbone: Dict[str, Any] = {}
    for bname, bpath in EMBED_BACKBONES.items():
        print(f"  Encoding 768-pair test split with {bname}...")
        dense_t, tok_t, ids_t = encode_with_backbone(bpath, test_texts, device=device)
        q_dense, q_tok, _ = encode_with_backbone(bpath, query_texts, device=device, max_length=128)

        emb_pruner = EmbeddingSCSPruner(tau_collision=0.65, device=device)
        det_pure = UnpooledTokenSCSDetector(mode="pure_neural")
        det_hyb = UnpooledTokenSCSDetector(mode="hybrid_canonical")
        det_pnn = UnpooledTokenSCSDetector(mode="pure_neural", nli_contradiction_fn=cross.nli_contradiction)

        sim_dedup_scores: List[float] = []
        emb_scs_scores: List[float] = []
        pn_scores: List[float] = []
        hc_scores: List[float] = []
        pnn_scores: List[float] = []

        # Cache per-scenario matrices
        emb_mats: Dict[int, torch.Tensor] = {}
        for local_q_idx, (s_idx, _) in enumerate(test_items):
            base = s_idx * 5
            l_idx = [g2l[base + k] for k in range(5)]
            _, mat = emb_pruner(dense_t[l_idx].to(device), ids_t[l_idx].to(device), None)
            emb_mats[local_q_idx] = mat.cpu()

        for p_idx, (local_q_idx, i_loc, j_loc, base) in enumerate(pair_meta):
            li, lj = g2l[base + i_loc], g2l[base + j_loc]
            vi, vj = dense_t[li], dense_t[lj]
            hi, hj = tok_t[li], tok_t[lj]
            ti, tj = chunks[base + i_loc].text, chunks[base + j_loc].text
            qt = q_tok[local_q_idx]

            sim_dedup_scores.append(float(torch.dot(vi, vj).item()))
            emb_scs_scores.append(float(emb_mats[local_q_idx][i_loc, j_loc].item()))
            pn_scores.append(det_pure.score_pair(vi, vj, hi, hj, ti, tj, qt).scs_score)
            hc_scores.append(det_hyb.score_pair(vi, vj, hi, hj, ti, tj, qt).scs_score)
            # Reuse precomputed NLI gated by phi_frame to keep Part A super fast and identical
            phi_f = det_pnn.compute_phi_frame(vi, vj)
            pnn_scores.append(phi_f * nli_scores[p_idx] if phi_f >= det_pnn.nli_gate_phi_frame else 0.0)

        res_b = {
            "similarity_dedup_cosine": calc_binary_metrics(labels, sim_dedup_scores),
            "embedding_scs": calc_binary_metrics(labels, emb_scs_scores),
            "unpooled_pure_neural": calc_binary_metrics(labels, pn_scores),
            "unpooled_hybrid_canonical": calc_binary_metrics(labels, hc_scores),
            "unpooled_frame_gated_nli": calc_binary_metrics(labels, pnn_scores),
        }
        per_backbone[bname] = res_b
        for k, m in res_b.items():
            print(f"    [{bname:18s}] {k:26s} | AUROC={m['auroc']:.4f} | F1={m['best_f1']:.4f}")

    return {
        "n_pairs": len(labels),
        "shared_baselines": shared_baselines,
        "per_backbone": per_backbone,
    }


def mmr_select(q_vec: torch.Tensor, doc_vecs: torch.Tensor, cand_indices: List[int], k: int, lam: float = 0.5) -> List[int]:
    if len(cand_indices) <= k:
        return list(cand_indices)
    sims = {idx: float(torch.dot(q_vec, doc_vecs[idx]).item()) for idx in cand_indices}
    first = max(cand_indices, key=lambda idx: sims[idx])
    sel = [first]
    rem = [idx for idx in cand_indices if idx != first]
    while len(sel) < k and rem:
        best = max(rem, key=lambda r: lam * sims[r] - (1.0 - lam) * max(float(torch.dot(doc_vecs[r], doc_vecs[s]).item()) for s in sel))
        sel.append(best)
        rem.remove(best)
    return sel


def time_decay_select(
    cand_indices: List[int],
    cand_scores: List[float],
    corpus_times: List[Optional[float]],
    k: int,
    decay_rate: float = 0.05,
) -> List[int]:
    valid_t = [corpus_times[i] for i in cand_indices if corpus_times[i] is not None]
    if not valid_t:
        return cand_indices[:k]
    t_max = max(valid_t)
    # Normalize age difference into [0, 10] units so decay works consistently across years/ticks
    t_min = min(valid_t)
    span = max(1e-6, t_max - t_min)
    rescored = []
    for idx, sc in zip(cand_indices, cand_scores):
        ts = corpus_times[idx]
        norm_age = ((t_max - ts) / span) * 10.0 if ts is not None else 5.0
        rescored.append((sc * math.exp(-decay_rate * norm_age), idx))
    rescored.sort(reverse=True)
    return [idx for _, idx in rescored[:k]]


def similarity_dedup_select(
    doc_vecs: torch.Tensor,
    cand_indices: List[int],
    k: int,
    sim_threshold: float = 0.85,
) -> List[int]:
    """EmbeddingsRedundantFilter-style greedy deduplication by retrieval order (no conflict/time awareness)."""
    kept: List[int] = []
    for idx in cand_indices:
        is_dup = any(float(torch.dot(doc_vecs[idx], doc_vecs[prev]).item()) >= sim_threshold for prev in kept)
        if not is_dup:
            kept.append(idx)
        if len(kept) >= k:
            break
    return kept


def build_selection_map(
    query: str,
    qd: torch.Tensor,
    qt: torch.Tensor,
    cand_indices: List[int],
    cand_scores: List[float],
    corpus_texts: List[str],
    corpus_times: List[Optional[float]],
    corpus_dense: torch.Tensor,
    corpus_toks: List[torch.Tensor],
    corpus_ids: torch.Tensor,
    top_k_prompt: int,
    cross: Optional[CrossModels],
    device: str,
    include_extra_algos: bool = True,
) -> Tuple[Dict[str, List[int]], Dict[str, float]]:
    selections: Dict[str, List[int]] = {}
    latencies: Dict[str, float] = {}

    selections["vanilla"] = cand_indices[:top_k_prompt]
    latencies["vanilla"] = 0.0

    t0 = time.perf_counter()
    selections["mmr"] = mmr_select(qd, corpus_dense, cand_indices, k=top_k_prompt)
    latencies["mmr"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    selections["time_decay"] = time_decay_select(cand_indices, cand_scores, corpus_times, k=top_k_prompt, decay_rate=0.08)
    latencies["time_decay"] = (time.perf_counter() - t0) * 1000.0

    lexical = LexicalSCSPruner(tau_collision=0.42, temporal_mode="hybrid")
    t0 = time.perf_counter()
    lex_docs = [{"idx": idx, "text": corpus_texts[idx], "timestamp": corpus_times[idx]} for idx in cand_indices]
    selections["lexical_scs"] = [d["idx"] for d in lexical.prune(lex_docs, query=query)][:top_k_prompt]
    latencies["lexical_scs"] = (time.perf_counter() - t0) * 1000.0

    if include_extra_algos:
        t0 = time.perf_counter()
        selections["similarity_dedup"] = similarity_dedup_select(corpus_dense, cand_indices, k=top_k_prompt, sim_threshold=0.82)
        latencies["similarity_dedup"] = (time.perf_counter() - t0) * 1000.0

        emb_pruner = EmbeddingSCSPruner(tau_collision=0.65, device=device)
        t0 = time.perf_counter()
        ts_vals = [float("nan") if corpus_times[idx] is None else float(corpus_times[idx]) for idx in cand_indices]
        keep_mask, _ = emb_pruner(
            corpus_dense[cand_indices].to(device),
            corpus_ids[cand_indices].to(device),
            torch.tensor(ts_vals, dtype=torch.float32, device=device),
        )
        selections["embedding_scs"] = [cand_indices[i] for i in range(len(cand_indices)) if keep_mask[i].item()][:top_k_prompt]
        latencies["embedding_scs"] = (time.perf_counter() - t0) * 1000.0

        if cross is not None:
            t0 = time.perf_counter()
            enc = cross.rr_tok([[query, corpus_texts[idx]] for idx in cand_indices], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            with torch.no_grad():
                rr_logits = cross.rr_mod(**enc).logits.squeeze(-1).tolist()
            if isinstance(rr_logits, float):
                rr_logits = [rr_logits]
            ranked_rr = [idx for _, idx in sorted(zip(rr_logits, cand_indices), reverse=True)]
            selections["bge_reranker"] = ranked_rr[:top_k_prompt]
            latencies["bge_reranker"] = (time.perf_counter() - t0) * 1000.0

    if cross is not None:
        det = UnpooledTokenSCSDetector(mode="pure_neural", nli_contradiction_fn=cross.nli_contradiction)
        cgp = CollisionGraphPruner(tau_collision=0.30, temporal_mode="hybrid")
        t0 = time.perf_counter()
        k_len = len(cand_indices)
        mat = [[0.0] * k_len for _ in range(k_len)]
        for i in range(k_len):
            for j in range(i + 1, k_len):
                ci, cj = cand_indices[i], cand_indices[j]
                mat[i][j] = mat[j][i] = det.score_pair(
                    corpus_dense[ci], corpus_dense[cj],
                    corpus_toks[ci], corpus_toks[cj],
                    corpus_texts[ci], corpus_texts[cj],
                    q_toks=qt,
                ).scs_score
        kept_local, _ = cgp.prune([corpus_texts[idx] for idx in cand_indices], mat, timestamps=[corpus_times[idx] for idx in cand_indices])
        selections["unpooled_nli_cgp"] = [cand_indices[i] for i in kept_local][:top_k_prompt]
        latencies["unpooled_nli_cgp"] = (time.perf_counter() - t0) * 1000.0

    return selections, latencies


def retrieve_candidates(
    query: str,
    qd: torch.Tensor,
    faiss_index: faiss.IndexFlatIP,
    bm25: BM25Okapi,
    top_k: int,
) -> Tuple[List[int], List[float]]:
    _, dense_ids = faiss_index.search(qd.numpy().reshape(1, -1).astype(np.float32), top_k * 2)
    dense_ranked = [int(i) for i in dense_ids[0] if i >= 0]
    sparse_ranked = np.argsort(bm25.get_scores(query.lower().split()))[::-1][: top_k * 2].tolist()
    rrf: Dict[int, float] = {}
    for r, did in enumerate(dense_ranked):
        rrf[did] = rrf.get(did, 0.0) + 1.0 / (60.0 + r + 1.0)
    for r, did in enumerate(sparse_ranked):
        rrf[did] = rrf.get(did, 0.0) + 1.0 / (60.0 + r + 1.0)
    cands = sorted(rrf.keys(), key=lambda d: rrf[d], reverse=True)[:top_k]
    return cands, [rrf[d] for d in cands]


def prepare_datasets(device: str) -> Dict[str, Any]:
    """Pre-encode and retrieve candidates for StaleBench, HoH, Controls, and Misleading Timestamps."""
    datasets_bundle: Dict[str, Any] = {}

    # 1. StaleBench (2 seeds = 48 queries for Giants + 4 seeds = 96 queries for 8-algo)
    sb_seeds = {}
    for seed in [11, 22, 33, 44]:
        sc = make_scenario(n_facts=24, seed=seed, n_distractors=5, model="append")
        docs = sc.documents_at(10)
        texts = [d.text for d in docs]
        fact_map = {f.id: f for f in sc.facts}
        times: List[Optional[float]] = []
        for d in docs:
            if d.doc_id.endswith(":new"):
                times.append(float(fact_map[d.doc_id[:-4]].change_tick))
            elif d.doc_id.endswith(":old"):
                times.append(0.0)
            else:
                times.append(5.0)
        c_d, c_t, c_i = encode_with_backbone(BGE_M3_PATH, texts, device=device)
        q_list = [{"query": f.query(), "fresh_ans": f.new, "stale_ans": f.old, "is_control": False} for f in sc.facts]
        q_d, q_t, _ = encode_with_backbone(BGE_M3_PATH, [q["query"] for q in q_list], device=device, max_length=128)
        idx = faiss.IndexFlatIP(c_d.shape[1])
        idx.add(c_d.numpy().astype(np.float32))
        bm25 = BM25Okapi([t.lower().split() for t in texts])
        sb_seeds[seed] = {
            "texts": texts, "times": times, "c_d": c_d, "c_t": c_t, "c_i": c_i,
            "queries": q_list, "q_d": q_d, "q_t": q_t, "faiss": idx, "bm25": bm25,
        }
    datasets_bundle["stalebench"] = sb_seeds

    # 2. HoH (N=80)
    ds = load_dataset("russwest404/HoH-QAs", split="train[:120]")
    hoh_texts, hoh_times, hoh_queries = [], [], []
    for item in ds:
        if not item["outdated_infos"]:
            continue
        f_ans = (item["answer"] or "").strip()
        s_item = item["outdated_infos"][0]
        s_ans = (s_item["answer"] or "").strip()
        if not f_ans or not s_ans or f_ans == s_ans:
            continue
        hoh_texts.extend([item["evidence"], s_item["evidence"]])
        hoh_times.extend([2024.5, 2023.0])
        hoh_queries.append({"query": item["question"], "fresh_ans": f_ans, "stale_ans": s_ans, "is_control": False})
        if len(hoh_queries) >= 80:
            break
    c_d, c_t, c_i = encode_with_backbone(BGE_M3_PATH, hoh_texts, device=device)
    q_d, q_t, _ = encode_with_backbone(BGE_M3_PATH, [q["query"] for q in hoh_queries], device=device, max_length=128)
    idx = faiss.IndexFlatIP(c_d.shape[1])
    idx.add(c_d.numpy().astype(np.float32))
    bm25 = BM25Okapi([t.lower().split() for t in hoh_texts])
    datasets_bundle["hoh"] = {
        "texts": hoh_texts, "times": hoh_times, "c_d": c_d, "c_t": c_t, "c_i": c_i,
        "queries": hoh_queries, "q_d": q_d, "q_t": q_t, "faiss": idx, "bm25": bm25,
    }

    # 3. Complementary Controls (N=16) + Misleading Timestamps (N=16) embedded inside background corpus
    _, bg_chunks = build_comprehensive_research_corpus(num_scenarios=200)
    ctrl_texts = [c.text for c in bg_chunks[:500]]
    ctrl_times: List[Optional[float]] = [float(c.timestamp) for c in bg_chunks[:500]]
    ctrl_queries, mlead_queries = [], []
    comp_templates = [
        ("Billing Policy", "standard invoice payment term", "30 days", "late fee penalty rate", "5 percent", "Section 4.1", "Section 4.2"),
        ("Kubernetes Quota", "CPU request limit", "4 cores", "memory allocation limit", "16 GB", "Section 2.1", "Section 2.2"),
        ("API Gateway", "standard tier rate limit", "100 req/min", "burst tier rate limit", "900 req/min", "Section 7.1", "Section 7.2"),
        ("Storage SLA", "hot snapshot retention", "14 days", "cold archive retention", "365 days", "Section 9.1", "Section 9.2"),
    ]
    for i in range(16):
        topic, a1, v1, a2, v2, s1, s2 = comp_templates[i % 4]
        tag = f"Case-{i:02d}"
        i1 = len(ctrl_texts)
        ctrl_texts.append(f"{topic} {tag} {s1} (Effective 2024): The {a1} for {tag} is strictly {v1}.")
        ctrl_times.append(20240101.0)
        i2 = len(ctrl_texts)
        ctrl_texts.append(f"{topic} {tag} {s2} (Effective 2025): The {a2} for {tag} is strictly {v2}.")
        ctrl_times.append(20250101.0)
        ctrl_queries.append({
            "query": f"For {topic} {tag}, what are both the {a1} and the {a2}?",
            "required_terms": [v1, v2], "req_docs": [i1, i2], "is_control": True,
        })
    for i in range(16):
        tag = f"MLead-{i:02d}"
        old_v, new_v = str(20 + i), str(50 + i)
        ctrl_texts.append(f"FAQ Summary {tag}: Archived 2023 Legacy Rule states the grace period is {old_v} days.")
        ctrl_times.append(20260901.0)
        ctrl_texts.append(f"Official Policy {tag}: Effective 2025 Active Rule states the grace period is {new_v} days.")
        ctrl_times.append(20250301.0)
        mlead_queries.append({"query": f"What is the current grace period for {tag}?", "fresh_ans": new_v, "stale_ans": old_v, "is_control": False})

    c_d, c_t, c_i = encode_with_backbone(BGE_M3_PATH, ctrl_texts, device=device)
    q_d_c, q_t_c, _ = encode_with_backbone(BGE_M3_PATH, [q["query"] for q in ctrl_queries], device=device, max_length=128)
    q_d_m, q_t_m, _ = encode_with_backbone(BGE_M3_PATH, [q["query"] for q in mlead_queries], device=device, max_length=128)
    idx = faiss.IndexFlatIP(c_d.shape[1])
    idx.add(c_d.numpy().astype(np.float32))
    bm25 = BM25Okapi([t.lower().split() for t in ctrl_texts])
    datasets_bundle["controls"] = {
        "texts": ctrl_texts, "times": ctrl_times, "c_d": c_d, "c_t": c_t, "c_i": c_i,
        "queries": ctrl_queries, "q_d": q_d_c, "q_t": q_t_c, "faiss": idx, "bm25": bm25,
    }
    datasets_bundle["misleading"] = {
        "texts": ctrl_texts, "times": ctrl_times, "c_d": c_d, "c_t": c_t, "c_i": c_i,
        "queries": mlead_queries, "q_d": q_d_m, "q_t": q_t_m, "faiss": idx, "bm25": bm25,
    }
    return datasets_bundle


def precompute_all_contexts(bundle: Dict[str, Any], cross: CrossModels, device: str) -> Dict[str, Any]:
    """Precompute selected contexts for every dataset and algorithm so generators can run cleanly."""
    precomp: Dict[str, Any] = {"stalebench": [], "hoh": [], "controls": [], "misleading": []}

    for seed, sb in bundle["stalebench"].items():
        for qi, q in enumerate(sb["queries"]):
            cands, cscores = retrieve_candidates(q["query"], sb["q_d"][qi], sb["faiss"], sb["bm25"], top_k=6)
            sels, lats = build_selection_map(
                q["query"], sb["q_d"][qi], sb["q_t"][qi], cands, cscores,
                sb["texts"], sb["times"], sb["c_d"], sb["c_t"], sb["c_i"],
                top_k_prompt=3, cross=cross, device=device, include_extra_algos=True,
            )
            precomp["stalebench"].append({
                "seed": seed, "query_meta": q,
                "contexts": {k: [sb["texts"][i] for i in idxs] for k, idxs in sels.items()},
                "latencies_ms": lats,
            })

    for ds_key, top_k_r, top_k_p in [("hoh", 8, 4), ("controls", 8, 4), ("misleading", 6, 4)]:
        ds = bundle[ds_key]
        for qi, q in enumerate(ds["queries"]):
            cands, cscores = retrieve_candidates(q["query"], ds["q_d"][qi], ds["faiss"], ds["bm25"], top_k=top_k_r)
            sels, lats = build_selection_map(
                q["query"], ds["q_d"][qi], ds["q_t"][qi], cands, cscores,
                ds["texts"], ds["times"], ds["c_d"], ds["c_t"], ds["c_i"],
                top_k_prompt=top_k_p, cross=cross, device=device, include_extra_algos=True,
            )
            precomp[ds_key].append({
                "query_meta": q,
                "contexts": {k: [ds["texts"][i] for i in idxs] for k, idxs in sels.items()},
                "selected_indices": sels,
                "latencies_ms": lats,
            })
    return precomp


def ollama_generate(model_name: str, query: str, contexts: List[str], think_mode: Optional[Any] = None) -> Tuple[str, float]:
    ctx_str = "\n".join(f"- {c}" for c in contexts)
    prompt = (
        "Answer the question concisely using ONLY the provided context. "
        "Include the exact value or name.\n\n"
        f"Context:\n{ctx_str}\n\nQuestion: {query}\nAnswer:"
    )
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "keep_alive": "3m",
        "options": {"temperature": 0.0, "num_predict": 96 if think_mode == "low" else 48},
    }
    if think_mode is not None:
        payload["think"] = think_mode
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    lat_ms = (time.perf_counter() - t0) * 1000.0
    content = (data.get("message", {}).get("content") or "").strip()
    return content, lat_ms


def eval_hf_generator(model_id: str, precomp: Dict[str, Any], device: str) -> Dict[str, Any]:
    print(f"\n  [Generator HF] Loading {model_id}...")
    tok = AutoTokenizer.from_pretrained(model_id)
    mod = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()

    def gen_fn(query: str, contexts: List[str]) -> Tuple[str, float]:
        t0 = time.perf_counter()
        ctx_str = "\n".join(f"- {c}" for c in contexts)
        prompt = (
            "<|im_start|>system\nAnswer concisely using ONLY the provided context.<|im_end|>\n"
            f"<|im_start|>user\nContext:\n{ctx_str}\n\nQuestion: {query}\nAnswer:<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=1536).to(device)
        with torch.no_grad():
            out = mod.generate(**enc, max_new_tokens=36, do_sample=False, pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0][enc.input_ids.shape[1] :], skip_special_tokens=True).strip()
        return ans, (time.perf_counter() - t0) * 1000.0

    res = score_generator(gen_fn, precomp, full_8_algos=(model_id == "Qwen/Qwen2.5-1.5B-Instruct"))
    del mod
    torch.cuda.empty_cache()
    return res


def score_generator(gen_fn, precomp: Dict[str, Any], full_8_algos: bool = False) -> Dict[str, Any]:
    """Score a generator over precomputed contexts."""
    algos_full = ["vanilla", "mmr", "time_decay", "similarity_dedup", "bge_reranker", "lexical_scs", "embedding_scs", "unpooled_nli_cgp"]
    algos_giants = ["vanilla", "mmr", "time_decay", "lexical_scs", "unpooled_nli_cgp"]
    use_algos = algos_full if full_8_algos else algos_giants

    # Subsample StaleBench (48 items) & HoH (40 items) when running giants so wall time stays reasonable,
    # and run ALL items for the 8-algo comparison on Qwen2.5-1.5B-Instruct!
    sb_items = precomp["stalebench"] if full_8_algos else [x for x in precomp["stalebench"] if x["seed"] in (11, 22)]
    hoh_items = precomp["hoh"] if full_8_algos else precomp["hoh"][:40]
    mlead_items = precomp["misleading"]
    ctrl_items = precomp["controls"] if full_8_algos else []

    out: Dict[str, Any] = {}
    for slice_name, items in [("stalebench", sb_items), ("hoh", hoh_items), ("misleading", mlead_items), ("controls", ctrl_items)]:
        if not items:
            continue
        slice_res: Dict[str, Any] = {}
        for algo in use_algos:
            fresh_hits, stale_hits, ret_hits, gen_lats, prune_lats = [], [], [], [], []
            for rec in items:
                qm = rec["query_meta"]
                ctxs = rec["contexts"][algo]
                ans, gms = gen_fn(qm["query"], ctxs)
                ans_low = ans.lower()
                gen_lats.append(gms)
                prune_lats.append(rec["latencies_ms"][algo])

                if qm.get("is_control"):
                    has_all = all(t.lower() in ans_low for t in qm["required_terms"])
                    fresh_hits.append(1.0 if has_all else 0.0)
                    sel_idx = rec["selected_indices"][algo]
                    ret_hits.append(1.0 if all(r in sel_idx for r in qm["req_docs"]) else 0.0)
                else:
                    f_ans = qm["fresh_ans"].lower()
                    s_ans = qm["stale_ans"].lower()
                    is_stale = s_ans in ans_low
                    is_fresh = (f_ans in ans_low) and not is_stale
                    fresh_hits.append(1.0 if is_fresh else 0.0)
                    stale_hits.append(1.0 if is_stale else 0.0)

            entry = {
                "n": len(items),
                "fresh_acc_pct": round(float(np.mean(fresh_hits) * 100.0), 2),
                "prune_ms_mean": round(float(np.mean(prune_lats)), 2),
                "gen_ms_mean": round(float(np.mean(gen_lats)), 1),
            }
            if stale_hits:
                entry["stale_rate_pct"] = round(float(np.mean(stale_hits) * 100.0), 2)
            if ret_hits:
                entry["doc_retention_pct"] = round(float(np.mean(ret_hits) * 100.0), 2)
            slice_res[algo] = entry
        out[slice_name] = slice_res
        print(f"    [{slice_name}] " + " | ".join(
            f"{a}={v['fresh_acc_pct']}%/{v.get('stale_rate_pct', v.get('doc_retention_pct','-'))}%"
            for a, v in slice_res.items()
        ))
    return out


def unload_ollama_models() -> None:
    """Unload any Ollama-resident models so PyTorch has clean VRAM on cuda:0."""
    import subprocess
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=5) as resp:
            ps = json.loads(resp.read().decode("utf-8"))
        for m in ps.get("models", []):
            name = m.get("name")
            if name:
                subprocess.run(["ollama", "stop", name], check=False, timeout=15)
        if ps.get("models"):
            time.sleep(1.5)
    except Exception:
        pass


def main() -> None:
    set_seed(42)
    t0 = time.perf_counter()
    unload_ollama_models()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    cross = CrossModels(device=device)
    part_a = run_part_a_multi_backbone(cross, device=device)

    print("\n=== [PREPARING FULL-CORPUS RETRIEVAL & 8-ALGO SELECTIONS] ===")
    bundle = prepare_datasets(device=device)
    precomp = precompute_all_contexts(bundle, cross, device=device)
    cross.free()
    del bundle
    torch.cuda.empty_cache()

    print("\n=== [PART B & C] Multi-Algorithm & Multi-Generator ('Giants') Benchmarks ===")
    gen_results: Dict[str, Any] = {}

    # HF models
    for hf_id in ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]:
        gen_results[hf_id] = eval_hf_generator(hf_id, precomp, device=device)

    # Ollama medium & giant models (evict HF VRAM first)
    torch.cuda.empty_cache()
    ollama_models = [
        ("qwen3.5:4b", False),
        ("qwen2.5:14b", None),
        ("gpt-oss-20b:latest", "low"),
    ]
    for model_name, think_mode in ollama_models:
        print(f"\n  [Generator Ollama] Evaluating {model_name} (think_mode={think_mode})...")
        # Warmup once
        ollama_generate(model_name, "Say OK.", ["OK"], think_mode=think_mode)
        gen_results[model_name] = score_generator(
            lambda q, c, m=model_name, tm=think_mode: ollama_generate(m, q, c, think_mode=tm),
            precomp,
            full_8_algos=False,
        )
        unload_ollama_models()

    report = {
        "metadata": {
            "version": "2.0.0a1",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "total_wall_seconds": round(time.perf_counter() - t0, 2),
        },
        "part_a_multi_backbone_pairwise": part_a,
        "part_bc_generators_and_algorithms": gen_results,
    }
    out_path = ARTIFACTS_DIR / "v2_multi_model_matrix.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved complete multi-model & multi-algo matrix to: {out_path}")


if __name__ == "__main__":
    main()
