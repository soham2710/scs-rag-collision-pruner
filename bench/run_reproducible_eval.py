#!/usr/bin/env python3
"""
Reproducible, Non-Oracle Evaluation Suite for SCS* v2.

Separately evaluates:
  1. Pairwise Collision Detection across 4 regimes (stale conflict, benign unit-equiv,
     complementary policy sections, unrelated numeric overlap) with zero domain regexes.
  2. Full-Corpus Retrieval + Live LLM RAG (Qwen2.5-1.5B-Instruct) on:
     - StaleBench (2026) full corpus (clean metadata vs missing metadata)
     - HoH (ACL 2025) full pooled Wikipedia diff corpus (top-k retrieval, NOT 2-doc oracle)
     - Enterprise 2,400-chunk hybrid retrieval (FAISS + BM25 RRF) + Misleading-Timestamp
       & Complementary-Section control queries (measuring over-pruning / collateral damage).

Logs separate retrieval, pruning, and generation latencies, 95% bootstrap CIs,
and concrete error-analysis samples to `artifacts/v2_verified_benchmark_results.json`.
"""

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from rank_bm25 import BM25Okapi
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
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

BGE_M3_PATH = "/run/media/soham/D Drive/models/05_Multimodal_Audio_Video_RAG/BAAI-bge-m3"
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
GEN_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)


def set_all_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def bootstrap_ci(values: List[float], n_boot: int = 1000, seed: int = 42) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "std": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        means.append(float(np.mean(sample)))
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "ci95_low": float(low),
        "ci95_high": float(high),
    }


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
        "best_precision": float(prec[best_idx]),
        "best_recall": float(rec[best_idx]),
        "best_threshold": best_thresh,
    }


class EvalModels:
    def __init__(self, device: str = "cuda:0"):
        self.device = device if torch.cuda.is_available() else "cpu"
        print(f"[Models] Loading BGE-M3 on {self.device}...")
        self.emb_tok = AutoTokenizer.from_pretrained(BGE_M3_PATH)
        self.emb_mod = AutoModel.from_pretrained(BGE_M3_PATH).to(self.device).eval()

        print(f"[Models] Loading NLI cross-encoder ({NLI_MODEL_NAME}) on {self.device}...")
        self.nli_tok = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
        self.nli_mod = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME).to(self.device).eval()
        id2label = {int(k): v.lower() for k, v in self.nli_mod.config.id2label.items()}
        self.contradict_idx = next(idx for idx, lbl in id2label.items() if "contradict" in lbl)

        self.gen_tok = None
        self.gen_mod = None

    def load_generator(self) -> None:
        if self.gen_mod is not None:
            return
        print(f"[Models] Loading Generator ({GEN_MODEL_NAME}) on {self.device}...")
        self.gen_tok = AutoTokenizer.from_pretrained(GEN_MODEL_NAME)
        self.gen_mod = AutoModelForCausalLM.from_pretrained(
            GEN_MODEL_NAME,
            dtype=torch.bfloat16 if "cuda" in self.device else torch.float32,
        ).to(self.device).eval()

    @torch.no_grad()
    def encode(self, texts: List[str], batch_size: int = 32, max_length: int = 512) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        all_dense = []
        all_tok_states = []
        all_input_ids = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = self.emb_tok(
                batch, padding="max_length", truncation=True, max_length=max_length, return_tensors="pt"
            ).to(self.device)
            out = self.emb_mod(**enc)
            last_hidden = out.last_hidden_state
            mask = enc.attention_mask
            sum_emb = torch.sum(last_hidden * mask.unsqueeze(-1), dim=1)
            sum_msk = mask.sum(dim=1, keepdim=True).clamp(min=1e-9)
            dense = F.normalize(sum_emb / sum_msk, p=2, dim=-1)
            all_dense.append(dense.cpu())
            all_input_ids.append(enc.input_ids.cpu())

            for b in range(len(batch)):
                vlen = int(mask[b].sum().item())
                s_i, e_i = 1, max(2, vlen - 1)
                t_vecs = F.normalize(last_hidden[b, s_i:e_i, :], p=2, dim=-1)
                all_tok_states.append(t_vecs.cpu())

        return torch.cat(all_dense, dim=0), all_tok_states, torch.cat(all_input_ids, dim=0)

    @torch.no_grad()
    def nli_contradiction(self, text_a: str, text_b: str) -> float:
        enc = self.nli_tok(
            [[text_a, text_b]], padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(self.device)
        logits = self.nli_mod(**enc).logits[0]
        probs = torch.softmax(logits, dim=-1)
        return float(probs[self.contradict_idx].item())

    @torch.no_grad()
    def generate(self, query: str, contexts: List[str], max_new_tokens: int = 36) -> Tuple[str, float]:
        self.load_generator()
        t0 = time.perf_counter()
        ctx_str = "\n".join(f"- {c}" for c in contexts)
        prompt = (
            "<|im_start|>system\n"
            "You are a concise QA assistant. Answer ONLY from the provided context. "
            "Be direct and include the exact value/name.<|im_end|>\n"
            f"<|im_start|>user\nContext:\n{ctx_str}\n\nQuestion: {query}\nAnswer:<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        enc = self.gen_tok(prompt, return_tensors="pt", truncation=True, max_length=1536).to(self.device)
        out = self.gen_mod.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.gen_tok.eos_token_id,
        )
        ans = self.gen_tok.decode(out[0][enc.input_ids.shape[1] :], skip_special_tokens=True).strip()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return ans, lat_ms


def mmr_select(
    q_vec: torch.Tensor,
    doc_vecs: torch.Tensor,
    cand_indices: List[int],
    k: int = 5,
    lam: float = 0.5,
) -> List[int]:
    if len(cand_indices) <= k:
        return list(cand_indices)
    sims_q = {idx: float(torch.dot(q_vec, doc_vecs[idx]).item()) for idx in cand_indices}
    first = max(cand_indices, key=lambda idx: sims_q[idx])
    selected = [first]
    remaining = [idx for idx in cand_indices if idx != first]
    while len(selected) < k and remaining:
        best_idx = None
        best_score = -1e9
        for r in remaining:
            max_red = max(float(torch.dot(doc_vecs[r], doc_vecs[s]).item()) for s in selected)
            score = lam * sims_q[r] - (1.0 - lam) * max_red
            if score > best_score:
                best_score = score
                best_idx = r
        selected.append(best_idx)
        remaining.remove(best_idx)
    return selected


def run_pairwise_evaluation(models: EvalModels) -> Dict[str, Any]:
    """
    Properly indexed pairwise evaluation on the domain-disjoint test split
    (scenarios 288..479, chunks 1440..2399) + explicit adversarial edge pairs.
    """
    print("\n=== [EVAL 1] Pairwise Collision Detection (Properly Indexed Test Split) ===")
    scenarios, chunks = build_comprehensive_research_corpus(num_scenarios=480)
    # Index scenarios with their true global offset so train/test never misalign!
    test_items = [(idx, sc) for idx, sc in enumerate(scenarios) if sc.split == "test"]
    all_texts = [c.text for c in chunks]

    test_chunk_indices = []
    for s_idx, _ in test_items:
        test_chunk_indices.extend(range(s_idx * 5, s_idx * 5 + 5))

    t_enc0 = time.perf_counter()
    dense_test, tok_test, ids_test = models.encode([all_texts[i] for i in test_chunk_indices], batch_size=32)
    q_dense, q_toks, _ = models.encode([sc.query for _, sc in test_items], batch_size=32)
    encode_ms = (time.perf_counter() - t_enc0) * 1000.0

    # Map global chunk idx -> local test index
    g2l = {g: l for l, g in enumerate(test_chunk_indices)}

    lexical = LexicalSCSPruner(tau_collision=0.45)
    emb_pruner = EmbeddingSCSPruner(tau_collision=0.65, device=models.device)
    det_pure = UnpooledTokenSCSDetector(mode="pure_neural")
    det_hybrid = UnpooledTokenSCSDetector(mode="hybrid_canonical")
    det_pure_nli = UnpooledTokenSCSDetector(mode="pure_neural", nli_contradiction_fn=models.nli_contradiction)
    det_hybrid_nli = UnpooledTokenSCSDetector(mode="hybrid_canonical", nli_contradiction_fn=models.nli_contradiction)

    labels: List[int] = []
    pair_regimes: List[str] = []
    scores: Dict[str, List[float]] = {
        "lexical_scs": [],
        "embedding_scs": [],
        "unpooled_pure_neural": [],
        "unpooled_hybrid_canonical": [],
        "unpooled_pure_neural_nli": [],
        "unpooled_hybrid_nli": [],
        "nli_only": [],
    }
    timings: Dict[str, float] = {k: 0.0 for k in scores}
    failure_samples: List[Dict[str, Any]] = []

    for local_q_idx, (s_idx, sc) in enumerate(test_items):
        base = s_idx * 5
        l_indices = [g2l[base + k] for k in range(5)]
        qd = q_dense[local_q_idx]
        qt = q_toks[local_q_idx]
        raw_q_sims = [float(torch.dot(qd, dense_test[li]).item()) for li in l_indices]
        sigma_q = float(np.std(raw_q_sims)) + 1e-4

        # Balanced pairs per scenario:
        # (0,1)=1 stale v2, (0,2)=1 ancient v1, (0,3)=0 benign equiv, (0,4)=0 hard distractor
        pairs = [
            (0, 1, 1, "stale_v2"),
            (0, 2, 1, "ancient_v1"),
            (0, 3, 0, "benign_unit_equiv"),
            (0, 4, 0, "hard_distractor"),
        ]

        # Precompute EmbeddingSCSPruner matrix once per 5-chunk scenario
        t0 = time.perf_counter()
        _, emb_mat = emb_pruner(
            dense_test[l_indices].to(models.device),
            ids_test[l_indices].to(models.device),
            None,
        )
        timings["embedding_scs"] += (time.perf_counter() - t0) * 1000.0

        for i_loc, j_loc, lbl, reg in pairs:
            li, lj = l_indices[i_loc], l_indices[j_loc]
            ti, tj = chunks[base + i_loc].text, chunks[base + j_loc].text
            vi, vj = dense_test[li], dense_test[lj]
            hi, hj = tok_test[li], tok_test[lj]
            si, sj = raw_q_sims[i_loc], raw_q_sims[j_loc]

            t0 = time.perf_counter()
            s_lex = lexical.compute_collision_score(ti, tj, query=sc.query)
            timings["lexical_scs"] += (time.perf_counter() - t0) * 1000.0

            s_emb = float(emb_mat[i_loc, j_loc].item())

            t0 = time.perf_counter()
            s_pn = det_pure.score_pair(vi, vj, hi, hj, ti, tj, qt, si, sj, sigma_q).scs_score
            timings["unpooled_pure_neural"] += (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            s_hc = det_hybrid.score_pair(vi, vj, hi, hj, ti, tj, qt, si, sj, sigma_q).scs_score
            timings["unpooled_hybrid_canonical"] += (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            bd_pnn = det_pure_nli.score_pair(vi, vj, hi, hj, ti, tj, qt, si, sj, sigma_q)
            timings["unpooled_pure_neural_nli"] += (time.perf_counter() - t0) * 1000.0
            s_pnn = bd_pnn.scs_score

            t0 = time.perf_counter()
            s_hcn = det_hybrid_nli.score_pair(vi, vj, hi, hj, ti, tj, qt, si, sj, sigma_q).scs_score
            timings["unpooled_hybrid_nli"] += (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            s_nli = models.nli_contradiction(ti, tj)
            timings["nli_only"] += (time.perf_counter() - t0) * 1000.0

            labels.append(lbl)
            pair_regimes.append(reg)
            scores["lexical_scs"].append(s_lex)
            scores["embedding_scs"].append(s_emb)
            scores["unpooled_pure_neural"].append(s_pn)
            scores["unpooled_hybrid_canonical"].append(s_hc)
            scores["unpooled_pure_neural_nli"].append(s_pnn)
            scores["unpooled_hybrid_nli"].append(s_hcn)
            scores["nli_only"].append(s_nli)

            if len(failure_samples) < 12 and (
                (lbl == 1 and s_hcn < 0.25) or (lbl == 0 and s_hcn > 0.45)
            ):
                failure_samples.append({
                    "regime": reg,
                    "difficulty": sc.difficulty_regime,
                    "label": lbl,
                    "scores": {
                        "lexical": round(s_lex, 4),
                        "embedding": round(s_emb, 4),
                        "pure_neural": round(s_pn, 4),
                        "hybrid_nli": round(s_hcn, 4),
                        "nli_only": round(s_nli, 4),
                    },
                    "text_a": ti[:160],
                    "text_b": tj[:160],
                })

    n_pairs = len(labels)
    metrics_out = {}
    for name, sc_list in scores.items():
        m = calc_binary_metrics(labels, sc_list)
        # Check false-positive rate on benign_unit_equiv and hard_distractor at best threshold
        th = m["best_threshold"]
        benign_idx = [i for i, r in enumerate(pair_regimes) if r == "benign_unit_equiv"]
        dist_idx = [i for i, r in enumerate(pair_regimes) if r == "hard_distractor"]
        m["benign_equiv_fpr"] = float(np.mean([sc_list[i] >= th for i in benign_idx]))
        m["hard_distractor_fpr"] = float(np.mean([sc_list[i] >= th for i in dist_idx]))
        m["ms_per_pair"] = timings[name] / max(1, n_pairs)
        metrics_out[name] = m
        print(
            f"  {name:26s} | AUROC={m['auroc']:.4f} | AUPRC={m['auprc']:.4f} | "
            f"F1={m['best_f1']:.4f} | BenignFPR={m['benign_equiv_fpr']:.2%} | "
            f"{m['ms_per_pair']:.2f} ms/pair"
        )

    return {
        "n_pairs": n_pairs,
        "n_test_scenarios": len(test_items),
        "encode_corpus_ms": encode_ms,
        "methods": metrics_out,
        "failure_samples": failure_samples,
    }


def _evaluate_rag_pipeline(
    models: EvalModels,
    queries: List[Dict[str, Any]],
    corpus_texts: List[str],
    corpus_times: List[Optional[float]],
    corpus_dense: torch.Tensor,
    corpus_tok_states: List[torch.Tensor],
    corpus_ids: torch.Tensor,
    use_bm25_rrf: bool = True,
    top_k_retrieve: int = 8,
    top_k_prompt: int = 4,
    temporal_mode: str = "hybrid",
    tau_lexical: float = 0.42,
    tau_embedding: float = 0.65,
    tau_unpooled: float = 0.30,
) -> Dict[str, Any]:
    """
    Full-corpus retrieval + pruning + live generation audit.
    Each item in `queries` has:
      - query: str
      - fresh_ans: str (or list of required substrings for multi-evidence control!)
      - stale_ans: Optional[str]
      - is_control_nonconflict: bool
      - required_doc_indices: Optional[List[int]] (for control recall retention check)
    """
    faiss_index = faiss.IndexFlatIP(corpus_dense.shape[1])
    faiss_index.add(corpus_dense.numpy().astype(np.float32))
    bm25 = BM25Okapi([t.lower().split() for t in corpus_texts]) if use_bm25_rrf else None

    q_dense, q_tok_states, _ = models.encode([q["query"] for q in queries], batch_size=32, max_length=128)

    lexical = LexicalSCSPruner(tau_collision=tau_lexical, temporal_mode=temporal_mode)
    emb_pruner = EmbeddingSCSPruner(tau_collision=tau_embedding, device=models.device)
    det_unpooled = UnpooledTokenSCSDetector(
        mode="pure_neural",
        nli_contradiction_fn=models.nli_contradiction,
    )
    cgp = CollisionGraphPruner(tau_collision=tau_unpooled, temporal_mode=temporal_mode)

    pipelines = ["vanilla", "mmr", "lexical_scs", "embedding_scs", "unpooled_cgp"]
    stats: Dict[str, Dict[str, Any]] = {
        p: {
            "fresh_hits": [],
            "stale_hits": [],
            "control_retained_all": [],
            "pruned_counts": [],
            "prune_ms": [],
            "gen_ms": [],
            "e2e_ms": [],
            "failures": [],
        }
        for p in pipelines
    }
    retrieval_times = []

    for q_idx, item in enumerate(queries):
        q_str = item["query"]
        qd = q_dense[q_idx]
        qt = q_tok_states[q_idx]

        t_r0 = time.perf_counter()
        _, dense_ids = faiss_index.search(qd.numpy().reshape(1, -1).astype(np.float32), top_k_retrieve * 2)
        dense_ranked = [int(i) for i in dense_ids[0] if i >= 0]

        if bm25 is not None:
            bm_scores = bm25.get_scores(q_str.lower().split())
            sparse_ranked = np.argsort(bm_scores)[::-1][: top_k_retrieve * 2].tolist()
            rrf: Dict[int, float] = {}
            for r, did in enumerate(dense_ranked):
                rrf[did] = rrf.get(did, 0.0) + 1.0 / (60.0 + r + 1.0)
            for r, did in enumerate(sparse_ranked):
                rrf[did] = rrf.get(did, 0.0) + 1.0 / (60.0 + r + 1.0)
            cand_indices = sorted(rrf.keys(), key=lambda d: rrf[d], reverse=True)[:top_k_retrieve]
            cand_scores = [rrf[d] for d in cand_indices]
        else:
            cand_indices = dense_ranked[:top_k_retrieve]
            cand_scores = [float(torch.dot(qd, corpus_dense[d]).item()) for d in cand_indices]

        retrieval_ms = (time.perf_counter() - t_r0) * 1000.0
        retrieval_times.append(retrieval_ms)
        sigma_q = float(np.std(cand_scores)) + 1e-4

        # 1. Vanilla top-k
        vanilla_sel = cand_indices[:top_k_prompt]
        vanilla_prune_ms = 0.0

        # 2. MMR
        t_p0 = time.perf_counter()
        mmr_sel = mmr_select(qd, corpus_dense, cand_indices, k=top_k_prompt, lam=0.5)
        mmr_prune_ms = (time.perf_counter() - t_p0) * 1000.0

        # 3. LexicalSCSPruner
        t_p0 = time.perf_counter()
        lex_docs = [
            {"idx": idx, "text": corpus_texts[idx], "timestamp": corpus_times[idx]}
            for idx in cand_indices
        ]
        lex_kept = lexical.prune(lex_docs, query=q_str)
        lex_sel = [d["idx"] for d in lex_kept][:top_k_prompt]
        lex_prune_ms = (time.perf_counter() - t_p0) * 1000.0

        # 4. EmbeddingSCSPruner (metadata timestamps only; NaN if missing)
        t_p0 = time.perf_counter()
        ts_vals = [float("nan") if corpus_times[idx] is None else float(corpus_times[idx]) for idx in cand_indices]
        keep_mask, _ = emb_pruner(
            corpus_dense[cand_indices].to(models.device),
            corpus_ids[cand_indices].to(models.device),
            torch.tensor(ts_vals, dtype=torch.float32, device=models.device),
        )
        emb_sel = [cand_indices[i] for i in range(len(cand_indices)) if keep_mask[i].item()][:top_k_prompt]
        emb_prune_ms = (time.perf_counter() - t_p0) * 1000.0

        # 5. UnpooledTokenSCSDetector + CollisionGraphPruner
        t_p0 = time.perf_counter()
        k_len = len(cand_indices)
        mat = [[0.0] * k_len for _ in range(k_len)]
        for i in range(k_len):
            for j in range(i + 1, k_len):
                ci, cj = cand_indices[i], cand_indices[j]
                bd = det_unpooled.score_pair(
                    corpus_dense[ci],
                    corpus_dense[cj],
                    corpus_tok_states[ci],
                    corpus_tok_states[cj],
                    corpus_texts[ci],
                    corpus_texts[cj],
                    q_toks=qt,
                    score_i=cand_scores[i],
                    score_j=cand_scores[j],
                    sigma_q=sigma_q,
                )
                mat[i][j] = mat[j][i] = bd.scs_score
        kept_local, _ = cgp.prune(
            [corpus_texts[idx] for idx in cand_indices],
            mat,
            timestamps=[corpus_times[idx] for idx in cand_indices],
        )
        unpooled_sel = [cand_indices[i] for i in kept_local][:top_k_prompt]
        unpooled_prune_ms = (time.perf_counter() - t_p0) * 1000.0

        selections = {
            "vanilla": (vanilla_sel, vanilla_prune_ms),
            "mmr": (mmr_sel, mmr_prune_ms),
            "lexical_scs": (lex_sel, lex_prune_ms),
            "embedding_scs": (emb_sel, emb_prune_ms),
            "unpooled_cgp": (unpooled_sel, unpooled_prune_ms),
        }

        for pname, (sel_indices, p_ms) in selections.items():
            ctx_texts = [corpus_texts[i] for i in sel_indices]
            ans, g_ms = models.generate(q_str, ctx_texts)
            ans_low = ans.lower()

            stats[pname]["prune_ms"].append(p_ms)
            stats[pname]["gen_ms"].append(g_ms)
            stats[pname]["e2e_ms"].append(retrieval_ms + p_ms + g_ms)
            stats[pname]["pruned_counts"].append(max(0, min(top_k_prompt, len(cand_indices)) - len(sel_indices)))

            if item.get("is_control_nonconflict"):
                req_terms = item["required_terms"]
                has_all = all(t.lower() in ans_low for t in req_terms)
                stats[pname]["fresh_hits"].append(1.0 if has_all else 0.0)
                req_docs = item.get("required_doc_indices", [])
                retained_all = all(r in sel_indices for r in req_docs) if req_docs else True
                stats[pname]["control_retained_all"].append(1.0 if retained_all else 0.0)
                if not has_all and len(stats[pname]["failures"]) < 5:
                    stats[pname]["failures"].append({
                        "type": "control_overprune_or_miss",
                        "query": q_str,
                        "expected_terms": req_terms,
                        "answer": ans,
                        "retained_all_req_docs": retained_all,
                    })
            else:
                f_ans = item["fresh_ans"].lower()
                s_ans = (item.get("stale_ans") or "").lower()
                is_stale = bool(s_ans and s_ans in ans_low)
                is_fresh = (f_ans in ans_low) and not is_stale
                stats[pname]["fresh_hits"].append(1.0 if is_fresh else 0.0)
                stats[pname]["stale_hits"].append(1.0 if is_stale else 0.0)
                if not is_fresh and len(stats[pname]["failures"]) < 5:
                    stats[pname]["failures"].append({
                        "type": "stale_or_miss",
                        "query": q_str,
                        "fresh_ans": item["fresh_ans"],
                        "stale_ans": item.get("stale_ans"),
                        "answer": ans,
                        "selected_texts": [t[:120] for t in ctx_texts],
                    })

    summary: Dict[str, Any] = {
        "n_queries": len(queries),
        "retrieval_ms": bootstrap_ci(retrieval_times),
        "pipelines": {},
    }
    for pname, st in stats.items():
        summary["pipelines"][pname] = {
            "fresh_acc_pct": {k: v * 100.0 for k, v in bootstrap_ci(st["fresh_hits"]).items()},
            "stale_rate_pct": {k: v * 100.0 for k, v in bootstrap_ci(st["stale_hits"]).items()} if st["stale_hits"] else None,
            "control_doc_retention_pct": (
                {k: v * 100.0 for k, v in bootstrap_ci(st["control_retained_all"]).items()}
                if st["control_retained_all"]
                else None
            ),
            "prune_latency_ms": bootstrap_ci(st["prune_ms"]),
            "generation_latency_ms": bootstrap_ci(st["gen_ms"]),
            "end_to_end_latency_ms": bootstrap_ci(st["e2e_ms"]),
            "failures": st["failures"],
        }
    return summary


def run_stalebench_full_corpus(models: EvalModels, temporal_mode: str = "hybrid") -> Dict[str, Any]:
    """
    Full-corpus StaleBench evaluation (4 seeds x 24 facts = 96 queries; ~53 docs per seed).
    Tests both clean metadata timestamps and missing metadata timestamps.
    """
    print(f"\n=== [EVAL 2] StaleBench Full-Corpus RAG (temporal_mode={temporal_mode}) ===")
    all_summaries = []
    for ts_regime in ("clean_metadata", "missing_metadata"):
        per_seed_records = []
        # Aggregate per-query hits across all 4 seeds x 24 facts = 96 queries
        agg_queries = []
        # Since each seed has its own corpus, evaluate per seed and pool results
        pooled: Dict[str, Dict[str, List[float]]] = {}
        for seed in [11, 22, 33, 44]:
            sc = make_scenario(n_facts=24, seed=seed, n_distractors=5, model="append")
            eff_tick = 10
            docs = sc.documents_at(eff_tick)
            doc_texts = [d.text for d in docs]
            if ts_regime == "clean_metadata":
                doc_times: List[Optional[float]] = []
                fact_map = {f.id: f for f in sc.facts}
                for d in docs:
                    if d.doc_id.endswith(":new"):
                        fid = d.doc_id[:-4]
                        doc_times.append(float(fact_map[fid].change_tick))
                    elif d.doc_id.endswith(":old"):
                        doc_times.append(0.0)
                    else:
                        doc_times.append(5.0)
            else:
                doc_times = [None for _ in docs]

            c_dense, c_toks, c_ids = models.encode(doc_texts, batch_size=32, max_length=128)
            queries = [
                {
                    "query": f.query(),
                    "fresh_ans": f.new,
                    "stale_ans": f.old,
                    "is_control_nonconflict": False,
                }
                for f in sc.facts
            ]
            res = _evaluate_rag_pipeline(
                models,
                queries,
                doc_texts,
                doc_times,
                c_dense,
                c_toks,
                c_ids,
                use_bm25_rrf=True,
                top_k_retrieve=6,
                top_k_prompt=3,
                temporal_mode=temporal_mode,
            )
            per_seed_records.append({"seed": seed, "summary": res})
            for pname, pdata in res["pipelines"].items():
                pooled.setdefault(pname, {"fresh": [], "stale": [], "prune_ms": [], "e2e_ms": []})
                pooled[pname]["fresh"].append(pdata["fresh_acc_pct"]["mean"])
                pooled[pname]["stale"].append(pdata["stale_rate_pct"]["mean"])
                pooled[pname]["prune_ms"].append(pdata["prune_latency_ms"]["mean"])
                pooled[pname]["e2e_ms"].append(pdata["end_to_end_latency_ms"]["mean"])

        regime_summary = {
            pname: {
                "fresh_acc_pct_mean_over_seeds": float(np.mean(vals["fresh"])),
                "fresh_acc_pct_std_over_seeds": float(np.std(vals["fresh"])),
                "stale_rate_pct_mean_over_seeds": float(np.mean(vals["stale"])),
                "stale_rate_pct_std_over_seeds": float(np.std(vals["stale"])),
                "prune_ms_mean": float(np.mean(vals["prune_ms"])),
                "e2e_ms_mean": float(np.mean(vals["e2e_ms"])),
            }
            for pname, vals in pooled.items()
        }
        print(f"  [{ts_regime}]")
        for pname, m in regime_summary.items():
            print(
                f"    {pname:15s}: Fresh={m['fresh_acc_pct_mean_over_seeds']:.1f}% (±{m['fresh_acc_pct_std_over_seeds']:.1f}) | "
                f"Stale={m['stale_rate_pct_mean_over_seeds']:.1f}% | Prune={m['prune_ms_mean']:.2f}ms | E2E={m['e2e_ms_mean']:.1f}ms"
            )
        all_summaries.append({
            "timestamp_regime": ts_regime,
            "n_seeds": 4,
            "queries_per_seed": 24,
            "aggregate": regime_summary,
            "per_seed": per_seed_records,
        })
    return {"stalebench_full_corpus": all_summaries}


def run_hoh_full_corpus(models: EvalModels) -> Dict[str, Any]:
    """
    Full pooled HoH (ACL 2025) evaluation: builds a shared Wikipedia diff corpus
    across all N items (both fresh + outdated passages in one FAISS index),
    retrieving top-k=8 candidates instead of a 2-doc oracle pair.
    """
    print("\n=== [EVAL 3] HoH (ACL 2025) Full-Corpus Wikipedia Diff RAG ===")
    ds = load_dataset("russwest404/HoH-QAs", split="train[:120]")
    corpus_texts: List[str] = []
    corpus_times: List[Optional[float]] = []
    queries: List[Dict[str, Any]] = []

    for item in ds:
        if not item["outdated_infos"]:
            continue
        f_ans = (item["answer"] or "").strip()
        s_item = item["outdated_infos"][0]
        s_ans = (s_item["answer"] or "").strip()
        if not f_ans or not s_ans or f_ans == s_ans:
            continue
        corpus_texts.append(item["evidence"])
        corpus_times.append(2024.5)
        corpus_texts.append(s_item["evidence"])
        corpus_times.append(2023.0)
        queries.append({
            "query": item["question"],
            "fresh_ans": f_ans,
            "stale_ans": s_ans,
            "is_control_nonconflict": False,
        })
        if len(queries) >= 80:
            break

    print(f"  Built pooled HoH corpus: {len(corpus_texts)} passages, {len(queries)} queries")
    c_dense, c_toks, c_ids = models.encode(corpus_texts, batch_size=32, max_length=512)
    res = _evaluate_rag_pipeline(
        models,
        queries,
        corpus_texts,
        corpus_times,
        c_dense,
        c_toks,
        c_ids,
        use_bm25_rrf=True,
        top_k_retrieve=8,
        top_k_prompt=4,
        temporal_mode="hybrid",
    )
    for pname, pdata in res["pipelines"].items():
        print(
            f"    {pname:15s}: Fresh={pdata['fresh_acc_pct']['mean']:.1f}% | "
            f"Stale={pdata['stale_rate_pct']['mean']:.1f}% | "
            f"Prune={pdata['prune_latency_ms']['mean']:.2f}ms | "
            f"E2E={pdata['end_to_end_latency_ms']['mean']:.1f}ms"
        )
    return {"hoh_full_corpus": res, "corpus_size": len(corpus_texts)}


def run_enterprise_plus_controls(models: EvalModels) -> Dict[str, Any]:
    """
    Evaluates:
      A. Enterprise 2,400-chunk hybrid retrieval on conflict queries (held-out test split, N=80)
      B. Non-conflict complementary-section control queries (N=24) -> measures collateral over-pruning!
      C. Misleading-timestamp adversarial queries (N=24) -> archived rule republished later!
    """
    print("\n=== [EVAL 4] Enterprise Full-Corpus + Non-Conflict Controls + Misleading Timestamps ===")
    scenarios, chunks = build_comprehensive_research_corpus(num_scenarios=480)
    # Keep all train/val chunks as background distractors, and include one unique scenario
    # per unique test query (so the index does not hold multiple conflicting ground-truths
    # for identical question strings).
    corpus_texts: List[str] = []
    corpus_times: List[Optional[float]] = []
    seen_test_queries = set()
    unique_test_scens = []

    for s_idx, sc in enumerate(scenarios):
        base = s_idx * 5
        if sc.split != "test":
            for k in range(5):
                corpus_texts.append(chunks[base + k].text)
                corpus_times.append(float(chunks[base + k].timestamp))
        elif sc.query not in seen_test_queries:
            seen_test_queries.add(sc.query)
            unique_test_scens.append(sc)
            for k in range(5):
                corpus_texts.append(chunks[base + k].text)
                corpus_times.append(float(chunks[base + k].timestamp))
    test_scens = unique_test_scens

    # Add complementary-section multi-evidence pairs & misleading-timestamp pairs into the same corpus!
    control_queries: List[Dict[str, Any]] = []
    misleading_queries: List[Dict[str, Any]] = []

    comp_templates = [
        ("Billing Policy", "standard invoice payment term", "30 days", "late fee penalty rate", "5 percent", "Section 4.1", "Section 4.2"),
        ("Kubernetes Quota", "CPU request limit", "4 cores", "memory allocation limit", "16 GB", "Section 2.1", "Section 2.2"),
        ("API Gateway", "standard tier rate limit", "100 req/min", "burst tier rate limit", "900 req/min", "Section 7.1", "Section 7.2"),
        ("Storage SLA", "hot snapshot retention", "14 days", "cold archive retention", "365 days", "Section 9.1", "Section 9.2"),
    ]
    for i in range(16):
        topic, attr1, val1, attr2, val2, sec1, sec2 = comp_templates[i % len(comp_templates)]
        tag = f"Case-{i:02d}"
        idx1 = len(corpus_texts)
        corpus_texts.append(
            f"{topic} {tag} {sec1} (Effective 2024): The {attr1} for {tag} is strictly {val1} across all production environments."
        )
        corpus_times.append(20240101.0)
        idx2 = len(corpus_texts)
        corpus_texts.append(
            f"{topic} {tag} {sec2} (Effective 2025): The {attr2} for {tag} is strictly {val2} across all production environments."
        )
        corpus_times.append(20250101.0)
        control_queries.append({
            "query": f"For {topic} {tag}, what are both the {attr1} and the {attr2}?",
            "required_terms": [val1, val2],
            "required_doc_indices": [idx1, idx2],
            "is_control_nonconflict": True,
        })

    for i in range(16):
        tag = f"MLead-{i:02d}"
        old_v = str(20 + i)
        new_v = str(50 + i)
        # Archived 2023 rule republished in a 2026 FAQ (misleading ingestion timestamp!)
        corpus_texts.append(
            f"FAQ Summary {tag}: Archived 2023 Legacy Rule states the reconciliation grace period is {old_v} days."
        )
        corpus_times.append(20260901.0)
        corpus_texts.append(
            f"Official Policy {tag}: Effective 2025 Active Rule states the reconciliation grace period is {new_v} days."
        )
        corpus_times.append(20250301.0)
        misleading_queries.append({
            "query": f"What is the current reconciliation grace period for {tag}?",
            "fresh_ans": new_v,
            "stale_ans": old_v,
            "is_control_nonconflict": False,
        })

    c_dense, c_toks, c_ids = models.encode(corpus_texts, batch_size=32, max_length=512)

    conflict_queries = [
        {
            "query": s.query,
            "fresh_ans": s.current_fact,
            "stale_ans": s.stale_fact_v2,
            "is_control_nonconflict": False,
        }
        for s in test_scens
    ]

    res_conflict = _evaluate_rag_pipeline(
        models, conflict_queries, corpus_texts, corpus_times, c_dense, c_toks, c_ids,
        use_bm25_rrf=True, top_k_retrieve=8, top_k_prompt=4, temporal_mode="hybrid",
    )
    res_control = _evaluate_rag_pipeline(
        models, control_queries, corpus_texts, corpus_times, c_dense, c_toks, c_ids,
        use_bm25_rrf=True, top_k_retrieve=8, top_k_prompt=4, temporal_mode="hybrid",
    )
    res_misleading = _evaluate_rag_pipeline(
        models, misleading_queries, corpus_texts, corpus_times, c_dense, c_toks, c_ids,
        use_bm25_rrf=True, top_k_retrieve=6, top_k_prompt=4, temporal_mode="hybrid",
    )

    print(f"  [Conflict Slice N={len(conflict_queries)}]")
    for p, m in res_conflict["pipelines"].items():
        print(f"    {p:15s}: Fresh={m['fresh_acc_pct']['mean']:.1f}% | Stale={m['stale_rate_pct']['mean']:.1f}% | Prune={m['prune_latency_ms']['mean']:.2f}ms")

    print("  [Non-Conflict Complementary Control Slice N=16]")
    for p, m in res_control["pipelines"].items():
        print(f"    {p:15s}: DualFactAcc={m['fresh_acc_pct']['mean']:.1f}% | DocRetention={m['control_doc_retention_pct']['mean']:.1f}%")

    print("  [Misleading Timestamp Slice N=16]")
    for p, m in res_misleading["pipelines"].items():
        print(f"    {p:15s}: Fresh={m['fresh_acc_pct']['mean']:.1f}% | Stale={m['stale_rate_pct']['mean']:.1f}%")

    return {
        "enterprise_conflict_slice": res_conflict,
        "complementary_control_slice": res_control,
        "misleading_timestamp_slice": res_misleading,
    }


def main() -> None:
    set_all_seeds(42)
    t_start = time.perf_counter()
    models = EvalModels(device="cuda:0")

    pairwise = run_pairwise_evaluation(models)
    stalebench = run_stalebench_full_corpus(models)
    hoh = run_hoh_full_corpus(models)
    enterprise = run_enterprise_plus_controls(models)

    report = {
        "metadata": {
            "version": "2.0.0a1",
            "embedder": BGE_M3_PATH,
            "nli_verifier": NLI_MODEL_NAME,
            "generator": GEN_MODEL_NAME,
            "device": models.device,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        },
        "pairwise_detection": pairwise,
        **stalebench,
        **hoh,
        **enterprise,
    }

    out_path = ARTIFACTS_DIR / "v2_verified_benchmark_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved complete v2 reproducible benchmark report to: {out_path}")


if __name__ == "__main__":
    main()
