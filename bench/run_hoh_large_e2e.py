#!/usr/bin/env python3
"""
Large-Scale Naturalistic End-to-End RAG Benchmark on Full HoH (ACL 2025).

Builds a 10,000+ passage real Wikipedia revision index using authentic
`last_modified_time` metadata from `russwest404/HoH-QAs` and evaluates:
  - Slice 1: Single-Update Wikipedia Collisions (N=100)
  - Slice 2: Multi-Version Revision Chains (>=2 distinct stale versions, N=70)
  - Slice 3: Non-Conflict Control Queries (fresh-only, zero stale versions, N=70)

Compares 8 post-retrieval pipelines on Qwen2.5-1.5B-Instruct and 6 pipelines on
the 14B giant generator (qwen2.5:14b via Ollama), reporting separate retrieval,
pruning, and generation latencies, 95% bootstrap CIs, and non-conflict retention.

Saves raw outputs to `artifacts/v2_hoh_10k_e2e_results.json`.
"""

import json
import math
import random
import re
import subprocess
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
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scs_pruner import (
    CollisionGraphPruner,
    EmbeddingSCSPruner,
    LexicalSCSPruner,
    UnpooledTokenSCSDetector,
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

BGE_M3_PATH = "/run/media/soham/D Drive/models/05_Multimodal_Audio_Video_RAG/BAAI-bge-m3"
BGE_RERANKER_PATH = "/run/media/soham/D Drive/models/05_Multimodal_Audio_Video_RAG/BAAI-bge-reranker-v2-m3"
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
GEN_15B_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def unload_ollama_models() -> None:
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


def parse_hoh_timestamp(val: Any) -> Optional[float]:
    if val is None:
        return None
    digits = re.sub(r"[^0-9]", "", str(val))
    if len(digits) >= 8:
        return float(digits[:8])
    return None


def normalize_ans(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def answer_match(pred: str, target: str) -> bool:
    pn = normalize_ans(pred)
    tn = normalize_ans(target)
    if not tn:
        return False
    if tn in pn:
        return True
    t_toks = set(tn.split())
    p_toks = set(pn.split())
    if len(t_toks) >= 3:
        overlap = len(t_toks & p_toks) / len(t_toks)
        return overlap >= 0.75
    return False


def bootstrap_ci(values: List[float], n_boot: int = 1000, seed: int = 42) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "std": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "ci95_low": float(low),
        "ci95_high": float(high),
    }


def build_10k_hoh_corpus(
    n_single: int = 100,
    n_multi: int = 70,
    n_control: int = 70,
    min_total_passages: int = 10000,
    seed: int = 42,
) -> Tuple[List[str], List[Optional[float]], List[Dict[str, Any]]]:
    ds = load_dataset("russwest404/HoH-QAs", split="train", download_mode="reuse_dataset_if_exists")
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    corpus_texts: List[str] = []
    corpus_times: List[Optional[float]] = []
    queries: List[Dict[str, Any]] = []
    used_doc_ids = set()

    def _doc_key(row: Dict[str, Any]) -> str:
        doc = row.get("document")
        if isinstance(doc, dict) and doc.get("id"):
            return str(doc["id"])
        return row["question"][:60]

    # 1. Multi-version chains (>=2 distinct stale answers)
    multi_cnt = 0
    single_cnt = 0
    ctrl_cnt = 0

    for idx in indices:
        row = ds[idx]
        dkey = _doc_key(row)
        if dkey in used_doc_ids:
            continue
        q = (row["question"] or "").strip()
        f_ans = (row["answer"] or "").strip()
        f_ev = (row["evidence"] or "").strip()
        f_ts = parse_hoh_timestamp(row["last_modified_time"])
        out_list = row.get("outdated_infos") or []
        if not q or not f_ans or not f_ev or f_ts is None or not out_list:
            continue

        distinct_stale = []
        seen_ev = {f_ev}
        for o in out_list:
            o_ans = (o.get("answer") or "").strip()
            o_ev = (o.get("evidence") or "").strip()
            o_ts = parse_hoh_timestamp(o.get("last_modified_time"))
            if o_ans and o_ev and o_ts is not None and o_ev not in seen_ev and normalize_ans(o_ans) != normalize_ans(f_ans) and o_ts < f_ts:
                seen_ev.add(o_ev)
                distinct_stale.append((o_ans, o_ev, o_ts))

        if multi_cnt < n_multi and len(distinct_stale) >= 2:
            used_doc_ids.add(dkey)
            f_idx = len(corpus_texts)
            corpus_texts.append(f_ev)
            corpus_times.append(f_ts)
            for _, o_ev, o_ts in distinct_stale:
                corpus_texts.append(o_ev)
                corpus_times.append(o_ts)
            queries.append({
                "slice": "multi_version_chain",
                "query": q,
                "fresh_ans": f_ans,
                "stale_answers": [x[0] for x in distinct_stale],
                "fresh_doc_idx": f_idx,
                "is_control": False,
            })
            multi_cnt += 1
        elif single_cnt < n_single and len(distinct_stale) >= 1:
            used_doc_ids.add(dkey)
            f_idx = len(corpus_texts)
            corpus_texts.append(f_ev)
            corpus_times.append(f_ts)
            o_ans, o_ev, o_ts = distinct_stale[0]
            corpus_texts.append(o_ev)
            corpus_times.append(o_ts)
            queries.append({
                "slice": "single_update",
                "query": q,
                "fresh_ans": f_ans,
                "stale_answers": [o_ans],
                "fresh_doc_idx": f_idx,
                "is_control": False,
            })
            single_cnt += 1
        elif ctrl_cnt < n_control:
            # Non-conflict control: add ONLY the fresh passage (zero outdated versions!)
            used_doc_ids.add(dkey)
            f_idx = len(corpus_texts)
            corpus_texts.append(f_ev)
            corpus_times.append(f_ts)
            queries.append({
                "slice": "non_conflict_control",
                "query": q,
                "fresh_ans": f_ans,
                "stale_answers": [],
                "fresh_doc_idx": f_idx,
                "is_control": True,
            })
            ctrl_cnt += 1

        if multi_cnt >= n_multi and single_cnt >= n_single and ctrl_cnt >= n_control:
            break

    # Pad up to min_total_passages with distinct non-evaluated Wikipedia passages as real distractors
    for idx in indices:
        if len(corpus_texts) >= min_total_passages:
            break
        row = ds[idx]
        dkey = _doc_key(row)
        if dkey in used_doc_ids:
            continue
        used_doc_ids.add(dkey)
        f_ev = (row["evidence"] or "").strip()
        f_ts = parse_hoh_timestamp(row["last_modified_time"])
        if f_ev and f_ts is not None:
            corpus_texts.append(f_ev)
            corpus_times.append(f_ts)

    print(
        f"[Corpus] Built {len(corpus_texts)} real Wikipedia passages | "
        f"Queries: single={single_cnt}, multi_chain={multi_cnt}, control={ctrl_cnt}"
    )
    return corpus_texts, corpus_times, queries


@torch.no_grad()
def encode_dense_and_ids(texts: List[str], device: str = "cuda:0", batch_size: int = 64, max_length: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    tok = AutoTokenizer.from_pretrained(BGE_M3_PATH)
    mod = AutoModel.from_pretrained(BGE_M3_PATH).to(device).eval()
    all_dense, all_ids = [], []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tok(batch, padding="max_length", truncation=True, max_length=max_length, return_tensors="pt").to(device)
        out = mod(**enc)
        mask = enc.attention_mask
        sum_emb = torch.sum(out.last_hidden_state * mask.unsqueeze(-1), dim=1)
        dense = F.normalize(sum_emb / mask.sum(dim=1, keepdim=True).clamp(min=1e-9), p=2, dim=-1)
        all_dense.append(dense.cpu())
        all_ids.append(enc.input_ids.cpu())
    del mod
    torch.cuda.empty_cache()
    return torch.cat(all_dense, dim=0), torch.cat(all_ids, dim=0)


@torch.no_grad()
def encode_unpooled_subset(texts: List[str], device: str = "cuda:0", batch_size: int = 64, max_length: int = 256) -> List[torch.Tensor]:
    tok = AutoTokenizer.from_pretrained(BGE_M3_PATH)
    mod = AutoModel.from_pretrained(BGE_M3_PATH).to(device).eval()
    tok_states: List[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        out = mod(**enc)
        for b in range(len(batch)):
            vlen = int(enc.attention_mask[b].sum().item())
            s_i, e_i = 1, max(2, vlen - 1)
            tok_states.append(F.normalize(out.last_hidden_state[b, s_i:e_i, :], p=2, dim=-1).cpu())
    del mod
    torch.cuda.empty_cache()
    return tok_states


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


def time_decay_select(cand_indices: List[int], cand_scores: List[float], corpus_times: List[Optional[float]], k: int, decay_rate: float = 0.08) -> List[int]:
    valid_t = [corpus_times[i] for i in cand_indices if corpus_times[i] is not None]
    if not valid_t:
        return cand_indices[:k]
    t_max, t_min = max(valid_t), min(valid_t)
    span = max(1e-6, t_max - t_min)
    rescored = []
    for idx, sc in zip(cand_indices, cand_scores):
        ts = corpus_times[idx]
        norm_age = ((t_max - ts) / span) * 10.0 if ts is not None else 5.0
        rescored.append((sc * math.exp(-decay_rate * norm_age), idx))
    rescored.sort(reverse=True)
    return [idx for _, idx in rescored[:k]]


def similarity_dedup_select(doc_vecs: torch.Tensor, cand_indices: List[int], k: int, sim_threshold: float = 0.85) -> List[int]:
    kept: List[int] = []
    for idx in cand_indices:
        if not any(float(torch.dot(doc_vecs[idx], doc_vecs[prev]).item()) >= sim_threshold for prev in kept):
            kept.append(idx)
        if len(kept) >= k:
            break
    return kept


def precompute_pipeline_selections(
    corpus_texts: List[str],
    corpus_times: List[Optional[float]],
    queries: List[Dict[str, Any]],
    device: str = "cuda:0",
    top_k_retrieve: int = 8,
    top_k_prompt: int = 4,
) -> Tuple[List[Dict[str, Any]], float]:
    print("[Encode] Encoding 10k+ passage corpus with BGE-M3...")
    t0 = time.perf_counter()
    c_dense, c_ids = encode_dense_and_ids(corpus_texts, device=device)
    q_dense, _ = encode_dense_and_ids([q["query"] for q in queries], device=device, max_length=128)
    encode_sec = time.perf_counter() - t0

    print("[Retrieve] Building FAISS IndexFlatIP + BM25Okapi over 10k+ passages...")
    faiss_index = faiss.IndexFlatIP(c_dense.shape[1])
    faiss_index.add(c_dense.numpy().astype(np.float32))
    bm25 = BM25Okapi([t.lower().split() for t in corpus_texts])

    retrieved_per_q: List[Tuple[List[int], List[float], float]] = []
    needed_doc_ids = set()
    for qi, q in enumerate(queries):
        t_r0 = time.perf_counter()
        _, d_ids = faiss_index.search(q_dense[qi].numpy().reshape(1, -1).astype(np.float32), top_k_retrieve * 2)
        dense_ranked = [int(i) for i in d_ids[0] if i >= 0]
        sparse_ranked = np.argsort(bm25.get_scores(q["query"].lower().split()))[::-1][: top_k_retrieve * 2].tolist()
        rrf: Dict[int, float] = {}
        for r, did in enumerate(dense_ranked):
            rrf[did] = rrf.get(did, 0.0) + 1.0 / (60.0 + r + 1.0)
        for r, did in enumerate(sparse_ranked):
            rrf[did] = rrf.get(did, 0.0) + 1.0 / (60.0 + r + 1.0)
        cands = sorted(rrf.keys(), key=lambda d: rrf[d], reverse=True)[:top_k_retrieve]
        ret_ms = (time.perf_counter() - t_r0) * 1000.0
        retrieved_per_q.append((cands, [rrf[d] for d in cands], ret_ms))
        needed_doc_ids.update(cands)

    # Encode unpooled token states only for retrieved candidates (~1.5k unique docs)
    needed_list = sorted(needed_doc_ids)
    print(f"[Encode] Computing unpooled token states for {len(needed_list)} unique retrieved passages...")
    tok_subset = encode_unpooled_subset([corpus_texts[i] for i in needed_list], device=device)
    tok_map = {doc_id: tok_subset[k] for k, doc_id in enumerate(needed_list)}
    q_tok_list = encode_unpooled_subset([q["query"] for q in queries], device=device, max_length=128)

    # Load NLI and Reranker
    nli_tok = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
    nli_mod = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME).to(device).eval()
    id2lbl = {int(k): v.lower() for k, v in nli_mod.config.id2label.items()}
    contra_idx = next(idx for idx, lbl in id2lbl.items() if "contradict" in lbl)

    rr_tok = AutoTokenizer.from_pretrained(BGE_RERANKER_PATH)
    rr_mod = AutoModelForSequenceClassification.from_pretrained(BGE_RERANKER_PATH).to(device).eval()

    @torch.no_grad()
    def nli_fn(ta: str, tb: str) -> float:
        enc = nli_tok([[ta, tb]], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        probs = torch.softmax(nli_mod(**enc).logits[0], dim=-1)
        return float(probs[contra_idx].item())

    lexical = LexicalSCSPruner(tau_collision=0.55, temporal_mode="hybrid")
    emb_pruner = EmbeddingSCSPruner(tau_collision=0.75, min_cosine=0.80, device=device)
    det_unpooled = UnpooledTokenSCSDetector(mode="pure_neural", gamma_frame=0.82, beta_frame=20.0, nli_contradiction_fn=nli_fn)
    cgp = CollisionGraphPruner(tau_collision=0.45, temporal_mode="hybrid")

    records: List[Dict[str, Any]] = []
    for qi, q in enumerate(queries):
        cands, cscores, ret_ms = retrieved_per_q[qi]
        qd = q_dense[qi]
        qt = q_tok_list[qi]

        sels: Dict[str, List[int]] = {}
        lats: Dict[str, float] = {}

        sels["vanilla"] = cands[:top_k_prompt]
        lats["vanilla"] = 0.0

        t0 = time.perf_counter()
        sels["mmr"] = mmr_select(qd, c_dense, cands, k=top_k_prompt)
        lats["mmr"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        sels["time_decay"] = time_decay_select(cands, cscores, corpus_times, k=top_k_prompt)
        lats["time_decay"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        sels["similarity_dedup"] = similarity_dedup_select(c_dense, cands, k=top_k_prompt)
        lats["similarity_dedup"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        enc = rr_tok([[q["query"], corpus_texts[idx]] for idx in cands], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        with torch.no_grad():
            rr_logits = rr_mod(**enc).logits.squeeze(-1).tolist()
        if isinstance(rr_logits, float):
            rr_logits = [rr_logits]
        sels["bge_reranker"] = [idx for _, idx in sorted(zip(rr_logits, cands), reverse=True)][:top_k_prompt]
        lats["bge_reranker"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        lex_docs = [{"idx": idx, "text": corpus_texts[idx], "timestamp": corpus_times[idx]} for idx in cands]
        sels["lexical_scs"] = [d["idx"] for d in lexical.prune(lex_docs, query=q["query"])][:top_k_prompt]
        lats["lexical_scs"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        ts_vals = [float("nan") if corpus_times[idx] is None else float(corpus_times[idx]) for idx in cands]
        km, _ = emb_pruner(c_dense[cands].to(device), c_ids[cands].to(device), torch.tensor(ts_vals, dtype=torch.float32, device=device))
        sels["embedding_scs"] = [cands[i] for i in range(len(cands)) if km[i].item()][:top_k_prompt]
        lats["embedding_scs"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        k_len = len(cands)
        mat = [[0.0] * k_len for _ in range(k_len)]
        for i in range(k_len):
            for j in range(i + 1, k_len):
                ci, cj = cands[i], cands[j]
                mat[i][j] = mat[j][i] = det_unpooled.score_pair(
                    c_dense[ci], c_dense[cj], tok_map[ci], tok_map[cj],
                    corpus_texts[ci], corpus_texts[cj], q_toks=qt,
                ).scs_score
        kept_local, _ = cgp.prune([corpus_texts[idx] for idx in cands], mat, timestamps=[corpus_times[idx] for idx in cands])
        sels["unpooled_nli_cgp"] = [cands[i] for i in kept_local][:top_k_prompt]
        lats["unpooled_nli_cgp"] = (time.perf_counter() - t0) * 1000.0

        records.append({
            "query_meta": q,
            "cand_indices": cands,
            "retrieval_ms": ret_ms,
            "contexts": {k: [corpus_texts[i] for i in idxs] for k, idxs in sels.items()},
            "selected_indices": sels,
            "prune_ms": lats,
        })

    del nli_mod, rr_mod
    torch.cuda.empty_cache()
    return records, encode_sec


def eval_generator(records: List[Dict[str, Any]], gen_fn, algos: List[str], label: str) -> Dict[str, Any]:
    print(f"\n=== [Evaluating Generator: {label} across N={len(records)} queries] ===")
    slices = ["single_update", "multi_version_chain", "non_conflict_control"]
    out: Dict[str, Any] = {}

    for sl in slices:
        sl_recs = [r for r in records if r["query_meta"]["slice"] == sl]
        if not sl_recs:
            continue
        sl_res: Dict[str, Any] = {}
        for algo in algos:
            fresh_hits, stale_hits, ret_hits, p_lats, g_lats, e2e_lats = [], [], [], [], [], []
            for rec in sl_recs:
                qm = rec["query_meta"]
                ctxs = rec["contexts"][algo]
                ans, gms = gen_fn(qm["query"], ctxs)

                p_lats.append(rec["prune_ms"][algo])
                g_lats.append(gms)
                e2e_lats.append(rec["retrieval_ms"] + rec["prune_ms"][algo] + gms)

                if qm["is_control"]:
                    is_fresh = answer_match(ans, qm["fresh_ans"])
                    fresh_hits.append(1.0 if is_fresh else 0.0)
                    # Did we retain the fresh doc if retriever found it?
                    if qm["fresh_doc_idx"] in rec["cand_indices"]:
                        ret_hits.append(1.0 if qm["fresh_doc_idx"] in rec["selected_indices"][algo] else 0.0)
                else:
                    is_stale = any(answer_match(ans, sa) for sa in qm["stale_answers"])
                    is_fresh = answer_match(ans, qm["fresh_ans"]) and not is_stale
                    fresh_hits.append(1.0 if is_fresh else 0.0)
                    stale_hits.append(1.0 if is_stale else 0.0)

            entry = {
                "n": len(sl_recs),
                "fresh_acc_pct": {k: round(v * 100.0, 2) for k, v in bootstrap_ci(fresh_hits).items()},
                "prune_ms": round(float(np.mean(p_lats)), 2),
                "gen_ms": round(float(np.mean(g_lats)), 1),
                "e2e_ms": round(float(np.mean(e2e_lats)), 1),
            }
            if stale_hits:
                entry["stale_rate_pct"] = {k: round(v * 100.0, 2) for k, v in bootstrap_ci(stale_hits).items()}
            if ret_hits:
                entry["fresh_doc_retention_pct"] = round(float(np.mean(ret_hits) * 100.0), 2)
            sl_res[algo] = entry

        out[sl] = sl_res
        print(f"  [{sl} N={len(sl_recs)}]")
        for a, v in sl_res.items():
            extra = f"Stale={v['stale_rate_pct']['mean']:.1f}%" if "stale_rate_pct" in v else f"DocRet={v.get('fresh_doc_retention_pct', 0):.1f}%"
            print(f"    {a:18s}: Fresh={v['fresh_acc_pct']['mean']:.1f}% | {extra} | Prune={v['prune_ms']:.2f}ms")
    return out


def ollama_chat(model_name: str, query: str, ctxs: List[str]) -> Tuple[str, float]:
    ctx_str = "\n".join(f"- {c}" for c in ctxs)
    prompt = (
        "Answer the question concisely using ONLY the provided context. "
        "Include the exact answer.\n\n"
        f"Context:\n{ctx_str}\n\nQuestion: {query}\nAnswer:"
    )
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps({
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "keep_alive": "3m",
            "options": {"temperature": 0.0, "num_predict": 48},
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return (data.get("message", {}).get("content") or "").strip(), (time.perf_counter() - t0) * 1000.0


def main() -> None:
    set_seed(42)
    t_start = time.perf_counter()
    unload_ollama_models()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    corpus_texts, corpus_times, queries = build_10k_hoh_corpus(
        n_single=100, n_multi=70, n_control=70, min_total_passages=10000, seed=42
    )
    records, encode_sec = precompute_pipeline_selections(corpus_texts, corpus_times, queries, device=device)

    all_algos = [
        "vanilla", "mmr", "time_decay", "similarity_dedup", "bge_reranker",
        "lexical_scs", "embedding_scs", "unpooled_nli_cgp",
    ]

    # 1. Evaluate Qwen2.5-1.5B-Instruct on ALL 240 queries x 8 algos
    tok_15 = AutoTokenizer.from_pretrained(GEN_15B_ID)
    mod_15 = AutoModelForCausalLM.from_pretrained(GEN_15B_ID, dtype=torch.bfloat16).to(device).eval()

    @torch.no_grad()
    def gen_15b(query: str, ctxs: List[str]) -> Tuple[str, float]:
        t0 = time.perf_counter()
        ctx_str = "\n".join(f"- {c}" for c in ctxs)
        prompt = (
            "<|im_start|>system\nAnswer concisely using ONLY the provided context.<|im_end|>\n"
            f"<|im_start|>user\nContext:\n{ctx_str}\n\nQuestion: {query}\nAnswer:<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        enc = tok_15(prompt, return_tensors="pt", truncation=True, max_length=1536).to(device)
        out = mod_15.generate(**enc, max_new_tokens=36, do_sample=False, pad_token_id=tok_15.eos_token_id)
        ans = tok_15.decode(out[0][enc.input_ids.shape[1] :], skip_special_tokens=True).strip()
        return ans, (time.perf_counter() - t0) * 1000.0

    res_15b = eval_generator(records, gen_15b, all_algos, GEN_15B_ID)
    del mod_15
    torch.cuda.empty_cache()

    # 2. Evaluate qwen2.5:14b (14B Giant) on representative 120-query subset (50 single, 35 multi, 35 control)
    sub_records = (
        [r for r in records if r["query_meta"]["slice"] == "single_update"][:50]
        + [r for r in records if r["query_meta"]["slice"] == "multi_version_chain"][:35]
        + [r for r in records if r["query_meta"]["slice"] == "non_conflict_control"][:35]
    )
    giant_algos = ["vanilla", "mmr", "time_decay", "lexical_scs", "embedding_scs", "unpooled_nli_cgp"]
    ollama_chat("qwen2.5:14b", "Say OK.", ["OK"])
    res_14b = eval_generator(
        sub_records,
        lambda q, c: ollama_chat("qwen2.5:14b", q, c),
        giant_algos,
        "qwen2.5:14b",
    )
    unload_ollama_models()

    report = {
        "metadata": {
            "dataset": "russwest404/HoH-QAs",
            "corpus_passages": len(corpus_texts),
            "n_queries_total": len(queries),
            "timestamp_source": "authentic last_modified_time (YYYYMMDD)",
            "embedder": BGE_M3_PATH,
            "encode_corpus_seconds": round(encode_sec, 2),
            "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        },
        "qwen2_5_1_5b_all_8_algos": res_15b,
        "qwen2_5_14b_giant_6_algos": res_14b,
    }
    out_path = ARTIFACTS_DIR / "v2_hoh_10k_e2e_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved 10k-passage HoH E2E benchmark to: {out_path}")


if __name__ == "__main__":
    main()
