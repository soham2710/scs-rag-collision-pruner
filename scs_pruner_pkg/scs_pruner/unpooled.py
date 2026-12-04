"""
Unpooled Token-State SCS* Detector and Collision Graph Pruning (CGP).

This is the research architecture corresponding to the paper's unpooled-state method:
  SCS*(d_i, d_j | q) = Phi_tie(d_i, d_j | q) * Phi_frame(v_i, v_j) * Psi_span(H_i, H_j | H_q)

Key design fixes over v1.0:
1. Top-m divergent-token pooling (instead of averaging over all L tokens) avoids
   re-introducing O(1/L) dilution on long chunks.
2. Explicit mode separation:
   - mode="pure_neural": 100% regex-free unpooled MaxSim divergence + orthogonal residual
     (+ optional NLI contradiction probability when an NLI verifier is attached).
   - mode="hybrid_canonical": adds domain-agnostic LocaleNeutralFactExtractor
     (unit-equivalence and polarity normalization) without any domain-specific regexes.
3. CollisionGraphPruner (CGP) resolves connected conflict chains with Tier-1 metadata
   timestamps + Tier-2 zero-metadata cues, and safely keeps ambiguous pairs rather than
   deleting evidence blindly.
"""

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .normalizer import LocaleNeutralFactExtractor, resolve_newer_index

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@dataclass
class PairScoreBreakdown:
    phi_tie: float
    phi_frame: float
    psi_span: float
    token_divergence: float
    residual_norm: float
    fact_divergence: float
    nli_contradiction: Optional[float]
    scs_score: float


class UnpooledTokenSCSDetector:
    """
    Zero-label stale collision detector operating on pooled document vectors (v_i)
    and unpooled token hidden states (H_i in R^{L_i x D}).
    """

    def __init__(
        self,
        mode: str = "hybrid_canonical",
        gamma_frame: float = 0.74,
        beta_frame: float = 18.0,
        tau_tie: float = 0.25,
        use_phi_tie: bool = False,
        top_p_salient: int = 12,
        top_m_divergent: int = 3,
        nli_contradiction_fn: Optional[Callable[[str, str], float]] = None,
        nli_gate_phi_frame: float = 0.25,
        protect_distinct_sections: bool = True,
        protect_distinct_entities: bool = True,
    ):
        if mode not in ("pure_neural", "hybrid_canonical"):
            raise ValueError(f"Unsupported mode: {mode}")
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for UnpooledTokenSCSDetector.")
        self.mode = mode
        self.gamma_frame = gamma_frame
        self.beta_frame = beta_frame
        self.tau_tie = tau_tie
        self.use_phi_tie = use_phi_tie
        self.top_p_salient = top_p_salient
        self.top_m_divergent = top_m_divergent
        self.nli_contradiction_fn = nli_contradiction_fn
        self.nli_gate_phi_frame = nli_gate_phi_frame
        self.protect_distinct_sections = protect_distinct_sections
        self.protect_distinct_entities = protect_distinct_entities

    def compute_phi_frame(self, v_i: "torch.Tensor", v_j: "torch.Tensor") -> float:
        cos_sim = float(torch.dot(v_i, v_j).item())
        exponent = max(-30.0, min(30.0, -self.beta_frame * (cos_sim - self.gamma_frame)))
        return 1.0 / (1.0 + math.exp(exponent))

    def compute_phi_tie(
        self,
        score_i: Optional[float],
        score_j: Optional[float],
        sigma_q: Optional[float],
    ) -> float:
        if not self.use_phi_tie or score_i is None or score_j is None:
            return 1.0
        denom = self.tau_tie * max(sigma_q or 0.1, 1e-4)
        return math.exp(-abs(score_i - score_j) / denom)

    def _top_m_unpooled_divergence(
        self,
        h_i: "torch.Tensor",
        h_j: "torch.Tensor",
        q_toks: Optional["torch.Tensor"] = None,
    ) -> float:
        """
        Compute O(1) length-invariant unpooled MaxSim divergence over the most
        query-salient (and overall most divergent) tokens.
        """
        if h_i.numel() == 0 or h_j.numel() == 0:
            return 0.0

        # Ensure unit-normalized rows
        h_i_n = F.normalize(h_i, p=2, dim=-1)
        h_j_n = F.normalize(h_j, p=2, dim=-1)

        if q_toks is not None and q_toks.numel() > 0:
            q_n = F.normalize(q_toks, p=2, dim=-1)
            sal_i = torch.matmul(q_n, h_i_n.T).max(dim=0).values
            sal_j = torch.matmul(q_n, h_j_n.T).max(dim=0).values
            p_i = min(self.top_p_salient, h_i_n.size(0))
            p_j = min(self.top_p_salient, h_j_n.size(0))
            span_i = h_i_n[torch.topk(sal_i, k=p_i).indices]
            span_j = h_j_n[torch.topk(sal_j, k=p_j).indices]
        else:
            span_i = h_i_n
            span_j = h_j_n

        # Compare salient tokens of each document against ALL tokens of the other doc
        # so an unpooled match anywhere in the counterpart is still credited.
        sim_i_to_all_j = torch.matmul(span_i, h_j_n.T).max(dim=1).values
        sim_j_to_all_i = torch.matmul(span_j, h_i_n.T).max(dim=1).values

        div_i = torch.clamp(1.0 - sim_i_to_all_j, min=0.0)
        div_j = torch.clamp(1.0 - sim_j_to_all_i, min=0.0)

        m_i = min(self.top_m_divergent, div_i.numel())
        m_j = min(self.top_m_divergent, div_j.numel())
        top_div_i = torch.topk(div_i, k=m_i).values.mean().item()
        top_div_j = torch.topk(div_j, k=m_j).values.mean().item()
        return 0.5 * (top_div_i + top_div_j)

    def score_pair(
        self,
        v_i: "torch.Tensor",
        v_j: "torch.Tensor",
        h_i: "torch.Tensor",
        h_j: "torch.Tensor",
        text_i: str = "",
        text_j: str = "",
        q_toks: Optional["torch.Tensor"] = None,
        score_i: Optional[float] = None,
        score_j: Optional[float] = None,
        sigma_q: Optional[float] = None,
    ) -> PairScoreBreakdown:
        v_i_n = F.normalize(v_i.float(), p=2, dim=-1)
        v_j_n = F.normalize(v_j.float(), p=2, dim=-1)

        phi_frame = self.compute_phi_frame(v_i_n, v_j_n)
        phi_tie = self.compute_phi_tie(score_i, score_j, sigma_q)

        # Protect distinct structural sections (e.g. Section 8.1 vs Section 8.2)
        if self.protect_distinct_sections and text_i and text_j:
            sec_i = LocaleNeutralFactExtractor.extract_section_ids(text_i)
            sec_j = LocaleNeutralFactExtractor.extract_section_ids(text_j)
            if sec_i and sec_j and sec_i.isdisjoint(sec_j):
                return PairScoreBreakdown(
                    phi_tie=phi_tie,
                    phi_frame=phi_frame,
                    psi_span=0.0,
                    token_divergence=0.0,
                    residual_norm=0.0,
                    fact_divergence=0.0,
                    nli_contradiction=None,
                    scs_score=0.0,
                )

        # Protect passages about completely disjoint named entities (e.g. two different people/places)
        if self.protect_distinct_entities and text_i and text_j:
            if LocaleNeutralFactExtractor.has_disjoint_entities(text_i, text_j):
                return PairScoreBreakdown(
                    phi_tie=phi_tie,
                    phi_frame=phi_frame,
                    psi_span=0.0,
                    token_divergence=0.0,
                    residual_norm=0.0,
                    fact_divergence=0.0,
                    nli_contradiction=None,
                    scs_score=0.0,
                )

        if phi_frame < 0.05:
            return PairScoreBreakdown(
                phi_tie=phi_tie,
                phi_frame=phi_frame,
                psi_span=0.0,
                token_divergence=0.0,
                residual_norm=0.0,
                fact_divergence=0.0,
                nli_contradiction=None,
                scs_score=0.0,
            )

        tok_div = self._top_m_unpooled_divergence(h_i.float(), h_j.float(), q_toks=q_toks)
        residual = v_j_n - torch.dot(v_j_n, v_i_n) * v_i_n
        res_norm = float(torch.norm(residual, p=2).item())

        fact_div = 0.0
        both_had_facts = False
        if self.mode == "hybrid_canonical" and text_i and text_j:
            fact_div, both_had_facts = LocaleNeutralFactExtractor.fact_divergence(text_i, text_j)

        nli_prob: Optional[float] = None
        if self.nli_contradiction_fn is not None and phi_frame >= self.nli_gate_phi_frame and text_i and text_j:
            nli_prob = float(self.nli_contradiction_fn(text_i, text_j))

        if self.mode == "pure_neural":
            if nli_prob is not None:
                psi_span = nli_prob
            else:
                psi_span = min(1.0, 2.2 * tok_div + 0.35 * res_norm)
        else:
            # hybrid_canonical: fuse domain-agnostic canonical fact divergence and optional NLI
            if both_had_facts and fact_div == 0.0:
                # Only veto NLI if NLI isn't detecting a non-numeric entity/polarity contradiction
                if nli_prob is not None and nli_prob > 0.85:
                    psi_span = 0.65 * nli_prob
                else:
                    psi_span = 0.05
            elif nli_prob is not None:
                psi_span = min(1.0, 0.25 * fact_div + 0.75 * nli_prob) if both_had_facts else nli_prob
            elif both_had_facts:
                psi_span = min(1.0, 0.70 * fact_div + 0.30 * min(1.0, tok_div + 0.25 * res_norm))
            else:
                psi_span = min(1.0, 1.5 * tok_div + 0.25 * res_norm)

        scs_score = float(max(0.0, min(1.0, phi_tie * phi_frame * psi_span)))
        return PairScoreBreakdown(
            phi_tie=phi_tie,
            phi_frame=phi_frame,
            psi_span=psi_span,
            token_divergence=tok_div,
            residual_norm=res_norm,
            fact_divergence=fact_div,
            nli_contradiction=nli_prob,
            scs_score=scs_score,
        )


class CollisionGraphPruner:
    """
    Collision Graph Pruning (CGP) over candidate document indices.

    Builds edges where scs_matrix[i, j] >= tau_col and resolves each conflict pair/chain
    via Tier-1 metadata authority and Tier-2 zero-metadata cues, keeping both when
    temporal ordering is unknown or tied.
    """

    def __init__(
        self,
        tau_collision: float = 0.30,
        temporal_mode: str = "hybrid",
    ):
        self.tau_collision = tau_collision
        self.temporal_mode = temporal_mode

    def prune(
        self,
        texts: Sequence[str],
        scs_matrix: List[List[float]],
        timestamps: Optional[Sequence[Optional[float]]] = None,
    ) -> Tuple[List[int], List[Tuple[int, int, float]]]:
        """
        Return (kept_indices, pruned_edges) where pruned_edges holds
        (kept_idx, pruned_idx, score).
        """
        n = len(texts)
        if n <= 1:
            return list(range(n)), []

        ts_list = list(timestamps) if timestamps is not None else [None] * n
        pruned = set()
        pruned_edges: List[Tuple[int, int, float]] = []

        # Process strongest collisions first so high-confidence fresh versions prune stale chains cleanly
        edges: List[Tuple[float, int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                s = float(scs_matrix[i][j])
                if s >= self.tau_collision:
                    edges.append((s, i, j))
        edges.sort(reverse=True)

        for score, i, j in edges:
            if i in pruned or j in pruned:
                continue
            newer = resolve_newer_index(
                i,
                j,
                texts[i],
                texts[j],
                ts_list[i],
                ts_list[j],
                temporal_mode=self.temporal_mode,
            )
            if newer == i:
                pruned.add(j)
                pruned_edges.append((i, j, score))
            elif newer == j:
                pruned.add(i)
                pruned_edges.append((j, i, score))

        kept = [idx for idx in range(n) if idx not in pruned]
        return kept, pruned_edges
