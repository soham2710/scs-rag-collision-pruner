"""
Core Drop-In SCS Pruner Implementations.

This module intentionally separates distinct pruner implementations:
- LexicalSCSPruner (alias SCSPruner): Zero-dependency CPU lexical + canonical fact pruner.
- EmbeddingSCSPruner (alias PyTorchSCSPruner): Vectorized PyTorch pruner over dense embeddings
  and actual batch token-ID set Jaccard + length parity.
- LangChainSCSCompressor & LlamaIndexSCSPostprocessor: Framework adapters.

For the research unpooled-token-state detector and Collision Graph Pruning (CGP),
see `scs_pruner.unpooled`.
"""

import difflib
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .normalizer import LocaleNeutralFactExtractor, resolve_newer_index

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


_WORD_RE = re.compile(r"\b[a-zA-Z0-9_\-\.]+\b")
_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "to", "for", "with", "on", "at", "by", "from", "as",
    "and", "or", "that", "this", "these", "those", "it", "its", "under",
})


class LexicalSCSPruner:
    """
    Lightweight zero-dependency CPU pruner for near-duplicate stale version collisions.

    Combines:
      1. Content-token Jaccard overlap and sequence similarity (frame overlap).
      2. Structural section/tier guard (avoids pruning complementary sections like
         Section 8.1 vs Section 8.2).
      3. Domain-agnostic factual/unit divergence (distinguishes genuine factual updates
         from benign unit-converted equivalents like "14 days" vs "two weeks").
      4. Safe temporal resolution (metadata timestamps + optional zero-metadata cues;
         keeps both docs when recency is genuinely ambiguous).
    """

    def __init__(
        self,
        tau_collision: float = 0.55,
        jaccard_weight: float = 0.50,
        token_weight: float = 0.50,
        temporal_mode: str = "hybrid",
        deduplicate_equivalents: bool = False,
        protect_distinct_sections: bool = True,
        protect_distinct_entities: bool = True,
        require_factual_divergence: bool = True,
    ):
        self.tau_collision = tau_collision
        self.jaccard_weight = jaccard_weight
        self.token_weight = token_weight
        self.temporal_mode = temporal_mode
        self.deduplicate_equivalents = deduplicate_equivalents
        self.protect_distinct_sections = protect_distinct_sections
        self.protect_distinct_entities = protect_distinct_entities
        self.require_factual_divergence = require_factual_divergence

    def _extract_tokens(self, text: str, drop_stopwords: bool = True) -> Set[str]:
        words = set(_WORD_RE.findall(text.lower()))
        if drop_stopwords:
            words = {w for w in words if w not in _STOPWORDS}
        return words

    def score_pair(
        self,
        doc_a: str,
        doc_b: str,
        query: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Score a document pair for lexical frame overlap and factual collision.
        Returns detailed components so callers can inspect why a pair collided or did not.
        """
        set_a = self._extract_tokens(doc_a)
        set_b = self._extract_tokens(doc_b)
        if not set_a or not set_b:
            return {
                "overlap_score": 0.0,
                "fact_divergence": 0.0,
                "collision_score": 0.0,
                "distinct_sections": False,
                "is_equivalent_duplicate": False,
                "is_collision": False,
            }

        jaccard = len(set_a & set_b) / max(len(set_a | set_b), 1)
        seq_ratio = difflib.SequenceMatcher(None, doc_a.lower(), doc_b.lower()).quick_ratio()
        overlap_score = self.jaccard_weight * jaccard + self.token_weight * seq_ratio

        # Optional mild boost when both documents strongly share query focus tokens
        if query:
            q_toks = self._extract_tokens(query)
            if q_toks:
                q_cov = 0.5 * (
                    len(q_toks & set_a) / len(q_toks) + len(q_toks & set_b) / len(q_toks)
                )
                overlap_score = min(1.0, overlap_score * (0.90 + 0.15 * q_cov))

        sec_a = LocaleNeutralFactExtractor.extract_section_ids(doc_a)
        sec_b = LocaleNeutralFactExtractor.extract_section_ids(doc_b)
        distinct_sections = bool(self.protect_distinct_sections and sec_a and sec_b and sec_a.isdisjoint(sec_b))
        distinct_entities = bool(
            self.protect_distinct_entities and LocaleNeutralFactExtractor.has_disjoint_entities(doc_a, doc_b)
        )

        fact_div, both_had_facts = LocaleNeutralFactExtractor.fact_divergence(doc_a, doc_b)
        is_equiv = (
            not distinct_sections
            and not distinct_entities
            and overlap_score >= self.tau_collision
            and both_had_facts
            and fact_div == 0.0
        )

        if distinct_sections or distinct_entities:
            collision_score = 0.0
        elif self.require_factual_divergence and both_had_facts:
            # Penalize benign equivalents (fact_div == 0) while keeping conflicting updates high
            collision_score = overlap_score * (0.15 + 0.85 * fact_div)
        else:
            collision_score = overlap_score

        return {
            "overlap_score": float(overlap_score),
            "fact_divergence": float(fact_div),
            "collision_score": float(collision_score),
            "distinct_sections": distinct_sections,
            "distinct_entities": distinct_entities,
            "is_equivalent_duplicate": is_equiv,
            "is_collision": collision_score >= self.tau_collision,
        }

    def compute_collision_score(
        self,
        doc_a: str,
        doc_b: str,
        query: Optional[str] = None,
    ) -> float:
        """Compute scalar collision score between two texts."""
        return self.score_pair(doc_a, doc_b, query=query)["collision_score"]

    @staticmethod
    def _parse_ts(val: Any) -> Optional[float]:
        if val is None or val == "":
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            # Support ISO date strings like "2025-04-10"
            digits = re.sub(r"[^0-9]", "", str(val))
            return float(digits[:8]) if len(digits) >= 4 else None

    def prune(
        self,
        docs: List[Dict[str, Any]],
        text_key: str = "text",
        timestamp_key: str = "timestamp",
        query: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Prune collided stale documents while preserving original relative rank
        for surviving documents and avoiding unsafe deletion when recency is unknown.
        """
        n = len(docs)
        if n <= 1:
            return list(docs)

        pruned_indices: Set[int] = set()
        texts = [d.get(text_key, "") for d in docs]
        timestamps = [self._parse_ts(d.get(timestamp_key)) for d in docs]

        for i in range(n):
            if i in pruned_indices:
                continue
            for j in range(i + 1, n):
                if j in pruned_indices:
                    continue
                res = self.score_pair(texts[i], texts[j], query=query)
                should_prune_pair = res["is_collision"] or (
                    self.deduplicate_equivalents and res["is_equivalent_duplicate"]
                )
                if not should_prune_pair:
                    continue

                newer = resolve_newer_index(
                    i,
                    j,
                    texts[i],
                    texts[j],
                    timestamps[i],
                    timestamps[j],
                    temporal_mode=self.temporal_mode,
                )
                if newer == i:
                    pruned_indices.add(j)
                elif newer == j:
                    pruned_indices.add(i)
                    break
                # If newer is None (missing/tied timestamps and no text cues), keep both safely!

        return [doc for idx, doc in enumerate(docs) if idx not in pruned_indices]


# Backward-compatible alias (explicitly lexical, not unpooled token states)
SCSPruner = LexicalSCSPruner


if HAS_TORCH:
    class EmbeddingSCSPruner(torch.nn.Module):
        """
        Vectorized PyTorch pruner combining:
          1. Pairwise dense embedding cosine similarity (frame equivalence).
          2. Exact vectorized token-ID set Jaccard overlap via unique-token BoW matmul.
          3. Sequence length parity.
          4. Temporal causal filtering (only prunes when a colliding doc is strictly newer).
        """

        def __init__(
            self,
            tau_collision: float = 0.55,
            cosine_weight: float = 0.55,
            jaccard_weight: float = 0.30,
            length_weight: float = 0.15,
            min_cosine: float = 0.70,
            min_jaccard: float = 0.25,
            pad_token_id: int = 0,
            ignore_token_ids: Optional[Iterable[int]] = None,
            device: str = "cuda:0",
        ):
            super().__init__()
            self.tau_collision = tau_collision
            self.cosine_weight = cosine_weight
            self.jaccard_weight = jaccard_weight
            self.length_weight = length_weight
            self.min_cosine = min_cosine
            self.min_jaccard = min_jaccard
            self.pad_token_id = pad_token_id
            self.ignore_token_ids = set(ignore_token_ids or ()) | {pad_token_id}
            self.device_str = device if torch.cuda.is_available() else "cpu"
            self.device = torch.device(self.device_str)

        def _compute_token_jaccard_and_len_ratio(
            self,
            token_ids_batch: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            n = token_ids_batch.shape[0]
            dev = token_ids_batch.device

            valid_mask = torch.ones_like(token_ids_batch, dtype=torch.bool)
            for tid in self.ignore_token_ids:
                valid_mask &= (token_ids_batch != tid)

            seq_lens = valid_mask.float().sum(dim=-1, keepdim=True)
            len_ratios = torch.min(seq_lens, seq_lens.T) / torch.clamp(torch.max(seq_lens, seq_lens.T), min=1.0)

            valid_tokens = token_ids_batch[valid_mask]
            if valid_tokens.numel() == 0:
                return torch.zeros((n, n), device=dev), len_ratios

            uniq_tokens, _ = torch.unique(valid_tokens, sorted=True, return_inverse=True)
            num_uniq = uniq_tokens.numel()

            # Map each token in [N, S] to [0, num_uniq - 1] via searchsorted
            idx_map = torch.searchsorted(uniq_tokens, token_ids_batch.clamp(min=0))
            bow = torch.zeros((n, num_uniq), dtype=torch.float32, device=dev)
            row_idx = torch.arange(n, device=dev).unsqueeze(1).expand_as(token_ids_batch)
            bow[row_idx[valid_mask], idx_map[valid_mask]] = 1.0

            inter = torch.matmul(bow, bow.T)
            set_sizes = bow.sum(dim=-1, keepdim=True)
            union = set_sizes + set_sizes.T - inter
            jaccard = inter / torch.clamp(union, min=1.0)
            return jaccard, len_ratios

        def forward(
            self,
            embeddings: torch.Tensor,
            token_ids_batch: torch.Tensor,
            timestamps: Optional[torch.Tensor],
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            embeddings: [N, D] dense embeddings of candidate chunks.
            token_ids_batch: [N, S] padded token IDs.
            timestamps: [N] numeric timestamps (NaN or None means unknown; tied/unknown pairs are not pruned).
            """
            n = embeddings.shape[0]
            dev = embeddings.device
            if n <= 1:
                return (
                    torch.ones(n, dtype=torch.bool, device=dev),
                    torch.zeros((n, n), device=dev),
                )

            norm_emb = F.normalize(embeddings, p=2, dim=-1)
            sim_matrix = torch.matmul(norm_emb, norm_emb.T)

            jaccard, len_ratios = self._compute_token_jaccard_and_len_ratio(token_ids_batch)
            raw_score = (
                self.cosine_weight * sim_matrix
                + self.jaccard_weight * jaccard
                + self.length_weight * len_ratios
            )
            # Frame & lexical gating: require both semantic proximity and non-trivial token overlap
            gate = (sim_matrix >= self.min_cosine) & (jaccard >= self.min_jaccard)
            collision_matrix = torch.where(
                gate,
                raw_score,
                torch.zeros_like(raw_score),
            )
            collision_matrix.fill_diagonal_(0.0)

            if timestamps is None:
                return torch.ones(n, dtype=torch.bool, device=dev), collision_matrix

            valid_ts = ~torch.isnan(timestamps)
            valid_pair = valid_ts.unsqueeze(1) & valid_ts.unsqueeze(0)
            time_diff = timestamps.unsqueeze(1) - timestamps.unsqueeze(0)
            is_newer = valid_pair & (time_diff > 0)

            stale_mask = (collision_matrix >= self.tau_collision) & is_newer
            shadowed = stale_mask.any(dim=0)
            keep_mask = ~shadowed
            return keep_mask, collision_matrix

    PyTorchSCSPruner = EmbeddingSCSPruner
else:
    class EmbeddingSCSPruner:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to use EmbeddingSCSPruner. Install torch: pip install torch")

    PyTorchSCSPruner = EmbeddingSCSPruner


# Framework Integrations: LangChain
try:
    from langchain_core.documents import Document
    from langchain_core.documents.compressor import BaseDocumentCompressor

    class LangChainSCSCompressor(BaseDocumentCompressor):
        tau_collision: float = 0.55
        temporal_mode: str = "hybrid"

        def compress_documents(self, documents: List[Document], query: str) -> List[Document]:
            pruner = LexicalSCSPruner(
                tau_collision=self.tau_collision,
                temporal_mode=self.temporal_mode,
            )
            doc_dicts = [
                {"doc": d, "text": d.page_content, "timestamp": d.metadata.get("timestamp")}
                for d in documents
            ]
            pruned_dicts = pruner.prune(
                doc_dicts,
                text_key="text",
                timestamp_key="timestamp",
                query=query,
            )
            return [d["doc"] for d in pruned_dicts]
except ImportError:
    pass

# Framework Integrations: LlamaIndex
try:
    from llama_index.core.postprocessor.types import BaseNodePostprocessor
    from llama_index.core.schema import NodeWithScore, QueryBundle

    class LlamaIndexSCSPostprocessor(BaseNodePostprocessor):
        tau_collision: float = 0.55
        temporal_mode: str = "hybrid"

        def _postprocess_nodes(
            self,
            nodes: List[NodeWithScore],
            query_bundle: Optional[QueryBundle] = None,
        ) -> List[NodeWithScore]:
            pruner = LexicalSCSPruner(
                tau_collision=self.tau_collision,
                temporal_mode=self.temporal_mode,
            )
            query_str = query_bundle.query_str if query_bundle is not None else None
            doc_dicts = [
                {"node": n, "text": n.node.get_content(), "timestamp": n.node.metadata.get("timestamp")}
                for n in nodes
            ]
            pruned = pruner.prune(
                doc_dicts,
                text_key="text",
                timestamp_key="timestamp",
                query=query_str,
            )
            return [d["node"] for d in pruned]
except ImportError:
    pass
