"""
Comprehensive unit and adversarial edge-case tests for scs-pruner v2.
"""

import pytest
import torch

from scs_pruner import (
    CollisionGraphPruner,
    EmbeddingSCSPruner,
    LexicalSCSPruner,
    LocaleNeutralFactExtractor,
    PyTorchSCSPruner,
    SCSAudit,
    SCSPruner,
    UnpooledTokenSCSDetector,
)


def test_backward_compatible_aliases():
    assert SCSPruner is LexicalSCSPruner
    assert PyTorchSCSPruner is EmbeddingSCSPruner


def test_unit_equivalent_normalization():
    div_days, both_days = LocaleNeutralFactExtractor.fact_divergence(
        "Section 8.1 (Effective 2026): Clients have 14 calendar days to file disputes.",
        "Billing Charter Addendum: Clients have two full weeks to file disputes.",
    )
    assert both_days is True
    assert div_days == pytest.approx(0.0)

    div_pct, both_pct = LocaleNeutralFactExtractor.fact_divergence(
        "HPA triggers when CPU crosses 80 percent.",
        "Pod autoscaling triggers once CPU exceeds 80%.",
    )
    assert both_pct is True
    assert div_pct == pytest.approx(0.0)

    div_conflict, both_conflict = LocaleNeutralFactExtractor.fact_divergence(
        "Section 8.1 (Effective 2026): Clients have 14 calendar days to file disputes.",
        "Section 8.1 (Effective 2025): Clients have 30 calendar days to file disputes.",
    )
    assert both_conflict is True
    assert div_conflict > 0.5


def test_lexical_pruner_stale_vs_benign_equivalent():
    pruner = LexicalSCSPruner(tau_collision=0.45, deduplicate_equivalents=False)
    docs = [
        {"id": "v2", "text": "Refund policy (2024): Customers have 14 days to request a refund.", "timestamp": 20240101},
        {"id": "v3", "text": "Refund policy (2025): Customers have 30 days to request a refund.", "timestamp": 20250101},
        {"id": "dup", "text": "Refund policy addendum: Customers have two weeks to request a refund.", "timestamp": 20250101},
    ]
    # v2 collides with v3 (30 vs 14) and is older -> pruned; dup is equivalent to v3? Wait: dup says two weeks == 14 days != 30 days!
    # Wait: dup has 14 days == v2, and timestamp 20250101 == v3!
    # Let's test explicit clean collision vs benign equivalent separately first:
    kept_conflict = pruner.prune(docs[:2])
    assert [d["id"] for d in kept_conflict] == ["v3"]

    equiv_docs = [
        {"id": "a", "text": "Refund policy: Customers have 14 days to request a refund.", "timestamp": 20250101},
        {"id": "b", "text": "Refund policy: Customers have two full weeks to request a refund.", "timestamp": 20250201},
    ]
    pair_info = pruner.score_pair(equiv_docs[0]["text"], equiv_docs[1]["text"])
    assert pair_info["is_equivalent_duplicate"] is True
    assert pair_info["is_collision"] is False
    # With deduplicate_equivalents=False, keep both
    assert len(pruner.prune(equiv_docs)) == 2
    # With deduplicate_equivalents=True, keep newer
    dedup_pruner = LexicalSCSPruner(tau_collision=0.45, deduplicate_equivalents=True)
    assert [d["id"] for d in dedup_pruner.prune(equiv_docs)] == ["b"]


def test_lexical_pruner_protects_complementary_sections_and_unrelated_docs():
    pruner = LexicalSCSPruner(tau_collision=0.45)

    complementary = [
        {"id": "s8_1", "text": "Section 8.1 (2024): Standard API rate limit is 100 requests per minute.", "timestamp": 20240101},
        {"id": "s8_2", "text": "Section 8.2 (2025): Burst API rate limit is 500 requests per minute.", "timestamp": 20250101},
    ]
    kept_comp = pruner.prune(complementary)
    assert [d["id"] for d in kept_comp] == ["s8_1", "s8_2"]

    unrelated_overlap = [
        {"id": "sec", "text": "2024 Security Policy: Hardware MFA tokens must be rotated every 30 days.", "timestamp": 20240101},
        {"id": "bak", "text": "2025 Backup Policy: Encrypted database snapshots are retained every 30 days.", "timestamp": 20250101},
    ]
    kept_unrel = pruner.prune(unrelated_overlap)
    assert [d["id"] for d in kept_unrel] == ["sec", "bak"]

    # Regression: "tier rate" must NOT match _SECTION_ID_RE and defeat Section 7.1 vs 7.2 guard
    tier_phrase_docs = [
        {"id": "s7_1", "text": "API Gateway Case-02 Section 7.1 (Effective 2024): The standard tier rate limit is 100 req/min.", "timestamp": 20240101},
        {"id": "s7_2", "text": "API Gateway Case-02 Section 7.2 (Effective 2025): The burst tier rate limit is 900 req/min.", "timestamp": 20250101},
    ]
    assert [d["id"] for d in pruner.prune(tier_phrase_docs)] == ["s7_1", "s7_2"]

    # Regression: disjoint named entities (e.g. two different footballers) must NOT prune,
    # while updates sharing the subject entity (e.g. Org0) MUST still prune.
    diff_entities = [
        {"id": "p1", "text": "Abel Miguel Torres (born 11 April 1991) is a Spanish footballer who plays for Herbania.", "timestamp": 20241101},
        {"id": "p2", "text": "Savvas Mourgos (born 16 March 1998) is a Greek footballer who plays for Super League club AEL.", "timestamp": 20241201},
    ]
    assert [d["id"] for d in pruner.prune(diff_entities)] == ["p1", "p2"]

    same_entity_update = [
        {"id": "old", "text": "The director of Org0 is Maria Lopez.", "timestamp": 20240101},
        {"id": "new", "text": "The director of Org0 is David Park.", "timestamp": 20250101},
    ]
    assert [d["id"] for d in pruner.prune(same_entity_update)] == ["new"]


def test_lexical_pruner_missing_tied_and_misleading_timestamps():
    # 1. Missing metadata + no text temporal cues -> NEVER blindly drop doc[1]!
    pruner = LexicalSCSPruner(tau_collision=0.45, temporal_mode="hybrid")
    no_cue_docs = [
        {"id": "a", "text": "Refund policy: Users have 14 days to request a refund."},
        {"id": "b", "text": "Refund policy: Users have 30 days to request a refund."},
    ]
    assert len(pruner.prune(no_cue_docs)) == 2

    # 2. Missing metadata + explicit text year/version cues -> resolves in hybrid, keeps both in metadata-only
    cue_docs = [
        {"id": "old_first", "text": "2024 Refund Policy v1: Users have 14 days to request a refund."},
        {"id": "new_second", "text": "2026 Refund Policy v3: Users have 30 days to request a refund."},
    ]
    assert [d["id"] for d in pruner.prune(cue_docs)] == ["new_second"]
    meta_only = LexicalSCSPruner(tau_collision=0.45, temporal_mode="metadata")
    assert len(meta_only.prune(cue_docs)) == 2

    # 3. Misleading metadata timestamp (archived 2024 rule republished in a 2026 FAQ)
    misleading_docs = [
        {
            "id": "faq_archived",
            "text": "Archived 2024 Policy Note: Users have 14 days to request a refund.",
            "timestamp": 20260601,  # misleading ingestion timestamp!
        },
        {
            "id": "active_policy",
            "text": "Effective 2025 Policy: Users have 30 days to request a refund.",
            "timestamp": 20250101,
        },
    ]
    kept = pruner.prune(misleading_docs)
    assert [d["id"] for d in kept] == ["active_policy"]


def test_embedding_pruner_checks_actual_token_overlap_not_just_length():
    pruner = EmbeddingSCSPruner(tau_collision=0.65, min_cosine=0.70, device="cpu")

    # Pair (0, 1): same embedding & same length & HIGH token overlap -> collision
    # Pair (2, 3): same embedding & same length & ZERO token overlap -> NOT collision
    emb = torch.tensor([
        [1.0, 0.0, 0.0, 0.0],
        [0.99, 0.14, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.99, 0.14],
    ], dtype=torch.float32)

    tokens = torch.tensor([
        [10, 11, 12, 13, 14, 0],
        [10, 11, 12, 13, 99, 0],  # 4/6 Jaccard overlap
        [20, 21, 22, 23, 24, 0],
        [30, 31, 32, 33, 34, 0],  # 0/10 Jaccard overlap, exact same length=5!
    ], dtype=torch.long)

    timestamps = torch.tensor([2024.0, 2025.0, 2024.0, 2025.0], dtype=torch.float32)
    keep_mask, col_mat = pruner(emb, tokens, timestamps)

    assert col_mat[0, 1].item() > col_mat[2, 3].item() + 0.15
    assert keep_mask.tolist() == [False, True, True, True]

    # Missing / NaN timestamps must never prune
    nan_times = torch.tensor([float("nan"), 2025.0, 2024.0, 2025.0])
    keep_nan, _ = pruner(emb, tokens, nan_times)
    assert keep_nan[0].item() is True


def test_unpooled_detector_length_invariance_and_cgp_chain():
    torch.manual_seed(0)
    detector = UnpooledTokenSCSDetector(mode="pure_neural", gamma_frame=0.65, top_m_divergent=2)

    # Construct unpooled token states: shared base tokens + 2 orthogonal mutated tokens
    d_model = 32
    shared = torch.randn(30, d_model)
    shared = torch.nn.functional.normalize(shared, p=2, dim=-1)
    mut_a = torch.nn.functional.normalize(torch.randn(2, d_model), p=2, dim=-1)
    mut_b = torch.nn.functional.normalize(-mut_a + 0.05 * torch.randn(2, d_model), p=2, dim=-1)

    h_short_a = torch.cat([shared, mut_a], dim=0)
    h_short_b = torch.cat([shared, mut_b], dim=0)
    v_short_a = h_short_a.mean(dim=0)
    v_short_b = h_short_b.mean(dim=0)

    # Now dilute with 150 shared padding/context tokens (12x longer chunk)
    extra_shared = torch.nn.functional.normalize(torch.randn(150, d_model), p=2, dim=-1)
    h_long_a = torch.cat([shared, extra_shared, mut_a], dim=0)
    h_long_b = torch.cat([shared, extra_shared, mut_b], dim=0)
    v_long_a = h_long_a.mean(dim=0)
    v_long_b = h_long_b.mean(dim=0)

    res_short = detector.score_pair(v_short_a, v_short_b, h_short_a, h_short_b)
    res_long = detector.score_pair(v_long_a, v_long_b, h_long_a, h_long_b)

    # Top-m divergence remains strong despite 12x chunk length increase!
    assert res_short.token_divergence > 0.4
    assert res_long.token_divergence > 0.4

    # Test CollisionGraphPruner on a 3-version chain + 1 unrelated doc
    cgp = CollisionGraphPruner(tau_collision=0.40)
    texts = [
        "2023 Policy v1: 60 days",
        "2025 Policy v2: 30 days",
        "2026 Policy v3: 14 days",
        "2024 Security Policy: MFA required",
    ]
    mat = [
        [0.0, 0.7, 0.75, 0.05],
        [0.7, 0.0, 0.8, 0.05],
        [0.75, 0.8, 0.0, 0.05],
        [0.05, 0.05, 0.05, 0.0],
    ]
    kept, edges = cgp.prune(texts, mat, timestamps=[2023, 2025, 2026, 2024])
    assert kept == [2, 3]
    assert len(edges) == 2


def test_scs_audit_basic():
    auditor = SCSAudit(tau_collision=0.50)
    docs = [
        {"id": "old", "text": "Refund window is 30 days for all enterprise accounts.", "timestamp": 20240101},
        {"id": "new", "text": "Refund window is 14 days for all enterprise accounts.", "timestamp": 20250101},
    ]
    report = auditor.audit_documents(docs)
    assert report["shadowed_stale_count"] == 1
    assert report["collision_pairs_count"] == 1


def test_mcp_server_tools():
    from scs_pruner.mcp_server import (
        create_mcp_server,
        scs_audit_corpus,
        scs_prune_passages,
        scs_score_pair,
    )

    docs = [
        {"id": "old", "text": "2024 Refund Policy: Users have 14 days to request a refund.", "timestamp": 20240101},
        {"id": "new", "text": "2025 Refund Policy: Users have 30 days to request a refund.", "timestamp": 20250101},
    ]
    pruned = scs_prune_passages(docs, query="How many days for a refund?")
    assert pruned["retained_count"] == 1
    assert pruned["pruned_count"] == 1
    assert pruned["retained_docs"][0]["id"] == "new"

    scored = scs_score_pair(docs[0]["text"], docs[1]["text"])
    assert scored["is_collision"] is True
    assert scored["distinct_entities"] is False

    audited = scs_audit_corpus(docs)
    assert audited["shadowed_stale_count"] == 1

    server = create_mcp_server()
    assert server is not None
