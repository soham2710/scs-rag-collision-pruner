# SCS* Pruner (`scs-pruner`)
### Zero-Label Collision Detection & Pruning of Stale Documents in RAG

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**`scs-pruner`** provides three clearly separated, composable components for resolving **Stale Version Collisions** in RAG pipelines:

1. **`LexicalSCSPruner`** (backward-compatible alias **`SCSPruner`**): Zero-dependency CPU pruner combining token Jaccard, sequence similarity, domain-agnostic numeric/unit/polarity normalization (`14 days` == `two weeks`), structural section guards (`Section 8.1` != `Section 8.2`), and hybrid metadata/text-cue temporal resolution.
2. **`EmbeddingSCSPruner`** (backward-compatible alias **`PyTorchSCSPruner`**): Vectorized PyTorch pruner computing dense cosine similarity, exact batch token-ID set Jaccard, and sequence-length parity. *Requires clean timestamps and does not guard against complementary sections.*
3. **`UnpooledTokenSCSDetector` + `CollisionGraphPruner`**: Research-grade detector combining $\Phi_{\mathrm{frame}}$ cosine gating, top-$m$ unpooled token MaxSim divergence, optional NLI contradiction verification (`cross-encoder/nli-deberta-v3-small`), and Collision Graph Pruning (CGP).

---

### Quickstart

#### 1. Native Python Usage (`LexicalSCSPruner`)
```python
from scs_pruner import LexicalSCSPruner

pruner = LexicalSCSPruner(tau_collision=0.45)

retrieved_docs = [
    {"text": "2024 Refund Policy: Users have 14 days to request a refund.", "timestamp": 20240101},
    {"text": "2025 Refund Policy: Users have 30 days to request a refund.", "timestamp": 20250101},
]

clean_docs = pruner.prune(retrieved_docs)
print(clean_docs)
# [{'text': '2025 Refund Policy: Users have 30 days to request a refund.', 'timestamp': 20250101}]
```

#### 2. LangChain & LlamaIndex Drop-In
```python
from scs_pruner import LangChainSCSCompressor, LlamaIndexSCSPostprocessor
```
Both adapters forward the user query into `LexicalSCSPruner` and preserve document order when timestamps are missing or ambiguous.

#### 3. MCP Server (`scs-mcp`)
```bash
pip install "scs-pruner[mcp]"
scs-mcp
```
Exposes `scs_prune_passages`, `scs_score_pair`, and `scs_audit_corpus` over stdio MCP.
