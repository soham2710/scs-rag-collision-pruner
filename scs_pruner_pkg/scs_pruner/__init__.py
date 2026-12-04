"""
SCS* Pruner: Zero-Label Collision Detection & Pruning for Retrieval-Augmented Generation.

Explicitly separates the three systems:
  - LexicalSCSPruner (alias SCSPruner): Zero-dependency CPU lexical + canonical fact pruner.
  - EmbeddingSCSPruner (alias PyTorchSCSPruner): Vectorized PyTorch dense + token-ID overlap pruner.
  - UnpooledTokenSCSDetector + CollisionGraphPruner: Unpooled token-state research detector + CGP.
"""

from .core import (
    LexicalSCSPruner,
    SCSPruner,
    EmbeddingSCSPruner,
    PyTorchSCSPruner,
)
from .audit import SCSAudit
from .normalizer import (
    LocaleNeutralFactExtractor,
    TemporalEvidence,
    extract_temporal_cues,
    resolve_newer_index,
)
from .unpooled import (
    UnpooledTokenSCSDetector,
    CollisionGraphPruner,
    PairScoreBreakdown,
)

try:
    from .core import LangChainSCSCompressor
except (ImportError, AttributeError):
    LangChainSCSCompressor = None

try:
    from .core import LlamaIndexSCSPostprocessor
except (ImportError, AttributeError):
    LlamaIndexSCSPostprocessor = None

__version__ = "2.0.0"
__all__ = [
    "LexicalSCSPruner",
    "SCSPruner",
    "EmbeddingSCSPruner",
    "PyTorchSCSPruner",
    "UnpooledTokenSCSDetector",
    "CollisionGraphPruner",
    "PairScoreBreakdown",
    "LocaleNeutralFactExtractor",
    "TemporalEvidence",
    "extract_temporal_cues",
    "resolve_newer_index",
    "SCSAudit",
    "LangChainSCSCompressor",
    "LlamaIndexSCSPostprocessor",
    "__version__",
]
