"""
Model Context Protocol (MCP) server for scs-pruner.

Exposes three zero-dependency CPU tools over stdio MCP:
  - scs_prune_passages: Prune stale colliding versions from retrieved RAG passages.
  - scs_score_pair: Score two passages for collision, section/entity guards, and unit equivalence.
  - scs_audit_corpus: Audit a document corpus for shadowed stale duplicates.

Supports both mcp >= 2.0 (MCPServer) and mcp 1.x (FastMCP).
"""

from typing import Any, Dict, List, Optional

from .audit import SCSAudit
from .core import LexicalSCSPruner


def scs_prune_passages(
    docs: List[Dict[str, Any]],
    query: Optional[str] = None,
    tau_collision: float = 0.55,
    temporal_mode: str = "hybrid",
    deduplicate_equivalents: bool = False,
    text_key: str = "text",
    timestamp_key: str = "timestamp",
) -> Dict[str, Any]:
    """Prune stale version collisions from retrieved RAG passages."""
    pruner = LexicalSCSPruner(
        tau_collision=tau_collision,
        temporal_mode=temporal_mode,
        deduplicate_equivalents=deduplicate_equivalents,
    )
    retained = pruner.prune(docs, text_key=text_key, timestamp_key=timestamp_key, query=query)
    retained_ids = {id(d) for d in retained}
    pruned = [d for d in docs if id(d) not in retained_ids]
    return {
        "input_count": len(docs),
        "retained_count": len(retained),
        "pruned_count": len(pruned),
        "retained_docs": retained,
        "pruned_docs": pruned,
    }


def scs_score_pair(
    doc_a: str,
    doc_b: str,
    query: Optional[str] = None,
    tau_collision: float = 0.55,
) -> Dict[str, Any]:
    """Score two passages for lexical overlap, factual divergence, and safety guards."""
    pruner = LexicalSCSPruner(tau_collision=tau_collision)
    return pruner.score_pair(doc_a, doc_b, query=query)


def scs_audit_corpus(
    docs: List[Dict[str, Any]],
    tau_collision: float = 0.55,
    time_key: str = "timestamp",
    text_key: str = "text",
    id_key: str = "id",
) -> Dict[str, Any]:
    """Audit a document collection for stale version collisions and shadowing risk."""
    auditor = SCSAudit(
        tau_collision=tau_collision,
        time_key=time_key,
        text_key=text_key,
        id_key=id_key,
    )
    return auditor.audit_documents(docs)


def create_mcp_server() -> Any:
    """Create and configure the MCP server instance."""
    try:
        from mcp.server.mcpserver import MCPServer  # mcp >= 2.0
        server = MCPServer("scs-pruner")
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP  # mcp 1.x
            server = FastMCP("scs-pruner")
        except ImportError as exc:
            raise ImportError(
                "The 'mcp' package is required to run scs-mcp. Install with: pip install 'scs-pruner[mcp]'"
            ) from exc

    server.tool()(scs_prune_passages)
    server.tool()(scs_score_pair)
    server.tool()(scs_audit_corpus)
    return server


def main() -> None:
    server = create_mcp_server()
    server.run()


if __name__ == "__main__":
    main()
