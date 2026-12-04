# MCP Server Guide (`scs-mcp`)

`scs-pruner` includes a stdio **Model Context Protocol (MCP)** server (`scs-mcp`) so coding agents and RAG orchestrators can detect and prune stale version collisions before context hits the LLM.

## Installation
```bash
pip install "git+https://github.com/soham2710/scs-rag-collision-pruner.git#subdirectory=scs_pruner_pkg[mcp]"
```

## Client Configuration (Claude Desktop / Cursor / Antigravity)
```json
{
  "mcpServers": {
    "scs-pruner": {
      "command": "scs-mcp"
    }
  }
}
```

## Exposed MCP Tools
1. **`scs_prune_passages`**: Prunes stale colliding passages from a list of `{text, timestamp, id}` documents while protecting complementary clauses and missing-timestamp items.
2. **`scs_score_pair`**: Scores a pair `(doc_a, doc_b)` returning lexical overlap, factual divergence, section/entity guard flags, and collision verdict.
3. **`scs_audit_corpus`**: Audits an index/corpus slice for stale version shadows and returns collision pairs and summary statistics.
