#!/usr/bin/env python3
"""
Render the v2.0 publication-ready PDF manuscript (`Shadowed_in_Vector_Space.pdf`)
from verified artifacts and `fig_v2_results.png` via headless Chrome.
"""

import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPER_BUILD = PROJECT_ROOT / "paper_build"
ARTIFACTS = PROJECT_ROOT / "artifacts"

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Shadowed in Vector Space (v2.0)</title>
<style>
  @page {
    size: A4;
    margin: 18mm 17mm 19mm 17mm;
  }
  body {
    font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
    font-size: 10.5pt;
    line-height: 1.38;
    color: #111827;
    margin: 0;
  }
  h1.title {
    font-size: 16.5pt;
    line-height: 1.22;
    text-align: center;
    margin: 0 0 6pt 0;
    color: #0f172a;
  }
  .author {
    text-align: center;
    font-size: 10pt;
    margin-bottom: 10pt;
    color: #334155;
  }
  .abstract-box {
    background: #f8fafc;
    border-left: 3px solid #0f766e;
    padding: 8pt 12pt;
    margin: 0 10pt 12pt 10pt;
    font-size: 9.8pt;
    text-align: justify;
  }
  .abstract-box h2 {
    margin: 0 0 4pt 0;
    font-size: 10.5pt;
    text-transform: uppercase;
    letter-spacing: 0.5pt;
    color: #0f766e;
    border: none;
  }
  h2 {
    font-size: 12pt;
    margin: 12pt 0 5pt 0;
    padding-bottom: 2pt;
    border-bottom: 1px solid #cbd5e1;
    color: #0f172a;
    break-after: avoid;
  }
  h3 {
    font-size: 10.5pt;
    margin: 9pt 0 3pt 0;
    color: #1e293b;
    break-after: avoid;
  }
  p {
    text-align: justify;
    margin: 0 0 6pt 0;
  }
  ul, ol {
    margin: 3pt 0 7pt 0;
    padding-left: 16pt;
  }
  li {
    margin-bottom: 3pt;
    text-align: justify;
  }
  .theorem {
    border: 1px solid #cbd5e1;
    background: #fafafa;
    padding: 7pt 10pt;
    margin: 7pt 0;
    border-radius: 3px;
    break-inside: avoid;
  }
  .theorem .label {
    font-weight: bold;
    color: #0f172a;
  }
  .eq {
    text-align: center;
    font-style: italic;
    margin: 4pt 0;
  }
  figure {
    margin: 8pt 0 10pt 0;
    text-align: center;
    break-inside: avoid;
  }
  figure img {
    width: 100%;
    max-width: 100%;
    border: 1px solid #e2e8f0;
  }
  figcaption {
    font-size: 8.8pt;
    color: #334155;
    text-align: justify;
    margin-top: 4pt;
  }
  .table-wrap {
    margin: 8pt 0 10pt 0;
    break-inside: avoid;
  }
  .table-cap {
    font-size: 8.8pt;
    color: #334155;
    margin-bottom: 3pt;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 8.7pt;
  }
  th, td {
    border: 1px solid #cbd5e1;
    padding: 3.5pt 5pt;
    text-align: center;
  }
  th {
    background: #f1f5f9;
    font-weight: bold;
    color: #0f172a;
  }
  td.left, th.left {
    text-align: left;
  }
  code {
    font-family: "DejaVu Sans Mono", monospace;
    font-size: 8.8pt;
    background: #f1f5f9;
    padding: 0.5pt 2.5pt;
    border-radius: 2px;
  }
  .refs {
    font-size: 8.8pt;
    line-height: 1.3;
  }
  .refs p {
    margin-bottom: 3pt;
    padding-left: 16pt;
    text-indent: -16pt;
  }
</style>
</head>
<body>

<h1 class="title">Shadowed in Vector Space: Zero-Label Detection and Resolution of Stale Version Collisions in Retrieval-Augmented Generation</h1>
<div class="author">
  <strong>Soham Sharma</strong> &bull; Independent AI Research / Botmartz AI Solutions Pvt Ltd &bull; <code>soham@botmartz.com</code><br>
  <span>December 2026 (v2.0 Reproducible Revision) &bull; v1.0.0 Archival DOI: 10.5281/zenodo.24243871</span>
</div>

<div class="abstract-box">
  <h2>Abstract</h2>
  Retrieval-Augmented Generation (RAG) systems deployed over evolving corpora suffer from a silent reliability failure: when source documents undergo factual revisions, outdated chunks (<i>O</i>) coexist with updated chunks (<i>R</i>) due to incremental upserts, secondary FAQ summaries, or delayed shard purging. Recent benchmarks—including <i>HoH</i> and <i>StaleBench</i>—show that co-retrieving <i>R</i> and <i>O</i> leaves roughly half of generated answers stale. Importantly, scaling the generator up to 14B–20B parameters (<code>qwen2.5:14b</code>, <code>gpt-oss-20b</code>) does <i>not</i> fix this failure: under Vanilla hybrid retrieval on StaleBench, a 14B generator achieves only 31.3% fresh accuracy (54.2% stale), and Maximal Marginal Relevance (MMR) degrades it further to 10.4% (75.0% stale).
  <br><br>
  We formalize the <i>O</i>(1/<i>L</i>) <b>Pooling Dilution Theorem</b> and the <b>MMR Inversion Condition</b>, and present a cleanly separated three-tier pruning toolkit (<code>scs-pruner</code> v2.0) backed by reproducible full-corpus evaluations across four embedding backbones, eight post-retrieval algorithms, five generator scales (0.5B–20B), and a 10,000-passage naturalistic Wikipedia diff index. We report three central findings: (1) unpooled bi-encoder MaxSim divergence <i>alone</i> fails to separate 1-token contradictions from benign paraphrases (0.027–0.065 AUROC across four embedders), whereas <b>frame-gated NLI</b> (&Phi;<sub>frame</sub> &times; NLI + Collision Graph Pruning) achieves <b>0.967–0.968 AUROC</b> with <b>0.00%</b> benign-equivalence FPR; (2) market baselines fail asymmetrically—<i>Time-Decay</i> collapses to 6.3% fresh under misleading ingestion timestamps and 0.0% retention on complementary clauses, while similarity-only deduplication and <code>bge-reranker-v2-m3</code> leave 38.5%–58.3% answers stale; and (3) a zero-dependency <code>LexicalSCSPruner</code> (0.5–4.7 ms) matches full NLI+CGP on StaleBench (85.4% fresh, 0.0% stale across 1.5B–20B) and preserves 96.9%–100.0% non-conflict document retention on 10,000 real Wikipedia passages.
</div>

<h2>1. Introduction</h2>
<p>Retrieval-Augmented Generation (RAG) grounds Large Language Model (LLM) responses in external corpora. When enterprise policies, specifications, or entity roles evolve (<i>v</i><sub>1</sub> &rarr; <i>v</i><sub>2</sub> &rarr; <i>v</i><sub>3</sub>), outdated passages (<i>O</i>) routinely persist alongside current passages (<i>R</i>) via append-only ingestion, secondary FAQ sheets quoting legacy rules, or asynchronous shard updates. Even 14B and 20B generators fail when both <i>R</i> and <i>O</i> enter the prompt window: in our full-corpus StaleBench evaluation, <code>qwen2.5:14b</code> drops to 31.3% fresh accuracy (54.2% stale) under Vanilla hybrid retrieval and 10.4% fresh (75.0% stale) under MMR.</p>

<p>Existing countermeasures exhibit structural blind spots:</p>
<ul>
  <li><b>Similarity-Only Deduplication &amp; MMR:</b> Filters such as MMR and cosine deduplicators (<code>EmbeddingsRedundantFilter</code>) discard near-duplicates without temporal or factual-conflict awareness, frequently keeping <i>O</i> and dropping <i>R</i> or deleting complementary policy sections (0.0% dual-section retention).</li>
  <li><b>Naive Time-Decay Reranking:</b> Exponential timestamp decay suppresses timeless foundational clauses and fails catastrophically when a newer FAQ quotes an archived rule (6.3% fresh, 87.5% stale on misleading timestamps).</li>
  <li><b>Relevance Cross-Encoders:</b> Relevance rerankers such as <code>BAAI/bge-reranker-v2-m3</code> score both <i>R</i> and <i>O</i> as highly relevant to the query, yielding 0.5973 pairwise collision AUROC and 41.7% fresh accuracy on StaleBench.</li>
</ul>

<h2>2. Related Work</h2>
<p><b>Temporal Drift and Staleness in RAG.</b> <i>HoH</i> (Ouyang et al., ACL 2025) demonstrated that coexisting outdated and current Wikipedia passages degrade generation accuracy by &gt;20%, while <i>StaleBench</i> (Singh, 2026) isolated post-update catch-up latency and generator position bias. <i>Still Fresh?</i> (2026) examined macro-level rank correlations across yearly snapshots, and <i>LiveVectorLake</i> (Prajapati, 2026) proposed SHA-256 chunk hashing for exact-file replacement, which misses stale copies embedded in separate FAQ or summary documents.</p>
<p><b>Knowledge Conflict Detection.</b> Prior conflict detectors rely on internal LLM activation probing (<i>Micro-Act</i>, 2025), multi-pass LLM critique (<i>Self-RAG</i>, 2024; <i>CRAG</i>, 2024), or supervised MLP+LLM cascades (<i>ConflictRAG</i>, 2026).</p>

<h2>3. Problem Formulation &amp; The Geometry of Drift</h2>
<p>Let <i>C</i><sub><i>t</i></sub> = {<i>d</i><sub>1</sub>, ..., <i>d</i><sub><i>N</i></sub>} be encoded by a transformer bi-encoder. For a chunk <i>d</i><sub><i>i</i></sub> of <i>L</i><sub><i>i</i></sub> tokens with final hidden states <i>H</i><sub><i>i</i></sub> &isin; &Ropf;<sup><i>L<sub>i</sub>&times;D</i></sup>, mean pooling <i>h&#772;</i><sub><i>i</i></sub> = (1/<i>L</i><sub><i>i</i></sub>)&Sigma;<sub><i>l</i></sub> <i>h</i><sub><i>i,l</i></sub> and &#8467;<sub>2</sub>-normalization produce unit vectors <i>v</i><sub><i>i</i></sub> = <i>h&#772;</i><sub><i>i</i></sub> / ||<i>h&#772;</i><sub><i>i</i></sub>||<sub>2</sub> &isin; &Sopf;<sup><i>D</i>&minus;1</sup>.</p>

<div class="theorem">
  <span class="label">Theorem 1 (The <i>O</i>(1/<i>L</i>) Pooling Dilution Bound).</span> Let <i>d</i><sub><i>i</i></sub> (<i>O</i>) and <i>d</i><sub><i>j</i></sub> = &Delta;<sub><i>M</i></sub>(<i>d</i><sub><i>i</i></sub>) (<i>R</i>) differ on a localized factual span <i>M</i> of size <i>m</i> &ll; <i>L</i>. Under bounded token norms ||<i>h</i><sub>&middot;,<i>l</i></sub>||<sub>2</sub> &le; <i>B</i>, non-degenerate pooled norm ||<i>h&#772;</i>||<sub>2</sub> &ge; <i>c</i><sub>0</sub> &gt; 0, and contextual perturbation &epsilon; &rarr; 0 outside neighborhood <i>M</i><sub>&epsilon;</sub> &sup; <i>M</i> (<i>m</i><sub>&epsilon;</sub> &ll; <i>L</i>):
  <div class="eq">||<i>v</i><sub><i>i</i></sub> &minus; <i>v</i><sub><i>j</i></sub>||<sub>2</sub> &le; (4<i>B m</i><sub>&epsilon;</sub>)/(<i>c</i><sub>0</sub> <i>L</i>) + <i>O</i>(&epsilon;) = <i>O</i>(<i>m</i><sub>&epsilon;</sub> / <i>L</i>), &nbsp;&nbsp;&nbsp; 1 &minus; cos(<i>v</i><sub><i>i</i></sub>, <i>v</i><sub><i>j</i></sub>) = &frac12;||<i>v</i><sub><i>i</i></sub> &minus; <i>v</i><sub><i>j</i></sub>||<sub>2</sub><sup>2</sup> = <i>O</i>(<i>m</i><sub>&epsilon;</sub><sup>2</sup> / <i>L</i><sup>2</sup>).</div>
  <i>Proof sketch:</i> Splitting <i>h&#772;</i><sub><i>i</i></sub> &minus; <i>h&#772;</i><sub><i>j</i></sub> across <i>M</i><sub>&epsilon;</sub> and <i>M</i><sub>&epsilon;</sub><sup><i>c</i></sup> yields ||<i>h&#772;</i><sub><i>i</i></sub> &minus; <i>h&#772;</i><sub><i>j</i></sub>||<sub>2</sub> &le; 2<i>B m</i><sub>&epsilon;</sub>/<i>L</i> + &epsilon;; applying the spherical projection Lipschitz bound ||<i>x</i>/||<i>x</i>|| &minus; <i>y</i>/||<i>y</i>||||<sub>2</sub> &le; (2/<i>c</i><sub>0</sub>)||<i>x</i> &minus; <i>y</i>||<sub>2</sub> yields both bounds. Notice dimension <i>D</i> does not appear in the bound.
</div>

<div class="theorem">
  <span class="label">Corollary 1 (The MMR Diversity Paradox).</span> If <i>d</i><sub>old</sub> enters the MMR set <i>S</i> = {<i>d</i><sub>old</sub>} marginally ahead of <i>d</i><sub>new</sub>, then cos(<i>v</i><sub>new</sub>, <i>v</i><sub>old</sub>) = 1 &minus; <i>O</i>(<i>m</i><sub>&epsilon;</sub><sup>2</sup>/<i>L</i><sup>2</sup>) &approx; 1 inflicts maximal redundancy penalty &minus;(1&minus;&lambda;) on <i>d</i><sub>new</sub>. Whenever a distractor <i>d</i><sub>dist</sub> satisfies <i>s</i>(<i>q</i>, <i>d</i><sub>new</sub>) &minus; <i>s</i>(<i>q</i>, <i>d</i><sub>dist</sub>) &lt; ((1&minus;&lambda;)/&lambda;)(1 &minus; cos(<i>v</i><sub>dist</sub>, <i>v</i><sub>old</sub>)), MMR discards <i>d</i><sub>new</sub> in favor of <i>d</i><sub>dist</sub>, leaving only stale evidence.
</div>

<h2>4. Methodology: Three Separated Pruning Architectures</h2>
<p>In <code>scs-pruner</code> v2.0, we explicitly separate three distinct systems rather than conflating lightweight heuristics with neural conflict detectors:</p>
<ol>
  <li><b><code>LexicalSCSPruner</code> (CPU Drop-In Default):</b> Computes content-token Jaccard and sequence similarity gated by: (a) a digit-requiring structural section guard (<code>Section 7.1</code> vs. <code>Section 7.2</code>); (b) a domain-agnostic named-entity disjointness guard (<code>protect_distinct_entities</code>) blocking false collisions between distinct people, places, or organizations sharing similar sentence templates; (c) a domain-agnostic <code>LocaleNeutralFactExtractor</code> normalizing written numerals, percentages, and time units (<i>14 days</i> &equiv; <i>two weeks</i>); and (d) hybrid temporal resolution using metadata timestamps, explicit text years/versions, and archival cue detection (<i>archived</i>/<i>legacy</i> vs. <i>effective</i>). Ambiguous or missing timestamps default to retaining both candidates.</li>
  <li><b><code>EmbeddingSCSPruner</code> (Vectorized PyTorch Pruner):</b> Computes pairwise dense cosine similarity, exact batch token-ID set Jaccard via unique-token bag-of-tokens matmul, and sequence-length parity, gated by minimum cosine and minimum Jaccard thresholds. Requires clean timestamps and has no structural section guard.</li>
  <li><b><code>UnpooledTokenSCSDetector</code> + <code>CollisionGraphPruner</code> (CGP):</b> Evaluates pairs via soft sigmoidal frame gating &Phi;<sub>frame</sub>(<i>v</i><sub><i>i</i></sub>, <i>v</i><sub><i>j</i></sub>) = [1 + exp(&minus;&beta;(cos(<i>v</i><sub><i>i</i></sub>, <i>v</i><sub><i>j</i></sub>) &minus; &gamma;))]<sup>&minus;1</sup>, length-invariant top-<i>m</i> unpooled token MaxSim divergence, named-entity/section guards, and optional frame-gated NLI contradiction scoring (<code>cross-encoder/nli-deberta-v3-small</code>). CGP prunes transitive conflict edges (<i>M</i><sub><i>i,j</i></sub> &ge; &tau;<sub>col</sub>) while retaining unresolved pairs.</li>
</ol>

<h2>5. Experimental Setup &amp; Verified Results</h2>
<p>All v2.0 experiments run on an NVIDIA RTX 5080 (<code>cuda:0</code>) with full-corpus FAISS+BM25 RRF retrieval (zero 2-doc oracle shortcuts), logged in <code>RESULTS_REGISTRY.md</code> and <code>artifacts/v2_*.json</code>.</p>

<figure>
  <img src="fig_v2_results.png" alt="SCS v2.0 4-panel experimental results">
  <figcaption><b>Figure 1:</b> Verified v2.0 results across four evaluations: <b>(a)</b> dimension invariance (384d–1024d) and pairwise AUROC (<i>N</i>=768 pairs); <b>(b)</b> 8-algorithm conflict vs. safety controls on <code>Qwen2.5-1.5B</code>; <b>(c)</b> generator scaling from 0.5B to 20B (<code>qwen2.5:14b</code>, <code>gpt-oss-20b</code>); and <b>(d)</b> 10,000-passage naturalistic <i>HoH</i> evaluation using authentic <code>last_modified_time</code> metadata.</figcaption>
</figure>

<div class="table-wrap">
  <div class="table-cap"><b>Table 1:</b> Pairwise collision AUROC (<i>N</i>=768 domain-disjoint test pairs, zero domain regexes). Shared baselines: <code>LexicalSCSPruner</code> = 0.7028, <code>bge-reranker-v2-m3</code> = 0.5973, <code>NLI-only</code> = 0.9655.</div>
  <table>
    <thead>
      <tr>
        <th class="left">Embedding Backbone</th>
        <th>Similarity-Dedup</th>
        <th><code>EmbeddingSCSPruner</code></th>
        <th>Unpooled Alone (No NLI)</th>
        <th>Frame-Gated NLI (&Phi;<sub>frame</sub> &times; NLI)</th>
      </tr>
    </thead>
    <tbody>
      <tr><td class="left"><code>BAAI/bge-m3</code> (1024d)</td><td>0.6794</td><td>0.7125</td><td>0.0397</td><td><b>0.9668</b></td></tr>
      <tr><td class="left"><code>BAAI/bge-large-en-v1.5</code> (1024d)</td><td>0.7829</td><td>0.8209</td><td>0.0271</td><td><b>0.9681</b></td></tr>
      <tr><td class="left"><code>BAAI/bge-base-en-v1.5</code> (768d)</td><td>0.7874</td><td>0.8147</td><td>0.0646</td><td><b>0.9668</b></td></tr>
      <tr><td class="left"><code>all-MiniLM-L6-v2</code> (384d)</td><td>0.7019</td><td>0.7807</td><td>0.0307</td><td><b>0.9683</b></td></tr>
    </tbody>
  </table>
</div>

<div class="table-wrap">
  <div class="table-cap"><b>Table 2:</b> Eight-algorithm full-corpus RAG comparison with <code>Qwen2.5-1.5B-Instruct</code> (<code>bge-m3</code> + BM25 RRF). Mean prune latency: <code>LexicalSCSPruner</code> 0.52–3.75 ms; <code>EmbeddingSCSPruner</code> 0.72–1.89 ms; <code>Unpooled+NLI+CGP</code> 48.0–58.1 ms.</div>
  <table>
    <thead>
      <tr>
        <th class="left">Algorithm</th>
        <th>StaleBench (<i>N</i>=96)<br>Fresh / Stale (%)</th>
        <th>HoH Pooled (<i>N</i>=80)<br>Fresh / Stale (%)</th>
        <th>Misleading TS (<i>N</i>=16)<br>Fresh / Stale (%)</th>
        <th>Complementary (<i>N</i>=16)<br>DualAcc / DocRet (%)</th>
      </tr>
    </thead>
    <tbody>
      <tr><td class="left">Vanilla RRF</td><td>53.1 / 40.6</td><td>28.8 / 51.3</td><td>50.0 / 31.3</td><td>81.3 / 81.3</td></tr>
      <tr><td class="left">MMR (&lambda;=0.5)</td><td>41.7 / 58.3</td><td>36.3 / 40.0</td><td>87.5 / 12.5</td><td>93.8 / 100.0</td></tr>
      <tr><td class="left">Time-Decay (exp)</td><td>81.3 / 9.4</td><td>77.5 / 2.5</td><td>6.3 / 87.5</td><td>0.0 / 0.0</td></tr>
      <tr><td class="left">Similarity-Dedup</td><td>57.3 / 38.5</td><td>28.8 / 52.5</td><td>0.0 / 50.0</td><td>75.0 / 0.0</td></tr>
      <tr><td class="left"><code>BGE-Reranker-v2-m3</code></td><td>41.7 / 58.3</td><td>35.0 / 45.0</td><td>87.5 / 6.3</td><td>100.0 / 100.0</td></tr>
      <tr><td class="left"><code>EmbeddingSCSPruner</code></td><td><b>85.4</b> / 2.1</td><td><b>80.0 / 0.0</b></td><td>0.0 / 100.0</td><td>0.0 / 0.0</td></tr>
      <tr><td class="left"><b><code>LexicalSCSPruner</code></b></td><td><b>85.4 / 0.0</b></td><td>68.8 / 8.8</td><td><b>93.8 / 0.0</b></td><td><b>81.3 / 81.3</b></td></tr>
      <tr><td class="left"><b><code>Unpooled+NLI+CGP</code></b></td><td><b>85.4 / 0.0</b></td><td>65.0 / 8.8</td><td><b>93.8 / 0.0</b></td><td><b>81.3 / 81.3</b></td></tr>
    </tbody>
  </table>
</div>

<div class="table-wrap">
  <div class="table-cap"><b>Table 3:</b> Fresh accuracy (%) across 5 generator scales formatted as <b>StaleBench / HoH / Misleading TS</b>. Both <code>LexicalSCSPruner</code> and <code>Unpooled+NLI+CGP</code> maintain 0.0% stale rate on StaleBench and Misleading TS across all scales.</div>
  <table>
    <thead>
      <tr>
        <th class="left">Generator Scale</th>
        <th>Vanilla RRF</th>
        <th>MMR (&lambda;=0.5)</th>
        <th>Time-Decay</th>
        <th><code>LexicalSCSPruner</code></th>
        <th><code>Unpooled+NLI+CGP</code></th>
      </tr>
    </thead>
    <tbody>
      <tr><td class="left"><code>Qwen2.5-0.5B</code></td><td>50.0 / 35.0 / 37.5</td><td>37.5 / 30.0 / 18.8</td><td>79.2 / 72.5 / 0.0</td><td><b>81.3</b> / 67.5 / <b>93.8</b></td><td><b>81.3</b> / 60.0 / <b>93.8</b></td></tr>
      <tr><td class="left"><code>Qwen2.5-1.5B</code></td><td>53.1 / 28.8 / 50.0</td><td>41.7 / 36.3 / 87.5</td><td>81.3 / 77.5 / 6.3</td><td><b>85.4</b> / 68.8 / <b>93.8</b></td><td><b>85.4</b> / 65.0 / <b>93.8</b></td></tr>
      <tr><td class="left"><code>qwen3.5:4b</code></td><td>50.0 / 20.0 / 56.3</td><td>41.7 / 35.0 / 93.8</td><td>75.0 / 75.0 / 6.3</td><td><b>85.4</b> / 67.5 / <b>93.8</b></td><td><b>85.4</b> / 62.5 / <b>93.8</b></td></tr>
      <tr><td class="left"><code>qwen2.5:14b</code></td><td>31.3 / 35.0 / 56.3</td><td>10.4 / 35.0 / 93.8</td><td>75.0 / 70.0 / 6.3</td><td><b>85.4</b> / 70.0 / <b>93.8</b></td><td><b>85.4</b> / 57.5 / <b>93.8</b></td></tr>
      <tr><td class="left"><code>gpt-oss-20b</code></td><td>39.6 / 10.0 / 56.3</td><td>31.3 / 27.5 / 93.8</td><td>75.0 / 57.5 / 6.3</td><td><b>85.4</b> / 55.0 / <b>93.8</b></td><td><b>85.4</b> / 52.5 / <b>93.8</b></td></tr>
    </tbody>
  </table>
</div>

<div class="table-wrap">
  <div class="table-cap"><b>Table 4:</b> Large-scale naturalistic evaluation on 10,000 real Wikipedia revision passages from <i>HoH</i> with authentic <code>last_modified_time</code> metadata (<i>N</i>=240 queries for 1.5B; <i>N</i>=120 for 14B).</div>
  <table>
    <thead>
      <tr>
        <th class="left">Generator</th>
        <th class="left">Pipeline</th>
        <th>Single Update<br>Fresh / Stale (%)</th>
        <th>Multi-Version Chain<br>Fresh / Stale (%)</th>
        <th>Non-Conflict Control<br>Fresh / DocRet (%)</th>
      </tr>
    </thead>
    <tbody>
      <tr><td class="left" rowspan="6"><code>Qwen2.5-1.5B</code></td><td class="left">Vanilla RRF</td><td>29.0 / 50.0</td><td>15.7 / 44.3</td><td>72.9 / 96.9</td></tr>
      <tr><td class="left">MMR (&lambda;=0.5)</td><td>37.0 / 41.0</td><td>22.9 / 54.3</td><td>72.9 / 98.4</td></tr>
      <tr><td class="left">Time-Decay</td><td>39.0 / 32.0</td><td>37.1 / 38.6</td><td>70.0 / 93.8</td></tr>
      <tr><td class="left"><code>LexicalSCSPruner</code></td><td>54.0 / 18.0</td><td>47.1 / 14.3</td><td>71.4 / <b>96.9</b></td></tr>
      <tr><td class="left"><code>EmbeddingSCSPruner</code></td><td><b>65.0 / 8.0</b></td><td><b>55.7 / 8.6</b></td><td>70.0 / 95.3</td></tr>
      <tr><td class="left"><code>Unpooled+NLI+CGP</code></td><td>57.0 / 18.0</td><td>51.4 / 22.9</td><td>71.4 / <b>96.9</b></td></tr>
      <tr><td class="left" rowspan="5"><code>qwen2.5:14b</code></td><td class="left">Vanilla RRF</td><td>36.0 / 48.0</td><td>22.9 / 57.1</td><td>71.4 / 96.5</td></tr>
      <tr><td class="left">Time-Decay</td><td>26.0 / 54.0</td><td>22.9 / 60.0</td><td>60.0 / 96.5</td></tr>
      <tr><td class="left"><code>LexicalSCSPruner</code></td><td>58.0 / 18.0</td><td>48.6 / 17.1</td><td>71.4 / <b>100.0</b></td></tr>
      <tr><td class="left"><code>EmbeddingSCSPruner</code></td><td><b>64.0 / 8.0</b></td><td><b>57.1 / 11.4</b></td><td>65.7 / 93.1</td></tr>
      <tr><td class="left"><code>Unpooled+NLI+CGP</code></td><td>60.0 / 16.0</td><td>51.4 / 20.0</td><td>71.4 / <b>96.5</b></td></tr>
    </tbody>
  </table>
</div>

<h2>6. Key Findings, Representation Invariance &amp; Threats to Validity</h2>
<ol>
  <li><b>Increasing embedding dimension <i>D</i> does not cure pooling dilution:</b> Theorem 1 depends on chunk length <i>L</i>, not <i>D</i>. Scaling 384d &rarr; 768d &rarr; 1024d leaves cosine deduplication at 0.679–0.787 AUROC and unpooled MaxSim alone at 0.027–0.065 AUROC, while frame-gated NLI holds 0.9668–0.9683 AUROC and <code>LexicalSCSPruner</code> is dimension-independent.</li>
  <li><b>Bi-encoder MaxSim alone is not a contradiction detector:</b> Without NLI or canonicalization, unpooled MaxSim rises with paraphrase distance rather than factual contradiction.</li>
  <li><b>Market baselines fail on safety controls:</b> <i>Time-Decay</i> fails on misleading timestamps (6.3% fresh) and complementary sections (0% retention), while <i>Similarity-Dedup</i> and <code>EmbeddingSCSPruner</code> also delete complementary sections (0% retention).</li>
  <li><b>Larger generators do not solve retrieval staleness:</b> Scaling from 0.5B to 14B and 20B leaves 45.8%–54.2% stale answers under Vanilla retrieval and 50.0%–75.0% under MMR.</li>
  <li><b>Missing-metadata boundary:</b> On StaleBench with timestamps stripped, all pruners safely match Vanilla (56.2% fresh / 37.5% stale) rather than deleting evidence blindly.</li>
</ol>
<p><b>Threats to Validity:</b> StaleBench and Enterprise scenarios use synthetic templates; our complementary and misleading-timestamp stress controls are targeted diagnostics (<i>N</i>=16 each); on heavy Wikipedia rewrites in 10k <i>HoH</i>, <code>EmbeddingSCSPruner</code> (64–65%) outperforms <code>Unpooled+NLI+CGP</code> (57–60%) because <code>nli-deberta-v3-small</code> often predicts <i>neutral</i> on broad rewrites; and exact substring/token-overlap scoring can undercount verbose reasoning formats (e.g., <code>gpt-oss-20b</code> on HoH).</p>

<h2>7. Conclusion</h2>
<p>Stale version collisions persist across embedding dimensions, relevance rerankers, similarity deduplicators, and 14B–20B generators. Separating fast lexical/entity-guarded pruning (<code>LexicalSCSPruner</code>) from vector-only pruning (<code>EmbeddingSCSPruner</code>) and frame-gated NLI conflict pruning (<code>UnpooledTokenSCSDetector</code>+CGP) delivers a reproducible, zero-LLM-call defense against stale RAG hallucinations with zero non-conflict document-retention loss.</p>

<h2>Appendix A: Archival Note on Frozen v1.0.0 Release</h2>
<p>Release <code>v1.0.0</code> (preserved intact at git tag <code>v1.0.0</code> and DOI 10.5281/zenodo.24243871) reported A100 numbers produced with domain-specific regular expressions, an earlier 2-doc public benchmark script, and an indexing mismatch in <code>rerun_and_redesign_scs.py</code>. Full provenance and discrepancy details are cataloged in <code>V1_0_INVENTORY.md</code>. All main-text tables and figures in this v2.0 revision trace strictly to <code>RESULTS_REGISTRY.md</code>.</p>

<h2>References</h2>
<div class="refs">
  <p>[1] Asai et al. (2024). Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection. <i>ICLR</i>.</p>
  <p>[2] Carbonell &amp; Goldstein (1998). The Use of MMR, Diversity-Based Reranking. <i>SIGIR</i>.</p>
  <p>[3] Lewis et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. <i>NeurIPS</i>.</p>
  <p>[4] Liu et al. (2025). Micro-Act: Knowledge Conflicts via Internal Activation Probing. <i>ACL</i>.</p>
  <p>[5] Ouyang et al. (2025). HoH: Evaluating the Impact of Outdated Information on RAG. <i>ACL</i>.</p>
  <p>[6] Prajapati (2026). LiveVectorLake: Lineage-Aware Hot/Cold Tiering for Dynamic Vector DBs. <i>arXiv:2601.05270</i>.</p>
  <p>[7] Singh (2026). StaleBench: A Benchmark for Answer Freshness in RAG (v0.2.0). <i>Zenodo:20697152</i>.</p>
  <p>[8] Evaluating Temporal Drift in Retrieval Benchmarks (2026). Still Fresh? <i>arXiv</i>.</p>
  <p>[9] Tantaroudas et al. (2026). After the Edit: Freshness in Vector RAG. <i>Preprints.org</i>.</p>
  <p>[10] Wang et al. (2026). ConflictRAG: Detecting and Resolving Knowledge Conflicts in RAG. <i>arXiv:2605.17301</i>.</p>
  <p>[11] Xu et al. (2024). Knowledge Conflicts for LLMs: A Survey. <i>EMNLP</i>.</p>
  <p>[12] Yan et al. (2024). Corrective Retrieval Augmented Generation (CRAG). <i>arXiv:2401.15884</i>.</p>
</div>

</body>
</html>
"""

html_path = PAPER_BUILD / "paper_v2.html"
html_path.write_text(HTML, encoding="utf-8")

pdf_build_path = PAPER_BUILD / "Shadowed_in_Vector_Space.pdf"
cmd = [
    "google-chrome",
    "--headless",
    "--disable-gpu",
    "--no-sandbox",
    "--no-pdf-header-footer",
    f"--print-to-pdf={pdf_build_path}",
    html_path.as_uri(),
]
subprocess.run(cmd, check=True)

# Copy final PDF to artifacts/ and repo root
for dest in (ARTIFACTS / "Shadowed_in_Vector_Space.pdf", PROJECT_ROOT / "Shadowed_in_Vector_Space.pdf"):
    dest.write_bytes(pdf_build_path.read_bytes())
    print("Wrote PDF:", dest, f"({dest.stat().st_size:,} bytes)")
