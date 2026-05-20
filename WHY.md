# WHY — Design Rationale

This document explains **why** GraphRAG Skill Intelligence is built the way it
is. It covers the three load-bearing design decisions:

1. [Chunking](#1-chunking) — how raw documents are split before anything else
   touches them.
2. [Extraction / AI logic](#2-extraction--ai-logic) — how structured knowledge
   is pulled out of free-form text.
3. [Retrieval](#3-retrieval) — how a user's natural-language question is
   turned into an evidence-grounded answer.

Each section follows the same structure: **What we do → Why this approach →
What we explicitly rejected → Tradeoffs you should know about.**

---

## 1. Chunking

### What we do
`src/ingestion/chunking.py` implements `HierarchicalChunker`. It first tries
to split a document along well-known section headers (`EXPERIENCE`, `SKILLS`,
`PROJECTS`, `EDUCATION`, `CERTIFICATIONS`, `SUMMARY`). If a document has no
recognizable headers, it falls back to a fixed-size sliding window with
overlap. Every chunk carries three pieces of metadata: the **source document
id**, the **section name**, and a **unique chunk id**.

### Why this approach

**Resumes and role descriptions are highly structured documents pretending
to be prose.** A "SKILLS" block lists comma-separated nouns. A "PROJECTS"
block lists named entities with contractual modifiers. An "EXPERIENCE" block
narrates causally-linked events. These sections have *fundamentally
different* linguistic shapes — extracting a skill from a comma list is not
the same problem as extracting a skill from a paragraph. Treating the
document as one undifferentiated text stream throws away that structural
prior before the LLM ever sees it.

Section-aware chunking does three things for us downstream:

1. **It improves extraction accuracy.** When the LLM sees a chunk tagged
   `section=SKILLS`, the extractor's prompt can lean into "this is a list of
   skill nouns" rather than asking the model to figure that out from
   surrounding context that's already been thrown away.
2. **It gives retrieval a free attribute filter.** "Find me chunks from the
   PROJECTS section that mention Quantization" is a much sharper query than
   "find chunks that mention Quantization" — the section metadata lets the
   vector DB combine semantic search with structural filtering.
3. **It produces grounded citations.** When the RAG pipeline answers a
   question, it can cite "resume-1 / EXPERIENCE" instead of "somewhere in
   resume-1." That matters for enterprise users who need to verify claims.

The fallback window exists because we will inevitably see documents that
don't follow the convention (an old resume, a meeting transcript, a scraped
intranet page). We don't want the chunker to silently produce zero chunks
for those — we want a graceful degradation to a generic strategy.

### What we explicitly rejected

- **Pure fixed-size chunking (e.g., 500 tokens with 50-token overlap).**
  Simple to implement, well-supported by every RAG framework — but it cuts
  through section boundaries indiscriminately. A chunk that contains the
  *end* of one resume's SKILLS list and the *start* of another resume's
  EXPERIENCE narrative is worse than two smaller chunks with clean
  boundaries. The "one resume per source document" assumption mitigates the
  cross-document mixing risk, but the within-document section bleed remains.

- **Token-aware semantic chunking** (e.g., embedding-based chunk boundaries
  via `langchain.text_splitter.SemanticChunker`). These work well for
  prose-heavy corpora (articles, books). They are *worse* for structured
  business documents because the embedding-similarity boundaries don't
  align with the human-meaningful section boundaries. We'd be using an
  expensive heuristic to approximate a free, exact signal that's already
  present in the text.

- **Tree-of-sections recursive chunking.** Splitting EXPERIENCE into one
  sub-chunk per job, PROJECTS into one sub-chunk per project, etc. This is
  attractive and is a future-work item, but it requires per-section parsers
  that understand the format of each section — significant complexity for
  marginal gain at the current scale. We left the door open by having
  `Chunk` carry a `section` label that a future enrichment pass can subdivide.

### Tradeoffs to know about

- **Regex-based section detection is fragile.** If a resume uses
  `Work History` instead of `EXPERIENCE`, we fall back to the BODY chunk.
  The header list is intentionally short and conservative; expand it via
  `SECTION_HEADERS` in `chunking.py` for your specific corpus.
- **The fallback window has overlap to preserve context across boundaries.**
  This costs storage (~10% more chunks than non-overlapping). For very large
  corpora the overlap should be reduced or removed.
- **There is no max-document-size guard.** A 50MB document will produce a lot
  of chunks. Production deployments should impose a per-document chunk cap.

---

## 2. Extraction / AI logic

### What we do
`src/extraction/entity_extractor.py` sends each chunk to a local Ollama
model with a **schema-constrained JSON prompt**. The prompt explicitly lists
the allowed node labels (`Professional`, `Skill`, `Project`) and edge types
(`HAS_SKILL`, `WORKED_ON`, `REQUIRES_SKILL`) loaded from
`config/graph_schema.json`. The model is asked to return a strict JSON
object with `nodes` and `edges` arrays. We validate the response with
Pydantic; if validation fails, we return an empty `ExtractionResult`
instead of trusting malformed output.

### Why this approach

**The graph schema is the contract.** Three things matter when extracting
structured data from free-form text with an LLM:

1. **The output has to fit a known shape**, otherwise downstream code can't
   consume it.
2. **The model has to be told the shape**, otherwise it invents one per
   call and you get drift across documents.
3. **You have to verify the shape**, because LLMs hallucinate JSON.

Loading the schema from `graph_schema.json` and embedding the allowed
labels into every prompt addresses (1) and (2). Pydantic validation
addresses (3). This makes the schema **the single source of truth** —
change the schema file and the prompts, the validators, and the database
writers all stay aligned automatically. There's no "magic constants in
multiple files" problem.

**Why Ollama (local), not OpenAI / Anthropic?**

- **Data residency.** Resumes contain personal data and salary-adjacent
  signal. Sending that to a third-party API is a non-starter for most
  enterprise compliance teams.
- **Cost predictability.** Ingestion is a re-runnable batch process. With
  hosted APIs, every re-ingestion has a marginal $$ cost. With local
  Ollama, the marginal cost is electricity.
- **Iteration speed.** Schema/prompt changes mean re-running extraction over
  the whole corpus. Local LLMs make that a Tuesday afternoon, not a budget
  request.
- **Vendor-neutral interface.** `OllamaClient` is a thin HTTP wrapper. If
  you need to upgrade to a hosted model for accuracy reasons, you swap one
  class — nothing else changes.

**Why `format=json` and not just "please respond in JSON"?**

Ollama's `format=json` constrained-decoding flag forces the model to emit
syntactically valid JSON at the sampling level. This eliminates the entire
class of "the model wrote ```json blocks around its answer" and "the model
trailed off mid-string" failures. It's a small flag with an outsized
reliability benefit. Pydantic validation is the second line of defense for
*semantic* validity (right shape, right values) — `format=json` handles
*syntactic* validity (parseable as JSON).

### What we explicitly rejected

- **Few-shot in-context examples.** Showing the model 3-5 worked examples
  of (chunk → extracted nodes/edges) demonstrably improves accuracy. We
  left it out of the initial cut to keep prompts small and fast — a
  llama3.1:8b model running locally is meaningfully faster with a 200-token
  prompt than a 2000-token one. Few-shot examples are the highest-leverage
  next improvement; add them in `_build_prompt` when you're ready to trade
  latency for accuracy.

- **Function calling / tool use.** Models like GPT-4 and Claude have native
  structured-output modes that are more reliable than `format=json`. Local
  open-weight models have less mature support. When the open-weight
  ecosystem catches up (and it is, fast), we'd migrate to the tool-use
  pattern — it's strictly better than JSON-mode for this task.

- **Rule-based or spaCy-based extraction.** Faster, deterministic, and free.
  But the entire point of GraphRAG is to capture **relationships** in
  context ("Vishal *managed* the Edge AI project" → `WORKED_ON` with
  `role_on_project: "manager"`), which is exactly where pattern-matching
  systems struggle. We'd end up with a brittle pipeline that misses the
  most valuable signal. A reasonable hybrid (rules for entities, LLM for
  relationships) is a future-work option.

- **Cross-chunk coreference resolution.** If one chunk says "Vishal" and
  another says "Mr. Sharma," they should resolve to the same `Professional`
  node. We currently don't do that — extraction is per-chunk and dedup
  happens implicitly via `MERGE` on `id` in Neo4j. For richer corpora, an
  entity-resolution pass between extraction and graph writing is the right
  fix.

### Tradeoffs to know about

- **Per-chunk extraction is independent and embarrassingly parallel** — good
  for throughput. The downside is no chunk has visibility into others, so
  pronouns and back-references can be lost.
- **The graceful-empty fallback on validation failure means silent data
  loss is possible.** A run that "succeeded" with zero extractions for a
  document is indistinguishable from a run where the document genuinely
  had nothing extractable. Production deployments should log validation
  failures distinctly and surface them.
- **8B parameter models will miss subtle entities.** This is fine for a
  reference architecture and great for cost/privacy. For high-stakes
  extraction (e.g., compliance audits), bump to a larger model or layer in
  a verification pass.

---

## 3. Retrieval

### What we do
`src/retrieval/rag_pipeline.py`'s `GraphRAGPipeline.query()` does four
things in order:

1. **Vector search** the question against the chunk index in Weaviate, take
   the top `k=5`.
2. **Pull candidate entities** from those chunks via a simple
   capitalized-noun-phrase regex.
3. **Traverse the graph** in Neo4j: from each candidate entity, walk 1-2
   hops to collect a community of related nodes via
   `GraphTraverser.community_summaries()`.
4. **Compose a prompt** containing the original question, the retrieved
   text chunks, and the graph context, and send it to the LLM for the final
   answer.

### Why this approach

**Pure vector RAG is incomplete for relational questions.** Ask a
vector-only system "which team leads have direct experience managing
fixed-bid AI delivery migrations?" and it will return the chunks most
*lexically* similar to that question. It cannot reason that a chunk
mentioning "Vishal Sharma" plus a separate chunk mentioning "Edge AI
Delivery Migration was a fixed-bid engagement" plus an edge in the graph
saying `Vishal WORKED_ON Edge AI Delivery Migration` are all the *same
answer*. The relational composition happens in the graph, not in the
embedding space.

**Pure graph traversal is incomplete for ambiguous questions.** The graph
is precise but rigid: it can only answer questions whose entities you've
already mapped. "Find people who know data engineering tools" is hard for
the graph alone because *which* skills count as "data engineering tools"
isn't an edge — it's a semantic judgment. The vector index handles that
fuzziness natively.

**The combination is the entire point.** Vector retrieval is good at
finding the *neighborhood* of the question in semantic space. Graph
traversal is good at expanding from a seed set of entities to their full
relational context. By using vector retrieval to *seed* the graph
traversal, we get both: the user's vague natural-language question lands
on the right entities, and then the graph hands us the strict relational
context around those entities. The LLM at the end then composes a
fluent answer grounded in *both* the original prose chunks (for nuance and
language) and the graph relationships (for structural truth).

**Why 1-2 hop traversal specifically?**

- 0 hops = no graph signal at all (you just have the seed entity).
- 1 hop = direct relationships (a Professional's direct skills, a Project's
  required skills). This is the bulk of useful signal.
- 2 hops = one degree of indirection (a Professional's skills that another
  Project also requires → "candidate for that project"). High value, still
  bounded.
- 3+ hops = combinatorial explosion. The signal-to-noise ratio drops off a
  cliff. The hop limit is a `*1..2` in the Cypher in
  `graph_traverser.py:_TRAVERSAL_CYPHER` — adjust if your graph is sparse
  enough that 3 hops still produces a manageable result set.

**Why a deterministic regex for candidate-entity extraction, not another
LLM call?**

The vector-search-result chunks are *short* — by construction they're the
relevant fragments. A regex over capitalized noun phrases is good enough
to pull out plausible entity names from short text, and it adds zero
latency and zero $$. A second LLM call here would double the per-query
cost and slow each query by hundreds of milliseconds without proportional
quality gain. If the regex misses entities (e.g., lowercase technologies
like "pyspark"), the graph traversal returns fewer results, the LLM gets a
slightly thinner context block, and the answer is somewhat less specific —
graceful degradation, not failure.

### What we explicitly rejected

- **Reranking step (e.g., a cross-encoder over top-50 vector hits).**
  Standard practice in production RAG. Skipped because it adds a model
  dependency and the resume domain has high lexical overlap with queries
  about it, so first-pass vector hits are usually already good. Add a
  reranker if you observe top-1 quality issues.

- **Hybrid search (BM25 + vector) at the Weaviate layer.** Weaviate
  supports it; we use pure vector search for simplicity. For technical
  terms with low-frequency exact-match value (e.g., "PySpark"), hybrid
  search would beat pure vector. Worth turning on for production.

- **Graph-only or vector-only retrieval modes.** It would be trivial to
  expose a `--mode=graph-only` switch, but it would encourage the wrong
  mental model. The whole reason this system exists is the *combination*;
  if you want vector-only, you don't need this system, you need a plain
  RAG stack.

- **Caching the LLM's final answer.** Same question twice = same answer.
  Trivial to add, intentionally not included — talent data is dynamic, so
  cache invalidation is non-trivial and stale answers are worse than slow
  answers in the failure mode that matters.

### Tradeoffs to know about

- **Latency.** Every query runs: 1 vector search + 1 graph query + 1 LLM
  generation. With a local 8B model, expect ~1-3 seconds per query. The
  LLM call is the dominant cost.
- **The pipeline is "read-only" with respect to the graph.** A query never
  updates the graph. New facts only enter via the ingestion pipeline. This
  is correct for talent intelligence (separation of write and read paths)
  but means the system can't learn from user feedback in-line.
- **The final answer is only as good as the graph.** Garbage in (bad
  extraction) → garbage out (wrong answer with a confident graph citation).
  Treat the graph quality as the most important thing to monitor.

---

## Putting it together: end-to-end example

Suppose someone asks: *"Who has direct experience with PySpark on
fixed-bid delivery projects?"*

1. **Chunking** has already produced metadata-rich chunks tagged with their
   source document and section. The query is matched against chunks where
   PySpark appears, but more importantly so do chunks from `PROJECTS`
   sections of resumes — because that's where contract type is mentioned.
2. **Vector retrieval** returns the top 5 most semantically relevant chunks.
   Say one mentions "Vishal Sharma" and "PySpark"; another mentions "Edge
   AI Delivery Migration" and "fixed-bid."
3. **Candidate entity extraction** pulls `Vishal Sharma`, `PySpark`,
   `Edge AI Delivery Migration` from those chunks.
4. **Graph traversal** finds:
   - `Vishal Sharma -[HAS_SKILL]-> PySpark`
   - `Vishal Sharma -[WORKED_ON {role: lead}]-> Edge AI Delivery Migration`
   - `Edge AI Delivery Migration {contract_type: fixed-bid}`
5. **LLM composition** receives the question, the original prose chunks
   (for nuance), and the graph triples (for structural certainty), and
   produces an answer like: *"Vishal Sharma has PySpark experience and
   led the Edge AI Delivery Migration, which is a fixed-bid project."*

The answer is **specific**, **grounded in evidence**, and **traceable** —
every claim maps back to either a chunk citation or a graph relationship.
That traceability is the headline value proposition of GraphRAG over plain
RAG: not better answers in absolute terms, but answers you can audit.
