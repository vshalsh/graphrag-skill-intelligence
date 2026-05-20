# GraphRAG Skill Intelligence Platform
### Enterprise Skill & Competency Mapping via Graph-Augmented Retrieval

GraphRAG-Skill-Intelligence is an enterprise-grade reference architecture designed to parse unstructured organizational data (resumes, project portfolios, role descriptions) and map them into a high-performance Knowledge Graph. By combining graph-traversal mechanics with Vector Retrieval-Augmented Generation (RAG), the platform enables context-aware, natural-language querying over complex corporate talent and competency ecosystems.

---

> **📖 Going deeper:** see [WHY.md](./WHY.md) for an in-depth walkthrough of the chunking, extraction, and retrieval design decisions — what we do, what we rejected, and the tradeoffs.

## Key Features
* **Hierarchical Document Parsing:** Smart chunking strategies that preserve structural dependencies in resumes and corporate statements.
* **Entity-Relation Extraction:** Automated pipeline utilizing LLMs to isolate Entities (Professionals, Skills, Tools, Projects) and map distinct relationships (`HAS_SKILL`, `WORKED_ON`, `REQUIRES_SKILL`).
* **Hybrid Retrieval Mechanics:** Combines vector proximity matching (semantic search) with graph community summaries (topological search) to eliminate hallucination in organizational talent searches.
* **Fully Local LLM Stack:** Powered by [Ollama](https://ollama.com) running in Docker — no third-party API keys required.

---

## Architectural Design
The platform operates across four distinct operational phases:

1. **Ingestion Layer:** Raw unstructured text documents are systematically ingested and passed through a chunking coordinator.
2. **Knowledge Graph Building:** An LLM extracts nodes and edges, pushing structural records to Neo4j while generating semantic embeddings.
3. **Vector Vectorization:** Text chunks and node properties are indexed inside Weaviate to facilitate high-speed dense vector queries.
4. **GraphRAG Execution:** Incoming user queries traverse the graph structure first to capture macro-level organizational context before generating the final text response via an LLM.

---

## Assumptions & Dependencies

### Architectural Assumptions
* **Graph Topology:** Assumes a strict structural hierarchy where highly specific sub-skills (e.g., `PySpark`) implicitly inherit properties of their parent domains (e.g., `Apache Spark`, `Data Engineering`).
* **Data Sanitization:** Assumes that raw data payloads are stripped of restricted personal sensitive identifiers prior to vector tokenization.

### Core System Dependencies
* **Graph Database:** Neo4j v5.x
* **Vector Database:** Weaviate v1.25+ (with the `text2vec-ollama` module)
* **LLM Runtime:** Ollama (Docker)
* **Runtime Environment:** Python 3.11+
* **Containerization:** Docker & Docker Compose

---

## LLM Backend (Ollama)

This platform uses a **local Ollama instance** as its LLM backend. It is assumed that you already have Ollama running in Docker on this machine. The default expected endpoint is `http://localhost:11434`; override via the `OLLAMA_URL` variable in `.env` if it differs.

Pull the default model (one-time):

```bash
docker exec -it ollama ollama pull llama3.1:8b
```

If you'd rather use a different model, set `OLLAMA_MODEL` in your `.env` (e.g. `mistral:7b`, `qwen2.5:14b`) and make sure it has been pulled.

---

## Quickstart & Setup

### 1. Configure the Infrastructure
Spin up the coordinated Neo4j and Weaviate instances using Docker Compose:

```bash
docker-compose up -d
```

### 2. Environment Configurations
Create a `.env` file in the root directory (copy from `.env.example`):

```
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=CHANGE_ME_BEFORE_USE
WEAVIATE_URL=http://localhost:8080
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b
```

### 3. Initialize the Pipelines
Install required dependencies and execute the ingestion pipeline:

```bash
pip install -r requirements.txt
python src/ingestion/document_parser.py --data_dir ./data/vault
```

For a no-database dry run that prints what would be ingested:

```bash
python src/ingestion/document_parser.py --data_dir ./data/vault --dry-run
```

### 4. Ask the Graph a Question
```bash
python -m src.cli query "Which professionals have experience managing AI delivery migrations?"
```

---

## Running the Test Suite
Unit tests are fully mocked — no databases, no Ollama, no network calls required:

```bash
pip install -r requirements.txt
pytest -q
```

---

## Repository Layout
```
graphrag/
├── config/graph_schema.json
├── data/vault/                          # Drop input documents here
├── src/
│   ├── graph/connection_manager.py
│   ├── llm/ollama_client.py
│   ├── ingestion/{document_parser,chunking}.py
│   ├── extraction/{entity_extractor,schemas}.py
│   ├── vectorization/embedder.py
│   ├── retrieval/{graph_traverser,rag_pipeline}.py
│   └── cli.py
└── tests/
```
