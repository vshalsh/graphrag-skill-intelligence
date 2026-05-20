"""CLI entrypoint that walks a directory of documents and runs the ingestion pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.extraction.entity_extractor import EntityExtractor
from src.extraction.schemas import ExtractionResult
from src.ingestion.chunking import Chunk, HierarchicalChunker

SUPPORTED_SUFFIXES = {".txt", ".md"}


def iter_documents(data_dir: Path):
    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path


def parse_documents(data_dir: Path) -> list[Chunk]:
    chunker = HierarchicalChunker()
    chunks: list[Chunk] = []
    for path in iter_documents(data_dir):
        text = path.read_text(encoding="utf-8", errors="ignore")
        chunks.extend(chunker.chunk(text, source_id=path.stem))
    return chunks


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest documents into the GraphRAG pipeline.")
    parser.add_argument("--data_dir", required=True, type=Path, help="Directory of input documents.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and chunk without writing to Neo4j or Weaviate.",
    )
    parser.add_argument(
        "--schema",
        default="config/graph_schema.json",
        type=Path,
        help="Path to the graph schema JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if not args.data_dir.exists():
        raise SystemExit(f"data_dir does not exist: {args.data_dir}")

    chunks = parse_documents(args.data_dir)
    print(f"[INFO] Parsed {len(chunks)} chunks from {args.data_dir}.")
    for chunk in chunks:
        preview = chunk.text.replace("\n", " ")[:80]
        print(f"  - [{chunk.source_id}/{chunk.section}] {preview}")

    if args.dry_run:
        print("[INFO] Dry run requested — skipping LLM extraction and DB writes.")
        return 0

    from src.graph.connection_manager import InfrastructureConnectionManager
    from src.llm.ollama_client import OllamaClient
    from src.vectorization.embedder import Embedder

    conn = InfrastructureConnectionManager()
    try:
        llm = OllamaClient()
        extractor = EntityExtractor(llm, schema_path=args.schema)
        embedder = Embedder(conn.get_weaviate_client())
        embedder.index(chunks)

        driver = conn.get_neo4j_driver()
        for chunk in chunks:
            result: ExtractionResult = extractor.extract(chunk)
            _write_extraction(driver, result)
        print("[INFO] Ingestion complete.")
    finally:
        conn.close_connections()
    return 0


def _write_extraction(driver, result: ExtractionResult) -> None:
    if not result.nodes and not result.edges:
        return
    with driver.session() as session:
        for node in result.nodes:
            session.run(
                f"MERGE (n:{node.label} {{id: $id}}) SET n += $props",
                id=node.id,
                props=node.properties,
            )
        for edge in result.edges:
            session.run(
                f"MATCH (a {{id: $sid}}), (b {{id: $tid}}) "
                f"MERGE (a)-[r:{edge.type}]->(b) SET r += $props",
                sid=edge.source_id,
                tid=edge.target_id,
                props=edge.properties,
            )


if __name__ == "__main__":
    raise SystemExit(main())
