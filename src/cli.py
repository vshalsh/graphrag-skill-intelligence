"""Top-level CLI for querying the GraphRAG platform."""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="graphrag", description="GraphRAG Skill Intelligence CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    q = sub.add_parser("query", help="Ask the GraphRAG pipeline a question.")
    q.add_argument("question", help="Natural-language question to answer.")
    q.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args(argv)

    if args.command == "query":
        from src.graph.connection_manager import InfrastructureConnectionManager
        from src.llm.ollama_client import OllamaClient
        from src.retrieval.graph_traverser import GraphTraverser
        from src.retrieval.rag_pipeline import GraphRAGPipeline
        from src.vectorization.embedder import Embedder

        conn = InfrastructureConnectionManager()
        try:
            llm = OllamaClient()
            embedder = Embedder(conn.get_weaviate_client())
            traverser = GraphTraverser(conn.get_neo4j_driver())
            pipeline = GraphRAGPipeline(llm, embedder, traverser, top_k=args.top_k)
            answer = pipeline.query(args.question)
            print(answer)
        finally:
            conn.close_connections()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
