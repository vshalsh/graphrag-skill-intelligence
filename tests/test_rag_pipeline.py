from unittest.mock import MagicMock

from src.ingestion.chunking import Chunk
from src.retrieval.rag_pipeline import GraphRAGPipeline


def _make_embedder(chunks):
    embedder = MagicMock(name="Embedder")
    embedder.search = MagicMock(return_value=chunks)
    return embedder


def _make_traverser(summaries):
    traverser = MagicMock(name="GraphTraverser")
    traverser.community_summaries = MagicMock(return_value=summaries)
    return traverser


def test_query_chains_embedder_traverser_llm(mock_ollama):
    chunks = [Chunk(source_id="r", section="SKILLS", text="Vishal Sharma knows PySpark.")]
    embedder = _make_embedder(chunks)
    traverser = _make_traverser(["(Professional:Vishal Sharma) -[HAS_SKILL]-> (Skill:PySpark)"])

    pipeline = GraphRAGPipeline(mock_ollama, embedder, traverser, top_k=3)
    answer = pipeline.query("Who knows PySpark?")

    assert answer == "canned-answer"
    embedder.search.assert_called_once_with("Who knows PySpark?", k=3)
    traverser.community_summaries.assert_called_once()
    entities_passed = traverser.community_summaries.call_args[0][0]
    assert "Vishal Sharma" in entities_passed
    assert "PySpark" in entities_passed


def test_prompt_contains_question_chunks_and_graph(mock_ollama):
    chunks = [Chunk(source_id="r", section="SKILLS", text="Alpha Beta works with Gamma.")]
    embedder = _make_embedder(chunks)
    traverser = _make_traverser(["graph-line-1"])

    pipeline = GraphRAGPipeline(mock_ollama, embedder, traverser)
    pipeline.query("What does Alpha Beta do?")

    prompt = mock_ollama.generate.call_args[0][0]
    assert "What does Alpha Beta do?" in prompt
    assert "Alpha Beta works with Gamma." in prompt
    assert "graph-line-1" in prompt


def test_query_handles_zero_matches_gracefully(mock_ollama):
    embedder = _make_embedder([])
    traverser = _make_traverser([])

    pipeline = GraphRAGPipeline(mock_ollama, embedder, traverser)
    answer = pipeline.query("anything?")

    assert answer == "canned-answer"
    traverser.community_summaries.assert_called_once_with([])
