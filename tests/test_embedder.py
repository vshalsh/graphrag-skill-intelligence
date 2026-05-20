from types import SimpleNamespace

from src.ingestion.chunking import Chunk
from src.vectorization.embedder import Embedder


def test_embedder_creates_collection_if_missing(mock_weaviate_client):
    Embedder(mock_weaviate_client)
    mock_weaviate_client.collections.exists.assert_called_once_with("DocumentChunk")
    mock_weaviate_client.collections.create.assert_called_once()


def test_index_batches_all_chunks(mock_weaviate_client):
    embedder = Embedder(mock_weaviate_client)
    chunks = [
        Chunk(source_id="r", section="SKILLS", text="a"),
        Chunk(source_id="r", section="SKILLS", text="b"),
    ]

    count = embedder.index(chunks)

    assert count == 2
    batch = mock_weaviate_client.collections.get.return_value.batch.dynamic.return_value
    assert batch.add_object.call_count == 2


def test_search_parses_weaviate_results(mock_weaviate_client):
    fake_obj = SimpleNamespace(
        properties={
            "text": "hello",
            "section": "SKILLS",
            "source_id": "r",
            "chunk_id": "c1",
        }
    )
    collection = mock_weaviate_client.collections.get.return_value
    collection.query.near_text.return_value = SimpleNamespace(objects=[fake_obj])

    embedder = Embedder(mock_weaviate_client)
    results = embedder.search("query", k=3)

    collection.query.near_text.assert_called_once_with(query="query", limit=3)
    assert len(results) == 1
    assert results[0].chunk_id == "c1"
    assert results[0].text == "hello"
