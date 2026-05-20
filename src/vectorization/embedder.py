"""Weaviate-backed embedder for document chunks."""

from __future__ import annotations

from typing import Any

from src.ingestion.chunking import Chunk

DEFAULT_COLLECTION = "DocumentChunk"


class Embedder:
    """Indexes document chunks into Weaviate and provides nearText search."""

    def __init__(self, weaviate_client: Any, collection_name: str = DEFAULT_COLLECTION) -> None:
        self.client = weaviate_client
        self.collection_name = collection_name
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        collections = self.client.collections
        if not collections.exists(self.collection_name):
            collections.create(name=self.collection_name)

    def index(self, chunks: list[Chunk]) -> int:
        collection = self.client.collections.get(self.collection_name)
        with collection.batch.dynamic() as batch:
            for chunk in chunks:
                batch.add_object(
                    properties={
                        "text": chunk.text,
                        "section": chunk.section,
                        "source_id": chunk.source_id,
                        "chunk_id": chunk.chunk_id,
                    }
                )
        return len(chunks)

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        collection = self.client.collections.get(self.collection_name)
        result = collection.query.near_text(query=query, limit=k)
        chunks: list[Chunk] = []
        for obj in getattr(result, "objects", []) or []:
            props = obj.properties or {}
            chunks.append(
                Chunk(
                    chunk_id=props.get("chunk_id", ""),
                    source_id=props.get("source_id", ""),
                    section=props.get("section", "BODY"),
                    text=props.get("text", ""),
                )
            )
        return chunks
