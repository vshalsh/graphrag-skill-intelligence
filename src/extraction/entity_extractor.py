"""LLM-driven entity and relationship extraction."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from src.extraction.schemas import ExtractionResult
from src.ingestion.chunking import Chunk
from src.llm.ollama_client import OllamaClient

_SYSTEM_PROMPT = (
    "You are an extraction engine. Read the document chunk and return a strict "
    "JSON object with two arrays, 'nodes' and 'edges', matching the schema "
    "provided. Do not invent entities that are not present in the text. Use "
    "lowercase-hyphenated identifiers (e.g., 'vishal-sharma', 'pyspark')."
)


class EntityExtractor:
    """Extracts Nodes and Edges from text chunks using an Ollama-backed LLM."""

    def __init__(self, llm: OllamaClient, schema_path: str | Path) -> None:
        self.llm = llm
        self.schema = json.loads(Path(schema_path).read_text())

    def extract(self, chunk: Chunk) -> ExtractionResult:
        prompt = self._build_prompt(chunk.text)
        raw = self.llm.generate_json(prompt, system=_SYSTEM_PROMPT)
        try:
            return ExtractionResult.model_validate(raw)
        except ValidationError:
            return ExtractionResult()

    def _build_prompt(self, text: str) -> str:
        labels = [n["label"] for n in self.schema["node_labels"]]
        rels = [r["type"] for r in self.schema["relationship_types"]]
        return (
            f"Allowed node labels: {labels}\n"
            f"Allowed edge types: {rels}\n"
            "Return JSON of the form:\n"
            '{"nodes": [{"id": str, "label": str, "properties": {}}], '
            '"edges": [{"source_id": str, "target_id": str, "type": str, "properties": {}}]}\n\n'
            f"Document chunk:\n---\n{text}\n---"
        )
