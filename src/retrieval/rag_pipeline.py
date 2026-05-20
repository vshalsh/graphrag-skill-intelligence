"""End-to-end GraphRAG query orchestration."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.llm.ollama_client import OllamaClient
    from src.retrieval.graph_traverser import GraphTraverser
    from src.vectorization.embedder import Embedder

_CAPITALIZED_PHRASE_RE = re.compile(r"\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*)\b")

_SYSTEM_PROMPT = (
    "You are a corporate knowledge assistant. Answer the user's question using "
    "ONLY the supplied document chunks and graph context. If the evidence is "
    "insufficient, say so explicitly."
)


class GraphRAGPipeline:
    """Chains vector retrieval + graph traversal + LLM answer generation."""

    def __init__(
        self,
        llm: "OllamaClient",
        embedder: "Embedder",
        traverser: "GraphTraverser",
        top_k: int = 5,
    ) -> None:
        self.llm = llm
        self.embedder = embedder
        self.traverser = traverser
        self.top_k = top_k

    def query(self, question: str) -> str:
        chunks = self.embedder.search(question, k=self.top_k)
        entities = self._candidate_entities(chunks)
        summaries = self.traverser.community_summaries(entities)
        prompt = self._build_prompt(question, chunks, summaries)
        return self.llm.generate(prompt, system=_SYSTEM_PROMPT)

    def _candidate_entities(self, chunks) -> list[str]:
        seen: set[str] = set()
        ordered: list[str] = []
        for chunk in chunks:
            for match in _CAPITALIZED_PHRASE_RE.findall(chunk.text):
                if match not in seen:
                    seen.add(match)
                    ordered.append(match)
        return ordered[:10]

    def _build_prompt(self, question: str, chunks, summaries: list[str]) -> str:
        chunk_block = "\n\n".join(
            f"[chunk {i + 1} | section={c.section}]\n{c.text}"
            for i, c in enumerate(chunks)
        ) or "(no semantically matching chunks were found)"
        graph_block = "\n".join(f"- {s}" for s in summaries) or "(no graph context)"
        return (
            f"Question: {question}\n\n"
            f"=== Retrieved Chunks ===\n{chunk_block}\n\n"
            f"=== Graph Context ===\n{graph_block}\n\n"
            "Provide a concise, evidence-grounded answer."
        )
