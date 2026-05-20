"""Neo4j graph traversal for community-style context summaries."""

from __future__ import annotations

from typing import Any

_TRAVERSAL_CYPHER = """
MATCH (seed)
WHERE seed.id IN $seed_ids OR seed.name IN $seed_ids
MATCH path = (seed)-[*1..2]-(neighbor)
RETURN seed.name AS seed_name,
       labels(seed) AS seed_labels,
       [rel IN relationships(path) | type(rel)] AS rel_types,
       neighbor.name AS neighbor_name,
       labels(neighbor) AS neighbor_labels
LIMIT 50
"""


class GraphTraverser:
    """Walks 1- to 2-hop neighborhoods from seed entities to build context."""

    def __init__(self, neo4j_driver: Any) -> None:
        self.driver = neo4j_driver

    def community_summaries(self, seed_entities: list[str]) -> list[str]:
        if not seed_entities:
            return []
        with self.driver.session() as session:
            result = session.run(_TRAVERSAL_CYPHER, seed_ids=seed_entities)
            records = list(result)

        summaries: list[str] = []
        for r in records:
            seed_name = r["seed_name"]
            seed_labels = "/".join(r["seed_labels"] or [])
            neighbor_name = r["neighbor_name"]
            neighbor_labels = "/".join(r["neighbor_labels"] or [])
            rel_chain = " -> ".join(r["rel_types"] or [])
            summaries.append(
                f"({seed_labels}:{seed_name}) -[{rel_chain}]-> ({neighbor_labels}:{neighbor_name})"
            )
        return summaries
