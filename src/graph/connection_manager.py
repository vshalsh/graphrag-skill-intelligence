"""Pooled connections to Neo4j and Weaviate."""

from __future__ import annotations

import os
from urllib.parse import urlparse

from neo4j import GraphDatabase


class InfrastructureConnectionManager:
    """Manages secure, pooled connections to both Neo4j and Weaviate clusters."""

    def __init__(self) -> None:
        self.neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.neo4j_user = os.getenv("NEO4J_USERNAME", "neo4j")
        self.neo4j_password = os.getenv("NEO4J_PASSWORD", "CHANGE_ME_BEFORE_USE")
        self.weaviate_url = os.getenv("WEAVIATE_URL", "http://localhost:8080")

        self._neo4j_driver = None
        self._weaviate_client = None

    def get_neo4j_driver(self):
        if self._neo4j_driver is None:
            self._neo4j_driver = GraphDatabase.driver(
                self.neo4j_uri,
                auth=(self.neo4j_user, self.neo4j_password),
            )
        return self._neo4j_driver

    def get_weaviate_client(self):
        if self._weaviate_client is None:
            import weaviate

            parsed = urlparse(self.weaviate_url)
            host = parsed.hostname or "localhost"
            http_port = parsed.port or 8080
            self._weaviate_client = weaviate.connect_to_custom(
                http_host=host,
                http_port=http_port,
                http_secure=parsed.scheme == "https",
                grpc_host=host,
                grpc_port=50051,
                grpc_secure=False,
            )
        return self._weaviate_client

    def close_connections(self) -> None:
        if self._neo4j_driver is not None:
            self._neo4j_driver.close()
            self._neo4j_driver = None
            print("[INFO] Neo4j connection pool gracefully closed.")
        if self._weaviate_client is not None:
            self._weaviate_client.close()
            self._weaviate_client = None
            print("[INFO] Weaviate client gracefully closed.")
