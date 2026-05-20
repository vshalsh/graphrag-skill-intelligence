"""Shared pytest fixtures: mocked Neo4j, Weaviate, and Ollama."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def mock_neo4j_driver():
    """A MagicMock that mimics neo4j.Driver with a context-managed session."""

    driver = MagicMock(name="Neo4jDriver")
    session = MagicMock(name="Neo4jSession")

    session.__enter__ = MagicMock(return_value=session)
    session.__exit__ = MagicMock(return_value=False)
    driver.session = MagicMock(return_value=session)

    # By default, `session.run(...)` returns an empty result list.
    session.run = MagicMock(return_value=iter([]))
    return driver


@pytest.fixture
def mock_weaviate_client():
    """A MagicMock that mimics the weaviate-client v4 collections API."""

    client = MagicMock(name="WeaviateClient")
    collections = MagicMock(name="Collections")
    collection = MagicMock(name="Collection")

    # `collections.exists` is False the first time so create() is called.
    collections.exists = MagicMock(return_value=False)
    collections.create = MagicMock(return_value=collection)
    collections.get = MagicMock(return_value=collection)
    client.collections = collections

    # Batch context manager
    batch = MagicMock(name="Batch")
    batch.__enter__ = MagicMock(return_value=batch)
    batch.__exit__ = MagicMock(return_value=False)
    batch.add_object = MagicMock()
    collection.batch.dynamic = MagicMock(return_value=batch)

    # near_text returns an object with `.objects = []`
    collection.query.near_text = MagicMock(
        return_value=SimpleNamespace(objects=[])
    )

    return client


@pytest.fixture
def mock_ollama():
    """A MagicMock OllamaClient that returns canned values."""
    llm = MagicMock(name="OllamaClient")
    llm.generate = MagicMock(return_value="canned-answer")
    llm.generate_json = MagicMock(
        return_value={
            "nodes": [
                {"id": "vishal-sharma", "label": "Professional", "properties": {"name": "Vishal Sharma"}},
                {"id": "pyspark", "label": "Skill", "properties": {"name": "PySpark"}},
            ],
            "edges": [
                {
                    "source_id": "vishal-sharma",
                    "target_id": "pyspark",
                    "type": "HAS_SKILL",
                    "properties": {"proficiency_level": "expert"},
                }
            ],
        }
    )
    return llm
