"""Pydantic models for graph extraction results."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

NodeLabel = Literal["Professional", "Skill", "Project"]
EdgeType = Literal["HAS_SKILL", "WORKED_ON", "REQUIRES_SKILL"]


class Node(BaseModel):
    id: str
    label: NodeLabel
    properties: dict[str, Any] = Field(default_factory=dict)


class Edge(BaseModel):
    source_id: str
    target_id: str
    type: EdgeType
    properties: dict[str, Any] = Field(default_factory=dict)


class ExtractionResult(BaseModel):
    nodes: list[Node] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
