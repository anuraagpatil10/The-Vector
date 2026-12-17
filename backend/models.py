from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class VectorItem:
    id: int
    metadata: str
    category: str
    emb: List[float]


@dataclass
class DocItem:
    id: int
    title: str
    text: str
    emb: List[float]


@dataclass
class Hit:
    id: int
    meta: str
    cat: str
    emb: List[float]
    dist: float


@dataclass
class SearchOut:
    hits: List[Hit]
    us: int
    algo: str
    metric: str


@dataclass
class BenchOut:
    bf_us: int
    kd_us: int
    hnsw_us: int
    n: int


@dataclass
class GraphNode:
    id: int
    metadata: str
    category: str
    max_lyr: int


@dataclass
class GraphEdge:
    src: int
    dst: int
    lyr: int


@dataclass
class GraphInfo:
    top_layer: int
    node_count: int
    nodes_per_layer: List[int] = field(default_factory=list)
    edges_per_layer: List[int] = field(default_factory=list)
    nodes: List[GraphNode] = field(default_factory=list)
    edges: List[GraphEdge] = field(default_factory=list)
