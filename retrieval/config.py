"""Configuration and result models for graph-based retrieval."""

from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class RetrievalConfig:
    """Configuration for graph-based retrieval system."""

    # Neo4j connection (reuse patterns from ingestion)
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"
    neo4j_database: str = "neo4j"

    # Claude API (same as ingestion)
    anthropic_api_key: Optional[str] = None
    extraction_model: str = "claude-sonnet-4-20250514"

    # Retrieval parameters
    top_k: int = 15                     # Number of chunks to return (optimized via evaluation: k=15 achieves 51% recall, 28% precision, 36% F1)
    max_graph_hops: int = 2             # Maximum graph traversal depth
    max_related_entities: int = 20      # Limit related entities
    max_chunks_per_entity: int = 50     # Limit chunks to consider

    # Ranking weights (sum to 1.0)
    entity_match_weight: float = 0.4    # Direct entity matches
    graph_distance_weight: float = 0.3  # Graph proximity
    entity_prominence_weight: float = 0.2  # Entity mention counts
    chunk_density_weight: float = 0.1   # Entities per chunk


@dataclass
class RetrievedChunk:
    """Result model for a single retrieved chunk with scoring breakdown."""

    chunk_id: str
    content: str
    document_id: str
    document_filename: str
    chunk_index: int

    # Scoring components
    score: float
    entity_match_score: float
    graph_distance_score: float
    entity_prominence_score: float
    chunk_density_score: float

    # Matched entities
    matched_entities: List[str]
    all_entities: List[str]

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "document_id": self.document_id,
            "document_filename": self.document_filename,
            "chunk_index": self.chunk_index,
            "score": self.score,
            "entity_match_score": self.entity_match_score,
            "graph_distance_score": self.graph_distance_score,
            "entity_prominence_score": self.entity_prominence_score,
            "chunk_density_score": self.chunk_density_score,
            "matched_entities": self.matched_entities,
            "all_entities": self.all_entities
        }


@dataclass
class RetrievalResult:
    """Complete retrieval result with metadata."""

    query: str
    query_entities: List[str]
    related_entities: Dict[str, int]  # entity -> hop distance
    chunks: List[RetrievedChunk]
    retrieval_time_seconds: float
    total_chunks_considered: int

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "query": self.query,
            "query_entities": self.query_entities,
            "related_entities": self.related_entities,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "retrieval_time_seconds": self.retrieval_time_seconds,
            "total_chunks_considered": self.total_chunks_considered
        }
