"""Configuration and reporting for ingestion pipeline."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any


@dataclass
class IngestionConfig:
    """Configuration for the Graph RAG ingestion pipeline."""

    # Source
    source_dir: str
    recursive: bool = False

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Extraction
    anthropic_api_key: Optional[str] = None
    extraction_model: str = "claude-sonnet-4-20250514"
    max_concurrent_extractions: int = 5
    entity_types: List[str] = field(default_factory=lambda: [
        "PERSON", "COMPANY", "ORGANIZATION",
        "CONCEPT", "TECHNOLOGY", "LOCATION",
        "PRODUCT", "EVENT", "DATE"
    ])

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"
    neo4j_database: str = "neo4j"

    # Topics (optional)
    topic_definitions: Optional[Dict[str, List[str]]] = None


@dataclass
class IngestionReport:
    """Report of ingestion pipeline execution."""

    documents_loaded: int = 0
    chunks_created: int = 0
    entities_extracted: int = 0
    relationships_extracted: int = 0
    graph_stats: Optional[Dict[str, Any]] = None
    errors: List[str] = field(default_factory=list)
    duration_seconds: float = 0.0

    def __str__(self) -> str:
        """Format report as readable string."""
        lines = [
            "=" * 60,
            "GRAPH RAG INGESTION REPORT",
            "=" * 60,
            f"Documents Loaded:       {self.documents_loaded}",
            f"Chunks Created:         {self.chunks_created}",
            f"Entities Extracted:     {self.entities_extracted}",
            f"Relationships Extracted: {self.relationships_extracted}",
            f"Duration:               {self.duration_seconds:.2f}s",
        ]

        if self.graph_stats:
            lines.append("\nGraph Statistics:")
            for key, value in self.graph_stats.items():
                lines.append(f"  {key}: {value}")

        if self.errors:
            lines.append(f"\nErrors ({len(self.errors)}):")
            for error in self.errors[:5]:  # Show first 5 errors
                lines.append(f"  - {error}")
            if len(self.errors) > 5:
                lines.append(f"  ... and {len(self.errors) - 5} more")

        lines.append("=" * 60)
        return "\n".join(lines)
