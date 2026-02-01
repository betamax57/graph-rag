"""Entity and relationship data models."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class Entity:
    """Represents an extracted entity."""

    name: str
    type: str
    source_chunk_ids: List[str] = field(default_factory=list)

    def __post_init__(self):
        """Normalize entity name to lowercase."""
        self.name = self.name.lower().strip()


@dataclass
class Relationship:
    """Represents a relationship between two entities."""

    source_entity: str
    target_entity: str
    type: str
    source_chunk_id: str = ""

    def __post_init__(self):
        """Normalize entity names."""
        self.source_entity = self.source_entity.lower().strip()
        self.target_entity = self.target_entity.lower().strip()


@dataclass
class ExtractionResult:
    """Contains extraction results for a chunk."""

    chunk_id: str
    entities: List[Entity] = field(default_factory=list)
    relationships: List[Relationship] = field(default_factory=list)
    raw_response: str = ""
