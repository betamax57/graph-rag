"""Document and chunk data models."""

from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class RawDocument:
    """Represents a raw document loaded from a file."""

    content: str
    filename: str
    filepath: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Generate a unique document ID."""
        if "id" not in self.metadata:
            # Use filepath as unique identifier
            self.metadata["id"] = self.filepath


@dataclass
class Chunk:
    """Represents a chunk of text from a document."""

    id: str
    content: str
    document_id: str
    chunk_index: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    char_start: int = 0
    char_end: int = 0

    def __post_init__(self):
        """Ensure metadata includes chunk-specific info."""
        self.metadata["chunk_index"] = self.chunk_index
        self.metadata["document_id"] = self.document_id
