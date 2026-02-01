"""Markdown document loader."""

import re
from pathlib import Path
from typing import List, Tuple, Dict, Any
import yaml

from models.document import RawDocument


class MarkdownLoader:
    """Loads markdown files and extracts metadata."""

    def __init__(self, source_dir: str, recursive: bool = False):
        """
        Initialize the markdown loader.

        Args:
            source_dir: Directory containing markdown files
            recursive: Whether to search subdirectories
        """
        self.source_dir = Path(source_dir)
        self.recursive = recursive

        if not self.source_dir.exists():
            raise ValueError(f"Source directory does not exist: {source_dir}")

    def load_all(self) -> List[RawDocument]:
        """
        Load all markdown files from the source directory.

        Returns:
            List of RawDocument objects
        """
        documents = []
        pattern = "**/*.md" if self.recursive else "*.md"

        for filepath in self.source_dir.glob(pattern):
            if filepath.is_file():
                try:
                    doc = self._load_file(filepath)
                    documents.append(doc)
                except Exception as e:
                    print(f"Warning: Failed to load {filepath}: {e}")

        return documents

    def _load_file(self, filepath: Path) -> RawDocument:
        """Load a single markdown file."""
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()

        # Extract frontmatter
        metadata, content_without_frontmatter = self._extract_frontmatter(content)

        # Extract title from heading if not in frontmatter
        if "title" not in metadata:
            title = self._extract_title(content_without_frontmatter)
            if title:
                metadata["title"] = title

        # Infer metadata from filename
        filename_metadata = self._infer_metadata_from_filename(filepath.name)
        metadata.update({k: v for k, v in filename_metadata.items() if k not in metadata})

        # Add file statistics
        stat = filepath.stat()
        metadata["created_at"] = stat.st_ctime
        metadata["modified_at"] = stat.st_mtime

        return RawDocument(
            content=content,
            filename=filepath.name,
            filepath=str(filepath.absolute()),
            metadata=metadata
        )

    def _extract_frontmatter(self, content: str) -> Tuple[Dict[str, Any], str]:
        """
        Extract YAML frontmatter from markdown content.

        Returns:
            Tuple of (metadata dict, content without frontmatter)
        """
        frontmatter_pattern = r"^---\s*\n(.*?)\n---\s*\n"
        match = re.match(frontmatter_pattern, content, re.DOTALL)

        if match:
            try:
                yaml_content = match.group(1)
                metadata = yaml.safe_load(yaml_content) or {}
                content_without_frontmatter = content[match.end():]
                return metadata, content_without_frontmatter
            except yaml.YAMLError:
                # Invalid YAML, ignore frontmatter
                pass

        return {}, content

    def _extract_title(self, content: str) -> str:
        """Extract title from first # heading."""
        match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
        if match:
            return match.group(1).strip()
        return ""

    def _infer_metadata_from_filename(self, filename: str) -> Dict[str, str]:
        """
        Extract metadata from filename patterns.

        Patterns:
        - Date: YYYY-MM-DD-title.md
        - Type: type_title.md
        """
        metadata = {}

        # Try to extract date (YYYY-MM-DD pattern)
        date_match = re.match(r"(\d{4}-\d{2}-\d{2})", filename)
        if date_match:
            metadata["date"] = date_match.group(1)

        # Try to extract document type from prefix
        type_match = re.match(r"([a-z]+)_", filename)
        if type_match:
            metadata["type"] = type_match.group(1)

        return metadata
