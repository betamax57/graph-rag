"""Text chunking using LangChain's RecursiveCharacterTextSplitter."""

import hashlib
from pathlib import Path
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document as LangChainDocument

from models.document import RawDocument, Chunk


class LangChainTextChunker:
    """Wrapper around LangChain's RecursiveCharacterTextSplitter."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        """
        Initialize the text chunker.

        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between consecutive chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Create LangChain text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

    def chunk_all(self, documents: List[RawDocument]) -> List[Chunk]:
        """Process all documents and return flat list of chunks."""
        chunks = []
        for document in documents:
            doc_chunks = self.chunk_document(document)
            chunks.extend(doc_chunks)
        return chunks

    def chunk_document(self, document: RawDocument) -> List[Chunk]:
        """
        Split a document into chunks using LangChain.

        Args:
            document: RawDocument to chunk

        Returns:
            List of Chunk objects
        """
        # Convert our RawDocument to LangChain Document
        langchain_doc = LangChainDocument(
            page_content=document.content,
            metadata={
                "filename": document.filename,
                "filepath": document.filepath,
                **document.metadata
            }
        )

        # Use LangChain to split
        langchain_chunks = self.text_splitter.split_documents([langchain_doc])

        # Convert LangChain Documents back to our Chunk model
        chunks = []
        for chunk_index, lc_chunk in enumerate(langchain_chunks):
            chunk_id = self._generate_chunk_id(
                document_id=document.metadata["id"],
                chunk_index=chunk_index,
                content=lc_chunk.page_content
            )

            # Create our Chunk object
            chunk = Chunk(
                id=chunk_id,
                content=lc_chunk.page_content,
                document_id=document.metadata["id"],
                chunk_index=chunk_index,
                metadata={
                    **lc_chunk.metadata,
                    "chunk_index": chunk_index,
                    "document_id": document.metadata["id"]
                },
                char_start=0,  # LangChain doesn't track char positions
                char_end=len(lc_chunk.page_content)
            )
            chunks.append(chunk)

        return chunks

    def _generate_chunk_id(
        self,
        document_id: str,
        chunk_index: int,
        content: str
    ) -> str:
        """Generate deterministic chunk ID using hash."""
        content_hash = hashlib.md5(content.encode()).hexdigest()[:8]
        return f"{Path(document_id).stem}_chunk{chunk_index}_{content_hash}"
