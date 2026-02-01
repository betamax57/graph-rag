"""Entity and relationship extraction using LangChain + Anthropic."""

import json
from typing import List, Optional, Callable

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from models.document import Chunk
from models.extraction import Entity, Relationship, ExtractionResult


# Extraction prompt template
ENTITY_EXTRACTION_PROMPT = """Extract entities and relationships from this text.

Text:
{text}

Source: {source_file}

Extract:
1. ENTITIES: Important named entities (companies, people, concepts, financial terms)
2. RELATIONSHIPS: How entities relate to each other

Return a JSON object with this exact structure:
{{
  "entities": [
    {{"name": "entity name (lowercase)", "type": "COMPANY|PERSON|CONCEPT|TECHNOLOGY|ORGANIZATION|LOCATION|PRODUCT"}},
    ...
  ],
  "relationships": [
    {{"source": "entity1", "target": "entity2", "type": "RELATIONSHIP_TYPE"}},
    ...
  ]
}}

Relationship types: WORKS_FOR, OWNS, MANAGES, RELATED_TO, COMPETES_WITH, PARTNERS_WITH, PART_OF, LOCATED_IN, CREATED_BY

Focus on the most important entities and relationships. Return ONLY the JSON, no other text."""


class EntityExtractor:
    """Uses LangChain + Claude to extract entities and relationships from text chunks."""

    def __init__(
        self,
        anthropic_api_key: str,
        model: str = "claude-sonnet-4-20250514",
        entity_types: Optional[List[str]] = None
    ):
        """
        Initialize the entity extractor.

        Args:
            anthropic_api_key: Anthropic API key
            model: Claude model to use
            entity_types: List of entity types to extract
        """
        self.anthropic_api_key = anthropic_api_key
        self.model = model
        self.entity_types = entity_types or [
            "PERSON", "COMPANY", "ORGANIZATION",
            "CONCEPT", "TECHNOLOGY", "LOCATION", "PRODUCT"
        ]
        self.chain = self._create_chain()

    def _create_chain(self):
        """Create LangChain extraction chain."""
        prompt = ChatPromptTemplate.from_template(ENTITY_EXTRACTION_PROMPT)
        llm = ChatAnthropic(
            model=self.model,
            temperature=0.0,
            anthropic_api_key=self.anthropic_api_key
        )
        return prompt | llm | StrOutputParser()

    def extract_from_chunk(self, chunk: Chunk) -> ExtractionResult:
        """
        Extract entities and relationships from a single chunk.

        Args:
            chunk: Text chunk to process

        Returns:
            ExtractionResult with entities and relationships
        """
        try:
            response = self.chain.invoke({
                "text": chunk.content[:3000],
                "source_file": chunk.metadata.get("filename", "Unknown")
            })

            # Clean markdown code blocks if present
            response = response.strip()
            if response.startswith("```json"):
                response = response[7:]
            if response.startswith("```"):
                response = response[3:]
            if response.endswith("```"):
                response = response[:-3]

            result = json.loads(response.strip())

            entities = [
                Entity(
                    name=e.get("name", "").lower().strip(),
                    type=e.get("type", "CONCEPT"),
                    source_chunk_ids=[chunk.id]
                )
                for e in result.get("entities", [])
                if e.get("name")
            ]

            relationships = [
                Relationship(
                    source_entity=r.get("source", "").lower().strip(),
                    target_entity=r.get("target", "").lower().strip(),
                    type=r.get("type", "RELATED_TO"),
                    source_chunk_id=chunk.id
                )
                for r in result.get("relationships", [])
                if r.get("source") and r.get("target")
            ]

            return ExtractionResult(
                chunk_id=chunk.id,
                entities=entities,
                relationships=relationships,
                raw_response=response
            )

        except Exception as e:
            print(f"Warning: Extraction failed for {chunk.id}: {e}")
            return ExtractionResult(chunk_id=chunk.id)

    def extract_batch(
        self,
        chunks: List[Chunk],
        max_concurrent: int = 5,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> List[ExtractionResult]:
        """
        Process chunks sequentially (LangChain handles batching internally).

        Args:
            chunks: List of chunks to process
            max_concurrent: Unused (kept for compatibility)
            progress_callback: Optional callback(current, total)

        Returns:
            List of ExtractionResults
        """
        results = []
        total = len(chunks)

        for i, chunk in enumerate(chunks):
            result = self.extract_from_chunk(chunk)
            results.append(result)

            if progress_callback:
                progress_callback(i + 1, total)

        return results
