"""Ranking logic for scoring and ordering retrieved chunks."""

import math
from typing import List, Dict
from retrieval.config import RetrievalConfig, RetrievedChunk


class GraphBasedRanker:
    """Score and rank chunks using graph-based metrics."""

    def __init__(self, config: RetrievalConfig):
        """Initialize ranker with configuration.

        Args:
            config: Retrieval configuration with ranking weights
        """
        self.config = config

    def score_chunks(
        self,
        chunks: List[Dict],
        query_entities: List[str],
        related_entities: Dict[str, int],
        entity_prominence: Dict[str, int]
    ) -> List[RetrievedChunk]:
        """Score chunks using multiple graph-based metrics.

        Args:
            chunks: Raw chunk data from retriever
            query_entities: Original entities from query
            related_entities: Entity name -> hop distance mapping
            entity_prominence: Entity name -> mention count mapping

        Returns:
            List of RetrievedChunk objects sorted by score (descending)
        """
        scored_chunks = []

        for chunk in chunks:
            # Extract data
            matched_entities = chunk["matched_entities"]
            all_entities = chunk["all_entities"]
            content = chunk["content"]

            # Calculate individual score components
            entity_match = self._entity_match_score(matched_entities, query_entities)
            graph_distance = self._graph_distance_score(matched_entities, related_entities)
            prominence = self._entity_prominence_score(all_entities, entity_prominence)
            density = self._chunk_density_score(all_entities, content)

            # Weighted final score
            final_score = (
                self.config.entity_match_weight * entity_match +
                self.config.graph_distance_weight * graph_distance +
                self.config.entity_prominence_weight * prominence +
                self.config.chunk_density_weight * density
            )

            # Create RetrievedChunk object
            retrieved_chunk = RetrievedChunk(
                chunk_id=chunk["chunk_id"],
                content=content,
                document_id=chunk["document_id"],
                document_filename=chunk["document_filename"],
                chunk_index=chunk["chunk_index"],
                score=final_score,
                entity_match_score=entity_match,
                graph_distance_score=graph_distance,
                entity_prominence_score=prominence,
                chunk_density_score=density,
                matched_entities=matched_entities,
                all_entities=all_entities
            )
            scored_chunks.append(retrieved_chunk)

        # Sort by score (descending)
        scored_chunks.sort(key=lambda x: x.score, reverse=True)
        return scored_chunks

    def _entity_match_score(
        self,
        matched_entities: List[str],
        query_entities: List[str]
    ) -> float:
        """Calculate score based on query entity matches.

        Args:
            matched_entities: Entities in this chunk that match query
            query_entities: Original entities from query

        Returns:
            Score between 0.0 and 1.0
        """
        if not query_entities:
            return 0.0

        # Count how many query entities appear in chunk
        query_entity_set = set(e.lower() for e in query_entities)
        matched_set = set(e.lower() for e in matched_entities)
        overlap = query_entity_set.intersection(matched_set)

        return len(overlap) / len(query_entity_set)

    def _graph_distance_score(
        self,
        matched_entities: List[str],
        related_entities: Dict[str, int]
    ) -> float:
        """Calculate score based on graph proximity.

        Entities closer in the graph (fewer hops) score higher.

        Args:
            matched_entities: Entities in this chunk
            related_entities: Entity -> hop distance mapping

        Returns:
            Score between 0.0 and 1.0
        """
        if not matched_entities:
            return 0.0

        # Calculate distance score for each matched entity
        distance_scores = []
        for entity in matched_entities:
            entity_lower = entity.lower()
            if entity_lower in related_entities:
                distance = related_entities[entity_lower]
                # Exponential decay: closer entities score higher
                score = math.exp(-distance * 0.5)
                distance_scores.append(score)

        if not distance_scores:
            return 0.0

        # Average distance score
        return sum(distance_scores) / len(distance_scores)

    def _entity_prominence_score(
        self,
        all_entities: List[str],
        entity_prominence: Dict[str, int]
    ) -> float:
        """Calculate score based on entity mention counts.

        More frequently mentioned entities in the corpus are more prominent.

        Args:
            all_entities: All entities in this chunk
            entity_prominence: Entity -> mention count mapping

        Returns:
            Score between 0.0 and 1.0
        """
        if not all_entities:
            return 0.0

        # Sum log of mention counts
        prominence_sum = 0.0
        for entity in all_entities:
            entity_lower = entity.lower()
            mention_count = entity_prominence.get(entity_lower, 1)
            prominence_sum += math.log(mention_count + 1)

        # Normalize by maximum possible score
        # Assume max mention count of 100 per entity as normalization factor
        max_possible = len(all_entities) * math.log(101)
        if max_possible == 0:
            return 0.0

        return min(1.0, prominence_sum / max_possible)

    def _chunk_density_score(
        self,
        all_entities: List[str],
        content: str
    ) -> float:
        """Calculate score based on entity density.

        Chunks with more entities per unit of text may be more information-dense.

        Args:
            all_entities: All entities in this chunk
            content: Full chunk text content

        Returns:
            Score between 0.0 and 1.0
        """
        if not content:
            return 0.0

        # Calculate entities per 100 characters
        content_length = len(content)
        entity_count = len(all_entities)

        # Normalize to per-100-chars
        density = (entity_count / content_length) * 100

        # Cap at 1.0 (assume max density of 5 entities per 100 chars)
        max_density = 5.0
        return min(1.0, density / max_density)
