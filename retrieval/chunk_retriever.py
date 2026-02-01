"""Retrieve document chunks from Neo4j knowledge graph."""

from typing import List, Dict
from neo4j import Driver


class ChunkRetriever:
    """Retrieve chunks that mention specific entities from Neo4j."""

    def __init__(self, driver: Driver, database: str = "neo4j"):
        """Initialize chunk retriever.

        Args:
            driver: Neo4j driver instance
            database: Neo4j database name
        """
        self.driver = driver
        self.database = database

    def get_chunks_for_entities(
        self,
        entity_names: List[str],
        max_chunks: int = 50
    ) -> List[Dict]:
        """Retrieve chunks that mention any of the given entities.

        Args:
            entity_names: List of entity names to search for
            max_chunks: Maximum number of chunks to retrieve

        Returns:
            List of chunk dictionaries with metadata and matched entities
        """
        if not entity_names:
            return []

        query = """
        MATCH (c:Chunk)-[:MENTIONS]->(e:Entity)
        WHERE e.name IN $entity_names
        WITH c, collect(DISTINCT e.name) as matched_entities, count(e) as match_count
        MATCH (d:Document)-[:CONTAINS]->(c)
        MATCH (c)-[:MENTIONS]->(all_e:Entity)
        WITH c, d, matched_entities, match_count,
             collect(DISTINCT all_e.name) as all_entities
        RETURN c.id as chunk_id,
               c.content as content,
               c.chunk_index as chunk_index,
               c.document_id as document_id,
               d.filename as document_filename,
               matched_entities,
               all_entities,
               match_count,
               size(all_entities) as total_entity_count
        ORDER BY match_count DESC, total_entity_count DESC
        LIMIT $max_chunks
        """

        with self.driver.session(database=self.database) as session:
            result = session.run(
                query,
                entity_names=entity_names,
                max_chunks=max_chunks
            )

            chunks = []
            for record in result:
                chunk = {
                    "chunk_id": record["chunk_id"],
                    "content": record["content"],
                    "chunk_index": record["chunk_index"],
                    "document_id": record["document_id"],
                    "document_filename": record["document_filename"],
                    "matched_entities": record["matched_entities"],
                    "all_entities": record["all_entities"],
                    "match_count": record["match_count"],
                    "total_entity_count": record["total_entity_count"]
                }
                chunks.append(chunk)

            return chunks
