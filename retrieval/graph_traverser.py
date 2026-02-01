"""Graph traversal logic for finding related entities in Neo4j."""

from typing import List, Dict
from neo4j import Driver


class GraphTraverser:
    """Traverse Neo4j knowledge graph to find related entities."""

    def __init__(self, driver: Driver, database: str = "neo4j"):
        """Initialize graph traverser.

        Args:
            driver: Neo4j driver instance
            database: Neo4j database name
        """
        self.driver = driver
        self.database = database

    def find_related_entities(
        self,
        query_entities: List[str],
        max_hops: int = 2,
        max_entities: int = 20
    ) -> Dict[str, int]:
        """Find entities related to query entities within max_hops.

        Args:
            query_entities: List of entity names from query
            max_hops: Maximum graph traversal depth
            max_entities: Maximum number of related entities to return

        Returns:
            Dictionary mapping entity name to hop distance from query entities
        """
        if not query_entities:
            return {}

        query = f"""
        MATCH (start:Entity)
        WHERE start.name IN $query_entities
           OR any(qe IN $query_entities WHERE start.name CONTAINS qe)
        MATCH path = (start)-[:RELATED_TO*1..{max_hops}]-(related:Entity)
        RETURN DISTINCT related.name as name,
               related.mention_count as mention_count,
               min(length(path)) as distance
        ORDER BY distance ASC, mention_count DESC
        LIMIT $max_entities
        """

        with self.driver.session(database=self.database) as session:
            result = session.run(
                query,
                query_entities=query_entities,
                max_entities=max_entities
            )

            related_entities = {}
            for record in result:
                name = record["name"]
                distance = record["distance"]
                related_entities[name] = distance

            return related_entities

    def get_entity_prominence(self, entity_names: List[str]) -> Dict[str, int]:
        """Get mention counts for entities (used in ranking).

        Args:
            entity_names: List of entity names

        Returns:
            Dictionary mapping entity name to mention count
        """
        if not entity_names:
            return {}

        query = """
        MATCH (e:Entity)
        WHERE e.name IN $entity_names
        RETURN e.name as name, e.mention_count as mention_count
        """

        with self.driver.session(database=self.database) as session:
            result = session.run(query, entity_names=entity_names)

            prominence = {}
            for record in result:
                name = record["name"]
                count = record["mention_count"] or 1  # Default to 1 if None
                prominence[name] = count

            return prominence
