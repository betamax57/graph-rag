"""Neo4j graph construction and management."""

from typing import List, Dict, Any, Optional
from neo4j import GraphDatabase, Driver
from collections import defaultdict

from models.document import RawDocument, Chunk
from models.extraction import Entity, Relationship, ExtractionResult


class GraphBuilder:
    """Constructs and manages the Neo4j knowledge graph."""

    def __init__(
        self,
        neo4j_uri: str,
        neo4j_user: str,
        neo4j_password: str,
        database: str = "neo4j"
    ):
        """
        Initialize the graph builder.

        Args:
            neo4j_uri: Neo4j connection URI (e.g., bolt://localhost:7687)
            neo4j_user: Neo4j username
            neo4j_password: Neo4j password
            database: Database name
        """
        self.driver = GraphDatabase.driver(
            neo4j_uri,
            auth=(neo4j_user, neo4j_password)
        )
        self.database = database

    def close(self):
        """Close the database connection."""
        self.driver.close()

    def setup_schema(self):
        """Create constraints and indexes for optimal performance."""
        with self.driver.session(database=self.database) as session:
            # Constraints (unique identifiers)
            constraints = [
                "CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
                "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
                "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
                "CREATE CONSTRAINT topic_name IF NOT EXISTS FOR (t:Topic) REQUIRE t.name IS UNIQUE",
            ]

            for constraint in constraints:
                try:
                    session.run(constraint)
                except Exception as e:
                    # Constraint might already exist
                    pass

            # Indexes for performance
            indexes = [
                "CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.type)",
                "CREATE INDEX chunk_document IF NOT EXISTS FOR (c:Chunk) ON (c.document_id)",
            ]

            for index in indexes:
                try:
                    session.run(index)
                except Exception as e:
                    pass

        print("Schema setup complete")

    def clear_graph(self):
        """Remove all nodes and relationships (fresh start)."""
        with self.driver.session(database=self.database) as session:
            session.run("MATCH (n) DETACH DELETE n")
        print("Graph cleared")

    def build_from_extractions(
        self,
        documents: List[RawDocument],
        chunks: List[Chunk],
        extractions: List[ExtractionResult],
        progress_callback: Optional[callable] = None
    ):
        """
        Build the complete graph from extractions.

        Args:
            documents: List of source documents
            chunks: List of text chunks
            extractions: Extraction results
            progress_callback: Optional progress callback
        """
        print("Building graph...")

        # Step 1: Create document nodes
        print("  Creating document nodes...")
        self._create_document_nodes(documents)

        # Step 2: Create chunk nodes
        print("  Creating chunk nodes...")
        self._create_chunk_nodes(chunks)

        # Step 3: Create entity nodes
        print("  Creating entity nodes...")
        self._create_entity_nodes(extractions)

        # Step 4: Create relationships
        print("  Creating relationships...")
        self._create_relationships(extractions)

        print("Graph construction complete")

    def _create_document_nodes(self, documents: List[RawDocument]):
        """Batch create document nodes."""
        with self.driver.session(database=self.database) as session:
            query = """
            UNWIND $documents AS doc
            MERGE (d:Document {id: doc.id})
            SET d.filename = doc.filename,
                d.filepath = doc.filepath,
                d.title = doc.title,
                d.created_at = doc.created_at,
                d.modified_at = doc.modified_at
            """

            doc_data = [
                {
                    "id": doc.metadata.get("id", doc.filepath),
                    "filename": doc.filename,
                    "filepath": doc.filepath,
                    "title": doc.metadata.get("title", doc.filename),
                    "created_at": doc.metadata.get("created_at"),
                    "modified_at": doc.metadata.get("modified_at"),
                }
                for doc in documents
            ]

            session.run(query, documents=doc_data)

    def _create_chunk_nodes(self, chunks: List[Chunk]):
        """Batch create chunk nodes with document relationships."""
        batch_size = 100

        with self.driver.session(database=self.database) as session:
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i + batch_size]

                query = """
                UNWIND $chunks AS chunk
                MERGE (c:Chunk {id: chunk.id})
                SET c.content = chunk.content,
                    c.chunk_index = chunk.chunk_index,
                    c.char_start = chunk.char_start,
                    c.char_end = chunk.char_end,
                    c.document_id = chunk.document_id
                WITH c, chunk
                MATCH (d:Document {id: chunk.document_id})
                MERGE (d)-[:CONTAINS]->(c)
                """

                chunk_data = [
                    {
                        "id": chunk.id,
                        "content": chunk.content,
                        "chunk_index": chunk.chunk_index,
                        "char_start": chunk.char_start,
                        "char_end": chunk.char_end,
                        "document_id": chunk.document_id,
                    }
                    for chunk in batch
                ]

                session.run(query, chunks=chunk_data)

            # Create NEXT relationships between sequential chunks
            query = """
            MATCH (c1:Chunk), (c2:Chunk)
            WHERE c1.document_id = c2.document_id
            AND c2.chunk_index = c1.chunk_index + 1
            MERGE (c1)-[:NEXT]->(c2)
            """
            session.run(query)

    def _create_entity_nodes(self, extractions: List[ExtractionResult]):
        """
        Create entity nodes with simple deduplication.

        Entities with the same name are merged, combining their properties.
        """
        # Collect and deduplicate entities
        entity_map = defaultdict(lambda: {
            "type": "CONCEPT",
            "source_chunk_ids": set(),
            "mention_count": 0
        })

        for extraction in extractions:
            for entity in extraction.entities:
                key = entity.name
                entity_map[key]["type"] = entity.type
                entity_map[key]["source_chunk_ids"].update(entity.source_chunk_ids)
                entity_map[key]["mention_count"] += 1

        # Batch create
        entities_list = [
            {
                "name": name,
                "type": data["type"],
                "mention_count": data["mention_count"]
            }
            for name, data in entity_map.items()
        ]

        with self.driver.session(database=self.database) as session:
            for i in range(0, len(entities_list), 100):
                batch = entities_list[i:i + 100]
                query = """
                UNWIND $entities AS entity
                MERGE (e:Entity {name: entity.name})
                SET e.type = entity.type,
                    e.mention_count = entity.mention_count
                """
                session.run(query, entities=batch)

        # Create MENTIONS relationships (Chunk -> Entity)
        with self.driver.session(database=self.database) as session:
            for extraction in extractions:
                if not extraction.entities:
                    continue

                query = """
                UNWIND $entities AS entity
                MATCH (c:Chunk {id: $chunk_id})
                MATCH (e:Entity {name: entity.name})
                MERGE (c)-[m:MENTIONS]->(e)
                """

                entity_data = [
                    {"name": e.name}
                    for e in extraction.entities
                ]

                session.run(query, chunk_id=extraction.chunk_id, entities=entity_data)

    def _create_relationships(self, extractions: List[ExtractionResult]):
        """Create relationships between entities."""
        all_relationships = []

        for extraction in extractions:
            for rel in extraction.relationships:
                all_relationships.append({
                    "source": rel.source_entity,
                    "target": rel.target_entity,
                    "type": rel.type,
                    "source_chunk_id": rel.source_chunk_id
                })

        with self.driver.session(database=self.database) as session:
            for i in range(0, len(all_relationships), 100):
                batch = all_relationships[i:i + 100]
                query = """
                UNWIND $relationships AS rel
                MATCH (source:Entity {name: rel.source})
                MATCH (target:Entity {name: rel.target})
                MERGE (source)-[r:RELATED_TO]->(target)
                SET r.type = rel.type,
                    r.source_chunk_id = rel.source_chunk_id
                """
                session.run(query, relationships=batch)

    def assign_topics(self, topic_definitions: Dict[str, List[str]]):
        """
        Assign entities to topics based on keyword matching.

        Args:
            topic_definitions: Dict mapping topic names to keyword lists
                Example: {"Technology": ["software", "ai", "ml"], ...}
        """
        with self.driver.session(database=self.database) as session:
            for topic_name, keywords in topic_definitions.items():
                # Create topic node
                session.run(
                    "MERGE (t:Topic {name: $name})",
                    name=topic_name
                )

                # Match entities by keywords
                for keyword in keywords:
                    query = """
                    MATCH (e:Entity)
                    WHERE toLower(e.name) CONTAINS $keyword
                    MATCH (t:Topic {name: $topic})
                    MERGE (e)-[:BELONGS_TO]->(t)
                    """
                    session.run(query, keyword=keyword.lower(), topic=topic_name)

    def get_statistics(self) -> Dict[str, Any]:
        """Return counts of nodes and relationships by type."""
        with self.driver.session(database=self.database) as session:
            # Node counts
            node_counts = {}
            for label in ["Document", "Chunk", "Entity", "Topic"]:
                result = session.run(f"MATCH (n:{label}) RETURN count(n) as count")
                node_counts[label] = result.single()["count"]

            # Relationship counts
            rel_counts = {}
            for rel_type in ["CONTAINS", "MENTIONS", "RELATED_TO", "NEXT", "BELONGS_TO"]:
                result = session.run(f"MATCH ()-[r:{rel_type}]->() RETURN count(r) as count")
                rel_counts[rel_type] = result.single()["count"]

            # Entity type distribution
            result = session.run("""
                MATCH (e:Entity)
                RETURN e.type as type, count(e) as count
                ORDER BY count DESC
            """)
            entity_types = {record["type"]: record["count"] for record in result}

            return {
                "nodes": node_counts,
                "relationships": rel_counts,
                "entity_types": entity_types
            }
