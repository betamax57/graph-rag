"""Main retrieval pipeline orchestrating all components."""

import time
from typing import Optional
from neo4j import GraphDatabase

from retrieval.config import RetrievalConfig, RetrievalResult
from retrieval.query_extractor import QueryEntityExtractor
from retrieval.graph_traverser import GraphTraverser
from retrieval.chunk_retriever import ChunkRetriever
from retrieval.ranker import GraphBasedRanker


class GraphRetrievalPipeline:
    """Complete graph-based retrieval pipeline."""

    def __init__(self, config: RetrievalConfig):
        """Initialize the retrieval pipeline.

        Args:
            config: Retrieval configuration
        """
        self.config = config

        # Initialize Neo4j driver
        self.driver = GraphDatabase.driver(
            config.neo4j_uri,
            auth=(config.neo4j_user, config.neo4j_password)
        )

        # Initialize components
        self.extractor = QueryEntityExtractor(
            model=config.extraction_model,
            api_key=config.anthropic_api_key
        )
        self.traverser = GraphTraverser(
            driver=self.driver,
            database=config.neo4j_database
        )
        self.retriever = ChunkRetriever(
            driver=self.driver,
            database=config.neo4j_database
        )
        self.ranker = GraphBasedRanker(config=config)

    def retrieve(self, query: str, verbose: bool = False) -> RetrievalResult:
        """Retrieve and rank relevant chunks for a query.

        Args:
            query: User query string
            verbose: Whether to print progress information

        Returns:
            RetrievalResult with ranked chunks and metadata
        """
        start_time = time.time()

        if verbose:
            print(f"\n🔍 Processing query: {query}")

        # Step 1: Extract entities from query
        if verbose:
            print("📝 Extracting entities from query...")

        entity_dicts = self.extractor.extract(query)
        query_entities = [e["name"] for e in entity_dicts]

        if verbose:
            print(f"   Found {len(query_entities)} entities: {', '.join(query_entities)}")

        if not query_entities:
            if verbose:
                print("⚠️  No entities extracted from query. Returning empty result.")
            return RetrievalResult(
                query=query,
                query_entities=[],
                related_entities={},
                chunks=[],
                retrieval_time_seconds=time.time() - start_time,
                total_chunks_considered=0
            )

        # Step 2: Traverse graph to find related entities
        if verbose:
            print(f"🕸️  Traversing graph (max {self.config.max_graph_hops} hops)...")

        related_entities = self.traverser.find_related_entities(
            query_entities=query_entities,
            max_hops=self.config.max_graph_hops,
            max_entities=self.config.max_related_entities
        )

        if verbose:
            print(f"   Found {len(related_entities)} related entities")

        # Step 3: Get entity prominence scores
        all_entities = list(set(query_entities) | set(related_entities.keys()))
        entity_prominence = self.traverser.get_entity_prominence(all_entities)

        if verbose:
            print(f"📊 Retrieved prominence scores for {len(entity_prominence)} entities")

        # Step 4: Retrieve chunks mentioning query + related entities
        if verbose:
            print(f"📚 Retrieving chunks (max {self.config.max_chunks_per_entity})...")

        chunks = self.retriever.get_chunks_for_entities(
            entity_names=all_entities,
            max_chunks=self.config.max_chunks_per_entity
        )

        if verbose:
            print(f"   Retrieved {len(chunks)} candidate chunks")

        if not chunks:
            if verbose:
                print("⚠️  No chunks found. Returning empty result.")
            return RetrievalResult(
                query=query,
                query_entities=query_entities,
                related_entities=related_entities,
                chunks=[],
                retrieval_time_seconds=time.time() - start_time,
                total_chunks_considered=0
            )

        # Step 5: Rank chunks using graph-based scoring
        if verbose:
            print("🎯 Ranking chunks by relevance...")

        scored_chunks = self.ranker.score_chunks(
            chunks=chunks,
            query_entities=query_entities,
            related_entities=related_entities,
            entity_prominence=entity_prominence
        )

        # Take top-k results
        top_chunks = scored_chunks[:self.config.top_k]

        if verbose:
            print(f"✅ Returning top {len(top_chunks)} results")

        retrieval_time = time.time() - start_time

        return RetrievalResult(
            query=query,
            query_entities=query_entities,
            related_entities=related_entities,
            chunks=top_chunks,
            retrieval_time_seconds=retrieval_time,
            total_chunks_considered=len(chunks)
        )

    def close(self):
        """Close Neo4j driver connection."""
        self.driver.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
