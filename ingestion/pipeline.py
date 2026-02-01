"""Main pipeline orchestrator for Graph RAG ingestion."""

import time
from typing import Optional

from .config import IngestionConfig, IngestionReport
from .loader import MarkdownLoader
from .chunker import LangChainTextChunker
from .extractor import EntityExtractor
from .graph_builder import GraphBuilder


class GraphRAGIngestionPipeline:
    """Main orchestrator for the Graph RAG ingestion process."""

    def __init__(self, config: IngestionConfig):
        """
        Initialize the pipeline with configuration.

        Args:
            config: IngestionConfig object
        """
        self.config = config
        self.loader = MarkdownLoader(
            config.source_dir,
            recursive=config.recursive
        )
        self.chunker = LangChainTextChunker(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap
        )
        self.extractor = EntityExtractor(
            anthropic_api_key=config.anthropic_api_key,
            model=config.extraction_model,
            entity_types=config.entity_types
        )
        self.graph_builder = GraphBuilder(
            neo4j_uri=config.neo4j_uri,
            neo4j_user=config.neo4j_user,
            neo4j_password=config.neo4j_password,
            database=config.neo4j_database
        )

    def run(
        self,
        clear_existing: bool = True,
        limit_documents: Optional[int] = None,
        limit_chunks: Optional[int] = None
    ) -> IngestionReport:
        """
        Execute the full ingestion pipeline.

        Args:
            clear_existing: Whether to clear existing graph data
            limit_documents: Optional limit on number of documents to process
            limit_chunks: Optional limit on number of chunks to process

        Returns:
            IngestionReport with statistics
        """
        report = IngestionReport()
        start_time = time.time()

        try:
            # Step 1: Load documents
            print("\n" + "=" * 60)
            print("📂 STEP 1: Loading documents...")
            print("=" * 60)
            documents = self.loader.load_all()
            if limit_documents:
                documents = documents[:limit_documents]
            report.documents_loaded = len(documents)
            print(f"✓ Loaded {len(documents)} documents")

            if not documents:
                print("⚠ No documents found!")
                return report

            # Step 2: Chunk documents
            print("\n" + "=" * 60)
            print("✂️  STEP 2: Chunking documents...")
            print("=" * 60)
            chunks = self.chunker.chunk_all(documents)
            if limit_chunks:
                chunks = chunks[:limit_chunks]
            report.chunks_created = len(chunks)
            print(f"✓ Created {len(chunks)} chunks")

            # Step 3: Extract entities and relationships
            print("\n" + "=" * 60)
            print("🔍 STEP 3: Extracting entities and relationships...")
            print("=" * 60)
            extractions = self.extractor.extract_batch(
                chunks,
                max_concurrent=self.config.max_concurrent_extractions,
                progress_callback=self._log_extraction_progress
            )
            report.entities_extracted = sum(len(e.entities) for e in extractions)
            report.relationships_extracted = sum(len(e.relationships) for e in extractions)
            print(f"\n✓ Extracted {report.entities_extracted} entities")
            print(f"✓ Extracted {report.relationships_extracted} relationships")

            # Step 4: Build graph
            print("\n" + "=" * 60)
            print("🔨 STEP 4: Building knowledge graph...")
            print("=" * 60)

            if clear_existing:
                self.graph_builder.clear_graph()

            self.graph_builder.setup_schema()
            self.graph_builder.build_from_extractions(
                documents, chunks, extractions
            )

            # Assign topics if configured
            if self.config.topic_definitions:
                print("  Assigning topics...")
                self.graph_builder.assign_topics(self.config.topic_definitions)

            # Get final statistics
            report.graph_stats = self.graph_builder.get_statistics()
            print("✓ Graph construction complete")

        except Exception as e:
            error_msg = f"Pipeline error: {str(e)}"
            print(f"\n❌ {error_msg}")
            report.errors.append(error_msg)
            raise

        finally:
            # Calculate duration
            report.duration_seconds = time.time() - start_time

            # Close connections
            self.graph_builder.close()

        return report

    def _log_extraction_progress(self, current: int, total: int):
        """Log extraction progress."""
        percentage = (current / total) * 100
        print(f"\r  Progress: {current}/{total} chunks ({percentage:.1f}%)", end="", flush=True)
