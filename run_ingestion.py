#!/usr/bin/env python3
"""CLI entry point for Graph RAG ingestion pipeline."""

import argparse
import os
import sys
from pathlib import Path

from ingestion import GraphRAGIngestionPipeline, IngestionConfig
from utils.helpers import get_env_or_raise


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Ingest markdown documents into a Neo4j knowledge graph using Claude for entity extraction.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python run_ingestion.py data/sample_docs

  # With custom configuration
  python run_ingestion.py data/docs --chunk-size 1500 --chunk-overlap 300

  # Limit processing for testing
  python run_ingestion.py data/docs --limit-docs 5 --limit-chunks 20

Environment Variables:
  ANTHROPIC_API_KEY    Required: Your Anthropic API key
  NEO4J_URI           Optional: Neo4j connection URI (default: bolt://localhost:7687)
  NEO4J_USER          Optional: Neo4j username (default: neo4j)
  NEO4J_PASSWORD      Optional: Neo4j password (default: password)
        """
    )

    # Required arguments
    parser.add_argument(
        "source_dir",
        type=str,
        help="Directory containing markdown files to ingest"
    )

    # Source options
    parser.add_argument(
        "-r", "--recursive",
        action="store_true",
        help="Recursively search subdirectories for markdown files"
    )

    # Chunking options
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="Target chunk size in characters (default: 1000)"
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
        help="Overlap between chunks in characters (default: 200)"
    )

    # Extraction options
    parser.add_argument(
        "--model",
        type=str,
        default="claude-sonnet-4-20250514",
        help="Claude model to use (default: claude-sonnet-4-20250514)"
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=5,
        help="Maximum concurrent API calls (default: 5)"
    )

    # Neo4j options
    parser.add_argument(
        "--neo4j-uri",
        type=str,
        default=None,
        help="Neo4j connection URI (default: from env or bolt://localhost:7687)"
    )
    parser.add_argument(
        "--neo4j-user",
        type=str,
        default=None,
        help="Neo4j username (default: from env or neo4j)"
    )
    parser.add_argument(
        "--neo4j-password",
        type=str,
        default=None,
        help="Neo4j password (default: from env or password)"
    )
    parser.add_argument(
        "--neo4j-database",
        type=str,
        default="neo4j",
        help="Neo4j database name (default: neo4j)"
    )

    # Pipeline options
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="Keep existing graph data (default: clear before ingestion)"
    )
    parser.add_argument(
        "--limit-docs",
        type=int,
        default=None,
        help="Limit number of documents to process (for testing)"
    )
    parser.add_argument(
        "--limit-chunks",
        type=int,
        default=None,
        help="Limit number of chunks to process (for testing)"
    )

    args = parser.parse_args()

    # Validate source directory
    source_path = Path(args.source_dir)
    if not source_path.exists():
        print(f"Error: Source directory does not exist: {args.source_dir}")
        sys.exit(1)

    # Get API key
    try:
        anthropic_api_key = get_env_or_raise("ANTHROPIC_API_KEY")
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Get Neo4j credentials
    neo4j_uri = args.neo4j_uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user = args.neo4j_user or os.getenv("NEO4J_USER", "neo4j")
    neo4j_password = args.neo4j_password or os.getenv("NEO4J_PASSWORD", "password")

    # Create configuration
    config = IngestionConfig(
        source_dir=args.source_dir,
        recursive=args.recursive,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        anthropic_api_key=anthropic_api_key,
        extraction_model=args.model,
        max_concurrent_extractions=args.max_concurrent,
        neo4j_uri=neo4j_uri,
        neo4j_user=neo4j_user,
        neo4j_password=neo4j_password,
        neo4j_database=args.neo4j_database,
    )

    # Print configuration
    print("\n" + "=" * 60)
    print("GRAPH RAG INGESTION PIPELINE")
    print("=" * 60)
    print(f"Source Directory:    {args.source_dir}")
    print(f"Recursive:           {args.recursive}")
    print(f"Chunk Size:          {args.chunk_size}")
    print(f"Chunk Overlap:       {args.chunk_overlap}")
    print(f"Model:               {args.model}")
    print(f"Max Concurrent:      {args.max_concurrent}")
    print(f"Neo4j URI:           {neo4j_uri}")
    print(f"Neo4j Database:      {args.neo4j_database}")
    print(f"Clear Existing:      {not args.keep_existing}")

    if args.limit_docs:
        print(f"Document Limit:      {args.limit_docs}")
    if args.limit_chunks:
        print(f"Chunk Limit:         {args.limit_chunks}")

    # Run pipeline
    try:
        pipeline = GraphRAGIngestionPipeline(config)
        report = pipeline.run(
            clear_existing=not args.keep_existing,
            limit_documents=args.limit_docs,
            limit_chunks=args.limit_chunks
        )

        # Print report
        print("\n" + str(report))

        sys.exit(0)

    except KeyboardInterrupt:
        print("\n\n⚠ Interrupted by user")
        sys.exit(1)

    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
