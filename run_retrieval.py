#!/usr/bin/env python3
"""CLI entry point for graph-based retrieval."""

import argparse
import os
import sys

from retrieval import RetrievalConfig, GraphRetrievalPipeline


def format_result(result):
    """Format retrieval result for terminal display.

    Args:
        result: RetrievalResult object
    """
    print("\n" + "=" * 80)
    print("RETRIEVAL RESULTS")
    print("=" * 80)
    print(f"Query: {result.query}")
    print(f"Query Entities: {', '.join(result.query_entities) if result.query_entities else 'None'}")
    print(f"Related Entities Found: {len(result.related_entities)}")
    print(f"Chunks Considered: {result.total_chunks_considered}")
    print(f"Retrieval Time: {result.retrieval_time_seconds:.2f}s")

    if not result.chunks:
        print("\n⚠️  No relevant chunks found.")
        return

    print(f"\nTop {len(result.chunks)} Results:")
    print("-" * 80)

    for i, chunk in enumerate(result.chunks, 1):
        print(f"\n[{i}] Score: {chunk.score:.3f} | {chunk.document_filename} (chunk {chunk.chunk_index})")
        print(f"    Matched Entities: {', '.join(chunk.matched_entities)}")
        print(f"    Score Breakdown:")
        print(f"      - Entity Match: {chunk.entity_match_score:.3f}")
        print(f"      - Graph Distance: {chunk.graph_distance_score:.3f}")
        print(f"      - Prominence: {chunk.entity_prominence_score:.3f}")
        print(f"      - Density: {chunk.chunk_density_score:.3f}")

        # Show first 200 chars of content
        content_preview = chunk.content[:200]
        if len(chunk.content) > 200:
            content_preview += "..."
        print(f"    Content (first 200 chars):")
        print(f"    {content_preview}")

    print("\n" + "=" * 80 + "\n")


def interactive_mode(pipeline, verbose):
    """Run retrieval in interactive mode.

    Args:
        pipeline: GraphRetrievalPipeline instance
        verbose: Whether to show verbose output
    """
    print("\n" + "=" * 80)
    print("INTERACTIVE RETRIEVAL MODE")
    print("=" * 80)
    print("Enter queries to retrieve relevant chunks.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            query = input("Query: ").strip()

            if query.lower() in ["exit", "quit", ""]:
                print("\nExiting interactive mode.")
                break

            result = pipeline.retrieve(query, verbose=verbose)
            format_result(result)

        except KeyboardInterrupt:
            print("\n\nExiting interactive mode.")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Graph-based retrieval system for knowledge graphs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single query
  python run_retrieval.py "What is GEICO?" -v

  # Interactive mode
  python run_retrieval.py --interactive -v

  # Custom parameters
  python run_retrieval.py "Insurance operations" --top-k 10 --max-hops 3

Environment Variables:
  ANTHROPIC_API_KEY    Claude API key (required)
  NEO4J_URI            Neo4j connection URI (default: bolt://localhost:7687)
  NEO4J_USER           Neo4j username (default: neo4j)
  NEO4J_PASSWORD       Neo4j password (default: password)
        """
    )

    # Query argument
    parser.add_argument(
        "query",
        nargs="?",
        help="Query string (optional if using --interactive)"
    )

    # Mode options
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="Interactive mode - enter queries repeatedly"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Show detailed retrieval process"
    )

    # Retrieval parameters
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results to return (default: 5)"
    )
    parser.add_argument(
        "--max-hops",
        type=int,
        default=2,
        help="Maximum graph traversal depth (default: 2)"
    )
    parser.add_argument(
        "--max-related-entities",
        type=int,
        default=20,
        help="Maximum related entities to consider (default: 20)"
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=50,
        help="Maximum chunks to retrieve (default: 50)"
    )

    # Model configuration
    parser.add_argument(
        "--model",
        type=str,
        default="claude-sonnet-4-20250514",
        help="Claude model for entity extraction (default: claude-sonnet-4-20250514)"
    )

    # Neo4j connection
    parser.add_argument(
        "--neo4j-uri",
        type=str,
        help="Neo4j connection URI (default: from env or bolt://localhost:7687)"
    )
    parser.add_argument(
        "--neo4j-user",
        type=str,
        help="Neo4j username (default: from env or neo4j)"
    )
    parser.add_argument(
        "--neo4j-password",
        type=str,
        help="Neo4j password (default: from env or password)"
    )

    args = parser.parse_args()

    # Validate arguments
    if not args.interactive and not args.query:
        parser.error("Either provide a query or use --interactive mode")

    # Get API key from environment
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("❌ Error: ANTHROPIC_API_KEY environment variable is required")
        print("   Set it with: export ANTHROPIC_API_KEY='your-key-here'")
        sys.exit(1)

    # Build configuration
    config = RetrievalConfig(
        anthropic_api_key=api_key,
        extraction_model=args.model,
        top_k=args.top_k,
        max_graph_hops=args.max_hops,
        max_related_entities=args.max_related_entities,
        max_chunks_per_entity=args.max_chunks,
        neo4j_uri=args.neo4j_uri or os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        neo4j_user=args.neo4j_user or os.getenv("NEO4J_USER", "neo4j"),
        neo4j_password=args.neo4j_password or os.getenv("NEO4J_PASSWORD", "password")
    )

    # Initialize pipeline
    try:
        pipeline = GraphRetrievalPipeline(config)
    except Exception as e:
        print(f"❌ Failed to initialize retrieval pipeline: {e}")
        print("\nTroubleshooting:")
        print("  1. Ensure Neo4j is running: docker-compose up -d")
        print("  2. Check Neo4j connection: docker ps | grep neo4j")
        print("  3. Verify credentials match docker-compose.yml")
        sys.exit(1)

    try:
        if args.interactive:
            interactive_mode(pipeline, args.verbose)
        else:
            result = pipeline.retrieve(args.query, verbose=args.verbose)
            format_result(result)
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
    except Exception as e:
        print(f"\n❌ Error during retrieval: {e}")
        sys.exit(1)
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
