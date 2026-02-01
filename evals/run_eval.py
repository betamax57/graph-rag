#!/usr/bin/env python3
"""CLI for running retrieval precision evaluation."""

import argparse
import json
import os
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval import GraphRetrievalPipeline, RetrievalConfig
from evals.precision import run_evaluation, calculate_precision
from evals.test_cases import TEST_CASES


def print_single_result(result: dict):
    """Print formatted result for single question evaluation.

    Args:
        result: Result dictionary from calculate_precision
    """
    print("\n" + "=" * 80)
    print("PRECISION EVALUATION - SINGLE QUERY")
    print("=" * 80)
    print(f"Question: {result['question']}")
    print(f"Query Entities: {', '.join(result['query_entities'])}")
    print(f"Retrieval Time: {result['retrieval_time']:.2f}s")
    print(f"\nPrecision: {result['precision']*100:.2f}% ({result['relevant']}/{result['retrieved']} relevant)")
    print("\n" + "-" * 80)
    print("Document Judgments:")
    print("-" * 80)

    for judgment in result['judgments']:
        status = "✅ RELEVANT" if judgment['relevant'] else "❌ NOT_RELEVANT"
        print(f"\n[{judgment['doc_index']}] {status}")
        print(f"    Source: {judgment['source']} (chunk {judgment['chunk_index']})")
        print(f"    Score: {judgment['score']:.3f}")
        print(f"    Matched Entities: {', '.join(judgment['matched_entities'])}")
        if 'content_preview' in judgment:
            print(f"    Content: {judgment['content_preview']}")

    print("\n" + "=" * 80 + "\n")


def print_summary(summary: dict, k: int):
    """Print formatted summary for batch evaluation.

    Args:
        summary: Summary dictionary from run_evaluation
        k: Number of documents retrieved per query
    """
    metrics = summary['aggregate_metrics']
    results = summary['per_query_results']

    print("\n" + "=" * 80)
    print("Graph-Only Retrieval - Precision Evaluation")
    print("=" * 80)

    print("\nConfiguration:")
    print(f"  - k (documents retrieved): {k}")
    print(f"  - Judge model: claude-3-5-haiku-20241022")
    print(f"  - Test cases: {metrics['num_queries']}")

    print("\n" + "-" * 80)

    for i, result in enumerate(results, 1):
        print(f"\n[{i}/{len(results)}] {result['question'][:60]}...")
        print(f"    Precision: {result['precision']*100:.2f}% ({result['relevant']}/{result['retrieved']} relevant)")

    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY")
    print("=" * 80)

    print("\n📊 Aggregate Metrics:")
    print(f"   Average Precision (per query):  {metrics['average_precision']*100:.2f}%")
    print(f"   Overall Precision (all docs):   {metrics['overall_precision']*100:.2f}%")
    print(f"   Total Relevant / Total Retrieved: {metrics['total_relevant']} / {metrics['total_retrieved']}")

    print("\n📋 Per-Query Breakdown:")
    for result in results:
        status = "✅" if result['precision'] >= 0.6 else "⚠️"
        print(f"   {status} {result['question'][:50]:50s}: {result['precision']*100:5.2f}%")

    print("\n" + "=" * 80 + "\n")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Evaluate graph-only retrieval precision",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full evaluation on test cases
  python evals/run_eval.py -k 5

  # Evaluate single custom question
  python evals/run_eval.py --question "What is GEICO?" -v

  # Save results to JSON
  python evals/run_eval.py -k 5 --output results/precision_k5.json

  # Compare different k values
  python evals/run_eval.py -k 3 --output results/precision_k3.json
  python evals/run_eval.py -k 10 --output results/precision_k10.json

Environment Variables:
  ANTHROPIC_API_KEY    Claude API key (required)
  NEO4J_URI            Neo4j connection URI (default: bolt://localhost:7687)
  NEO4J_USER           Neo4j username (default: neo4j)
  NEO4J_PASSWORD       Neo4j password (default: password)
        """
    )

    parser.add_argument(
        "-k",
        type=int,
        default=5,
        help="Number of documents to retrieve (default: 5)"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Show detailed judgments with content previews"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Save results to JSON file"
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Evaluate single custom question"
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

    # Get API key from environment
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("❌ Error: ANTHROPIC_API_KEY environment variable is required")
        print("   Set it with: export ANTHROPIC_API_KEY='your-key-here'")
        sys.exit(1)

    # Build configuration
    config = RetrievalConfig(
        anthropic_api_key=api_key,
        top_k=args.k,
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
        if args.question:
            # Single question evaluation
            print(f"Evaluating single question: {args.question}")
            result = calculate_precision(
                pipeline, args.question, k=args.k, verbose=True
            )
            print_single_result(result)

            if args.output:
                with open(args.output, 'w') as f:
                    json.dump(result, f, indent=2)
                print(f"✅ Results saved to {args.output}")

        else:
            # Full evaluation on test cases
            print(f"Running evaluation on {len(TEST_CASES)} test cases...")
            summary = run_evaluation(
                pipeline, TEST_CASES, k=args.k, verbose=args.verbose
            )
            print_summary(summary, k=args.k)

            if args.output:
                # Ensure output directory exists
                output_path = Path(args.output)
                output_path.parent.mkdir(parents=True, exist_ok=True)

                with open(args.output, 'w') as f:
                    json.dump(summary, f, indent=2)
                print(f"✅ Results saved to {args.output}")

    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
    except Exception as e:
        print(f"\n❌ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
