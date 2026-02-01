#!/usr/bin/env python3
"""CLI for running recall evaluation."""

import argparse
import json
import os
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval import GraphRetrievalPipeline, RetrievalConfig
from evals.recall import run_recall_evaluation
from evals.test_cases import TEST_CASES


def print_summary(summary: dict, k: int):
    """Print formatted summary for recall evaluation.

    Args:
        summary: Summary dictionary from run_recall_evaluation
        k: Number of documents retrieved per query
    """
    if "error" in summary:
        print(f"\n❌ Error: {summary['error']}")
        return

    metrics = summary['aggregate_metrics']
    results = summary['per_query_results']

    print("\n" + "=" * 80)
    print("RECALL EVALUATION - Graph RAG System")
    print("=" * 80)

    print("\nConfiguration:")
    print(f"  - k (documents retrieved): {k}")
    print(f"  - Test cases: {metrics['num_queries']}")
    print(f"  - Total ground truth chunks: {metrics['total_ground_truth']}")

    print("\n" + "-" * 80)

    for i, result in enumerate(results, 1):
        print(f"\n[{i}/{len(results)}] {result['question'][:60]}...")
        print(f"    Recall: {result['recall']*100:.2f}% ({result['true_positives']}/{result['ground_truth_total']} retrieved)")
        if result['false_negatives'] > 0:
            print(f"    Missed: {result['false_negatives']} relevant chunks")

    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY")
    print("=" * 80)

    print("\n📊 Aggregate Metrics:")
    print(f"   Average Recall (per query):     {metrics['average_recall']*100:.2f}%")
    print(f"   Overall Recall (all chunks):    {metrics['overall_recall']*100:.2f}%")
    print(f"   Total True Positives:           {metrics['total_true_positives']}")
    print(f"   Total False Negatives:          {metrics['total_false_negatives']}")

    print("\n📋 Per-Query Breakdown:")
    for result in results:
        status = "✅" if result['recall'] >= 0.7 else "⚠️"
        print(f"   {status} {result['question'][:50]:50s}: {result['recall']*100:5.2f}%")

    print("\n" + "=" * 80 + "\n")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval recall using ground truth",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run recall evaluation on all test cases
  python evals/run_recall_eval.py -k 5

  # Evaluate with custom ground truth file
  python evals/run_recall_eval.py --ground-truth evals/ground_truth_v2.json

  # Save results to JSON
  python evals/run_recall_eval.py --output results/recall_k5.json

  # Verbose mode (show missed chunks)
  python evals/run_recall_eval.py -v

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
        help="Show missed chunk IDs"
    )
    parser.add_argument(
        "--ground-truth",
        type=str,
        default="evals/ground_truth.json",
        help="Ground truth file path (default: evals/ground_truth.json)"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Save results to JSON file"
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

    # Load ground truth
    gt_path = Path(args.ground_truth)
    if not gt_path.exists():
        print(f"❌ Error: Ground truth file not found: {args.ground_truth}")
        print("\nGenerate ground truth first:")
        print("  python evals/generate_ground_truth.py --candidate-pool-size 50")
        sys.exit(1)

    try:
        with open(gt_path, 'r') as f:
            ground_truth_data = json.load(f)
    except Exception as e:
        print(f"❌ Error loading ground truth: {e}")
        sys.exit(1)

    print(f"Loaded ground truth for {len(ground_truth_data)} test cases")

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
        # Run recall evaluation
        print(f"Running recall evaluation on {len(TEST_CASES)} test cases...")
        summary = run_recall_evaluation(
            pipeline,
            TEST_CASES,
            ground_truth_data,
            k=args.k,
            verbose=args.verbose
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
