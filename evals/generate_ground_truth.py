#!/usr/bin/env python3
"""CLI for generating ground truth data for recall evaluation."""

import argparse
import json
import os
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval import GraphRetrievalPipeline, RetrievalConfig
from evals.ground_truth import generate_ground_truth_for_query, generate_ground_truth_batch
from evals.test_cases import TEST_CASES


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate ground truth data for recall evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate ground truth for all test cases
  python evals/generate_ground_truth.py --candidate-pool-size 50

  # Generate for specific test case
  python evals/generate_ground_truth.py --test-case paypal_authorization

  # Regenerate (overwrite existing)
  python evals/generate_ground_truth.py --regenerate

  # Save to custom location
  python evals/generate_ground_truth.py --output evals/ground_truth_v2.json

Environment Variables:
  ANTHROPIC_API_KEY    Claude API key (required)
  NEO4J_URI            Neo4j connection URI (default: bolt://localhost:7687)
  NEO4J_USER           Neo4j username (default: neo4j)
  NEO4J_PASSWORD       Neo4j password (default: password)
        """
    )

    parser.add_argument(
        "--candidate-pool-size",
        type=int,
        default=50,
        help="Number of candidate chunks to evaluate per query (default: 50)"
    )
    parser.add_argument(
        "--test-case",
        type=str,
        help="Generate ground truth for specific test case ID only"
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate ground truth even if file exists"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evals/ground_truth.json",
        help="Output file path (default: evals/ground_truth.json)"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Show detailed progress"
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

    # Check if output file exists
    output_path = Path(args.output)
    if output_path.exists() and not args.regenerate:
        print(f"⚠️  Ground truth file already exists: {args.output}")
        print("   Use --regenerate to overwrite")
        sys.exit(1)

    # Build configuration
    config = RetrievalConfig(
        anthropic_api_key=api_key,
        top_k=args.candidate_pool_size,  # Override to retrieve large pool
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
        # Load existing ground truth if regenerating specific test case
        existing_data = {}
        if args.test_case and output_path.exists():
            try:
                with open(output_path, 'r') as f:
                    existing_data = json.load(f)
            except Exception as e:
                print(f"⚠️  Could not load existing ground truth: {e}")

        if args.test_case:
            # Generate for specific test case
            test_case = next((tc for tc in TEST_CASES if tc["id"] == args.test_case), None)
            if not test_case:
                print(f"❌ Error: Test case '{args.test_case}' not found")
                print(f"Available test cases: {', '.join(tc['id'] for tc in TEST_CASES)}")
                sys.exit(1)

            print(f"Generating ground truth for test case: {args.test_case}")
            print(f"Question: {test_case['question']}")
            print(f"Candidate pool size: {args.candidate_pool_size}\n")

            gt_data = generate_ground_truth_for_query(
                pipeline,
                test_case["question"],
                candidate_pool_size=args.candidate_pool_size,
                verbose=args.verbose
            )

            # Merge with existing data
            existing_data[args.test_case] = gt_data
            ground_truth_data = existing_data

            print(f"\n✅ Ground truth generated for '{args.test_case}'")
            print(f"   Found {gt_data['num_relevant_found']} relevant chunks")

        else:
            # Generate for all test cases
            print(f"Generating ground truth for {len(TEST_CASES)} test cases...")
            print(f"Candidate pool size: {args.candidate_pool_size}\n")

            ground_truth_data = generate_ground_truth_batch(
                pipeline,
                TEST_CASES,
                candidate_pool_size=args.candidate_pool_size,
                verbose=args.verbose
            )

            print("\n" + "=" * 80)
            print("GROUND TRUTH GENERATION COMPLETE")
            print("=" * 80)

            # Calculate summary statistics
            total_relevant = sum(gt["num_relevant_found"] for gt in ground_truth_data.values())
            avg_relevant = total_relevant / len(ground_truth_data) if ground_truth_data else 0

            print(f"\nSummary:")
            print(f"  Total test cases: {len(ground_truth_data)}")
            print(f"  Total relevant chunks: {total_relevant}")
            print(f"  Average relevant per query: {avg_relevant:.1f}")

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save ground truth to file
        with open(output_path, 'w') as f:
            json.dump(ground_truth_data, f, indent=2)

        print(f"\n✅ Ground truth saved to {args.output}")

        # Print per-query breakdown
        print("\n" + "-" * 80)
        print("Per-Query Breakdown:")
        print("-" * 80)
        for test_id, gt_data in ground_truth_data.items():
            print(f"{test_id:25s}: {gt_data['num_relevant_found']:2d} relevant chunks")

    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
    except Exception as e:
        print(f"\n❌ Error during ground truth generation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
