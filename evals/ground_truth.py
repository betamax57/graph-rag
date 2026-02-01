"""Ground truth generation using LLM-as-Judge for recall evaluation."""

from typing import List, Dict
from datetime import datetime
from .precision import create_relevance_judge, judge_relevance


def generate_ground_truth_for_query(
    pipeline,
    question: str,
    candidate_pool_size: int = 50,
    judge_model: str = "claude-3-5-haiku-20241022",
    verbose: bool = False
) -> Dict:
    """
    Generate ground truth relevant chunks for a single query.

    Uses LLM-as-Judge to evaluate a large candidate pool of chunks,
    storing the IDs of all relevant chunks as ground truth for recall calculation.

    Args:
        pipeline: GraphRetrievalPipeline instance
        question: Query question
        candidate_pool_size: Number of candidate chunks to evaluate (default: 50)
        judge_model: Claude model to use for judging (default: haiku)
        verbose: Whether to print progress

    Returns:
        Dictionary with:
            - question: str
            - relevant_chunk_ids: List[str] - IDs of relevant chunks
            - total_candidates_evaluated: int
            - num_relevant_found: int
            - generated_at: str - ISO timestamp
            - generation_params: dict
    """
    # Retrieve large candidate pool
    result = pipeline.retrieve(question, verbose=False)
    candidates = result.chunks[:candidate_pool_size]

    if verbose:
        print(f"   Evaluating {len(candidates)} candidate chunks...")

    # Judge each candidate chunk
    judge = create_relevance_judge(pipeline.config.anthropic_api_key)
    relevant_chunk_ids = []

    for chunk in candidates:
        is_relevant = judge_relevance(judge, question, chunk.content)

        if is_relevant:
            relevant_chunk_ids.append(chunk.chunk_id)

    if verbose:
        print(f"   Found {len(relevant_chunk_ids)} relevant chunks")

    return {
        "question": question,
        "relevant_chunk_ids": relevant_chunk_ids,
        "total_candidates_evaluated": len(candidates),
        "num_relevant_found": len(relevant_chunk_ids),
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "generation_params": {
            "candidate_pool_size": candidate_pool_size,
            "judge_model": judge_model,
            "retrieval_config": {
                "top_k": pipeline.config.top_k,
                "max_graph_hops": pipeline.config.max_graph_hops
            }
        }
    }


def generate_ground_truth_batch(
    pipeline,
    test_cases: List[Dict],
    candidate_pool_size: int = 50,
    verbose: bool = False
) -> Dict[str, Dict]:
    """
    Generate ground truth for multiple test cases.

    Args:
        pipeline: GraphRetrievalPipeline instance
        test_cases: List of test case dicts with 'id' and 'question' keys
        candidate_pool_size: Number of candidate chunks to evaluate per query
        verbose: Whether to print progress

    Returns:
        Dictionary mapping test_case_id -> ground truth data
    """
    ground_truth_data = {}

    for i, test_case in enumerate(test_cases):
        test_id = test_case["id"]
        question = test_case["question"]

        if verbose:
            print(f"\n[{i+1}/{len(test_cases)}] Generating: {question}")

        gt_data = generate_ground_truth_for_query(
            pipeline,
            question,
            candidate_pool_size=candidate_pool_size,
            verbose=verbose
        )

        ground_truth_data[test_id] = gt_data

    return ground_truth_data
