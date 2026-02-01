"""Recall evaluation for retrieval quality assessment."""

from typing import List, Dict


def calculate_recall(
    pipeline,
    question: str,
    ground_truth_chunk_ids: List[str],
    k: int = 5,
    verbose: bool = False
) -> dict:
    """
    Calculate recall for a single query.

    Recall = relevant_retrieved / total_relevant_in_ground_truth

    Args:
        pipeline: GraphRetrievalPipeline instance
        question: Query question
        ground_truth_chunk_ids: List of relevant chunk IDs from ground truth
        k: Number of documents to retrieve
        verbose: Whether to include missed chunk details

    Returns:
        Dictionary with recall metrics:
            - question: str
            - k: int
            - retrieved: int
            - ground_truth_total: int
            - true_positives: int
            - false_negatives: int
            - recall: float
            - missed_chunk_ids: List[str] (if verbose)
    """
    # Handle edge case: no ground truth
    if not ground_truth_chunk_ids:
        return {
            "question": question,
            "k": k,
            "retrieved": 0,
            "ground_truth_total": 0,
            "true_positives": 0,
            "false_negatives": 0,
            "recall": 0.0,
            "error": "No ground truth available for this query"
        }

    # Retrieve using pipeline
    result = pipeline.retrieve(question, verbose=False)
    retrieved_ids = [chunk.chunk_id for chunk in result.chunks[:k]]

    # Calculate true positives (intersection)
    ground_truth_set = set(ground_truth_chunk_ids)
    retrieved_set = set(retrieved_ids)
    true_positives = ground_truth_set & retrieved_set

    # Calculate false negatives (missed relevant chunks)
    false_negatives = ground_truth_set - retrieved_set

    # Calculate recall
    recall = len(true_positives) / len(ground_truth_chunk_ids)

    result_dict = {
        "question": question,
        "k": k,
        "retrieved": len(retrieved_ids),
        "ground_truth_total": len(ground_truth_chunk_ids),
        "true_positives": len(true_positives),
        "false_negatives": len(false_negatives),
        "recall": recall,
        "query_entities": result.query_entities,
        "retrieval_time": result.retrieval_time_seconds
    }

    if verbose:
        result_dict["missed_chunk_ids"] = list(false_negatives)
        result_dict["retrieved_chunk_ids"] = retrieved_ids

    return result_dict


def run_recall_evaluation(
    pipeline,
    test_cases: List[Dict],
    ground_truth_data: Dict[str, Dict],
    k: int = 5,
    verbose: bool = False
) -> dict:
    """
    Run recall evaluation on all test cases.

    Args:
        pipeline: GraphRetrievalPipeline instance
        test_cases: List of test case dicts with 'id' and 'question' keys
        ground_truth_data: Dictionary mapping test_case_id -> ground truth data
        k: Number of documents to retrieve per query
        verbose: Whether to include detailed missed chunks

    Returns:
        Dictionary with aggregate metrics and per-query breakdown
    """
    results = []
    total_true_positives = 0
    total_ground_truth = 0

    for i, test_case in enumerate(test_cases):
        test_id = test_case["id"]
        question = test_case["question"]

        # Check if ground truth exists for this test case
        if test_id not in ground_truth_data:
            print(f"\n[{i+1}/{len(test_cases)}] ⚠️  Skipping: {question}")
            print(f"    No ground truth found for test case '{test_id}'")
            continue

        print(f"\n[{i+1}/{len(test_cases)}] Evaluating: {question}")

        gt_chunk_ids = ground_truth_data[test_id]["relevant_chunk_ids"]
        result = calculate_recall(
            pipeline,
            question,
            gt_chunk_ids,
            k=k,
            verbose=verbose
        )
        results.append(result)

        total_true_positives += result["true_positives"]
        total_ground_truth += result["ground_truth_total"]

        print(f"    Recall: {result['recall']*100:.2f}% ({result['true_positives']}/{result['ground_truth_total']} retrieved)")
        if result["false_negatives"] > 0:
            print(f"    Missed: {result['false_negatives']} relevant chunks")

    # Calculate aggregate metrics
    if not results:
        return {
            "error": "No valid results - check ground truth data",
            "aggregate_metrics": {},
            "per_query_results": []
        }

    average_recall = sum(r["recall"] for r in results) / len(results) if results else 0.0
    overall_recall = total_true_positives / total_ground_truth if total_ground_truth > 0 else 0.0

    summary = {
        "aggregate_metrics": {
            "average_recall": average_recall,
            "overall_recall": overall_recall,
            "total_true_positives": total_true_positives,
            "total_false_negatives": total_ground_truth - total_true_positives,
            "total_ground_truth": total_ground_truth,
            "num_queries": len(results)
        },
        "per_query_results": results
    }

    return summary
