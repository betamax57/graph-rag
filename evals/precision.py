"""Precision evaluation using LLM-as-Judge for retrieval quality assessment."""

from typing import List, Dict
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


RELEVANCE_JUDGE_PROMPT = """You are a relevance judge. Determine if the retrieved document is relevant to answering the question.

RELEVANT: Document contains information that helps answer the question
NOT_RELEVANT: Document contains no useful information for the question

Question: {question}

Retrieved Document:
{document}

Respond with ONLY "RELEVANT" or "NOT_RELEVANT" - nothing else."""


def create_relevance_judge(anthropic_api_key: str):
    """Create Claude judge for assessing relevance.

    Args:
        anthropic_api_key: Anthropic API key

    Returns:
        LangChain chain for judging relevance
    """
    prompt = ChatPromptTemplate.from_template(RELEVANCE_JUDGE_PROMPT)
    llm = ChatAnthropic(
        model="claude-3-5-haiku-20241022",  # Fast + cheap for judging
        temperature=0.0,
        anthropic_api_key=anthropic_api_key
    )
    return prompt | llm | StrOutputParser()


def judge_relevance(judge_chain, question: str, document_content: str) -> bool:
    """Use Claude to judge document relevance.

    Args:
        judge_chain: LangChain chain for judging
        question: User question
        document_content: Retrieved document content

    Returns:
        True if relevant, False otherwise
    """
    response = judge_chain.invoke({
        "question": question,
        "document": document_content
    })
    return "RELEVANT" in response.upper() and "NOT_RELEVANT" not in response.upper()


def calculate_precision(
    pipeline,
    question: str,
    k: int = 5,
    verbose: bool = False
) -> dict:
    """Calculate precision for a single query.

    Precision = relevant_documents / k

    Args:
        pipeline: GraphRetrievalPipeline instance
        question: Query question
        k: Number of documents to retrieve
        verbose: Whether to include content previews

    Returns:
        Dictionary with precision metrics and judgments
    """
    # Retrieve using graph pipeline
    result = pipeline.retrieve(question, verbose=False)
    chunks = result.chunks[:k]  # Ensure exactly k chunks

    if not chunks:
        return {
            "question": question,
            "k": k,
            "retrieved": 0,
            "relevant": 0,
            "precision": 0.0,
            "judgments": []
        }

    # Judge each chunk
    judge = create_relevance_judge(pipeline.config.anthropic_api_key)
    judgments = []
    relevant_count = 0

    for i, chunk in enumerate(chunks):
        is_relevant = judge_relevance(judge, question, chunk.content)

        if is_relevant:
            relevant_count += 1

        judgment = {
            "doc_index": i + 1,
            "relevant": is_relevant,
            "source": chunk.document_filename,
            "chunk_index": chunk.chunk_index,
            "score": chunk.score,
            "matched_entities": chunk.matched_entities
        }

        if verbose:
            judgment["content_preview"] = chunk.content[:200] + "..."

        judgments.append(judgment)

    precision = relevant_count / len(chunks) if chunks else 0.0

    return {
        "question": question,
        "k": k,
        "retrieved": len(chunks),
        "relevant": relevant_count,
        "precision": precision,
        "judgments": judgments,
        "query_entities": result.query_entities,
        "retrieval_time": result.retrieval_time_seconds
    }


def run_evaluation(
    pipeline,
    test_cases: List[Dict],
    k: int = 5,
    verbose: bool = False
) -> dict:
    """Run precision evaluation on all test cases.

    Args:
        pipeline: GraphRetrievalPipeline instance
        test_cases: List of test case dicts with 'question' key
        k: Number of documents to retrieve per query
        verbose: Whether to include detailed judgments

    Returns:
        Dictionary with aggregate metrics and per-query breakdown
    """
    results = []
    total_relevant = 0
    total_retrieved = 0

    for i, test_case in enumerate(test_cases):
        question = test_case["question"]
        print(f"\n[{i+1}/{len(test_cases)}] Evaluating: {question}")

        result = calculate_precision(pipeline, question, k=k, verbose=verbose)
        results.append(result)

        total_relevant += result["relevant"]
        total_retrieved += result["retrieved"]

        print(f"    Precision: {result['precision']*100:.2f}% ({result['relevant']}/{result['retrieved']} relevant)")

    # Calculate aggregate metrics
    average_precision = sum(r["precision"] for r in results) / len(results) if results else 0.0
    overall_precision = total_relevant / total_retrieved if total_retrieved > 0 else 0.0

    summary = {
        "aggregate_metrics": {
            "average_precision": average_precision,
            "overall_precision": overall_precision,
            "total_relevant": total_relevant,
            "total_retrieved": total_retrieved,
            "num_queries": len(test_cases)
        },
        "per_query_results": results
    }

    return summary
