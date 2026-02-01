"""Evaluation module for retrieval quality assessment."""

from .precision import calculate_precision, run_evaluation
from .test_cases import TEST_CASES

__all__ = [
    "calculate_precision",
    "run_evaluation",
    "TEST_CASES"
]
