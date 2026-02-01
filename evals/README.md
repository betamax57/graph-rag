# Evaluation System

Comprehensive evaluation framework for the Graph RAG retrieval system, supporting **Precision**, **Recall**, and **F1** metrics.

## Overview

The evaluation system uses **LLM-as-Judge** (Claude Haiku) to assess retrieval quality:

- **Precision**: What fraction of retrieved chunks are relevant?
- **Recall**: What fraction of all relevant chunks were retrieved?
- **F1 Score**: Harmonic mean of precision and recall

## Architecture

```
evals/
├── precision.py              # Precision calculation with LLM judge
├── recall.py                 # Recall calculation
├── combined_metrics.py       # Combined P/R/F1 evaluation
├── ground_truth.py           # Ground truth generation
├── test_cases.py            # Test queries
├── run_eval.py              # CLI: Precision evaluation
├── run_recall_eval.py       # CLI: Recall evaluation
├── run_combined_eval.py     # CLI: Combined P/R/F1 evaluation
├── generate_ground_truth.py # CLI: Ground truth generation
└── ground_truth.json        # Cached ground truth (gitignored)
```

## Quick Start

### 1. Generate Ground Truth (One-Time Setup)

Ground truth identifies which chunks are relevant for each test query by evaluating a large candidate pool (50 chunks) using Claude as a judge.

```bash
# Generate for all test cases (costs ~$0.50, cached in JSON)
python evals/generate_ground_truth.py --candidate-pool-size 50

# Generate for specific test case
python evals/generate_ground_truth.py --test-case paypal_authorization

# Regenerate (overwrite existing)
python evals/generate_ground_truth.py --regenerate
```

### 2. Run Evaluations

```bash
# Precision only (original evaluation)
python evals/run_eval.py -k 5

# Recall only (requires ground truth)
python evals/run_recall_eval.py -k 5

# Combined P/R/F1 (recommended)
python evals/run_combined_eval.py -k 5
```

### 3. Save and Compare Results

```bash
# Test different k values
python evals/run_combined_eval.py -k 3 --output results/combined_k3.json
python evals/run_combined_eval.py -k 5 --output results/combined_k5.json
python evals/run_combined_eval.py -k 10 --output results/combined_k10.json

# Compare F1 scores
jq '.aggregate_metrics.average_f1' results/*.json
```

## Metrics Explained

### Precision
```
Precision = Relevant Retrieved / Total Retrieved
```

- Measures **accuracy** of retrieved results
- High precision = few false positives
- Evaluated by judging each retrieved chunk

**Example**: If system retrieves 5 chunks and 4 are relevant:
```
Precision = 4/5 = 80%
```

### Recall
```
Recall = Relevant Retrieved / Total Relevant in Corpus
```

- Measures **completeness** of retrieval
- High recall = few false negatives
- Requires ground truth of all relevant chunks

**Example**: If 4 chunks retrieved and 20 total relevant chunks exist:
```
Recall = 4/20 = 20%
```

### F1 Score
```
F1 = 2 * (Precision * Recall) / (Precision + Recall)
```

- Harmonic mean balancing precision and recall
- Penalizes extreme imbalance
- Best metric for overall retrieval quality

**Example**: With Precision=80% and Recall=20%:
```
F1 = 2 * (0.8 * 0.2) / (0.8 + 0.2) = 32%
```

## Ground Truth Generation

### How It Works

Traditional recall requires knowing which chunks are relevant for each query. Manual annotation is expensive and doesn't scale.

**Solution**: Use Claude to evaluate a large candidate pool:

1. Retrieve 50 chunks using the retrieval pipeline
2. Judge each chunk with Claude: "RELEVANT" or "NOT_RELEVANT"
3. Store IDs of relevant chunks in `ground_truth.json`
4. Reuse for all future evaluations

### Cost

- **One-time**: ~$0.50 for all 8 test cases (400 judge calls)
- **Runtime**: $0 for recall (just set intersection), ~$0.10 for combined eval

### Ground Truth Format

```json
{
  "paypal_authorization": {
    "question": "How does PayPal authorization work?",
    "relevant_chunk_ids": ["chunk_123", "chunk_456", ...],
    "num_relevant_found": 33,
    "total_candidates_evaluated": 50,
    "generated_at": "2026-01-31T10:30:00Z"
  }
}
```

### When to Regenerate

Regenerate ground truth when:
- Corpus changes (new documents ingested)
- Test cases modified
- Retrieval configuration significantly changes

```bash
python evals/generate_ground_truth.py --regenerate
```

## Evaluation CLIs

### Precision Evaluation

```bash
python evals/run_eval.py -k 5

# Options:
#   -k <int>              Number of chunks to retrieve (default: 5)
#   -v, --verbose         Show content previews
#   --output <path>       Save results to JSON
#   --question <str>      Evaluate single custom question
```

### Recall Evaluation

```bash
python evals/run_recall_eval.py -k 5

# Options:
#   -k <int>              Number of chunks to retrieve (default: 5)
#   -v, --verbose         Show missed chunk IDs
#   --ground-truth <path> Ground truth file (default: evals/ground_truth.json)
#   --output <path>       Save results to JSON
```

### Combined Evaluation

```bash
python evals/run_combined_eval.py -k 5

# Options:
#   -k <int>              Number of chunks to retrieve (default: 5)
#   -v, --verbose         Show detailed judgments and missed chunks
#   --ground-truth <path> Ground truth file (default: evals/ground_truth.json)
#   --output <path>       Save results to JSON
```

## Test Cases

Test cases defined in `evals/test_cases.py`:

1. PayPal authorization workflow
2. Access token concepts
3. Payment capture process
4. REST API usage
5. Refund processing
6. Payment source definition
7. Bearer token authentication
8. Yuno-PayPal integration

## Interpreting Results

### Aggregate Metrics

**Average (Macro-Average)**:
- Mean across all queries
- Each query weighted equally
- Better for understanding typical performance

**Overall (Micro-Average)**:
- Aggregates all TP/FP/FN across queries
- Weighted by number of relevant chunks
- Better for total system performance

### Example Output

```
📊 Aggregate Metrics:
   Average Precision:    80.00%   ← Mean precision across 8 queries
   Average Recall:       17.45%   ← Mean recall across 8 queries
   Average F1 Score:     26.95%   ← Mean F1 across 8 queries

   Overall Precision:    80.00% (32/40 relevant)   ← Total relevant / total retrieved
   Overall Recall:       14.81% (32/216 retrieved) ← Total TP / total ground truth
   Overall F1 Score:     25.00%   ← Harmonic mean of overall P/R

📊 Confusion Matrix:
   True Positives:       32   ← Retrieved AND relevant
   False Positives:      8    ← Retrieved but NOT relevant
   False Negatives:      184  ← NOT retrieved but relevant
```

### What Good Scores Look Like

| Metric | Excellent | Good | Fair | Poor |
|--------|-----------|------|------|------|
| Precision | >90% | 70-90% | 50-70% | <50% |
| Recall | >70% | 50-70% | 30-50% | <30% |
| F1 Score | >80% | 60-80% | 40-60% | <40% |

**Note**: There's often a precision-recall tradeoff:
- High k → better recall, lower precision
- Low k → better precision, lower recall
- F1 helps find the optimal balance

## Optimization Workflow

### 1. Baseline Evaluation
```bash
python evals/run_combined_eval.py -k 5 --output results/baseline.json
```

### 2. Tune Retrieval Parameters

Edit `retrieval/config.py`:
```python
# Ranking weights (sum to 1.0)
entity_match_weight: float = 0.4      # Try 0.5
graph_distance_weight: float = 0.3    # Try 0.2
entity_prominence_weight: float = 0.2 # Try 0.2
chunk_density_weight: float = 0.1     # Try 0.1
```

### 3. Re-evaluate
```bash
python evals/run_combined_eval.py -k 5 --output results/tuned.json
```

### 4. Compare
```bash
# Compare F1 scores
echo "Baseline F1:"
jq '.aggregate_metrics.average_f1' results/baseline.json

echo "Tuned F1:"
jq '.aggregate_metrics.average_f1' results/tuned.json
```

### 5. Find Optimal k
```bash
# Test different k values
for k in 3 5 7 10; do
  python evals/run_combined_eval.py -k $k --output results/k${k}.json
  echo "k=$k F1: $(jq -r '.aggregate_metrics.average_f1' results/k${k}.json)"
done
```

## Environment Variables

```bash
# Required
export ANTHROPIC_API_KEY="your-key-here"

# Optional (defaults shown)
export NEO4J_URI="bolt://localhost:7687"
export NEO4J_USER="neo4j"
export NEO4J_PASSWORD="password"
```

Or use `.env` file:
```bash
ANTHROPIC_API_KEY=sk-ant-...
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password
```

## Troubleshooting

### Ground truth file not found
```bash
❌ Error: Ground truth file not found: evals/ground_truth.json

# Solution:
python evals/generate_ground_truth.py --candidate-pool-size 50
```

### No ground truth for test case
```bash
⚠️  Skipping: What is an access token?
    No ground truth found for test case 'access_token'

# Solution: Generate ground truth for that specific test case
python evals/generate_ground_truth.py --test-case access_token
```

### Neo4j connection failed
```bash
❌ Failed to initialize retrieval pipeline

# Solution:
docker-compose up -d
docker ps | grep neo4j  # Verify it's running
```

### API key not set
```bash
❌ Error: ANTHROPIC_API_KEY environment variable is required

# Solution:
export ANTHROPIC_API_KEY='your-key-here'
```

## Advanced Usage

### Custom Test Cases

Edit `evals/test_cases.py`:
```python
TEST_CASES = [
    {
        "id": "my_custom_test",
        "question": "How do I authenticate with the API?",
        "description": "API authentication flow"
    }
]
```

Then regenerate ground truth:
```bash
python evals/generate_ground_truth.py --test-case my_custom_test
```

### Verbose Output

```bash
# See detailed judgments
python evals/run_combined_eval.py -k 5 -v

# Output includes:
# - Content preview for each chunk
# - Relevance judgment rationale
# - Missed chunk IDs
```

### Programmatic Usage

```python
from retrieval import GraphRetrievalPipeline, RetrievalConfig
from evals.combined_metrics import run_combined_evaluation
from evals.test_cases import TEST_CASES
import json

# Initialize pipeline
config = RetrievalConfig(anthropic_api_key="sk-ant-...")
pipeline = GraphRetrievalPipeline(config)

# Load ground truth
with open("evals/ground_truth.json") as f:
    ground_truth = json.load(f)

# Run evaluation
results = run_combined_evaluation(
    pipeline, TEST_CASES, ground_truth, k=5, verbose=False
)

# Access metrics
print(f"F1 Score: {results['aggregate_metrics']['average_f1']:.2%}")
```

## Files and Outputs

### Generated Files

- `evals/ground_truth.json` - Cached ground truth (gitignored)
- `results/*.json` - Evaluation results (gitignored)

### Git Status

```bash
# Tracked (version controlled):
evals/*.py              # All evaluation code
evals/test_cases.py     # Test case definitions

# Ignored (local only):
evals/ground_truth.json # Generated ground truth cache
results/                # Evaluation result JSONs
```

## References

- **LLM-as-Judge**: Uses Claude Haiku (fast, cheap, accurate)
- **Metrics**: Standard IR evaluation (Precision, Recall, F1)
- **Ground Truth**: Semi-automated using LLM evaluation
- **Test Cases**: Based on PayPal API documentation

## Future Enhancements

Potential improvements:
1. NDCG (Normalized Discounted Cumulative Gain) for ranking quality
2. MRR (Mean Reciprocal Rank) for first relevant result
3. Hit@k metrics (at least one relevant in top-k)
4. Per-entity type breakdowns
5. Query difficulty categorization
6. Confidence scores in judgments
7. Inter-annotator agreement with human labels
