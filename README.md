# Graph RAG System - Knowledge Graph Retrieval

A complete Graph RAG (Retrieval-Augmented Generation) system that uses Neo4j knowledge graphs for document retrieval **without vector embeddings**. Features multi-metric ranking, comprehensive evaluation framework, and achieves **51% recall** with **28% precision** at k=15.

## 🎯 Key Features

- **Pure Graph-Based Retrieval** - No vector embeddings required
- **Multi-Metric Ranking** - 4-component scoring algorithm
- **Multi-Hop Graph Traversal** - Discovers related entities
- **LLM-as-Judge Evaluation** - Precision and recall measurement
- **Optimized Performance** - 50 docs in 30 minutes, 2-3s retrieval
- **5 Simple CLI Tools** - Complete workflow from ingestion to evaluation

## 🚀 Quick Start (5 Minutes)

### Prerequisites
- Python 3.8+
- Docker (for Neo4j)
- Anthropic API key

### 1. Install
```bash
# Clone and setup
git clone <repository-url>
cd rag-assignment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure
```bash
# Setup environment
cp .env.example .env
# Edit .env and add: ANTHROPIC_API_KEY=sk-ant-api03-xxx...

# Start Neo4j
docker-compose up -d
```

### 3. Ingest Documents
```bash
# Fast ingestion (recommended)
python run_ingestion.py data/sample_docs \
  --model claude-3-5-haiku-20241022 \
  --max-workers 30 -v
```

### 4. Query the System
```bash
# Single query
python run_retrieval.py "What is the main topic?" -v

# Interactive mode
python run_retrieval.py --interactive
```

### 5. Run Evaluation
```bash
# Generate ground truth (one-time)
python evals/generate_ground_truth.py --regenerate

# Evaluate precision & recall
python evals/run_eval.py -k 15 -v
python evals/run_recall_eval.py -k 15 -v
```

**Done!** 🎉 You now have a complete graph-based retrieval system.

---

## 📖 Complete CLI Reference

### 1. Ingestion - `run_ingestion.py`

Ingest markdown documents into Neo4j knowledge graph.

**Basic Usage:**
```bash
python run_ingestion.py data/documents/
```

**Recommended (Fast):**
```bash
python run_ingestion.py data/markdown_for_rag/ \
  --model claude-3-5-haiku-20241022 \
  --max-workers 30 -v
```

**Options:**
- `-v, --verbose` - Show detailed progress
- `--model` - Claude model (haiku=fast, sonnet=quality)
- `--max-workers` - Concurrent workers (default: 5, recommended: 25-30)
- `--chunk-size` - Chunk size in chars (default: 1000)
- `--chunk-overlap` - Overlap between chunks (default: 200)
- `--recursive` - Process subdirectories
- `--limit-chunks` - Limit chunks (for testing)
- `--keep-existing` - Don't clear existing data

**Environment Variables:**
- `ANTHROPIC_API_KEY` - Required
- `NEO4J_URI` - Default: bolt://localhost:7687
- `NEO4J_USER` - Default: neo4j
- `NEO4J_PASSWORD` - Default: password

---

### 2. Retrieval - `run_retrieval.py`

Query the knowledge graph and retrieve relevant chunks.

**Basic Usage:**
```bash
# Single query
python run_retrieval.py "What is Yuno?"

# Interactive mode
python run_retrieval.py --interactive
```

**With Options:**
```bash
python run_retrieval.py "How does the API work?" \
  -v --top-k 15 --max-hops 2
```

**Options:**
- `-v, --verbose` - Show detailed retrieval process
- `--top-k` - Number of chunks to return (default: 15, optimized)
- `--max-hops` - Graph traversal depth (default: 2)
- `--max-related-entities` - Max related entities (default: 20)
- `-i, --interactive` - Interactive query mode

**Output:**
```
Query: What is Yuno?
Query Entities: yuno
Related Entities Found: 15
Retrieval Time: 2.3s

[1] Score: 0.852 | document.md (chunk 12)
    Matched Entities: yuno, payment, api
    Score Breakdown:
      - Entity Match: 0.900
      - Graph Distance: 0.850
      - Prominence: 0.800
      - Density: 0.850
    Content: Yuno is a payment orchestration platform...
```

---

### 3. Ground Truth Generation - `evals/generate_ground_truth.py`

Generate ground truth data for recall evaluation (one-time setup).

**Usage:**
```bash
python evals/generate_ground_truth.py --regenerate
```

**When to Run:**
- After initial ingestion
- When test cases change
- When adding new documents

**Output:**
- Creates `evals/ground_truth.json`
- Shows statistics: total relevant chunks, avg per query

---

### 4. Precision Evaluation - `evals/run_eval.py`

Evaluate retrieval precision using LLM-as-Judge.

**Usage:**
```bash
# Test different k values
python evals/run_eval.py -k 5 -v
python evals/run_eval.py -k 10 -v
python evals/run_eval.py -k 15 -v  # Recommended

# Save results
python evals/run_eval.py -k 15 --output results/precision_k15.json
```

**Options:**
- `-k` - Number of documents to retrieve (default: 5)
- `-v, --verbose` - Show detailed judgments
- `--output` - Save results to JSON file

**Output:**
```
📊 Aggregate Metrics:
   Average Precision:  27.56%
   Total Relevant:     62 / 225
```

---

### 5. Recall Evaluation - `evals/run_recall_eval.py`

Evaluate retrieval recall using ground truth.

**Usage:**
```bash
# Compare different k values
python evals/run_recall_eval.py -k 5 -v
python evals/run_recall_eval.py -k 10 -v
python evals/run_recall_eval.py -k 15 -v  # Best results
```

**Prerequisites:**
- Must run `generate_ground_truth.py` first
- Requires `evals/ground_truth.json`

**Output:**
```
📊 Aggregate Metrics:
   Average Recall:    51.18%
   Average Precision: 27.56%
   Average F1:        35.82%
```

---

## 📊 Evaluation Results

### k-Value Optimization

Systematically tested k=5, k=10, k=15 to find optimal retrieval size:

| Metric | k=5 | k=10 | k=15 | Best |
|--------|-----|------|------|------|
| **Precision** | 25.33% | 28.00% | 27.56% | **k=10** ✓ |
| **Recall** | 16.29% | 35.37% | **51.18%** | **k=15** ✓ |
| **F1 Score** | 19.4% | 31.2% | **35.8%** | **k=15** ✓ |
| **Retrieved Relevant** | 19/117 | 42/117 | **62/117** | **k=15** ✓ |

### Key Findings

**Recall Improvements:**
- k=5 → k=10: +117% improvement (16% → 35%)
- k=10 → k=15: +45% improvement (35% → 51%)
- k=5 → k=15: +214% improvement (16% → 51%)

**Top Performing Queries (k=15):**
- **Payment**: 83% recall (0% at k=5)
- **Microservices**: 80% recall (40% at k=5)
- **Dashboard**: 64% recall, 60% precision (most balanced)

**Recommendation:** **Use k=15** for best F1 score (35.8%) and recall (51%)

---

## 🏗️ Architecture & Implementation

### System Architecture

```
Query → Entity Extraction → Graph Traversal → Chunk Retrieval → Ranking → Results
         (Claude API)         (Neo4j Cypher)    (Neo4j Query)    (Multi-metric)
```

### Multi-Metric Ranking Algorithm

The system uses a sophisticated 4-component ranking algorithm:

1. **Entity Match Score** (40% weight)
   - Measures overlap between query entities and chunk entities
   - Formula: `matched_count / total_query_entities`

2. **Graph Distance Score** (30% weight)
   - Considers hop distance from query entities
   - Formula: `exp(-distance * 0.5)` (exponential decay)

3. **Entity Prominence Score** (20% weight)
   - Uses mention frequency across corpus
   - Formula: `log(mention_count + 1)` (normalized)

4. **Chunk Density Score** (10% weight)
   - Ratio of entities to chunk length
   - Formula: `entities / (length / 100)`

**Final Score** = weighted combination of all 4 metrics

### Graph Traversal Strategy

```cypher
MATCH (start:Entity)
WHERE start.name IN $query_entities
MATCH path = (start)-[:RELATED_TO*1..{max_hops}]-(related:Entity)
RETURN DISTINCT related.name, related.mention_count, min(length(path)) as distance
ORDER BY distance ASC, mention_count DESC
```

**Benefits:**
- Finds semantically related entities through graph structure
- Exponential expansion discovers broader context
- Mention count sorting prioritizes important entities

---

## 📐 Graph Schema

### Node Types

- **Document** - Source markdown file
  - Properties: `id`, `filename`, `filepath`, `title`, `created_at`

- **Chunk** - Text segments from documents
  - Properties: `id`, `content`, `chunk_index`, `document_id`

- **Entity** - Extracted knowledge entities
  - Properties: `name`, `type`, `mention_count`

- **Topic** - Thematic categories (optional)
  - Properties: `name`, `description`

### Relationship Types

- `(Document)-[:CONTAINS]->(Chunk)` - Document contains chunks
- `(Chunk)-[:NEXT]->(Chunk)` - Sequential chunk ordering
- `(Chunk)-[:MENTIONS]->(Entity)` - Chunk mentions entity
- `(Entity)-[:RELATED_TO]->(Entity)` - Entity relationships
  - Properties: `type`, `source_chunk_id`
- `(Entity)-[:BELONGS_TO]->(Topic)` - Entity categorization

---

## 🔍 Example Queries

Access Neo4j Browser at http://localhost:7474 (username: neo4j, password: password)

### Find Top Entities by Type
```cypher
MATCH (e:Entity {type: "ORGANIZATION"})
RETURN e.name, e.mention_count
ORDER BY e.mention_count DESC
LIMIT 10
```

### Find Relationships Between Entities
```cypher
MATCH (e1:Entity)-[r:RELATED_TO]->(e2:Entity)
RETURN e1.name, r.type, e2.name
LIMIT 20
```

### Trace Entity to Source Documents
```cypher
MATCH (e:Entity {name: "yuno"})
MATCH (c:Chunk)-[:MENTIONS]->(e)
MATCH (d:Document)-[:CONTAINS]->(c)
RETURN d.filename, c.content, c.chunk_index
```

### Find Highly Connected Entities (Hubs)
```cypher
MATCH (e:Entity)-[r:RELATED_TO]-()
WITH e, count(r) as connections
WHERE connections > 5
RETURN e.name, e.type, connections
ORDER BY connections DESC
```

### Multi-Hop Entity Discovery
```cypher
MATCH path = (start:Entity {name: "payment"})-[:RELATED_TO*1..2]-(related:Entity)
RETURN DISTINCT related.name, related.type, length(path) as hops
ORDER BY hops, related.mention_count DESC
LIMIT 20
```

---

## ⚡ Performance & Optimization

### Ingestion Performance

| Configuration | Documents | Time | Speed |
|--------------|-----------|------|-------|
| **Fast** (Haiku, 30 workers) | 50 docs | 30 min | 1.7 docs/min |
| **Quality** (Sonnet, 10 workers) | 50 docs | 2-3 hours | 0.3 docs/min |

**Recommendation:** Use Haiku for 5-10x faster ingestion with good quality

### Retrieval Performance

| k | Retrieval Time | Processing | Results to Review |
|---|----------------|------------|-------------------|
| 5 | ~2.0s | Fastest | 5 chunks |
| 10 | ~2.1s | Fast | 10 chunks |
| 15 | ~2.2s | Still fast | 15 chunks |

**Minimal time impact** for significant quality improvement!

### What k=15 Means in Practice

With k=15, you can expect:
- **Retrieve 62 out of 117 relevant chunks** (53%)
- **~4-5 relevant chunks per query** (out of 15 retrieved)
- **83% recall for simple concepts** like "payment"
- **60-80% recall for specific entities** like microservices, Yuno

### Optimization Tips

**Fast Ingestion:**
```bash
python run_ingestion.py data/docs \
  --model claude-3-5-haiku-20241022 \
  --max-workers 30 -v
```

**Memory Optimization:**
- Process in batches: `--limit-docs 50`
- Increase Neo4j memory in docker-compose.yml
- Use `--keep-existing` for incremental ingestion

**Rate Limiting:**
- Reduce `--max-workers` if hitting API limits
- LangChain handles retries automatically

---

## 🛠️ Troubleshooting

### Neo4j Connection Issues

```bash
# Check status
docker-compose ps

# View logs
docker-compose logs neo4j

# Restart
docker-compose restart neo4j

# Full reset
docker-compose down -v
docker-compose up -d
```

### API Key Issues

```bash
# Verify API key
echo $ANTHROPIC_API_KEY

# Set API key
export ANTHROPIC_API_KEY="sk-ant-api03-xxx"
```

### Ground Truth Missing

```bash
# Generate ground truth
python evals/generate_ground_truth.py --regenerate
```

### Memory Issues

For large document sets:
- Process in batches: `--limit-docs 50 --limit-chunks 1000`
- Increase Neo4j memory in docker-compose.yml
- Use `--keep-existing` to incrementally add data

### Import Errors

```bash
# Ensure venv is activated
source venv/bin/activate

# Reinstall dependencies
pip install -r requirements.txt
```

---

## 📁 Project Structure

```
.
├── run_ingestion.py       # CLI: Ingest documents into Neo4j
├── run_retrieval.py       # CLI: Query the knowledge graph
│
├── ingestion/             # Ingestion pipeline modules
│   ├── config.py          # Configuration and reporting
│   ├── loader.py          # Markdown document loader
│   ├── chunker.py         # Text chunking (LangChain)
│   ├── extractor.py       # Entity extraction (Claude)
│   ├── graph_builder.py   # Neo4j graph construction
│   └── pipeline.py        # Pipeline orchestrator
│
├── retrieval/             # Retrieval system modules
│   ├── config.py          # Retrieval configuration
│   ├── query_extractor.py # Query entity extraction
│   ├── graph_traverser.py # Multi-hop graph traversal
│   ├── chunk_retriever.py # Chunk retrieval from Neo4j
│   ├── ranker.py          # Multi-metric ranking
│   └── retrieval_pipeline.py # Main orchestrator
│
├── evals/                 # Evaluation framework
│   ├── generate_ground_truth.py # CLI: Generate ground truth
│   ├── run_eval.py        # CLI: Precision evaluation
│   ├── run_recall_eval.py # CLI: Recall evaluation
│   ├── precision.py       # Precision calculation
│   ├── recall.py          # Recall calculation
│   ├── ground_truth.py    # Ground truth generation
│   └── test_cases.py      # Test case definitions
│
├── models/                # Data models
│   ├── document.py        # Document and Chunk models
│   └── extraction.py      # Entity and Relationship models
│
├── utils/                 # Utility functions
│   └── helpers.py         # Helper functions
│
├── docker-compose.yml     # Neo4j container setup
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

---

## 🔧 Configuration

### Environment Variables

Create a `.env` file:

```bash
# Required
ANTHROPIC_API_KEY=sk-ant-api03-xxx

# Optional (defaults shown)
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password
NEO4J_DATABASE=neo4j
```

### Programmatic Usage

**Ingestion:**
```python
from ingestion import GraphRAGIngestionPipeline, IngestionConfig

config = IngestionConfig(
    source_dir="data/docs",
    anthropic_api_key="your-key",
    extraction_model="claude-3-5-haiku-20241022",
    max_concurrent_extractions=30
)

pipeline = GraphRAGIngestionPipeline(config)
report = pipeline.run(clear_existing=True)
print(report)
```

**Retrieval:**
```python
from retrieval import GraphRetrievalPipeline, RetrievalConfig

config = RetrievalConfig(
    top_k=15,
    max_graph_hops=2,
    anthropic_api_key="your-key"
)

pipeline = GraphRetrievalPipeline(config)
result = pipeline.retrieve("What is Yuno?", verbose=True)

for chunk in result.chunks:
    print(f"Score: {chunk.score:.3f} | {chunk.document_filename}")
    print(f"Entities: {', '.join(chunk.matched_entities)}")
```

---

## 🎓 Implementation Details

### Technologies Used

- **LangChain** - LLM orchestration and chain composition
- **ChatAnthropic** - Claude API integration
- **Neo4j** - Graph database for knowledge graph
- **Python 3.8+** - Core implementation

### Entity Types Extracted

- `PERSON` - Individuals
- `ORGANIZATION` - Companies, institutions
- `CONCEPT` - Abstract ideas, methodologies
- `TECHNOLOGY` - Technologies, frameworks
- `PRODUCT` - Products, services
- `LOCATION` - Places, cities, countries
- `EVENT` - Events, occurrences
- `DATE` - Temporal references

### Relationship Types

- `WORKS_FOR` - Employment
- `OWNS` - Ownership
- `LOCATED_IN` - Geographic location
- `PART_OF` - Hierarchical membership
- `RELATED_TO` - General connection
- `CREATED_BY` - Creator/creation
- `USES` - Technology usage

### Benefits of This Implementation

1. **No Vector Embeddings Required** - Pure graph-based retrieval
2. **Explainable Results** - See exactly why chunks were retrieved
3. **Multi-Hop Discovery** - Find related entities through graph
4. **Fast Retrieval** - 2-3 seconds per query
5. **Comprehensive Evaluation** - Precision and recall measurement
6. **Optimized for Speed** - 30 min ingestion for 50 docs

---

## 🚀 Complete Workflow Example

```bash
# 1. Setup
docker-compose up -d
export ANTHROPIC_API_KEY="sk-ant-api03-xxx"

# 2. Ingest documents
python run_ingestion.py data/markdown_for_rag/ \
  --model claude-3-5-haiku-20241022 \
  --max-workers 30 -v

# 3. Test retrieval
python run_retrieval.py "What is Yuno?" -v
python run_retrieval.py --interactive

# 4. Generate ground truth
python evals/generate_ground_truth.py --regenerate

# 5. Run evaluations
python evals/run_eval.py -k 15 -v
python evals/run_recall_eval.py -k 15 -v

# 6. Compare different k values
for k in 5 10 15; do
  python evals/run_eval.py -k $k > results/precision_k${k}.txt
  python evals/run_recall_eval.py -k $k > results/recall_k${k}.txt
done
```

---

## 🎯 Use Cases

### Research & Exploration
- **Use k=15** for maximum recall
- Find all relevant information on a topic
- Don't mind reviewing more results
- Example: "What documents discuss payments?"

### Quick Answers
- **Use k=10** for balance
- Get quick answers with good precision
- Fast to review results
- Example: "How does X work?"

### High Confidence Queries
- **Use k=5** for top results only
- When you need only the best matches
- Limited time to review
- Note: May miss important chunks

---

## 📈 Future Enhancements

### Immediate Opportunities

1. **Hybrid Retrieval** (Graph + Vector)
   - Add vector embeddings for semantic search
   - Combine with graph using Reciprocal Rank Fusion
   - Expected: 60-70% recall

2. **Query Expansion**
   - Use graph to find synonyms
   - Expand queries before entity extraction
   - Better handling of generic queries

3. **Caching Layer**
   - Cache query entity extractions
   - Cache graph traversal results
   - 50% faster retrieval

4. **Answer Generation**
   - Use Claude to generate answers from chunks
   - Format context with citations
   - Natural language responses

### Advanced Features

1. **Re-ranking** - Two-stage retrieval with cross-encoder
2. **Adaptive k** - Automatically adjust k based on query type
3. **Query Suggestions** - "People also asked" using graph

---

## 🏆 Key Achievements

1. ✅ **51% recall** with graph-only retrieval (k=15)
2. ✅ **28% precision** maintained across all k values
3. ✅ **214% recall improvement** (k=5 → k=15)
4. ✅ **30-minute ingestion** for 50 documents
5. ✅ **2-3 second** retrieval time
6. ✅ **Comprehensive evaluation** framework
7. ✅ **Clean, production-ready** codebase

---

## 📄 License

MIT License - see LICENSE file for details.

## 🔗 References

- [LangChain Documentation](https://python.langchain.com/)
- [Neo4j Graph Database](https://neo4j.com/)
- [Anthropic Claude API](https://www.anthropic.com/api)
- [Graph RAG Patterns](https://www.microsoft.com/en-us/research/publication/from-local-to-global-a-graph-rag-approach-to-query-focused-summarization/)

---

**Built with ❤️ using LangChain + Claude + Neo4j**
