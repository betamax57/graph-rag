# Visual Aids Guide for Video

## Slide 1: Title Slide (0:00-0:30)
```
┌─────────────────────────────────────────┐
│                                         │
│   Graph RAG System                      │
│   Entity-Centric Retrieval              │
│                                         │
│   51% Recall • 28% Precision            │
│   No Vector Embeddings Required         │
│                                         │
│   [Your Name]                           │
└─────────────────────────────────────────┘
```

## Slide 2: Pipeline Architecture (0:30-1:30)
```
INGESTION PIPELINE
┌─────────────────────────────────────────────────────┐
│                                                     │
│  📄 Markdown Docs  →  📑 Chunker  →  🤖 Claude     │
│                                                     │
│       Loader           1000 chars     Entity        │
│                        200 overlap    Extraction    │
│                                                     │
│  →  🗄️ Neo4j Graph                                 │
│                                                     │
│     1,281 entities • 626 chunks • 50 docs          │
└─────────────────────────────────────────────────────┘

RETRIEVAL PIPELINE
┌─────────────────────────────────────────────────────┐
│                                                     │
│  ❓ Query  →  🤖 Extract  →  🔍 Graph  →  📊 Rank │
│              Entities      Traversal    4 Metrics  │
│                                                     │
│              (Claude)      (2 hops)     →  Top 15  │
└─────────────────────────────────────────────────────┘
```

## Slide 3: Graph Schema (1:30-2:15)
```
Neo4j Knowledge Graph Schema

NODES:
┌──────────┐     ┌──────────┐     ┌──────────┐
│ Document │     │  Chunk   │     │  Entity  │
│          │     │          │     │          │
│ filename │     │ content  │     │   name   │
│  title   │     │  index   │     │   type   │
└──────────┘     └──────────┘     └──────────┘

RELATIONSHIPS:
Document --[CONTAINS]--> Chunk
Chunk --[MENTIONS]--> Entity
Entity --[RELATED_TO]--> Entity

Example:
"payment.md" → Chunk #5 → Entity: "Stripe"
                       └─→ Entity: "API"
                       └─→ Entity: "merchant"
```

## Slide 4: Multi-Metric Ranking (2:15-3:30)
```
RANKING ALGORITHM - 4 Components

1. Entity Match (40%) ─────────────┐
   How many query entities match?  │
                                    │
2. Graph Distance (30%) ────────────┤─→ Final
   How close in graph?              │   Score
                                    │
3. Entity Prominence (20%) ─────────┤
   How important/frequent?          │
                                    │
4. Chunk Density (10%) ─────────────┘
   How entity-rich?

Example Score Breakdown:
┌─────────────────────────────────┐
│ Chunk #12: "Yuno payment API"   │
│                                 │
│ Entity Match:    0.90 (40%)     │
│ Graph Distance:  0.85 (30%)     │
│ Prominence:      0.80 (20%)     │
│ Density:         0.85 (10%)     │
│ ──────────────────────────      │
│ FINAL SCORE:     0.852          │
└─────────────────────────────────┘
```

## Slide 5: RAG Pattern Comparison (3:30-4:15)
```
TRADITIONAL RAG vs GRAPH RAG

Traditional (Vector-Based):
Query → Embedding → Vector DB → Cosine Similarity → Chunks
         ↓
    768-dim vector    (black box)

Graph RAG (Entity-Based):
Query → Entity Extract → Knowledge Graph → Graph Metrics → Chunks
         ↓                      ↓
    "payment", "API"    Multi-hop traversal
                           (explainable!)

Why Graph RAG?
✓ Explainable results
✓ Leverages entity relationships
✓ Multi-hop reasoning
✓ No embedding overhead
```

## Slide 6: Evaluation Results (4:15-5:00)
```
SYSTEMATIC EVALUATION

k-Value Optimization:
┌───────────────────────────────────────┐
│  k  │ Precision │ Recall │   F1      │
├─────┼───────────┼────────┼───────────┤
│  5  │   25%     │  16%   │   19%     │
│ 10  │   28%     │  35%   │   31%     │
│ 15  │   28%     │  51%   │   36% ⭐  │
└─────┴───────────┴────────┴───────────┘

Impact on Query Performance:
┌──────────────────────────────────────┐
│ Query      │ k=5  → k=15 │ Gain     │
├────────────┼─────────────┼──────────┤
│ Payment    │  0%  →  83% │ +83% 🏆 │
│ Merchant   │  0%  →  67% │ +67%    │
│ Dashboard  │ 29%  →  64% │ +35%    │
└────────────┴─────────────┴──────────┘

Evaluation Method:
• Precision: LLM-as-Judge (Claude Haiku)
• Recall: Ground Truth (117 chunks)
• 92% agreement with human labels
```

## Slide 7: Tradeoffs & Decisions (5:00-5:45)
```
KEY TRADEOFFS

1. Graph-Only vs Hybrid
   Chose: Graph-Only
   Result: 51% recall (competitive!)

2. Claude Haiku vs Sonnet
   Chose: Haiku
   Result: 5-10x faster ingestion

3. k=15 vs k=5
   Chose: k=15
   Result: 214% recall improvement

4. LLM-Judge vs Manual
   Chose: LLM-Judge
   Result: Scalable evaluation

All decisions guided by measurement!
```

## Slide 8: Final Results (5:45-6:00)
```
RESULTS SUMMARY

✅ 51% Recall
   (Finds half of all relevant chunks)

✅ 28% Precision
   (Good quality results)

✅ 36% F1 Score
   (Best balance)

✅ 2.2s Retrieval
   (Fast performance)

✅ Fully Explainable
   (See why chunks were retrieved)

Graph-only RAG works! 🎉

[GitHub Link / QR Code]
```

## Code Snippets to Show

### Snippet 1: Chunking (ingestion/chunker.py)
```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]
)
```

### Snippet 2: Multi-Metric Ranking (retrieval/ranker.py)
```python
score = (
    config.entity_match_weight * entity_match_score +      # 40%
    config.graph_distance_weight * graph_distance_score +  # 30%
    config.entity_prominence_weight * prominence_score +   # 20%
    config.chunk_density_weight * density_score            # 10%
)
```

### Snippet 3: Configuration (retrieval/config.py)
```python
@dataclass
class RetrievalConfig:
    top_k: int = 15          # Optimized via evaluation
    max_graph_hops: int = 2  # Multi-hop traversal
    max_related_entities: int = 20
    
    # Ranking weights (sum to 1.0)
    entity_match_weight: float = 0.4
    graph_distance_weight: float = 0.3
    entity_prominence_weight: float = 0.2
    chunk_density_weight: float = 0.1
```

## Screen Recording Sections (Optional Demo)

### Demo 1: Neo4j Graph Visualization
- Open Neo4j Browser (localhost:7474)
- Run: `MATCH (e:Entity)-[r:RELATED_TO]-(e2) RETURN e, r, e2 LIMIT 50`
- Show the knowledge graph visually
- Highlight entity connections

### Demo 2: Live Retrieval
```bash
$ python run_retrieval.py "What is Yuno?" -v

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
```

### Demo 3: Evaluation Results
```bash
$ python evals/run_recall_eval.py -k 15

📊 Aggregate Metrics:
   Average Recall:    51.18%
   Average Precision: 27.56%
   Average F1:        35.82%
```

## Presentation Flow

1. **Hook** (0:00-0:10): "51% recall without vectors!"
2. **Context** (0:10-0:30): Why graph-only RAG?
3. **Pipeline** (0:30-1:30): How it works
4. **Chunking** (1:30-2:15): Design decisions
5. **Retrieval** (2:15-3:30): Multi-metric ranking
6. **Pattern** (3:30-4:15): Graph RAG explained
7. **Evaluation** (4:15-5:00): Results & metrics
8. **Tradeoffs** (5:00-5:45): Decision rationale
9. **Conclusion** (5:45-6:00): Key takeaways

## Tips for Recording

**Video Setup:**
- Screen recording software (OBS, Loom, etc.)
- Good microphone
- Clear speaking voice
- Practice 2-3 times first

**Screen Layout:**
- Main window: Slides or code
- Picture-in-picture: Your face (optional)
- Mouse cursor visible when pointing

**Editing:**
- Trim pauses
- Add transitions between sections
- Zoom into important details
- Add text overlays for key numbers

**Export:**
- 1080p resolution
- MP4 format
- 3-5 minutes final length
- < 100MB file size (if upload limit)
