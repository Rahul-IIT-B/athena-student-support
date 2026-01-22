# Athena: The Living Digital Twin
## Multi-Agent Student Support System

> **Convolve 4.0 - Pan-IIT AI/ML Hackathon**  
> *Search, Memory, and Recommendations for Societal Impact*

---

## 1. Problem Statement

### The Crisis in Student Support
**80% of students** face academic stress, career uncertainty, and mental health challenges without personalized guidance. Existing systems are:
- **Static**: Same advice for everyone
- **Fragmented**: Separate tools for coding practice, research, career, wellness
- **Memoryless**: Every interaction starts from zero

### Our Solution: Athena
An AI system that **grows with you** - remembering your journey, understanding your weaknesses, and providing personalized guidance across all aspects of student life.

---

## 2. System Design

### Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         STREAMLIT UI                             │
│                    (Thin Client - app.py)                        │
└─────────────────────────┬───────────────────────────────────────┘
                          │ HTTP REST API
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                      FASTAPI BACKEND                             │
│                        (api.py)                                  │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │              ORCHESTRATOR AGENT                            │  │
│  │           (orchestrator_agent.py)                          │  │
│  │  ┌─────────┬─────────┬─────────┬─────────┐               │  │
│  │  │ Coding  │Research │ Career  │Wellness │               │  │
│  │  │ Agent   │ Agent   │ Agent   │ Agent   │               │  │
│  │  └────┬────┴────┬────┴────┬────┴────┬────┘               │  │
│  └───────┼─────────┼─────────┼─────────┼─────────────────────┘  │
│          │         │         │         │                         │
│  ┌───────▼─────────▼─────────▼─────────▼─────────────────────┐  │
│  │                    MEMORY AGENT                            │  │
│  │               (memory_agent.py)                            │  │
│  │         EMA Vector • Interaction History                   │  │
│  └───────────────────────────┬───────────────────────────────┘  │
│                              │                                   │
│  ┌───────────────────────────▼───────────────────────────────┐  │
│  │                    LLM ENGINE                              │  │
│  │               (llm_engine.py)                              │  │
│  │            Google Gemini RAG Integration                   │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────┬───────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────┐
│                         QDRANT                                   │
│                  (Vector Database - Docker)                      │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  knowledge_objects (5,540 vectors)                        │  │
│  │  • Coding: 3,600 LeetCode problems                        │  │
│  │  • Research: 1,143 ArXiv papers                           │  │
│  │  • Career: 600 paths & jobs                               │  │
│  │  • Wellness: 36 resources                                 │  │
│  ├───────────────────────────────────────────────────────────┤  │
│  │  user_memory (Evolving User Profiles)                     │  │
│  │  • EMA Cognitive Vector                                   │  │
│  │  • Weak/Strong Topics                                     │  │
│  │  • Interaction History                                    │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### Why Qdrant is Critical
1. **Hybrid Search**: Dense (BGE-base) + Sparse (SPLADE) vectors for semantic + keyword retrieval
2. **Metadata Filtering**: Domain-specific routing (coding/research/career/wellness)
3. **Real-time Updates**: EMA vectors updated after every interaction
4. **Persistent Memory**: User profiles survive across sessions

---

## 3. Multimodal Strategy

### Data Types
| Type | Count | Embedding Model | Use Case |
|------|-------|-----------------|----------|
| Text (LeetCode) | 3,600 | BGE-base-en-v1.5 | Coding practice |
| Text (ArXiv) | 1,143 | BGE-base-en-v1.5 | Research papers |
| Text (Careers) | 600 | BGE-base-en-v1.5 | Career guidance |
| Text (Wellness) | 36 | BGE-base-en-v1.5 | Mental health |
| Images | 5 | CLIP | Visual learning aids |

### Embedding Pipeline
```python
# Dense: Semantic understanding
dense_model = TextEmbedding("BAAI/bge-base-en-v1.5")  # 768d

# Sparse: Keyword matching  
sparse_model = SparseTextEmbedding("prithivida/Splade_PP_en_v1")

# Combined for hybrid search
```

---

## 4. Search / Memory / Recommendation Logic

### Search: Hybrid Retrieval
```python
# Qdrant query with metadata filter
results = client.search(
    collection_name="knowledge_objects",
    query_vector=NamedVector(name="dense", vector=embedding),
    query_filter=Filter(must=[
        FieldCondition(key="domain", match=MatchValue(value="coding"))
    ]),
    limit=5
)
```

### Memory: EMA Cognitive Vector
The **Exponential Moving Average (EMA)** system tracks user knowledge evolution:

```python
# After each interaction
new_ema = alpha * query_embedding + (1 - alpha) * old_ema

# Alpha = 0.3 (30% weight to new, 70% to historical)
```

**Weak/Strong Topic Detection:**
- Similarity > 0.7 → Topic marked "strong"
- Similarity < 0.3 → Topic marked "weak"
- Weak topics trigger foundational content recommendations

### Recommendations: Personalized Query Rewriting
```python
if user_profile["weak"]:
    query = f"{query} (focus on: {', '.join(weak_topics)} fundamentals)"
```

---

## 5. Limitations & Ethics

### Known Limitations
- **Cold Start**: New users need 3-5 interactions before personalization kicks in
- **Keyword Routing**: Intent detection uses keyword matching (could use LLM)
- **Limited Wellness Data**: Only 36 resources vs 3,600 coding problems

### Ethical Considerations
- **Distress Detection**: Queries with crisis signals ("panic", "depression") route immediately to wellness resources
- **Privacy**: All user data stored locally in Qdrant, no external transmission
- **No Harmful Advice**: LLM responses grounded in retrieved facts, not hallucinated

---

## 6. Quick Start

### Prerequisites
- Python 3.10+
- Docker Desktop

### Setup
```powershell
# 1. Start Qdrant
docker start qdrant_mas

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set API key
$env:GEMINI_API_KEY="your-key-here"

# 4. Start backend
python -m uvicorn api:app --host 0.0.0.0 --port 8000

# 5. Start frontend (new terminal)
streamlit run app.py --server.port 8501

# 6. Open http://localhost:8501
```

---

## 7. Core Files

| File | Purpose |
|------|---------|
| `api.py` | FastAPI backend REST endpoints |
| `app.py` | Streamlit frontend UI |
| `orchestrator_agent.py` | Multi-agent routing & coordination |
| `memory_agent.py` | User profile & EMA vector management |
| `retriever.py` | Qdrant hybrid search |
| `llm_engine.py` | Gemini RAG integration |
| `ingest_knowledge.py` | Data ingestion pipeline |

---

## 8. Demo Scenarios

### Scenario 1: Personalized Coding Help
```
User: "I'm weak in dynamic programming"
System: Detects weakness → Updates EMA → Returns foundational DP problems
Next query automatically biased toward DP fundamentals
```

### Scenario 2: Crisis Support
```
User: "I'm panicking about exams ahhhh"
System: Distress override → Routes to Wellness → Provides calming resources
```

### Scenario 3: Research Discovery
```
User: "Latest papers on transformers"
System: Retrieves recent ArXiv papers → LLM synthesizes key findings
```

---

## Team
**Athena AI** - Convolve 4.0 Submission
