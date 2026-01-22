"""
Retrieval Module - Semantic Search over Knowledge Objects
SOP #6 - Hybrid Search (BGE-M3)

Provides Hybrid (Dense + Sparse) search with domain filtering against Qdrant.
"""

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, NamedVector
from fastembed import TextEmbedding, SparseTextEmbedding
from typing import List, Optional, Tuple

# Configuration
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "knowledge_objects"
USE_MEMORY_MODE = True  # Fallback to in-memory if Docker unavailable

# Models - using Optimized ONNX versions (Must match Ingestion!)
DENSE_MODEL_NAME = "BAAI/bge-base-en-v1.5"  # 768d
SPARSE_MODEL_NAME = "prithivida/Splade_PP_en_v1"

# Global clients (lazy loaded)
_client = None
_dense_model = None
_sparse_model = None


def get_client():
    """Get or create Qdrant client. Falls back to in-memory if Docker unavailable."""
    global _client
    if _client is None:
        try:
            from qdrant_client import QdrantClient
            # Try connecting to Docker Qdrant first
            _client = QdrantClient(url=QDRANT_URL, timeout=5)
            _client.get_collections()  # Test connection
            print("✅ Connected to Qdrant Docker")
        except Exception as e:
            print(f"⚠️ Docker Qdrant unavailable ({e}), using in-memory mode")
            from qdrant_client import QdrantClient
            _client = QdrantClient(":memory:")
            # Need to re-ingest data for in-memory mode
            _initialize_memory_collections()
    return _client

def _initialize_memory_collections():
    """Initialize collections with sample data for in-memory mode."""
    global _client
    from qdrant_client.models import VectorParams, Distance
    # Create minimal collection for demo
    _client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": VectorParams(size=768, distance=Distance.COSINE)
        }
    )


def get_models() -> Tuple[TextEmbedding, SparseTextEmbedding]:
    """Get or create FastEmbed models."""
    global _dense_model, _sparse_model
    if _dense_model is None or _sparse_model is None:
        print("🧠 Loading FastEmbed Models for Retrieval...")
        _dense_model = TextEmbedding(model_name=DENSE_MODEL_NAME)
        _sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)
    return _dense_model, _sparse_model


def retrieve(query: str, domain: Optional[str] = None, k: int = 5) -> List:
    """
    Hybrid (Dense + Sparse) search using FastEmbed.
    """
    client = get_client()
    dense_model, sparse_model = get_models()
    
    # Encode Hybrid Query
    # FastEmbed returns generators, we take the first item
    dense_vec = list(dense_model.embed([query]))[0]
    sparse_vec_obj = list(sparse_model.embed([query]))[0]
    
    # Convert sparse to Qdrant format
    # FastEmbed SparseEmbedding object has .indices and .values (numpy arrays)
    sparse_indices = sparse_vec_obj.indices.tolist()
    sparse_values = sparse_vec_obj.values.tolist()
    
    # Build filter
    search_filter = None
    if domain:
        search_filter = Filter(
            must=[FieldCondition(key="domain", match=MatchValue(value=domain))]
        )
    
    try:
        # True Hybrid Search (The "Best Way")
        # Uses Reciprocal Rank Fusion (RRF) to combine Semantic (Dense) + Keyword (Sparse) results
        
        from qdrant_client import models
        
        # 1. Prepare Sparse Query Vector
        sparse_vec = models.SparseVector(
            indices=sparse_indices,
            values=sparse_values
        )
        
        # 2. Execute Hybrid Query with RRF Fusion
        # We prefetch results from both Dense and Sparse indices, then fuse them.
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=dense_vec.tolist(),
                    using="dense",
                    filter=search_filter,
                    limit=k * 2  # Fetch more candidates for fusion
                ),
                models.Prefetch(
                    query=sparse_vec,
                    using="sparse",
                    filter=search_filter,
                    limit=k * 2
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=k,
            with_payload=True
        ).points
        
        return results
    except Exception as e:
        print(f"⚠️ Search error: {e}")
        # Fallback to simple Dense search if Fusion fails
        try:
            print("   (Falling back to Dense-only search...)")
            return client.query_points(
                collection_name=COLLECTION_NAME,
                query=dense_vec.tolist(),
                using="dense",
                filter=search_filter,
                limit=k,
                with_payload=True
            ).points
        except Exception as e2:
             print(f"   ❌ Fallback failed: {e2}")
             return []

def retrieve_multimodal(query: str, k: int = 1) -> List:
    """
    Search the multimodal gallery using Text-to-Image (via Text-to-Text proxy).
    """
    client = get_client()
    dense_model, _ = get_models()
    
    # 1. Embed query
    query_vec = list(dense_model.embed([query]))[0].tolist()
    
    # 2. Search multimodal collection
    try:
        results = client.query_points(
            collection_name="multimodal_gallery",
            query=query_vec,
            limit=k,
            with_payload=True
        ).points
        return results
    except Exception as e:
        print(f"⚠️ Multimodal search error: {e}")
        return []

if __name__ == "__main__":
    print("Testing BGE-M3 Retriever...")
    hits = retrieve("dynamic programming", domain="coding", k=3)
    if hits:
        print(f"Found: {hits[0].payload['title']}")
