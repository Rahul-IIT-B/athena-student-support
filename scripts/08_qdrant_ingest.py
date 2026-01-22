"""
SOP #3 - Qdrant Collection Design & Ingestion
Agent: VectorDBAgent

Creates production-style Qdrant collection, ingests vectors with payloads,
and validates retrieval for multi-agent RAG system.
"""

import json
import numpy as np
import os
import sys
import logging
from pathlib import Path
from datetime import datetime

# Setup logging
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("logs/qdrant_ingest.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("VectorDBAgent")

def install_dependencies():
    """Install required packages if not present."""
    import subprocess
    pkgs = ["qdrant-client", "numpy", "sentence-transformers"]
    for p in pkgs:
        try:
            pkg_name = p.replace("-", "_")
            if pkg_name == "qdrant_client":
                from qdrant_client import QdrantClient
            elif pkg_name == "sentence_transformers":
                from sentence_transformers import SentenceTransformer
            else:
                __import__(pkg_name)
        except ImportError:
            logger.info(f"Installing {p}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", p, "-q"])

def connect_to_qdrant():
    """Connect to Qdrant - local Docker or Cloud."""
    from qdrant_client import QdrantClient
    
    # Check for cloud credentials
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    
    if qdrant_url and qdrant_api_key:
        logger.info(f"Connecting to Qdrant Cloud: {qdrant_url}")
        client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    else:
        logger.info("Connecting to local Qdrant at http://localhost:6333")
        client = QdrantClient(url="http://localhost:6333")
    
    # Test connection
    try:
        collections = client.get_collections()
        logger.info(f"Connected! Existing collections: {[c.name for c in collections.collections]}")
    except Exception as e:
        logger.error(f"Failed to connect to Qdrant: {e}")
        logger.error("Make sure Qdrant is running:")
        logger.error("  docker run -d -p 6333:6333 -v qdrant_storage:/qdrant/storage --name qdrant_mas qdrant/qdrant")
        sys.exit(1)
    
    return client

def create_collection(client, collection_name: str, vector_size: int):
    """Create or recreate the knowledge objects collection."""
    from qdrant_client.models import VectorParams, Distance
    
    logger.info(f"Creating collection: {collection_name} (vector_size={vector_size})")
    
    client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE
        )
    )
    
    logger.info(f"Collection '{collection_name}' created successfully")

def create_payload_indexes(client, collection_name: str):
    """Create payload indexes for fast filtering."""
    from qdrant_client.models import PayloadSchemaType
    
    indexes = [
        ("domain", PayloadSchemaType.KEYWORD),
        ("tags", PayloadSchemaType.KEYWORD),
        ("source", PayloadSchemaType.KEYWORD),
    ]
    
    for field_name, field_schema in indexes:
        logger.info(f"Creating payload index: {field_name}")
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=field_schema
        )
    
    logger.info("All payload indexes created")

def batch_upsert(client, collection_name: str, vectors: np.ndarray, payloads: list, batch_size: int = 500):
    """Batch upsert vectors with payloads."""
    from qdrant_client.models import PointStruct
    
    logger.info(f"Preparing {len(payloads)} points for upsert")
    
    points = []
    for i in range(len(vectors)):
        points.append(
            PointStruct(
                id=i,
                vector=vectors[i].tolist(),
                payload=payloads[i]
            )
        )
    
    logger.info(f"Upserting in batches of {batch_size}...")
    
    for i in range(0, len(points), batch_size):
        batch = points[i:i+batch_size]
        client.upsert(
            collection_name=collection_name,
            points=batch
        )
        logger.info(f"Upserted {min(i+batch_size, len(points))} / {len(points)}")
    
    logger.info("All points upserted successfully")

def validate_ingestion(client, collection_name: str, expected_count: int):
    """Validate the ingestion was successful."""
    
    # Count check
    count_result = client.count(collection_name=collection_name)
    actual_count = count_result.count
    
    logger.info(f"Collection count: {actual_count}")
    
    if actual_count != expected_count:
        raise Exception(f"Vector count mismatch! Expected {expected_count}, got {actual_count}")
    
    logger.info("[OK] Count validation passed")
    
    return actual_count

def run_semantic_tests(client, collection_name: str):
    """Run semantic sanity tests."""
    from sentence_transformers import SentenceTransformer
    
    logger.info("Running semantic sanity tests...")
    
    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    test_queries = [
        ("graph traversal algorithms", "coding"),
        ("mental health support helpline", "wellness"),
        ("recent machine learning research", "research"),
        ("data science career roadmap", "career"),
        ("python programming tutorial", "coding"),
        ("course prerequisites and syllabus", "course"),
    ]
    
    results = []
    for query, expected_domain in test_queries:
        query_vector = model.encode(query).tolist()
        
        # Use query_points for newer qdrant-client versions
        response = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=5
        )
        hits = response.points
        
        domains = [h.payload.get("domain", "unknown") for h in hits]
        top_domain = domains[0] if domains else "unknown"
        
        match = top_domain == expected_domain
        results.append({
            "query": query,
            "expected": expected_domain,
            "top_result": top_domain,
            "all_results": domains,
            "match": match
        })
        
        status = "[OK]" if match else "[WARN]"
        logger.info(f"{status} Query: '{query}'")
        logger.info(f"   Expected: {expected_domain}, Got: {domains}")
    
    # Summary
    matches = sum(1 for r in results if r["match"])
    logger.info(f"\nSemantic test results: {matches}/{len(results)} matched expected domain")
    
    return results

def run_filter_tests(client, collection_name: str):
    """Test filtered queries."""
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    from sentence_transformers import SentenceTransformer
    
    logger.info("Running filter tests...")
    
    model = SentenceTransformer("all-MiniLM-L6-v2")
    query_vector = model.encode("programming problem").tolist()
    
    # Test domain filter
    domains_to_test = ["coding", "research", "wellness", "career"]
    
    for domain in domains_to_test:
        response = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=Filter(
                must=[
                    FieldCondition(
                        key="domain",
                        match=MatchValue(value=domain)
                    )
                ]
            ),
            limit=3
        )
        hits = response.points
        
        result_domains = [h.payload.get("domain") for h in hits]
        all_match = all(d == domain for d in result_domains)
        status = "[OK]" if all_match else "[FAIL]"
        logger.info(f"{status} Filter domain='{domain}': got domains {result_domains}")
    
    logger.info("Filter tests completed")

def create_snapshot(client, collection_name: str):
    """Create a backup snapshot."""
    try:
        logger.info(f"Creating snapshot for collection: {collection_name}")
        snapshot_info = client.create_snapshot(collection_name=collection_name)
        logger.info(f"Snapshot created: {snapshot_info}")
        return snapshot_info
    except Exception as e:
        logger.warning(f"Snapshot creation failed (may not be supported on cloud): {e}")
        return None

def main():
    """Main ingestion pipeline."""
    logger.info("=" * 60)
    logger.info("SOP #3 — QDRANT COLLECTION DESIGN & INGESTION")
    logger.info("Agent: VectorDBAgent")
    logger.info("=" * 60)
    
    # Paths
    vectors_path = "data/embeddings/knowledge_vectors.npy"
    payload_path = "data/embeddings/knowledge_payload.json"
    collection_name = "knowledge_objects"
    
    # Check if embeddings exist
    if not os.path.exists(vectors_path) or not os.path.exists(payload_path):
        logger.error("Embeddings not found! Please run 07_generate_knowledge_embeddings.py first.")
        logger.error(f"Expected:")
        logger.error(f"  - {vectors_path}")
        logger.error(f"  - {payload_path}")
        sys.exit(1)
    
    # Install dependencies
    install_dependencies()
    
    # Load vectors and payloads
    logger.info(f"Loading vectors from {vectors_path}")
    vectors = np.load(vectors_path)
    logger.info(f"Loaded vectors with shape: {vectors.shape}")
    
    logger.info(f"Loading payloads from {payload_path}")
    with open(payload_path, "r", encoding="utf-8") as f:
        payloads = json.load(f)
    logger.info(f"Loaded {len(payloads)} payloads")
    
    assert len(vectors) == len(payloads), "Vector/payload count mismatch!"
    
    vector_size = vectors.shape[1]
    
    # Connect to Qdrant
    client = connect_to_qdrant()
    
    # Create collection
    create_collection(client, collection_name, vector_size)
    
    # Create payload indexes
    create_payload_indexes(client, collection_name)
    
    # Batch upsert
    batch_upsert(client, collection_name, vectors, payloads, batch_size=500)
    
    # Validate
    validate_ingestion(client, collection_name, len(payloads))
    
    # Semantic tests
    run_semantic_tests(client, collection_name)
    
    # Filter tests
    run_filter_tests(client, collection_name)
    
    # Create snapshot
    create_snapshot(client, collection_name)
    
    logger.info("=" * 60)
    logger.info("[OK] SOP #3 COMPLETE - QDRANT INGESTION SUCCESSFUL")
    logger.info("=" * 60)
    logger.info(f"Collection: {collection_name}")
    logger.info(f"Total vectors: {len(vectors)}")
    logger.info(f"Vector dimension: {vector_size}")
    logger.info(f"Payload indexes: domain, tags, source")
    logger.info(f"Log file: logs/qdrant_ingest.log")

if __name__ == "__main__":
    main()
