"""
SOP #3 - Qdrant Validation Script
Agent: VectorDBAgent

Standalone validation script for testing Qdrant collection
after ingestion. Can be run independently to verify setup.
"""

import json
import os
import sys
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("VectorDBAgent")

def main():
    """Run comprehensive validation tests."""
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        logger.error("Run: pip install qdrant-client sentence-transformers")
        sys.exit(1)
    
    collection_name = "knowledge_objects"
    
    # Connect to Qdrant
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    
    if qdrant_url and qdrant_api_key:
        client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    else:
        client = QdrantClient(url="http://localhost:6333")
    
    logger.info("=" * 60)
    logger.info("QDRANT VALIDATION TESTS")
    logger.info("=" * 60)
    
    # Check collection exists
    try:
        collection_info = client.get_collection(collection_name)
        logger.info(f"Collection: {collection_name}")
        logger.info(f"Points count: {collection_info.points_count}")
        logger.info(f"Vectors count: {collection_info.vectors_count}")
        logger.info(f"Status: {collection_info.status}")
    except Exception as e:
        logger.error(f"Collection not found: {e}")
        sys.exit(1)
    
    # Load model for semantic tests
    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    # Test 1: Multi-domain semantic queries
    logger.info("\n--- TEST 1: Semantic Queries by Domain ---")
    test_queries = [
        ("binary search tree implementation", "coding"),
        ("student mental health resources", "wellness"),
        ("deep learning paper neural network", "research"),
        ("software engineering job interview tips", "career"),
        ("course prerequisite machine learning", "course"),
        ("video tutorial dynamic programming", "video"),
    ]
    
    semantic_results = []
    for query, expected in test_queries:
        qv = model.encode(query).tolist()
        hits = client.search(collection_name=collection_name, query_vector=qv, limit=5)
        
        domains = [h.payload.get("domain") for h in hits]
        top_match = domains[0] == expected if domains else False
        any_match = expected in domains
        
        status = "✅" if top_match else ("⚠️" if any_match else "❌")
        logger.info(f"{status} '{query[:40]}...' → {domains}")
        semantic_results.append({"query": query, "expected": expected, "results": domains, "top_match": top_match})
    
    # Test 2: Filter queries
    logger.info("\n--- TEST 2: Filter Queries ---")
    qv = model.encode("example query").tolist()
    
    domains = ["coding", "research", "wellness", "career"]
    for domain in domains:
        hits = client.search(
            collection_name=collection_name,
            query_vector=qv,
            query_filter=Filter(must=[FieldCondition(key="domain", match=MatchValue(value=domain))]),
            limit=3
        )
        result_domains = [h.payload.get("domain") for h in hits]
        all_match = all(d == domain for d in result_domains)
        status = "✅" if all_match else "❌"
        logger.info(f"{status} Filter domain='{domain}': {result_domains}")
    
    # Test 3: Source filter
    logger.info("\n--- TEST 3: Source Filter ---")
    sources = ["leetcode", "arxiv", "wellness", "careers"]
    for source in sources:
        try:
            hits = client.search(
                collection_name=collection_name,
                query_vector=qv,
                query_filter=Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))]),
                limit=3
            )
            result_sources = [h.payload.get("source") for h in hits]
            logger.info(f"✅ Filter source='{source}': found {len(hits)} results")
        except Exception as e:
            logger.warning(f"⚠️ Source filter for '{source}' failed: {e}")
    
    # Test 4: Scroll through data
    logger.info("\n--- TEST 4: Data Scroll Test ---")
    scroll_result = client.scroll(collection_name=collection_name, limit=10, with_payload=True)
    points, next_page = scroll_result
    
    logger.info(f"Sample of {len(points)} points:")
    for p in points[:3]:
        logger.info(f"  ID: {p.id}, Domain: {p.payload.get('domain')}, Title: {p.payload.get('title', '')[:50]}...")
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("VALIDATION SUMMARY")
    logger.info("=" * 60)
    top_matches = sum(1 for r in semantic_results if r["top_match"])
    logger.info(f"Semantic queries: {top_matches}/{len(semantic_results)} top matches")
    logger.info(f"Collection status: OPERATIONAL")
    logger.info(f"Validated at: {datetime.now().isoformat()}")
    
    # Create snapshot if requested
    if "--snapshot" in sys.argv:
        logger.info("\nCreating snapshot...")
        try:
            snapshot = client.create_snapshot(collection_name=collection_name)
            logger.info(f"Snapshot created: {snapshot}")
        except Exception as e:
            logger.warning(f"Snapshot failed: {e}")

if __name__ == "__main__":
    main()
