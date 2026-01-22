"""
SOP #3 - Step 2: Generate Knowledge Base Embeddings
Agent: VectorDBAgent

Generates embeddings from the unified knowledge base and prepares
vectors + payloads for Qdrant ingestion.
"""

import json
import numpy as np
import os
import sys
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("logs/embedding_generation.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("VectorDBAgent")

def install_dependencies():
    """Install required packages if not present."""
    import subprocess
    pkgs = ["sentence-transformers", "numpy"]
    for p in pkgs:
        try:
            __import__(p.replace("-", "_"))
        except ImportError:
            logger.info(f"Installing {p}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", p, "-q"])

def load_knowledge_base(path: str) -> list:
    """Load the unified knowledge base."""
    logger.info(f"Loading knowledge base from {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    logger.info(f"Loaded {len(data)} records")
    return data

def create_embedding_text(record: dict) -> str:
    """Create text for embedding from a knowledge base record."""
    # Combine title, content, and tags for rich semantic representation
    title = record.get("title", "")
    content = record.get("content", "")
    tags = record.get("tags", [])
    domain = record.get("domain", "")
    
    # Truncate content if too long (model has max sequence length)
    content_text = content[:500] if len(content) > 500 else content
    tags_text = " ".join(tags) if isinstance(tags, list) else str(tags)
    
    embedding_text = f"{title} {content_text} {tags_text} {domain}"
    return embedding_text.strip()

def create_payload(record: dict, idx: int) -> dict:
    """Create Qdrant payload from a knowledge base record."""
    return {
        "id": record.get("id", f"record_{idx}"),
        "domain": record.get("domain", "unknown"),
        "title": record.get("title", ""),
        "content": record.get("content", ""),
        "tags": record.get("tags", []),
        "source": record.get("source", "unknown"),
        "metadata": record.get("metadata", {}),
        "created_at": record.get("created_at", "")
    }

def generate_embeddings():
    """Main embedding generation pipeline."""
    # Paths
    input_path = "output/knowledge_base_v1.json"
    vectors_path = "data/embeddings/knowledge_vectors.npy"
    payload_path = "data/embeddings/knowledge_payload.json"
    
    # Create output directory
    os.makedirs("data/embeddings", exist_ok=True)
    
    # Load knowledge base
    if not os.path.exists(input_path):
        logger.error(f"Knowledge base not found at {input_path}")
        logger.error("Please run SOP #1 (normalization) first!")
        sys.exit(1)
    
    records = load_knowledge_base(input_path)
    
    # Install dependencies if needed
    install_dependencies()
    
    # Load embedding model
    from sentence_transformers import SentenceTransformer
    logger.info("Loading SentenceTransformer model: all-MiniLM-L6-v2")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    # Create embedding texts
    logger.info("Preparing texts for embedding...")
    texts = [create_embedding_text(record) for record in records]
    
    # Generate embeddings
    logger.info(f"Generating embeddings for {len(texts)} records...")
    embeddings = model.encode(
        texts, 
        show_progress_bar=True,
        batch_size=64,
        convert_to_numpy=True
    )
    
    logger.info(f"Generated embeddings with shape: {embeddings.shape}")
    
    # Create payloads
    logger.info("Creating payloads...")
    payloads = [create_payload(record, idx) for idx, record in enumerate(records)]
    
    # Save vectors as numpy array
    logger.info(f"Saving vectors to {vectors_path}")
    np.save(vectors_path, embeddings)
    
    # Save payloads as JSON
    logger.info(f"Saving payloads to {payload_path}")
    with open(payload_path, "w", encoding="utf-8") as f:
        json.dump(payloads, f, indent=2, ensure_ascii=False)
    
    # Verification
    loaded_vectors = np.load(vectors_path)
    with open(payload_path, "r", encoding="utf-8") as f:
        loaded_payloads = json.load(f)
    
    logger.info("=" * 50)
    logger.info("EMBEDDING GENERATION COMPLETE")
    logger.info("=" * 50)
    logger.info(f"Vectors shape: {loaded_vectors.shape}")
    logger.info(f"Payloads count: {len(loaded_payloads)}")
    logger.info(f"Vector dimension: {loaded_vectors.shape[1]}")
    
    # Domain distribution
    domain_counts = {}
    for p in loaded_payloads:
        domain = p.get("domain", "unknown")
        domain_counts[domain] = domain_counts.get(domain, 0) + 1
    
    logger.info("Domain distribution:")
    for domain, count in sorted(domain_counts.items()):
        logger.info(f"  {domain}: {count}")
    
    assert loaded_vectors.shape[0] == len(loaded_payloads), "Vector/payload count mismatch!"
    logger.info("✅ Verification passed: vectors and payloads match")
    
    return loaded_vectors.shape

if __name__ == "__main__":
    generate_embeddings()
