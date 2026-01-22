"""
Qdrant Knowledge Ingestion Script
SOP #6 - Multi-Agent Orchestrator
Upgrade: FastEmbed Hybrid (BGE-Base + SPLADE)
"""

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance, PointStruct,
    PayloadSchemaType, SparseVectorParams, SparseIndexParams
)
import json
import os
import numpy as np
from tqdm import tqdm
import sys
import subprocess

# Auto-install fastembed if missing
try:
    from fastembed import TextEmbedding, SparseTextEmbedding
except ImportError:
    print("📦 Installing fastembed...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "fastembed", "-q"])
    from fastembed import TextEmbedding, SparseTextEmbedding

# Configuration
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "knowledge_objects"
BATCH_SIZE = 32  # FastEmbed handles batches well
OUTPUT_DIR = './output'
KNOWLEDGE_BASE_FILE = 'knowledge_base_v1.json'

# Models - using Optimized ONNX versions
DENSE_MODEL_NAME = "BAAI/bge-base-en-v1.5"  # 768d, Fast, Strong
SPARSE_MODEL_NAME = "prithivida/Splade_PP_en_v1" # SOTA Sparse

def load_knowledge_base():
    path = os.path.join(OUTPUT_DIR, KNOWLEDGE_BASE_FILE)
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def create_collection(client: QdrantClient):
    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in collections:
        print(f"⚠️ Collection '{COLLECTION_NAME}' exists. Recreating...")
        client.delete_collection(COLLECTION_NAME)
    
    # Hybrid: Dense (768) + Sparse
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": VectorParams(
                size=768,
                distance=Distance.COSINE
            )
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(
                index=SparseIndexParams(
                    on_disk=True,
                )
            )
        }
    )
    print(f"✅ Created HYBRID collection '{COLLECTION_NAME}' (768d + Sparse)")
    
    for field in ["domain", "source", "tags"]:
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name=field,
            field_schema=PayloadSchemaType.KEYWORD
        )

def ingest_vectors_hybrid(client: QdrantClient, records):
    """Generate and ingest in streamed batches to save RAM."""
    
    # Prepare texts
    documents = []
    print("📝 Preparing documents...")
    for r in records:
        text = f"{r.get('title', '')} {r.get('content', '')} {' '.join(r.get('tags', []))}"
        documents.append(text)
    
    print(f"🚀 Loading FastEmbed Models (Uses ONNX Runtime = parallel CPU workers)...")
    dense_model = TextEmbedding(model_name=DENSE_MODEL_NAME)
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)
    
    print(f"⚡ Generating & Ingesting (Batch Size: {BATCH_SIZE})...")
    
    # FastEmbed generators
    # We zip them to process in lock-step
    dense_gen = dense_model.embed(documents, batch_size=BATCH_SIZE)
    sparse_gen = sparse_model.embed(documents, batch_size=BATCH_SIZE)
    
    points = []
    total = len(documents)
    
    # Iterate through both generators
    # Note: embed() returns plain numpy arrays/dicts per document
    
    pbar = tqdm(total=total, desc="Ingesting")
    
    batch_idx = 0
    
    # Manual batching from generators
    # embed() is a generator yielding vectors one by one
    for i, (dense_vec, sparse_vec) in enumerate(zip(dense_gen, sparse_gen)):
        
        # sparse_vec is a SparseEmbedding object or dict? 
        # FastEmbed SparseTextEmbedding.embed yields SparseEmbedding(values=..., indices=...)
        
        point = PointStruct(
            id=i,
            vector={
                "dense": dense_vec.tolist(),
                "sparse": {
                    "indices": sparse_vec.indices.tolist(),
                    "values": sparse_vec.values.tolist()
                }
            },
            payload={
                "id": records[i].get("id", f"record_{i}"),
                "domain": records[i].get("domain", "unknown"),
                "title": records[i].get("title", ""),
                "content": records[i].get("content", ""),
                "tags": records[i].get("tags", []),
                "metadata": records[i].get("metadata", {}),
                "source": records[i].get("source", "unknown"),
                "created_at": records[i].get("created_at", "")
            }
        )
        points.append(point)
        
        if len(points) >= BATCH_SIZE:
            client.upsert(collection_name=COLLECTION_NAME, points=points)
            points = []
            pbar.update(BATCH_SIZE)
        
        batch_idx += 1
        
    if points:
        client.upsert(collection_name=COLLECTION_NAME, points=points)
        pbar.update(len(points))
            
    pbar.close()
    print(f"✅ Ingestion Complete!")

def main():
    print("=" * 60)
    print("QDRANT FAST-EMBED INGESTION (Optimized)")
    print("=" * 60)
    client = QdrantClient(url=QDRANT_URL)
    records = load_knowledge_base()
    create_collection(client)
    ingest_vectors_hybrid(client, records)

if __name__ == "__main__":
    main()
