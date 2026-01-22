"""
SOP #4 — Long-Term User Memory Agent (MemoryAgent)
===================================================

Persistent user memory store using Qdrant that:
- Tracks learning history
- Tracks weak/strong topics
- Maintains evolving vector profile via EMA
- Supports decay + reinforcement

All state stored in Qdrant for persistence across sessions.
"""

import subprocess
import sys
import datetime
import logging
from typing import Optional, Dict, Any, List

# Ensure dependencies are installed
try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        VectorParams, Distance, PointStruct, 
        PayloadSchemaType, Filter, FieldCondition, MatchValue
    )
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "qdrant-client", "-q"])
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        VectorParams, Distance, PointStruct,
        PayloadSchemaType, Filter, FieldCondition, MatchValue
    )

try:
    from fastembed import TextEmbedding
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "fastembed", "-q"])
    from fastembed import TextEmbedding

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION
# ============================================================================

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "user_memory"
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "user_memory"
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
EMBEDDING_DIM = 768
ALPHA = 0.2  # EMA smoothing factor
MAX_HISTORY_LENGTH = 20  # Limit history entries per user

# ============================================================================
# INITIALIZATION
# ============================================================================

# Global client and embedder (lazy-loaded)
_client: Optional[QdrantClient] = None
_embedder: Optional[TextEmbedding] = None


def get_client() -> QdrantClient:
    """Get or create Qdrant client instance. Falls back to in-memory if Docker unavailable."""
    global _client
    if _client is None:
        try:
            logger.info(f"Connecting to Qdrant at {QDRANT_URL}...")
            _client = QdrantClient(url=QDRANT_URL, timeout=5)
            _client.get_collections()  # Test connection
            logger.info("✅ Qdrant client connected")
        except Exception as e:
            logger.warning(f"⚠️ Docker Qdrant unavailable ({e}), using in-memory mode")
            _client = QdrantClient(":memory:")
            _init_memory_collection()
    return _client

def _init_memory_collection():
    """Initialize user_memory collection for in-memory mode."""
    global _client
    from qdrant_client.models import VectorParams, Distance
    _client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={"dense": VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE)}
    )
    logger.info("Created in-memory user_memory collection")


def get_embedder() -> TextEmbedding:
    """Get or create FastEmbed embedder instance."""
    global _embedder
    if _embedder is None:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}...")
        _embedder = TextEmbedding(model_name=EMBEDDING_MODEL)
        logger.info("✅ Embedding model loaded")
    return _embedder


# ============================================================================
# STEP 2: COLLECTION SETUP
# ============================================================================

def setup_memory_collection(recreate: bool = False) -> None:
    """
    Create or recreate the user_memory collection in Qdrant.
    
    Args:
        recreate: If True, delete and recreate collection (for testing)
    """
    client = get_client()
    
    # Check if collection exists
    collections = client.get_collections().collections
    collection_names = [c.name for c in collections]
    
    if COLLECTION_NAME in collection_names:
        if recreate:
            logger.info(f"Recreating collection: {COLLECTION_NAME}")
            client.delete_collection(COLLECTION_NAME)
        else:
            logger.info(f"✅ Collection '{COLLECTION_NAME}' already exists")
            return
    
    # Create collection
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBEDDING_DIM,
            distance=Distance.COSINE
        )
    )
    logger.info(f"✅ Created collection: {COLLECTION_NAME}")
    
    # Create payload index for efficient user lookups
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="user_id",
        field_schema=PayloadSchemaType.KEYWORD
    )
    logger.info("✅ Created payload index on 'user_id'")


# ============================================================================
# STEP 3: CREATE NEW USER MEMORY
# ============================================================================

def create_user(user_id: str) -> Dict[str, Any]:
    """
    Create a new user memory entry in Qdrant.
    
    Args:
        user_id: Unique identifier for the user
        
    Returns:
        The created user payload
    """
    client = get_client()
    embedder = get_embedder()
    
    # Check if user already exists
    existing = get_memory(user_id)
    if existing is not None:
        logger.warning(f"User '{user_id}' already exists, returning existing memory")
        return existing.payload
    
    # Generate initial embedding for new student profile
    initial_text = "new student profile beginner learning"
    # FastEmbed returns a generator of vectors
    vec = list(embedder.embed([initial_text]))[0].tolist()
    
    # Create payload
    payload = {
        "user_id": user_id,
        "topics_weak": [],
        "topics_strong": [],
        "interaction_count": 0,
        "last_active": datetime.datetime.utcnow().isoformat(),
        "history": [],
        "summary": "New user profile initialized.",
        "preferences": {
            "learning_style": "mixed",  # text, video, or mixed
            "difficulty_level": "beginner"
        }
    }
    
    # Upsert to Qdrant
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[PointStruct(
            id=hash(user_id) % (2**63),  # Convert string to numeric ID
            vector=vec,
            payload=payload
        )]
    )
    
    logger.info(f"✅ Created user memory for: {user_id}")
    return payload


# ============================================================================
# STEP 4: MEMORY RETRIEVAL
# ============================================================================

def get_memory(user_id: str) -> Optional[Any]:
    """
    Retrieve user memory from Qdrant.
    
    Args:
        user_id: User identifier
        
    Returns:
        Point object with vector and payload, or None if not found
    """
    client = get_client()
    
    # Search by user_id in payload
    results = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=Filter(
            must=[
                FieldCondition(
                    key="user_id",
                    match=MatchValue(value=user_id)
                )
            ]
        ),
        limit=1,
        with_vectors=True
    )
    
    points = results[0]
    if points:
        return points[0]
    return None


# ============================================================================
# STEP 4: MEMORY UPDATE LOGIC (CORE EMA UPDATE)
# ============================================================================

def update_memory(
    user_id: str,
    event_text: str,
    topic: str,
    event_type: str
) -> Dict[str, Any]:
    """
    Update user memory after an interaction using EMA for vectors.
    
    Engineering model:
    - EMA: new_vec = α * event_vec + (1-α) * old_vec  where α = 0.2
    - Topic reinforcement: success → add to strong, fail → add to weak
    
    Args:
        user_id: User identifier
        event_text: Description of the event (used for embedding)
        topic: Topic/category of the interaction
        event_type: "success" or "fail"
        
    Returns:
        Updated payload
    """
    client = get_client()
    embedder = get_embedder()
    
    # Get existing memory
    mem = get_memory(user_id)
    if mem is None:
        logger.info(f"User '{user_id}' not found, creating new user...")
        create_user(user_id)
        mem = get_memory(user_id)
    
    old_vec = mem.vector
    
    # Encode new event
    event_vec = list(embedder.embed([event_text]))[0].tolist()
    
    # EMA update: new_vec = α * event_vec + (1-α) * old_vec
    new_vec = [
        ALPHA * e + (1 - ALPHA) * o 
        for e, o in zip(event_vec, old_vec)
    ]
    
    # Update payload
    payload = mem.payload.copy()
    payload["interaction_count"] += 1
    payload["last_active"] = datetime.datetime.utcnow().isoformat()
    
    # Topic update based on event type
    if event_type == "success":
        if topic not in payload["topics_strong"]:
            payload["topics_strong"].append(topic)
        # Remove from weak if present
        if topic in payload["topics_weak"]:
            payload["topics_weak"].remove(topic)
    else:
        if topic not in payload["topics_weak"]:
            payload["topics_weak"].append(topic)
    
    # Add to history
    payload["history"].append({
        "event": event_type,
        "topic": topic,
        "time": payload["last_active"]
    })
    
    # Trim history to prevent unbounded growth
    if len(payload["history"]) > MAX_HISTORY_LENGTH:
        payload["history"] = payload["history"][-MAX_HISTORY_LENGTH:]
    
    # Upsert updated memory
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[PointStruct(
            id=mem.id,
            vector=new_vec,
            payload=payload
        )]
    )
    
    logger.info(f"✅ Updated memory for '{user_id}': {event_type} on {topic}")
    return payload


# ============================================================================
# STEP 5: PERIODIC DECAY JOB
# ============================================================================

def decay_all_users(decay_factor: float = 0.9) -> int:
    """
    Apply decay to all user memories - simulates forgetting over time.
    
    This should be run periodically (e.g., daily) to:
    - Trim history lists
    - Keep memory fresh and relevant
    
    Args:
        decay_factor: Not currently used for topic scores (reserved for future)
        
    Returns:
        Number of users processed
    """
    client = get_client()
    
    # Scroll through all users
    offset = None
    processed = 0
    
    while True:
        results = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=100,
            offset=offset,
            with_vectors=True
        )
        
        points, next_offset = results
        
        if not points:
            break
        
        for p in points:
            payload = p.payload.copy()
            
            # Trim topic lists to prevent unbounded growth
            payload["topics_weak"] = payload.get("topics_weak", [])[-MAX_HISTORY_LENGTH:]
            payload["topics_strong"] = payload.get("topics_strong", [])[-MAX_HISTORY_LENGTH:]
            payload["history"] = payload.get("history", [])[-MAX_HISTORY_LENGTH:]
            
            # Decay the vector itself (Simulate forgetting / reducing intensity)
            new_vector = [v * decay_factor for v in p.vector]
            
            # Upsert with trimmed data
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=[PointStruct(
                    id=p.id,
                    vector=new_vector,
                    payload=payload
                )]
            )
            processed += 1
        
        offset = next_offset
        if offset is None:
            break
    
    logger.info(f"✅ Decay applied to {processed} users")
    return processed

def apply_decay_to_vector(vector: List[float], factor: float) -> List[float]:
    """Scaler multiplication for vector decay."""
    return [v * factor for v in vector]


# ============================================================================
# STEP 6: MEMORY QUERY FOR AGENTS
# ============================================================================

def fetch_user_profile(user_id: str) -> Optional[Dict[str, Any]]:
    """
    Fetch structured user profile for use by other agents.
    
    This provides:
    - Weak topics (areas needing improvement)
    - Strong topics (mastered areas)
    - Recent interaction history
    
    Args:
        user_id: User identifier
        
    Returns:
        Structured profile dict, or None if user not found
    """
    mem = get_memory(user_id)
    
    if mem is None:
        return None
    
    payload = mem.payload
    
    return {
        "user_id": user_id,
        "weak": payload.get("topics_weak", []),
        "strong": payload.get("topics_strong", []),
        "recent": payload.get("history", [])[-5:],
        "interaction_count": payload.get("interaction_count", 0),
        "last_active": payload.get("last_active", None),
        "summary": payload.get("summary", ""),
        "preferences": payload.get("preferences", {})
    }


def get_collection_stats() -> Dict[str, Any]:
    """Get statistics about the user_memory collection."""
    client = get_client()
    
    try:
        info = client.get_collection(COLLECTION_NAME)
        return {
            "collection": COLLECTION_NAME,
            "points_count": info.points_count,
            "vectors_count": getattr(info, 'vectors_count', info.points_count),
            "status": info.status.value if hasattr(info.status, 'value') else str(info.status)
        }
    except Exception as e:
        return {"error": str(e)}


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # Initialize
    print("=" * 60)
    print("SOP #4 — Long-Term User Memory Agent")
    print("=" * 60)
    
    # Setup collection
    setup_memory_collection(recreate=False)
    
    # Show stats
    stats = get_collection_stats()
    print(f"\n📊 Collection Stats: {stats}")
    
    print("\n✅ MemoryAgent ready for use!")
    print("\nAvailable functions:")
    print("  - create_user(user_id)")
    print("  - get_memory(user_id)")
    print("  - update_memory(user_id, event_text, topic, event_type)")
    print("  - fetch_user_profile(user_id)")
    print("  - decay_all_users()")
