"""
Athena API Backend (Microservice)
Powered by FastAPI & Pydantic
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, List, Optional, Any
import uvicorn
import logging

# Import Core Logic
from orchestrator_agent import handle_query
from memory_agent import create_user, fetch_user_profile
from retriever import retrieve_multimodal

# Configure Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("athena_api")

app = FastAPI(
    title="Athena AI API",
    description="Backend for Living Digital Twin System",
    version="4.0.0"
)

# ==============================================================================
# DATA MODELS (Pydantic)
# ==============================================================================

class UserRequest(BaseModel):
    user_id: str

class QueryRequest(BaseModel):
    user_id: str
    query: str

class MultimodalHit(BaseModel):
    url: str
    title: str
    description: str
    source: str
    media_type: str
    score: float

class AgentResponse(BaseModel):
    intent: str
    message: str
    timestamp: str
    user_id: str
    # Context specific fields (optional)
    recommendations: Optional[List[Dict[str, Any]]] = None
    papers: Optional[List[Dict[str, Any]]] = None
    paths: Optional[List[Dict[str, Any]]] = None
    skills: Optional[List[str]] = None
    resources: Optional[List[Dict[str, Any]]] = None
    helplines: Optional[List[Dict[str, Any]]] = None
    multimodal_context: Optional[Dict[str, Any]] = None

class ProfileResponse(BaseModel):
    user_id: str
    weak: List[str]
    strong: List[str]
    recent: List[Dict[str, Any]]
    interaction_count: int

# ==============================================================================
# ENDPOINTS
# ==============================================================================

@app.get("/")
def health_check():
    return {"status": "active", "system": "Athena AI"}

@app.post("/v1/user")
def register_user(req: UserRequest):
    """Initialize or reset a user session."""
    try:
        create_user(req.user_id)
        logger.info(f"User initialized: {req.user_id}")
        return {"status": "success", "message": f"User {req.user_id} ready."}
    except Exception as e:
        logger.error(f"Error creating user: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/v1/profile/{user_id}", response_model=ProfileResponse)
def get_profile(user_id: str):
    """Get the cognitive state (memory) of the user."""
    try:
        profile = fetch_user_profile(user_id)
        # Ensure interaction_count defaults to 0 if missing
        profile["interaction_count"] = profile.get("interaction_count", 0)
        profile["user_id"] = user_id
        return profile
    except Exception as e:
        logger.error(f"Error fetching profile: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/v1/query", response_model=AgentResponse)
def process_query(req: QueryRequest):
    """Main Orchestrator Endpoint."""
    try:
        logger.info(f"Processing query for {req.user_id}: {req.query}")
        
        # 1. Get Multimodal Context
        mm_context = None
        mm_hits = retrieve_multimodal(req.query, k=1)
        if mm_hits and mm_hits[0].score > 0.75:
             mm_context = mm_hits[0].payload
             mm_context["score"] = mm_hits[0].score

        # 2. Run Agent Orchestrator
        result = handle_query(req.user_id, req.query)
        
        # 3. Inject Multimodal Data
        if mm_context:
            result["multimodal_context"] = mm_context

        return result
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
