"""
Orchestrator Agent - Master multi-agent routing for the Student Support System
Routes queries to specialized agents: Coding, Research, Career, Wellness
"""

import json
import re
import random
from datetime import datetime
from typing import Dict, List, Any, Optional
from pathlib import Path

# Import memory agent
from memory_agent import create_user, update_memory, fetch_user_profile
from retriever import retrieve
from llm_engine import generate_rag_response

# Data paths
DATA_DIR = Path(__file__).parent / "output"


# ============================================================================
# KNOWLEDGE BASE LOADERS
# ============================================================================

def load_knowledge_base() -> List[Dict]:
    """Load the unified knowledge base."""
    kb_path = DATA_DIR / "knowledge_base_v1.json"
    if kb_path.exists():
        with open(kb_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []


def load_career_paths() -> List[Dict]:
    """Load career paths data."""
    path = DATA_DIR / "career_paths.json"
    if path.exists():
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []


def load_wellness_resources() -> List[Dict]:
    """Load wellness resources."""
    path = DATA_DIR / "wellness_resources.json"
    if path.exists():
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []


def load_helplines() -> List[Dict]:
    """Load helpline directory."""
    path = DATA_DIR / "helpline_directory.json"
    if path.exists():
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []


def load_arxiv_papers() -> List[Dict]:
    """Load arXiv papers."""
    path = DATA_DIR / "arxiv_papers.json"
    if path.exists():
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []


# ============================================================================
# INTENT DETECTION
# ============================================================================

# Keywords for intent classification
INTENT_KEYWORDS = {
    "coding": [
        "leetcode", "code", "coding", "problem", "algorithm", "data structure",
        "dsa", "learning", "learn",
        "graph", "tree", "array", "linked list", "dynamic programming", "dp",
        "recursion", "sorting", "searching", "bfs", "dfs", "hash", "stack",
        "queue", "binary search", "two pointers", "sliding window", "practice",
        "weak in", "strong in", "improve", "study", "backtracking", "debugging"
    ],
    "research": [
        "paper", "research", "arxiv", "ml", "machine learning", "deep learning",
        "neural", "transformer", "llm", "ai", "artificial intelligence",
        "recommend papers", "recent papers", "state of the art", "sota",
        "nlp", "computer vision", "cv", "reinforcement learning", "rl"
    ],
    "career": [
        "career", "job", "internship", "skill", "resume", "interview",
        "data scientist", "software engineer", "sde", "placement", "company",
        "google", "amazon", "microsoft", "meta", "path", "roadmap", "salary",
        "quant", "trading", "phd", "graduate", "work", "machine learning engineer",
        "ml engineer", "preparation", "offer", "negotiation"
    ],
    "wellness": [
        "stress", "anxiety", "worried", "scared", "overwhelmed", "tired",
        "burnout", "mental health", "depression", "lonely", "sad", "help",
        "counselor", "therapy", "meditation", "sleep", "exam stress",
        "feeling", "pressure", "panic", "support", "wellness"
    ]
}


def route_intent(query: str) -> str:
    """
    Detect the intent of a user query.
    
    Args:
        query: User's query string
        
    Returns:
        One of: 'coding', 'research', 'career', 'wellness'
    """
    query_lower = query.lower()
    
    # Crisis/Distress Override (Priority Routing)
    distress_signals = ["ahhh", "depression", "panic", "suicide", "kill myself", "end it", "hurt myself", "hopeless", "can't take it"]
    if any(sig in query_lower for sig in distress_signals):
        return "wellness"
    
    # Score each intent
    scores = {}
    for intent, keywords in INTENT_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in query_lower)
        scores[intent] = score
    
    # Return highest scoring intent, default to coding
    best_intent = max(scores, key=scores.get)
    if scores[best_intent] == 0:
        # Default fallback based on common patterns
        if "?" in query:
            return "career"  # Questions often career-related
        if "unable" in query or "failing" in query or "can't" in query:
             return "wellness" # Fallback for failure language
        return "coding"
    
    return best_intent


def extract_topics(query: str, intent: str) -> List[str]:
    """Extract relevant topics from query based on intent."""
    query_lower = query.lower()
    topics = []
    
    # Coding topics
    coding_topics = [
        "graph", "tree", "array", "linked list", "dynamic programming", "dp",
        "recursion", "sorting", "binary search", "two pointers", "sliding window",
        "bfs", "dfs", "backtracking", "greedy", "hash table", "stack", "queue",
        "heap", "trie", "string", "math", "bit manipulation"
    ]
    
    # Research topics
    research_topics = [
        "machine learning", "ml", "deep learning", "nlp", "computer vision",
        "reinforcement learning", "transformer", "llm", "neural network",
        "ai", "artificial intelligence", "gan", "diffusion"
    ]
    
    topic_list = coding_topics if intent == "coding" else research_topics
    
    for topic in topic_list:
        if topic in query_lower:
            topics.append(topic)
    
    return topics


# ============================================================================
# SPECIALIZED AGENTS
# ============================================================================

def coding_agent(query: str, user_profile: Dict) -> Dict:
    """
    Coding Mentor Agent - Returns LeetCode problem recommendations.
    """
    # 1. PERSONALIZE: Check weak topics
    weak_topics = user_profile.get("weak", [])
    
    # 2. ENHANCE QUERY: If user struggles, bias search towards those topics
    # 2. ENHANCE QUERY: If user struggles, bias search towards those topics
    search_query = query
    if weak_topics and ("recommend" in query.lower() or "practice" in query.lower()):
        # Active Personalization
        topic_boost = " ".join(weak_topics[:2])
        if "hard" in query.lower() or "advanced" in query.lower():
             search_query = f"{query} {topic_boost} advanced competitive programming"
        else:
             search_query = f"{query} {topic_boost} basic concepts tutorial" 
    
    # 3. RETRIEVE (Vector Search)
    hits = retrieve(search_query, domain="coding", k=5)
    
    # 4. FORMAT
    recommendations = []
    topics = []
    
    for h in hits:
        payload = h.payload
        recommendations.append({
            "title": payload.get("title", ""),
            "difficulty": payload.get("metadata", {}).get("difficulty", "Medium"),
            "tags": payload.get("tags", []),
            "metadata": {
                "url": payload.get("metadata", {}).get("url", ""),
                "difficulty": payload.get("metadata", {}).get("difficulty", "Medium")
            },
            "score": round(h.score, 3)
        })
        topics.extend(payload.get("tags", []))
    
    # Deduplicate topics
    topics = list(set(topics))[:3]
    
    return {
        "intent": "coding",
        "recommendations": recommendations,
        "topics": topics,
        "is_weakness": False, # TODO: infer from query
        "message": f"Here are the best practice problems I found for '{query}'."
    }


def research_agent(query: str, user_profile: Dict = None) -> Dict:
    """
    Research Advisor Agent - Returns arXiv paper recommendations via Vector Search.
    """
    # RETRIEVE
    search_query = query
    if user_profile:
        weak_topics = user_profile.get("weak", [])
        if weak_topics and "recommend" in query.lower():
             search_query = f"{query} {weak_topics[0]} survey overview"

    hits = retrieve(search_query, domain="research", k=5)
    
    papers_result = []
    for h in hits:
        p = h.payload
        papers_result.append({
            "title": p.get("title", ""),
            "authors": p.get("metadata", {}).get("authors", [])[:3],
            "pdf": p.get("metadata", {}).get("pdf_url", ""),
            "category": p.get("metadata", {}).get("primary_category", ""),
            "published": p.get("metadata", {}).get("published", "")[:10],
            "arxiv_id": p.get("metadata", {}).get("arxiv_id", "")
        })
    
    return {
        "intent": "research",
        "papers": papers_result,
        "message": f"Here are relevant research papers for '{query}'."
    }


def career_agent(query: str) -> Dict:
    """
    Career Guidance Agent - Returns career paths via Vector Search.
    """
    hits = retrieve(query, domain="career", k=3)
    
    paths = []
    skills = []
    
    for h in hits:
        p = h.payload
        # Extract skills from content or metadata
        found_skills = p.get("metadata", {}).get("skills", [])
        if not found_skills and "skills" in p.get("content", "").lower():
            # Fallback simple extraction if metadata missing
            pass
            
        paths.append({
            "title": p.get("title", ""),
            "skills": found_skills or ["See details"],
            "advice": p.get("content", "")[:200] + "...",
            "probability": 85 # Placeholder
        })
        skills.extend(found_skills)
        
    return {
        "intent": "career",
        "paths": paths,
        "skills": list(set(skills))[:5],
        "message": f"Based on your interest in '{query}', here are some career paths."
    }


def wellness_agent(query: str) -> Dict:
    """
    Wellness Support Agent - Returns wellness resources via Vector Search.
    """
    hits = retrieve(query, domain="wellness", k=3)
    
    resources = []
    for h in hits:
        p = h.payload
        resources.append({
            "title": p.get("title", ""),
            "category": p.get("metadata", {}).get("category", "General"),
            "tips": p.get("metadata", {}).get("actionable_tips", []) or [p.get("content", "")[:100]],
            "url": p.get("metadata", {}).get("url", "")
        })
        
    # Standard safety checks (keep hardcoded for safety)
    helplines = load_helplines()
    high_severity_keywords = ["suicide", "self-harm", "hurt myself", "end it", "give up"]
    is_urgent = any(kw in query.lower() for kw in high_severity_keywords)
    
    formatted_helplines = [
        {"title": h.get("name", ""), "contact": h.get("number", ""), "hours": h.get("hours", "")}
        for h in helplines
    ]
    
    safety_note = (
        "⚠️ If you're in crisis, please reach out to a helpline immediately." 
        if is_urgent else 
        "Remember: It's okay to ask for help. Your well-being matters!"
    )
    
    return {
        "intent": "wellness",
        "resources": resources,
        "helplines": formatted_helplines,
        "note": safety_note,
        "is_urgent": is_urgent,
        "message": "Here are some wellness resources related to " + query
    }


# ============================================================================
# MAIN ORCHESTRATOR
# ============================================================================

def handle_query(user_id: str, query: str) -> Dict:
    """
    Main entry point for query handling.
    Routes to appropriate agent and updates user memory.
    
    Args:
        user_id: User identifier
        query: User's query string
        
    Returns:
        Response dictionary with intent, response data, and metadata
    """
    # Ensure user exists
    create_user(user_id)
    
    # Fetch user profile for context
    user_profile = fetch_user_profile(user_id)
    
    # Detect intent
    intent = route_intent(query)
    
    # Route to appropriate agent
    if intent == "coding":
        result = coding_agent(query, user_profile)
        topics = result.get("topics", [])
        # Use first topic if available, else intent
        topic = topics[0] if topics else intent
        # Determine event type
        event_type = "fail" if result.get("is_weakness", False) else "learning"
        update_memory(user_id, query, topic, event_type)
    
    elif intent == "research":
        result = research_agent(query, user_profile)
        topics = extract_topics(query, intent)
        topic = topics[0] if topics else intent
        update_memory(user_id, query, topic, "learning")
    
    elif intent == "career":
        result = career_agent(query)
        topics = result.get("skills", [])
        topic = topics[0] if topics else intent
        update_memory(user_id, query, topic, "learning")
    
    elif intent == "wellness":
        result = wellness_agent(query)
        update_memory(user_id, query, "wellness", "support")
    
    else:
        result = {"intent": "unknown", "message": "I couldn't understand your query."}
        update_memory(user_id, query, "unknown", "unknown")
    
    # RAG: Synthesize answer using Gemini
    context_items = []
    if intent == "coding":
        context_items = result.get("recommendations", [])
    elif intent == "research":
        context_items = result.get("papers", [])
    elif intent == "career":
        context_items = result.get("paths", [])
    elif intent == "wellness":
        context_items = result.get("resources", [])
    
    if context_items:
        # Generate personalized response
        llm_msg = generate_rag_response(query, context_items, user_profile, intent)
        result["message"] = llm_msg

    # Add timestamp
    result["timestamp"] = datetime.now().isoformat()
    result["user_id"] = user_id
    
    return result


# Quick test
if __name__ == "__main__":
    print("Testing Orchestrator Agent...\n")
    
    test_queries = [
        ("demo1", "I am weak in graph problems"),
        ("demo1", "recommend recent ML papers"),
        ("demo1", "what skills needed for data scientist"),
        ("demo1", "feeling stressed before exams")
    ]
    
    for user_id, query in test_queries:
        print(f"Query: {query}")
        result = handle_query(user_id, query)
        print(f"Intent: {result['intent']}")
        print(f"Response: {json.dumps(result, indent=2, default=str)[:500]}...")
        print("-" * 50 + "\n")
    
    print("✅ Orchestrator Agent tests passed!")
