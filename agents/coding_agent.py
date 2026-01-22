"""
Coding Mentor Agent
SOP #5 - Multi-Agent Orchestrator

Provides practice planning based on user's weak topics.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retriever import retrieve
from typing import Dict, List


def coding_agent(user_profile: Dict, query: str) -> Dict:
    """
    Generate coding practice recommendations based on user's weak topics.
    
    Args:
        user_profile: User profile with weak/strong topics
        query: User's query
        
    Returns:
        Coding plan with recommendations and citations
    """
    # Get user's weak topics for personalization
    weak_topics = user_profile.get("weak", [])
    
    # Enhance query with weak topics
    enhanced_query = query
    if weak_topics:
        enhanced_query = f"{query} {' '.join(weak_topics)}"
    
    # Retrieve relevant coding problems
    hits = retrieve(enhanced_query, domain="coding", k=5)
    
    # Build recommendations
    recommendations = []
    citations = []
    
    for h in hits:
        payload = h.payload
        
        recommendation = {
            "title": payload.get("title", "Unknown"),
            "difficulty": payload.get("metadata", {}).get("difficulty", "Unknown"),
            "tags": payload.get("tags", []),
            "url": payload.get("metadata", {}).get("url", ""),
            "relevance_score": round(h.score, 3)
        }
        recommendations.append(recommendation)
        
        url = payload.get("metadata", {}).get("url", "")
        if url:
            citations.append(url)
    
    return {
        "type": "coding_plan",
        "agent": "CodingMentorAgent",
        "personalized_for": weak_topics,
        "recommendations": recommendations,
        "citations": citations,
        "advice": _generate_advice(weak_topics, recommendations)
    }


def _generate_advice(weak_topics: List[str], recommendations: List[Dict]) -> str:
    """Generate personalized advice based on weak topics."""
    if not weak_topics:
        return "Start with these problems to build your foundation. Track your progress!"
    
    topic_list = ", ".join(weak_topics[:3])
    return f"I noticed you're working on {topic_list}. These problems will help strengthen those areas. Start with easier ones and progress gradually."


if __name__ == "__main__":
    # Test the agent
    test_profile = {
        "user_id": "test_user",
        "weak": ["Graph", "Dynamic Programming"],
        "strong": ["Array"]
    }
    
    result = coding_agent(test_profile, "I need practice with graph problems")
    
    import json
    print("Coding Agent Test:")
    print(json.dumps(result, indent=2))
