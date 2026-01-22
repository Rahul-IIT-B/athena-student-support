"""
Career Guidance Agent
SOP #5 - Multi-Agent Orchestrator

Provides career path and skill recommendations.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retriever import retrieve
from typing import Dict


def career_agent(query: str) -> Dict:
    """
    Generate career guidance recommendations.
    
    Args:
        query: User's career query
        
    Returns:
        Career paths with required skills and citations
    """
    # Retrieve relevant career data
    hits = retrieve(query, domain="career", k=5)
    
    # Build career paths
    paths = []
    citations = []
    
    for h in hits:
        payload = h.payload
        
        path = {
            "title": payload.get("title", "Unknown"),
            "skills": payload.get("tags", []),
            "description": payload.get("content", "")[:150],
            "source": payload.get("source", ""),
            "metadata": {
                "company": payload.get("metadata", {}).get("company", ""),
                "location": payload.get("metadata", {}).get("location", ""),
                "experience_level": payload.get("metadata", {}).get("experience_level", "")
            },
            "relevance_score": round(h.score, 3)
        }
        paths.append(path)
        
        # Use title as citation for career paths
        citations.append(payload.get("title", ""))
    
    # Aggregate common skills across paths
    all_skills = []
    for p in paths:
        all_skills.extend(p.get("skills", []))
    
    # Count skill frequency
    from collections import Counter
    skill_counts = Counter(all_skills)
    top_skills = [skill for skill, _ in skill_counts.most_common(10)]
    
    return {
        "type": "career_guidance",
        "agent": "CareerGuidanceAgent",
        "paths": paths,
        "top_required_skills": top_skills,
        "citations": citations,
        "advice": _generate_career_advice(top_skills)
    }


def _generate_career_advice(top_skills: list) -> str:
    """Generate career advice based on required skills."""
    if not top_skills:
        return "Focus on building a strong foundation in core technical skills."
    
    skill_list = ", ".join(top_skills[:5])
    return f"Based on your interests, focus on developing: {skill_list}. Consider building projects that showcase these skills."


if __name__ == "__main__":
    # Test the agent
    result = career_agent("data scientist machine learning skills required")
    
    import json
    print("Career Agent Test:")
    print(json.dumps(result, indent=2))
