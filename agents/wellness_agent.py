"""
Wellness Support Agent
SOP #5 - Multi-Agent Orchestrator

Provides wellness resources with safety-aware responses.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retriever import retrieve
from typing import Dict
import json

# Load helpline directory
HELPLINES = []
try:
    helpline_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "output", "helpline_directory.json"
    )
    with open(helpline_path, 'r', encoding='utf-8') as f:
        HELPLINES = json.load(f)
except Exception:
    HELPLINES = [
        {"name": "iCALL (TISS)", "number": "9152987821", "hours": "Mon-Sat, 10 AM - 8 PM"},
        {"name": "Vandrevala Foundation", "number": "18602662345", "hours": "24x7"}
    ]


def wellness_agent(query: str) -> Dict:
    """
    Generate wellness support with safety-aware resources.
    
    Args:
        query: User's wellness query
        
    Returns:
        Wellness resources with safety note and helpline info
    """
    # Check for crisis keywords
    crisis_keywords = ["suicide", "kill myself", "end my life", "self-harm", "hurt myself"]
    is_crisis = any(kw in query.lower() for kw in crisis_keywords)
    
    # Retrieve relevant wellness resources
    hits = retrieve(query, domain="wellness", k=3)
    
    # Build resources list
    resources = []
    citations = []
    
    for h in hits:
        payload = h.payload
        
        resource = {
            "title": payload.get("title", "Unknown"),
            "type": payload.get("metadata", {}).get("type", "Resource"),
            "category": payload.get("metadata", {}).get("category", ""),
            "content_snippet": payload.get("content", "")[:150],
            "url": payload.get("metadata", {}).get("url", ""),
            "actionable_tips": payload.get("metadata", {}).get("actionable_tips", [])
        }
        resources.append(resource)
        citations.append(payload.get("title", ""))
    
    # Build response
    response = {
        "type": "wellness_support",
        "agent": "WellnessSupportAgent",
        "resources": resources,
        "helplines": HELPLINES,
        "citations": citations,
        "note": "⚠️ This is NOT a substitute for professional help. If you're in crisis, please reach out to a helpline or mental health professional immediately.",
        "self_care_tips": [
            "Take a short walk or stretch",
            "Practice deep breathing (4-7-8 technique)",
            "Talk to a friend or family member",
            "Write down your thoughts in a journal",
            "Get adequate sleep and hydration"
        ]
    }
    
    # Add crisis escalation if needed
    if is_crisis:
        response["crisis_alert"] = True
        response["immediate_action"] = "Please reach out to a crisis helpline immediately. You are not alone, and help is available 24/7."
        response["priority_helpline"] = {
            "name": "Vandrevala Foundation Crisis Line",
            "number": "18602662345",
            "hours": "24x7",
            "note": "Trained counselors available round the clock"
        }
    
    return response


if __name__ == "__main__":
    # Test the agent
    result = wellness_agent("feeling stressed and anxious before exams")
    
    print("Wellness Agent Test:")
    print(json.dumps(result, indent=2))
