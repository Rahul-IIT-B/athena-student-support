"""
Research Advisor Agent
SOP #5 - Multi-Agent Orchestrator

Provides research paper recommendations.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retriever import retrieve
from typing import Dict


def research_agent(query: str) -> Dict:
    """
    Generate research paper recommendations.
    
    Args:
        query: User's research query
        
    Returns:
        Research recommendations with papers and citations
    """
    # Retrieve relevant research papers
    hits = retrieve(query, domain="research", k=5)
    
    # Build paper list
    papers = []
    citations = []
    
    for h in hits:
        payload = h.payload
        
        paper = {
            "title": payload.get("title", "Unknown"),
            "category": payload.get("metadata", {}).get("category", ""),
            "pdf": payload.get("metadata", {}).get("pdf", ""),
            "arxiv_id": payload.get("metadata", {}).get("arxiv_id", ""),
            "authors": payload.get("metadata", {}).get("authors", []),
            "abstract_snippet": payload.get("content", "")[:200] + "...",
            "relevance_score": round(h.score, 3)
        }
        papers.append(paper)
        
        pdf_url = payload.get("metadata", {}).get("pdf", "")
        if pdf_url:
            citations.append(pdf_url)
    
    return {
        "type": "research_recommendation",
        "agent": "ResearchAdvisorAgent",
        "papers": papers,
        "citations": citations,
        "tips": [
            "Read abstracts first to identify most relevant papers",
            "Check citation counts for paper impact",
            "Look for survey papers for broad topic overview"
        ]
    }


if __name__ == "__main__":
    # Test the agent
    result = research_agent("machine learning neural networks deep learning")
    
    import json
    print("Research Agent Test:")
    print(json.dumps(result, indent=2))
