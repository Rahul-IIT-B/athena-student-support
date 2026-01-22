"""
Specialized Agents Package
SOP #5 - Multi-Agent Orchestrator
"""

from .coding_agent import coding_agent
from .research_agent import research_agent
from .career_agent import career_agent
from .wellness_agent import wellness_agent

__all__ = [
    'coding_agent',
    'research_agent', 
    'career_agent',
    'wellness_agent'
]
