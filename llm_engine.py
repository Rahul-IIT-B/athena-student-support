"""
SOP #7 - Generative AI Layer (RAG)
Integrates Google Gemini API to synthesize search results into personalized responses.
"""

import os
import google.generativeai as genai
from typing import List, Dict, Any
import logging

# Configure Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
# Users should export GEMINI_API_KEY environment variable
API_KEY = os.getenv("GEMINI_API_KEY") 
MODEL_NAME = "gemini-2.5-flash-lite"  # Selected based on user's quota screenshot

if API_KEY:
    genai.configure(api_key=API_KEY)
else:
    logger.warning("⚠️ GEMINI_API_KEY not found. LLM features will be disabled or mocked.")

def generate_rag_response(
    query: str, 
    context_items: List[Dict], 
    user_profile: Dict[str, Any], 
    intent: str
) -> str:
    """
    Generate a personalized, evidence-based response using Gemini.
    
    Args:
        query: User's original question
        context_items: List of retrieved knowledge objects (payloads)
        user_profile: User's memory profile (weaknesses, history)
        intent: Detected intent (coding, research, etc.)
        
    Returns:
        Synthesized string response.
    """
    if not API_KEY:
        return "⚠️ (LLM functionality unavailable: Please set GEMINI_API_KEY) " \
               "I found these resources for you:"

    try:
        model = genai.GenerativeModel(MODEL_NAME)
        
        # 1. Construct Prompt
        # Personalization Context
        weak_topics = user_profile.get("weak", [])
        student_context = ""
        if weak_topics:
            student_context = f"The student is currently weak in: {', '.join(weak_topics)}. Explain concepts simply using analogies related to these if possible."
        
        # Retrieval Context
        context_str = ""
        for i, item in enumerate(context_items, 1):
            title = item.get("title", "Unknown")
            content = item.get("description", "") or item.get("content", "") or item.get("abstract", "")
            # Truncate content to fit context window efficiently
            context_str += f"Source {i}: {title}\nSummary: {content[:300]}...\n\n"
            
        system_prompt = f"""
        You are 'Athena', an empathetic and highly intelligent AI academic mentor.
        Your goal is to answer the student's query based on the provided retrieved context.
        
        STUDENT PROFILE:
        {student_context}
        
        RETRIEVED KNOWLEDGE:
        {context_str}
        
        INSTRUCTIONS:
        1. Answer the query directly using the Retrieved Knowledge.
        2. If the student has weak topics mentioned, offer extra encouragement or a simpler explanation for those parts.
        3. Cite the sources by Title (e.g., "As seen in [Title]...").
        4. Be concise (max 3-4 sentences) but warm.
        5. If the retrieved info isn't relevant, admit it and suggest general advice.
        
        USER QUERY: {query}
        """
        
        # 2. Generate
        response = model.generate_content(system_prompt)
        return response.text.strip()

    except Exception as e:
        logger.error(f"❌ LLM Generation failed: {e}")
        return f"I encountered an error synthesizing the answer: {str(e)}\n\nHere are the raw search results:"

if __name__ == "__main__":
    # Test stub
    print("Testing LLM Engine...")
    test_context = [{"title": "Graph Theory Basics", "content": "Graphs consist of nodes and edges..."}]
    test_profile = {"weak": ["Graphs"]}
    
    # Needs API Key to run
    if API_KEY:
        res = generate_rag_response("Explain graphs", test_context, test_profile, "coding")
        print(f"Response:\n{res}")
    else:
        print("Skipping test (No API Key)")
