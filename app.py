"""
Athena Frontend (Thin Client)
Consumes the FastAPI backend at localhost:8000
"""

import streamlit as st
import requests
import plotly.express as px
import pandas as pd

API_URL = "http://localhost:8000"

# ==============================================================================
# PAGE CONFIG
# ==============================================================================

st.set_page_config(
    page_title="Athena - Student Support",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# CUSTOM CSS
# ==============================================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    
    #MainMenu, footer, header { visibility: hidden; }
    
    .stApp { background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); }
    
    .stChatMessage {
        background: rgba(255, 255, 255, 0.85) !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        padding: 1.25rem !important;
        margin-bottom: 1rem;
    }
    
    section[data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.95);
        box-shadow: 4px 0 15px rgba(0,0,0,0.05);
    }
    
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# HELPER FUNCTIONS (API CALLS)
# ==============================================================================

def api_query(user_id: str, query: str) -> dict:
    """Call the backend query endpoint."""
    try:
        resp = requests.post(f"{API_URL}/v1/query", json={"user_id": user_id, "query": query}, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.RequestException as e:
        return {"intent": "error", "message": f"API Error: {e}"}

def api_create_user(user_id: str) -> bool:
    """Call the backend user creation endpoint."""
    try:
        resp = requests.post(f"{API_URL}/v1/user", json={"user_id": user_id}, timeout=10)
        return resp.status_code == 200
    except:
        return False

def api_get_profile(user_id: str) -> dict:
    """Call the backend profile endpoint."""
    try:
        resp = requests.get(f"{API_URL}/v1/profile/{user_id}", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except:
        return {"weak": [], "strong": [], "recent": [], "interaction_count": 0}

def render_message_content(res: dict):
    """Render the rich content of an agent response."""
    intent = res.get("intent", "unknown")
    
    agent_names = {
        "coding": "🖥️ Coding Mentor",
        "research": "📚 Research Advisor",
        "career": "💼 Career Guide",
        "wellness": "💚 Wellness Support",
        "error": "⚠️ System"
    }
    st.caption(f"Agent: **{agent_names.get(intent, intent.upper())}**")
    
    # Multimodal Context
    if res.get("multimodal_context"):
        mm = res["multimodal_context"]
        c1, c2 = st.columns([1, 2])
        with c1:
            st.image(mm.get("url"), caption=mm.get("title"), use_container_width=True)
        with c2:
            st.info(f"**Visual:** {mm.get('description')}")
    
    # Main Message
    st.markdown(res.get("message", "No response."))
    
    # Structured Data
    if intent == "coding" and res.get("recommendations"):
        st.markdown("### 📝 Problems")
        for i, r in enumerate(res["recommendations"], 1):
            st.markdown(f"**{i}. {r.get('title')}** ({r.get('difficulty', '')})")
            
    elif intent == "research" and res.get("papers"):
        st.markdown("### 📄 Papers")
        for i, p in enumerate(res["papers"], 1):
            st.markdown(f"**{i}. {p.get('title')}**")
            
    elif intent == "career" and res.get("paths"):
        st.markdown("### 📈 Paths")
        seen = set()
        for p in res["paths"]:
            if p.get("title") not in seen:
                seen.add(p.get("title"))
                with st.expander(f"🎯 {p.get('title')}"):
                    st.write(p.get("advice", ""))

# ==============================================================================
# SIDEBAR
# ==============================================================================

st.sidebar.markdown('<p class="main-header">Athena</p>', unsafe_allow_html=True)
st.sidebar.caption("The Living Digital Twin")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "user_id" not in st.session_state:
    st.session_state.user_id = ""

user_id = st.sidebar.text_input("User ID", value=st.session_state.user_id, placeholder="demo1")
if st.sidebar.button("Login / Reset"):
    st.session_state.user_id = user_id
    st.session_state.messages = []
    if user_id:
        if api_create_user(user_id):
            st.sidebar.success("Connected!")
        else:
            st.sidebar.error("API offline?")

if st.session_state.user_id:
    st.sidebar.markdown("---")
    st.sidebar.subheader("🧠 Cognitive State")
    
    profile = api_get_profile(st.session_state.user_id)
    
    categories = ["Coding", "Research", "Career", "Wellness"]
    scores = {c: 50 for c in categories}
    
    for t in profile.get("strong", []):
        for c in categories:
            if c.lower() in t.lower(): scores[c] = min(100, scores[c] + 15)
    for t in profile.get("weak", []):
        for c in categories:
            if c.lower() in t.lower(): scores[c] = max(0, scores[c] - 15)
    
    df = pd.DataFrame(dict(r=list(scores.values()), theta=list(scores.keys())))
    fig = px.line_polar(df, r='r', theta='theta', line_close=True, range_r=[0, 100])
    fig.update_layout(margin=dict(l=20, r=20, t=20, b=20), paper_bgcolor="rgba(0,0,0,0)")
    st.sidebar.plotly_chart(fig, use_container_width=True)
    
    for w in profile.get("weak", [])[:3]:
        st.sidebar.markdown(f"🔴 {w}")

# ==============================================================================
# MAIN CHAT
# ==============================================================================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            render_message_content(message["content"])

if prompt := st.chat_input("Ask Athena..."):
    if not st.session_state.user_id:
        st.error("Enter User ID in sidebar first.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response_data = api_query(st.session_state.user_id, prompt)
                render_message_content(response_data)
        
        st.session_state.messages.append({"role": "assistant", "content": response_data})
        st.rerun()
