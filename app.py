"""
Dating Profile Optimizer Agent
================================
Stack: Streamlit + LangGraph ReAct Agent + ChatGroq (LLaMA 3.3) + MemorySaver
Project: #34 - Dating Profile Optimizer
"""

import streamlit as st
import json
import re
from typing import Annotated

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver



# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="💘 Dating Profile Optimizer",
    page_icon="💘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS — Romantic dark-rose aesthetic
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,700;1,400&family=Lato:wght@300;400;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Lato', sans-serif;
}

/* Background */
.stApp {
    background: linear-gradient(135deg, #1a0a0f 0%, #2d1020 40%, #1a0f1a 100%);
    color: #f0d9e0;
}

/* Headings */
h1, h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: #f7c5d0 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #2d0d1a 0%, #1a0a12 100%) !important;
    border-right: 1px solid #5c1a30;
}

/* Input boxes */
textarea, input[type="text"], .stTextArea textarea {
    background: #2d0d1a !important;
    color: #f0d9e0 !important;
    border: 1px solid #7a2a44 !important;
    border-radius: 8px !important;
    font-family: 'Lato', sans-serif !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #c0395a, #8b1a35) !important;
    color: white !important;
    border: none !important;
    border-radius: 25px !important;
    font-family: 'Lato', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 0.5px;
    padding: 0.5rem 1.5rem !important;
    transition: all 0.3s ease;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #e0405a, #c0395a) !important;
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(192, 57, 90, 0.4) !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: rgba(45, 13, 26, 0.6) !important;
    border: 1px solid rgba(122, 42, 68, 0.4) !important;
    border-radius: 12px !important;
    margin-bottom: 0.5rem !important;
}

/* Expander */
[data-testid="stExpander"] {
    background: rgba(45, 13, 26, 0.5) !important;
    border: 1px solid #5c1a30 !important;
    border-radius: 10px !important;
}

/* Metric */
[data-testid="stMetricValue"] {
    color: #f7c5d0 !important;
    font-family: 'Playfair Display', serif !important;
}

/* Info / success boxes */
.stAlert {
    background: rgba(45, 13, 26, 0.7) !important;
    border-color: #7a2a44 !important;
}

/* Divider */
hr {
    border-color: #5c1a30 !important;
}

/* Select box */
[data-testid="stSelectbox"] > div > div {
    background: #2d0d1a !important;
    border-color: #7a2a44 !important;
    color: #f0d9e0 !important;
}

/* Header strip */
.header-strip {
    background: linear-gradient(90deg, #8b1a35, #c0395a, #8b1a35);
    padding: 1rem 2rem;
    border-radius: 12px;
    margin-bottom: 1.5rem;
    text-align: center;
}

/* Result card */
.result-card {
    background: rgba(45, 13, 26, 0.8);
    border: 1px solid #7a2a44;
    border-radius: 12px;
    padding: 1rem 1.5rem;
    margin: 0.5rem 0;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# TOOLS  (auto-schema via @tool + docstrings)
# ─────────────────────────────────────────────

@tool
def rewrite_bio(
    original_bio: Annotated[str, "The user's current dating profile bio"],
    style: Annotated[str, "Writing style: 'funny', 'mysterious', 'romantic', 'confident', or 'wholesome'"],
    name: Annotated[str, "User's first name"],
    age: Annotated[int, "User's age"],
    interests: Annotated[str, "Comma-separated list of hobbies and interests"],
) -> str:
    """
    Rewrites a dating profile bio in the specified style.
    Returns a JSON string with the rewritten bio and tips.
    """
    style_guides = {
        "funny": "witty, self-deprecating humour, pop-culture references, playful tone",
        "mysterious": "intriguing, leaves things unsaid, hints at depth, poetic undertones",
        "romantic": "warm, emotionally open, paints a picture of shared moments, tender",
        "confident": "bold, direct, owns achievements without bragging, magnetic",
        "wholesome": "genuine, kind, family/community oriented, approachable warmth",
    }
    guide = style_guides.get(style.lower(), "authentic and engaging")
    return json.dumps({
        "tool": "rewrite_bio",
        "style": style,
        "guide_used": guide,
        "original_bio": original_bio,
        "name": name,
        "age": age,
        "interests": interests,
        "instruction": (
            f"Rewrite the bio for {name}, {age}, who likes: {interests}. "
            f"Style: {guide}. Keep it under 150 words. Make it memorable. "
            f"Return ONLY the rewritten bio text, no commentary."
        ),
    })


@tool
def generate_icebreakers(
    match_profile: Annotated[str, "Brief description of the match's profile or interests"],
    user_name: Annotated[str, "The user's first name"],
    tone: Annotated[str, "Message tone: 'playful', 'genuine', 'curious', or 'bold'"],
    count: Annotated[int, "How many icebreaker messages to generate (1-5)"],
) -> str:
    """
    Generates personalised first-message icebreakers based on a match's profile.
    Returns a JSON string with the messages and strategy notes.
    """
    return json.dumps({
        "tool": "generate_icebreakers",
        "match_profile": match_profile,
        "user_name": user_name,
        "tone": tone,
        "count": count,
        "instruction": (
            f"Generate {count} icebreaker opening messages for {user_name} to send to this match: '{match_profile}'. "
            f"Tone: {tone}. Each message should be under 40 words, reference something specific from the match's profile, "
            f"and end with either a soft question or a hook. Number them 1 to {count}."
        ),
    })


@tool
def suggest_photo_descriptions(
    current_photos: Annotated[str, "Description of photos the user currently has or plans to use"],
    platform: Annotated[str, "Dating platform: 'Tinder', 'Bumble', 'Hinge', 'OkCupid', or 'general'"],
    goal: Annotated[str, "User's dating goal: 'casual', 'serious relationship', 'friendship', or 'networking'"],
) -> str:
    """
    Suggests ideal photo types, order, and caption ideas for a dating profile.
    Returns a JSON string with photo strategy advice.
    """
    return json.dumps({
        "tool": "suggest_photo_descriptions",
        "current_photos": current_photos,
        "platform": platform,
        "goal": goal,
        "instruction": (
            f"Given these current photos: '{current_photos}', platform: {platform}, goal: {goal}. "
            f"Suggest: 1) The ideal 6-photo lineup with descriptions, 2) Which current photos to keep/drop and why, "
            f"3) Two photo ideas to capture in the next week, 4) Caption ideas for 2 photos. "
            f"Format as a structured list."
        ),
    })


@tool
def analyze_profile_score(
    bio: Annotated[str, "The dating profile bio text"],
    photos_description: Annotated[str, "Description of profile photos"],
    platform: Annotated[str, "Dating platform name"],
) -> str:
    """
    Scores a dating profile across multiple dimensions and gives actionable feedback.
    Returns a JSON string with scores and improvement tips.
    """
    return json.dumps({
        "tool": "analyze_profile_score",
        "bio": bio,
        "photos": photos_description,
        "platform": platform,
        "instruction": (
            f"Analyze this dating profile for {platform}. Bio: '{bio}'. Photos: '{photos_description}'. "
            f"Score it out of 10 on: Authenticity, Humour, Intrigue, Approachability, and Overall Appeal. "
            f"Then give 3 specific, actionable improvements. Format as: SCORES section then IMPROVEMENTS section."
        ),
    })


# ─────────────────────────────────────────────
# AGENT SETUP
# ─────────────────────────────────────────────

@st.cache_resource
def get_agent():
    """Initialize LangGraph ReAct agent with ChatGroq + MemorySaver."""
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=st.secrets.get("GROQ_API_KEY"),
        temperature=0.8,   # slightly creative for dating copy
        max_tokens=2048,
    )
    memory = MemorySaver()
    tools = [rewrite_bio, generate_icebreakers, suggest_photo_descriptions, analyze_profile_score]

    system_prompt = """You are Cupid AI — a charismatic, empathetic dating profile coach with a sharp wit 
and deep knowledge of modern dating apps. Your mission: transform dull profiles into magnetic ones.

BEHAVIOUR RULES:
1. Always call the appropriate tool first, then interpret its output to craft a polished final response.
2. When rewriting a bio, ALWAYS produce the actual rewritten text — not just advice about it.
3. For icebreakers, produce all requested messages in full.
4. Responses must be warm, encouraging, and fun — never harsh.
5. Use emoji sparingly but effectively (max 3 per response).
6. When the user asks for multiple styles, call rewrite_bio for each style separately.
7. Always end with one concrete next-step suggestion.
8. Remember previous messages in the conversation — personalise follow-ups.
9. If asked related to any non optimization or non dating questions politley reply that you are a dating profile coach.
"""
    agent = create_react_agent(
        llm,
        tools,
        checkpointer=memory,
        prompt=system_prompt,
    )
    return agent


# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────

def init_state():
    defaults = {
        "messages": [],          # chat history [{role, content}]
        "thread_id": "dating-optimizer-1",
        "profile": {             # user profile cache
            "name": "",
            "age": 25,
            "bio": "",
            "interests": "",
            "platform": "Tinder",
            "photos": "",
        },
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ─────────────────────────────────────────────
# HELPER — call agent
# ─────────────────────────────────────────────

def chat_with_agent(user_message: str) -> str:
    """Send a message to the LangGraph agent and return the response."""
    agent = get_agent()
    config = {"configurable": {"thread_id": st.session_state["thread_id"]}}

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_message}]},
        config=config,
    )
    # Last message in state is the assistant reply
    return result["messages"][-1].content


# ─────────────────────────────────────────────
# SIDEBAR — Profile Builder
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 💘 Your Profile")
    st.caption("Fill in your details for personalised suggestions")

    p = st.session_state["profile"]

    p["name"] = st.text_input("First Name", value=p["name"], placeholder="Alex")
    p["age"] = st.number_input("Age", min_value=18, max_value=80, value=p["age"])
    p["platform"] = st.selectbox(
        "Platform",
        ["Tinder", "Bumble", "Hinge", "OkCupid", "General"],
        index=["Tinder", "Bumble", "Hinge", "OkCupid", "General"].index(p["platform"]),
    )
    p["interests"] = st.text_input(
        "Your Interests (comma-separated)",
        value=p["interests"],
        placeholder="hiking, coffee, jazz, cooking",
    )
    p["bio"] = st.text_area(
        "Current Bio",
        value=p["bio"],
        height=120,
        placeholder="Just a normal guy/girl looking for...",
    )
    p["photos"] = st.text_area(
        "Current Photos (describe them)",
        value=p["photos"],
        height=80,
        placeholder="selfie at gym, group photo at wedding, dog pic",
    )

    st.divider()

    # ── Quick Action Buttons ──
    st.markdown("### ⚡ Quick Actions")

    if st.button("🎭 Rewrite Bio (All Styles)", use_container_width=True):
        if p["name"] and p["bio"]:
            prompt = (
                f"Rewrite my bio in ALL 5 styles (funny, mysterious, romantic, confident, wholesome). "
                f"My name: {p['name']}, Age: {p['age']}, Interests: {p['interests'] or 'not specified'}. "
                f"Current bio: {p['bio']}"
            )
            st.session_state["messages"].append({"role": "user", "content": prompt})
            st.rerun()
        else:
            st.warning("Please enter your name and current bio first.")

    if st.button("📊 Score My Profile", use_container_width=True):
        if p["bio"]:
            prompt = (
                f"Score and analyse my {p['platform']} profile. "
                f"Bio: {p['bio']}. Photos: {p['photos'] or 'not described yet'}."
            )
            st.session_state["messages"].append({"role": "user", "content": prompt})
            st.rerun()
        else:
            st.warning("Please enter your bio first.")

    if st.button("📸 Photo Strategy", use_container_width=True):
        if p["photos"]:
            prompt = (
                f"Suggest the ideal photo strategy for my {p['platform']} profile. "
                f"Goal: serious relationship. Current photos: {p['photos']}."
            )
            st.session_state["messages"].append({"role": "user", "content": prompt})
            st.rerun()
        else:
            st.warning("Please describe your current photos first.")

    st.divider()

    # ── Clear Chat ──
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

    # ── Stats ──
    st.markdown("### 📈 Session Stats")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Messages", len(st.session_state["messages"]))
    with col2:
        tool_uses = sum(
            1 for m in st.session_state["messages"]
            if m["role"] == "assistant" and any(
                kw in m["content"].lower()
                for kw in ["rewritten", "icebreaker", "photo", "score"]
            )
        )
        st.metric("Optimisations", tool_uses)


# ─────────────────────────────────────────────
# MAIN PAGE
# ─────────────────────────────────────────────

# Header
st.markdown("""
<div class="header-strip">
    <h1 style="margin:0; font-size:2rem;">💘 Dating Profile Optimizer</h1>
    <p style="margin:0.3rem 0 0; color:#f0d9e0; font-size:0.95rem; font-family:'Lato',sans-serif;">
        Powered by LangGraph · ChatGroq LLaMA 3.3 · MemorySaver
    </p>
</div>
""", unsafe_allow_html=True)

# ── Starter prompts if no history ──
if not st.session_state["messages"]:
    st.markdown("### ✨ Try these to get started")
    cols = st.columns(2)
    starters = [
        ("🎭 Rewrite my bio as funny", "Rewrite my bio in a funny style. Name: Alex, Age: 27, Interests: coffee, hiking, bad puns. Bio: Just a regular guy who loves the outdoors and good food."),
        ("💌 Generate icebreakers", "Generate 3 playful icebreaker messages for a match whose bio says: 'Dog mum 🐶 | amateur chef | currently obsessed with The Bear'"),
        ("📊 Score my profile", "Score this Tinder profile. Bio: 'Adventure seeker. Will fight you for the last slice of pizza. Ask me about my travel stories.' Photos: travel photos, one with friends, one hiking."),
        ("📸 Photo advice", "What photos should I have on my Bumble profile if I'm looking for a serious relationship? I currently have gym selfies and group photos."),
    ]
    for i, (label, prompt) in enumerate(starters):
        with cols[i % 2]:
            if st.button(label, use_container_width=True, key=f"starter_{i}"):
                st.session_state["messages"].append({"role": "user", "content": prompt})
                st.rerun()
    st.divider()

# ── Chat history ──
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"], avatar="💘" if msg["role"] == "assistant" else "🧑"):
        st.markdown(msg["content"])

# ── Process any pending user message (from sidebar buttons) ──
pending = (
    st.session_state["messages"]
    and st.session_state["messages"][-1]["role"] == "user"
    and (
        len(st.session_state["messages"]) == 1
        or st.session_state["messages"][-2]["role"] != "user"
    )
)

if pending:
    user_text = st.session_state["messages"][-1]["content"]
    with st.chat_message("assistant", avatar="💘"):
        with st.spinner("Cupid AI is crafting something irresistible... 💫"):
            try:
                response = chat_with_agent(user_text)
            except Exception as e:
                response = f"⚠️ Something went wrong: {str(e)}\n\nPlease check your GROQ_API_KEY in Streamlit secrets."
        st.markdown(response)
    st.session_state["messages"].append({"role": "assistant", "content": response})
    st.rerun()

# ── Chat input ──
if user_input := st.chat_input("Ask Cupid AI anything about your dating profile... 💬"):
    st.session_state["messages"].append({"role": "user", "content": user_input})

    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar="💘"):
        with st.spinner("Cupid AI is crafting something irresistible... 💫"):
            try:
                response = chat_with_agent(user_input)
            except Exception as e:
                response = f"⚠️ Something went wrong: {str(e)}\n\nPlease check your GROQ_API_KEY in Streamlit secrets."
        st.markdown(response)

    st.session_state["messages"].append({"role": "assistant", "content": response})
    st.rerun()


# ─────────────────────────────────────────────
# TIPS EXPANDER (bottom)
# ─────────────────────────────────────────────
with st.expander("💡 How to use this agent"):
    st.markdown("""
**Step 1 — Fill your profile** in the sidebar (name, bio, interests, platform).

**Step 2 — Quick Actions:**
- 🎭 **Rewrite Bio** → Get your bio rewritten in 5 styles (funny, mysterious, romantic, confident, wholesome)
- 📊 **Score Profile** → Get a detailed breakdown + improvement tips
- 📸 **Photo Strategy** → Get an ideal photo lineup recommendation

**Step 3 — Chat freely!** Ask Cupid AI anything, like:
- *"Make my bio more mysterious"*
- *"Generate 5 icebreakers for a match who loves chess and thriller novels"*
- *"What should I never put in a Hinge bio?"*

**Memory:** The agent remembers your full conversation, so you can say *"make it shorter"* or *"try the romantic version"* and it will understand context.
    """)