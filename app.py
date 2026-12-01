"""Smart Campus Query Bot — a hybrid FAQ + AI campus assistant built with Streamlit."""

import os
import re
from datetime import datetime

import streamlit as st

try:
    from openai import OpenAI
except ImportError:  # The app still works with campus data only.
    OpenAI = None

# --------------------------------------------------------------------------- #
# Campus knowledge base
# --------------------------------------------------------------------------- #
# Each topic has a list of keywords/phrases. A query matches a topic when one of
# its keywords appears as a whole word (so "exam" does not match "example").
CAMPUS_DATA = {
    "exams": {
        "label": "📝 Exams",
        "question": "When do the semester exams start?",
        "keywords": ["exam", "exams", "examination", "semester exam", "test", "tests", "finals"],
        "answer": "Semester exams start on **June 15**. Check the student portal for the detailed schedule.",
    },
    "fees": {
        "label": "💳 Fees",
        "question": "What is the fee payment deadline?",
        "keywords": ["fee", "fees", "tuition", "payment", "pay"],
        "answer": "Fees must be paid **before April 30** through the student portal.",
    },
    "attendance": {
        "label": "✅ Attendance",
        "question": "What is the minimum attendance required?",
        "keywords": ["attendance", "attend", "absent", "absence", "bunk", "shortage"],
        "answer": "A minimum of **75% attendance** is required in every course.",
    },
    "timetable": {
        "label": "🗓️ Timetable",
        "question": "Where can I find my class timetable?",
        "keywords": ["timetable", "time table", "schedule", "class timing", "class timings", "classes"],
        "answer": "Your class timetable is available on the **student portal**.",
    },
}

WELCOME_MESSAGE = (
    "Hi! 👋 I'm your campus assistant. Ask me about **exams, fees, attendance, or the "
    "timetable** — or tap one of the quick questions above."
)
SYSTEM_PROMPT = (
    "You are a helpful campus assistant for RIT students. Give concise, friendly, "
    "student-facing answers. If you are not sure about a campus-specific fact "
    "(dates, rules, contacts), say so and suggest checking the student portal or "
    "the college office instead of guessing.\n\nKnown campus facts:\n"
    + "\n".join(f"- {topic['answer'].replace('**', '')}" for topic in CAMPUS_DATA.values())
)
MAX_INPUT_CHARS = 1000
HISTORY_TURNS_FOR_AI = 10  # previous messages sent to the AI for context

_KEYWORD_PATTERNS = {
    key: [re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE) for kw in topic["keywords"]]
    for key, topic in CAMPUS_DATA.items()
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def get_api_key():
    """Read the OpenAI key from Streamlit secrets or the environment, never crashing."""
    try:
        key = st.secrets.get("OPENAI_API_KEY")
    except Exception:  # No secrets.toml present -> Streamlit raises.
        key = None
    return key or os.getenv("OPENAI_API_KEY")


@st.cache_resource(show_spinner=False)
def get_client(api_key):
    if not api_key or OpenAI is None:
        return None
    return OpenAI(api_key=api_key)


def get_campus_answer(query):
    """Return (answer, topic_key) for the best-matching topic, or (None, None)."""
    scores = {}
    for key, patterns in _KEYWORD_PATTERNS.items():
        hits = sum(1 for pattern in patterns if pattern.search(query))
        if hits:
            scores[key] = hits
    if not scores:
        return None, None

    best = max(scores.values())
    matched = [key for key, score in scores.items() if score == best]
    if len(matched) == 1:
        key = matched[0]
        return CAMPUS_DATA[key]["answer"], key

    # Several topics are equally relevant: answer all of them.
    answer = "\n\n".join(
        f"**{CAMPUS_DATA[key]['label']}** — {CAMPUS_DATA[key]['answer']}" for key in matched
    )
    return answer, ",".join(matched)


def get_ai_response(client, history):
    """Ask the AI, sending recent conversation so follow-up questions make sense."""
    if client is None:
        return (
            "I couldn't find that in the campus info, and AI answers are turned off "
            "because no `OPENAI_API_KEY` is configured. Try asking about exams, fees, "
            "attendance, or the timetable.",
            "Unavailable",
        )

    recent = [
        {"role": m["role"], "content": m["content"]}
        for m in history[-HISTORY_TURNS_FOR_AI:]
        if m["role"] in ("user", "assistant")
    ]
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, *recent],
            timeout=30,
        )
        content = (response.choices[0].message.content or "").strip()
        return content or "Sorry, I couldn't come up with an answer. Please rephrase.", "AI"
    except Exception as exc:  # Network, auth, rate-limit, ...
        print(f"[campus-bot] OpenAI error: {exc!r}")  # Log details server-side only.
        return (
            "Sorry, I couldn't reach the AI service right now. Please try again in a "
            "moment, or ask about exams, fees, attendance, or the timetable.",
            "Error",
        )


def reset_chat():
    st.session_state.messages = [
        {"role": "assistant", "content": WELCOME_MESSAGE, "source": None}
    ]


def transcript_text():
    lines = []
    for message in st.session_state.messages[1:]:
        who = "You" if message["role"] == "user" else "Assistant"
        lines.append(f"{who}: {message['content'].replace('**', '')}")
    return "\n\n".join(lines)


SOURCE_BADGES = {
    "Campus data": "📚 From campus data",
    "AI": "✨ AI-generated — verify important details with the college office",
    "Unavailable": "ℹ️ AI not configured",
    "Error": "⚠️ AI service error",
}


def render_message(message):
    avatar = "🧑‍🎓" if message["role"] == "user" else "🎓"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        badge = SOURCE_BADGES.get(message.get("source"))
        if badge:
            st.caption(badge)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Smart Campus Bot", page_icon="🎓", layout="centered")

if "messages" not in st.session_state:
    reset_chat()

client = get_client(get_api_key())

# Styling that works in both light and dark themes (uses theme-aware colors).
st.markdown(
    """
    <style>
    .hero {
        padding: 1.2rem 1.4rem;
        border-radius: 18px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: linear-gradient(135deg, rgba(14, 116, 144, 0.12), rgba(22, 163, 74, 0.10));
        margin-bottom: 0.75rem;
    }
    .hero h1 { font-size: 1.7rem; margin: 0 0 0.3rem 0; padding: 0; }
    .hero p  { margin: 0; opacity: 0.85; line-height: 1.5; }
    div[data-testid="stHorizontalBlock"] button { white-space: nowrap; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>🎓 RIT Campus Assistant</h1>
        <p>Instant answers about exams, fees, attendance and timetables.
        Anything else is answered by AI.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar: status + actions (no duplicate copy of the chat).
with st.sidebar:
    st.subheader("Status")
    if client:
        st.success("AI answers: on", icon="✨")
    else:
        st.warning(
            "AI answers: off. Set `OPENAI_API_KEY` in `.streamlit/secrets.toml` or "
            "the environment to enable them.",
            icon="⚠️",
        )

    st.subheader("I know about")
    for topic in CAMPUS_DATA.values():
        st.markdown(f"- {topic['label']}")

    st.divider()
    has_history = len(st.session_state.messages) > 1
    st.download_button(
        "⬇️ Download chat",
        data=transcript_text(),
        file_name=f"campus-chat-{datetime.now():%Y%m%d-%H%M}.txt",
        mime="text/plain",
        use_container_width=True,
        disabled=not has_history,
    )
    if st.button("🗑️ Clear chat", use_container_width=True, disabled=not has_history):
        reset_chat()
        st.rerun()

# Clickable quick questions.
pending = None
cols = st.columns(len(CAMPUS_DATA))
for col, (key, topic) in zip(cols, CAMPUS_DATA.items()):
    if col.button(topic["label"], key=f"quick_{key}", use_container_width=True,
                  help=topic["question"]):
        pending = topic["question"]

for message in st.session_state.messages:
    render_message(message)

typed = st.chat_input("Ask a campus question…", max_chars=MAX_INPUT_CHARS)
user_input = (typed or pending or "").strip()

if user_input:
    user_message = {"role": "user", "content": user_input, "source": None}
    st.session_state.messages.append(user_message)
    render_message(user_message)

    campus_answer, _topic = get_campus_answer(user_input)
    if campus_answer:
        reply, source = campus_answer, "Campus data"
    else:
        with st.spinner("Thinking…"):
            reply, source = get_ai_response(client, st.session_state.messages)

    assistant_message = {"role": "assistant", "content": reply, "source": source}
    st.session_state.messages.append(assistant_message)
    # Rerun so the sidebar (download/clear) reflects the new message immediately.
    st.rerun()
