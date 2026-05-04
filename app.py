import os

import streamlit as st
from openai import OpenAI

api_key = st.secrets.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key) if api_key else None

data = {
    "exam": "Semester exams start from june 15.",
    "fees": "Fees must be paid before April 30 via portal.",
    "attendance": "Minimum 75% attendance is required.",
    "timetable": "Timetable is available on the student portal.",
}


def initialize_state():
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi, I am your campus assistant. Ask me about exams, fees, "
                    "attendance, timetable, or anything else related to campus."
                ),
            }
        ]

    if "conversation_log" not in st.session_state:
        st.session_state.conversation_log = []


def get_campus_answer(query):
    lowered_query = query.lower()
    for key, answer in data.items():
        if key in lowered_query:
            return answer
    return None


def get_ai_response(query):
    if client is None:
        return "OPENAI_API_KEY is not set. Add it to your environment and restart the app."

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful campus assistant. Give concise, friendly, "
                        "student-facing answers."
                    ),
                },
                {"role": "user", "content": query},
            ],
        )
        return response.choices[0].message.content or "I could not generate a response."
    except Exception as exc:
        return f"I ran into an issue while contacting OpenAI: {exc}"


def add_message(role, content):
    st.session_state.messages.append({"role": role, "content": content})


def add_record(user_text, assistant_text, source):
    st.session_state.conversation_log.insert(
        0,
        {
            "user": user_text,
            "assistant": assistant_text,
            "source": source,
        },
    )


st.set_page_config(page_title="Smart Campus Bot", page_icon="🎓", layout="wide")
initialize_state()

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(7, 89, 133, 0.18), transparent 32%),
            radial-gradient(circle at top right, rgba(22, 163, 74, 0.14), transparent 26%),
            linear-gradient(180deg, #f8fbff 0%, #eef6f3 100%);
    }
    .hero-card {
        padding: 1.4rem 1.6rem;
        border-radius: 24px;
        background: rgba(255, 255, 255, 0.78);
        border: 1px solid rgba(15, 23, 42, 0.08);
        box-shadow: 0 18px 50px rgba(15, 23, 42, 0.08);
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.35rem;
    }
    .hero-copy {
        color: #334155;
        font-size: 1rem;
        line-height: 1.5;
    }
    .pill-row {
        display: flex;
        gap: 0.6rem;
        flex-wrap: wrap;
        margin-top: 0.9rem;
    }
    .pill {
        padding: 0.45rem 0.75rem;
        border-radius: 999px;
        background: #e0f2fe;
        color: #075985;
        font-size: 0.9rem;
        border: 1px solid #bae6fd;
    }
    [data-testid="stChatMessage"] {
        color: #000000;
    }
    [data-testid="stChatMessage"] p {
        color: #000000;
    }
    [data-testid="stChatInput"] textarea {
        color: #000000;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title"> RIT Hybrid Campus Assistant</div>
        <div class="hero-copy">
            Ask about college updates, deadlines, and schedules. If the answer is in
            the campus info, you get it instantly. Otherwise, the assistant fills in
            the gap with AI support.
        </div>
        <div class="pill-row">
            <span class="pill">Exam dates</span>
            <span class="pill">Fees</span>
            <span class="pill">Attendance</span>
            <span class="pill">Timetable</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Conversation Record")
    st.caption("This session history stays available while the app is open.")

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = [st.session_state.messages[0]]
        st.session_state.conversation_log = []
        st.rerun()

    if st.session_state.conversation_log:
        for item in st.session_state.conversation_log[:10]:
            with st.container(border=True):
                st.markdown(f"**You:** {item['user']}")
                st.markdown(f"**Assistant:** {item['assistant']}")
                st.caption(f"Source: {item['source']}")
    else:
        st.info("Your recent questions and replies will appear here.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Ask a campus question...")

if user_input:
    add_message("user", user_input)
    with st.chat_message("user"):
        st.markdown(user_input)

    campus_answer = get_campus_answer(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            if campus_answer:
                reply = campus_answer
                source = "Campus data"
            else:
                reply = get_ai_response(user_input)
                source = "OpenAI"

            st.markdown(reply)

    add_message("assistant", reply)
    add_record(user_input, reply, source)
