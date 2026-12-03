"""Smart Campus Query Bot — a RAG (retrieval-augmented) campus & study assistant.

Questions are answered from the documents in ``data/`` (PDF notes, campus info,
circulars...). The most relevant passages are retrieved and the AI answers using
only those passages, citing them. See rag.py for the retrieval side.
"""

import os
import re
from datetime import datetime
from pathlib import Path

import streamlit as st

from rag import DocumentIndex, SUPPORTED_SUFFIXES, explain_openai_error

try:
    from openai import OpenAI
except ImportError:  # The app still works with keyword search only.
    OpenAI = None

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "index"

CHAT_MODEL = "gpt-4o-mini"
TOP_K = 5
HISTORY_MESSAGES_FOR_AI = 6
MAX_INPUT_CHARS = 1000

QUICK_QUESTIONS = [
    ("📝 Exam dates", "When do the semester exams start?"),
    ("✅ Attendance", "What is the minimum attendance required?"),
    ("🔍 A* search", "Explain the A* search algorithm step by step."),
    ("💾 RAID levels", "What are the different RAID levels?"),
]

WELCOME_MESSAGE = (
    "Hi! 👋 I answer questions from your **campus documents and course notes**. "
    "Ask me anything — e.g. *“What is a B+ tree?”* or *“When do exams start?”* — "
    "and I'll show you which document and page the answer came from."
)

NOT_FOUND_PHRASE = "I couldn't find this in your documents."

SYSTEM_PROMPT = """You are RIT's campus and study assistant for students.
Answer the question using the numbered context passages taken from the student's
college documents and course notes.

Rules:
- Base your answer on the passages and cite them inline like [1] or [2][3].
- If the passages do not contain the answer, start with exactly
  "{not_found}" You may then add a short answer from general knowledge, under
  a line that says "**General knowledge:**", without citations.
- Be concise and student-friendly. Use bullet points or numbered steps for
  algorithms and processes. Do not invent campus-specific facts (dates, rules).
""".format(not_found=NOT_FOUND_PHRASE)


# --------------------------------------------------------------------------- #
# Setup helpers
# --------------------------------------------------------------------------- #
def get_api_key():
    """Read the OpenAI key from Streamlit secrets or the environment, never crashing."""
    try:
        key = st.secrets.get("OPENAI_API_KEY")
    except Exception:  # No secrets.toml present -> Streamlit raises.
        key = None
    key = key or os.getenv("OPENAI_API_KEY") or ""
    # Pasted keys often carry spaces, newlines or stray (smart) quotes.
    key = key.strip().strip("\"'“”‘’").strip()
    return key or None


@st.cache_resource(show_spinner=False)
def get_client(api_key):
    if not api_key or OpenAI is None:
        return None
    return OpenAI(api_key=api_key, timeout=60)


@st.cache_resource(show_spinner=False)
def get_index():
    return DocumentIndex(DATA_DIR, INDEX_DIR)


def sync_index(index, client, label="Updating knowledge base…"):
    """Index new/changed documents, showing progress. Returns the SyncReport."""
    with st.status(label, expanded=False) as status:
        report = index.sync(client=client, progress=lambda m: status.update(label=m))
        if report.errors:
            status.update(label="Knowledge base updated with warnings", state="error")
        elif report.changed:
            status.update(label="Knowledge base up to date", state="complete")
        else:
            status.update(label="No changes", state="complete")
    if report.added:
        st.toast(f"Indexed: {', '.join(report.added)}", icon="📚")
    if report.embedded_chunks:
        cost = report.embedded_tokens_est / 1_000_000 * 0.02
        st.toast(
            f"Embedded {report.embedded_chunks} chunks (~{report.embedded_tokens_est:,} tokens, ≈${cost:.4f})",
            icon="✨",
        )
    for err in report.errors:
        st.warning(err, icon="⚠️")
    return report


def safe_filename(name):
    name = Path(name).name
    stem, suffix = os.path.splitext(name)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "document"
    return f"{stem}{suffix.lower()}"


# --------------------------------------------------------------------------- #
# Answering
# --------------------------------------------------------------------------- #
_FOLLOW_UP_WORDS = {"it", "its", "this", "that", "these", "those", "they", "them",
                    "more", "above", "same", "previous", "again"}
_FOLLOW_UP_STARTS = ("and ", "what about", "how about", "also ", "then ")


def is_follow_up(question):
    words = re.findall(r"[a-z']+", question.lower())
    if len(words) <= 3:
        return True
    if len(words) <= 8 and (
        _FOLLOW_UP_WORDS.intersection(words) or question.lower().startswith(_FOLLOW_UP_STARTS)
    ):
        return True
    return False


def retrieval_query(messages):
    """Follow-ups like "explain more" or "and level 5?" borrow the previous question."""
    user_turns = [m["content"] for m in messages if m["role"] == "user"]
    question = user_turns[-1]
    if len(user_turns) > 1 and is_follow_up(question):
        return f"{user_turns[-2]} {question}"
    return question


def cite_label(chunk):
    return f"{chunk['source']}, page {chunk['page']}" if chunk.get("page") else chunk["source"]


def build_context(chunks):
    return "\n\n".join(f"[{i}] ({cite_label(c)})\n{c['text']}" for i, c in enumerate(chunks, 1))


def stream_ai_answer(client, messages, chunks):
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in messages[1:-1][-HISTORY_MESSAGES_FOR_AI:]
        if m["role"] in ("user", "assistant")
    ]
    question = messages[-1]["content"]
    context = build_context(chunks) if chunks else "(no relevant passages found)"
    stream = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            *history,
            {"role": "user", "content": f"Context passages:\n{context}\n\nQuestion: {question}"},
        ],
        stream=True,
        temperature=0.2,
    )
    for event in stream:
        if event.choices and event.choices[0].delta.content:
            yield event.choices[0].delta.content


def passages_only_answer(chunks):
    if not chunks:
        return (
            "I couldn't find anything about that in the documents. Try different "
            "keywords, or add the relevant notes in the sidebar."
        )
    # Without AI to judge relevance, hide passages that match far worse than the best one.
    top = max(c.get("keyword_score", 0) for c in chunks)
    shown = [c for c in chunks if c.get("keyword_score", 0) >= 0.5 * top][:3] or chunks[:1]
    parts = ["AI answers are off, so here are the most relevant passages from your documents:"]
    for i, c in enumerate(shown, 1):
        snippet = c["text"][:450] + ("…" if len(c["text"]) > 450 else "")
        parts.append(f"**[{i}] {cite_label(c)}**\n\n> {snippet}")
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
SOURCE_BADGES = {
    "rag": "📚 Answered from your documents — expand *Sources* to check",
    "general": "💡 Not in your documents — general knowledge, verify before relying on it",
    "passages": "🔎 Keyword search results (AI off)",
    "error": "⚠️ AI service error",
}


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            st.markdown(f"**[{i}] {cite_label(s)}**")
            st.caption(s["text"][:500] + ("…" if len(s["text"]) > 500 else ""))


def render_message(message):
    avatar = "🧑‍🎓" if message["role"] == "user" else "🎓"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            if message.get("kind") != "general":  # sources weren't used for this answer
                render_sources(message.get("sources"))
            badge = SOURCE_BADGES.get(message.get("kind"))
            if badge:
                st.caption(badge)


def reset_chat():
    st.session_state.messages = [{"role": "assistant", "content": WELCOME_MESSAGE}]


def transcript_text():
    lines = []
    for m in st.session_state.messages[1:]:
        who = "You" if m["role"] == "user" else "Assistant"
        lines.append(f"{who}: {m['content']}")
        for i, s in enumerate(m.get("sources") or [], 1):
            lines.append(f"    [{i}] {cite_label(s)}")
    return "\n\n".join(lines)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Smart Campus Bot", page_icon="🎓", layout="centered")

if "messages" not in st.session_state:
    reset_chat()

client = get_client(get_api_key())
index = get_index()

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
    <div class="hero">
        <h1>🎓 RIT Campus Assistant</h1>
        <p>Answers from your campus documents and course notes — with sources.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Index new/changed documents once per session (only changed files are processed).
if not st.session_state.get("index_synced"):
    sync_index(index, client, "Checking documents…")
    st.session_state.index_synced = True

with st.sidebar:
    st.subheader("Status")
    if client:
        st.success("AI answers: on", icon="✨")
    else:
        st.warning(
            "AI answers: off — showing keyword search results. Set `OPENAI_API_KEY` "
            "in `.streamlit/secrets.toml` or the environment to enable AI answers.",
            icon="⚠️",
        )

    stats = index.stats()
    if client and stats["chunks"] and stats["embedded"] < stats["chunks"]:
        st.caption("⚠️ Some documents aren't embedded yet, so search uses keywords only "
                   "for them. Fix the OpenAI issue, then click *Re-scan data folder*.")
    st.subheader("Knowledge base")
    if stats["chunks"]:
        st.caption(
            f"{stats['documents']} documents · {stats['pages']} pages/sections · "
            f"{stats['chunks']} chunks"
            + (f" · {stats['embedded']} embedded" if client else "")
        )
        with st.expander("Documents"):
            for name, n in stats["by_source"].items():
                st.markdown(f"- {name} <small>({n} chunks)</small>", unsafe_allow_html=True)
    else:
        st.info("No documents yet. Add PDFs or notes below.")

    uploads = st.file_uploader(
        "Add documents",
        key=f"uploader_{st.session_state.get('uploader_round', 0)}",
        type=[s.lstrip(".") for s in sorted(SUPPORTED_SUFFIXES)],
        accept_multiple_files=True,
        help="PDF, Markdown or text files. Scanned PDFs need OCR first.",
    )
    if st.button("➕ Add to knowledge base", use_container_width=True, disabled=not uploads):
        DATA_DIR.mkdir(exist_ok=True)
        for f in uploads:
            (DATA_DIR / safe_filename(f.name)).write_bytes(f.getbuffer())
        sync_index(index, client, "Indexing new documents…")
        st.session_state.uploader_round = st.session_state.get("uploader_round", 0) + 1  # clear the box
        st.rerun()

    if st.button("🔄 Re-scan data folder", use_container_width=True,
                 help="Pick up files you added to or removed from the data/ folder."):
        sync_index(index, client, "Re-scanning documents…")
        st.rerun()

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

# Clickable example questions.
pending = None
cols = st.columns(len(QUICK_QUESTIONS))
for i, (col, (label, question)) in enumerate(zip(cols, QUICK_QUESTIONS)):
    if col.button(label, key=f"quick_{i}", use_container_width=True, help=question):
        pending = question

for message in st.session_state.messages:
    render_message(message)

typed = st.chat_input("Ask about campus or your notes…", max_chars=MAX_INPUT_CHARS)
user_input = (typed or pending or "").strip()

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    render_message(st.session_state.messages[-1])

    with st.spinner("Searching your documents…"):
        sources = index.search(retrieval_query(st.session_state.messages), k=TOP_K, client=client)

    with st.chat_message("assistant", avatar="🎓"):
        if client is None:
            reply, kind = passages_only_answer(sources), "passages"
            st.markdown(reply)
        else:
            try:
                reply = st.write_stream(stream_ai_answer(client, st.session_state.messages, sources))
                kind = "general" if NOT_FOUND_PHRASE.lower() in (reply or "")[:120].lower() else "rag"
            except Exception as exc:  # Network, auth, rate-limit, ...
                print(f"[campus-bot] OpenAI error: {exc!r}")  # Full details in the terminal.
                reply = f"Sorry, I couldn't get an AI answer. {explain_openai_error(exc)}"
                if sources:
                    reply += "\n\nThe passages I found are listed under *Sources*."
                kind = "error"
                st.markdown(reply)

    st.session_state.messages.append(
        {"role": "assistant", "content": reply or "", "sources": sources, "kind": kind}
    )
    st.rerun()  # Refresh the sidebar (download/clear) and render sources + badge.
