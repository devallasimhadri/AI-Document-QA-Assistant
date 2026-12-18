
import html
import json
import logging
import uuid
from pathlib import Path

import streamlit as st

from rag_chain import ask_question
from document_ingestion import index_pdf

from chat_history import (
    save_message,
    get_chat_history,
    clear_chat_history,
)


# ---------------------------------------------------------------------
# Logging and project paths
# ---------------------------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"
DOCUMENTS_DIR.mkdir(exist_ok=True)

INDEX_MANIFEST = DOCUMENTS_DIR / "indexed_documents.json"

APP_TITLE = "AI Document Q&A Assistant"
APP_SUBTITLE = "Ask questions and get intelligent answers from your documents."

SUGGESTED_QUESTIONS = [
    "Summarize this document in a few key points",
    "What are the main topics covered?",
    "List important numbers, dates, or figures",
    "What conclusions or recommendations are given?",
]


# ---------------------------------------------------------------------
# Streamlit configuration
# ---------------------------------------------------------------------

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------
# Professional UI styling
# ---------------------------------------------------------------------

CUSTOM_CSS = """
<style>
:root {
    --bg: #0f1420;
    --bg-sidebar: #0a0e17;
    --card: #161c2c;
    --card-hover: #1c2438;
    --border: #252e45;
    --text: #e6e9f2;
    --muted: #8b94ad;
    --accent: #6366f1;
    --accent-2: #22d3ee;
    --success: #34d399;
    --warning: #fbbf24;
}

.stApp {
    background: var(--bg);
    color: var(--text);
    font-family: "Inter", "Segoe UI", system-ui, sans-serif;
}

#MainMenu, footer {
    visibility: hidden;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 7rem;
}

[data-testid="stSidebar"] {
    background: var(--bg-sidebar);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] .block-container {
    padding-top: 1.5rem;
}

.brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.25rem;
}

.brand-logo {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.4rem;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
}

.brand-title {
    font-weight: 700;
    font-size: 1.05rem;
    line-height: 1.2;
}

.brand-sub {
    color: var(--muted);
    font-size: 0.75rem;
}

.section-label {
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-size: 0.7rem;
    font-weight: 600;
    color: var(--muted);
    margin: 0.25rem 0 0.5rem 0;
}

.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.7rem 0.85rem;
    margin-bottom: 0.5rem;
}

.card-title {
    font-size: 0.85rem;
    font-weight: 600;
    overflow-wrap: anywhere;
}

.card-meta {
    font-size: 0.75rem;
    color: var(--muted);
    margin-top: 0.25rem;
}

.badge {
    display: inline-block;
    padding: 0.1rem 0.5rem;
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 600;
}

.badge-ok {
    background: rgba(52,211,153,.15);
    color: var(--success);
}

.badge-wait {
    background: rgba(251,191,36,.15);
    color: var(--warning);
}

.stButton > button {
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--text);
    transition: all 0.15s ease;
}

.stButton > button:hover {
    border-color: var(--accent);
    background: var(--card-hover);
    color: white;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, var(--accent), #7c83ff);
    border: none;
    color: white;
    font-weight: 600;
}

[data-testid="stTextInput"] input {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    color: var(--text);
}

[data-testid="stFileUploaderDropzone"] {
    background: var(--card);
    border: 1px dashed var(--border);
    border-radius: 12px;
}

.hero {
    text-align: center;
    padding: 3rem 1rem 1.5rem 1rem;
}

.hero-icon {
    width: 72px;
    height: 72px;
    margin: 0 auto 1rem auto;
    border-radius: 20px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 2rem;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    box-shadow: 0 10px 40px rgba(99,102,241,.35);
}

.hero h1 {
    font-size: 2rem;
    font-weight: 700;
    margin-bottom: 0.4rem;
}

.hero p {
    color: var(--muted);
    font-size: 1rem;
}

.compact-title {
    font-size: 1.4rem;
    font-weight: 700;
    margin-bottom: 0;
}

.compact-sub {
    color: var(--muted);
    font-size: 0.8rem;
}

[data-testid="stChatMessage"] {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.75rem;
}

pre, code {
    border-radius: 8px !important;
}

[data-testid="stCode"] {
    border: 1px solid var(--border);
    border-radius: 10px;
}

[data-testid="stExpander"] {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
}

.source-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.35rem 0;
    font-size: 0.85rem;
    overflow-wrap: anywhere;
}

.source-page {
    margin-left: auto;
    color: var(--accent-2);
    font-size: 0.75rem;
    background: rgba(34,211,238,.1);
    padding: 0.1rem 0.5rem;
    border-radius: 999px;
    white-space: nowrap;
}

[data-testid="stChatInput"] {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
}

[data-testid="stChatInput"]:focus-within {
    border-color: var(--accent);
}

hr {
    border-color: var(--border) !important;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def format_file_size(num_bytes: int) -> str:
    """Convert bytes into a readable file size."""
    size = float(num_bytes)

    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"

        size /= 1024

    return f"{num_bytes} B"


def load_manifest() -> dict:
    """Load the UI document-indexing status manifest."""
    try:
        return json.loads(
            INDEX_MANIFEST.read_text(encoding="utf-8")
        )
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_manifest(manifest: dict) -> None:
    """Save document-indexing status. Failure must not crash the app."""
    try:
        INDEX_MANIFEST.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )
    except OSError:
        logger.exception("Could not save document manifest")


def collect_sources(documents) -> list:
    """Collect unique source file and page references."""
    sources = []

    for document in documents or []:
        source = {
            "file": document.metadata.get("source"),
            "page": document.metadata.get("page"),
        }

        if source not in sources:
            sources.append(source)

    return sources


def render_sources(sources: list) -> None:
    """Render source file names and page references."""
    if not sources:
        return

    with st.expander(f"📎 View Sources ({len(sources)})"):
        for source in sources:
            raw_name = source.get("file") or "Unknown file"
            file_name = html.escape(Path(str(raw_name)).name)

            page = source.get("page")
            page_label = f"Page {page}" if page is not None else "Page n/a"

            st.markdown(
                f"""
                <div class="source-row">
                    📄 <span>{file_name}</span>
                    <span class="source-page">{page_label}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_message(message: dict) -> None:
    """Render one saved chat message and its sources."""
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            render_sources(message.get("sources", []))


# ---------------------------------------------------------------------
# Session state and callbacks
# ---------------------------------------------------------------------

if "chat_id" not in st.session_state:
    st.session_state.chat_id = str(uuid.uuid4())


def start_new_chat() -> None:
    """Create a new conversation ID without deleting old conversations."""
    st.session_state.chat_id = str(uuid.uuid4())


def normalize_chat_id() -> None:
    """Remove leading or trailing spaces from the Chat ID."""
    st.session_state.chat_id = st.session_state.chat_id.strip()


def clear_conversation() -> None:
    """Delete the active conversation from SQLite."""
    current_id = st.session_state.get("chat_id", "").strip()

    if current_id:
        clear_chat_history(current_id)
        st.toast("Conversation cleared", icon="🧹")


def use_suggestion(text: str) -> None:
    """Pass a suggested question through the regular chat pipeline."""
    st.session_state.suggested_question = text


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------

with st.sidebar:

    st.markdown(
        """
        <div class="brand">
            <div class="brand-logo">📚</div>
            <div>
                <div class="brand-title">AI Document Q&A</div>
                <div class="brand-sub">Chat with your PDFs</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    st.button(
        "➕ New Chat",
        use_container_width=True,
        type="primary",
        on_click=start_new_chat,
    )

    st.markdown(
        '<div class="section-label">Conversation</div>',
        unsafe_allow_html=True,
    )

    chat_id = st.text_input(
        "Chat ID",
        key="chat_id",
        on_change=normalize_chat_id,
        help="Save this ID to reopen your conversation later.",
    ).strip()

    st.caption(
        "Use the same Chat ID to access your previous conversation."
    )

    st.divider()

    # PDF upload

    st.markdown(
        '<div class="section-label">Upload PDF</div>',
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:

        safe_name = html.escape(Path(uploaded_file.name).name)

        st.markdown(
            f"""
            <div class="card">
                <div class="card-title">📄 {safe_name}</div>
                <div class="card-meta">
                    {format_file_size(uploaded_file.size)}
                    · Ready to process
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.button(
        "⚙️ Process PDF",
        use_container_width=True,
        type="primary",
    ):

        if uploaded_file is None:
            st.warning("Please select a PDF first.")

        else:
            file_name = Path(uploaded_file.name).name
            save_path = DOCUMENTS_DIR / file_name

            try:
                # Save uploaded PDF
                save_path.write_bytes(uploaded_file.getvalue())

                with st.spinner(
                    "Processing PDF... Extracting text and creating embeddings."
                ):
                    total_chunks = index_pdf(str(save_path))

                # Update UI manifest after successful indexing
                manifest = load_manifest()
                manifest[file_name] = total_chunks
                save_manifest(manifest)

                st.success(
                    f"{file_name} indexed successfully! "
                    f"{total_chunks} chunks stored."
                )

            except Exception:
                logger.exception(
                    "PDF processing failed for %s",
                    file_name,
                )

                # Do not show a failed processing attempt as indexed
                manifest = load_manifest()
                manifest.pop(file_name, None)
                save_manifest(manifest)

                st.error(
                    "PDF processing failed. "
                    "Please check the document and try again."
                )

    st.divider()

    # Select and process an existing PDF from the documents folder

    st.markdown(
        '<div class="section-label">Select Existing PDF</div>',
        unsafe_allow_html=True,
    )

    existing_pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))

    if existing_pdf_files:
        selected_pdf = st.selectbox(
            "Choose a PDF already in your documents folder",
            options=existing_pdf_files,
            format_func=lambda file_path: file_path.name,
            key="existing_pdf_selection",
        )

        if st.button(
            "📂 Process Selected PDF",
            use_container_width=True,
            key="process_existing_pdf",
        ):
            try:
                with st.spinner(
                    "Processing selected PDF... Extracting text and creating embeddings."
                ):
                    total_chunks = index_pdf(str(selected_pdf))

                manifest = load_manifest()
                manifest[selected_pdf.name] = total_chunks
                save_manifest(manifest)

                st.success(
                    f"{selected_pdf.name} indexed successfully! "
                    f"{total_chunks} chunks stored."
                )

            except Exception:
                logger.exception(
                    "Existing PDF processing failed for %s",
                    selected_pdf.name,
                )
                st.error(
                    "Could not process the selected PDF. "
                    "Please check the application logs and try again."
                )
    else:
        st.info("No existing PDFs found. Upload a PDF first.")

    st.divider()

    # Available documents

    st.markdown(
        '<div class="section-label">Available Documents</div>',
        unsafe_allow_html=True,
    )

    manifest = load_manifest()
    pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))

    if pdf_files:

        for pdf_file in pdf_files:

            chunks = manifest.get(pdf_file.name)
            file_size = format_file_size(pdf_file.stat().st_size)

            if chunks is not None:
                badge = '<span class="badge badge-ok">Indexed</span>'
                meta = f"{chunks} chunks · {file_size}"
            else:
                badge = (
                    '<span class="badge badge-wait">'
                    'Status unknown'
                    '</span>'
                )
                meta = file_size

            safe_name = html.escape(pdf_file.name)

            st.markdown(
                f"""
                <div class="card">
                    <div class="card-title">📄 {safe_name}</div>
                    <div class="card-meta">{meta} · {badge}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    else:
        st.info("No PDF documents available.")

    st.divider()

    st.button(
        "🧹 Clear Conversation",
        use_container_width=True,
        on_click=clear_conversation,
        key="clear_sidebar",
    )

    with st.expander("ℹ️ About this application"):

        st.markdown(
            """
            - **LangChain** – RAG orchestration
            - **Groq LLM** – Answer generation
            - **ChromaDB** – Vector database
            - **HuggingFace Embeddings** – Semantic search
            - **SQLite** – Conversation memory
            """
        )


# ---------------------------------------------------------------------
# Validate Chat ID
# ---------------------------------------------------------------------

if not chat_id:
    st.warning("Please enter a valid Chat ID.")
    st.stop()


# ---------------------------------------------------------------------
# Load existing conversation from SQLite
# ---------------------------------------------------------------------

messages = get_chat_history(chat_id)


# ---------------------------------------------------------------------
# Determine the question
# ---------------------------------------------------------------------

typed_question = st.chat_input(
    "Ask a question about your PDFs..."
)

suggested_question = st.session_state.pop(
    "suggested_question",
    None,
)

question = typed_question or suggested_question


# ---------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------

if not messages and not question:

    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-icon">📚</div>
            <h1>{APP_TITLE}</h1>
            <p>{APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not any(DOCUMENTS_DIR.glob("*.pdf")):
        st.info(
            "👈 Upload and process a PDF in the sidebar to get started."
        )

    st.markdown(
        '<div class="section-label">Try asking</div>',
        unsafe_allow_html=True,
    )

    columns = st.columns(2)

    for index, suggestion in enumerate(SUGGESTED_QUESTIONS):

        with columns[index % 2]:

            st.button(
                suggestion,
                key=f"suggestion_{index}",
                use_container_width=True,
                on_click=use_suggestion,
                args=(suggestion,),
            )

else:

    header_col, action_col = st.columns([5, 1])

    with header_col:

        st.markdown(
            f"""
            <p class="compact-title">📚 {APP_TITLE}</p>
            <p class="compact-sub">{APP_SUBTITLE}</p>
            """,
            unsafe_allow_html=True,
        )

    with action_col:

        st.button(
            "🧹 Clear Chat",
            key="clear_main",
            use_container_width=True,
            on_click=clear_conversation,
        )


# ---------------------------------------------------------------------
# Display previous messages
# ---------------------------------------------------------------------

for message in messages:
    render_message(message)


# ---------------------------------------------------------------------
# Handle a new question
# ---------------------------------------------------------------------

if question:

    # Use the existing conversation before saving the new question
    previous_history = messages

    # Save the user message as in the original working application
    save_message(
        chat_id,
        "user",
        question,
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Understanding conversation and searching documents..."
        ):

            try:

                # Original RAG functionality
                answer, documents = ask_question(
                    question,
                    chat_history=previous_history,
                )

                st.markdown(answer)

                # Collect and display document sources
                sources = collect_sources(documents)
                render_sources(sources)

                # Save assistant answer and its sources
                save_message(
                    chat_id,
                    "assistant",
                    answer,
                    sources=sources,
                )

            except Exception:
                logger.exception("Question answering failed")

                st.error(
                    "Something went wrong while generating the answer. "
                    "Please check the application logs and try again."
                )
