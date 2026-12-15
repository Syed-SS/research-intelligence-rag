import sys
from pathlib import Path

# Add repository root to Python import path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import asyncio
import logging
import json
import threading

from src.chatbot_lifecycle import AsyncOperationManager
from app.demo_catalogue import DEMO_CATALOGUE

import streamlit as st
import streamlit.components.v1 as components
from lightrag import QueryParam

from src.rag_config import create_rag as build_rag, visitor_api_key
from src.chatbot_helpers import (
    extract_response,
    prepare_reference_display,
    clear_visitor_session,
    safe_json_for_script,
)

# ---------------------------------------------------------
# Logging
# ---------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# Streamlit configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Research Intelligence | Research Workspace",
    page_icon="R",
    layout="wide",
)


st.markdown("""
<style>
.stApp {
    background:
        radial-gradient(ellipse at 15% 0%, rgba(79,70,229,.16), transparent 38%),
        linear-gradient(145deg, #080d1b 0%, #10172a 55%, #0b1020 100%);
    color: #edf2ff;
}
.block-container {
    max-width: 1180px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}
h1, h2, h3 {
    color: #f4f6ff;
    letter-spacing: -0.035em;
}
p, label, .stMarkdown {
    color: #c4cce0;
}
div[data-testid="stMetric"] {
    background: rgba(24, 34, 58, .72);
    border: 1px solid rgba(148, 163, 184, .18);
    border-radius: 14px;
    padding: 16px 18px;
}
div[data-testid="stMetricValue"] {
    color: #a5b4fc;
}
div[data-testid="stSelectbox"] > div,
div[data-testid="stTextInput"] > div {
    border-radius: 10px;
}
div[role="radiogroup"] {
    background: rgba(30, 41, 70, .55);
    border: 1px solid rgba(129, 140, 248, .2);
    border-radius: 12px;
    padding: 12px 16px;
}
.stButton > button {
    border-radius: 10px;
    border: 1px solid rgba(129, 140, 248, .45);
    font-weight: 600;
}
div[data-testid="stAlert"] {
    border-radius: 12px;
}
hr {
    border-color: rgba(148, 163, 184, .18);
}
</style>
""", unsafe_allow_html=True)

QUERY_TIMEOUT_SECONDS = 180
MAX_QUESTION_LENGTH = 2000
MAX_LIVE_MESSAGES = 20

def disconnect_visitor_key():
    clear_visitor_session(st.session_state)



# ---------------------------------------------------------
# Persistent asyncio event loop
# ---------------------------------------------------------

def _run_event_loop(loop, started_event):
    asyncio.set_event_loop(loop)

    try:
        started_event.set()
        loop.run_forever()
    finally:
        asyncio.set_event_loop(None)


@st.cache_resource
def get_background_loop():
    """Create one persistent event loop for LightRAG operations."""

    loop = asyncio.new_event_loop()
    started_event = threading.Event()

    thread = threading.Thread(
        target=_run_event_loop,
        args=(loop, started_event),
        name="lightrag-event-loop",
        daemon=True,
    )

    thread.start()

    if not started_event.wait(timeout=10):
        raise RuntimeError(
            "LightRAG background event loop failed to start."
        )

    if not loop.is_running():
        raise RuntimeError(
            "LightRAG background event loop is not running."
        )

    return loop


@st.cache_resource
def get_operation_manager():
    """Create one shared lifecycle manager for LightRAG operations."""

    return AsyncOperationManager(
        loop=get_background_loop(),
        cleanup_timeout=10,
    )

def run_async(coroutine, timeout=QUERY_TIMEOUT_SECONDS):
    """Execute a coroutine with lifecycle and timeout protection."""

    return get_operation_manager().run(
        coroutine,
        timeout=timeout,
    )

# ---------------------------------------------------------
# LightRAG initialization
# ---------------------------------------------------------

@st.cache_resource
def create_rag():
    """Download, verify, and initialize the deployment knowledge base once."""

    from src.deployment_storage import ensure_storage

    storage_dir = ensure_storage()
    rag = build_rag(working_dir=storage_dir)

    run_async(rag.initialize_storages())

    logger.info("LightRAG knowledge base initialized.")

    return rag


# ---------------------------------------------------------
# Query execution
# ---------------------------------------------------------

def ask_rag(rag, question):
    """Return the structured LightRAG query response."""

    return run_async(
        rag.aquery_llm(
            question,
            param=QueryParam(
                mode="hybrid",
                response_type="Multiple Paragraphs",
                stream=False,
            ),
        )
    )




# ---------------------------------------------------------
# Source display
# ---------------------------------------------------------


def display_references(references):
    """Display validated source metadata without exposing filesystem paths."""

    prepared = prepare_reference_display(references)

    if not prepared:
        st.caption("No valid source references were returned for this response.")
        return

    with st.expander(f"Sources ({len(prepared)})"):
        for index, (filename, reference_id) in enumerate(prepared, start=1):
            st.text(f"{index}. {filename}")
            st.caption(f"Reference ID: {reference_id}")


# ---------------------------------------------------------
# ---------------------------------------------------------
# Research Workspace: Free Demo / Live RAG
# ---------------------------------------------------------

st.markdown(
    """
    <div style="
        padding: 34px 34px 28px;
        margin: 4px 0 22px;
        border: 1px solid rgba(129,140,248,.25);
        border-radius: 20px;
        background: linear-gradient(120deg, rgba(30,41,75,.92), rgba(19,27,48,.82));
        box-shadow: 0 18px 55px rgba(0,0,0,.20);
    ">
        <div style="
            color:#a5b4fc;
            font-size:12px;
            font-weight:700;
            letter-spacing:2px;
            text-transform:uppercase;
            margin-bottom:12px;
        ">AI-powered research workspace</div>
        <h1 style="
            font-size:clamp(34px,5vw,54px);
            line-height:1.08;
            margin:0 0 14px;
            color:#f8faff;
            letter-spacing:-2px;
        ">Turn research into insight.</h1>
        <p style="
            max-width:680px;
            font-size:16px;
            line-height:1.7;
            color:#c4cce0;
            margin:0;
        ">Discover valuable research insights, explore key findings, and get clear answers to your research questions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

metric_cols = st.columns(3)
for column, value, label in zip(
    metric_cols,
    ["10", "5", "10"],
    ["Research papers", "Research topics", "Curated insights"],
):
    with column:
        st.metric(label, value)

mode = st.radio(
    "Choose your experience",
    ["Free Demo", "Live RAG"],
    horizontal=True,
    key="workspace_mode",
)
if mode == "Free Demo":
    if (
        st.session_state.get("visitor_key_enabled", False)
        or st.session_state.get("visitor_api_key_input", "")
    ):
        disconnect_visitor_key()
st.divider()


# ---------------------------------------------------------
# Free Demo: pre-generated answers, no API calls
# ---------------------------------------------------------

if mode == "Free Demo":

    st.subheader("Explore the research library")
    st.caption(
        "Explore curated research questions and discover insights from "
        "the research library. No API key required."
    )

    categories = ["All Topics"] + sorted(
        {item["category"] for item in DEMO_CATALOGUE}
    )

    selected_category = st.selectbox(
        "Research topic",
        categories,
        key="demo_category",
    )

    available_questions = [
        item for item in DEMO_CATALOGUE
        if selected_category == "All Topics"
        or item["category"] == selected_category
    ]

    selected_question = st.selectbox(
        "Choose a research question",
        available_questions,
        format_func=lambda item: item["question"],
        key="demo_question",
    )

    if selected_question:
        with st.container(border=True):
            st.caption(
                selected_question["category"].upper()
                + "  |  CURATED RESEARCH INSIGHT"
            )
            st.subheader(selected_question["title"])
            st.markdown(selected_question["answer"])

            st.divider()

            st.caption("SOURCE PAPER")
            st.write(selected_question["paper"])
            st.caption("Curated insight from the selected research paper.")

        answer_json = safe_json_for_script(selected_question["answer"])

        components.html(
            f"""
            <button id="copy-answer"
                style="
                    background:#4338ca;
                    color:white;
                    border:0;
                    border-radius:8px;
                    padding:10px 18px;
                    font-size:14px;
                    font-weight:600;
                    cursor:pointer;
                ">
                Copy answer
            </button>
            <span id="copy-status"
                style="margin-left:12px;font-size:13px;color:#16a34a;">
            </span>
            <script>
                const answerText = {answer_json};
                const button = document.getElementById("copy-answer");
                const status = document.getElementById("copy-status");

                button.addEventListener("click", async () => {{
                    try {{
                        if (navigator.clipboard && window.isSecureContext) {{
                            await navigator.clipboard.writeText(answerText);
                        }} else {{
                            const area = document.createElement("textarea");
                            area.value = answerText;
                            document.body.appendChild(area);
                            area.select();
                            const copied = document.execCommand("copy");
                            area.remove();
                            if (!copied) throw new Error("Copy unavailable");
                        }}
                        status.textContent = "Copied successfully";
                    }} catch (error) {{
                        status.textContent = "Clipboard access unavailable";
                    }}
                }});
            </script>
            """,
            height=55,
        )


# ---------------------------------------------------------
# Live RAG: existing LightRAG workflow
# ---------------------------------------------------------

else:

    st.subheader("Live Research Assistant")
    st.caption(
        "Ask custom questions using the existing LightRAG knowledge base. "
        "Bring your own OpenAI API key; usage is billed to your account."
    )

    with st.form("visitor_api_key_form"):
        visitor_key_input = st.text_input(
            "Your OpenAI API key",
            type="password",
            key="visitor_api_key_input",
            placeholder="sk-...",
        )
        save_visitor_key = st.form_submit_button("Connect API key")

    if save_visitor_key:
        if visitor_key_input.strip():
            st.session_state["visitor_key_enabled"] = True
            st.success("Key added for this session. It will be checked when you submit a question.")
        else:
            st.error("Enter an API key before continuing.")

    if not st.session_state.get("visitor_key_enabled", False):
        st.info("Enter your own OpenAI API key to unlock Live RAG. Free Demo needs no key.")
        st.stop()

    st.button("Disconnect API key and clear chat", on_click=disconnect_visitor_key)

    try:
        rag = create_rag()

    except Exception:
        logger.error("LightRAG initialization failed.")
        st.error(
            "Unable to initialize the research knowledge base. "
            "Please verify the application configuration."
        )
        st.stop()

    if "live_messages" not in st.session_state:
        st.session_state.live_messages = []

    for message in st.session_state.live_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant":
                display_references(message.get("references", []))

    question = st.chat_input(
        "Ask a question about the research papers...",
        key="live_rag_input",
    )

    if question:
        question = question.strip()

        if not question:
            st.warning("Please enter a research question.")

        elif len(question) > MAX_QUESTION_LENGTH:
            st.warning(
                f"Please keep your question under "
                f"{MAX_QUESTION_LENGTH} characters."
            )

        else:

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Searching the research knowledge base..."):
                    try:
                        with visitor_api_key(
                            st.session_state["visitor_api_key_input"]
                        ):
                            result = ask_rag(rag, question)
                        answer, references = extract_response(result)

                        st.markdown(answer)
                        display_references(references)

                        st.caption(
                            "Retrieved using LightRAG | "
                            "Generated with OpenAI GPT-4o-mini"
                        )
                        st.session_state.live_messages.append(
                            {"role": "user", "content": question}
                        )
                        st.session_state.live_messages.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "references": references,
                            }
                        )
                        st.session_state.live_messages = st.session_state.live_messages[
                            -MAX_LIVE_MESSAGES:
                        ]
                    except TimeoutError:
                        logger.error("Research query timed out.")
                        st.error(
                            "The research query took too long. "
                            "Please try again later."
                        )

                    except Exception:
                        logger.error("Research query execution failed.")
                        st.error(
                            "Unable to process this research question. "
                            "Please try again later."
                        )
