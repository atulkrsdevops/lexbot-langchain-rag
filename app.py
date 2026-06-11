"""
app.py — LexBot Streamlit UI
Legal Document Q&A with conversation memory
"""

import streamlit as st
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from rag.loader import load_uploaded_file, load_file
from rag.pipeline import build_vectorstore, build_rag_chain, ask

# ── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LexBot — Legal Document Q&A",
    page_icon="⚖️",
    layout="wide"
)

# ── CUSTOM CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fb; }
    .chat-msg-user {
        background: #1a3a5c;
        color: white;
        padding: 12px 16px;
        border-radius: 12px 12px 2px 12px;
        margin: 8px 0;
        max-width: 80%;
        margin-left: auto;
        font-size: 14px;
    }
    .chat-msg-bot {
        background: white;
        border: 1px solid #e0e4ea;
        padding: 12px 16px;
        border-radius: 12px 12px 12px 2px;
        margin: 8px 0;
        max-width: 85%;
        font-size: 14px;
        line-height: 1.6;
    }
    .source-pill {
        background: #eef2ff;
        border: 1px solid #c7d2fe;
        color: #4338ca;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 11px;
        display: inline-block;
        margin: 2px;
    }
    .status-box {
        background: #f0fdf4;
        border: 1px solid #86efac;
        border-radius: 8px;
        padding: 10px 14px;
        font-size: 13px;
        color: #166534;
    }
</style>
""", unsafe_allow_html=True)

# ── SESSION STATE ────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chain" not in st.session_state:
    st.session_state.chain = None
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None

# ── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚖️ LexBot")
    st.caption("Legal Document Q&A with Memory")
    st.divider()

    # File upload
    st.subheader("📄 Upload Document")
    uploaded_file = st.file_uploader(
        "Upload a legal document",
        type=["pdf", "txt", "md"],
        help="Supported: PDF, TXT, Markdown"
    )

    if uploaded_file:
        if st.button("🔍 Analyze Document", use_container_width=True, type="primary"):
            with st.spinner("Loading and indexing document..."):
                try:
                    docs = load_uploaded_file(uploaded_file)
                    vectorstore = build_vectorstore(docs)
                    st.session_state.chain = build_rag_chain(vectorstore)
                    st.session_state.doc_name = uploaded_file.name
                    st.session_state.messages = []
                    st.success(f"✓ Ready! Ask questions about {uploaded_file.name}")
                except Exception as e:
                    st.error(f"Error: {str(e)}")

    # Sample document
    st.divider()
    st.subheader("📋 Try Sample Document")
    if st.button("Load Sample NDA", use_container_width=True):
        sample_path = os.path.join(os.path.dirname(__file__), "sample_docs", "sample_nda.txt")
        if os.path.exists(sample_path):
            with st.spinner("Loading sample NDA..."):
                try:
                    docs = load_file(sample_path)
                    vectorstore = build_vectorstore(docs)
                    st.session_state.chain = build_rag_chain(vectorstore)
                    st.session_state.doc_name = "sample_nda.txt"
                    st.session_state.messages = []
                    st.success("✓ Sample NDA loaded!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
        else:
            st.error("Sample file not found")

    # Sample questions
    if st.session_state.chain:
        st.divider()
        st.subheader("💡 Sample Questions")
        sample_qs = [
            "What is the termination clause?",
            "What are the IP rights after termination?",
            "Is there a non-compete clause?",
            "What is the governing law?",
            "What are the confidentiality obligations?",
            "What is the liability limit?",
        ]
        for q in sample_qs:
            if st.button(q, use_container_width=True, key=f"sq_{q}"):
                st.session_state.prefill = q

    # Reset
    if st.session_state.chain:
        st.divider()
        if st.button("🔄 Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            if st.session_state.chain:
                st.session_state.chain.clear_history()
            st.rerun()

    st.divider()
    st.markdown("**Built with:**")
    st.markdown("🦜 LangChain LCEL")
    st.markdown("🧠 Amazon Bedrock Nova")
    st.markdown("📦 FAISS Vector Store")
    st.markdown("💾 Conversation Memory")

# ── MAIN AREA ────────────────────────────────────────────────────────────────
st.title("⚖️ LexBot — Legal Document Q&A")
st.caption("Upload a legal document and ask questions with full conversation memory")

if not st.session_state.chain:
    st.info("👈 Upload a document or load the sample NDA from the sidebar to get started.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        **📄 Upload any legal document**
        - Contracts
        - NDAs
        - Employment agreements
        - Privacy policies
        """)
    with col2:
        st.markdown("""
        **🔍 Ask natural language questions**
        - Termination clauses
        - IP rights
        - Payment terms
        - Obligations
        """)
    with col3:
        st.markdown("""
        **🧠 Follow-up with context**
        - LexBot remembers conversation
        - Ask follow-up questions
        - Get cited answers
        """)
else:
    st.markdown(f"""<div class="status-box">📄 Active document: <strong>{st.session_state.doc_name}</strong> — Ask anything about this document</div>""",
                unsafe_allow_html=True)
    st.markdown("")

    # Display chat history
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f"""<div class="chat-msg-user">{msg["content"]}</div>""",
                       unsafe_allow_html=True)
        else:
            st.markdown(f"""<div class="chat-msg-bot">{msg["content"]}</div>""",
                       unsafe_allow_html=True)
            if msg.get("sources"):
                for src in msg["sources"]:
                    st.markdown(f"""<span class="source-pill">📄 {src}</span>""",
                               unsafe_allow_html=True)
            st.markdown("")

    # Handle prefill
    prefill = st.session_state.pop("prefill", None)

    # Chat input
    question = st.chat_input("Ask a question about the document...") or prefill

    if question:
        st.session_state.messages.append({"role": "user", "content": question})

        with st.spinner("Analyzing document..."):
            try:
                result = ask(st.session_state.chain, question)
                answer = result["answer"]
                sources = result["sources"]

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })
                st.rerun()

            except Exception as e:
                st.error(f"Error: {str(e)}")
