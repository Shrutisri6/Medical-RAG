import os
import shutil
import streamlit as st

from rag import MedicalRAG


###############################################################
# Page Configuration
###############################################################

st.set_page_config(
    page_title="Medical RAG Assistant",
    page_icon="🩺",
    layout="wide",
)

st.title("🩺 Medical RAG Assistant")

st.markdown(
    """
Ask questions from your uploaded medical documents.

If enabled, the assistant will search trusted medical websites
when the uploaded documents do not contain the answer.
"""
)

###############################################################
# Create RAG Object
###############################################################

if "rag" not in st.session_state:
    st.session_state.rag = MedicalRAG()

rag = st.session_state.rag

###############################################################
# Sidebar
###############################################################

st.sidebar.header("Settings")

search_mode = st.sidebar.radio(
    "Search Mode",
    (
        "Documents Only",
        "Documents + Web",
        "Web Only",
    ),
    index=1,
)

mode_map = {
    "Documents Only": "documents",
    "Documents + Web": "hybrid",
    "Web Only": "web",
}

###############################################################
# Upload PDFs
###############################################################

uploaded_files = st.sidebar.file_uploader(
    "Upload Medical PDFs",
    type=["pdf"],
    accept_multiple_files=True,
)

if st.sidebar.button("📥 Index Documents"):

    if not uploaded_files:
        st.sidebar.warning("Please upload one or more PDF files.")

    else:

        with st.spinner("Indexing documents..."):

            rag.ingest(uploaded_files)

        st.sidebar.success("Documents indexed successfully.")

###############################################################
# Clear Database
###############################################################

if st.sidebar.button("🗑 Clear Knowledge Base"):

    if os.path.exists("chroma_db"):
        shutil.rmtree("chroma_db")

    if os.path.exists("data"):
        shutil.rmtree("data")

    os.makedirs("chroma_db", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    st.sidebar.success("Knowledge base cleared.")

###############################################################
# Question
###############################################################

question = st.text_area(
    "Enter your medical question",
    height=120,
)

###############################################################
# Ask
###############################################################

if st.button("🔍 Ask"):

    if question.strip() == "":
        st.warning("Please enter a question.")
        st.stop()

    with st.spinner("Searching..."):

        result = rag.ask(
            question,
            mode=mode_map[search_mode],
        )

    ###########################################################
    # Answer
    ###########################################################

    st.subheader("📖 Answer")

    st.write(result.get("answer", ""))

    ###########################################################
    # Source Type
    ###########################################################

    source_type = result.get("source_type", "documents")

    if source_type == "documents":

        st.success("✅ Answer generated from uploaded medical documents.")

    elif source_type == "web":

        st.info("🌐 Answer generated using trusted medical websites.")

    else:

        st.warning("📚 Hybrid answer using documents and web.")

    ###########################################################
    # Confidence
    ###########################################################

    confidence = result.get("confidence", 0)

    st.subheader("📊 Confidence")

    st.progress(confidence)

    st.write(f"{confidence*100:.1f}%")

    ###########################################################
    # Sources
    ###########################################################

    sources = result.get("sources", [])

    if sources:

        st.subheader("📚 Sources")

        for idx, src in enumerate(sources, start=1):

            with st.expander(f"Source {idx}"):

                ###################################################
                # PDF Sources
                ###################################################

                if source_type == "documents":

                    st.markdown(
                        f"**Document:** {src.get('document', 'Unknown')}"
                    )

                    st.markdown(
                        f"**Page:** {src.get('page', '-')}"
                    )

                    st.write(src.get("content", ""))

                ###################################################
                # Web Sources
                ###################################################

                else:

                    st.markdown(
                        f"**Title:** {src.get('title', '')}"
                    )

                    url = src.get("url", "")

                    if url:
                        st.markdown(f"**URL:** {url}")

                    st.write(src.get("content", ""))

###############################################################
# Footer
###############################################################

st.markdown("---")

st.caption(
    "Medical RAG Assistant • Powered by ChromaDB, Gemini and Trusted Medical Sources"
)
