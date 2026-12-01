import os

import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter

from .chat_history import create_chat_history
from .file_handler import FileHandler
from .models import create_model
from .query_processor import AIQueryProcessor
from .vector_db import VectorDBManager


def main():
    chat_history = create_chat_history()

    st.title("Rocky's ChatBot")

    db_choice = st.sidebar.selectbox(
        "Select the vector DB",
        ("pinecone", "neo4j", "qdrant"),
        key="db_choice",
    )
    model_choice = st.sidebar.selectbox(
        "Select the LLM",
        (
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "llama-guard-3-8b",
            "llama3-8b-8192",
            "qwen/qwen3.8-27b"
        ),
        key="model_choice",
    )
    uploaded_file = st.sidebar.file_uploader(
        "Upload a file (optional)",
        type=["txt", "pdf", "docx", "png", "jpg", "jpeg", "csv", "xlsx"],
    )

    if "llm" not in st.session_state:
        st.session_state.llm = None
    if "vector_db" not in st.session_state:
        st.session_state.vector_db = None
    if "ai_processor" not in st.session_state:
        st.session_state.ai_processor = None
    if "setup_done" not in st.session_state:
        st.session_state.setup_done = False

    if st.sidebar.button("Submit"):
        st.session_state.llm = create_model(model_choice)
        st.session_state.vector_db = VectorDBManager(db_choice)

        if uploaded_file:
            file_handler = FileHandler()
            temp_path = f"temp_{uploaded_file.name}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.read())

            content = file_handler.process_file(temp_path)
            os.remove(temp_path)

            if content:
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,
                    chunk_overlap=100,
                )
                chunks = splitter.split_text(content)[:1]

                st.session_state.vector_db.upload(chunks)
                st.success(" File content uploaded to vector DB.")
        else:
            st.info(" No file uploaded. Using existing data in the vector DB.")

        st.session_state.ai_processor = AIQueryProcessor(
            st.session_state.vector_db,
            st.session_state.llm,
            chat_history,
        )
        st.session_state.setup_done = True
        st.success(" Setup complete. Start chatting!")

    if st.sidebar.button("Clear"):
        chat_history.clear()
        st.session_state.llm = None
        st.session_state.vector_db = None
        st.session_state.ai_processor = None
        st.session_state.setup_done = False
        st.stop()

    if st.session_state.setup_done:
        user_input = st.chat_input("Type your message")
        if user_input:
            chat_history.add_user_message(user_input)
            response = st.session_state.ai_processor.generate_response(user_input)
            chat_history.add_ai_message(response)
            st.chat_message("user").write(user_input)
            st.chat_message("ai").write(response)
    else:
        st.warning(
            "Please configure your model and vector DB using the sidebar, then click Submit."
        )
